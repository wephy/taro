"""Implement the viewer of runs.

The viewer is one page that reads the files of a run directory. Served from
the machine that holds the runs, it lists them, follows a run while it trains
and examines it after it ends:

    taro view runs/

or several folders of runs at once, from the directory that holds them: a
run is found in it, or in the runs/ of any folder in it.

A run can also be exported, with its data, as a single file to keep or to
send:

    taro export runs/burgers

The page is served to its own machine only. Where that machine is reached
over SSH, the port is forwarded to the reader's: by VS Code when the address
is clicked, or by the command printed with the address.

While it serves a directory, taro view leaves a note of its address in it,
and a run recorded there prints the address of its own page from the note.
The viewer renews the note as long as it serves, and a note that is no
longer renewed is not believed: its viewer is gone.
"""

import base64
import contextlib
import getpass
import glob
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

PERIOD = 2.0   # seconds between the requests of a page that follows a run
TAIL = 2 ** 17   # bytes read from the end of the iterations of a run in training
PAGE = Path(__file__).with_name("viewer.html")
FONTS = Path(__file__).with_name("fonts")
TYPES = {".json": "application/json", ".jsonl": "application/x-ndjson",
         ".f32": "application/octet-stream", ".woff": "font/woff"}
NOTE = ".taro-view"   # a file in a directory that taro view is serving: the address of its page
RENEWED = 20.0   # seconds between the renewals of a note, which is believed for three of them


def progress(run, info):
    """Return the iterations, the compute time and the latest errors of a run.

    A finished run records them. For any other they are read from the last
    of its iterations.
    """
    if info.get("status") == "finished":
        subdomain = (info.get("subdomains") or [{}])[-1]
        return dict(iterations=info.get("iterations"), seconds=info.get("seconds"),
                    error=subdomain.get("error", {}))
    file = run / "iterations.jsonl"
    with open(file, "rb") as stream:
        start = max(0, file.stat().st_size - TAIL)
        stream.seek(start)
        # The first line is cut where the reading starts, and the last one
        # may still be being written
        lines = stream.read().split(b"\n")[1 if start else 0:-1]
    records = [json.loads(line) for line in lines if line]
    errors = [record["error"] for record in records if record.get("error")]
    last = records[-1] if records else {}
    return dict(iterations=last.get("k", 0), seconds=last.get("seconds", 0.0),
                error=errors[-1] if errors else {})


# Where runs are found under the directory served: in it, or in the runs/ of
# a folder in it, so that one page serves several problems' folders at once
PLACES = ("{only}/run.json", "*/runs/{only}/run.json")


def locate(root, only=None):
    """Return the directory of every run under root, or of the one named, by name."""
    only = "*" if only is None else glob.escape(only)
    return {file.parent.name: file.parent for place in PLACES if only
            for file in Path(root).glob(place.format(only=only))}


def runs(root, only=None):
    """List the runs under a directory, the most recent first, with their progress."""
    found = []
    for folder in locate(root, only).values():
        file = folder / "run.json"
        info = json.loads(file.read_text())
        found.append(dict(run=file.parent.name, name=info.get("name"),
                          status=info.get("status"), started=info.get("started"),
                          **progress(file.parent, info)))
    return sorted(found, key=lambda run: run["started"] or "", reverse=True)


def announced(run):
    """Return the address of the page of a run, on a viewer that serves it, if any.

    The viewer serves a directory above the run, and renews its note there.
    """
    run = Path(run).resolve()
    for folder in run.parents:
        note = folder / NOTE
        if note.is_file() and locate(folder, run.name).get(run.name) == run:
            address = note.read_text().strip()
            if time.time() - note.stat().st_mtime < 3 * RENEWED:
                return f"{address}?run={run.name}"
    return None


def handler(root):
    """Return a request handler that serves the runs under root."""
    root = Path(root).resolve()

    class Handler(BaseHTTPRequestHandler):
        """Serve the page, the list of runs, and the files of a run."""

        def do_GET(self):
            """Answer one request."""
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/runs":
                return self.send(json.dumps(runs(root)).encode(), TYPES[".json"])

            # A font of the page, or a file of a run from a byte offset: a
            # growing file is read by asking only for what was added. Nothing
            # else under root is served
            path = unquote(url.path)
            if path.startswith("/fonts/"):
                path, home = path.removeprefix("/fonts/"), FONTS
            elif path.startswith("/data/"):
                # data/<run>/<file>: the run is found by its name, wherever it lies
                name, _, path = path.removeprefix("/data/").partition("/")
                home = locate(root, name).get(name)
            else:
                home = None
            if home is None:
                return self.send_error(404)
            home = home.resolve()
            file = (home / path).resolve()
            if home not in file.parents or not file.is_file():
                return self.send_error(404)
            offset = int(parse_qs(url.query).get("offset", ["0"])[0])
            with open(file, "rb") as stream:
                stream.seek(offset)
                self.send(stream.read(), TYPES.get(file.suffix, "text/plain"))

        def send(self, body, kind):
            """Send a response that is never cached."""
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            """Keep the requests out of the output of a run."""

    return Handler


def remote():
    """Report whether this machine is being used over SSH."""
    return "SSH_CONNECTION" in os.environ


def directions(address):
    """Return how to open a page served at address on this machine.

    Over SSH the page is out of reach of the reader's browser until the port
    is forwarded. VS Code forwards it when the address is clicked in its
    terminal; anywhere else the command that forwards it is given.
    """
    if not remote() or os.environ.get("TERM_PROGRAM") == "vscode":
        return address
    port = urlparse(address).port
    return (f"{address}\n  from your own machine: "
            f"ssh -N -L {port}:127.0.0.1:{port} {getpass.getuser()}@{socket.getfqdn()}")


def show(address):
    """Open a page in the browser of this machine, if it has a screen."""
    screen = (sys.platform in ("darwin", "win32") or os.environ.get("DISPLAY")
              or os.environ.get("WAYLAND_DISPLAY"))
    if screen and not remote():
        webbrowser.open(address)


def serve(root, run=None, port=8642, block=False):
    """Serve the runs under root on this machine, and return the address.

    The address is printed with how to reach it, and opened where there is a
    browser to open it in. If the port is taken, the next free one is used.
    The server runs in the background, unless block is set: it then serves
    until it is interrupted, and leaves its note in root meanwhile.
    """
    for port in range(port, port + 50):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), handler(root))
            break
        except OSError:
            continue
    else:
        raise OSError("no free port for the viewer")
    address = f"http://127.0.0.1:{port}/" + (f"?run={run}" if run else "")
    print(f"Page: {directions(address)}", flush=True)
    show(address)
    if block:
        # The note holds the address and nothing of this machine. A directory
        # that cannot be written to is served without one
        note, base = Path(root) / NOTE, f"http://127.0.0.1:{port}/"
        served = threading.Event()

        def renew():
            """Write the note again, unless another viewer of the directory has put its own there."""
            with contextlib.suppress(OSError):
                if not note.exists() or note.read_text() == base:
                    note.write_text(base)

        def keep():
            """Renew the note until the viewer stops serving."""
            while not served.wait(RENEWED):
                renew()

        with contextlib.suppress(OSError):
            note.write_text(base)
        keeper = threading.Thread(target=keep, daemon=True)
        keeper.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            served.set()
            keeper.join()
            with contextlib.suppress(OSError):
                if note.read_text() == base:
                    note.unlink()
        return address
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return address


def export(run, out=None):
    """Write one run, with its data and the fonts of the page, as a single file.

    The file is out, by default <name of the run>.html. It opens in any
    browser, with nothing served.
    """
    run, files = Path(run).resolve(), {}
    out = out or f"{run.name}.html"
    for name in ("run.json", "iterations.jsonl", "frames.jsonl"):
        files[f"{run.name}/{name}"] = (run / name).read_text()
    for line in files[f"{run.name}/frames.jsonl"].splitlines():
        for kind in ("solution", "truth", "error"):
            file = json.loads(line)[kind]
            if file:
                files[f"{run.name}/{file}"] = base64.b64encode(
                    (run / file).read_bytes()).decode()
    data = dict(runs=runs(run.parent, only=run.name), files=files)

    page = PAGE.read_text()
    for font in FONTS.glob("*.woff"):
        encoded = base64.b64encode(font.read_bytes()).decode()
        page = page.replace(f"url(fonts/{font.name})",
                            f"url(data:font/woff;base64,{encoded})")
    script = f"<script>window.TARO_EMBED = {json.dumps(data)};</script>\n<script>"
    Path(out).write_text(page.replace("<script>", script, 1))
    return Path(out)
