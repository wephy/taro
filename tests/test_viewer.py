"""Test the viewer: the server, the single file, and the way to a remote page."""

import json
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from taro import __main__ as command
from taro import viewer


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """Keep the tests from opening a page."""
    monkeypatch.setattr(viewer, "show", lambda address: None)


def a_run(root):
    """Write the files of a small finished run, and return its directory."""
    run = root / "poisson"
    run.mkdir()
    (run / "run.json").write_text(json.dumps(
        dict(name="poisson", status="finished", started="2026-01-01 00:00:00")))
    (run / "iterations.jsonl").write_text(json.dumps(dict(k=1, loss=0.5)) + "\n")
    (run / "frames.jsonl").write_text("")
    return run


def test_runs_are_served_and_exported(tmp_path, monkeypatch, capsys):
    """The page lists the runs of a directory, and one run fits in a single file."""
    run = a_run(tmp_path)
    address = viewer.serve(tmp_path, port=8790)
    assert address in capsys.readouterr().out
    with urllib.request.urlopen(address + "runs") as reply:
        assert [r["run"] for r in json.load(reply)] == ["poisson"]
    with urllib.request.urlopen(address + "data/poisson/iterations.jsonl?offset=5") as reply:
        assert reply.read() == (run / "iterations.jsonl").read_bytes()[5:]

    monkeypatch.chdir(tmp_path)
    page = viewer.export(run)
    assert page.name == "poisson.html" and "TARO_EMBED" in page.read_text()


def test_a_finished_run_is_listed_with_its_last_error(tmp_path):
    """The error of a finished run is that of its last time subdomain."""
    run = a_run(tmp_path)
    (run / "run.json").write_text(json.dumps(dict(
        name="poisson", status="finished", started="2026-01-01 00:00:00", iterations=7,
        seconds=1.0, subdomains=[dict(error=dict(u=0.5)), dict(error=dict(u=0.25))])))
    assert viewer.runs(tmp_path)[0]["error"] == dict(u=0.25)


def test_a_run_in_training_is_listed_with_its_progress(tmp_path):
    """Its progress is that of its last iterations, a line half written left out."""
    run = a_run(tmp_path)
    (run / "run.json").write_text(json.dumps(
        dict(name="poisson", status="running", started="2026-01-01 00:00:00")))
    (run / "iterations.jsonl").write_text(
        json.dumps(dict(k=4, seconds=1.5, error=dict(u=0.25))) + "\n"
        + json.dumps(dict(k=5, seconds=2.0)) + "\n" + '{"k": 6, "sec')
    listed = viewer.runs(tmp_path)[0]
    assert (listed["status"], listed["iterations"], listed["seconds"], listed["error"]) == (
        "running", 5, 2.0, dict(u=0.25))


def test_a_viewer_leaves_a_note_only_while_it_serves(tmp_path, monkeypatch):
    """The note holds the address alone, and a run above it is given its page."""
    run = a_run(tmp_path)
    note = tmp_path / viewer.NOTE
    seen = []
    monkeypatch.setattr(viewer.ThreadingHTTPServer, "serve_forever", lambda server: seen.append(
        (note.read_text(), viewer.announced(run), viewer.announced(tmp_path / "a" / "b" / "poisson"))))
    address = viewer.serve(tmp_path, port=8795, block=True)
    assert seen == [(address, address + "?run=poisson", None)]
    assert not note.exists()


def test_a_note_is_believed_only_while_it_is_renewed(tmp_path, monkeypatch):
    """A viewer renews its note, puts it back if it is lost, and an old note names no page."""
    run = a_run(tmp_path)
    note = tmp_path / viewer.NOTE
    monkeypatch.setattr(viewer, "RENEWED", 0.05)

    def serving(server):
        written = note.stat().st_mtime_ns
        note.unlink()
        time.sleep(0.5)
        assert note.stat().st_mtime_ns > written and viewer.announced(run)

    monkeypatch.setattr(viewer.ThreadingHTTPServer, "serve_forever", serving)
    address = viewer.serve(tmp_path, port=8797, block=True)

    # The note of a viewer that ended without taking it away
    note.write_text(address)
    assert viewer.announced(run) == address + "?run=poisson"
    time.sleep(0.3)
    assert viewer.announced(run) is None


def test_only_the_files_of_runs_are_served(tmp_path):
    """A file that is in no run is refused, by any path, and so is a pattern for a name."""
    a_run(tmp_path)
    (tmp_path / "notes.txt").write_text("")
    address = viewer.serve(tmp_path, port=8796)
    for path in ("notes.txt", str(tmp_path / "notes.txt").lstrip("/"), "data/*/run.json",
                 "data/poisson/../notes.txt"):
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(address + path, timeout=10)


def test_a_remote_page_comes_with_its_way_in(monkeypatch):
    """Over SSH the address comes with the command that forwards its port.

    VS Code forwards the port itself, and is given the address alone.
    """
    address = "http://127.0.0.1:8643/?run=poisson"
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    assert viewer.directions(address) == address
    monkeypatch.setenv("SSH_CONNECTION", "192.0.2.1 50000 192.0.2.2 22")
    monkeypatch.setenv("TERM_PROGRAM", "vscode")
    assert viewer.directions(address) == address
    monkeypatch.delenv("TERM_PROGRAM")
    assert "ssh -N -L 8643:127.0.0.1:8643 " in viewer.directions(address)


def test_the_command_views_and_exports(tmp_path, monkeypatch, capsys):
    """taro view serves a directory, or that of one run with the run named."""
    run, root, served = a_run(tmp_path), tmp_path.resolve(), []
    monkeypatch.setattr(command, "serve", lambda *args, **options: served.append(
        (args, options)))
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    for path in (tmp_path, run):
        monkeypatch.setattr(sys, "argv", ["taro", "view", str(path), "--port", "8801"])
        command.main()
    assert served == [((root, None, 8801), dict(block=True)),
                      ((root, "poisson", 8801), dict(block=True))]

    page = tmp_path / "page.html"
    monkeypatch.setattr(sys, "argv", ["taro", "export", str(run), str(page)])
    command.main()
    assert f"Wrote {page}" in capsys.readouterr().out and "TARO_EMBED" in page.read_text()

    # A directory is not a run to export, and a path that is not there is not one to view
    for wrong in (["export", str(tmp_path)], ["view", str(tmp_path / "nowhere")]):
        monkeypatch.setattr(sys, "argv", ["taro", *wrong])
        with pytest.raises(SystemExit):
            command.main()


def test_a_viewer_stopped_from_outside_takes_its_note_away(tmp_path):
    """python -m taro view, as a service runs it, ended as a service ends it."""
    a_run(tmp_path)
    note = tmp_path / viewer.NOTE
    served = subprocess.Popen(
        [sys.executable, "-m", "taro", "view", str(tmp_path), "--port", "8805"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        deadline = time.monotonic() + 120
        while not note.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        address = note.read_text()
        with urllib.request.urlopen(address + "runs", timeout=10) as reply:
            assert [r["run"] for r in json.load(reply)] == ["poisson"]
        served.terminate()
        assert served.wait(timeout=30) == 0
    finally:
        served.kill()
    assert f"Page: {address}" in served.stdout.read() and not note.exists()
