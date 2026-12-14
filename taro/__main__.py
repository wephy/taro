"""Implement the shell command.

    taro view [path]            serve the page for a directory of runs, or one run
    taro export <run> [file]    write one run as a single file

Without an installation, python -m taro stands for taro.
"""

import argparse
import signal
import sys
from pathlib import Path

from .viewer import export, serve


def main():
    """Run one command."""
    parser = argparse.ArgumentParser(
        prog="taro", description="Follow and examine the runs of taro.")
    commands = parser.add_subparsers(dest="command", required=True)
    view = commands.add_parser(
        "view", help="serve the page for a directory of runs, or for one run")
    view.add_argument("path", nargs="?", default="runs")
    view.add_argument("--port", type=int, default=8642)
    single = commands.add_parser(
        "export", help="write one run, with its data, as a single file")
    single.add_argument("run")
    single.add_argument("file", nargs="?")
    args = parser.parse_args()

    path = Path(args.run if args.command == "export" else args.path).resolve()
    one = (path / "run.json").is_file()
    if args.command == "export":
        if not one:
            parser.error(f"{path} is not a run")
        print(f"Wrote {export(path, args.file)}")
    elif not path.is_dir():
        parser.error(f"{path} is not a directory")
    else:
        # Stopped as a service, the viewer still takes its note away
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        serve(path.parent if one else path, path.name if one else None,
              args.port, block=True)


if __name__ == "__main__":
    main()
