"""Command-line entry point: ``python -m gridhmm <command>``."""

from __future__ import annotations

import argparse

from gridhmm import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gridhmm", description=__doc__)
    p.add_argument("--version", action="version", version=f"gridhmm {__version__}")
    p.add_subparsers(dest="command")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None:
        build_parser().print_help()
    return 0
