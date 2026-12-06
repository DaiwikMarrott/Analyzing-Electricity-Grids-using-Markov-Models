"""Command-line entry point: ``python -m gridhmm <command>``."""

from __future__ import annotations

import argparse
import time

from gridhmm import __version__
from gridhmm.config import Config


def cmd_export_r(cfg: Config, n_states: int) -> None:
    from gridhmm.data import load, prepare
    from gridhmm.hmm import GaussianHMM
    from gridhmm.rbridge import export

    split = prepare(load(cfg.data_path, cfg.cache_dir), cfg)
    t0 = time.perf_counter()
    m = GaussianHMM(n_states, min_var=cfg.min_var, max_iter=cfg.max_iter, tol=cfg.tol,
                    n_restarts=1, seed=cfg.seed).fit(split.train.x)
    secs = time.perf_counter() - t0
    out = export(m, split.train.x, cfg.features, cfg.out_dir / "r_crosscheck", secs)
    print(f"wrote {out} (K={n_states}, python fit {secs:.2f}s); now run: Rscript r/crosscheck.R")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gridhmm", description=__doc__)
    p.add_argument("--version", action="version", version=f"gridhmm {__version__}")
    sub = p.add_subparsers(dest="command")
    e = sub.add_parser("export-r", help="export windows and a fitted model for r/crosscheck.R")
    e.add_argument("--states", type=int, default=6)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config()
    if args.command == "export-r":
        cmd_export_r(cfg, args.states)
    else:
        parser.print_help()
    return 0
