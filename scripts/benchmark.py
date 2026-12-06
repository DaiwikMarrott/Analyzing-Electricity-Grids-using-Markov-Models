"""Measure where pandas/NumPy vectorization saves time. Writes results/benchmark.json.

    PYTHONPATH=src python scripts/benchmark.py

Each comparison does the same work two ways and checks that the outputs match:

1. loading:   parsing the 80 MB CSV vs reading the cached Parquet copy
2. windowing: a per-day pandas loop vs the mask + reshape in gridhmm.data.make_windows
3. forward:   scoring windows one at a time vs one batched call
4. training:  one Baum-Welch fit vs depmixS4 on the same windows (from results/r_crosscheck)
"""

from __future__ import annotations

import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from gridhmm.config import Config
from gridhmm.data import load, make_windows, parse_raw, prepare
from gridhmm.hmm import GaussianHMM


def timed(fn, repeat=3):
    best, out = np.inf, None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def naive_windows(df, columns, weekday, start, end):
    days = []
    for day, g in df.groupby(df.index.normalize()):
        if day.day_of_week != weekday:
            continue
        g = g.between_time(start, end, inclusive="right")
        if len(g) == 180:
            days.append(g[list(columns)].to_numpy(np.float64))
    return np.stack(days)


def main() -> None:
    cfg = Config()
    res = {"machine": f"{platform.machine()} / {platform.system()} / Python "
                      f"{platform.python_version()} / NumPy {np.__version__} / pandas "
                      f"{pd.__version__}"}

    with tempfile.TemporaryDirectory() as tmp:
        t_csv, _ = timed(lambda: parse_raw(cfg.data_path).interpolate(), repeat=1)
        load(cfg.data_path, Path(tmp))
        t_pq, df = timed(lambda: load(cfg.data_path, Path(tmp)))
    res["load"] = {"csv_seconds": t_csv, "parquet_seconds": t_pq, "speedup": t_csv / t_pq}

    t_naive, a = timed(lambda: naive_windows(df, cfg.features, 4, "06:00", "09:00"), repeat=1)
    t_vec, w = timed(lambda: make_windows(df, cfg.features, 4, "06:00", "09:00"))
    assert np.allclose(a, w.x)
    res["windowing"] = {"loop_seconds": t_naive, "vectorized_seconds": t_vec,
                        "speedup": t_naive / t_vec, "windows": len(w)}

    split = prepare(df, cfg)
    m = GaussianHMM(4, seed=cfg.seed).fit(split.train.x)
    x = np.concatenate([split.train.x, split.val.x, split.test.x])
    t_loop, a = timed(lambda: np.array([m.score_windows(xi)[0] for xi in x]))
    t_batch, b = timed(lambda: m.score_windows(x))
    assert np.allclose(a, b)
    res["forward"] = {"per_window_seconds": t_loop, "batched_seconds": t_batch,
                      "speedup": t_loop / t_batch, "windows": len(x)}

    summary = Path(cfg.out_dir) / "r_crosscheck" / "summary.csv"
    if summary.exists():
        s = pd.read_csv(summary).set_index("metric")["value"]
        py_s, r_s = float(s["python_fit_seconds"]), float(s["depmix_fit_seconds"])
        py_it, r_it = int(float(s["python_fit_iterations"])), int(float(s["depmix_fit_iterations"]))
        res["training"] = {
            "n_states": int(float(s["n_states"])),
            "python_seconds": py_s,
            "python_iterations": py_it,
            "depmixS4_seconds": r_s,
            "depmixS4_iterations": r_it,
            "speedup_wall": r_s / py_s,
            "speedup_per_iteration": (r_s / r_it) / (py_s / py_it),
            "note": "one fit each from its own start on the same 90 windows",
        }

    out = Path(cfg.out_dir) / "benchmark.json"
    out.write_text(json.dumps(res, indent=2))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
