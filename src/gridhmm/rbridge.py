"""Export data and a fitted model so ``r/crosscheck.R`` can rescore them with depmixS4."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridhmm.hmm import GaussianHMM


def depmix_pars(m: GaussianHMM) -> np.ndarray:
    """Parameters in depmixS4's getpars() order.

    Start probabilities, then the transition matrix row by row (from-state), then for each state
    and each response its mean ("(Intercept)") and standard deviation ("sd").
    """
    resp = np.stack([m.means, np.sqrt(m.vars)], axis=-1)  # (K, F, 2)
    return np.concatenate([m.startprob, m.transmat.ravel(), resp.ravel()])


def export(
    m: GaussianHMM,
    x: np.ndarray,
    columns: tuple[str, ...],
    out_dir: Path,
    python_fit_seconds: float | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n, t_len, f = x.shape
    frame = pd.DataFrame(x.reshape(-1, f), columns=list(columns))
    frame.to_csv(out_dir / "windows.csv", index=False, float_format="%.17g")
    np.savetxt(out_dir / "pars.txt", depmix_pars(m), fmt="%.17g")
    meta = {
        "n_states": m.n_states,
        "n_windows": n,
        "window_length": t_len,
        "columns": list(columns),
        "python_loglik": m.score(x),
        "python_fit_seconds": python_fit_seconds,
        "python_n_iter": m.info.n_iter,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    # Plain key,value copy so the R script needs no JSON package.
    pd.Series(meta).drop("columns").to_csv(out_dir / "meta.csv", header=False)
    return out_dir
