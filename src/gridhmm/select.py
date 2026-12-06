"""Choosing the number of hidden states."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from gridhmm.hmm import GaussianHMM


@dataclass
class Candidate:
    n_states: int
    n_params: int
    train_loglik: float
    train_loglik_per_obs: float
    val_loglik_per_obs: float
    bic: float
    n_iter: int
    converged: bool
    fit_seconds: float


def fit_grid(train: np.ndarray, val: np.ndarray, cfg) -> tuple[list[Candidate], dict]:
    """Fit one model per state count. Returns the table and the fitted models keyed by K."""
    rows, models = [], {}
    n_train = train.shape[0] * train.shape[1]
    n_val = val.shape[0] * val.shape[1]
    for k in cfg.state_grid:
        t0 = time.perf_counter()
        m = GaussianHMM(k, min_var=cfg.min_var, max_iter=cfg.max_iter, tol=cfg.tol,
                        n_restarts=cfg.n_restarts, seed=cfg.seed + k).fit(train)
        secs = time.perf_counter() - t0
        ll = m.score(train)
        rows.append(Candidate(k, m.n_params(), ll, ll / n_train, m.score(val) / n_val, m.bic(train),
                              m.info.n_iter, m.info.converged, secs))
        models[k] = m
    return rows, models


def choose(rows: list[Candidate]) -> int:
    """The state count with the lowest BIC on the training windows."""
    return min(rows, key=lambda r: r.bic).n_states


def as_records(rows: list[Candidate]) -> list[dict]:
    return [asdict(r) for r in rows]
