"""PCA with NumPy's SVD, and feature selection from its loadings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PCAResult:
    components: np.ndarray  # (n_components, n_features), rows are unit-length loadings
    explained_variance: np.ndarray
    explained_ratio: np.ndarray
    columns: tuple[str, ...]

    @property
    def cumulative(self) -> np.ndarray:
        return np.cumsum(self.explained_ratio)


def pca(x: np.ndarray, columns: tuple[str, ...]) -> PCAResult:
    """PCA of the correlation matrix (columns are standardized first), via a thin SVD."""
    x = np.asarray(x, dtype=np.float64)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    var = s**2 / (len(z) - 1)
    # Fix the sign so the largest loading in each component is positive (SVD sign is arbitrary).
    signs = np.sign(vt[np.arange(len(vt)), np.argmax(np.abs(vt), axis=1)])
    return PCAResult(vt * signs[:, None], var, var / var.sum(), tuple(columns))


def rank_features(res: PCAResult, coverage: float = 0.9) -> list[tuple[str, float]]:
    """Score each feature by its variance-weighted |loading| over the PCs reaching ``coverage``."""
    k = int(np.searchsorted(res.cumulative, coverage) + 1)
    scores = (res.explained_ratio[:k, None] * np.abs(res.components[:k])).sum(axis=0)
    order = np.argsort(-scores)
    return [(res.columns[i], float(scores[i])) for i in order]


def select_features(
    x: np.ndarray,
    columns: tuple[str, ...],
    k: int = 3,
    max_corr: float = 0.9,
    coverage: float = 0.9,
) -> tuple[list[str], list[tuple[str, float]]]:
    """Choose ``k`` features greedily by PCA score, skipping near-duplicates (|r| > max_corr).

    Without the correlation check, two features carrying the same signal (for example current and
    power at a near-constant voltage) can both be picked, which wastes model capacity.
    """
    ranking = rank_features(pca(x, columns), coverage)
    corr = np.corrcoef(np.asarray(x, dtype=np.float64), rowvar=False)
    pos = {c: i for i, c in enumerate(columns)}
    chosen: list[str] = []
    for name, _ in ranking:
        if all(abs(corr[pos[name], pos[c]]) <= max_corr for c in chosen):
            chosen.append(name)
        if len(chosen) == k:
            break
    return chosen, ranking
