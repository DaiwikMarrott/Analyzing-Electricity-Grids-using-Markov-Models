"""A Gaussian hidden Markov model written from scratch in NumPy.

The emissions are diagonal-covariance Gaussians. That is the same model ``depmixS4`` fits in the
2024 R code (one ``gaussian()`` response per feature, independent given the state), so the two can
be compared parameter for parameter (see ``r/crosscheck.R``).

Implementation notes

* All recursions run in log space (log-sum-exp), so an extreme anomaly yields a very low
  log-likelihood instead of an underflow to zero.
* Every recursion is batched over windows: arrays are (N windows, T steps, K states), and the only
  Python loop is over the T time steps.
* Baum-Welch uses a variance floor (``min_var``). Without it, a state can collapse onto a repeated
  value and its density grows without bound. This is the cause of the positive log-likelihoods of
  the 10- and 12-state models in 2024: ``Sub_metering_3`` only takes 32 distinct values. Clipping
  the variance is the exact constrained maximizer of each M-step, so EM is still monotone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LOG_2PI = np.log(2 * np.pi)
_FLOOR = 1e-12  # smallest start/transition probability, keeps every path finite


def logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(a - m), axis=axis))


def _as3d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3:
        raise ValueError("expected (n_windows, T, n_features) or (T, n_features)")
    return x


def _normalize(p: np.ndarray, axis: int = -1) -> np.ndarray:
    p = np.maximum(p, _FLOOR)
    return p / p.sum(axis=axis, keepdims=True)


@dataclass
class FitInfo:
    loglik_history: list[float] = field(default_factory=list)
    converged: bool = False
    n_iter: int = 0
    restart: int = 0


class GaussianHMM:
    """Diagonal-covariance Gaussian HMM trained with Baum-Welch on equal-length windows."""

    def __init__(
        self,
        n_states: int,
        min_var: float = 1e-2,
        max_iter: int = 300,
        tol: float = 1e-6,
        n_restarts: int = 1,
        seed: int | None = None,
    ):
        self.n_states = n_states
        self.min_var = min_var
        self.max_iter = max_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.seed = seed
        self.startprob: np.ndarray | None = None
        self.transmat: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.vars: np.ndarray | None = None
        self.info = FitInfo()

    # ------------------------------------------------------------------ parameters
    def set_params(self, startprob, transmat, means, vars_) -> GaussianHMM:
        self.startprob = np.asarray(startprob, dtype=np.float64)
        self.transmat = np.asarray(transmat, dtype=np.float64)
        self.means = np.atleast_2d(np.asarray(means, dtype=np.float64))
        self.vars = np.atleast_2d(np.asarray(vars_, dtype=np.float64))
        return self

    @property
    def n_features(self) -> int:
        return self.means.shape[1]

    def n_params(self) -> int:
        k, f = self.n_states, self.n_features
        return (k - 1) + k * (k - 1) + 2 * k * f

    # ------------------------------------------------------------------ inference
    def log_emission(self, x: np.ndarray) -> np.ndarray:
        """log N(x_t | mu_k, diag(var_k)) for every window, step and state: (N, T, K)."""
        x = _as3d(x)
        diff2 = (x[:, :, None, :] - self.means) ** 2 / self.vars
        return -0.5 * (diff2.sum(-1) + np.log(self.vars).sum(-1) + self.n_features * LOG_2PI)

    def _forward(self, logb: np.ndarray) -> np.ndarray:
        n, t_len, k = logb.shape
        log_a = np.log(self.transmat)
        alpha = np.empty((n, t_len, k))
        alpha[:, 0] = np.log(self.startprob) + logb[:, 0]
        for t in range(1, t_len):
            alpha[:, t] = logsumexp(alpha[:, t - 1, :, None] + log_a, axis=1) + logb[:, t]
        return alpha

    def _backward(self, logb: np.ndarray) -> np.ndarray:
        n, t_len, k = logb.shape
        log_a = np.log(self.transmat)
        beta = np.zeros((n, t_len, k))
        for t in range(t_len - 2, -1, -1):
            beta[:, t] = logsumexp(log_a + (logb[:, t + 1] + beta[:, t + 1])[:, None, :], axis=2)
        return beta

    def score_windows(self, x: np.ndarray) -> np.ndarray:
        """Total log-likelihood log p(x_1..x_T) of each window: (N,)."""
        return logsumexp(self._forward(self.log_emission(x))[:, -1], axis=1)

    def score(self, x: np.ndarray) -> float:
        return float(self.score_windows(x).sum())

    def step_scores(self, x: np.ndarray) -> np.ndarray:
        """Predictive log density log p(x_t | x_1..x_{t-1}) of every step: (N, T).

        Summed over t this equals ``score_windows``. A low value means the reading did not fit what
        the model expected given everything before it, which localizes anomalies within a window.
        """
        norm = logsumexp(self._forward(self.log_emission(x)), axis=2)
        out = np.empty_like(norm)
        out[:, 0] = norm[:, 0]
        out[:, 1:] = np.diff(norm, axis=1)
        return out

    def posteriors(self, x: np.ndarray) -> np.ndarray:
        """P(state_t = k | whole window): (N, T, K)."""
        logb = self.log_emission(x)
        alpha, beta = self._forward(logb), self._backward(logb)
        ll = logsumexp(alpha[:, -1], axis=1)
        return np.exp(alpha + beta - ll[:, None, None])

    def viterbi(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Most likely state path of each window: (paths (N, T), log probabilities (N,))."""
        logb = self.log_emission(x)
        n, t_len, k = logb.shape
        log_a = np.log(self.transmat)
        delta = np.log(self.startprob) + logb[:, 0]
        back = np.empty((n, t_len, k), dtype=np.int64)
        for t in range(1, t_len):
            cand = delta[:, :, None] + log_a
            back[:, t] = cand.argmax(axis=1)
            delta = cand.max(axis=1) + logb[:, t]
        path = np.empty((n, t_len), dtype=np.int64)
        path[:, -1] = delta.argmax(axis=1)
        rows = np.arange(n)
        for t in range(t_len - 1, 0, -1):
            path[:, t - 1] = back[rows, t, path[:, t]]
        return path, delta.max(axis=1)

    def bic(self, x: np.ndarray) -> float:
        x = _as3d(x)
        return -2 * self.score(x) + self.n_params() * np.log(x.shape[0] * x.shape[1])

    def sample(self, n: int, t_len: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        states = np.empty((n, t_len), dtype=np.int64)
        states[:, 0] = rng.choice(self.n_states, size=n, p=self.startprob)
        cum = np.cumsum(self.transmat, axis=1)
        for t in range(1, t_len):
            u = rng.random(n)[:, None]
            states[:, t] = (u > cum[states[:, t - 1]]).sum(axis=1).clip(max=self.n_states - 1)
        x = rng.normal(self.means[states], np.sqrt(self.vars[states]))
        return x, states

    # ------------------------------------------------------------------ training
    def _init_params(self, x: np.ndarray, rng: np.random.Generator) -> None:
        """k-means++ seeding plus a few Lloyd steps on the pooled observations."""
        k = self.n_states
        pts = x.reshape(-1, x.shape[-1])
        if len(pts) > 20_000:
            pts = pts[rng.choice(len(pts), 20_000, replace=False)]
        centers = [pts[rng.integers(len(pts))]]
        for _ in range(1, k):
            d2 = np.min(((pts[:, None, :] - np.array(centers)) ** 2).sum(-1), axis=1)
            # Fewer distinct values than states: every point is already a center, pick at random.
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centers.append(pts[rng.choice(len(pts), p=p)])
        # A little jitter lets duplicate centers drift apart instead of staying identical.
        centers = np.array(centers) + rng.normal(scale=1e-3, size=(k, pts.shape[1])) * pts.std(0)
        for _ in range(10):
            lab = ((pts[:, None, :] - centers) ** 2).sum(-1).argmin(axis=1)
            for j in range(k):
                if np.any(lab == j):
                    centers[j] = pts[lab == j].mean(axis=0)
        lab = ((pts[:, None, :] - centers) ** 2).sum(-1).argmin(axis=1)
        var = np.array([pts[lab == j].var(axis=0) if np.sum(lab == j) > 1 else pts.var(axis=0)
                        for j in range(k)])
        stay = 0.9 if k > 1 else 1.0
        trans = np.full((k, k), (1 - stay) / max(k - 1, 1))
        np.fill_diagonal(trans, stay)
        self.set_params(np.full(k, 1 / k), trans, centers, np.maximum(var, self.min_var))

    def _em_step(self, x: np.ndarray) -> float:
        logb = self.log_emission(x)
        alpha, beta = self._forward(logb), self._backward(logb)
        ll = logsumexp(alpha[:, -1], axis=1)
        gamma = np.exp(alpha + beta - ll[:, None, None])
        log_xi = (alpha[:, :-1, :, None] + np.log(self.transmat)
                  + (logb[:, 1:] + beta[:, 1:])[:, :, None, :] - ll[:, None, None, None])
        xi = np.exp(log_xi).sum(axis=(0, 1))

        w = gamma.reshape(-1, self.n_states)
        pts = x.reshape(-1, x.shape[-1])
        nk = w.sum(axis=0)
        alive = nk > 1e-8
        means = self.means.copy()
        vars_ = self.vars.copy()
        means[alive] = (w.T @ pts)[alive] / nk[alive, None]
        sq = np.einsum("nk,nkf->kf", w, (pts[:, None, :] - means) ** 2)
        vars_[alive] = sq[alive] / nk[alive, None]
        self.set_params(
            _normalize(gamma[:, 0].sum(axis=0)),
            _normalize(xi, axis=1),
            means,
            np.maximum(vars_, self.min_var),
        )
        return float(ll.sum())

    def _fit_once(self, x: np.ndarray, rng: np.random.Generator) -> FitInfo:
        self._init_params(x, rng)
        info = FitInfo()
        n_obs = x.shape[0] * x.shape[1]
        prev = -np.inf
        for it in range(1, self.max_iter + 1):
            ll = self._em_step(x)
            info.loglik_history.append(ll)
            info.n_iter = it
            # Stop once the average log-likelihood per reading improves by less than tol.
            if (ll - prev) / n_obs < self.tol:
                info.converged = True
                break
            prev = ll
        return info

    def fit(self, x: np.ndarray) -> GaussianHMM:
        """Fit with ``n_restarts`` random initializations and keep the best final log-likelihood."""
        x = _as3d(x)
        rng = np.random.default_rng(self.seed)
        best = None
        for r in range(self.n_restarts):
            info = self._fit_once(x, np.random.default_rng(rng.integers(2**63)))
            ll = self.score(x)
            if best is None or ll > best[0]:
                info.restart = r
                best = (ll, (self.startprob, self.transmat, self.means, self.vars), info)
        self.set_params(*best[1])
        self.info = best[2]
        return self
