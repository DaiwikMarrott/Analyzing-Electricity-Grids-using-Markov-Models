import itertools

import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM as RefHMM

from gridhmm.hmm import GaussianHMM


def _model(k=2, f=1, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.random((k, k)) + np.eye(k)
    return GaussianHMM(k).set_params(
        rng.dirichlet(np.ones(k)),
        a / a.sum(1, keepdims=True),
        rng.normal(scale=2, size=(k, f)),
        rng.uniform(0.3, 2.0, size=(k, f)),
    )


def _brute_force(m, x):
    """Sum and argmax over every state path, straight from the definition."""
    t_len, k = len(x), m.n_states
    logb = m.log_emission(x)[0]
    total, best, best_path = 0.0, -np.inf, None
    for path in itertools.product(range(k), repeat=t_len):
        lp = np.log(m.startprob[path[0]]) + logb[0, path[0]]
        for t in range(1, t_len):
            lp += np.log(m.transmat[path[t - 1], path[t]]) + logb[t, path[t]]
        total += np.exp(lp)
        if lp > best:
            best, best_path = lp, path
    return np.log(total), np.array(best_path), best


def test_forward_matches_brute_force():
    m = _model(k=3, f=2)
    x = np.random.default_rng(1).normal(size=(5, 2))
    ll, path, best = _brute_force(m, x)
    assert m.score(x) == pytest.approx(ll, rel=1e-10)
    vpath, vbest = m.viterbi(x)
    np.testing.assert_array_equal(vpath[0], path)
    assert vbest[0] == pytest.approx(best, rel=1e-10)


def test_step_scores_sum_to_window_loglik_and_posteriors_normalize():
    m = _model(k=3, f=2)
    x = np.random.default_rng(2).normal(size=(4, 30, 2))
    np.testing.assert_allclose(m.step_scores(x).sum(1), m.score_windows(x), rtol=1e-10)
    np.testing.assert_allclose(m.posteriors(x).sum(-1), 1.0, atol=1e-10)


def test_matches_hmmlearn_given_same_parameters():
    m = _model(k=4, f=3, seed=3)
    x = np.random.default_rng(4).normal(size=(6, 50, 3))
    ref = RefHMM(n_components=4, covariance_type="diag", init_params="", params="")
    ref.startprob_, ref.transmat_ = m.startprob, m.transmat
    ref.means_, ref.covars_ = m.means, m.vars
    flat = x.reshape(-1, 3)
    assert m.score(x) == pytest.approx(ref.score(flat, lengths=[50] * 6), rel=1e-10)


def test_em_is_monotone_and_recovers_parameters():
    truth = GaussianHMM(3).set_params(
        [0.5, 0.3, 0.2],
        [[0.95, 0.04, 0.01], [0.03, 0.94, 0.03], [0.02, 0.03, 0.95]],
        [[-3.0, 0.0], [0.0, 3.0], [3.0, -2.0]],
        [[0.5, 0.4], [0.3, 0.6], [0.4, 0.3]],
    )
    x, _ = truth.sample(60, 120, np.random.default_rng(5))
    m = GaussianHMM(3, n_restarts=3, seed=0, tol=1e-7).fit(x)
    hist = np.array(m.info.loglik_history)
    assert np.all(np.diff(hist) >= -1e-6 * np.abs(hist[1:]))
    order = np.argsort(m.means[:, 0])
    np.testing.assert_allclose(m.means[order], truth.means, atol=0.1)
    np.testing.assert_allclose(m.vars[order], truth.vars, atol=0.1)
    np.testing.assert_allclose(m.transmat[np.ix_(order, order)], truth.transmat, atol=0.03)
    assert m.score(x) >= truth.score(x) - 1.0


def test_variance_floor_prevents_degenerate_states():
    # A feature with a few repeated integer values, like Sub_metering_3.
    rng = np.random.default_rng(6)
    x = rng.choice([0.0, 1.0, 17.0, 18.0], size=(20, 100, 1))
    m = GaussianHMM(6, min_var=1e-2, seed=0).fit(x)
    assert np.all(m.vars >= 1e-2)
    assert np.isfinite(m.score(x))
    # per-reading log density is bounded by the floor: -0.5 * log(2*pi*0.01) ~ 1.38
    assert m.score(x) / x.size < 1.39


def test_bic_counts_parameters():
    m = _model(k=4, f=3)
    assert m.n_params() == 3 + 12 + 24
