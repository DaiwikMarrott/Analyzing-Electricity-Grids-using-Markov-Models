from dataclasses import replace

import numpy as np

from gridhmm.config import Config
from gridhmm.hmm import GaussianHMM
from gridhmm.rbridge import depmix_pars
from gridhmm.select import choose, fit_grid


def test_bic_prefers_true_state_count():
    truth = GaussianHMM(3).set_params(
        [1 / 3] * 3,
        [[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]],
        [[-4.0], [0.0], [4.0]],
        [[1.0], [1.0], [1.0]],
    )
    rng = np.random.default_rng(0)
    train, _ = truth.sample(40, 100, rng)
    val, _ = truth.sample(10, 100, rng)
    cfg = replace(Config(), state_grid=(1, 2, 3, 5), n_restarts=2)
    rows, models = fit_grid(train, val, cfg)
    assert choose(rows) == 3
    assert set(models) == {1, 2, 3, 5}


def test_depmix_parameter_order():
    m = GaussianHMM(2).set_params([0.3, 0.7], [[0.9, 0.1], [0.2, 0.8]],
                                  [[1.0, 2.0], [3.0, 4.0]], [[4.0, 9.0], [16.0, 25.0]])
    expected = [0.3, 0.7, 0.9, 0.1, 0.2, 0.8, 1, 2, 2, 3, 3, 4, 4, 5]
    np.testing.assert_allclose(depmix_pars(m), expected)
