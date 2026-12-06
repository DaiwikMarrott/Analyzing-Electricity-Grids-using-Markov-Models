import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from gridhmm.detect import (
    Attack,
    HMMDetector,
    SeasonalZDetector,
    ZScoreDetector,
    calibrate,
    inject,
    inject_original_2024,
)
from gridhmm.hmm import GaussianHMM
from gridhmm.metrics import average_precision, event_metrics, prf, roc_auc, roc_curve

RNG = np.random.default_rng


def _window(t=180, f=3, seed=0):
    return RNG(seed).normal(size=(t, f))


@pytest.mark.parametrize("kind", ["spike", "level_shift", "freeze", "replay"])
def test_inject_only_changes_labelled_minutes(kind):
    w = _window()
    x, lab = inject(w, Attack(kind, magnitude=2.0, duration=30), RNG(1))
    changed = ~np.isclose(x, w).all(axis=1)
    assert lab.any()
    assert not (changed & ~lab).any()
    assert changed[lab].mean() > 0.9
    if kind == "spike":
        assert lab.sum() == 5
        np.testing.assert_allclose(x[lab, 0] - w[lab, 0], 2.0)
    else:
        assert lab.sum() == 30


def test_freeze_and_replay_values():
    w = _window()
    x, lab = inject(w, Attack("freeze", duration=20), RNG(2))
    s = np.flatnonzero(lab)[0]
    np.testing.assert_array_equal(x[lab], np.repeat(w[s - 1][None], 20, axis=0))
    x, lab = inject(w, Attack("replay", duration=20), RNG(3))
    s = np.flatnonzero(lab)[0]
    np.testing.assert_array_equal(x[s : s + 20], w[s - 20 : s])


def test_original_injection_matches_2024_rule():
    x = np.ones((10, 100, 3))
    out = inject_original_2024(x, 0.02, RNG(0))
    changed = out[..., 0] != 1
    assert changed.sum() == 20
    assert np.all((out[..., 0][changed] >= 2) & (out[..., 0][changed] <= 5))
    np.testing.assert_array_equal(out[..., 1:], x[..., 1:])


def test_metrics_match_sklearn():
    rng = RNG(4)
    y = rng.random(300) < 0.3
    s = rng.normal(size=300) + y
    s[:20] = np.round(s[:20])  # ties
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)
    fpr, tpr = roc_curve(y, s)
    assert fpr[0] == tpr[0] == 0 and fpr[-1] == tpr[-1] == 1
    m = prf(y, s > 0.5)
    assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 300


def test_event_metrics_delay():
    lab = np.zeros((2, 10), bool)
    lab[0, 3:7] = True
    flags = np.zeros((2, 10), bool)
    flags[0, 5] = True
    flags[1, 2] = True  # window without an attack is ignored
    out = event_metrics(lab, flags)
    assert out == {"event_recall": 1.0, "median_delay_min": 2.0}


def test_detectors_rank_a_level_shift_above_clean_windows():
    truth = GaussianHMM(2).set_params([0.5, 0.5], [[0.95, 0.05], [0.05, 0.95]],
                                      [[-1.0, 0.0], [1.0, 0.0]], [[0.3, 1.0], [0.3, 1.0]])
    rng = RNG(5)
    train, _ = truth.sample(30, 120, rng)
    val, _ = truth.sample(20, 120, rng)
    test, _ = truth.sample(20, 120, rng)
    model = GaussianHMM(2, seed=0, n_restarts=2).fit(train)
    y = np.zeros(20, bool)
    y[::2] = True
    for i in np.flatnonzero(y):
        test[i], _ = inject(test[i], Attack("level_shift", magnitude=4.0, duration=30), rng)
    for det in (HMMDetector(model), ZScoreDetector(), SeasonalZDetector(train)):
        th = calibrate(det, val, target_fpr=0.05, minute_q=0.995)
        assert roc_auc(y, det.day_scores(test)) > 0.9, det.name
        assert th.day > np.median(det.day_scores(val))


def test_top_k_mean_and_run_lengths():
    from gridhmm.detect import run_lengths, top_k_mean

    s = np.array([[1.0, 5.0, 3.0, 9.0]])
    assert top_k_mean(s, 2)[0] == 7.0
    v = np.array([[1, 1, 1, 2, 2, 3]])
    np.testing.assert_array_equal(run_lengths(v), [[1, 2, 3, 1, 2, 1]])


def test_stuck_sensor_catches_freeze_but_not_spikes():
    from gridhmm.detect import StuckSensorDetector, stuck_limit

    rng = RNG(7)
    clean = rng.normal(size=(10, 180, 3))
    det = StuckSensorDetector()
    limit = stuck_limit(det, clean)
    frozen, _ = inject(clean[0], Attack("freeze", duration=30), rng)
    spiked, _ = inject(clean[1], Attack("spike", magnitude=5.0), rng)
    scores = det.day_scores(np.stack([frozen, spiked]))
    assert scores[0] > limit >= scores[1]


def test_out_of_fold_calibration_scores_every_window_once():
    from gridhmm.detect import SeasonalZDetector, calibrate_oof

    clean = RNG(8).normal(size=(25, 60, 2))
    th, day = calibrate_oof(SeasonalZDetector, clean, target_fpr=0.1, minute_q=0.99, n_folds=5)
    assert day.shape == (25,)
    assert np.isclose((day > th.day).mean(), 0.08, atol=0.05)
