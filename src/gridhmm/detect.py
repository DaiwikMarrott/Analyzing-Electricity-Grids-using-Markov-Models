"""Synthetic attacks with ground-truth labels, and the detectors that score them.

All attacks work on standardized windows, so a magnitude of 2.0 means two training standard
deviations. Additive shifts fix the 2024 injection, which multiplied standardized values and so
barely changed readings near the mean and pushed below-average readings further down.

Attack kinds (all modelled on false-data-injection attacks on meters):

``spike``        ``n_spikes`` single minutes of one feature pushed up by ``magnitude``.
``level_shift``  ``duration`` consecutive minutes of one feature biased up by ``magnitude``.
``freeze``       every feature stuck at its last value for ``duration`` minutes (stuck meter, DoS).
``replay``       ``duration`` minutes replaced by the ``duration`` minutes just before them, the way
                 an attacker loops recorded data. Every replayed reading is individually normal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from gridhmm.hmm import GaussianHMM

ATTACKS = ("spike", "level_shift", "freeze", "replay")
MAGNITUDE_ATTACKS = ("spike", "level_shift")


@dataclass(frozen=True)
class Attack:
    kind: str
    magnitude: float = 3.0
    duration: int = 30
    n_spikes: int = 5
    feature: int = 0  # Global_active_power in the default feature order


def inject(window: np.ndarray, attack: Attack, rng: np.random.Generator):
    """Return (attacked copy of a (T, F) window, boolean (T,) label of attacked minutes)."""
    x = window.copy()
    t_len = len(x)
    label = np.zeros(t_len, dtype=bool)
    if attack.kind == "spike":
        idx = rng.choice(t_len, size=attack.n_spikes, replace=False)
        x[idx, attack.feature] += attack.magnitude
        label[idx] = True
        return x, label
    d = attack.duration
    if attack.kind == "replay":
        s = int(rng.integers(d, t_len - d + 1))
        x[s : s + d] = window[s - d : s]
    else:
        s = int(rng.integers(1, t_len - d + 1))
        if attack.kind == "level_shift":
            x[s : s + d, attack.feature] += attack.magnitude
        elif attack.kind == "freeze":
            x[s : s + d] = window[s - 1]
        else:
            raise ValueError(f"unknown attack {attack.kind!r}")
    label[s : s + d] = True
    return x, label


def inject_original_2024(x: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """The 2024 R injection: evenly spaced points of feature 0 multiplied by U(2, 5)."""
    flat = x.reshape(-1, x.shape[-1]).copy()
    n = round(fraction * len(flat))
    step = len(flat) // n
    idx = np.arange(step - 1, len(flat), step)[:n]
    flat[idx, 0] *= rng.uniform(2, 5, size=len(idx))
    return flat.reshape(x.shape)


# --------------------------------------------------------------------------- detectors
TOP_K = 10  # day score = mean of the 10 highest minute scores (chosen on validation windows)


def top_k_mean(minute_scores: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """Mean of each window's ``k`` largest minute scores.

    A plain daily mean dilutes a few attacked minutes among 180 normal ones; a plain max is driven
    by one noisy reading. On validation windows k=10 was the best compromise across attacks.
    """
    k = min(k, minute_scores.shape[1])
    return np.partition(minute_scores, -k, axis=1)[:, -k:].mean(axis=1)


class Detector:
    """Scores windows (higher = more anomalous) at the minute level and the day level."""

    name = "detector"

    def minute_scores(self, x: np.ndarray) -> np.ndarray:  # (N, T)
        raise NotImplementedError

    def day_scores(self, x: np.ndarray) -> np.ndarray:  # (N,)
        return top_k_mean(self.minute_scores(x))


class HMMDetector(Detector):
    """Surprise under the HMM: minute score -log p(x_t | x_1..x_{t-1}).

    The conditional density uses everything seen earlier in the window, so a reading that is normal
    in general but out of place given the household's current state still scores high.
    """

    name = "HMM"

    def __init__(self, model: GaussianHMM):
        self.model = model

    def minute_scores(self, x):
        return -self.model.step_scores(x)


class ZScoreDetector(Detector):
    """Largest |z| over features, using the global training mean and spread."""

    name = "z-score"

    def minute_scores(self, x):
        return np.abs(x).max(axis=-1)


class SeasonalZDetector(Detector):
    """Largest |z| against the training mean and spread for that minute of the window."""

    name = "seasonal z-score"

    def __init__(self, train: np.ndarray):
        self.mu = train.mean(axis=0)
        self.sd = train.std(axis=0) + 1e-6

    def minute_scores(self, x):
        return np.abs((x - self.mu) / self.sd).max(axis=-1)


def run_lengths(v: np.ndarray) -> np.ndarray:
    """For (N, T) values, how many consecutive identical readings end at each minute."""
    same = np.zeros(v.shape, dtype=bool)
    same[:, 1:] = v[:, 1:] == v[:, :-1]
    out = np.zeros(v.shape, dtype=np.int64)
    for t in range(1, v.shape[1]):
        out[:, t] = np.where(same[:, t], out[:, t - 1] + 1, 0)
    return out + 1


class StuckSensorDetector(Detector):
    """Flags a meter that repeats exactly the same reading for longer than ever seen in training.

    Frozen or replayed data is made of individually normal readings, so no likelihood model rates
    it as unlikely (a flat line is, if anything, very likely). Global_active_power is recorded to
    the watt, and in three years of data it never repeats for more than 12 minutes in a row, so a
    longer run is a strong integrity signal. Uses feature 0 only: the reactive power and the
    sub-meter legitimately sit at 0 for hours.
    """

    name = "stuck sensor"

    def __init__(self, feature: int = 0):
        self.feature = feature

    def minute_scores(self, x):
        return run_lengths(x[..., self.feature]).astype(np.float64)

    def day_scores(self, x):
        return self.minute_scores(x).max(axis=1)


class CombinedDetector(Detector):
    """HMM surprise, plus the stuck-sensor rule: flag the day if either one fires."""

    name = "HMM + stuck sensor"

    def __init__(self, hmm: HMMDetector, stuck: StuckSensorDetector, stuck_limit: float):
        self.hmm, self.stuck, self.stuck_limit = hmm, stuck, stuck_limit

    def minute_scores(self, x):
        s = self.hmm.minute_scores(x)
        return np.where(self.stuck.minute_scores(x) > self.stuck_limit, s.max() + 1e3, s)

    def day_scores(self, x):
        s = self.hmm.day_scores(x)
        return np.where(self.stuck.day_scores(x) > self.stuck_limit, s + 1e6, s)


@dataclass
class Thresholds:
    day: float
    minute: float


def calibrate(det: Detector, val: np.ndarray, target_fpr: float, minute_q: float) -> Thresholds:
    """Thresholds from clean validation windows only: no labels or test data are used."""
    if isinstance(det, StuckSensorDetector):
        raise TypeError("use stuck_limit(): the rule's limit is the longest run seen in training")
    return Thresholds(
        day=float(np.quantile(det.day_scores(val), 1 - target_fpr)),
        minute=float(np.quantile(det.minute_scores(val), minute_q)),
    )


def calibrate_oof(
    make: Callable[[np.ndarray], Detector],
    clean: np.ndarray,
    target_fpr: float,
    minute_q: float,
    n_folds: int = 5,
    seed: int = 0,
) -> tuple[Thresholds, np.ndarray]:
    """Thresholds from out-of-fold scores on clean windows.

    Each fold is scored by a detector built (``make``) from the other folds only, so every window
    is scored by a model that never saw it, exactly like a test window. This uses all ~110
    training-period windows for calibration instead of a 20-window hold-out, which makes the
    95th percentile far less noisy. Returns the thresholds and the out-of-fold day scores.
    """
    folds = np.array_split(np.random.default_rng(seed).permutation(len(clean)), n_folds)
    day = np.empty(len(clean))
    minute = np.empty(clean.shape[:2])
    for f in folds:
        det = make(np.delete(clean, f, axis=0))
        day[f] = det.day_scores(clean[f])
        minute[f] = det.minute_scores(clean[f])
    th = Thresholds(day=float(np.quantile(day, 1 - target_fpr)),
                    minute=float(np.quantile(minute, minute_q)))
    return th, day


def stuck_limit(det: StuckSensorDetector, *clean: np.ndarray) -> float:
    """The longest identical-reading run in the given clean windows: anything longer is flagged."""
    return float(max(det.day_scores(x).max() for x in clean))
