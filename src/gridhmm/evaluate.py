"""The full experiment: fit, select, calibrate, attack the test set and measure.

Data use is strictly separated:

* training windows (90 Fridays) fit the HMMs and the baselines' statistics;
* validation windows (20 held-out training Fridays) choose K;
* thresholds come from out-of-fold scores on all 110 training-period windows (5-fold);
* test windows (44 Fridays in 2009) are only scored, never used to tune anything.
"""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from gridhmm.config import ALL_FEATURES, Config
from gridhmm.data import Split, load, prepare
from gridhmm.detect import (
    ATTACKS,
    MAGNITUDE_ATTACKS,
    Attack,
    CombinedDetector,
    Detector,
    HMMDetector,
    SeasonalZDetector,
    StuckSensorDetector,
    Thresholds,
    ZScoreDetector,
    calibrate_oof,
    inject,
    inject_original_2024,
    stuck_limit,
)
from gridhmm.features import select_features
from gridhmm.hmm import GaussianHMM
from gridhmm.metrics import average_precision, event_metrics, prf, roc_auc
from gridhmm.select import as_records, choose, fit_grid


def attack_windows(x: np.ndarray, attack: Attack, rng: np.random.Generator, frac: float = 0.5):
    """Attack a random ``frac`` of windows; return (x, day labels (N,), minute labels (N, T))."""
    x = x.copy()
    n = len(x)
    y = np.zeros(n, dtype=bool)
    y[rng.choice(n, size=max(1, round(frac * n)), replace=False)] = True
    labels = np.zeros(x.shape[:2], dtype=bool)
    for i in np.flatnonzero(y):
        x[i], labels[i] = inject(x[i], attack, rng)
    return x, y, labels


def choose_k_by_detection(models: dict[int, GaussianHMM], val: np.ndarray, cfg: Config):
    """Mean validation AUC of each K over ``cfg.selection_attacks``; ties go to the smaller K."""
    scores = {}
    for k, m in models.items():
        det, aucs = HMMDetector(m), []
        for kind, mag in cfg.selection_attacks:
            rng = np.random.default_rng(cfg.seed + 1000)
            for _ in range(cfg.selection_trials):
                x, y, _ = attack_windows(val, Attack(kind, magnitude=mag,
                                                     duration=cfg.attack_duration), rng)
                aucs.append(roc_auc(y, det.day_scores(x)))
        scores[k] = float(np.mean(aucs))
    best = max(scores.values())
    chosen = min(k for k, s in scores.items() if s >= best - 0.005)
    return chosen, scores


@dataclass
class Suite:
    detectors: dict[str, Detector]
    thresholds: dict[str, Thresholds]


def build_detectors(model: GaussianHMM, split: Split, cfg: Config) -> Suite:
    """Detectors fitted on the training windows, with out-of-fold calibrated thresholds."""
    hmm = HMMDetector(model)
    stuck = StuckSensorDetector()
    clean = np.concatenate([split.train.x, split.val.x])
    limit = stuck_limit(stuck, clean)
    dets = {
        "HMM": hmm,
        "seasonal z-score": SeasonalZDetector(split.train.x),
        "z-score": ZScoreDetector(),
        "stuck sensor": stuck,
        "HMM + stuck sensor": CombinedDetector(hmm, stuck, limit),
    }

    def make_hmm(tr):
        return HMMDetector(GaussianHMM(model.n_states, min_var=cfg.min_var, max_iter=cfg.max_iter,
                                       tol=cfg.tol, n_restarts=cfg.n_restarts,
                                       seed=cfg.seed).fit(tr))

    makers = {"HMM": make_hmm, "seasonal z-score": SeasonalZDetector,
              "z-score": lambda tr: ZScoreDetector()}
    th = {name: calibrate_oof(make, clean, cfg.target_fpr, cfg.minute_quantile,
                              seed=cfg.seed)[0] for name, make in makers.items()}
    th["stuck sensor"] = Thresholds(day=limit, minute=limit)
    th["HMM + stuck sensor"] = th["HMM"]
    return Suite(dets, th)


def score_trial(suite: Suite, x, y, labels) -> dict[str, dict]:
    out = {}
    for name, det in suite.detectors.items():
        th = suite.thresholds[name]
        day = det.day_scores(x)
        minute = det.minute_scores(x)
        res = {"auc": roc_auc(y, day), "ap": average_precision(y, day)}
        res.update({k: v for k, v in prf(y, day > th.day).items() if k in
                    ("precision", "recall", "f1", "fpr")})
        res.update(event_metrics(labels, minute > th.minute))
        out[name] = res
    return out


def sweep(suite: Suite, test: np.ndarray, cfg: Config) -> pd.DataFrame:
    rows = []
    for kind in ATTACKS:
        if kind in MAGNITUDE_ATTACKS:
            settings = [Attack(kind, magnitude=m, duration=cfg.attack_duration)
                        for m in cfg.magnitudes]
        else:
            settings = [Attack(kind, duration=d) for d in cfg.durations]
        for attack in settings:
            key = f"{attack.kind}:{attack.magnitude}:{attack.duration}".encode()
            rng = np.random.default_rng([cfg.seed, zlib.crc32(key)])
            for trial in range(cfg.n_trials):
                x, y, labels = attack_windows(test, attack, rng)
                for name, res in score_trial(suite, x, y, labels).items():
                    rows.append({"attack": kind, "magnitude": attack.magnitude,
                                 "duration": attack.duration, "trial": trial,
                                 "detector": name, **res})
    return pd.DataFrame(rows)


def summarize(trials: pd.DataFrame, cfg: Config) -> dict:
    """Mean and sd over trials at the headline setting of each attack."""
    out = {}
    for kind in ATTACKS:
        if kind in MAGNITUDE_ATTACKS:
            sel = trials[(trials.attack == kind) & (trials.magnitude == cfg.headline_magnitude)]
        else:
            sel = trials[(trials.attack == kind) & (trials.duration == cfg.headline_duration)]
        g = sel.drop(columns=["attack", "magnitude", "duration", "trial"]).groupby("detector")
        mean, sd = g.mean(), g.std()
        out[kind] = {d: {m: {"mean": float(mean.loc[d, m]), "sd": float(sd.loc[d, m])}
                         for m in mean.columns} for d in mean.index}
    return out


def reproduce_2024(model: GaussianHMM, suite: Suite, test: np.ndarray, cfg: Config) -> dict:
    """Re-run the 2024 experiment (1/2/3% of points x U(2,5)) with the calibrated detector."""
    hmm, th = suite.detectors["HMM"], suite.thresholds["HMM"]
    n_obs = test.shape[0] * test.shape[1]
    out = {"clean": {"loglik_per_reading": model.score(test) / n_obs,
                     "days_flagged": float((hmm.day_scores(test) > th.day).mean())}}
    for frac in (0.01, 0.02, 0.03):
        x = inject_original_2024(test, frac, np.random.default_rng(123))
        out[f"{round(frac * 100)}%"] = {
            "loglik_per_reading": model.score(x) / n_obs,
            "days_flagged": float((hmm.day_scores(x) > th.day).mean()),
        }
    return out


def case_study(model: GaussianHMM, suite: Suite, split: Split, cfg: Config) -> dict:
    """One attacked test day of each kind, with everything the dashboard draws."""
    out = {}
    rng = np.random.default_rng(cfg.seed)
    day = int(np.argsort(suite.detectors["HMM"].day_scores(split.test.x))[len(split.test) // 2])
    for kind in ATTACKS:
        attack = Attack(kind, magnitude=cfg.headline_magnitude, duration=cfg.headline_duration)
        x, label = inject(split.test.x[day], attack, rng)
        det = suite.detectors["HMM + stuck sensor"]
        minute = det.minute_scores(x[None])[0]
        path, _ = model.viterbi(x[None])
        out[kind] = {
            "date": str(split.test.dates[day]),
            "minutes": [t.strftime("%H:%M") for t in split.test.minutes],
            "clean_raw": split.scaler.inverse(split.test.x[day]).tolist(),
            "attacked_raw": split.scaler.inverse(x).tolist(),
            "label": label.tolist(),
            "hmm_minute_score": suite.detectors["HMM"].minute_scores(x[None])[0].tolist(),
            "flag": (minute > suite.thresholds["HMM + stuck sensor"].minute).tolist(),
            "minute_threshold": suite.thresholds["HMM"].minute,
            "viterbi": path[0].tolist(),
        }
    return out


def timeline(suite: Suite, split: Split, cfg: Config) -> dict:
    """One trial over the whole test period: which days were attacked and which were flagged."""
    rng = np.random.default_rng(cfg.seed + 99)
    kinds = rng.choice(ATTACKS, size=len(split.test))
    x = split.test.x.copy()
    y = rng.random(len(x)) < 0.5
    for i in np.flatnonzero(y):
        x[i], _ = inject(x[i], Attack(str(kinds[i]), magnitude=cfg.headline_magnitude,
                                      duration=cfg.headline_duration), rng)
    det, th = suite.detectors["HMM + stuck sensor"], suite.thresholds["HMM + stuck sensor"]
    score = det.day_scores(x)
    return {
        "dates": [str(d) for d in split.test.dates],
        "attacked": y.tolist(),
        "attack": [str(k) if a else "" for k, a in zip(kinds, y, strict=True)],
        "score": np.minimum(score, det.hmm.day_scores(x).max() * 1.2).tolist(),
        "flagged": (score > th.day).tolist(),
        "threshold": th.day,
    }


def model_to_dict(m: GaussianHMM, split: Split) -> dict:
    return {
        "n_states": m.n_states,
        "startprob": m.startprob.tolist(),
        "transmat": m.transmat.tolist(),
        "means_standardized": m.means.tolist(),
        "vars_standardized": m.vars.tolist(),
        "means_raw": split.scaler.inverse(m.means).tolist(),
        "scaler_mean": split.scaler.mean.tolist(),
        "scaler_std": split.scaler.std.tolist(),
        "features": list(split.scaler.columns),
    }


def run(cfg: Config, log=print) -> dict:
    t0 = time.perf_counter()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load(cfg.data_path, cfg.cache_dir)
    split = prepare(df, cfg)
    log(f"windows: train {len(split.train)}, validation {len(split.val)}, test {len(split.test)}")

    train_rows = df.loc[: cfg.train_end, list(ALL_FEATURES)].to_numpy()
    chosen_features, ranking = select_features(train_rows, ALL_FEATURES, k=len(cfg.features))

    log(f"fitting K in {cfg.state_grid} ({cfg.n_restarts} restarts each)...")
    grid, models = fit_grid(split.train.x, split.val.x, cfg)
    bic_k = choose(grid)
    k, k_scores = choose_k_by_detection(models, split.val.x, cfg)
    model = models[k]
    log(f"K by validation detection AUC: {k} (BIC would pick {bic_k})")

    suite = build_detectors(model, split, cfg)
    clean_fpr = {n: float((d.day_scores(split.test.x) > suite.thresholds[n].day).mean())
                 for n, d in suite.detectors.items()}

    log(f"attack sweep: {cfg.n_trials} trials per setting...")
    trials = sweep(suite, split.test.x, cfg)
    trials.to_csv(out_dir / "trials.csv", index=False)

    results = {
        "config": cfg.to_dict(),
        "data": {
            "rows": int(len(df)),
            "first": str(df.index[0]),
            "last": str(df.index[-1]),
            "windows": {"train": len(split.train), "val": len(split.val), "test": len(split.test)},
            "window_minutes": int(split.train.x.shape[1]),
        },
        "pca": {"ranking": ranking, "greedy_selection": chosen_features,
                "used_features": list(cfg.features)},
        "model_selection": {"grid": as_records(grid), "bic_choice": bic_k,
                            "detection_auc": {str(a): b for a, b in k_scores.items()},
                            "chosen": k},
        "model": model_to_dict(model, split),
        "thresholds": {n: vars(t) for n, t in suite.thresholds.items()},
        "clean_test_fpr": clean_fpr,
        "headline": summarize(trials, cfg),
        "reproduce_2024": reproduce_2024(model, suite, split.test.x, cfg),
        "case_study": case_study(model, suite, split, cfg),
        "timeline": timeline(suite, split, cfg),
        "runtime_seconds": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(results, indent=1, default=float))
    log(f"done in {results['runtime_seconds']}s -> {out_dir / 'metrics.json'}")
    return results


def quick_config(cfg: Config) -> Config:
    """A small run for CI: fewer states, restarts and trials."""
    return replace(cfg, state_grid=(2, 4), n_restarts=1, n_trials=3, selection_trials=3,
                   magnitudes=(1.0, 3.0), durations=(10, 30))
