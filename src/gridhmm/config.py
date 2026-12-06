"""Experiment settings. The defaults mirror the 2024 R project so the results are comparable."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

ALL_FEATURES = (
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
)

# The three features the 2024 team picked from its PCA loadings.
ORIGINAL_FEATURES = ("Global_active_power", "Global_reactive_power", "Sub_metering_3")


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("TermProjectData.txt")
    cache_dir: Path = Path(".cache")
    out_dir: Path = Path("results")

    # Observation window: Friday, (06:00, 09:00], i.e. 180 one-minute readings per day.
    weekday: int = 4
    start: str = "06:00"
    end: str = "09:00"

    # Train on everything up to this date (110 Fridays), test on the rest (44 Fridays).
    train_end: str = "2009-01-24"
    # N training windows, spread evenly over the period, calibrate thresholds and are never fitted.
    val_windows: int = 20

    features: tuple[str, ...] = ORIGINAL_FEATURES
    z_clip: float = 3.0  # training rows with |z| above this are ignored when fitting the scaler

    state_grid: tuple[int, ...] = (2, 3, 4, 5, 6, 8, 10, 12)
    n_restarts: int = 5
    max_iter: int = 300
    tol: float = 1e-6  # stop when mean log-likelihood per reading improves by less than this
    min_var: float = 1e-2  # variance floor (standardized units), stops states collapsing

    # Evaluation
    target_fpr: float = 0.05  # day-level threshold = (1 - target_fpr) quantile of validation scores
    minute_quantile: float = 0.995
    n_trials: int = 30
    magnitudes: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
    seed: int = 7

    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in d.items()}
