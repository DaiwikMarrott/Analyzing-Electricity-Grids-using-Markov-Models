"""Loading, cleaning and windowing the minute-level power data with pandas and NumPy.

Differences from the 2024 R code, each fixing a problem listed in the README:

* The scaler is fitted on training rows only, so no test statistics leak into the model.
* Outliers (|z| > ``z_clip``) are left out of the scaler's statistics but never deleted. Deleting
  minutes would break the time order the HMM depends on, and in the test period those minutes are
  the ones a detector should flag.
* The raw text file is parsed once and cached as Parquet. Later runs read the cache.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gridhmm.config import ALL_FEATURES


def _cache_key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:12]


def parse_raw(path: Path) -> pd.DataFrame:
    """Parse the course CSV into a float32 frame on a complete one-minute index."""
    df = pd.read_csv(
        path,
        na_values=["NA", "?", ""],
        dtype={c: "float32" for c in ALL_FEATURES},
    )
    ts = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M:%S")
    df.index = pd.DatetimeIndex(ts, name="timestamp")
    df = df[~df.index.duplicated(keep="first")].sort_index()
    # The file has gaps; put every minute on the grid so windows are contiguous.
    full = pd.date_range(df.index[0], df.index[-1], freq="min", name="timestamp")
    return df.reindex(full)


def load(path: Path, cache_dir: Path | None = None) -> pd.DataFrame:
    """Load the data with missing values linearly interpolated, using a Parquet cache if given."""
    path = Path(path)
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{path.stem}-{_cache_key(path)}.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
    df = parse_raw(path)
    df = df.interpolate(method="linear", limit_direction="both").astype("float32")
    if cache_dir is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df


@dataclass
class Scaler:
    """Standardizer fitted on training data, ignoring rows with any |z| > ``z_clip``."""

    mean: np.ndarray
    std: np.ndarray
    columns: tuple[str, ...]

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: tuple[str, ...], z_clip: float = 3.0) -> Scaler:
        x = df.loc[:, list(columns)].to_numpy(np.float64)
        mu, sd = x.mean(axis=0), x.std(axis=0)
        keep = (np.abs((x - mu) / sd) <= z_clip).all(axis=1)
        x = x[keep]
        return cls(mean=x.mean(axis=0), std=x.std(axis=0), columns=tuple(columns))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std + self.mean


@dataclass
class Windows:
    """Fixed-length daily observation windows, shape (n_days, T, n_features)."""

    x: np.ndarray
    dates: np.ndarray  # datetime64[D], one per window
    minutes: pd.DatetimeIndex  # time of day of each step (taken from the first window)
    columns: tuple[str, ...]

    def __len__(self) -> int:
        return self.x.shape[0]

    def subset(self, idx) -> Windows:
        return Windows(self.x[idx], self.dates[idx], self.minutes, self.columns)


def make_windows(
    df: pd.DataFrame, columns: tuple[str, ...], weekday: int | None, start: str, end: str
) -> Windows:
    """Cut one (start, end] window per matching day and stack them into a 3-D array.

    Vectorized: a boolean mask picks the rows, and since the index is a complete minute grid every
    full day contributes exactly T rows, so a reshape builds the array without a Python loop.
    ``weekday`` uses Monday=0 ... Sunday=6; ``None`` keeps every day.
    """
    idx = df.index
    tod = idx.hour * 60 + idx.minute
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    lo, hi = s.hour * 60 + s.minute, e.hour * 60 + e.minute
    mask = (tod > lo) & (tod <= hi)
    if weekday is not None:
        mask &= idx.day_of_week == weekday
    sub = df.loc[mask, list(columns)]
    days = sub.index.normalize()
    T = hi - lo
    counts = pd.Series(1, index=days).groupby(level=0).size()
    complete = counts.index[counts.to_numpy() == T]
    sub = sub[days.isin(complete)]
    x = sub.to_numpy(np.float64).reshape(len(complete), T, len(columns))
    minutes = sub.index[:T]
    return Windows(x=x, dates=complete.to_numpy().astype("datetime64[D]"), minutes=minutes,
                   columns=tuple(columns))


@dataclass
class Split:
    train: Windows
    val: Windows
    test: Windows
    scaler: Scaler


def prepare(df: pd.DataFrame, cfg) -> Split:
    """Split by date, fit the scaler on the training period, and build standardized windows."""
    train_rows = df.loc[: pd.Timestamp(cfg.train_end) + pd.Timedelta(days=1) - pd.Timedelta("1min")]
    scaler = Scaler.fit(train_rows, cfg.features, cfg.z_clip)
    w = make_windows(df, cfg.features, cfg.weekday, cfg.start, cfg.end)
    w.x = scaler.transform(w.x)
    is_train = w.dates <= np.datetime64(cfg.train_end)
    train_idx = np.flatnonzero(is_train)
    # Validation windows are spread evenly over the training years, so threshold calibration
    # sees every season (the test period runs from January to November).
    pick = np.unique(np.round(np.linspace(0, len(train_idx) - 1, cfg.val_windows)).astype(int))
    val_idx = train_idx[pick]
    fit_idx = np.setdiff1d(train_idx, val_idx)
    return Split(
        train=w.subset(fit_idx),
        val=w.subset(val_idx),
        test=w.subset(np.flatnonzero(~is_train)),
        scaler=scaler,
    )
