import numpy as np
import pandas as pd
import pytest

from gridhmm.config import ALL_FEATURES, Config
from gridhmm.data import Scaler, load, make_windows, prepare


def _frame(days=21, start="2008-01-01"):
    idx = pd.date_range(start, periods=days * 1440, freq="min", name="timestamp")
    rng = np.random.default_rng(0)
    data = rng.normal(size=(len(idx), len(ALL_FEATURES))).astype("float32")
    return pd.DataFrame(data, index=idx, columns=list(ALL_FEATURES))


def _write_csv(df, path):
    out = df.copy()
    out.insert(0, "Time", out.index.strftime("%H:%M:%S"))
    out.insert(0, "Date", out.index.strftime("%d/%m/%Y"))
    out.to_csv(path, index=False, na_rep="NA")


def test_load_interpolates_and_fills_gaps(tmp_path):
    df = _frame(days=2)
    df.iloc[10, 0] = np.nan
    expected = (df.iloc[9, 0] + df.iloc[11, 0]) / 2
    df = df.drop(df.index[100])  # a missing minute
    _write_csv(df, tmp_path / "d.txt")
    out = load(tmp_path / "d.txt", cache_dir=tmp_path / "c")
    assert len(out) == 2 * 1440
    assert not out.isna().any().any()
    assert out.iloc[10, 0] == pytest.approx(expected, abs=1e-5)
    # the second call is served from the Parquet cache and is identical
    assert list((tmp_path / "c").glob("*.parquet"))
    pd.testing.assert_frame_equal(out, load(tmp_path / "d.txt", cache_dir=tmp_path / "c"),
                                  check_freq=False)


def test_make_windows_shape_and_order():
    df = _frame(days=21)
    w = make_windows(df, ("Voltage",), weekday=4, start="06:00", end="09:00")
    assert w.x.shape == (3, 180, 1)
    assert all(pd.Timestamp(d).day_of_week == 4 for d in w.dates)
    first = df.loc[f"{pd.Timestamp(w.dates[0]).date()} 06:01":, "Voltage"].to_numpy()[:180]
    np.testing.assert_allclose(w.x[0, :, 0], first)
    assert w.minutes[0].strftime("%H:%M") == "06:01"
    assert w.minutes[-1].strftime("%H:%M") == "09:00"


def test_make_windows_drops_incomplete_days():
    df = _frame(days=14).drop(pd.Timestamp("2008-01-04 07:00"))
    w = make_windows(df, ("Voltage",), weekday=4, start="06:00", end="09:00")
    assert len(w) == 1


def test_scaler_ignores_outliers_and_uses_train_only():
    rng = np.random.default_rng(1)
    x = rng.normal(5.0, 2.0, size=(5000, 1))
    x[:10] = 1e6
    df = pd.DataFrame(x, columns=["a"])
    s = Scaler.fit(df, ("a",), z_clip=3.0)
    assert s.mean[0] == pytest.approx(5.0, abs=0.1)
    assert s.std[0] == pytest.approx(2.0, abs=0.1)
    np.testing.assert_allclose(s.inverse(s.transform(x)), x)


def test_prepare_split_has_no_overlap():
    df = _frame(days=7 * 30, start="2008-09-01")
    cfg = Config(train_end="2009-01-24", val_windows=4, features=("Voltage", "Sub_metering_3"))
    sp = prepare(df, cfg)
    assert sp.test.dates.min() > np.datetime64("2009-01-24")
    assert sp.train.dates.max() <= np.datetime64("2009-01-24")
    assert len(sp.val) == 4
    assert not set(sp.val.dates) & set(sp.train.dates)
    assert sp.train.x.shape[1:] == (180, 2)
