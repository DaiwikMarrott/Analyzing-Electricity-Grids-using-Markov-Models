"""Checks against the numbers in the submitted 2024 report. Needs TermProjectData.txt."""

from pathlib import Path

import numpy as np
import pytest

from gridhmm.config import ALL_FEATURES, Config
from gridhmm.data import load
from gridhmm.features import pca

pytestmark = pytest.mark.slow
DATA = Path("TermProjectData.txt")


@pytest.fixture(scope="module")
def df():
    if not DATA.exists():
        pytest.skip("TermProjectData.txt not present")
    return load(DATA, Config().cache_dir)


def test_pca_reproduces_report_table_2(df):
    # The R pipeline: z-score filter (|z|<=3) on the full data, then PCA on training rows.
    num = df[list(ALL_FEATURES)]
    z = (num - num.mean()) / num.std()
    train = num[(z.abs() <= 3).all(axis=1)].loc[:"2009-01-24"].to_numpy()
    res = pca(train, ALL_FEATURES)
    report = [0.3679, 0.1788, 0.1391, 0.1096, 0.1017, 0.07583, 0.0271]
    np.testing.assert_allclose(res.explained_ratio, report, atol=6e-4)
    assert round(float(res.cumulative[2]), 4) == 0.6857


def test_quick_pipeline_end_to_end(df, tmp_path):
    from dataclasses import replace

    from gridhmm.evaluate import quick_config, run

    res = run(replace(quick_config(Config()), out_dir=tmp_path), log=lambda *_: None)
    assert (tmp_path / "metrics.json").exists()
    assert set(res["headline"]) == {"spike", "level_shift", "freeze", "replay"}
    assert res["headline"]["freeze"]["stuck sensor"]["auc"]["mean"] > 0.95


def test_dashboard_renders_from_quick_results(df, tmp_path):
    import json
    import shutil
    from dataclasses import replace

    from gridhmm.dashboard import render
    from gridhmm.evaluate import quick_config, run

    run(replace(quick_config(Config()), out_dir=tmp_path), log=lambda *_: None)
    shutil.copy("results/benchmark.json", tmp_path / "benchmark.json")
    out = render(tmp_path, tmp_path / "site")
    page = out.read_text()
    for img in (tmp_path / "site" / "assets").glob("*-light.png"):
        assert f"assets/{img.name}" in page
    assert json.loads((tmp_path / "metrics.json").read_text())["case_study"]
