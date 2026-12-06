import numpy as np
from sklearn.decomposition import PCA

from gridhmm.features import pca, rank_features, select_features


def test_pca_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 5)) @ rng.normal(size=(5, 5))
    ours = pca(x, tuple("abcde"))
    z = (x - x.mean(0)) / x.std(0, ddof=1)
    ref = PCA().fit(z)
    np.testing.assert_allclose(ours.explained_ratio, ref.explained_variance_ratio_, rtol=1e-10)
    np.testing.assert_allclose(np.abs(ours.components), np.abs(ref.components_), atol=1e-8)
    assert ours.cumulative[-1] == 1.0 or abs(ours.cumulative[-1] - 1.0) < 1e-12


def test_selection_skips_near_duplicates():
    rng = np.random.default_rng(1)
    a = rng.normal(size=2000)
    b = a + rng.normal(scale=0.01, size=2000)  # near copy of a
    c = rng.normal(size=2000)
    d = 0.5 * a + rng.normal(size=2000)
    x = np.column_stack([a, b, c, d])
    chosen, ranking = select_features(x, ("a", "b", "c", "d"), k=2)
    assert len(ranking) == 4
    assert not {"a", "b"} <= set(chosen)


def test_rank_scores_are_sorted():
    rng = np.random.default_rng(2)
    res = pca(rng.normal(size=(300, 4)), ("w", "x", "y", "z"))
    scores = [s for _, s in rank_features(res)]
    assert scores == sorted(scores, reverse=True)
