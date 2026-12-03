import numpy as np
from scipy.stats import rankdata
from scope import e33, e21, linking
from scope import metrics as M


def _toy(seed=0, N=600, n_per=20):
    rng = np.random.default_rng(seed)
    L = rng.integers(0, 4, N); z = rng.normal(L - 1.5, 1.0); p = 1 / (1 + np.exp(-z))
    y_all = (rng.random(N) < 1 / (1 + np.exp(-(z + 0.3)))).astype(float)
    h = 1 / (1 + np.exp(-z))
    inv = L.copy(); Nh = np.array([(L == l).sum() for l in range(4)]); nh = np.full(4, n_per)
    s = np.zeros(N, bool)
    for l in range(4):
        s[rng.choice(np.flatnonzero(L == l), n_per, replace=False)] = True
    pi = (nh / Nh)[inv]
    return p, h, y_all, s, pi, inv, Nh, nh, L, z


def test_diff_auroc_matches_e21_point_estimate():
    p, h, y, s, pi, inv, Nh, nh, L, z = _toy()
    ref = e21.estimate(np.where(s, y, 0.0), p, L, z, h, s, pi, inv, Nh, nh)["diff"][0]
    pos = np.flatnonzero(s)
    est, bt = e33.diff_auroc_boot(p, h, pos, y[pos], 1 / pi[pos], np.ones((3, len(pos))))
    assert abs(est - ref) < 1e-12 and np.allclose(bt, ref)


def test_bootstrap_resamples_within_strata_and_covers():
    p, h, y, s, pi, inv, Nh, nh, L, z = _toy(1)
    pos = np.flatnonzero(s); rng = np.random.default_rng(0)
    W = e33.stratum_counts(inv[pos], 500, rng)
    for l in range(4):  # each stratum keeps its sample size in every replicate
        assert np.all(W[:, inv[pos] == l].sum(1) == nh[l])
    est, bt = e33.diff_auroc_boot(p, h, pos, y[pos], 1 / pi[pos], W)
    assert np.nanpercentile(bt, 2.5) < est < np.nanpercentile(bt, 97.5)


def test_weighted_auroc_matches_plain_auroc():
    rng = np.random.default_rng(2); y = (rng.random(50) < .35).astype(float); p = rng.random(50) + .3 * y
    est, bt = e33.weighted_auroc_boot(y, p, np.ones((2, 50)))
    assert abs(est - M.auroc(y, p)) < 1e-12 and np.allclose(bt, est)


def test_level_rate_test_null_and_alternative():
    rng = np.random.default_rng(3); g = np.array([.1, .25, .58, .66]); L = np.repeat(np.arange(4), 400)
    y0 = (rng.random(len(L)) < g[L]).astype(float); y1 = (rng.random(len(L)) < np.array([.1, .8, .58, .66])[L]).astype(float)
    assert e33.level_rate_test(y0, L, g)["p"] > 0.001
    assert e33.level_rate_test(y1, L, g)["p"] < 1e-10


def test_holm():
    assert np.allclose(e33.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
