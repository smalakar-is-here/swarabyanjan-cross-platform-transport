"""Dawid-Skene (src/scope/e27.py) recovers known annotator rates and labels on synthetic data."""
import numpy as np
from scope import e27


def _sim(n=3000, seed=0):
    rng = np.random.default_rng(seed); grp = rng.choice(["a", "b"], n); prev = np.where(grp == "a", .2, .6)
    y = (rng.random(n) < prev).astype(float)
    se, sp = np.array([.95, .8, .7]), np.array([.3, .85, .75])  # rater 0 liberal, like a drifting annotator
    R = np.where(y[:, None] == 1, rng.random((n, 3)) < se, rng.random((n, 3)) > sp).astype(float)
    R[rng.random((n, 3)) < .01] = np.nan
    return R, grp, y, se, sp


def test_recovers_rates_and_prevalence():
    R, grp, y, se, sp = _sim()
    gold = np.where(np.arange(len(y)) < 100, y, np.nan)
    f = e27.dawid_skene(R, grp, gold)
    assert np.allclose(f["sens"], se, atol=.05) and np.allclose(f["spec"], sp, atol=.05)
    assert abs(f["prev"]["a"] - .2) < .04 and abs(f["prev"]["b"] - .6) < .04
    assert np.all(f["posterior"][:100] == y[:100])  # anchored items keep their gold label


def test_beats_majority_with_a_liberal_rater():
    R, grp, y, *_ = _sim(seed=1)
    maj = (np.nansum(R, 1) * 2 > np.sum(~np.isnan(R), 1)).astype(float)
    ds = e27.dawid_skene(R, grp)["posterior"] > .5
    assert np.mean(ds == y) > np.mean(maj == y)


def test_crossfit_never_uses_own_gold_label():
    R, grp, y, *_ = _sim(n=600, seed=2)
    gold = np.where(np.arange(len(y)) < 50, y, np.nan)
    oof = e27.ds_gold_crossfit(R, grp, gold)
    assert np.all(~np.isnan(oof[:50])) and np.all(np.isnan(oof[50:]))
    assert not np.all(np.isin(oof[:50], [0.0, 1.0]))  # scored, not copied
