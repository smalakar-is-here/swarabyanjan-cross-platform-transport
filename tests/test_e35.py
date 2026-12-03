import numpy as np
from scope import e35

KINDS = ["bin", "bin", "bin", "bin", "bin", ("ord", 4)]


def _sim(n, rho, gamma=0.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n); q, r = z[:, 0], z[:, 1]
    sig = lambda e: 1 / (1 + np.exp(-e))
    X = np.zeros((n, 6))
    for j in range(1, 5):  # four quality components load on Q
        X[:, j] = rng.random(n) < sig(-0.3 + 1.5 * q)
    cut = np.array([-0.2, 1.0, 2.5]); X[:, 5] = (rng.random((n, 1)) < sig(1.8 * r[:, None] - cut)).sum(1)
    X[:, 0] = rng.random(n) < sig(-0.6 + 1.6 * r + gamma * X[:, 2])  # A loads on R; optional direct effect of item 2
    return X


M1 = [[1]] * 6
M2 = [[0, 1], [1, 0], [1, 0], [1, 0], [1, 0], [0, 1]]


def test_one_factor_data_prefers_m1():
    X = _sim(2500, 1.0 - 1e-9, seed=1)
    m1 = e35.Model(KINDS, M1).fit(X, starts=2); m2 = e35.Model(KINDS, M2).fit(X, starts=2)
    assert m1.bic(len(X)) < m2.bic(len(X)) and m2.rho() > 0.9


def test_two_factor_data_prefers_m2_and_recovers_rho():
    X = _sim(2500, 0.3, seed=2)
    m1 = e35.Model(KINDS, M1).fit(X, starts=2); m2 = e35.Model(KINDS, M2).fit(X, starts=2)
    assert m2.bic(len(X)) < m1.bic(len(X)) - 20 and abs(abs(m2.rho()) - 0.3) < 0.12


def test_direct_effect_recovered_with_se():
    X = _sim(4000, 1.0 - 1e-9, gamma=-1.0, seed=3)
    m = e35.Model(KINDS, M1, direct=[(0, 2)]).fit(X, starts=2)
    g = float(m.th["gam"][0]); se = m.gamma_se(X)[0]
    assert abs(g + 1.0) < 3 * se and se < 0.3
