"""E33: audit diagnostics requested in review round 4.

(a) Per-level audit label rates against the news level link g_hat: a direct test of Assumption 2 (level-link
    transport) in each audit block, because the audit sample is stratified by rubric level.
(b) Stratified design-bootstrap percentile intervals for the difference-estimator AUROC (replaces the
    linearised Wald interval, which leaves [0, 1] at few positives).
(c) A same-rater source reference: each scorer's AUROC on the hidden gold anchors (news items with BanglaBait
    labels) under the same label construction as the target block, so that target-minus-reference compares like
    with like (rater error affects both sides).
Pure functions; the driver is scope.run.E33.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata, chi2


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (float(c - h), float(c + h))


def level_rate_test(y: np.ndarray, L: np.ndarray, g: np.ndarray) -> dict:
    """y: binary labels of the sampled items of one block; L: their rubric level; g: level link (index = level).
    Likelihood-ratio (G) test of H0: P(y=1 | L=l) = g[l] for every sampled level, df = number of levels."""
    G = 0.0; levels = sorted(np.unique(L)); out = {}
    for l in levels:
        yl = y[L == l]; n = len(yl); k = float(yl.sum()); p0 = float(np.clip(g[l], 1e-6, 1 - 1e-6))
        ph = k / n
        for kk, pp, q in ((k, ph, p0), (n - k, 1 - ph, 1 - p0)):
            if kk > 0:
                G += 2 * kk * np.log(pp / q)
        lo, hi = wilson(k, n)
        out[l] = {"n": n, "k": k, "rate": ph, "lo": lo, "hi": hi, "g": p0,
                  "logit_shift": float(np.log((k + .5) / (n - k + .5)) - np.log(p0 / (1 - p0)))}
    return {"levels": out, "G": float(G), "df": len(levels), "p": float(chi2.sf(G, len(levels)))}


def stratum_counts(strata: np.ndarray, B: int, rng) -> np.ndarray:
    """B x n multiplicity matrix: within each stratum, n_h draws with replacement from its n_h sampled items."""
    W = np.zeros((B, len(strata)))
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s); nh = len(idx)
        W[:, idx] = rng.multinomial(nh, np.full(nh, 1 / nh), size=B)
    return W


def diff_auroc_boot(p: np.ndarray, h: np.ndarray, samp_pos: np.ndarray, y_s: np.ndarray, w_s: np.ndarray,
                    W: np.ndarray) -> tuple[float, np.ndarray]:
    """Difference-estimator AUROC (paper Eq. 8) and its design-bootstrap replicates.
    p, h: scores and working-model predictions on the whole block population (N); samp_pos: positions of the
    sampled items in the population; y_s: their labels; w_s: their inverse inclusion probabilities; W: B x n
    multiplicities from stratum_counts (row sums equal n within each stratum)."""
    N = len(p); c = rankdata(p) - 0.5
    r = (y_s - h[samp_pos]) * w_s
    S0, T0 = h.sum(), (h * c).sum()
    S = S0 + r.sum(); T = T0 + (r * c[samp_pos]).sum()
    est = (T - S * S / 2) / (S * (N - S))
    Sb = S0 + W @ r; Tb = T0 + W @ (r * c[samp_pos])
    return float(est), (Tb - Sb * Sb / 2) / (Sb * (N - Sb))


def weighted_auroc_boot(y: np.ndarray, p: np.ndarray, W: np.ndarray) -> tuple[float, np.ndarray]:
    """AUROC of p against binary y on a small item set, and its bootstrap replicates for multiplicity rows W."""
    pos, neg = y == 1, y == 0
    K = (p[pos][:, None] > p[neg][None, :]) + 0.5 * (p[pos][:, None] == p[neg][None, :])
    est = float(K.mean())
    wp, wn = W[:, pos], W[:, neg]
    num = np.einsum("bi,ij,bj->b", wp, K, wn); den = wp.sum(1) * wn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return est, np.where(den > 0, num / den, np.nan)


def boot_p(d: np.ndarray) -> float:
    """Two-sided bootstrap p-value for H0: E[d] = 0 from replicates d."""
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))) if len(d) else np.nan


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj
