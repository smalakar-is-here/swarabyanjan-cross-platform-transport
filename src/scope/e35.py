"""E35: one intensity or two targets? Latent-variable models for the anchor indicators (review round 4, R3-O1).

Indicators on the shared headlines: the BanglaBait label A (binary), the four FAST failures of the BanglaClick
rubric (factual, attribution, specificity, tone; binary) and the lure-trigger level (ordinal, 0-3).

Models, fitted by marginal maximum likelihood with Gauss-Hermite quadrature (logistic links):
  M1   one factor; every indicator loads on it. "One clickbait intensity, different cuts, item noise".
  M2   two correlated factors: Q (the four FAST failures) and R (trigger level and A).
  M3   M2 plus a cross-loading of A on Q.
  M1+D_j  M1 plus a direct effect of component j on A (local dependence). Under M1 every component relates to A
       only through the common factor; a negative direct effect means a component moves A in the opposite
       direction to the intensity it measures.
Binary item:  P(x=1 | theta) = sigmoid(c + lambda' theta).
Ordinal item: P(x >= k | theta) = sigmoid(lambda' theta - tau_k), k = 1..K-1, tau increasing.
theta ~ N(0, Sigma) with unit variances (correlation rho = tanh(r) for two factors).
"""
from __future__ import annotations
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def _nodes(K: int, n: int):
    x, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum()
    if K == 1:
        return torch.tensor(x[:, None]), torch.tensor(np.log(w))
    X, Y = np.meshgrid(x, x, indexing="ij"); W = np.outer(w, w)
    return torch.tensor(np.c_[X.ravel(), Y.ravel()]), torch.tensor(np.log(W.ravel()))


class Model:
    """kinds: list of 'bin' or ('ord', n_categories) per item; mask: items x K 0/1 loading pattern;
    direct: list of (target_item, predictor_item) direct effects (target binary, predictor observed 0/1 or ordinal
    dichotomised at >= 1)."""

    def __init__(self, kinds, mask, direct=(), n_nodes=None, prior_sd=3.0, fixed_rho=None):
        """prior_sd: sd of a normal(0, prior_sd) prior on loadings and direct effects (MAP estimation). The rubric
        indicators are near-deterministic functions of one another, so unpenalised ML diverges (Heywood cases);
        a weakly informative prior keeps loadings finite. fixed_rho: fix the factor correlation (profile likelihood)."""
        self.kinds, self.mask = kinds, torch.tensor(np.asarray(mask, float)); self.K = self.mask.shape[1]
        self.direct = list(direct); self.prior_sd = prior_sd; self.fixed_rho = fixed_rho
        self.z, self.logw = _nodes(self.K, n_nodes or (61 if self.K == 1 else 25))

    def penalty(self, th):
        if not self.prior_sd:
            return torch.tensor(0.0)
        return 0.5 * (((th["lam"] * self.mask) ** 2).sum() + (th["gam"] ** 2).sum()) / self.prior_sd ** 2

    def n_params(self):
        p = int(self.mask.sum()) + len(self.direct) + (1 if self.K == 2 else 0)
        for k in self.kinds:
            p += 1 if k == "bin" else k[1] - 1
        return p

    def init(self, rng):
        th = {"lam": torch.tensor(self.mask.numpy() * (0.8 + 0.4 * rng.random(self.mask.shape)), requires_grad=True),
              "c": torch.zeros(len(self.kinds), requires_grad=True),
              "tau": torch.zeros(len(self.kinds), 3, requires_grad=True),
              "gam": torch.zeros(len(self.direct), requires_grad=True), "r": torch.tensor(0.5, requires_grad=True)}
        with torch.no_grad():
            th["tau"][:, 0] = -0.5; th["tau"][:, 1:] = 0.0
        return th

    def rho_t(self, th):
        if self.fixed_rho is not None:
            return torch.tensor(float(self.fixed_rho))
        return 0.995 * torch.tanh(th["r"])

    def _theta(self, th):
        if self.K == 1:
            return self.z
        rho = self.rho_t(th); return torch.stack([self.z[:, 0], rho * self.z[:, 0] + torch.sqrt(1 - rho ** 2) * self.z[:, 1]], 1)

    def item_loglik(self, th, X):
        """n x Q matrix of log p(x_i | theta_q) summed over items."""
        lam = th["lam"] * self.mask; T = self._theta(th) @ lam.T  # Q x J
        out = torch.zeros(X.shape[0], T.shape[0])
        for j, k in enumerate(self.kinds):
            eta = T[:, j][None, :]
            if k == "bin":
                e = eta + th["c"][j]
                for g_, (t_, s_) in enumerate(self.direct):
                    if t_ == j:
                        e = e + th["gam"][g_] * (X[:, s_] >= 1).double()[:, None]
                x = X[:, j][:, None]
                out = out + x * torch.nn.functional.logsigmoid(e) + (1 - x) * torch.nn.functional.logsigmoid(-e)
            else:
                nc = k[1]; tau = torch.cumsum(torch.cat([th["tau"][j, :1], torch.exp(th["tau"][j, 1:nc - 1])]), 0)
                cum = torch.sigmoid(eta[..., None] - tau)  # 1 x Q x (nc-1): P(x >= k)
                ones = torch.ones_like(cum[..., :1]); zeros = torch.zeros_like(ones)
                P = torch.cat([ones, cum], -1) - torch.cat([cum, zeros], -1)  # 1 x Q x nc
                idx = X[:, j].long()
                out = out + torch.log(P[0][:, idx].T.clamp_min(1e-12))
        return out

    def loglik(self, th, X, per_item=False):
        ll = torch.logsumexp(self.item_loglik(th, X) + self.logw[None, :], 1)
        return ll if per_item else ll.sum()

    def fit(self, X, starts=3, seed=0, warm=None, max_iter=300):
        X = torch.as_tensor(np.asarray(X, float)); rng = np.random.default_rng(seed); best = None
        tries = 1 if warm is not None else starts
        for s in range(tries + 3):  # up to three extra random starts replace non-finite fits
            if best is not None and s >= tries:
                break
            th = {k: v.detach().clone().requires_grad_(True) for k, v in warm.items()} if (warm is not None and s == 0) else self.init(rng)
            opt = torch.optim.LBFGS(list(th.values()), max_iter=max_iter, tolerance_grad=1e-9, tolerance_change=1e-12,
                                    line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad(); loss = -self.loglik(th, X) + self.penalty(th); loss.backward(); return loss
            opt.step(closure)
            with torch.no_grad():
                ll = float(self.loglik(th, X)); obj = ll - float(self.penalty(th))
            if np.isfinite(obj) and (best is None or obj > best[0]):
                best = (obj, ll, {k: v.detach().clone() for k, v in th.items()})
        if best is None:
            raise RuntimeError("no finite fit")
        self.obj, self.ll, self.th = best
        return self

    def bic(self, n):
        return -2 * self.ll + self.n_params() * np.log(n)

    def rho(self):
        return float(self.rho_t(self.th)) if self.K == 2 else np.nan

    def loadings(self):
        return (self.th["lam"] * self.mask).numpy()

    def gamma_se(self, X):
        """Wald SE of the direct effects from the observed information (full Hessian over all free parameters)."""
        X = torch.as_tensor(np.asarray(X, float)); keys = list(self.th); shapes = [self.th[k].shape for k in keys]
        flat = torch.cat([self.th[k].reshape(-1) for k in keys])

        def f(v):
            d, i = {}, 0
            for k, sh in zip(keys, shapes):
                n = int(np.prod(sh)) if len(sh) else 1; d[k] = v[i:i + n].reshape(sh); i += n
            return -self.loglik(d, X) + self.penalty(d)
        H = torch.autograd.functional.hessian(f, flat)  # posterior curvature at the MAP estimate
        # drop parameters that do not enter the likelihood (masked loadings, unused thresholds, unused r)
        free = torch.abs(torch.diag(H)) > 1e-10
        Hf = H[free][:, free]; cov = torch.linalg.pinv(Hf)
        idx = torch.arange(len(flat))[free]; off = sum(int(np.prod(s)) if len(s) else 1 for k, s in zip(keys, shapes) if keys.index(k) < keys.index("gam"))
        se = []
        for g_ in range(len(self.direct)):
            pos = (idx == off + g_).nonzero()
            se.append(float(torch.sqrt(cov[pos[0, 0], pos[0, 0]])) if len(pos) else np.nan)
        return np.array(se)
