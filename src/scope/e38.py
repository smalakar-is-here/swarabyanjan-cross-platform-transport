"""E38: hyperparameter sensitivity of the TF-IDF adaptation baselines (reviewer question: are the RQ4 negatives
an artefact of untuned baselines?).

Same LOEO targets, cross-cell text dedup, cluster-grouped 10% validation split, temperature fit and metric code as
train_cpu.run_loeo / run_shift_baselines. Grids:
  source_only, pooled_erm   L2 strength C in {0.25, 1, 4}
  group_dro                 eta in {0.1, 0.3, 1, 3, 10} (5 rounds, C = 1); eta = 1 is the E10 setting
  iw_source, iw_pooled      clip in {[0.2,5], [0.1,10], [0.05,20], [0.01,100]}; [0.1,10] is the E16 setting
Selection without target labels ("deployable"): validation NLL on the training pool's held-out split; for group_dro
the worst-environment validation NLL (Sagawa et al., 2020, select by worst-group validation). Selection with target
labels ("oracle"): the configuration with the highest target AUROC, an upper bound on what tuning can achieve.
The default configurations (C = 1, eta = 1, clip [0.1,10]) reproduce E10/E16 and are checked against them.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupShuffleSplit
from . import metrics as M
from .train_cpu import TARGETS, featurizer, fit_temperature, fit_group_dro
from sklearn.linear_model import LogisticRegression

C_GRID = (0.25, 1.0, 4.0)
ETA_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
CLIP_GRID = ((0.2, 5.0), (0.1, 10.0), (0.05, 20.0), (0.01, 100.0))
DEFAULT = {"source_only": "C=1", "pooled_erm": "C=1", "group_dro": "eta=1", "iw_source": "clip=0.1-10", "iw_pooled": "clip=0.1-10"}


def _lr(X, y, C=1.0, w=None, seed=0):
    return LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=seed).fit(X, y, sample_weight=w)


def raw_density_ratio(Xtr, Xte, seed, folds=5):
    """train_cpu.density_ratio_weights before clipping and normalisation (same folds, same classifier), so that
    each clip in CLIP_GRID is applied to the raw ratio exactly as in E16."""
    import scipy.sparse as sp
    from sklearn.model_selection import StratifiedKFold
    X = sp.vstack([Xtr, Xte]).tocsr(); d = np.r_[np.zeros(Xtr.shape[0]), np.ones(Xte.shape[0])]
    s = np.empty(len(d))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, d):
        s[b] = _lr(X[a], d[a], seed=seed).predict_proba(X[b])[:, 1]
    s = np.clip(s[: Xtr.shape[0]], 1e-6, 1 - 1e-6)
    return s / (1 - s) * (Xtr.shape[0] / Xte.shape[0])


def _clipw(w_raw, clip):
    w = np.clip(w_raw, *clip)
    return w / w.mean()


def run_cell(pool, lab, tgt, seed):
    """All configurations for one (label, target, seed). Returns (rows, {(protocol, config): p_test})."""
    ycol = "y_r6" if lab == "r6" else "y_al"
    test = pool[pool.env == tgt]; y = test[ycol].to_numpy()
    rows, preds = [], {}
    for base in ("source", "pooled"):
        train = pool[pool.env == "banglabait:news"] if base == "source" else pool[pool.env != tgt]
        train = train[~train.normalized_title_sha256.isin(test.normalized_title_sha256)]
        fit_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed).split(train, groups=train.cluster_id))
        tr, va = train.iloc[fit_i], train.iloc[val_i]
        feats = featurizer(); Xtr = feats.fit_transform(tr.title); Xva = feats.transform(va.title); Xte = feats.transform(test.title)
        ytr, yva = tr[ycol].to_numpy(), va[ycol].to_numpy(); env_va = va.env.to_numpy()

        def record(proto, cfg, clf):
            T = fit_temperature(clf.decision_function(Xva), yva)
            pva = expit(clf.decision_function(Xva) / T); p = expit(clf.decision_function(Xte) / T)
            worst = max(M.nll(yva[env_va == e], pva[env_va == e]) for e in np.unique(env_va))
            r = M.all_metrics(y, p, hard=y)
            r.update(label=lab, target=tgt, seed=seed, protocol=proto, config=cfg, default=(DEFAULT[proto] == cfg),
                     val_nll=M.nll(yva, pva), val_worst_env_nll=worst)
            rows.append(r); preds[(proto, cfg)] = p

        erm = "source_only" if base == "source" else "pooled_erm"
        for c in C_GRID:
            record(erm, f"C={c:g}", _lr(Xtr, ytr, C=c, seed=seed))
        if base == "pooled":
            for eta in ETA_GRID:
                clf, _ = fit_group_dro(Xtr, ytr, tr.env.to_numpy(), seed, rounds=5, eta=eta)
                record("group_dro", f"eta={eta:g}", clf)
        w_raw = raw_density_ratio(Xtr, Xte, seed)
        for clip in CLIP_GRID:
            record(f"iw_{base}", f"clip={clip[0]:g}-{clip[1]:g}", _lr(Xtr, ytr, w=_clipw(w_raw, clip), seed=seed))
    return rows, preds


def select(res: pd.DataFrame) -> pd.DataFrame:
    """Per (label, target, protocol): default, deployable-selected and oracle-selected configuration
    (selection on seed-averaged criteria, so one configuration per cell)."""
    m = res.groupby(["label", "target", "protocol", "config"]).mean(numeric_only=True).reset_index()
    out = []
    for (lab, tgt, proto), g in m.groupby(["label", "target", "protocol"]):
        crit = "val_worst_env_nll" if proto == "group_dro" else "val_nll"
        out += [{"label": lab, "target": tgt, "protocol": proto, "rule": "default", "config": DEFAULT[proto]},
                {"label": lab, "target": tgt, "protocol": proto, "rule": "deployable", "config": g.loc[g[crit].idxmin(), "config"]},
                {"label": lab, "target": tgt, "protocol": proto, "rule": "oracle", "config": g.loc[g.auroc.idxmax(), "config"]}]
    return pd.DataFrame(out)


def paired_boot(y, clusters, pa, pb, rng, B=1000):
    """AUROC(a) - AUROC(b), seed-averaged; pa, pb: arrays [seeds, n]. Percentile cluster bootstrap, two-sided p."""
    d0 = float(np.mean([M.auroc(y, a) - M.auroc(y, b) for a, b in zip(pa, pb)]))
    gi = pd.Series(np.arange(len(y))).groupby(clusters).indices; cl = np.array(list(gi))
    ds = []
    for _ in range(B):
        idx = np.concatenate([gi[c] for c in rng.choice(cl, len(cl))])
        if np.unique(y[idx]).size < 2:
            continue
        ds.append(np.mean([M.auroc(y[idx], a[idx]) - M.auroc(y[idx], b[idx]) for a, b in zip(pa, pb)]))
    ds = np.asarray(ds)
    p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), p, len(ds)
