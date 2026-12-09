"""Experiment runner. Usage:  python -m scope.run E0 E1 E2 E3 E4 E5 E11 E13   (or: all)

Every output is aggregate and text-free; it is written to results/scope_v1/<EXP>/ together with
a manifest (inputs, config hash, versions, wall time).
"""
from __future__ import annotations
import hashlib, json, platform, sys, time
import numpy as np
import pandas as pd
from . import paths, data, construct, decompose, priors, transport, audit, fewcluster
from . import metrics as M

C = paths.CONFIG
OUT = paths.RESULTS
REPO = paths.REPO
DEV = REPO / "data/derived/primary/stage04/DEV_PREDICTIONS.parquet"


def _write(exp, name, obj):
    d = OUT / exp; d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(p, index=False, float_format="%.6g", lineterminator="\n")
    else:
        p.write_text(json.dumps(obj, indent=1, default=float) + "\n", encoding="utf-8")
    return p


def _manifest(exp, t0, extra=None):
    import sklearn, scipy, statsmodels
    m = {"experiment": exp, "scope_version": "1.0.0", "wall_seconds": round(time.time() - t0, 1),
         "config_sha256": hashlib.sha256((REPO / "configs/scope/scope_config.json").read_bytes()).hexdigest(),
         "python": sys.version.split()[0], "platform": platform.platform(),
         "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                      "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
         "outputs": sorted(p.name for p in (OUT / exp).glob("*") if p.name != "MANIFEST.json")}
    if extra:
        m.update(extra)
    _write(exp, "MANIFEST.json", m)


_CACHE = {}


def preds():
    """Frozen R6 predictions (inference only): news clustered by publisher (data.publisher_cluster)."""
    if "df" not in _CACHE:
        df = data.load_predictions(); df["cluster_id"] = df.cluster_id.map(data.publisher_cluster)
        _CACHE["df"] = df
    return _CACHE["df"]


def anchors():
    if "anc" not in _CACHE:
        a = data.anchors(); a["bc_cluster"] = a.bc_cluster.map(data.publisher_cluster)
        _CACHE["anc"] = a
    return _CACHE["anc"]


def inference_pool():
    """training_pool() with publisher clusters for inference (bootstrap, cross-fit folds, design halves).
    Training splits must keep training_pool().cluster_id so that every fitted model is unchanged."""
    p = training_pool().copy(); p["cluster_id"] = p.cluster_id.map(data.publisher_cluster)
    return p


def pi_source():
    dev = pd.read_parquet(DEV)
    return float(dev.drop_duplicates("source_row_id").label.mean())


def add_labels(df, g):
    """y_r6 (R6 label), y_al (anchor-selected hard construct, 1[L>=2]), q_al (soft g(L)).
    Regimes A and C keep their own binary labels for all three columns."""
    df = df.copy()
    df["y_r6"] = df["label"].astype(float)
    lv = df["level"]
    isB = df["regime"] == "B"
    df["y_al"] = df["y_r6"]; df.loc[isB, "y_al"] = (lv[isB] >= 2).astype(float)
    df["q_al"] = df["y_r6"]; df.loc[isB, "q_al"] = g[lv[isB].astype(int).to_numpy()]
    return df


# ---------------------------------------------------------------- E0
def E0():
    t0 = time.time()
    r = pd.DataFrame(paths.verify_restricted()); w = pd.DataFrame(paths.verify_raw())
    _write("E0", "restricted_artifact_status.csv", r[["path", "role", "status", "expected_sha256"]])
    _write("E0", "raw_external_status.csv", w)
    df = preds()
    cells = (df.groupby("env").agg(rows=("row_id", "nunique"), clusters=("cluster_id", "nunique"),
                                   prevalence_r6=("label", "mean")).reset_index())
    _write("E0", "cell_inventory.csv", cells)
    _manifest("E0", t0, {"restricted_verified": int((r.status == "VERIFIED").sum()), "restricted_total": len(r),
                         "raw_verified": int((w.status == "VERIFIED").sum()), "raw_total": len(w)})


# ---------------------------------------------------------------- E1
def E1():
    t0 = time.time(); a = anchors()
    _write("E1", "anchor_crosstab.csv", pd.crosstab(a.bb_label, a.bc_level).reset_index())
    _write("E1", "threshold_agreement.csv", construct.threshold_agreement(a))
    g = construct.linking_function(a)
    bi = construct.bootstrap(a, C["bootstrap_draws"], C["bootstrap_seed"])
    bc = construct.bootstrap(a, C["bootstrap_draws"], C["bootstrap_seed"] + 1, cluster="bc_cluster")
    lk = pd.DataFrame({"level": range(4), "n": [(a.bc_level == l).sum() for l in range(4)],
                       "g_isotonic": g, "ci_item_low": [c[0] for c in bi["g_ci"]], "ci_item_high": [c[1] for c in bi["g_ci"]],
                       "ci_cluster_low": [c[0] for c in bc["g_ci"]], "ci_cluster_high": [c[1] for c in bc["g_ci"]]})
    _write("E1", "linking_function.csv", lk)
    _write("E1", "bootstrap_summary.json", {"item_bootstrap": bi, "publisher_cluster_bootstrap": bc})
    _write("E1", "residual_disagreement_by_rubric.csv", construct.residual_disagreement(a))
    _write("E1", "rubric_logit_HC1.csv", construct.logistic_dimension_model(a))
    # anchor representativeness: model scores of anchor vs non-anchor BanglaClick news items, by level
    df = preds(); bcn = df[(df.env == "banglaclick:news")]
    ah = set(a.normalized_title_sha256)
    bcn = bcn.assign(anchor=bcn.normalized_title_sha256.isin(ah))
    rep = (bcn.groupby(["model", "level", "anchor"]).p_calibrated.agg(["mean", "size"]).reset_index())
    _write("E1", "anchor_representativeness.csv", rep)
    comp = {"anchor_classes": int(len(a)), "banglaclick_news_items": int(bcn.row_id.nunique()),
            "anchor_items_in_banglaclick_news": int(bcn[bcn.anchor].row_id.nunique()),
            "banglabait_splits_of_anchors": a.bb_splits.value_counts().to_dict(),
            "classes_with_inconsistent_bc_level": int((a.bc_level != a.bc_level_min).sum()),
            "prior_audit_reported_classes": 1058,
            "note": "1058 in the 2026-11-26 assessment came from the R6 decontamination file (per-split counts of Stage02-cleaned rows); 1083 here joins all 15,056 raw BanglaBait rows by normalised-title hash."}
    _write("E1", "anchor_summary.json", comp)
    _manifest("E1", t0)


# ---------------------------------------------------------------- E2 (+E6 crossed effects)
def E2(cue_frame=None, tag=""):
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    df = add_labels(preds(), g) if cue_frame is None else cue_frame
    items = df.drop_duplicates("row_id") if cue_frame is None else df
    rng = np.random.default_rng(C["bootstrap_seed"])
    rows = []
    for env in transport.CELL_DESIGN:
        it = items[items.env == env]
        for ycol in ("y_r6", "y_al"):
            if ycol == "y_al" and env in ("banglabait:news", "baitbuster:youtube"):
                continue  # identical to y_r6 for regimes A and C
            for cue in data.CUES:
                c = it[cue] > 0
                bs = transport.cluster_boot(it, ycol, cue, 1000, rng)
                rd, p_wcr = transport.wild_cluster_rd_pvalue(it[ycol], c.astype(float), it.cluster_id, 999, rng)
                rows.append({"env": env, "platform": transport.CELL_DESIGN[env][0], "regime": transport.CELL_DESIGN[env][1],
                             "label": ycol, "cue": cue, "cue_prevalence": float(c.mean()), "prevalence": float(it[ycol].mean()),
                             "log_or": transport.log_or(it[ycol], c), "log_or_lo": float(np.nanpercentile(bs[:, 0], 2.5)),
                             "log_or_hi": float(np.nanpercentile(bs[:, 0], 97.5)), "rd": rd,
                             "rd_lo": float(np.nanpercentile(bs[:, 1], 2.5)), "rd_hi": float(np.nanpercentile(bs[:, 1], 97.5)),
                             "rd_wcr_p": p_wcr, "clusters": int(it.cluster_id.nunique())})
    cell = pd.DataFrame(rows)
    _write("E2" + tag, "cue_association_by_cell.csv", cell)
    # crossed (just-identified) contrasts, per cue, under the aligned label for regime B
    cr = []
    for cue in data.CUES:
        for lab in ("y_r6", "y_al"):
            b = {}
            for env in transport.CELL_DESIGN:
                s = cell[(cell.env == env) & (cell.cue == cue) & (cell.label == (lab if transport.CELL_DESIGN[env][1] == "B" else "y_r6"))]
                b[env] = float(s.log_or.iloc[0])
            e = transport.crossed_effects(b); e.update(cue=cue, regime_B_label=lab); cr.append(e)
    _write("E2" + tag, "crossed_platform_regime_contrasts.csv", pd.DataFrame(cr))
    _manifest("E2" + tag, t0, {"cluster_bootstrap_draws": 1000, "wild_cluster_draws": 999})


# ---------------------------------------------------------------- E3 + E5
def E3():
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    df = add_labels(preds(), g); pi_s = pi_source()
    dev = pd.read_parquet(DEV)
    rows = []
    for (env, m, s), e in df[df.env != "banglabait:news"].groupby(["env", "model", "seed"]):
        d = dev[(dev.model == m) & (dev.seed == s)]
        p = e.p_calibrated.to_numpy()
        est = {"cc": priors.cc(p), "pcc": priors.pcc(p), "bbse": priors.bbse(p, d.p_calibrated, d.label),
               "mlls": priors.mlls_em(p, pi_s)}
        for k, v in est.items():
            rows.append({"env": env, "model": m, "seed": s, "estimator": k, "estimate": v,
                         "true_r6": float(e.y_r6.mean()), "true_aligned_hard": float(e.y_al.mean()),
                         "true_aligned_soft": float(e.q_al.mean())})
    r = pd.DataFrame(rows)
    r["abs_err_r6"] = (r.estimate - r.true_r6).abs(); r["abs_err_aligned"] = (r.estimate - r.true_aligned_hard).abs()
    _write("E3", "prevalence_estimates.csv", r)
    summ = r.groupby(["env", "estimator"])[["estimate", "true_r6", "true_aligned_hard", "abs_err_r6", "abs_err_aligned"]].mean().reset_index()
    _write("E3", "prevalence_estimates_summary.csv", summ)
    _manifest("E3", t0, {"pi_source_dev": pi_s})


def E5():
    """Calibration/adaptation comparison on each target cell (mean over seeds)."""
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    df = add_labels(preds(), g); pi_s = pi_source(); dev = pd.read_parquet(DEV)
    rows = []
    for (env, m, s), e in df.groupby(["env", "model", "seed"]):
        y_sets = {"r6": e.y_r6.to_numpy(), "aligned": e.y_al.to_numpy()}
        d = dev[(dev.model == m) & (dev.seed == s)]
        p_unc, p_ts = e.p_uncalibrated.to_numpy(), e.p_calibrated.to_numpy()
        pi_bbse = priors.bbse(p_ts, d.p_calibrated, d.label); pi_mlls = priors.mlls_em(p_ts, pi_s)
        for lab, y in y_sets.items():
            if lab == "aligned" and not (e.regime.iloc[0] == "B"):
                continue
            variants = {"uncalibrated": p_unc, "temperature_scaled_source": p_ts,
                        "prior_bbse": priors.prior_adjust(p_ts, pi_s, pi_bbse) if np.isfinite(pi_bbse) else p_ts,
                        "prior_mlls": priors.prior_adjust(p_ts, pi_s, pi_mlls),
                        "prior_oracle": priors.prior_adjust(p_ts, pi_s, float(y.mean()))}
            for v, p in variants.items():
                r = M.all_metrics(y, p, hard=y); r.update(env=env, model=m, seed=s, label=lab, method=v); rows.append(r)
    res = pd.DataFrame(rows)
    _write("E5", "calibration_adaptation_by_seed.csv", res)
    num = [c for c in res.columns if c not in ("env", "model", "seed", "label", "method")]
    _write("E5", "calibration_adaptation_summary.csv", res.groupby(["env", "label", "model", "method"])[num].mean().reset_index())
    _manifest("E5", t0)


# ---------------------------------------------------------------- E4
def E4(exp="E4", aligned="level"):
    """Decomposition. aligned='level': Y* = 1[L>=2] (anchor kappa over level cuts); aligned='trigger': Y* = 1[trigger level >= 1],
    the rubric binarisation selected by cross-fitted kappa over level and component cuts (E24)."""
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    df = add_labels(preds(), g); pi_s = pi_source()
    if aligned == "trigger":
        isB = df.regime == "B"; df = df.copy(); df.loc[isB, "y_al"] = (df.loc[isB, "trigger_level"].fillna(0) >= 1).astype(float)
    rows = []
    src = df[df.env == "banglabait:news"]
    for (m, s), sm in src.groupby(["model", "seed"]):
        rs, ra = decompose.source_risk(sm.p_calibrated.to_numpy(), sm.y_r6.to_numpy())
        tg = df[(df.dataset == "banglaclick") & (df.model == m) & (df.seed == s)]
        na = tg[(tg.env == "banglaclick:news") & ~tg.normalized_title_sha256.isin(set(a.normalized_title_sha256))].assign(env="banglaclick:news_nonanchor")
        for env, e in pd.concat([tg, na]).groupby("env"):
            for lab in ("y_al", "q_al"):
                c = decompose.components(e.p_calibrated.to_numpy(), e.y_r6.to_numpy(), e[lab].to_numpy(), pi_s, rs, ra)
                c.update(env=env, model=m, seed=s, aligned_label=lab); rows.append(c)
    r = pd.DataFrame(rows)
    _write(exp, "decomposition_by_seed.csv", r)
    num = [c for c in r.columns if c not in ("env", "model", "seed", "aligned_label")]
    summ = r.groupby(["aligned_label", "env", "model"])[num].mean().reset_index()
    # seed consistency: share of seeds with same sign as the mean, per component
    for comp in ("nll_construct", "nll_prior", "nll_residual", "auroc_construct"):
        summ[comp + "_seed_sign_agree"] = r.groupby(["aligned_label", "env", "model"])[comp].apply(
            lambda v: float(np.mean(np.sign(v) == np.sign(v.mean())))).to_numpy()
    _write(exp, "decomposition_summary.csv", summ)
    # cluster bootstrap (target clusters + anchor classes), seed-averaged, hard aligned label
    rng = np.random.default_rng(C["bootstrap_seed"]); B = 500
    boots = []
    for env, e_all in df[df.dataset == "banglaclick"].groupby("env"):
        items = e_all.drop_duplicates("row_id")[["row_id", "cluster_id"]].reset_index(drop=True)
        groups = list(items.groupby("cluster_id").indices.values())
        wide = {(m, s): e_all[(e_all.model == m) & (e_all.seed == s)].set_index("row_id").loc[items.row_id]
                for m in C["models"] for s in C["seeds"]}
        src_r = {(m, s): decompose.source_risk(*[src[(src.model == m) & (src.seed == s)][c].to_numpy() for c in ("p_calibrated", "y_r6")])
                 for m in C["models"] for s in C["seeds"]}
        for b in range(B):
            idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            for m in C["models"]:
                acc = []
                for s in C["seeds"]:
                    w = wide[(m, s)].iloc[idx]
                    acc.append(decompose.components(w.p_calibrated.to_numpy(), w.y_r6.to_numpy(), w.y_al.to_numpy(), pi_s, *src_r[(m, s)]))
                acc = pd.DataFrame(acc).mean()
                boots.append({"env": env, "model": m, "draw": b, **{k: acc[k] for k in
                              ("nll_gap", "nll_construct", "nll_prior", "nll_residual", "auroc_R00", "auroc_RA", "auroc_construct")}})
    bt = pd.DataFrame(boots)
    ci = bt.groupby(["env", "model"]).agg(**{f"{k}_{q}": (k, (lambda v, q=q: float(np.percentile(v, 2.5 if q == 'lo' else 97.5))))
                                             for k in ("nll_gap", "nll_construct", "nll_prior", "nll_residual", "auroc_R00", "auroc_RA", "auroc_construct")
                                             for q in ("lo", "hi")}).reset_index()
    _write(exp, "decomposition_cluster_bootstrap_ci.csv", ci)
    _manifest(exp, t0, {"aligned_label": aligned, "pi_source_dev": pi_s, "bootstrap_draws": B,
                         "bootstrap_note": "publisher/channel clusters resampled within each target cell; seed-averaged; source risk held fixed"})


def _e27_core(files=None):
    """Annotator agreement and all label constructions of the audit. files: the three returned sheets (default:
    the final sheets in annotation/returned/). Returns a dict with m, R, k, key, blk, gl, g_, variants, qa, files."""
    from . import e27
    import glob
    ann = paths.private_root() / "annotation"
    key = pd.read_csv(ann / "AUDIT_KEY_PRIVATE.csv")
    files = files or sorted(glob.glob(str(ann / "returned" / "sheet_annotator_*.csv")))
    if len(files) < 3:
        raise SystemExit(f"E27: {len(files)} of 3 returned sheets present in {ann / 'returned'}; nothing to analyse yet.")
    sheets = [pd.read_csv(f, encoding="utf-8-sig") for f in files]
    m = e27.majority(sheets)
    R = m[[c for c in m.columns if c.startswith("r") and c[1:].isdigit()]].to_numpy(float)
    k = key.merge(m[["audit_id", "y_major", "n_rated"]], on="audit_id", how="left")
    gold = k[k.block == "gold"].dropna(subset=["y_major"])
    qa = {"items": int(len(m)), "fully_rated": int((m.n_rated == 3).sum()), "ties_or_missing": int(m.y_major.isna().sum()),
          "fleiss_kappa": e27.fleiss_kappa(R),
          "gold_n": int(len(gold)), "gold_cohen_kappa_vs_banglabait": e27.cohen_kappa(gold.y_major, gold.bb_label),
          "gold_agreement": float(np.mean(gold.y_major == gold.bb_label)),
          "gold_confusion": pd.crosstab(gold.bb_label, gold.y_major).to_dict()}
    for b_ in ("facebook", "twitter", "youtube", "news_nonanchor"):
        r_ = R[m.audit_id.isin(k[k.block == b_].audit_id).to_numpy()]
        qa[f"fleiss_kappa_{b_}"] = e27.fleiss_kappa(r_)
    # label variants. Primary (pre-specified, ANNOTATION_PROTOCOL.md s3.4): majority of three.
    # Sensitivity (added after the returned sheets showed low agreement; reported as such):
    #   ds_soft  - posterior P(Y*=1) from a gold-anchored Dawid-Skene model (annotator sens/spec, block prevalence);
    #   ds_hard  - that posterior thresholded at 0.5;
    #   a2a3     - mean label of the two annotators whose gold kappa exceeds 0.2 (soft: 0, .5, 1).
    ki = key.drop_duplicates("audit_id").set_index("audit_id"); blk = ki.loc[m.audit_id, "block"].to_numpy()
    gl = np.where(blk == "gold", ki.loc[m.audit_id, "bb_label"].to_numpy(float), np.nan)
    ds = e27.dawid_skene(R, blk, gl); oof = e27.ds_gold_crossfit(R, blk, gl.copy())
    ds_free = e27.dawid_skene(R, blk, None)
    g_ = ~np.isnan(gl)
    qa.update({"ds_sens": ds["sens"].tolist(), "ds_spec": ds["spec"].tolist(), "ds_prev_by_block": ds["prev"],
               "ds_gold_crossfit_kappa": e27.cohen_kappa((oof[g_] > .5).astype(float), gl[g_]),
               "ds_gold_crossfit_agreement": float(np.mean((oof[g_] > .5) == gl[g_])),
               "ds_gold_crossfit_auroc": float(M.auroc(gl[g_], oof[g_])),
               "ds_unanchored_gold_kappa": e27.cohen_kappa((ds_free["posterior"][g_] > .5).astype(float), gl[g_])})
    for ai in range(R.shape[1]):
        gg = g_ & ~np.isnan(R[:, ai])
        qa[f"gold_cohen_kappa_r{ai+1}"] = e27.cohen_kappa(R[gg, ai], gl[gg])
    variants = pd.DataFrame({"audit_id": m.audit_id, "majority": m.y_major, "ds_soft": ds["posterior"],
                             "ds_hard": (ds["posterior"] > .5).astype(float), "a2a3": np.nanmean(R[:, 1:3], axis=1)})
    # disclosed LLM rater (docs/scope/E27_LLM_RATER_PROTOCOL.md): sensitivity only, never counted as a human annotator
    llm_f = ann / "returned" / "llm_rater_claude-opus-5-5.csv"
    if llm_f.exists():
        ll = m[["audit_id"]].merge(pd.read_csv(llm_f)[["audit_id", "label_0_1"]], on="audit_id", how="left").label_0_1.to_numpy(float)
        qa["llm_gold_cohen_kappa"] = e27.cohen_kappa(ll[g_], gl[g_]); qa["llm_gold_agreement"] = float(np.mean(ll[g_] == gl[g_]))
        qa["llm_gold_sensitivity"] = float(np.mean(ll[g_ & (gl == 1)])); qa["llm_gold_specificity"] = float(1 - np.mean(ll[g_ & (gl == 0)]))
        for ai in range(R.shape[1]):
            ok = ~np.isnan(R[:, ai]); qa[f"llm_vs_r{ai+1}_kappa"] = e27.cohen_kappa(ll[ok], R[ok, ai])
        R3 = np.column_stack([R[:, 1], R[:, 2], ll]); qa["fleiss_kappa_a2_a3_llm"] = e27.fleiss_kappa(R3)
        mj = (np.nansum(R3, 1) * 2 > np.sum(~np.isnan(R3), 1)).astype(float)
        qa["maj_a2a3_llm_gold_kappa"] = e27.cohen_kappa(mj[g_], gl[g_])
        qa["llm_prevalence_by_block"] = pd.Series(ll).groupby(blk).mean().round(3).to_dict()
        variants["llm"] = ll; variants["maj_a2a3_llm"] = mj
    # external LLM panel (docs/scope/E27_LLM_PANEL_PROTOCOL.md, fixed before labelling): sensitivity only
    panel = {a: ann / "returned" / f"llm_rater_{a}.csv" for a in ("gpt", "gemini", "glm")}
    if all(f.exists() for f in panel.values()):
        P = np.column_stack([m[["audit_id"]].merge(pd.read_csv(f)[["audit_id", "label_0_1"]], on="audit_id", how="left")
                             .label_0_1.to_numpy(float) for f in panel.values()])
        assert not np.isnan(P).any(), "panel labels incomplete"
        pm = (P.sum(1) >= 2).astype(float)  # three raters: no ties
        rng_ = np.random.default_rng(20261203); gidx = np.flatnonzero(g_)
        def _kci(a_, b_=None):
            bb = gl if b_ is None else b_
            ks = [e27.cohen_kappa(a_[ix], bb[ix]) for ix in (rng_.choice(gidx, len(gidx)) for _ in range(2000))]
            return [float(np.nanpercentile(ks, 2.5)), float(np.nanpercentile(ks, 97.5))]
        pq = {"raters": {a: str(f.name) for a, f in panel.items()}}
        cl = variants["llm"].to_numpy(float) if "llm" in variants else None
        for j, a in enumerate(panel):
            x = P[:, j]
            pq[a] = {"gold_kappa": e27.cohen_kappa(x[g_], gl[g_]), "gold_kappa_ci95": _kci(x),
                     "gold_agreement": float(np.mean(x[g_] == gl[g_])),
                     "gold_sensitivity": float(np.mean(x[g_ & (gl == 1)])), "gold_specificity": float(1 - np.mean(x[g_ & (gl == 0)])),
                     "prevalence": float(x.mean()), "prevalence_by_block": pd.Series(x).groupby(blk).mean().round(3).to_dict(),
                     **{f"vs_r{ai+1}_kappa": e27.cohen_kappa(x[~np.isnan(R[:, ai])], R[~np.isnan(R[:, ai]), ai]) for ai in range(R.shape[1])}}
            if cl is not None:
                pq[a]["vs_claude_kappa"] = e27.cohen_kappa(x, cl)
            variants[f"llm_{a}"] = x
        pq["fleiss_kappa_panel"] = e27.fleiss_kappa(P)
        pq["fleiss_kappa_panel_by_block"] = {b_: e27.fleiss_kappa(P[blk == b_]) for b_ in np.unique(blk)}
        pq["panel_gold_kappa"] = e27.cohen_kappa(pm[g_], gl[g_]); pq["panel_gold_kappa_ci95"] = _kci(pm)
        pq["panel_prevalence_by_block"] = pd.Series(pm).groupby(blk).mean().round(3).to_dict()
        pq["panel_vs_human_majority_kappa"] = e27.cohen_kappa(pm[~m.y_major.isna()], m.y_major[~m.y_major.isna()].to_numpy(float))
        R3p = np.column_stack([R[:, 1], R[:, 2], pm]); mjp = (np.nansum(R3p, 1) * 2 > np.sum(~np.isnan(R3p), 1)).astype(float)
        pq["maj_a2a3_panel_gold_kappa"] = e27.cohen_kappa(mjp[g_], gl[g_]); pq["maj_a2a3_panel_gold_kappa_ci95"] = _kci(mjp)
        qa["llm_panel"] = pq
        variants["llm_panel"] = pm; variants["maj_a2a3_panel"] = mjp
    return {"m": m, "R": R, "k": k, "key": key, "blk": blk, "gl": gl, "g_": g_, "variants": variants, "qa": qa, "files": files}


def _e27_populations():
    """Per anchor-blind scorer seed: the scorer frame, the flexible SCL working link fitted on all news anchors, and
    the population of each audit block (row_id, p, L)."""
    from . import e19, linking
    pool = inference_pool(); anc = anchors(); lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    scorers = {"tfidf_lr": sc[["row_id", "env", "seed", "p"]]}
    scorers.update({kk: v for kk, v in _xcell_scorers().items() if "|" not in kk})
    anchor_hash = set(anc.normalized_title_sha256)
    for name, s in scorers.items():
        for sd in sorted(s.seed.unique()):
            ss = s[s.seed == sd]
            d = e19.anchor_items(ss, pool, anc, lv)
            link = linking.fit(d.L, d.z, d.ya, 1.0, flex=True)
            pops = {}
            for b_, env in (("facebook", "banglaclick:facebook"), ("twitter", "banglaclick:twitter"),
                            ("youtube", "banglaclick:youtube"), ("news_nonanchor", "banglaclick:news")):
                pop = ss[ss.env == env].merge(pool[["row_id", "normalized_title_sha256"]], on="row_id")
                if b_ == "news_nonanchor":
                    pop = pop[~pop.normalized_title_sha256.isin(anchor_hash)]
                pops[b_] = pop.drop_duplicates("row_id").assign(L=lambda x: lv.loc[x.row_id].to_numpy().astype(int))
            yield name, int(sd), ss, link, pops


def E27():
    """Source-guideline human audit (docs/scope/ANNOTATION_PROTOCOL.md). Runs only when all returned sheets exist."""
    from . import e27
    import os
    t0 = time.time()
    c = _e27_core(); m, R, k, variants, qa, files = c["m"], c["R"], c["k"], c["variants"], c["qa"], c["files"]
    _write("E27", "audit_quality.json", {kk: (float(v) if isinstance(v, (np.floating,)) else v) for kk, v in qa.items()})
    rows = []
    for name, sd, ss, link, pops in _e27_populations():
        for b_, pop in pops.items():
            for vname in [cc for cc in variants.columns if cc != "audit_id"]:
                smp = k[(k.block == b_)].merge(variants[["audit_id", vname]], on="audit_id").dropna(subset=[vname])
                smp = smp.rename(columns={vname: "y"})
                r = e27.block_estimate(pop, smp, link); r.update(scorer=name, seed=sd, block=b_, labels=vname); rows.append(r)
    est = pd.DataFrame(rows)
    _write("E27", "audit_estimates_by_seed.csv", est)
    summ = est.groupby(["labels", "scorer", "block"]).agg(auroc=("auroc", "mean"), auroc_se=("auroc_se", "mean"), nll=("nll", "mean"),
                                                 nll_se=("nll_se", "mean"), prev_hat=("prev_hat", "mean"), n=("n", "first"), N=("N", "first")).reset_index()
    summ["auroc_lo"], summ["auroc_hi"] = summ.auroc - 1.96 * summ.auroc_se, summ.auroc + 1.96 * summ.auroc_se
    _write("E27", "audit_estimates_summary.csv", summ)
    _manifest("E27", t0, {"returned_sheets": [os.path.basename(f) for f in files], "estimator": "difference (Eq. 8), stratified by level",
                          "label_variants": "majority = pre-specified primary; ds_soft/ds_hard/a2a3 = post-hoc sensitivity; llm/maj_a2a3_llm = disclosed LLM rater (E27_LLM_RATER_PROTOCOL.md); llm_panel/maj_a2a3_panel/llm_<rater> = external LLM panel, pre-specified (E27_LLM_PANEL_PROTOCOL.md)",
                          "missing_ratings": int(np.isnan(R).sum()),
                          "working_link": "flexible SCL fitted on all news anchors per scorer seed",
                          "seed_aggregation": "mean of estimates and of design SEs over seeds"})


def E33(B=4000):
    """Audit diagnostics (review round 4): (a) per-level audit label rates vs the news level link, a direct test of
    level-link transport per block; (b) stratified design-bootstrap percentile intervals for audit AUROC with realised
    class counts; (c) a same-rater reference AUROC on the hidden gold anchors and target-minus-reference contrasts;
    Holm within each label construction over the 12 scorer x block pairs; (d) A1/A3 first-return (v1) sensitivity.
    The in-session LLM rater's constructions (llm, maj_a2a3_llm) are computed but flagged in_main = False."""
    from . import e33, linking, construct
    t0 = time.time(); rng = np.random.default_rng(C["bootstrap_seed"] + 33)
    c = _e27_core(); k, V = c["k"], c["variants"]
    BIN = [v for v in V.columns if v != "audit_id" and set(np.unique(V[v].dropna())) <= {0.0, 1.0}]
    MAIN = ["majority", "ds_hard", "llm_panel", "maj_a2a3_panel"]
    BLOCKS = ["facebook", "youtube", "news_nonanchor", "twitter"]
    g = construct.linking_function(anchors())
    # (a) level rates. The gold block (news anchors, where g was estimated from the BanglaBait labels) separates a
    # rater effect (new raters vs BanglaBait on the same items) from a transport failure in the target blocks.
    rows = []
    for b_ in BLOCKS + ["gold"]:
        smp = k[k.block == b_][["audit_id", "level"]].merge(V, on="audit_id")
        for v in BIN:
            ok = smp[v].notna().to_numpy(); t = e33.level_rate_test(smp[v].to_numpy(float)[ok], smp.level.to_numpy()[ok], g)
            for l, d in t["levels"].items():
                rows.append({"block": b_, "labels": v, "in_main": v in MAIN, "level": int(l), **d, "G": t["G"], "df": t["df"], "p_block": t["p"]})
    lr = pd.DataFrame(rows)
    pb = lr.drop_duplicates(["block", "labels"])[["block", "labels", "p_block"]].copy()
    tgt = pb.block != "gold"
    pb.loc[tgt, "p_block_holm"] = pb[tgt].groupby("labels").p_block.transform(lambda s: e33.holm(s.to_numpy()))
    pb.loc[~tgt, "p_block_holm"] = pb.loc[~tgt, "p_block"]
    lr = lr.merge(pb[["block", "labels", "p_block_holm"]], on=["block", "labels"])
    _write("E33", "audit_level_rates.csv", lr)
    # (b), (c) bootstrap
    ki = k.drop_duplicates("audit_id"); gold = ki[ki.block == "gold"][["audit_id", "row_id", "bb_label"]].merge(V, on="audit_id")
    Wg = rng.multinomial(len(gold), np.full(len(gold), 1 / len(gold)), size=B).astype(float)
    smps = {b_: k[k.block == b_].reset_index(drop=True) for b_ in BLOCKS}
    Wb = {b_: e33.stratum_counts(s.stratum.to_numpy(), B, rng) for b_, s in smps.items()}
    acc = {}
    for name, sd, ss, link, pops in _e27_populations():
        pg = ss[ss.env == "banglaclick:news"].drop_duplicates("row_id").set_index("row_id").p
        for v in BIN + ["bb_key"]:
            yv = gold.bb_label.to_numpy(float) if v == "bb_key" else gold[v].to_numpy(float)
            ok = ~np.isnan(yv); W_ = Wg[:, ok]
            est, bt = e33.weighted_auroc_boot(yv[ok], pg.loc[gold.row_id].to_numpy()[ok], W_)
            acc.setdefault(("gold", name, v), []).append((est, bt))
        for b_, pop in pops.items():
            pop = pop.reset_index(drop=True); L = pop.L.to_numpy(int); z = linking.logit(pop.p.to_numpy())
            h = linking.predict(link, L, z); pos = pd.Series(np.arange(len(pop)), index=pop.row_id)
            s = smps[b_]
            for v in BIN:
                yv = s[["audit_id"]].merge(V[["audit_id", v]], on="audit_id", how="left")[v].to_numpy(float)
                ok = ~np.isnan(yv)
                est, bt = e33.diff_auroc_boot(pop.p.to_numpy(), h, pos.loc[s.row_id].to_numpy()[ok], yv[ok],
                                              1 / s.pi.to_numpy()[ok], Wb[b_][:, ok])
                acc.setdefault((b_, name, v), []).append((est, bt))
    agg = {kk: (float(np.mean([e for e, _ in vv])), np.nanmean(np.vstack([b for _, b in vv]), 0)) for kk, vv in acc.items()}
    # AUROC lies in [0, 1]; the linear difference estimator can leave it when a block has few positives. Replicates
    # are truncated to [0, 1] (intersecting the interval with the parameter space keeps its coverage) and the
    # cells whose untruncated 95% range left [0, 1] are flagged as unstable.
    raw_out = {kk: bool(np.nanpercentile(b, 2.5) < 0 or np.nanpercentile(b, 97.5) > 1) for kk, (_, b) in agg.items()}
    agg = {kk: (float(np.clip(e, 0, 1)), np.clip(b, 0, 1)) for kk, (e, b) in agg.items()}
    src = pd.read_csv(OUT / "E20" / "identified_sets_summary.csv").drop_duplicates("scorer").set_index("scorer").src_auroc
    out = []
    for b_ in BLOCKS:
        s = smps[b_]
        for v in BIN:
            yv = s[["audit_id"]].merge(V[["audit_id", v]], on="audit_id", how="left")[v]
            for name in src.index:
                if (b_, name, v) not in agg:
                    continue
                est, bt = agg[(b_, name, v)]; ge, gb = agg[("gold", name, v)]; bbe, _ = agg[("gold", name, "bb_key")]
                n1, n0 = int((yv == 1).sum()), int((yv == 0).sum())
                se_src = 0.009  # Hanley-McNeil scale of the source AUROC on the 2,784-item source test set
                dsrc = bt - (src[name] + rng.normal(0, se_src, B)); dg = bt - gb
                out.append({"labels": v, "in_main": v in MAIN, "block": b_, "scorer": name, "n_pos": n1, "n_neg": n0,
                            "auroc": est, "unstable": raw_out[(b_, name, v)], "boot_lo": float(np.nanpercentile(bt, 2.5)), "boot_hi": float(np.nanpercentile(bt, 97.5)),
                            "src_auroc": float(src[name]), "minus_src": est - float(src[name]),
                            "p_vs_src": e33.boot_p(dsrc),
                            "gold_ref_auroc": ge, "gold_ref_lo": float(np.nanpercentile(gb, 2.5)), "gold_ref_hi": float(np.nanpercentile(gb, 97.5)),
                            "gold_ref_bb_key": bbe, "minus_gold_ref": est - ge,
                            "minus_gold_lo": float(np.nanpercentile(dg, 2.5)), "minus_gold_hi": float(np.nanpercentile(dg, 97.5)),
                            "p_vs_gold": e33.boot_p(dg)})
    o = pd.DataFrame(out)
    for col in ("p_vs_src", "p_vs_gold"):
        o[col + "_holm"] = o.groupby("labels")[col].transform(lambda x: e33.holm(x.to_numpy()))
    _write("E33", "audit_auroc_bootstrap.csv", o)
    # (d) first-return sensitivity: A1 and A3 v1 sheets with A2 (identical in both returns)
    ann = paths.private_root() / "annotation" / "returned"
    v1 = [str(ann / "superseded_v1" / "sheet_annotator_1.csv"), str(ann / "sheet_annotator_2.csv"), str(ann / "superseded_v1" / "sheet_annotator_3.csv")]
    c1 = _e27_core(v1); sens = []
    for name, sd, ss, link, pops in _e27_populations():
        for b_, pop in pops.items():
            pop = pop.reset_index(drop=True); L = pop.L.to_numpy(int); z = linking.logit(pop.p.to_numpy())
            h = linking.predict(link, L, z); pos = pd.Series(np.arange(len(pop)), index=pop.row_id); s = smps[b_]
            for tag, VV in (("final", V), ("v1", c1["variants"])):
                for v in ("majority", "ds_hard", "maj_a2a3_panel"):
                    yv = s[["audit_id"]].merge(VV[["audit_id", v]], on="audit_id", how="left")[v].to_numpy(float); ok = ~np.isnan(yv)
                    est, _ = e33.diff_auroc_boot(pop.p.to_numpy(), h, pos.loc[s.row_id].to_numpy()[ok], yv[ok], 1 / s.pi.to_numpy()[ok], np.ones((1, ok.sum())))
                    sens.append({"sheets": tag, "labels": v, "scorer": name, "seed": sd, "block": b_, "auroc": est})
    sv = pd.DataFrame(sens).groupby(["sheets", "labels", "scorer", "block"]).auroc.mean().unstack("sheets").reset_index()
    sv["v1_minus_final"] = sv.v1 - sv.final
    _write("E33", "audit_v1_sensitivity.csv", sv)
    q = {"gold_kappa_majority_v1": c1["qa"]["gold_cohen_kappa_vs_banglabait"], "gold_kappa_majority_final": c["qa"]["gold_cohen_kappa_vs_banglabait"],
         "gold_kappa_r1_v1": c1["qa"]["gold_cohen_kappa_r1"], "gold_kappa_r1_final": c["qa"]["gold_cohen_kappa_r1"],
         "fleiss_v1": c1["qa"]["fleiss_kappa"], "fleiss_final": c["qa"]["fleiss_kappa"]}
    blk = ki.set_index("audit_id").block
    for i, (f1, f0) in enumerate(zip(v1, c["files"]), 1):
        A = pd.read_csv(f0, encoding="utf-8-sig").set_index("audit_id"); Bv = pd.read_csv(f1, encoding="utf-8-sig").set_index("audit_id").loc[A.index]
        x, y = pd.to_numeric(A.label_0_1, errors="coerce"), pd.to_numeric(Bv.label_0_1, errors="coerce")
        ch = (x != y) & x.notna() & y.notna()
        q[f"a{i}_labels_changed"] = int(ch.sum()); q[f"a{i}_labels_changed_by_block"] = ch.groupby(blk.loc[A.index]).sum().astype(int).to_dict()
        q[f"a{i}_blanks_filled"] = int((y.isna() & x.notna()).sum())
        for tag_, S_ in (("v1", Bv), ("final", A)):  # label contradicting the chosen category
            lab_ = pd.to_numeric(S_.label_0_1, errors="coerce"); none_ = S_.category.fillna("").astype(str).str.strip().str.lower().isin(["", "none"])
            q[f"a{i}_contradictions_{tag_}"] = int(((lab_ == 1) & none_).sum() + ((lab_ == 0) & ~none_).sum())
        q[f"a{i}_blank_v1"], q[f"a{i}_blank_final"] = int(y.isna().sum()), int(x.isna().sum())
        gk = blk.loc[A.index] == "gold"; bbk = ki.set_index("audit_id").bb_label.loc[A.index]
        q[f"a{i}_gold_changed_toward_key"] = int((ch & gk & (x == bbk)).sum()); q[f"a{i}_gold_changed_away_from_key"] = int((ch & gk & (y == bbk)).sum())
    _write("E33", "audit_v1_quality.json", q)
    _manifest("E33", t0, {"B": B, "level_link": "Jeffreys-smoothed isotonic link of BanglaBait label on BanglaClick level, all anchors (construct.linking_function)",
                          "bootstrap": "stratified (by audit stratum) with-replacement resampling of sampled items; seeds averaged within replicate (common resamples); gold reference resampled independently",
                          "source_auroc_error": "normal, sd 0.009 (Hanley-McNeil scale for the 2,784-item source test set)",
                          "holm": "within label construction over 12 scorer x block pairs (p_vs_src, p_vs_gold) and over 4 blocks (level-rate G tests)",
                          "main_constructions": MAIN, "excluded_from_main": ["llm", "maj_a2a3_llm"]})


def E35(folds=5, grid=(0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99)):
    """One intensity or two targets (review round 4, R3-O1). Latent-variable models for the six anchor indicators
    (BanglaBait label A, four FAST failures, trigger level): one factor (M1), two correlated factors Q = FAST and
    R = {trigger, A} (M2), M2 with A cross-loading on Q (M3), and M1 with a direct effect of one component on A
    (local dependence, M1+D_j). MAP estimation with a normal(0, 3) prior on loadings and direct effects (the rubric
    indicators are near-deterministic, so unpenalised ML diverges). BIC on the log-likelihood at the MAP estimate;
    publisher-grouped cross-fitted held-out log-likelihood; penalised likelihood-ratio tests of the direct effects;
    profile likelihood of the M2 factor correlation."""
    from . import e35
    from .e33 import holm
    from scipy.stats import chi2
    import torch
    t0 = time.time(); rng = np.random.default_rng(C["bootstrap_seed"] + 35)
    a = anchors().reset_index(drop=True)
    comp = {"factual": "f", "attribution": "a", "specificity": "s", "tone": "t"}
    X = np.c_[a.bb_label.to_numpy(float), np.column_stack([a.fast_fail.fillna("").str.contains(k).to_numpy(float) for k in comp.values()]),
              a.trigger_level.to_numpy(float)]
    items = ["A"] + [f"fail_{c}" for c in comp] + ["trigger_level"]
    kinds = ["bin"] * 5 + [("ord", 4)]
    pat = {"M1": [[1]] * 6, "M2": [[0, 1]] + [[1, 0]] * 4 + [[0, 1]], "M3": [[1, 1]] + [[1, 0]] * 4 + [[0, 1]]}
    specs = {k: dict(mask=v) for k, v in pat.items()}
    for j_ in range(1, 6):
        specs[f"M1+D_{items[j_]}"] = dict(mask=pat["M1"], direct=[(0, j_)])
    fits, rows = {}, []
    n, cl = len(X), a.bc_cluster.to_numpy()
    uc = np.unique(cl); fold_of = dict(zip(uc, rng.permutation(len(uc)) % folds)); fo = np.array([fold_of[c] for c in cl])
    for name, sp in specs.items():
        m = e35.Model(kinds, sp["mask"], sp.get("direct", ())).fit(X, starts=3, seed=35); fits[name] = m
        held = np.zeros(n)
        for f_ in range(folds):
            tr = fo != f_
            mf = e35.Model(kinds, sp["mask"], sp.get("direct", ())).fit(X[tr], warm=m.th)
            with torch.no_grad():
                held[~tr] = mf.loglik(mf.th, torch.as_tensor(X[~tr]), per_item=True).numpy()
        r = {"model": name, "loglik": m.ll, "log_posterior": m.obj, "n_params": m.n_params(), "bic": m.bic(n),
             "heldout_loglik": float(held.sum()), "rho": abs(m.rho())}
        for i_, it in enumerate(items):
            for k_ in range(m.K):
                r[f"load_{it}_f{k_ + 1}"] = float(m.loadings()[i_, k_])
        if sp.get("direct"):
            g_ = float(m.th["gam"][0]); se = float(m.gamma_se(X)[0]); lr = 2 * (m.obj - fits["M1"].obj)
            r.update({"direct_on_A": items[sp["direct"][0][1]], "gamma": g_, "gamma_se": se, "lr": lr, "p_lr": float(chi2.sf(max(lr, 0), 1))})
        r["_held"] = held; rows.append(r)
    base = next(r for r in rows if r["model"] == "M1")["_held"]
    for r in rows:  # paired held-out difference vs M1, publisher-cluster bootstrap SE of the sum
        d = r["_held"] - base; dc = pd.Series(d).groupby(cl).sum().to_numpy()
        bs = np.array([dc[rng.integers(0, len(dc), len(dc))].sum() for _ in range(2000)])
        r["heldout_minus_M1"] = float(d.sum()); r["heldout_minus_M1_se"] = float(bs.std(ddof=1))
    res = pd.DataFrame([{k: v for k, v in r.items() if k != "_held"} for r in rows])
    hi_ = res.p_lr.notna(); res.loc[hi_, "p_lr_holm"] = holm(res.loc[hi_, "p_lr"].to_numpy())
    _write("E35", "latent_models.csv", res)
    # profile likelihood of the M2 factor correlation
    prof = []
    for rv in grid:
        mp = e35.Model(kinds, pat["M2"], fixed_rho=rv).fit(X, warm=fits["M2"].th)
        prof.append({"rho": rv, "log_posterior": mp.obj, "loglik": mp.ll})
    pr = pd.DataFrame(prof); top = max(fits["M2"].obj, pr.log_posterior.max())
    pr["lr_vs_max"] = 2 * (top - pr.log_posterior); pr["in_95"] = pr.lr_vs_max <= chi2.ppf(.95, 1)
    _write("E35", "rho_profile.csv", pr)
    # sensitivity of the local-dependence tests and of M1 vs M2 to quadrature size and prior scale: the rubric
    # indicators are near-deterministic, loadings are large and Gauss-Hermite integration can be inaccurate
    sens = []
    for nodes1, nodes2 in ((61, 25), (151, 41)):
        for psd in (2.0, 3.0, 5.0):
            m1 = e35.Model(kinds, pat["M1"], n_nodes=nodes1, prior_sd=psd).fit(X, warm=fits["M1"].th)
            r = {"nodes_1d": nodes1, "nodes_2d": nodes2, "prior_sd": psd, "M1_loglik": m1.ll, "M1_bic": m1.bic(n),
                 "max_loading_M1": float(np.abs(m1.loadings()).max())}
            for j_ in (1, 2, 4, 5):
                md = e35.Model(kinds, pat["M1"], [(0, j_)], n_nodes=nodes1, prior_sd=psd).fit(X, warm=fits[f"M1+D_{items[j_]}"].th)
                r[f"gamma_{items[j_]}"] = float(md.th["gam"][0]); r[f"lr_{items[j_]}"] = 2 * (md.obj - m1.obj)
            m2 = e35.Model(kinds, pat["M2"], n_nodes=nodes2, prior_sd=psd).fit(X, warm=fits["M2"].th)
            r.update({"M2_loglik": m2.ll, "M2_bic": m2.bic(n), "M2_rho": abs(m2.rho())})
            sens.append(r)
    _write("E35", "sensitivity.csv", pd.DataFrame(sens))
    marg = pd.read_csv(OUT / "E1" / "residual_disagreement_by_rubric.csv")
    _write("E35", "summary.json", {"n": n, "clusters": int(len(uc)), "rho_m2": abs(fits["M2"].rho()),
                                   "rho_profile_95_min": float(pr[pr.in_95].rho.min()) if pr.in_95.any() else None,
                                   "rho_profile_95_max": float(pr[pr.in_95].rho.max()) if pr.in_95.any() else None,
                                   "lr_rho_099": float(pr.loc[pr.rho == 0.99, "lr_vs_max"].iloc[0]),
                                   "bic_m1_minus_m2": fits["M1"].bic(n) - fits["M2"].bic(n),
                                   "marginal_associations_all_positive": bool((marg.groupby("dimension").p_bb_clickbait.apply(lambda s: s.iloc[-1] > s.iloc[0])).all())})
    _manifest("E35", t0, {"indicators": items, "estimation": "MAP, normal(0,3) prior on loadings and direct effects; Gauss-Hermite quadrature (61 nodes 1D, 25x25 2D); logistic links; 3 random starts",
                          "crossfit": f"{folds} folds grouped by publisher cluster; held-out marginal log-likelihood",
                          "rho_profile": list(grid), "rho_sign": "reported as |rho| (factor sign is not identified)"})


def E34(thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)):
    """Near-duplicate scan (review round 4, R3-O7). Exact duplicates are already resolved by the normalised-title
    hash; this scan finds near-duplicates that survive it. Character 4-gram Jaccard similarity between every
    BanglaClick item and every BanglaBait title (all splits), after NFKC/casefold normalisation and punctuation
    removal; exact-hash matches (the anchors) are excluded. Outputs ids and similarities only, no text."""
    import re
    from sklearn.feature_extraction.text import CountVectorizer
    from .cues import normalize, PUNCT
    t0 = time.time()
    bb = data.banglabait_all_rows()
    titles = pd.concat([pd.read_csv(data.raw(f"BanglaBait/repository_snapshot/{s}.csv"), usecols=["title"]).assign(
        source_artifact="banglabait_" + s, source_row_id=lambda x: np.arange(len(x))) for s in ["train", "dev", "test"]])
    bb = bb.merge(titles, on=["source_artifact", "source_row_id"], validate="one_to_one")
    bc = pd.read_excel(data.raw("BanglaClick/repository_snapshot/Data/Final_4961_Dataset.xlsx"), usecols=["TEXT"])
    bc["row_id"] = [f"bc_{i:04d}" for i in range(len(bc))]
    pool = inference_pool()[["row_id", "env", "normalized_title_sha256"]].drop_duplicates("row_id")
    bc = bc.merge(pool, on="row_id", how="inner")
    clean = lambda s: re.sub(PUNCT, " ", normalize(s)).strip()
    vec = CountVectorizer(analyzer="char", ngram_range=(4, 4), binary=True, lowercase=False)
    vec.fit(pd.concat([bb.title.map(clean), bc.TEXT.map(clean)]))
    A = vec.transform(bc.TEXT.map(clean)).astype(np.int32).tocsr(); Bm = vec.transform(bb.title.map(clean)).astype(np.int32).tocsr()
    na, nb = np.asarray(A.sum(1)).ravel(), np.asarray(Bm.sum(1)).ravel()
    bh = bb.normalized_title_sha256.to_numpy(); bsplit = bb.original_split.to_numpy()
    best = np.zeros(len(bc)); best_split = np.empty(len(bc), object); best_train = np.zeros(len(bc))
    for i0 in range(0, len(bc), 400):
        I = (A[i0:i0 + 400] @ Bm.T).toarray().astype(float)
        J = I / (na[i0:i0 + 400, None] + nb[None, :] - I + 1e-9)
        same = bc.normalized_title_sha256.to_numpy()[i0:i0 + 400, None] == bh[None, :]
        J[same] = 0.0
        j = J.argmax(1); best[i0:i0 + 400] = J[np.arange(len(j)), j]; best_split[i0:i0 + 400] = bsplit[j]
        best_train[i0:i0 + 400] = np.where(bsplit[None, :] == "train", J, 0).max(1)
    anc = set(anchors().normalized_title_sha256)
    out = bc[["row_id", "env"]].assign(is_anchor=bc.normalized_title_sha256.isin(anc).to_numpy(), max_jaccard=best,
                                       max_jaccard_train=best_train, best_split=best_split)
    _write("E34", "near_duplicates_by_item.csv", out)
    rows = []
    for env, g in out.groupby("env"):
        for anc_flag, gg in (("all", g), ("non_anchor", g[~g.is_anchor])):
            r = {"env": env, "subset": anc_flag, "n": len(gg)}
            for th in thresholds:
                r[f"ge_{th}"] = int((gg.max_jaccard >= th).sum()); r[f"train_ge_{th}"] = int((gg.max_jaccard_train >= th).sum())
            rows.append(r)
    _write("E34", "near_duplicates_summary.csv", pd.DataFrame(rows))
    _manifest("E34", t0, {"similarity": "character 4-gram Jaccard after NFKC/casefold and punctuation removal",
                          "excluded": "pairs with identical normalised-title hash (exact duplicates, i.e. anchors)",
                          "reference": "all BanglaBait rows; max_jaccard_train restricts to the training split"})


def E26(n_perm=200):
    """Placebo null for the decomposition. Within each target cell, the aligned label is permuted (same prevalence,
    no information about the item). The joint label-and-base-rate component J = R00 - RAP of the placebo label
    measures what a prevalence change alone yields; J_obs - mean(J_placebo) is the part due to the aligned label's
    information. Both proxies (level >= 2, trigger >= 1), NLL and Brier, frozen models, all seeds."""
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    df = add_labels(preds(), g); pi_s = pi_source()
    isB = df.regime == "B"; df = df.copy()
    df["y_tr"] = np.where(isB, (df.trigger_level.fillna(0) >= 1).astype(float), np.nan)
    rng = np.random.default_rng(C["bootstrap_seed"]); rows = []
    src = df[df.env == "banglabait:news"]
    for (m, s), sm in src.groupby(["model", "seed"]):
        rs, ra = decompose.source_risk(sm.p_calibrated.to_numpy(), sm.y_r6.to_numpy())
        tg = df[(df.dataset == "banglaclick") & (df.model == m) & (df.seed == s)]
        for env, e in tg.groupby("env"):
            p, y = e.p_calibrated.to_numpy(), e.y_r6.to_numpy()
            for proxy, col in (("level2", "y_al"), ("trigger", "y_tr")):
                ya = e[col].to_numpy()
                c = decompose.components(p, y, ya, pi_s, rs, ra)
                perm = []
                for _ in range(n_perm):
                    cp = decompose.components(p, y, rng.permutation(ya), pi_s, rs, ra)
                    perm.append({k: cp[f"{k}_R00"] - cp[f"{k}_RAP"] for k in ("nll", "brier")})
                perm = pd.DataFrame(perm)
                r = {"env": env, "model": m, "seed": s, "proxy": proxy}
                for k in ("nll", "brier"):
                    j = c[f"{k}_R00"] - c[f"{k}_RAP"]
                    r.update({f"{k}_gap": c[f"{k}_gap"], f"{k}_joint": j, f"{k}_joint_placebo_mean": float(perm[k].mean()),
                              f"{k}_joint_placebo_q975": float(perm[k].quantile(0.975)),
                              f"{k}_joint_excess": j - float(perm[k].mean()),
                              f"{k}_p_perm": float((1 + (perm[k] >= j).sum()) / (1 + n_perm))})
                rows.append(r)
    r = pd.DataFrame(rows)
    _write("E26", "decomposition_placebo_by_seed.csv", r)
    num = [c for c in r.columns if c not in ("env", "model", "seed", "proxy")]
    s_ = r.groupby(["proxy", "env", "model"])[num].mean().reset_index()
    for k in ("nll", "brier"):
        s_[f"{k}_joint_share"] = s_[f"{k}_joint"] / s_[f"{k}_gap"]
        s_[f"{k}_excess_share"] = s_[f"{k}_joint_excess"] / s_[f"{k}_gap"]
        s_[f"{k}_placebo_share"] = s_[f"{k}_joint_placebo_mean"] / s_[f"{k}_gap"]
    _write("E26", "decomposition_placebo_summary.csv", s_)
    _manifest("E26", t0, {"n_perm": n_perm, "pi_source_dev": pi_s, "note": "aligned label permuted within cell; frozen models; seeds averaged in summary"})



def E36(n_perm=200):
    """Placebo null with anchor-blind scorers (review round 4, R3-O2). E26 uses the frozen R6 models, which were
    trained on most news anchors. Here every scorer excluded all news-cell titles from training (E19 blind TF-IDF;
    GPU source-only BanglaBERT and XLM-R), the source risk is the scorer's own held-out BanglaBait split, and the
    news cell is analysed both in full and without the anchors."""
    t0 = time.time(); a = anchors(); g = construct.linking_function(a); anc = set(a.normalized_title_sha256)
    meta = add_labels(preds(), g).drop_duplicates("row_id")
    tgt = meta[meta.dataset == "banglaclick"][["row_id", "y_r6", "y_al", "trigger_level", "fast_level"]].copy()
    tgt["y_tr"] = (tgt.trigger_level.fillna(0) >= 1).astype(float)
    # matched-prevalence non-source binarisation (R3-O14): journalistic-quality failures, FAST level >= 2
    tgt["y_fq"] = (tgt.fast_level.fillna(0) >= 2).astype(float)
    pool = inference_pool()[["row_id", "normalized_title_sha256", "y_r6"]].drop_duplicates("row_id")
    srclab = pd.concat([pool[["row_id", "y_r6"]], meta[meta.env == "banglabait:news"][["row_id", "y_r6"]]]).drop_duplicates("row_id")
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    scorers = {"tfidf_lr": sc[["row_id", "env", "seed", "p", "pi_train"]]}
    scorers.update({k: v for k, v in _xcell_scorers().items() if "|" not in k})
    rng = np.random.default_rng(C["bootstrap_seed"] + 36); rows = []
    for name, s in scorers.items():
        for sd, ss in s.groupby("seed"):
            src = ss[ss.env == "banglabait:news"].merge(srclab, on="row_id")
            if len(src) < 100:
                continue
            rs, ra = decompose.source_risk(src.p.to_numpy(), src.y_r6.to_numpy()); pi_s = float(ss.pi_train.iloc[0])
            cells = {}
            for env in ("banglaclick:facebook", "banglaclick:twitter", "banglaclick:youtube", "banglaclick:news"):
                e = ss[ss.env == env].drop_duplicates("row_id").merge(tgt, on="row_id").merge(pool[["row_id", "normalized_title_sha256"]], on="row_id")
                cells[env] = e
                if env == "banglaclick:news":
                    cells["banglaclick:news_nonanchor"] = e[~e.normalized_title_sha256.isin(anc)]
            for env, e in cells.items():
                p_, y = e.p.to_numpy(), e.y_r6.to_numpy()
                for proxy, col in (("level2", "y_al"), ("trigger", "y_tr"), ("fast2", "y_fq")):
                    ya = e[col].to_numpy(); c = decompose.components(p_, y, ya, pi_s, rs, ra)
                    perm = pd.DataFrame([{k: (cp := decompose.components(p_, y, rng.permutation(ya), pi_s, rs, ra))[f"{k}_R00"] - cp[f"{k}_RAP"]
                                          for k in ("nll", "brier")} for _ in range(n_perm)])
                    r = {"scorer": name, "seed": int(sd), "env": env, "proxy": proxy, "n": len(e)}
                    for k in ("nll", "brier"):
                        j = c[f"{k}_R00"] - c[f"{k}_RAP"]
                        r.update({f"{k}_gap": c[f"{k}_gap"], f"{k}_joint": j, f"{k}_joint_placebo_mean": float(perm[k].mean()),
                                  f"{k}_joint_excess": j - float(perm[k].mean()), f"{k}_p_perm": float((1 + (perm[k] >= j).sum()) / (1 + n_perm))})
                    rows.append(r)
    r = pd.DataFrame(rows); _write("E36", "placebo_blind_by_seed.csv", r)
    num = [c for c in r.columns if c not in ("scorer", "seed", "env", "proxy")]
    s_ = r.groupby(["proxy", "env", "scorer"])[num].mean().reset_index()
    for k in ("nll", "brier"):
        s_[f"{k}_excess_share"] = s_[f"{k}_joint_excess"] / s_[f"{k}_gap"]
        s_[f"{k}_placebo_share"] = s_[f"{k}_joint_placebo_mean"] / s_[f"{k}_gap"]
    _write("E36", "placebo_blind_summary.csv", s_)
    _manifest("E36", t0, {"n_perm": n_perm, "scorers": list(scorers), "source_risk": "each scorer's own held-out BanglaBait split",
                          "pi_source": "the scorer's training prevalence (pi_train)", "cells": "news full and news without anchors, plus the other BanglaClick cells"})

# ---------------------------------------------------------------- E7
def E7():
    from . import cues
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    it = add_labels(data.load_predictions(with_text=True), g).drop_duplicates("row_id").reset_index(drop=True)
    changes, extra = cues.audit(it)
    _write("E7", "cue_presence_change_by_cell.csv", changes)
    _write("E7", "v10_replica_match.json", extra["v10_replica_exact_match"])
    v11 = extra["v11"]; it11 = it.drop(columns=data.CUES).join(v11)
    _CACHE["cue_v11_items"] = it11
    _manifest("E7", t0)
    E2(cue_frame=it11, tag="_cues_v11")


# ---------------------------------------------------------------- E10 (CPU families)
def training_pool():
    a = anchors(); g = construct.linking_function(a)
    it = add_labels(data.load_predictions(with_text=True), g).drop_duplicates("row_id")
    tg = it[it.env != "banglabait:news"][["row_id", "title", "env", "cluster_id", "normalized_title_sha256", "y_r6", "y_al"]]
    tr = pd.read_parquet(paths.restored("data/derived/primary/stage03/clean_splits/banglabait_train_clean.parquet"))
    src = pd.DataFrame({"row_id": "bbtrain_" + tr.source_row_id.astype(str), "title": tr.title, "env": "banglabait:news", "cluster_id": "bbtitle:" + tr.normalized_title_sha256,
                        "normalized_title_sha256": tr.normalized_title_sha256, "y_r6": tr.label.astype(float), "y_al": tr.label.astype(float)})
    return pd.concat([src, tg], ignore_index=True)


def E10():
    from . import train_cpu
    t0 = time.time(); pool = training_pool()
    res = train_cpu.run_loeo(pool, C["seeds"][:3], pred_dir=paths.private_root() / "predictions" / "E10")
    _write("E10", "loeo_tfidf_results.csv", res)
    num = [c for c in res.columns if c not in ("label", "target", "protocol", "model", "seed")]
    _write("E10", "loeo_tfidf_summary.csv", res.groupby(["label", "target", "protocol", "model"])[num].mean().reset_index())
    _manifest("E10", t0, {"seeds": C["seeds"][:3], "dedup": "training items whose normalised title occurs in the held-out cell are removed"})


def E16():
    """Shift-correction baselines (MLLS prior shift, importance weighting) on the E10 LOEO splits."""
    from . import train_cpu
    t0 = time.time(); pool = training_pool()
    res = train_cpu.run_shift_baselines(pool, C["seeds"][:3], pred_dir=paths.private_root() / "predictions" / "E16")
    _write("E16", "shift_baselines_results.csv", res)
    num = [c for c in res.columns if c not in ("label", "target", "protocol", "model", "seed")]
    _write("E16", "shift_baselines_summary.csv", res.groupby(["label", "target", "protocol", "model"])[num].mean().reset_index())
    _manifest("E16", t0, {"seeds": C["seeds"][:3], "weights": "cross-fitted domain-classifier density ratio, clipped [0.1,10], mean-normalised"})


SYN_MU = 1.0  # score signal strength; see E15 manifest for the implied oracle AUROC


def E15():
    """Synthetic recovery of the decomposition with known ground truth (scope.synthetic)."""
    from . import synthetic
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    lv = data.banglaclick_levels().level.astype(int).to_numpy()
    pi_L = np.bincount(lv, minlength=4) / len(lv)
    raw, summ = synthetic.run(g, pi_L, n_anchor_list=[100, 250, 1083], lambdas=[0.0, 0.5, 1.0], deltas=[0.0, 0.5],
                              omegas=[0.0, 0.5, 1.0], reps=200, boot=100, seed=C["bootstrap_seed"], mu=SYN_MU)
    _write("E15", "synthetic_recovery_raw.csv", raw)
    _write("E15", "synthetic_recovery_summary.csv", summ)
    _manifest("E15", t0, {"g_true": [float(x) for x in g], "pi_L": [float(x) for x in pi_L], "mu": SYN_MU,
                          "evaluation_type": "synthetic (known ground truth); not real data"})


def _gather_predictions():
    """All saved LOEO predictions: TF-IDF (E10/E16) and transformers (Kaggle). Returns DataFrame of files."""
    import glob, os
    rows = []
    for f in [x for e in ("E10", "E16", "E22") for x in glob.glob(str(paths.private_root() / "predictions" / e / "*.parquet"))]:
        model, proto, lab, tgt, seed = os.path.basename(f)[:-8].split("__")
        rows.append(dict(model=model, protocol=proto, label=lab, target=tgt.replace("-", ":", 1), seed=int(seed[1:]), file=f, col="p"))
    seen = set()
    for f in sorted(glob.glob(str(paths.private_root() / "kaggle_out" / "full" / "**" / "pred_*.parquet"), recursive=True)):
        b = os.path.basename(f)
        if b in seen:
            continue
        seen.add(b); parts = b[:-8].split("_", 5)
        rec = dict(model=parts[1], protocol=parts[5] if len(parts) > 5 else "pooled_erm", label=parts[2],
                   target=parts[3].replace("-", ":", 1), seed=int(parts[4][1:]), file=f, col="p_calibrated")
        rows.append(rec)
        if rec["protocol"] == "source_only":  # source-only training never sees a regime-B label: one model, scored under both
            rows.append({**rec, "label": "aligned" if rec["label"] == "r6" else "r6"})
    out = pd.DataFrame(rows)
    return out.drop_duplicates(["model", "protocol", "label", "target", "seed"]) if len(out) else out


def E17():
    """Paired cluster-bootstrap comparison of protocols vs source-only (scope.compare)."""
    from . import compare
    t0 = time.time(); pool = inference_pool().set_index("row_id"); files = _gather_predictions()
    rng = np.random.default_rng(C["bootstrap_seed"]); out = []
    for (model, lab, tgt), g in files[~files.protocol.isin(["majority"] + ABLATIONS)].groupby(["model", "label", "target"]):
        ref = "source_only" if "source_only" in set(g.protocol) else "pooled_erm"
        if ref not in set(g.protocol) or g.protocol.nunique() < 2:
            continue
        ref_ids = pd.read_parquet(g.iloc[0].file).row_id.to_numpy()
        preds = {}
        for _, r in g.iterrows():
            d = pd.read_parquet(r.file).set_index("row_id").loc[ref_ids]
            preds.setdefault(r.protocol, []).append(d[r.col].to_numpy())
        ycol = "y_r6" if lab == "r6" else "y_al"
        res = compare.cell(preds, pool.loc[ref_ids, ycol].to_numpy(), pool.loc[ref_ids, "cluster_id"].to_numpy(),
                           ref, 1000, rng)
        res.insert(0, "target", tgt); res.insert(0, "label", lab); res.insert(0, "model", model); out.append(res)
        if {"latent_cuts", "pooled_erm"} <= set(preds):  # E22 vs the model it nests (equal cuts)
            r2 = compare.cell({k: preds[k] for k in ("pooled_erm", "latent_cuts")}, pool.loc[ref_ids, ycol].to_numpy(),
                              pool.loc[ref_ids, "cluster_id"].to_numpy(), "pooled_erm", 1000, rng)
            r2.insert(0, "target", tgt); r2.insert(0, "label", lab); r2.insert(0, "model", model); out.append(r2)
    res = pd.concat(out, ignore_index=True)
    # Holm family: baseline contrasts within a metric. in_domain and source_oracle use target labels and are
    # references, so they are excluded from the family; their p_holm is left empty.
    res["p_holm"] = np.nan
    fam = ~res.protocol.isin(["in_domain", "source_oracle"]) & res.p_wald.notna()
    for m, g in res[fam].groupby("metric"):
        res.loc[g.index, "p_holm"] = compare.holm(g.p_wald.to_numpy())
    _write("E17", "protocol_contrasts_cluster_bootstrap.csv", res)
    _manifest("E17", t0, {"draws": 1000, "reference": "source_only where available, else pooled_erm", "multiplicity": "Holm within metric over baseline contrasts (in_domain, source_oracle excluded), on Wald p from bootstrap SE",
                          "prediction_sets": int(len(files))})


def E18():
    """Real-data check of the target-label proxies on anchors, where the source label Y_A is observed.

    Uses LOEO models whose training excluded every title of the held-out BanglaClick news cell, so no
    model saw the anchors. For each prediction set on banglaclick:news restricted to anchor items:
    metrics of p against Y_A (truth), against the R6 label 1[L>=1], the hard aligned label 1[L>=t*], and
    the soft label g_hat(L) cross-fitted over 2 folds of anchor classes (g_hat never estimated on the
    item it labels). Also tests whether p predicts Y_A beyond L (logistic Y_A ~ C(L) + logit p, cluster-
    robust by anchor class): a nonzero slope means the soft proxy is not exact (Proposition 2).
    """
    import statsmodels.api as sm
    t0 = time.time(); pool = training_pool().set_index("row_id"); a = anchors().set_index("normalized_title_sha256")
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    files = _gather_predictions(); files = files[(files.target == "banglaclick:news") & ~files.protocol.isin(["majority", "in_domain"])]  # in_domain trains on target labels
    rng = np.random.default_rng(C["bootstrap_seed"]); rows, tests = [], []
    for _, r in files.iterrows():
        d = pd.read_parquet(r.file)
        h = pool.loc[d.row_id, "normalized_title_sha256"].to_numpy(); m = np.isin(h, a.index)
        d = d[m].copy(); d["h"] = h[m]; d["L"] = lv.loc[d.row_id].to_numpy(); d["ya"] = a.loc[d.h, "bb_label"].to_numpy().astype(float)
        p = np.clip(d[r.col].to_numpy(), 1e-6, 1 - 1e-6)
        cls = d.h.unique(); fold = dict(zip(cls, rng.permutation(len(cls)) % 2)); fd = d.h.map(fold).to_numpy()
        q = np.empty(len(d)); thr = {}
        for k in (0, 1):
            tr = a.loc[[c for c in cls if fold[c] != k]]
            g = construct.linking_function(tr); q[fd == k] = g[d.L.to_numpy()[fd == k]]
            thr[k] = max((1, 2, 3), key=lambda t: M.kappa(tr.bb_label, (tr.bc_level >= t).astype(int)))
        hard = np.where(fd == 0, d.L.to_numpy() >= thr[0], d.L.to_numpy() >= thr[1]).astype(float)
        labels = {"truth_YA": d.ya.to_numpy(), "r6": (d.L.to_numpy() >= 1).astype(float), "hard_aligned": hard, "soft_crossfit": q}
        for name, y in labels.items():
            out = {"model": r.model, "protocol": r.protocol, "train_label": r.label, "seed": r.seed, "proxy": name, "n": len(d)}
            out.update({k: f(y, p) for k, f in {"auroc": M.auroc, "nll": M.nll, "brier": M.brier}.items()}); rows.append(out)
        X = pd.get_dummies(pd.Categorical(d.L, categories=[0, 1, 2, 3]), prefix="L", drop_first=True).astype(float)
        X["logit_p"] = np.log(p / (1 - p)); X = sm.add_constant(X)
        fit = sm.Logit(d.ya.to_numpy(), X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.h)[0]})
        tests.append({"model": r.model, "protocol": r.protocol, "train_label": r.label, "seed": r.seed,
                      "beta_logit_p_given_L": fit.params["logit_p"], "se": fit.bse["logit_p"], "p_value": fit.pvalues["logit_p"], "n": len(d)})
    res = pd.DataFrame(rows)
    for met in ("auroc", "nll", "brier"):
        tru = res[res.proxy == "truth_YA"].set_index(["model", "protocol", "train_label", "seed"])[met]
        res[met + "_bias_vs_truth"] = res[met].to_numpy() - tru.loc[list(zip(res.model, res.protocol, res.train_label, res.seed))].to_numpy()
    _write("E18", "anchor_proxy_check.csv", res)
    _write("E18", "anchor_proxy_check_summary.csv", res.groupby(["model", "protocol", "train_label", "proxy"]).mean(numeric_only=True).reset_index())
    _write("E18", "score_beyond_level_test.csv", pd.DataFrame(tests))
    _manifest("E18", t0, {"crossfit_folds": 2, "models": "LOEO predictions on banglaclick:news; training excluded every title of that cell"})


# ---------------------------------------------------------------- E10T (GPU transformer predictions pulled from Kaggle)
def E10T():
    """Score transformer LOEO predictions with the same metric code as every other method."""
    import glob, os
    t0 = time.time(); pool = training_pool().set_index("row_id")
    files = sorted(set(glob.glob(str(paths.private_root() / "kaggle_out" / "full" / "**" / "pred_*.parquet"), recursive=True)))
    seen = {}
    for f in files:  # the same prediction may be pulled twice (e.g. from a collaborator copy); keep one per name
        seen.setdefault(os.path.basename(f), f)
    files = sorted(seen.values())
    rows = []; rep = []
    lv = data.banglaclick_levels().set_index("row_id").level
    anc_h = set(anchors().normalized_title_sha256)
    for f in files:
        parts = os.path.basename(f)[:-8].split("_", 5)  # pred_{model}_{label}_{target}_s{seed}[_{protocol}]
        _, model, lab, tgt, seed = parts[:5]; proto = parts[5] if len(parts) > 5 else "pooled_erm"
        tgt = tgt.replace("-", ":", 1); seed = int(seed[1:])
        p = pd.read_parquet(f)
        for lab_s in (("r6", "aligned") if proto == "source_only" else (lab,)):  # source-only: one model, both labels
            y = pool.loc[p.row_id, "y_r6" if lab_s == "r6" else "y_al"].to_numpy()
            r = M.all_metrics(y, p.p_calibrated.to_numpy(), hard=y)
            r.update(label=lab_s, target=tgt, protocol=proto, model=model, seed=seed); rows.append(r)
        if tgt == "banglaclick:news" and proto == "pooled_erm":
            h = pool.loc[p.row_id, "normalized_title_sha256"].isin(anc_h).to_numpy()
            for l in range(4):
                m = (lv.loc[p.row_id].to_numpy() == l)
                for a in (True, False):
                    mm = m & (h == a)
                    rep.append({"model": model, "label": lab, "seed": seed, "level": l, "anchor": a,
                                "mean_p": float(p.p_calibrated.to_numpy()[mm].mean()) if mm.any() else float("nan"), "n": int(mm.sum())})
    res = pd.DataFrame(rows)
    _write("E10", "loeo_transformer_results.csv", res)
    num = [c for c in res.columns if c not in ("label", "target", "protocol", "model", "seed")]
    _write("E10", "loeo_transformer_summary.csv", res.groupby(["label", "target", "protocol", "model"])[num].mean().reset_index())
    _write("E10", "anchor_representativeness_dedup_models.csv", pd.DataFrame(rep))
    _manifest("E10_transformer", t0, {"prediction_files": len(files), "metric_code": "scope.metrics.all_metrics (same as all methods)"})


# ---------------------------------------------------------------- E14: is the label a cluster-level label?
def E14():
    """Between-cluster share of label variance (eta^2) and share of items in label-pure clusters."""
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    it = add_labels(preds(), g).drop_duplicates("row_id")
    rows = []
    for env, e in it[it.env != "banglabait:news"].groupby("env"):
        for lab in ("y_r6", "y_al"):
            if lab == "y_al" and e.regime.iloc[0] != "B":
                continue
            y = e[lab].to_numpy(); cm = e.groupby("cluster_id")[lab].transform("mean").to_numpy()
            tot = np.sum((y - y.mean()) ** 2)
            eta2 = float(np.sum((cm - y.mean()) ** 2) / tot) if tot > 0 else float("nan")
            pure = float(np.mean((cm == 0) | (cm == 1)))
            big = e.groupby("cluster_id").size(); top = float(big.max() / len(e))
            rows.append({"env": env, "label": lab, "clusters": int(e.cluster_id.nunique()), "eta2_between_cluster": eta2,
                         "share_items_in_pure_clusters": pure, "largest_cluster_share": top})
    _write("E14", "cluster_label_homogeneity.csv", pd.DataFrame(rows))
    _manifest("E14", t0)


# ---------------------------------------------------------------- E11
def E11():
    t0 = time.time(); a = anchors(); g = construct.linking_function(a)
    df = add_labels(preds(), g); pi_s = pi_source()
    rows = []
    src = df[df.env == "banglabait:news"]
    for env, e_all in df[df.env != "banglabait:news"].groupby("env"):
        for m in C["models"]:
            e = e_all[(e_all.model == m) & (e_all.seed == 42)]
            s = src[(src.model == m) & (src.seed == 42)]
            p = priors.prior_adjust(e.p_calibrated.to_numpy(), pi_s, priors.mlls_em(e.p_calibrated.to_numpy(), pi_s))
            tau = M.brier(s.y_r6.to_numpy(), s.p_calibrated.to_numpy()) + 0.03
            for lab in ("y_r6", "y_al"):
                if lab == "y_al" and e.regime.iloc[0] != "B":
                    continue
                for r in audit.run_audit(p, e[lab].to_numpy(), tau, C["audit_budgets"], C["audit_replications"], C["bootstrap_seed"]):
                    r.update(env=env, model=m, label=lab); rows.append(r)
    _write("E11", "audit_results.csv", pd.DataFrame(rows))
    _manifest("E11", t0, {"seed_model": 42, "tolerance": "tau = source Brier + 0.03",
                          "deployed_model": "temperature-scaled source model, MLLS prior-corrected"})


# ---------------------------------------------------------------- E13
def E13():
    t0 = time.time()
    rows = fewcluster.run(C["cluster_sim_G"], C["cluster_sim_reps"], C["bootstrap_seed"])
    _write("E13", "few_cluster_size.csv", pd.DataFrame(rows))
    _manifest("E13", t0, {"simulation": True, "reps": C["cluster_sim_reps"], "bootstrap_draws_per_rep": 399})


def _source_fit_prevalence(seed):
    """Training prevalence of a news-fold source-only model: BanglaBait pool minus the news cell's titles, fit part
    of the same cluster-grouped 90/10 split that the GPU kernel and e19.blind_tfidf use (training clusters)."""
    key = ("pi_fit", seed)
    if key not in _CACHE:
        from sklearn.model_selection import GroupShuffleSplit
        pool = training_pool(); news = pool[pool.env == "banglaclick:news"]
        tr = pool[pool.env == "banglabait:news"]; tr = tr[~tr.normalized_title_sha256.isin(news.normalized_title_sha256)]
        fit_i, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed).split(tr, groups=tr.cluster_id))
        _CACHE[key] = float(tr.iloc[fit_i].y_r6.mean())
    return _CACHE[key]


def _xcell_scorers():
    """Transformer anchor-blind scorers from GPU source-only units (xcell_ + news pred_ files), if present."""
    import glob, os
    out = {}
    for f in sorted(glob.glob(str(paths.private_root() / "kaggle_out" / "full" / "**" / "xcell_*_source_only.parquet"), recursive=True)):
        parts = os.path.basename(f)[:-8].split("_")  # xcell_{model}_{label}_heldout-..._s{seed}_source_only
        model, seed = parts[1], int(parts[4][1:])
        news = glob.glob(str(paths.private_root() / "kaggle_out" / "full" / "**" / f"pred_{model}_{parts[2]}_banglaclick-news_s{seed}_source_only.parquet"), recursive=True)
        if not news:
            continue
        x = pd.read_parquet(f)[["row_id", "env", "p_calibrated"]]
        n = pd.read_parquet(news[0])[["row_id", "p_calibrated"]].assign(env="banglaclick:news")
        parts_ = [x, n]
        # Source held-out reference (w11/w12 reruns): the same model on its cluster-grouped validation split of
        # BanglaBait. Deterministic fine-tuning makes it the same model as the xcell_ file (checked in E20).
        sv = glob.glob(str(paths.private_root() / "kaggle_out" / "full" / "**" / os.path.basename(f).replace("xcell_", "srcval_")), recursive=True)
        if sv:
            parts_.append(pd.read_parquet(sv[0])[["row_id", "p_calibrated"]].assign(env="banglabait:news"))
        fr = pd.concat(parts_, ignore_index=True).rename(columns={"p_calibrated": "p"}).assign(seed=seed, pi_train=_source_fit_prevalence(seed))
        out.setdefault(model, []).append(fr.drop_duplicates("row_id"))
    out = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    # Validation-only scorers: every LOEO prediction set on the news cell (training excluded all its titles,
    # hence every anchor). They enter V1-V3 only; the application needs the same model on every cell.
    f = _gather_predictions()
    f = f[(f.target == "banglaclick:news") & f.protocol.isin(["pooled_erm", "group_dro"])]
    for (m, pr, lab), g in f.groupby(["model", "protocol", "label"]):
        fr = [pd.read_parquet(r.file)[["row_id", r.col]].rename(columns={r.col: "p"}).assign(env="banglaclick:news", seed=r.seed)
              for r in g.itertuples()]
        out[f"{m}|{pr}|{lab}"] = pd.concat(fr, ignore_index=True)
    return out


def E19():
    """Score-conditional anchor linking: validation on anchors and application to every regime-B cell."""
    from . import e19
    t0 = time.time(); pool = training_pool(); anc = anchors()
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    st = data.load_predictions(with_text=True); st = st[st.env == "banglabait:news"].drop_duplicates("row_id")
    src_test = st[["row_id", "env", "title"]]; src_y = st.set_index("row_id").label.astype(float)
    pa = pool[pool.env == "banglabait:news"].set_index("row_id").y_r6.astype(float); src_y = pd.concat([src_y, pa[~pa.index.isin(src_y.index)]])  # transformer scorers: source held-out rows come from the training pool
    sc, v1, v2, v3, pt, bt, gaps = e19.run(pool, src_test, anc, lv, src_y, C["seeds"][:3], C["bootstrap_seed"], _write,
                                    boot=300, extra_scorers=_xcell_scorers(), pool_inf=inference_pool())
    # reproduction check: blind TF-IDF on the news cell == E10 source-only news predictions
    chk = []
    for s in C["seeds"][:3]:
        ref = pd.read_parquet(paths.private_root() / "predictions" / "E10" / f"tfidf_lr__source_only__r6__banglaclick-news__s{s}.parquet").set_index("row_id").p
        mine = sc[(sc.seed == s) & (sc.env == "banglaclick:news")].set_index("row_id").p.loc[ref.index]
        chk.append(float(np.abs(mine.to_numpy() - ref.to_numpy()).max()))
    pdir = paths.private_root() / "predictions" / "E19"; pdir.mkdir(parents=True, exist_ok=True)
    sc.to_parquet(pdir / "blind_tfidf_scores.parquet", index=False)
    _write("E19", "v1_crossfit_anchor_validation.csv", v1)
    _write("E19", "v1_summary.csv", v1.groupby(["scorer", "proxy"]).agg(
        **{f"{m}_bias_mean": (f"{m}_bias", "mean") for m in ("auroc", "nll", "brier")},
        **{f"{m}_bias_sd": (f"{m}_bias", "std") for m in ("auroc", "nll", "brier")},
        label_nll_vs_YA=("label_nll_vs_YA", "mean")).reset_index())
    raw_dir = paths.private_root() / "results_raw" / "E19"; raw_dir.mkdir(parents=True, exist_ok=True)  # per-draw files are large; summaries stay in the repo
    v2.to_csv(raw_dir / "v2_selection_stress.csv", index=False, float_format="%.6g")
    _write("E19", "v2_summary.csv", v2.groupby(["scorer", "kappa_score", "delta_label", "proxy"]).agg(
        **{f"{m}_bias_mean": (f"{m}_bias", "mean") for m in ("auroc", "nll", "brier", "prev")},
        **{f"{m}_rmse": (f"{m}_bias", lambda v: float(np.sqrt(np.mean(np.square(v))))) for m in ("auroc", "nll", "prev")}).reset_index())
    v3.to_csv(raw_dir / "v3_anchor_budget.csv", index=False, float_format="%.6g")
    _write("E19", "selection_gap_calibration.csv", gaps)
    _write("E19", "v3_summary.csv", v3.groupby(["scorer", "n_anchors", "proxy"]).agg(
        auroc_bias_mean=("auroc_bias", "mean"), auroc_sd=("auroc_bias", "std"), nll_bias_mean=("nll_bias", "mean"),
        nll_sd=("nll_bias", "std"), auroc_rmse=("auroc_bias", lambda v: float(np.sqrt(np.mean(np.square(v)))))).reset_index())
    _write("E19", "application_by_seed.csv", pt)
    summ = pt.groupby(["scorer", "env", "label"]).mean(numeric_only=True).reset_index().drop(columns="seed")
    q = lambda v, a: float(np.nanpercentile(v, a))
    ci = bt.groupby(["scorer", "env", "label"]).agg(**{f"{m}_{k}": (m, (lambda v, a=a: q(v, a))) for m in
                                                     ("auroc", "nll", "prevalence", "nll_residual_after_prior") for k, a in (("lo", 2.5), ("hi", 97.5))}).reset_index()
    _write("E19", "application_summary.csv", summ.merge(ci, on=["scorer", "env", "label"]))
    # paired contrasts SCL(gamma=1) - hard aligned, from the same bootstrap draws
    w = bt.pivot_table(index=["scorer", "env", "draw"], columns="label", values=["auroc", "nll"])
    con = []
    for (scn, env), g in w.groupby(level=[0, 1]):
        for m in ("auroc", "nll"):
            for ref in ("hard_aligned", "scl_g0", "scl_lin_g1"):
                dlt = g[(m, "scl_g1")] - g[(m, ref)]
                con.append({"scorer": scn, "env": env, "metric": m, "contrast": f"scl_g1 - {ref}", "mean": float(dlt.mean()),
                            "lo": q(dlt, 2.5), "hi": q(dlt, 97.5)})
    _write("E19", "application_contrasts.csv", pd.DataFrame(con))
    _manifest("E19", t0, {"scorers": sorted(set(sc.scorer)) + sorted(_xcell_scorers()), "seeds": C["seeds"][:3], "gammas": [0, .25, .5, .75, 1],
                          "v1": "5-fold publisher-cluster cross-fit on anchors, 20 fold draws", "v3": "anchor budget 50-800, cluster-wise subsamples, 200 draws", "v2": "200 draws; kappa_score in {0,1,2}, delta_label in {0,1}; 60% target fit share",
                          "bootstrap": "300 draws; anchor publisher clusters (link refit) x target clusters; seed-averaged",
                          "repro_check_max_abs_diff_vs_E10_source_only_news": max(chk),
                          "primary_link": "flexible score function (linear spline, hinges at anchor quartiles of the logit); chosen because the linear link "
                                          "is misspecified for bimodal transformer logits (diagnosed in V2); both are reported, and V1 gives the cross-fitted anchor NLL of each"})


def E20():
    """Sharp partial-identification bounds for source-construct risk on regime-B cells (scope.bounds, scope.e20)."""
    from . import e20
    t0 = time.time(); pool = inference_pool(); anc = anchors(); rng = np.random.default_rng(C["bootstrap_seed"] + 20)
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    st = data.load_predictions(); src_y = st[st.env == "banglabait:news"].drop_duplicates("row_id").set_index("row_id").label.astype(float)
    # BanglaBait training-pool labels (regime A; identical under both regime-B label definitions) for the transformer
    # scorers' source held-out split
    pa = pool[pool.env == "banglabait:news"].set_index("row_id").y_r6.astype(float)
    src_y = pd.concat([src_y, pa[~pa.index.isin(src_y.index)]])
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")  # E19's anchor-blind scorer
    scorers = {"tfidf_lr": sc[["row_id", "env", "seed", "p"]]}
    scorers.update({k: v for k, v in _xcell_scorers().items() if "|" not in k})  # transformer source-only scorers, when returned
    mc, va, pt, bt, rel = e20.run(scorers, pool, anc, lv, src_y, rng, boot=300)
    _write("E20", "m_check.csv", mc)
    _write("E20", "validation_by_fold.csv", va)
    _write("E20", "validation_summary.csv", va.groupby(["scorer", "metric"]).agg(
        coverage_AL=("in_AL", "mean"), coverage_ALM=("in_ALM", "mean"), width_AL=("width_AL", "mean"), width_ALM=("width_ALM", "mean"),
        mean_miss_ALM=("dist_ALM", "mean"), truth_minus_const=("truth_minus_const", "mean"), n_folds=("truth", "size")).reset_index())
    _write("E20", "identified_sets_by_seed.csv", pt)
    summ = pt.groupby(["scorer", "env"]).mean(numeric_only=True).reset_index().drop(columns="seed")
    q = lambda v, a: float(np.nanpercentile(v, a))
    cs = []
    for (scn, env), g in bt.groupby(["scorer", "env"]):
        row = {"scorer": scn, "env": env}
        for m in ("auroc", "nll", "brier"):
            for a in ("AL", "ALM"):
                row[f"{m}_{a}_cs_lo"] = q(g[f"{m}_{a}_lo"], 2.5); row[f"{m}_{a}_cs_hi"] = q(g[f"{m}_{a}_hi"], 97.5)
        row["prevalence_AL_lo"], row["prevalence_AL_hi"] = q(g.prevalence_AL, 2.5), q(g.prevalence_AL, 97.5)
        cs.append(row)
    _write("E20", "identified_sets_summary.csv", summ.merge(pd.DataFrame(cs), on=["scorer", "env"]))
    r = rel[rel.metric != "auroc_breakdown_vs_source"]
    _write("E20", "relaxation_summary.csv", r.groupby(["scorer", "env", "metric", "delta"]).mean(numeric_only=True).reset_index().drop(columns="seed"))
    bk = rel[rel.metric == "auroc_breakdown_vs_source"]
    _write("E20", "breakdown_vs_source_auroc.csv", bk[["scorer", "env", "seed", "side", "delta_star"]])
    _manifest("E20", t0, {"scorers": sorted(scorers), "bootstrap": "300 draws; anchor publisher clusters (link refit) x target clusters; seed-averaged; "
                          "confidence set = [2.5th pct of lower end, 97.5th pct of upper end]",
                          "assumptions": {"A0": "none", "AL": "E_e[h|L=l] = g(l) (level-link transport)", "M": "h non-decreasing in score within level"},
                          "relaxation": "logit g(l) +- delta, delta in {0, .25, .5, 1}; AUROC by 9-point grid per level",
                          "validation": "5-fold publisher-cluster cross-fit on news anchors, 20 draws"})


def E21():
    """Design-based target auditing: model-assisted anchor sampling, validated on news anchors (truth known)."""
    from . import e21, e19
    t0 = time.time(); pool = inference_pool(); anc = anchors(); rng = np.random.default_rng(C["bootstrap_seed"] + 21)
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    scorers = {"tfidf_lr": sc[["row_id", "env", "seed", "p"]]}
    scorers.update({k: v for k, v in _xcell_scorers().items() if "|" not in k})
    sims = []
    for name, s in scorers.items():
        for sd in sorted(s.seed.unique()):
            d = e19.anchor_items(s[s.seed == sd], pool, anc, lv)
            r = e21.simulate(d, [25, 50, 100, 150, 200], 300, rng); r["scorer"], r["seed"] = name, sd; sims.append(r)
    sim = pd.concat(sims, ignore_index=True)
    sim[["auroc_cover", "nll_cover"]] = sim[["auroc_cover", "nll_cover"]].astype(float)  # bool/NaN mix is object dtype otherwise
    raw_dir = paths.private_root() / "results_raw" / "E21"; raw_dir.mkdir(parents=True, exist_ok=True)
    sim.to_csv(raw_dir / "design_simulation.csv", index=False, float_format="%.6g")
    rmse = lambda v: float(np.sqrt(np.nanmean(np.square(v))))
    _write("E21", "design_summary.csv", sim.groupby(["scorer", "n", "design", "estimator"]).agg(
        auroc_bias=("auroc_err", "mean"), auroc_rmse=("auroc_err", rmse), nll_bias=("nll_err", "mean"), nll_rmse=("nll_err", rmse),
        auroc_ci_coverage=("auroc_cover", "mean"), nll_ci_coverage=("nll_cover", "mean"), draws=("auroc_err", "size"), N=("N", "mean")).reset_index())
    _manifest("E21", t0, {"scorers": sorted(scorers), "population": "news anchors of a random half of publisher clusters per draw; "
                          "working link = flexible SCL fitted on the other half", "draws_per_seed": 300, "budgets": [25, 50, 100, 150, 200],
                          "designs": ["srs", "level_prop", "level_x_score_neyman"], "estimators": ["sample_only", "model_only", "diff", "scl_refit"],
                          "ci": "95% normal, stratified design variance with fpc; AUROC by linearisation"})


def E22():
    """Latent-intensity model with regime-specific cut-points (scope.latent), TF-IDF features, E10 LOEO splits."""
    from . import latent, train_cpu
    from scipy.special import expit
    from sklearn.model_selection import GroupShuffleSplit
    t0 = time.time(); pool = training_pool()
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    pool["regime"] = pool.env.str.split(":").str[0].map({"banglabait": 0, "banglaclick": 1, "baitbuster": 2})
    pool["yy"] = pool.y_r6
    b = pool.regime == 1; pool.loc[b, "yy"] = lv.loc[pool.loc[b, "row_id"]].to_numpy().astype(float)
    construct_of = {("r6", 1): "B1", ("aligned", 1): "B2"}
    rows, cuts = [], []
    pdir = paths.private_root() / "predictions" / "E22"
    for tgt in train_cpu.TARGETS:
        test = pool[pool.env == tgt]; treg = int(test.regime.iloc[0])
        train = pool[pool.env != tgt]; train = train[~train.normalized_title_sha256.isin(test.normalized_title_sha256)]
        for seed in C["seeds"][:3]:
            fit_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed).split(train, groups=train.cluster_id))
            tr, va = train.iloc[fit_i], train.iloc[val_i]
            feats = train_cpu.featurizer(); Xtr = feats.fit_transform(tr.title)
            m = latent.fit(Xtr, tr.regime.to_numpy(), tr.yy.to_numpy())
            Xva, Xte = feats.transform(va.title), feats.transform(test.title)
            cuts.append({"target": tgt, "seed": seed, "tau_A": m["tau_A"], "tau_C": m["tau_C"], "has_C": m["has_C"],
                         **{f"theta_{k + 1}": m["theta"][k] for k in range(3)}, "converged": m["converged"]})
            for lab in ("r6", "aligned"):
                con = construct_of.get((lab, treg), "A" if treg == 0 else "C")
                # temperature on the validation split, each item under its own regime's binary construct
                fv = Xva @ m["w"]; reg_v = va.regime.to_numpy(); yv = va.yy.to_numpy()
                tcut = {"r6": 1, "aligned": 2}[lab]
                zv = np.where(reg_v == 0, fv - latent.cut(m, "A"), np.where(reg_v == 2, fv - latent.cut(m, "C"), fv - latent.cut(m, f"B{tcut}")))
                ybin = np.where(reg_v == 1, (yv >= tcut).astype(float), yv)
                T = train_cpu.fit_temperature(zv, ybin)
                p = expit(latent.score(m, Xte, con) / T)
                ycol = "y_r6" if lab == "r6" else "y_al"; y = test[ycol].to_numpy()
                r = M.all_metrics(y, p, hard=y)
                r.update(label=lab, target=tgt, protocol="latent_cuts", model="tfidf_lr", seed=seed, construct=con,
                         cut_identified=bool(treg != 2 or m["has_C"]))
                rows.append(r)
                train_cpu._save_pred(pdir, "tfidf_lr", "latent_cuts", lab, tgt, seed, test.row_id, p)
    res = pd.DataFrame(rows)
    _write("E22", "latent_cuts_results.csv", res)
    _write("E22", "cut_points.csv", pd.DataFrame(cuts))
    num = [c for c in res.columns if c not in ("label", "target", "protocol", "model", "seed", "construct", "cut_identified")]
    _write("E22", "latent_cuts_summary.csv", res.groupby(["label", "target", "protocol", "model", "construct"])[num].mean().reset_index())
    _manifest("E22", t0, {"seeds": C["seeds"][:3], "splits": "identical to E10 (same dedup, GroupShuffleSplit seed, featuriser)",
                          "penalty": "||w||^2/2 (liblinear C=1 scale)", "optimizer": "L-BFGS-B, maxiter 500",
                          "baitbuster_target": "regime C absent from training when held out: source cut tau_A used (flagged cut_identified=False)"})


def E23():
    """Ablations of the regime cut-point model (E22), TF-IDF features, identical LOEO splits and seeds.

    regime_bias     shared w, one intercept per regime, regime-B labels binarised at the evaluated cut (one fit per
                    label). Removes the ordinal structure: tests whether the rubric levels matter beyond regime offsets.
    latent_noanchor E22 model with every title that is labelled by two regimes in the training set removed. Tests
                    whether the common items (anchors) matter for the fitted model.
    same_regime     plain logistic regression on the other cells of the target's own regime only (regime-B targets).
                    Tests whether cross-corpus data helps at all once the label definition is held fixed.
    Contrasts: each ablation vs latent_cuts (E22) by paired cluster bootstrap; Holm within metric over this family.
    """
    from . import latent, train_cpu, compare
    from scipy.special import expit
    from sklearn.model_selection import GroupShuffleSplit
    t0 = time.time(); pool = training_pool()
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    pool["regime"] = pool.env.str.split(":").str[0].map({"banglabait": 0, "banglaclick": 1, "baitbuster": 2})
    pool["yy"] = pool.y_r6
    b = pool.regime == 1; pool.loc[b, "yy"] = lv.loc[pool.loc[b, "row_id"]].to_numpy().astype(float)
    construct_of = {("r6", 1): "B1", ("aligned", 1): "B2"}
    rows = []; pdir = paths.private_root() / "predictions" / "E23"
    for tgt in train_cpu.TARGETS:
        test = pool[pool.env == tgt]; treg = int(test.regime.iloc[0])
        train = pool[pool.env != tgt]; train = train[~train.normalized_title_sha256.isin(test.normalized_title_sha256)]
        for seed in C["seeds"][:3]:
            fit_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed).split(train, groups=train.cluster_id))
            tr, va = train.iloc[fit_i], train.iloc[val_i]
            feats = train_cpu.featurizer(); Xtr = feats.fit_transform(tr.title)
            Xva, Xte = feats.transform(va.title), feats.transform(test.title)
            reg_tr, reg_va = tr.regime.to_numpy(), va.regime.to_numpy()

            def record(proto, lab, p, extra=None):
                ycol = "y_r6" if lab == "r6" else "y_al"; y = test[ycol].to_numpy()
                r = M.all_metrics(y, p, hard=y); r.update(label=lab, target=tgt, protocol=proto, model="tfidf_lr", seed=seed, **(extra or {}))
                rows.append(r); train_cpu._save_pred(pdir, "tfidf_lr", proto, lab, tgt, seed, test.row_id, p)

            # (1) latent model without anchors
            h = tr.groupby("normalized_title_sha256").regime.nunique(); multi = set(h[h > 1].index)
            keep = ~tr.normalized_title_sha256.isin(multi).to_numpy()
            m = latent.fit(Xtr[keep], reg_tr[keep], tr.yy.to_numpy()[keep])
            for lab in ("r6", "aligned"):
                con = construct_of.get((lab, treg), "A" if treg == 0 else "C"); tcut = {"r6": 1, "aligned": 2}[lab]
                fv = Xva @ m["w"]; yv = va.yy.to_numpy()
                zv = np.where(reg_va == 0, fv - latent.cut(m, "A"), np.where(reg_va == 2, fv - latent.cut(m, "C"), fv - latent.cut(m, f"B{tcut}")))
                T = train_cpu.fit_temperature(zv, np.where(reg_va == 1, (yv >= tcut).astype(float), yv))
                record("latent_noanchor", lab, expit(latent.score(m, Xte, con) / T), {"anchors_removed": int((~keep).sum())})
            # (2) regime offsets only (binary labels), one fit per label definition
            for lab in ("r6", "aligned"):
                tcut = {"r6": 1, "aligned": 2}[lab]
                ytr = np.where(reg_tr == 1, (tr.yy.to_numpy() >= tcut).astype(float), tr.yy.to_numpy())
                mb = latent.fit_bias(Xtr, reg_tr, ytr)
                yv = va.yy.to_numpy(); yvb = np.where(reg_va == 1, (yv >= tcut).astype(float), yv)
                T = train_cpu.fit_temperature(latent.score_bias(mb, Xva, reg_va), yvb)
                record("regime_bias", lab, expit(latent.score_bias(mb, Xte, np.full(Xte.shape[0], treg)) / T),
                       {"cut_identified": bool(treg != 2 or mb["has_C"])})
            # (3) same-regime training only (regime-B targets)
            if treg == 1:
                s_tr, s_va = reg_tr == 1, reg_va == 1
                for lab in ("r6", "aligned"):
                    tcut = {"r6": 1, "aligned": 2}[lab]
                    lr = train_cpu.fit_lr(Xtr[s_tr], (tr.yy.to_numpy()[s_tr] >= tcut).astype(int), seed=seed)
                    T = train_cpu.fit_temperature(lr.decision_function(Xva[s_va]), (va.yy.to_numpy()[s_va] >= tcut).astype(float))
                    record("same_regime", lab, expit(lr.decision_function(Xte) / T))
    res = pd.DataFrame(rows)
    _write("E23", "ablation_results.csv", res)
    num = [c for c in res.columns if c not in ("label", "target", "protocol", "model", "seed", "cut_identified")]
    _write("E23", "ablation_summary.csv", res.groupby(["label", "target", "protocol", "model"])[num].mean().reset_index())
    _manifest("E23", t0, {"seeds": C["seeds"][:3], "splits": "identical to E10/E22"})
    E23C()


def E23C():
    """Paired cluster-bootstrap contrasts of the E23 ablations vs the full cut-point model (publisher clusters)."""
    from . import compare
    t0 = time.time(); pdir = paths.private_root() / "predictions" / "E23"
    files = _gather_predictions(); files = files[files.model == "tfidf_lr"]
    import glob, os
    e23 = []
    for f in glob.glob(str(pdir / "*.parquet")):
        model, proto, lab, tgt, sd = os.path.basename(f)[:-8].split("__")
        e23.append(dict(model=model, protocol=proto, label=lab, target=tgt.replace("-", ":", 1), seed=int(sd[1:]), file=f, col="p"))
    files = pd.concat([files, pd.DataFrame(e23)], ignore_index=True)
    pidx = inference_pool().set_index("row_id"); rng = np.random.default_rng(C["bootstrap_seed"] + 23); out = []
    keep_p = ["latent_cuts", "latent_noanchor", "regime_bias", "same_regime", "pooled_erm", "source_only"]
    for (lab, tgt), g in files[files.protocol.isin(keep_p)].groupby(["label", "target"]):
        if "latent_cuts" not in set(g.protocol):
            continue
        ref_ids = pd.read_parquet(g[g.protocol == "latent_cuts"].iloc[0].file).row_id.to_numpy(); preds = {}
        for _, r in g.iterrows():
            preds.setdefault(r.protocol, []).append(pd.read_parquet(r.file).set_index("row_id").loc[ref_ids][r.col].to_numpy())
        ycol = "y_r6" if lab == "r6" else "y_al"
        cr = compare.cell(preds, pidx.loc[ref_ids, ycol].to_numpy(), pidx.loc[ref_ids, "cluster_id"].to_numpy(), "latent_cuts", 1000, rng)
        cr.insert(0, "target", tgt); cr.insert(0, "label", lab); out.append(cr)
    ct = pd.concat(out, ignore_index=True); ct["p_holm"] = np.nan
    fam = ct.protocol.isin(["latent_noanchor", "regime_bias", "same_regime"]) & ct.p_wald.notna()
    for mt, g in ct[fam].groupby("metric"):
        ct.loc[g.index, "p_holm"] = compare.holm(g.p_wald.to_numpy())
    _write("E23", "ablation_contrasts_vs_latent_cuts.csv", ct)
    _manifest("E23", t0, {"seeds": C["seeds"][:3], "splits": "identical to E10/E22", "reference": "latent_cuts (E22)", "clusters": "publisher (inference_pool)",
                          "multiplicity": "Holm within metric over the three ablation protocols vs latent_cuts; pooled_erm/source_only rows are descriptive"})


def E23T():
    """E28: ablations of the regime cut-point model for the transformers (BanglaBERT, XLM-R; Kaggle LOEO runs).
    Same contrasts as E23C. Every protocol, the full model included, is restricted to the seeds the ablations were
    run with (C["seeds"][:3]), so that the contrasts compare equal seed sets."""
    from . import compare
    t0 = time.time(); files = _gather_predictions(); seeds = list(C["seeds"][:3])
    files = files[files.model.isin(["banglabert", "xlmr"]) & files.seed.isin(seeds)]
    pidx = inference_pool().set_index("row_id"); rng = np.random.default_rng(C["bootstrap_seed"] + 28); out = []
    keep_p = ["latent_cuts", "latent_noanchor", "regime_bias", "same_regime", "pooled_erm", "source_only"]
    for (model, lab, tgt), g in files[files.protocol.isin(keep_p)].groupby(["model", "label", "target"]):
        if "latent_cuts" not in set(g.protocol):
            continue
        ref_ids = pd.read_parquet(g[g.protocol == "latent_cuts"].iloc[0].file).row_id.to_numpy(); preds = {}
        for _, r in g.iterrows():
            preds.setdefault(r.protocol, []).append(pd.read_parquet(r.file).set_index("row_id").loc[ref_ids][r.col].to_numpy())
        ycol = "y_r6" if lab == "r6" else "y_al"
        cr = compare.cell(preds, pidx.loc[ref_ids, ycol].to_numpy(), pidx.loc[ref_ids, "cluster_id"].to_numpy(), "latent_cuts", 1000, rng)
        cr.insert(0, "target", tgt); cr.insert(0, "label", lab); cr.insert(0, "model", model)
        cr["n_seeds"] = cr.protocol.map({k: len(v) for k, v in preds.items()}); out.append(cr)
    ct = pd.concat(out, ignore_index=True); ct["p_holm"] = np.nan
    fam = ct.protocol.isin(["latent_noanchor", "regime_bias", "same_regime"]) & ct.p_wald.notna()
    for (m_, mt), g in ct[fam].groupby(["model", "metric"]):
        ct.loc[g.index, "p_holm"] = compare.holm(g.p_wald.to_numpy())
    _write("E28", "ablation_contrasts_vs_latent_cuts_transformers.csv", ct)
    _manifest("E28", t0, {"seeds": seeds, "models": ["banglabert", "xlmr"], "reference": "latent_cuts",
                          "clusters": "publisher/channel (inference_pool)", "draws": 1000,
                          "multiplicity": "Holm within (model, metric) over the three ablation protocols vs latent_cuts; pooled_erm/source_only rows descriptive",
                          "inputs": "Kaggle LOEO transformer predictions (E10/E28/E29 units)"})


ABLATIONS = ["latent_noanchor", "regime_bias", "same_regime"]  # tested against the full cut-point model in E23/E28, not in the benchmark family


def _jackknife_contrasts(pool):
    """Leave-one-cluster-out jackknife t-tests for the benchmark protocol contrasts (E24 M-08)."""
    from . import e24
    from . import compare
    files = _gather_predictions(); pidx = pool.set_index("row_id"); out = []
    for (model, lab, tgt), gg in files[~files.protocol.isin(["majority"] + ABLATIONS)].groupby(["model", "label", "target"]):
        if "source_only" not in set(gg.protocol):
            continue
        ref_ids = pd.read_parquet(gg.iloc[0].file).row_id.to_numpy(); P = {}
        for _, r in gg.iterrows():
            P.setdefault(r.protocol, []).append(pd.read_parquet(r.file).set_index("row_id").loc[ref_ids][r.col].to_numpy())
        P = {k: np.mean(v, axis=0) for k, v in P.items()}
        y = pidx.loc[ref_ids, "y_r6" if lab == "r6" else "y_al"].to_numpy(); cl = pidx.loc[ref_ids, "cluster_id"].to_numpy()
        pairs = [(p, "source_only") for p in P if p not in ("source_only", "in_domain", "source_oracle")]
        if {"latent_cuts", "pooled_erm"} <= set(P):
            pairs.append(("latent_cuts", "pooled_erm"))
        for pr, ref in pairs:
            for mt in ("auroc", "nll"):
                d0, se, p, G = e24.jackknife_contrast(y, cl, P[ref], P[pr], mt)
                out.append({"model": model, "label": lab, "target": tgt, "protocol": pr, "reference": ref, "metric": mt,
                            "diff": d0, "se_jack": se, "p_jack_t": p, "clusters": G})
    jk = pd.DataFrame(out); jk["p_holm_jack"] = np.nan
    fam = jk.p_jack_t.notna() & ~jk.protocol.isin(["source_mlls"])
    for mt, gg in jk[fam].groupby("metric"):
        jk.loc[gg.index, "p_holm_jack"] = compare.holm(gg.p_jack_t.to_numpy())
    return jk


def E24J():
    """Re-run only the E24 jackknife contrasts (after new LOEO seeds); other E24 outputs are unchanged."""
    t0 = time.time(); jk = _jackknife_contrasts(inference_pool())
    _write("E24", "protocol_contrasts_jackknife.csv", jk)
    _manifest("E24J", t0, {"output": "results/scope_v1/E24/protocol_contrasts_jackknife.csv", "jackknife": "leave-one-cluster-out, t with G-1 df, Holm within metric (prior correction excluded)", "excluded": ABLATIONS})


def E24():
    """Reviewer-requested robustness analyses (scope.e24); no model is retrained."""
    from . import e24, e19, decompose
    t0 = time.time(); a = anchors(); g = construct.linking_function(a); rng = np.random.default_rng(C["bootstrap_seed"] + 24)
    # (M-06) binarisations of the rubric against the source label on anchors
    b, cf = e24.binarisations(a, rng)
    _write("E24", "binarisations_on_anchors.csv", b); _write("E24", "binarisations_crossfit.json", cf)
    df = add_labels(preds(), g); pi_s = pi_source()
    best_alt = b[~b.cut.str.startswith("level>=")].sort_values("kappa").cut.iloc[-1]
    rows = []
    for (env, m, s), e in df[df.regime == "B"].groupby(["env", "model", "seed"]):
        cc = e24.candidate_cuts(e, level="level")
        for k in dict.fromkeys(["level>=1", "level>=2", "trigger>=1", best_alt]):
            if cc[k].min() < cc[k].max():
                rows.append({"env": env, "model": m, "seed": s, "cut": k, "auroc": M.auroc(cc[k], e.p_calibrated.to_numpy()),
                             "nll": M.nll(cc[k], e.p_calibrated.to_numpy()), "prevalence": float(cc[k].mean())})
    _write("E24", "frozen_auroc_by_binarisation.csv", pd.DataFrame(rows).groupby(["env", "model", "cut"]).mean(numeric_only=True).reset_index().drop(columns="seed"))
    # (M-02) component-based link transport -> implied delta per platform
    lvf = data.banglaclick_levels(); pool = inference_pool(); aset = set(a.normalized_title_sha256)
    cells = {}
    for env in ("banglaclick:news", "banglaclick:facebook", "banglaclick:youtube", "banglaclick:twitter"):
        ids = pool[pool.env == env]
        cells[env] = lvf[lvf.row_id.isin(ids.row_id)].reset_index(drop=True)
        if env == "banglaclick:news":
            na = ids[~ids.normalized_title_sha256.isin(aset)].row_id
            cells["banglaclick:news_nonanchor"] = lvf[lvf.row_id.isin(na)].reset_index(drop=True)
    _write("E24", "component_link_transport.csv", e24.component_link(a, cells, rng, boot=500))
    _write("E24", "component_mix_by_level.csv", e24.component_mix({**cells, "anchors": a.rename(columns={"bc_level": "level"})}))
    # (M-10) BanglaClick YouTube without its dominant channel
    src = df[df.env == "banglabait:news"]; yt = df[df.env == "banglaclick:youtube"]
    top = yt.drop_duplicates("row_id").cluster_id.value_counts().index[0]; rows = []
    for (m, s), e in yt.groupby(["model", "seed"]):
        sm = src[(src.model == m) & (src.seed == s)]; rs, ra = decompose.source_risk(sm.p_calibrated.to_numpy(), sm.y_r6.to_numpy())
        for sub, ee in (("all", e), ("without_top_channel", e[e.cluster_id != top])):
            c = decompose.components(ee.p_calibrated.to_numpy(), ee.y_r6.to_numpy(), ee.y_al.to_numpy(), pi_s, rs, ra)
            rows.append({"subset": sub, "model": m, "seed": s, "n": len(ee), "clusters": ee.cluster_id.nunique(),
                         "auroc_r6": c["auroc_R00"], "auroc_aligned": c["auroc_RA"], **{k: c[k] for k in ("nll_gap", "nll_construct", "nll_prior", "nll_residual", "prev_r6", "prev_aligned")}})
    _write("E24", "youtube_without_top_channel.csv", pd.DataFrame(rows).groupby(["subset", "model"]).mean(numeric_only=True).reset_index().drop(columns="seed"))
    # (M-14) metric suite of the frozen models
    rows = []
    for (env, m, s), e in df.groupby(["env", "model", "seed"]):
        for lab in (("y_r6", "y_al") if e.regime.iloc[0] == "B" else ("y_r6",)):
            y = e[lab].to_numpy(); r = M.all_metrics(y, e.p_calibrated.to_numpy(), hard=y)
            rows.append({"env": env, "model": m, "seed": s, "label": lab, **r})
    _write("E24", "frozen_metric_suite.csv", pd.DataFrame(rows).groupby(["env", "model", "label"]).mean(numeric_only=True).reset_index().drop(columns="seed"))
    # (M-03) score-conditional link on non-anchor news items only
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    st = data.load_predictions(); src_y = st[st.env == "banglabait:news"].drop_duplicates("row_id").set_index("row_id").label.astype(float)
    pa = pool[pool.env == "banglabait:news"].set_index("row_id").y_r6.astype(float); src_y = pd.concat([src_y, pa[~pa.index.isin(src_y.index)]])
    lv = lvf.set_index("row_id").level.astype(int); outp, outb = [], []
    for name, s in {"tfidf_lr": sc, **{k: v for k, v in _xcell_scorers().items() if "|" not in k}}.items():
        if not s.env.eq("banglabait:news").any():
            continue
        pt, bt = e19.application(s, pool, a, lv, src_y, rng, 300, cells_only=["banglaclick:news"],
                                 cell_filter=lambda e_, c_: c_[c_.ya_obs.isna()])
        pt["scorer"], bt["scorer"] = name, name; outp.append(pt); outb.append(bt)
    pt, bt = pd.concat(outp), pd.concat(outb)
    q = lambda v, a_: float(np.nanpercentile(v, a_))
    summ = pt.groupby(["scorer", "env", "label"]).mean(numeric_only=True).reset_index().drop(columns="seed")
    ci = bt.groupby(["scorer", "env", "label"]).agg(**{f"{m}_{k}": (m, (lambda v, a_=a_: q(v, a_))) for m in ("auroc", "nll", "nll_residual_after_prior")
                                                     for k, a_ in (("lo", 2.5), ("hi", 97.5))}).reset_index()
    _write("E24", "scl_news_nonanchor.csv", summ.merge(ci, on=["scorer", "env", "label"]))
    # (M-08) publisher-cluster jackknife t-tests for the protocol contrasts
    jk = _jackknife_contrasts(pool)
    _write("E24", "protocol_contrasts_jackknife.csv", jk)
    _manifest("E24", t0, {"clusters": "publisher (inference_pool)", "binarisation_crossfit": "5 publisher folds x 20 repeats",
                          "component_link_bootstrap": "500 draws over anchor publishers", "scl_nonanchor_bootstrap": 300,
                          "jackknife": "leave-one-cluster-out, t with G-1 df, Holm within metric (prior correction excluded)",
                          "best_alternative_cut": best_alt})


def E21S():
    """E21 with the working link deliberately mis-transported by delta on the logit scale (design validity, M-16)."""
    from . import e21, e19
    t0 = time.time(); pool = inference_pool(); anc = anchors(); rng = np.random.default_rng(C["bootstrap_seed"] + 211)
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    sims = []
    for sd in sorted(sc.seed.unique()):
        d = e19.anchor_items(sc[sc.seed == sd], pool, anc, lv)
        for sh in (-1.0, -0.5, 0.5, 1.0):
            r = e21.simulate(d, [50, 100, 200], 200, rng, h_shift=sh); r["seed"], r["h_shift"] = sd, sh; sims.append(r)
    sim = pd.concat(sims, ignore_index=True); sim[["auroc_cover", "nll_cover"]] = sim[["auroc_cover", "nll_cover"]].astype(float)
    rmse = lambda v: float(np.sqrt(np.nanmean(np.square(v))))
    _write("E21S", "design_misspecified_link.csv", sim.groupby(["h_shift", "n", "design", "estimator"]).agg(
        auroc_bias=("auroc_err", "mean"), auroc_rmse=("auroc_err", rmse), auroc_cover=("auroc_cover", "mean"),
        nll_bias=("nll_err", "mean"), nll_rmse=("nll_err", rmse), nll_cover=("nll_cover", "mean")).reset_index())
    _manifest("E21S", t0, {"variant": "E21S misspecified working link", "shifts": [-1, -0.5, 0.5, 1], "reps": 200, "scorer": "tfidf_lr", "clusters": "publisher"})


def _anchor_blind_scorers():
    """The anchor-blind scorers of E19-E21: blind TF-IDF and the transformer source-only (xcell) scorers."""
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    out = {"tfidf_lr": sc[["row_id", "env", "seed", "p", "pi_train"]]}
    out.update({k: v for k, v in _xcell_scorers().items() if "|" not in k})
    return out


def _source_y(pool):
    st = data.load_predictions(); src_y = st[st.env == "banglabait:news"].drop_duplicates("row_id").set_index("row_id").label.astype(float)
    pa = pool[pool.env == "banglabait:news"].set_index("row_id").y_r6.astype(float)
    return pd.concat([src_y, pa[~pa.index.isin(src_y.index)]])


def E30():
    """Identified sets with the news level link estimated under conditional MAR (g_tilde), next to E20's anchor g_hat."""
    from . import e30
    t0 = time.time(); pool = inference_pool(); anc = anchors(); rng = np.random.default_rng(C["bootstrap_seed"] + 30)
    lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    pt, bt, jk = e30.run(_anchor_blind_scorers(), pool, anc, lv, _source_y(pool), rng, boot=C["bootstrap_draws"])
    _write("E30", "identified_sets_by_seed.csv", pt)
    summ = pt.groupby(["scorer", "env", "link"]).mean(numeric_only=True).reset_index().drop(columns="seed")
    q = lambda v, a: float(np.nanpercentile(v, a)); cs = []
    for (scn, env, lk), g in bt.groupby(["scorer", "env", "link"]):
        row = {"scorer": scn, "env": env, "link": lk}
        for m in ("auroc", "nll", "brier"):
            for a in ("AL", "ALM"):
                row[f"{m}_{a}_cs_lo"] = q(g[f"{m}_{a}_lo"], 2.5); row[f"{m}_{a}_cs_hi"] = q(g[f"{m}_{a}_hi"], 97.5)
        for l in range(4):
            row[f"g{l}_lo"], row[f"g{l}_hi"] = q(g[f"g{l}"], 2.5), q(g[f"g{l}"], 97.5)
        cs.append(row)
    _write("E30", "identified_sets_summary.csv", summ.merge(pd.DataFrame(cs), on=["scorer", "env", "link"]))
    # paired difference g_tilde - g_hat of the AL+M AUROC lower end, from the same draws
    w = bt.pivot_table(index=["scorer", "env", "draw"], columns="link", values="auroc_ALM_lo")
    dif = (w["g_tilde_scl"] - w["g_hat_anchor"]).groupby(level=[0, 1]).agg(
        mean="mean", lo=lambda v: q(v, 2.5), hi=lambda v: q(v, 97.5)).reset_index()
    _write("E30", "alm_lower_difference.csv", dif)
    # link per level: g_hat vs g_tilde per scorer, and the spread of g_tilde across scorers (Assumption 3 diagnostic)
    lk = summ[summ.env == "banglaclick:news"][["scorer", "link"] + [f"g{l}" for l in range(4)]]
    _write("E30", "news_link_by_level.csv", lk)
    gt = lk[lk.link == "g_tilde_scl"][[f"g{l}" for l in range(4)]]
    _write("E30", "jackknife_few_cluster.csv", jk)
    _manifest("E30", t0, {"scorers": sorted(set(pt.scorer)), "bootstrap_draws": C["bootstrap_draws"],
                          "bootstrap": "news publisher clusters resampled once and shared by anchors and non-anchor news items (both enter g_tilde); "
                                       "each other target cell resamples its own clusters; seed-averaged; CS = [2.5 pct lower end, 97.5 pct upper end]",
                          "g_tilde": "level mean over all news items of q (Y_A on anchors, flexible SCL h_hat elsewhere); Assumptions 2 + 3",
                          "g_hat": "anchor level frequencies, Jeffreys + PAVA (as E20); Assumptions 1 + 2",
                          "g_tilde_spread_across_scorers_max": float((gt.max() - gt.min()).max()),
                          "jackknife": "delete-one-cluster, target cells with <= 26 clusters, links fixed at full-sample estimates; t_{G-1}"})


def E31():
    """Few-cluster inference (review item R1-W5): jackknife size simulation, and delete-one-cluster jackknife intervals
    and leave-one-cluster-out ranges for the decomposition (E4) and the SCL application (E19) in cells with <= 26 clusters."""
    from . import jackknife, e19
    t0 = time.time()
    size = jackknife.jackknife_size((10, 13, 26), reps=500, boot=399, seed=C["bootstrap_seed"] + 31)
    _write("E31", "jackknife_size.csv", size)
    # (a) decomposition, hard aligned label, seed-averaged (as the E4 bootstrap)
    a = anchors(); g = construct.linking_function(a); df = add_labels(preds(), g); pi_s = pi_source()
    src = df[df.env == "banglabait:news"]
    src_r = {(m, s): decompose.source_risk(*[src[(src.model == m) & (src.seed == s)][c].to_numpy() for c in ("p_calibrated", "y_r6")])
             for m in C["models"] for s in C["seeds"]}
    keys = ["nll_gap", "nll_construct", "nll_prior", "nll_residual", "auroc_R00", "auroc_RA", "auroc_construct", "auroc_residual"]
    rows = []
    isB = df.regime == "B"; dft = df.copy(); dft.loc[isB, "y_al"] = (dft.loc[isB, "trigger_level"].fillna(0) >= 1).astype(float)  # E4T proxy
    for proxy, dfx in (("hard_aligned", df), ("trigger", dft)):
      for env, e_all in dfx[dfx.dataset == "banglaclick"].groupby("env"):
        cl = e_all.drop_duplicates("row_id").cluster_id.unique()
        if len(cl) > 26:
            continue
        for m in C["models"]:
            def stat(drop=None):
                acc = []
                for s in C["seeds"]:
                    w = e_all[(e_all.model == m) & (e_all.seed == s)]
                    w = w if drop is None else w[w.cluster_id != drop]
                    acc.append(decompose.components(w.p_calibrated.to_numpy(), w.y_r6.to_numpy(), w.y_al.to_numpy(), pi_s, *src_r[(m, s)]))
                return pd.DataFrame(acc)[keys].mean().to_dict()
            for r in jackknife.summarize(stat(), [stat(k) for k in cl], len(cl), keys):
                rows.append({"analysis": "decomposition_E4", "env": env, "model": m, "label": proxy, **r})
    # (b) SCL application (E19), link refitted after each deletion (deleting a news publisher removes its anchors too)
    pool = inference_pool(); anc = anchors(); lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    src_y = _source_y(pool); clmap = pool.set_index("row_id").cluster_id; rng = np.random.default_rng(0)
    qk = ["auroc", "nll", "prevalence", "nll_residual_after_prior", "auroc_gap"]
    for name, s in _anchor_blind_scorers().items():
        s = s.assign(cluster=clmap.reindex(s.row_id).to_numpy())
        for env in e19.B_CELLS:
            cl = s[s.env == env].cluster.unique()
            if len(cl) > 26:
                continue
            def stat(drop=None):
                ss = s if drop is None else s[~((s.env == env) & (s.cluster == drop))]
                pt, _ = e19.application(ss.drop(columns="cluster"), pool, anc, lv, src_y, rng, 0, cells_only=[env])
                return pt.groupby("label")[qk].mean()
            full = stat(); loo = [stat(k) for k in cl]
            for lab in full.index:
                for r in jackknife.summarize(full.loc[lab].to_dict(), [x.loc[lab].to_dict() for x in loo], len(cl), qk):
                    rows.append({"analysis": "scl_application_E19", "env": env, "model": name, "label": lab, **r})
    _write("E31", "jackknife_intervals.csv", pd.DataFrame(rows))
    _manifest("E31", t0, {"size_simulation": "two exchangeable scorers with cluster-varying signal (true AUROC contrast 0); G in {10,13,26}; "
                                             "with and without one cluster holding half the items; 500 reps; pairs bootstrap 399 draws",
                          "jackknife": "delete-one-cluster; SE^2 = (G-1)/G sum (theta_-k - mean)^2; interval theta_hat +- t_{G-1,.975} SE; LOCO min/max reported",
                          "decomposition": "E4 hard aligned label 1[L>=2] and E4T trigger proxy 1[trigger level>=1], R6 frozen predictions, seed-averaged, source risk fixed",
                          "scl": "E19 application, anchor-blind scorers; SCL link refitted on the remaining anchors after each deletion"})


def E32():
    """Prior-corrected baselines (review item R2-W5): pooled ERM and source-only with the Bayes prior correction from the
    training prevalence to an MLLS estimate (deployable) or the true target prevalence (oracle reference), for TF-IDF
    and both transformers, from the saved LOEO predictions; paired cluster-bootstrap contrasts (2,000 draws) and, for
    targets with <= 26 clusters, delete-one-cluster jackknife intervals."""
    from sklearn.model_selection import GroupShuffleSplit
    from . import compare, jackknife
    t0 = time.time(); pool = training_pool(); pinf = inference_pool().set_index("row_id")
    files = _gather_predictions(); files = files[files.protocol.isin(["pooled_erm", "source_only", "latent_cuts", "group_dro"])]
    nts = pool.normalized_title_sha256; cache = {}

    def pi_fit(proto, lab, tgt, seed):
        k = (proto == "source_only", lab, tgt, seed)
        if k not in cache:
            ycol = "y_r6" if lab == "r6" else "y_al"; test_h = set(nts[pool.env == tgt])
            tr = pool[pool.env == "banglabait:news"] if proto == "source_only" else pool[pool.env != tgt]
            tr = tr[~tr.normalized_title_sha256.isin(test_h)]
            fi, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=seed).split(tr, groups=tr.cluster_id))
            cache[k] = float(tr.iloc[fi][ycol].mean())
        return cache[k]

    rows, con, jk = [], [], []; rng = np.random.default_rng(C["bootstrap_seed"] + 32)
    for (model, lab, tgt), g in files.groupby(["model", "label", "target"]):
        ycol = "y_r6" if lab == "r6" else "y_al"
        ids = pd.read_parquet(g[g.protocol == "pooled_erm"].iloc[0].file).row_id.to_numpy() if (g.protocol == "pooled_erm").any() else None
        if ids is None:
            continue
        y = pinf.loc[ids, ycol].to_numpy(); clu = pinf.loc[ids, "cluster_id"].to_numpy(); preds_ = {}
        for r in g.itertuples():
            p = pd.read_parquet(r.file).set_index("row_id").loc[ids, r.col].to_numpy()
            out = {r.protocol: p}
            if r.protocol in ("pooled_erm", "source_only"):
                pis = pi_fit(r.protocol, lab, tgt, r.seed); pih = priors.mlls_em(p, pis)
                out[f"{r.protocol}_mlls"] = priors.prior_adjust(p, pis, pih)
                out[f"{r.protocol}_oracle"] = priors.prior_adjust(p, pis, float(np.mean(y)))
            for pr, pp in out.items():
                rows.append({"model": model, "label": lab, "target": tgt, "protocol": pr, "seed": r.seed,
                             "pi_train": pi_fit(r.protocol, lab, tgt, r.seed) if r.protocol in ("pooled_erm", "source_only") else np.nan,
                             "pi_mlls": pih if pr.endswith("_mlls") else np.nan, **M.all_metrics(y, pp, hard=y)})
                preds_.setdefault(pr, []).append(pp)
        uc = np.unique(clu)
        # two references: the deployable MLLS-corrected pooled model, and the oracle-prevalence one (uses the true target
        # prevalence, so it is a reference ceiling for prior correction, not a deployable baseline)
        for ref, cmp in (("pooled_erm_mlls", {k: v for k, v in preds_.items() if not k.endswith("_oracle")}),
                         ("pooled_erm_oracle", {k: preds_[k] for k in ("pooled_erm_oracle", "pooled_erm", "latent_cuts", "group_dro") if k in preds_})):
            res = compare.cell(cmp, y, clu, ref, C["bootstrap_draws"], rng)
            res.insert(0, "target", tgt); res.insert(0, "label", lab); res.insert(0, "model", model); con.append(res)
            if len(uc) <= 26:
                def stat(drop=None, cmp=cmp, ref=ref):
                    m_ = np.ones(len(y), bool) if drop is None else clu != drop
                    o = {}
                    for pr, ps in cmp.items():
                        if pr == ref:
                            continue
                        for mn, f in compare.METRICS.items():
                            o[f"{pr}|{mn}"] = np.mean([f(y[m_], p[m_]) for p in ps]) - np.mean([f(y[m_], p[m_]) for p in cmp[ref]])
                    return o
                for r_ in jackknife.summarize(stat(), [stat(k) for k in uc], len(uc)):
                    pr, mn = r_.pop("quantity").split("|")
                    jk.append({"model": model, "label": lab, "target": tgt, "protocol": pr, "reference": ref, "metric": mn, **r_})
    res = pd.DataFrame(rows); _write("E32", "prior_corrected_by_seed.csv", res)
    num = [c for c in res.columns if c not in ("model", "label", "target", "protocol", "seed")]
    _write("E32", "prior_corrected_summary.csv", res.groupby(["model", "label", "target", "protocol"])[num].mean().reset_index())
    con = pd.concat(con, ignore_index=True); con["p_holm"] = np.nan
    for (mn, rf), gg in con[con.p_wald.notna()].groupby(["metric", "reference"]):
        con.loc[gg.index, "p_holm"] = compare.holm(gg.p_wald.to_numpy())
    _write("E32", "contrasts_vs_prior_corrected_pooled.csv", con)
    _write("E32", "jackknife_contrasts_few_cluster.csv", pd.DataFrame(jk))
    _manifest("E32", t0, {"prior_correction": "Bayes odds rescaling from the training-fit prevalence (same cluster-grouped 90/10 split as "
                                              "the trainers) to MLLS-EM on unlabelled target scores (deployable) or to the true target prevalence (oracle)",
                          "references": {"pooled_erm_mlls": "deployable", "pooled_erm_oracle": "uses the true target prevalence; ceiling of prior correction"}, "draws": C["bootstrap_draws"], "multiplicity": "Holm within metric and reference",
                          "threshold_metrics": "at 0.5 on the corrected probability, which is the Bayes rule for the estimated target prior",
                          "prediction_sets": int(len(files)), "auroc_note": "AUROC is invariant to the (monotone) prior correction"})


EXPS = {"E36": E36, "E35": E35, "E34": E34, "E33": E33, "E24J": E24J, "E23T": E23T, "E32": E32, "E31": E31, "E30": E30, "E27": E27, "E26": E26, "E4T": lambda: E4("E4T", "trigger"), "E24": E24, "E21S": E21S, "E23C": E23C, "E23": E23, "E22": E22, "E21": E21,"E20": E20,"E19": E19,"E0": E0, "E1": E1, "E2": E2, "E3": E3, "E4": E4, "E5": E5, "E7": E7, "E10": E10, "E10T": E10T, "E11": E11, "E13": E13, "E14": E14, "E15": E15, "E16": E16, "E17": E17, "E18": E18}


# ================================================================ E37-E39 (2026-12-04): limitations of the narrative pass
def _ident_write(exp, mc, va, pt, bt, rel):
    """Same summaries as E20, written under another experiment id."""
    _write(exp, "m_check.csv", mc)
    _write(exp, "validation_summary.csv", va.groupby(["scorer", "metric"]).agg(
        coverage_AL=("in_AL", "mean"), coverage_ALM=("in_ALM", "mean"), width_AL=("width_AL", "mean"), width_ALM=("width_ALM", "mean"),
        mean_miss_ALM=("dist_ALM", "mean"), truth_minus_const=("truth_minus_const", "mean"), n_folds=("truth", "size")).reset_index())
    _write(exp, "identified_sets_by_seed.csv", pt)
    summ = pt.groupby(["scorer", "env"]).mean(numeric_only=True).reset_index().drop(columns="seed")
    q = lambda v, a: float(np.nanpercentile(v, a))
    cs = []
    for (scn, env), g in bt.groupby(["scorer", "env"]):
        row = {"scorer": scn, "env": env}
        for m in ("auroc", "nll", "brier"):
            for a in ("AL", "ALM"):
                row[f"{m}_{a}_cs_lo"] = q(g[f"{m}_{a}_lo"], 2.5); row[f"{m}_{a}_cs_hi"] = q(g[f"{m}_{a}_hi"], 97.5)
        row["prevalence_AL_lo"], row["prevalence_AL_hi"] = q(g.prevalence_AL, 2.5), q(g.prevalence_AL, 97.5)
        cs.append(row)
    _write(exp, "identified_sets_summary.csv", summ.merge(pd.DataFrame(cs), on=["scorer", "env"]))
    r = rel[rel.metric != "auroc_breakdown_vs_source"]
    _write(exp, "relaxation_summary.csv", r.groupby(["scorer", "env", "metric", "delta"]).mean(numeric_only=True).reset_index().drop(columns="seed"))
    bk = rel[rel.metric == "auroc_breakdown_vs_source"]
    _write(exp, "breakdown_vs_source_auroc.csv", bk[["scorer", "env", "seed", "side", "delta_star"]])


def _trigger_series():
    return data.banglaclick_levels().set_index("row_id").trigger_level.fillna(0).astype(int).clip(0, 3)


def E37():
    """Trigger-link identification (limitation: the identified sets and the transport test used the level link only).
    The surrogate is the BanglaClick lure-trigger level T in {0..3} instead of the rubric level L: link
    g_T(t) = P(Y_A = 1 | T = t) on the anchors (Jeffreys + isotonic, as construct.linking_function), identified sets
    (AL, AL+M) and their anchor cross-fit validation exactly as E20, and the audit transport test of E33(a) per trigger
    level (audit items were sampled by rubric level with proportional allocation, so trigger-level rates are
    approximately self-weighting; reported as such)."""
    from . import e20, e33
    t0 = time.time(); pool = inference_pool(); anc = anchors(); rng = np.random.default_rng(C["bootstrap_seed"] + 37)
    tr = _trigger_series(); lv = data.banglaclick_levels().set_index("row_id").level.astype(int)
    # links side by side, with anchor counts
    a = anc.copy(); a["T"] = a.trigger_level.fillna(0).astype(int).clip(0, 3)
    gT = construct.linking_function(pd.DataFrame({"bc_level": a["T"], "bb_label": a.bb_label}))
    gL = construct.linking_function(a)
    _write("E37", "links.csv", pd.DataFrame({"stratum": range(4), "n_trigger": [int((a["T"] == t).sum()) for t in range(4)],
                                             "pos_trigger": [int(a.loc[a["T"] == t, "bb_label"].sum()) for t in range(4)], "g_trigger": gT,
                                             "n_level": [int((a.bc_level == l).sum()) for l in range(4)], "g_level": gL}))
    st = data.load_predictions(); src_y = st[st.env == "banglabait:news"].drop_duplicates("row_id").set_index("row_id").label.astype(float)
    pa = pool[pool.env == "banglabait:news"].set_index("row_id").y_r6.astype(float)
    src_y = pd.concat([src_y, pa[~pa.index.isin(src_y.index)]])
    sc = pd.read_parquet(paths.private_root() / "predictions" / "E19" / "blind_tfidf_scores.parquet")
    scorers = {"tfidf_lr": sc[["row_id", "env", "seed", "p"]]}
    scorers.update({k: v for k, v in _xcell_scorers().items() if "|" not in k})
    mc, va, pt, bt, rel = e20.run(scorers, pool, anc, tr, src_y, rng, boot=300)
    _ident_write("E37", mc, va, pt, bt, rel)
    # audit transport per trigger level
    c = _e27_core(); k, V = c["k"], c["variants"]
    BIN = [v for v in V.columns if v != "audit_id" and set(np.unique(V[v].dropna())) <= {0.0, 1.0}]
    MAIN = ["majority", "ds_hard", "llm_panel", "maj_a2a3_panel"]
    rows = []
    for b_ in ["facebook", "youtube", "news_nonanchor", "twitter", "gold"]:
        smp = k[k.block == b_][["audit_id", "row_id"]].drop_duplicates("audit_id").merge(V, on="audit_id")
        T = tr.reindex(smp.row_id).to_numpy()
        for v in BIN:
            ok = smp[v].notna().to_numpy() & ~np.isnan(T.astype(float))
            t = e33.level_rate_test(smp[v].to_numpy(float)[ok], T[ok].astype(int), gT)
            for l, d in t["levels"].items():
                rows.append({"block": b_, "labels": v, "in_main": v in MAIN, "trigger": int(l), **d, "G": t["G"], "df": t["df"], "p_block": t["p"]})
    lr = pd.DataFrame(rows)
    pb = lr.drop_duplicates(["block", "labels"])[["block", "labels", "p_block"]].copy(); tgt = pb.block != "gold"
    pb.loc[tgt, "p_block_holm"] = pb[tgt].groupby("labels").p_block.transform(lambda s: e33.holm(s.to_numpy()))
    pb.loc[~tgt, "p_block_holm"] = pb.loc[~tgt, "p_block"]
    _write("E37", "audit_trigger_rates.csv", lr.merge(pb[["block", "labels", "p_block_holm"]], on=["block", "labels"]))
    _manifest("E37", t0, {"surrogate": "BanglaClick TRIGGER_LEVEL (0-3; missing -> 0)", "scorers": sorted(scorers),
                          "bootstrap": "300 draws, as E20", "audit_test": "G-test of audit positive rate per trigger level against g_T, Holm over the four target blocks within each label construction"})


def _contrast_table(preds_by_seed, test, ycol, pairs, rng, B=1000):
    """pairs: list of (name_a, name_b); preds_by_seed: {name: array[seeds, n]}. Cluster-bootstrap AUROC contrasts."""
    from . import e38
    y = test[ycol].to_numpy(); cl = test.cluster_id.to_numpy(); out = []
    for a_, b_ in pairs:
        d, lo, hi, p, nb = e38.paired_boot(y, cl, preds_by_seed[a_], preds_by_seed[b_], rng, B)
        out.append({"a": a_, "b": b_, "diff_auroc": d, "lo": lo, "hi": hi, "p": p, "draws": nb})
    return out


def E38():
    """Hyperparameter sensitivity of the TF-IDF adaptation baselines (scope.e38)."""
    from . import e38, e33
    from joblib import Parallel, delayed
    t0 = time.time(); pool = training_pool(); seeds = C["seeds"][:3]
    jobs = [(lab, tgt, s) for lab in ("r6", "aligned") for tgt in e38.TARGETS for s in seeds]
    out = Parallel(n_jobs=4, verbose=5)(delayed(e38.run_cell)(pool, *j) for j in jobs)
    res = pd.DataFrame([r for o in out for r in o[0]])
    P = {j: o[1] for j, o in zip(jobs, out)}
    pdir = paths.private_root() / "predictions" / "E38"; pdir.mkdir(parents=True, exist_ok=True)
    for (lab, tgt, s), d in P.items():
        test = pool[pool.env == tgt]
        for (proto, cfg), p in d.items():
            pd.DataFrame({"row_id": test.row_id.to_numpy(), "p": p}).to_parquet(pdir / f"tfidf_lr__{proto}__{cfg}__{lab}__{tgt.replace(':', '-')}__s{s}.parquet", index=False)
    _write("E38", "grid_results.csv", res)
    sel = e38.select(res); _write("E38", "selected_configs.csv", sel)
    # reproduction of the E10/E16 defaults
    ref = pd.concat([pd.read_csv(OUT / "E10" / "loeo_tfidf_results.csv"), pd.read_csv(OUT / "E16" / "shift_baselines_results.csv")])
    dfl = res[res.default].merge(ref, on=["label", "target", "protocol", "seed"], suffixes=("", "_ref"))
    repro = {"rows_compared": int(len(dfl)), "max_abs_auroc_diff": float((dfl.auroc - dfl.auroc_ref).abs().max()),
             "max_abs_nll_diff": float((dfl.nll - dfl.nll_ref).abs().max())}
    # contrasts against source-only under the same selection rule
    ip = inference_pool(); rng = np.random.default_rng(C["bootstrap_seed"] + 38); rows = []
    for (lab, tgt), g in sel.groupby(["label", "target"]):
        ycol = "y_r6" if lab == "r6" else "y_al"; test = ip[ip.env == tgt]
        for rule in ("default", "deployable", "oracle"):
            cfg = g[g.rule == rule].set_index("protocol").config
            stack = {pr: np.vstack([P[(lab, tgt, s)][(pr, cfg[pr])] for s in seeds]) for pr in cfg.index}
            for r in _contrast_table(stack, test, ycol, [(pr, "source_only") for pr in ("pooled_erm", "group_dro", "iw_source", "iw_pooled")], rng):
                pr = r.pop("a")
                rows.append({"label": lab, "target": tgt, "rule": rule, "protocol": pr, "config_method": cfg[pr], "config_source_only": cfg["source_only"], **r})
    ct = pd.DataFrame(rows)
    ct["p_holm"] = ct.groupby(["label", "rule"]).p.transform(lambda s: e33.holm(s.to_numpy()))
    _write("E38", "contrasts_vs_source_only.csv", ct)
    _write("E38", "summary.json", {**repro, **{f"{lab}_{rule}": {"n": int(len(g)), "sig_pos": int(((g.p_holm < .05) & (g.diff_auroc > 0)).sum()),
                                                                    "sig_neg": int(((g.p_holm < .05) & (g.diff_auroc < 0)).sum()),
                                                                    "max_diff": float(g.diff_auroc.max()), "median_diff": float(g.diff_auroc.median())}
                                          for (lab, rule), g in ct.groupby(["label", "rule"])}})
    _manifest("E38", t0, {"seeds": seeds, "grids": {"C": e38.C_GRID, "eta": e38.ETA_GRID, "clip": e38.CLIP_GRID},
                          "selection": "deployable: validation NLL on the training pool's cluster-grouped 10% split (worst-environment NLL for group_dro); oracle: highest target AUROC (uses target labels)",
                          "contrast": "AUROC(method) - AUROC(source_only) under the same rule, seed-averaged, 1,000-draw publisher/channel cluster bootstrap, Holm over 20 contrasts per label x rule"})


def E39():
    """TF-IDF LOEO with the regime-B aligned label redefined as the trigger proxy Y* = 1[trigger level >= 1]
    (limitation: the aligned LOEO label used the level-2 proxy only). Protocols of E10 and E16; contrasts vs source-only."""
    from . import train_cpu, e33
    t0 = time.time(); pool = training_pool().copy(); tr = _trigger_series()
    isB = pool.env.str.startswith("banglaclick").to_numpy()
    pool.loc[isB, "y_al"] = (tr.reindex(pool.loc[isB, "row_id"]).to_numpy() >= 1).astype(float)
    seeds = C["seeds"][:3]; pdir = paths.private_root() / "predictions" / "E39"
    r1 = train_cpu.run_loeo(pool, seeds, label_sets=("aligned",), pred_dir=pdir)
    r2 = train_cpu.run_shift_baselines(pool, seeds, label_sets=("aligned",), pred_dir=pdir)
    res = pd.concat([r1, r2], ignore_index=True); res["label"] = "trigger"
    _write("E39", "loeo_trigger_results.csv", res)
    num = [c for c in res.columns if c not in ("label", "target", "protocol", "model", "seed")]
    _write("E39", "loeo_trigger_summary.csv", res.groupby(["label", "target", "protocol", "model"])[num].mean().reset_index())
    ip = inference_pool(); ip = ip.merge(pool[["row_id", "y_al"]].rename(columns={"y_al": "y_trig"}).drop_duplicates("row_id"), on="row_id", how="left")
    rng = np.random.default_rng(C["bootstrap_seed"] + 39); rows = []
    for tgt in train_cpu.TARGETS:
        test = ip[ip.env == tgt]
        load = lambda proto: np.vstack([pd.read_parquet(pdir / f"tfidf_lr__{proto}__aligned__{tgt.replace(':', '-')}__s{s}.parquet").set_index("row_id").p.reindex(test.row_id).to_numpy() for s in seeds])
        stack = {pr: load(pr) for pr in ("source_only", "pooled_erm", "group_dro", "iw_source", "iw_pooled")}
        for r in _contrast_table(stack, test, "y_trig", [(pr, "source_only") for pr in ("pooled_erm", "group_dro", "iw_source", "iw_pooled")], rng):
            rows.append({"target": tgt, **r})
    ct = pd.DataFrame(rows); ct["p_holm"] = e33.holm(ct.p.to_numpy())
    _write("E39", "contrasts_vs_source_only.csv", ct)
    _manifest("E39", t0, {"seeds": seeds, "label": "regime B: 1[TRIGGER_LEVEL >= 1]; regimes A and C: own labels",
                          "contrast": "AUROC vs source_only, 1,000-draw cluster bootstrap, Holm over 20 contrasts"})


EXPS.update({"E37": E37, "E38": E38, "E39": E39})


def _gather_e40e41():
    """Kaggle predictions of the E40/E41 units (kaggle_out/e40_e41). Kept out of _gather_predictions so that the
    earlier experiments (E17, E28, ...) are unchanged when rerun."""
    import glob, os
    rows, seen = [], set()
    for f in sorted(glob.glob(str(paths.private_root() / "kaggle_out" / "e40_e41" / "**" / "pred_*.parquet"), recursive=True)):
        b = os.path.basename(f)
        if b in seen:
            continue
        seen.add(b); parts = b[:-8].split("_", 5)
        rows.append(dict(model=parts[1], protocol=parts[5] if len(parts) > 5 else "pooled_erm", label=parts[2],
                         target=parts[3].replace("-", ":", 1), seed=int(parts[4][1:]), file=f, col="p_calibrated"))
    return pd.DataFrame(rows)


def E40():
    """Group DRO step-size sensitivity for BanglaBERT: eta in {0.001, 0.01 (E10), 0.1, 1}, seeds 42/137/2718, each
    step size contrasted with source-only BanglaBERT on the same seeds (paired publisher/channel cluster bootstrap,
    scope.compare.cell, 1,000 draws). The units save no validation predictions, so no step size can be selected
    without target labels; every step size is reported, and the best one per cell on target AUROC is an oracle bound."""
    from . import compare
    t0 = time.time(); seeds = list(C["seeds"][:3])
    f = pd.concat([_gather_predictions(), _gather_e40e41()], ignore_index=True)
    f = f[(f.model == "banglabert") & f.seed.isin(seeds) & (f.protocol.isin(["source_only", "group_dro"]) | f.protocol.str.startswith("group_dro_eta"))]
    f = f.drop_duplicates(["protocol", "label", "target", "seed"])
    f["eta"] = f.protocol.map(lambda p: 0.01 if p == "group_dro" else (float(p.split("eta")[1]) if "eta" in p else np.nan))
    pidx = inference_pool().set_index("row_id"); rng = np.random.default_rng(C["bootstrap_seed"] + 40); out, rows = [], []
    for (lab, tgt), g in f.groupby(["label", "target"]):
        if "source_only" not in set(g.protocol):
            continue
        ref_ids = pd.read_parquet(g[g.protocol == "source_only"].iloc[0].file).row_id.to_numpy(); preds = {}
        for _, r in g.sort_values("seed").iterrows():
            preds.setdefault(r.protocol, []).append(pd.read_parquet(r.file).set_index("row_id").loc[ref_ids][r.col].to_numpy())
        ycol = "y_r6" if lab == "r6" else "y_al"; y = pidx.loc[ref_ids, ycol].to_numpy()
        for pr, ps in preds.items():
            for s, p in zip(sorted(g[g.protocol == pr].seed), ps):
                m = M.all_metrics(y, p, hard=y); m.update(label=lab, target=tgt, protocol=pr, seed=s,
                                                           eta=0.01 if pr == "group_dro" else (float(pr.split("eta")[1]) if "eta" in pr else np.nan))
                rows.append(m)
        cr = compare.cell(preds, y, pidx.loc[ref_ids, "cluster_id"].to_numpy(), "source_only", 1000, rng)
        cr.insert(0, "target", tgt); cr.insert(0, "label", lab)
        cr["n_seeds"] = cr.protocol.map({k: len(v) for k, v in preds.items()}); out.append(cr)
    ct = pd.concat(out, ignore_index=True); ct["p_holm"] = np.nan
    fam = ct.p_wald.notna()
    for mt, g in ct[fam].groupby("metric"):
        ct.loc[g.index, "p_holm"] = compare.holm(g.p_wald.to_numpy())
    res = pd.DataFrame(rows)
    _write("E40", "dro_eta_results.csv", res)
    _write("E40", "dro_eta_summary.csv", res.groupby(["label", "target", "protocol", "eta"]).mean(numeric_only=True).reset_index())
    _write("E40", "contrasts_vs_source_only.csv", ct)
    _manifest("E40", t0, {"seeds": seeds, "model": "banglabert", "etas": sorted(f.eta.dropna().unique().tolist()),
                          "reference": "source_only (same seeds)", "multiplicity": "Holm within metric over all (eta, label, target) contrasts",
                          "selection": "none without target labels (no validation predictions saved); oracle = max target AUROC"})


def E41():
    """E28 ablation contrasts for the transformers with all five seeds (E28 used the first three): seeds 31415/65537
    of the ablations come from the E41 Kaggle units, those of the full cut-point model from E29. Output in E41;
    the three-seed E28 result is kept unchanged."""
    from . import compare
    t0 = time.time(); seeds = list(C["seeds"])
    files = pd.concat([_gather_predictions(), _gather_e40e41()], ignore_index=True)
    files = files[files.model.isin(["banglabert", "xlmr"]) & files.seed.isin(seeds)].drop_duplicates(["model", "protocol", "label", "target", "seed"])
    pidx = inference_pool().set_index("row_id"); rng = np.random.default_rng(C["bootstrap_seed"] + 41); out = []
    keep_p = ["latent_cuts", "latent_noanchor", "regime_bias", "same_regime", "pooled_erm", "source_only"]
    for (model, lab, tgt), g in files[files.protocol.isin(keep_p)].groupby(["model", "label", "target"]):
        if "latent_cuts" not in set(g.protocol):
            continue
        ref_ids = pd.read_parquet(g[g.protocol == "latent_cuts"].iloc[0].file).row_id.to_numpy(); preds = {}
        for _, r in g.sort_values("seed").iterrows():
            preds.setdefault(r.protocol, []).append(pd.read_parquet(r.file).set_index("row_id").loc[ref_ids][r.col].to_numpy())
        ycol = "y_r6" if lab == "r6" else "y_al"
        cr = compare.cell(preds, pidx.loc[ref_ids, ycol].to_numpy(), pidx.loc[ref_ids, "cluster_id"].to_numpy(), "latent_cuts", 1000, rng)
        cr.insert(0, "target", tgt); cr.insert(0, "label", lab); cr.insert(0, "model", model)
        cr["n_seeds"] = cr.protocol.map({k: len(v) for k, v in preds.items()}); out.append(cr)
    ct = pd.concat(out, ignore_index=True); ct["p_holm"] = np.nan
    fam = ct.protocol.isin(["latent_noanchor", "regime_bias", "same_regime"]) & ct.p_wald.notna()
    for (m_, mt), g in ct[fam].groupby(["model", "metric"]):
        ct.loc[g.index, "p_holm"] = compare.holm(g.p_wald.to_numpy())
    _write("E41", "ablation_contrasts_vs_latent_cuts_transformers.csv", ct)
    _manifest("E41", t0, {"seeds": seeds, "models": ["banglabert", "xlmr"], "reference": "latent_cuts", "draws": 1000,
                          "multiplicity": "as E28 (Holm within model x metric over the three ablations)",
                          "inputs": "E10/E28/E29 Kaggle predictions plus E41 units (kaggle_out/e40_e41)"})


EXPS.update({"E40": E40, "E41": E41})

if __name__ == "__main__":
    todo = sys.argv[1:] or ["all"]
    if todo == ["all"]:
        todo = list(EXPS)
    for k in todo:
        t = time.time(); EXPS[k](); print(f"{k} done in {time.time() - t:.0f}s", flush=True)
