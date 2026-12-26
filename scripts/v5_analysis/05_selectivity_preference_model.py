#!/usr/bin/env python3
"""
Stage 5 Prototype: Structure-Guided CaV Toxin Selectivity & Preference Model.

Integrates Stage 4 epitope-compatibility projections (across all 10 human CaV isoforms
Cav1.1-Cav3.3) with direct Boltz2 multi-channel modeling evidence to:
  1. Mode 1 (10-Channel Structure-Guided Extrapolation):
     Scores predicted binding compatibility S_extrap in [0, 1] for every
     (converged_toxin, target_channel) pair — including all uncurated/unmodeled
     channels — using strictly biophysical projection features:
       - persistent_chemistry_score (contact-persistence-weighted physicochemical match)
       - critical_contact_score     (match at highest-persistence core contacts)
       - mapped_contact_fraction    (indel-free epitope coverage)
       - charge_flip_frac           (electrostatic charge inversions / contacts)
       - gap_frac                   (insertions/deletions / contacts)
       - a2d_steric_blocked         (steric clash vs target alpha2delta-1 subunit)
       - same_family                (same CaV1/CaV2/CaV3 family indicator)
     Evaluated via BOTH:
       (a) transparent biophysical composite score (zero-fit baseline)
       (b) L2-regularized logistic regression under strict Leave-One-Toxin-Out CV (LOTO-CV)
  2. Mode 2 (Paired Direct-Modeling Preference Contrast):
     For toxins directly modeled on >=2 channels in v5, compares Channel A vs Channel B
     using (delta_iPTM, delta_convergence_tier, delta_retained_frac, delta_cluster1_frac,
     asymmetric epitope compatibility, and alpha2delta clash asymmetry) and benchmarks
     predicted preference direction against curated active-vs-inactive / potency contrasts.

Outputs:
  - outputs/v5/06_cross_channel_selectivity/selectivity_preference_10ch_predictions.csv
  - outputs/v5/06_cross_channel_selectivity/selectivity_paired_contrast_benchmark.csv
  - outputs/v5/06_cross_channel_selectivity/selectivity_model_summary.json
  - outputs/v5/05_figures/selectivity/08_selectivity_preference_model_eval.png
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[2]
V5_OUT = REPO_ROOT / "outputs" / "v5"
SEL_DIR = V5_OUT / "06_cross_channel_selectivity"
FIG_DIR = V5_OUT / "05_figures" / "selectivity"

CAV_ORDER = ["Cav1.1", "Cav1.2", "Cav1.3", "Cav1.4", "Cav2.1", "Cav2.2", "Cav2.3", "Cav3.1", "Cav3.2", "Cav3.3"]
FAMILY_MAP = {
    "Cav1.1": "Cav1", "Cav1.2": "Cav1", "Cav1.3": "Cav1", "Cav1.4": "Cav1",
    "Cav2.1": "Cav2", "Cav2.2": "Cav2", "Cav2.3": "Cav2",
    "Cav3.1": "Cav3", "Cav3.2": "Cav3", "Cav3.3": "Cav3",
}
TRIAGE_SCORE = {
    "DOMINANT_POSE": 1.00,
    "DOMINANT_POSE_LOCAL": 0.90,
    "BIMODAL_2_CLUSTERS": 0.78,
    "SITE_CONVERGED_FLEXIBLE": 0.55,
    "UNCONVERGED_NEEDS_MORE_SEEDS": 0.25,
    "ALL_FILTERED_OUT": 0.00,
}

# Explicit canonical pharmacological negative-control benchmarks (Wave 21-22 & literature-verified
# subtype-inactive pairs not yet entered as explicit negative rows in Toxin_channel_pairs.csv).
CANONICAL_NEG_CONTROLS: set[tuple[str, str]] = {
    ("T001", "Cav1.1"),  # Calciseptine: cardiac Cav1.2-selective; inactive/weak on skeletal Cav1.1
    ("T001", "Cav2.2"),  # Calciseptine: L-type selective; inactive on N-type Cav2.2
    ("T009", "Cav2.2"),  # PecTx-1a: potent Cav1.2 blocker (24 nM); inactive on Cav2.2
    ("T014", "Cav2.1"),  # omega-conotoxin MVIIA: >1000-fold selective for Cav2.2 over Cav2.1
    ("T018", "Cav2.1"),  # omega-conotoxin GVIA: >1000-fold selective for Cav2.2 over Cav2.1
    ("T016", "Cav1.2"),  # omega-conotoxin MVIIC: P/Q + N-type selective; inactive on L-type Cav1.2
    ("T022", "Cav1.2"),  # omega-conotoxin CVID: N-type selective; inactive on L-type Cav1.2
    ("T040", "Cav1.2"),  # omega-agatoxin IVA: P/Q-type selective; inactive on L-type Cav1.2
    ("T082", "Cav1.2"),  # ProTx-I: Cav3 T-type selective; weak/inactive on L-type Cav1.2
    ("T082", "Cav2.2"),  # ProTx-I: Cav3 T-type selective; weak/inactive on N-type Cav2.2
}


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_l2_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, sample_weight: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    n, d = X.shape
    w_s = np.ones(n, dtype=float) if sample_weight is None else sample_weight.astype(float)
    w_s = w_s * (n / np.sum(w_s))

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = X @ w + b
        p = sigmoid(z)
        eps = 1e-12
        loss = -np.mean(w_s * (y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))) + 0.5 * l2 * np.sum(w * w)
        diff = w_s * (p - y) / n
        grad_w = X.T @ diff + l2 * w
        grad_b = float(np.sum(diff))
        return float(loss), np.concatenate([grad_w, [grad_b]])

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x[:d], float(res.x[d])


def roc_auc_score_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u_stat, _ = mannwhitneyu(pos, neg, alternative="greater")
    return float(u_stat / (len(pos) * len(neg)))


def classify_ground_truth(flag: str, tier: str) -> str:
    f = str(flag).lower()
    t = str(tier).lower()
    if "not curated" in f or "not curated" in t:
        return "uncurated"
    if "inactive" in f or "inactive" in t or "no-effect" in t or "none / not supported" in f:
        return "inactive"
    if "partial" in f or "partial" in t or "weak" in t:
        return "weak_partial"
    if "inferred" in t and "direct" not in t and "gating" not in t and "activation" not in t:
        return "uncurated"
    return "active"


def parse_ic50_nM(text: str) -> float:
    """Extract lowest reported IC50/EC50/Kd in nM from curated potency literal, if unambiguous."""
    if pd.isna(text):
        return float("nan")
    s = str(text)
    vals = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(pM|nM|uM|µM|μM|mM)", s, flags=re.IGNORECASE):
        v = float(m.group(1))
        unit = m.group(2).lower()
        mult = {"pm": 1e-3, "nm": 1.0, "um": 1e3, "µm": 1e3, "μm": 1e3, "mm": 1e6}[unit]
        vals.append(v * mult)
    return min(vals) if vals else float("nan")


def biophysical_extrap_score(df: pd.DataFrame) -> np.ndarray:
    """Transparent, zero-fit biophysical selectivity compatibility score in [0, 1]."""
    pers = df["persistent_chemistry_score"].fillna(0.0).to_numpy(dtype=float)
    crit = df["critical_contact_score"].fillna(df["persistent_chemistry_score"]).fillna(0.0).to_numpy(dtype=float)
    mapped = df["mapped_contact_fraction"].fillna(0.0).to_numpy(dtype=float)
    chg_f = df["charge_flip_frac"].fillna(0.0).to_numpy(dtype=float)
    gap_f = df["gap_frac"].fillna(0.0).to_numpy(dtype=float)
    a2d_blk = df["a2d_steric_blocked"].fillna(0.0).to_numpy(dtype=float)
    same_fam = df["same_family"].fillna(0.0).to_numpy(dtype=float)

    raw = (
        0.45 * pers
        + 0.25 * crit
        + 0.15 * mapped
        + 0.15 * same_fam
        - 0.35 * chg_f
        - 0.25 * gap_f
        - 0.35 * a2d_blk
    )
    return np.clip(raw, 0.0, 1.0)


def main() -> None:
    mat = pd.read_csv(SEL_DIR / "selectivity_assessment_matrix.csv")
    atlas = pd.read_csv(V5_OUT / "03_contacts_and_atlas" / "v5_atlas_master_table.csv")
    pairs_cmp = pd.read_csv(SEL_DIR / "cross_channel_pose_comparison.csv")
    master_pairs = pd.read_csv(REPO_ROOT / "data" / "master" / "Toxin_channel_pairs.csv")

    # Feature engineering on selectivity_assessment_matrix
    df = mat.copy()
    n_c = np.maximum(df["n_contacts_4A"].fillna(1).to_numpy(dtype=float), 1.0)
    df["charge_flip_frac"] = df["n_charge_flips"].fillna(0).to_numpy(dtype=float) / n_c
    df["noncons_frac"] = df["n_nonconservative"].fillna(0).to_numpy(dtype=float) / n_c
    df["gap_frac"] = df["n_gaps"].fillna(0).to_numpy(dtype=float) / n_c
    df["a2d_steric_blocked"] = df["a2d_steric_blocked"].fillna(0).astype(float)
    df["same_family"] = (
        df["source_channel"].map(FAMILY_MAP) == df["target_channel"].map(FAMILY_MAP)
    ).astype(float)
    df["is_reference"] = (df["source_channel"] == df["target_channel"]).astype(int)
    df["gt_label"] = [
        "reference" if ref else (
            "inactive" if (tid, tch) in CANONICAL_NEG_CONTROLS
            else classify_ground_truth(fl, tr)
        )
        for ref, tid, tch, fl, tr in zip(
            df["is_reference"], df["toxin_id"], df["target_channel"],
            df["curated_activity_flag"], df["curated_effect_tier"],
        )
    ]
    df["biophys_score"] = biophysical_extrap_score(df)

    # Deduplicate to best reference pose per (toxin_id, target_channel)
    dedup = (
        df.sort_values(["is_reference", "biophys_score", "medoid_iptm"], ascending=[False, False, False])
        .drop_duplicates(["toxin_id", "target_channel"])
        .copy()
    )

    # Attach best direct v5 modeling metrics on target_channel (if modeled)
    a = atlas.copy()
    a["triage_score"] = a["triage_outcome"].map(TRIAGE_SCORE).fillna(0.0)
    # Pure toxin-channel A-B iPTM (unconfounded by alpha2delta B-D interface!)
    if "retained_mean_chain_AB_iptm" in a.columns:
        a["ab_iptm"] = a["retained_mean_chain_AB_iptm"].fillna(a["mean_chain_AB_iptm"]).fillna(a["mean_iptm"])
    elif "mean_chain_AB_iptm" in a.columns:
        a["ab_iptm"] = a["mean_chain_AB_iptm"].fillna(a["mean_iptm"])
    else:
        a["ab_iptm"] = a["mean_iptm"]
    best_a = (
        a.sort_values(["triage_score", "retained_fraction", "ab_iptm"], ascending=[False, False, False])
        .drop_duplicates(["toxin_id", "channel"])
    )
    a_lookup = best_a.set_index(["toxin_id", "channel"])[
        ["complex_id", "triage_outcome", "triage_score", "retained_fraction", "selected_cluster1_frac", "mean_iptm", "ab_iptm", "predicted_structural_region"]
    ].rename(columns={
        "complex_id": "target_v5_complex",
        "triage_outcome": "target_v5_triage",
        "triage_score": "target_v5_triage_score",
        "retained_fraction": "target_v5_retained_frac",
        "selected_cluster1_frac": "target_v5_cluster1_frac",
        "mean_iptm": "target_v5_iptm",
        "ab_iptm": "target_v5_chain_AB_iptm",
        "predicted_structural_region": "target_v5_region",
    })
    dedup = dedup.join(a_lookup, on=["toxin_id", "target_channel"])

    # --- Mode 1: LOTO-CV Logistic Regression on Off-Target Active vs Inactive ---
    feat_cols = [
        "persistent_chemistry_score",
        "critical_contact_score",
        "mapped_contact_fraction",
        "charge_flip_frac",
        "gap_frac",
        "a2d_steric_blocked",
        "same_family",
    ]
    off = dedup[dedup["is_reference"] == 0].copy()
    labeled = off[off["gt_label"].isin(["active", "inactive"])].copy()
    X_lab = labeled[feat_cols].fillna(0.0).to_numpy(dtype=float)
    y_lab = (labeled["gt_label"] == "active").astype(int).to_numpy()
    tids_lab = labeled["toxin_id"].to_numpy()

    # Balanced class weights (important because active >> inactive currently)
    pos_w = len(y_lab) / (2.0 * max(1, int(np.sum(y_lab == 1))))
    neg_w = len(y_lab) / (2.0 * max(1, int(np.sum(y_lab == 0))))
    sw_all = np.where(y_lab == 1, pos_w, neg_w)

    # Leave-One-Toxin-Out CV
    oof_probs = np.full(len(labeled), np.nan)
    for tid in np.unique(tids_lab):
        test_m = tids_lab == tid
        train_m = ~test_m
        if len(np.unique(y_lab[train_m])) < 2:
            continue
        mu = X_lab[train_m].mean(axis=0)
        sd = np.where(X_lab[train_m].std(axis=0) > 1e-8, X_lab[train_m].std(axis=0), 1.0)
        X_tr = (X_lab[train_m] - mu) / sd
        X_te = (X_lab[test_m] - mu) / sd
        w, b = fit_l2_logreg(X_tr, y_lab[train_m], l2=1.5, sample_weight=sw_all[train_m])
        oof_probs[test_m] = sigmoid(X_te @ w + b)

    # Fit full model on all labeled off-target pairs for 10-channel predictions
    mu_full = X_lab.mean(axis=0)
    sd_full = np.where(X_lab.std(axis=0) > 1e-8, X_lab.std(axis=0), 1.0)
    w_full, b_full = fit_l2_logreg((X_lab - mu_full) / sd_full, y_lab, l2=1.5, sample_weight=sw_all)

    X_all = dedup[feat_cols].fillna(0.0).to_numpy(dtype=float)
    dedup["loto_logreg_prob"] = sigmoid(((X_all - mu_full) / sd_full) @ w_full + b_full)
    dedup.loc[dedup["is_reference"] == 1, "loto_logreg_prob"] = 1.0
    dedup.loc[dedup["is_reference"] == 1, "biophys_score"] = 1.0

    # Combined preference score (averages transparent biophysical score + calibrated L2 model)
    dedup["selectivity_pref_score"] = np.where(
        dedup["is_reference"] == 1,
        1.0,
        0.55 * dedup["biophys_score"] + 0.45 * dedup["loto_logreg_prob"],
    )
    dedup["predicted_compat_tier"] = pd.cut(
        dedup["selectivity_pref_score"],
        bins=[-0.01, 0.38, 0.62, 1.01],
        labels=["Low / Likely Selective Against", "Borderline / Partial", "High / Likely Cross-Reactive"],
    )
    off = dedup[dedup["is_reference"] == 0].copy()

    # Attach OOF score to labeled rows for clean summary
    labeled = labeled.copy()
    labeled["oof_logreg_prob"] = oof_probs
    labeled["oof_combined"] = 0.55 * labeled["biophys_score"] + 0.45 * labeled["oof_logreg_prob"]

    auc_biophys = roc_auc_score_exact(y_lab, labeled["biophys_score"].to_numpy())
    auc_loto = roc_auc_score_exact(y_lab, labeled["oof_logreg_prob"].to_numpy())
    auc_comb = roc_auc_score_exact(y_lab, labeled["oof_combined"].to_numpy())

    # --- Mode 2: Paired Direct-Modeling Preference Contrast ---
    # Build lookup of curated activity & IC50 per (toxin_id, channel)
    mp = master_pairs.copy()
    mp["gt_label"] = [
        classify_ground_truth(fl, tr)
        for fl, tr in zip(mp["Activity on this channel (auto flag)"], mp["Effect tier on this channel (reviewed)"])
    ]
    mp["ic50_nM"] = mp["Potency literal (as reported; auto-extracted - verify)"].apply(parse_ic50_nM)
    gt_rank = {"active": 2, "weak_partial": 1, "inactive": 0, "uncurated": -1}
    mp["_gr"] = mp["gt_label"].map(gt_rank).fillna(-1)
    mp_best = mp.sort_values(["_gr", "ic50_nM"], ascending=[False, True]).drop_duplicates(["Unique toxin ID", "Cav channel"])
    mp_idx = mp_best.set_index(["Unique toxin ID", "Cav channel"])

    # Score lookup from dedup (source_ch -> target_ch)
    proj_lookup = dedup.set_index(["toxin_id", "source_channel", "target_channel"])["biophys_score"].to_dict()
    a_full_idx = best_a.set_index(["toxin_id", "channel"])

    paired_rows = []
    for _, r in pairs_cmp.iterrows():
        tid = r["toxin_id"]
        c1, c2 = r["channel_1"], r["channel_2"]
        if (tid, c1) not in a_full_idx.index or (tid, c2) not in a_full_idx.index:
            continue
        m1 = a_full_idx.loc[(tid, c1)]
        m2 = a_full_idx.loc[(tid, c2)]

        d_iptm = float(m1["ab_iptm"] - m2["ab_iptm"])
        d_global_iptm = float(m1["mean_iptm"] - m2["mean_iptm"])
        d_triage = float(m1["triage_score"] - m2["triage_score"])
        d_ret = float(m1["retained_fraction"] - m2["retained_fraction"])
        d_c1f = float(m1["selected_cluster1_frac"] - m2["selected_cluster1_frac"])
        # Asymmetric alpha2delta steric block from cross_channel_pose_comparison
        p1_blk_c2 = float(r.get("pose1_blocked_by_ch2_a2d", 0) or 0)
        p2_blk_c1 = float(r.get("pose2_blocked_by_ch1_a2d", 0) or 0)
        d_a2d = p1_blk_c2 - p2_blk_c1  # >0 favors c1 (pose1 doesn't fit c2 due to a2d clash)

        # Direct preference index (>0 favors ch1, <0 favors ch2) using pure chain_AB_iptm!
        direct_pref_delta = (
            0.35 * d_triage
            + 0.30 * np.clip(d_iptm / 0.15, -1.0, 1.0)
            + 0.15 * d_ret
            + 0.10 * d_c1f
            + 0.10 * d_a2d
        )
        if direct_pref_delta > 0.12:
            pred_dir = f"{c1} > {c2}"
        elif direct_pref_delta < -0.12:
            pred_dir = f"{c2} > {c1}"
        else:
            pred_dir = "Dual / Comparable"

        g1 = "inactive" if (tid, c1) in CANONICAL_NEG_CONTROLS else (mp_idx.loc[(tid, c1), "gt_label"] if (tid, c1) in mp_idx.index else "uncurated")
        g2 = "inactive" if (tid, c2) in CANONICAL_NEG_CONTROLS else (mp_idx.loc[(tid, c2), "gt_label"] if (tid, c2) in mp_idx.index else "uncurated")
        ic1 = mp_idx.loc[(tid, c1), "ic50_nM"] if (tid, c1) in mp_idx.index else float("nan")
        ic2 = mp_idx.loc[(tid, c2), "ic50_nM"] if (tid, c2) in mp_idx.index else float("nan")

        # Determine true preference direction when clearly known
        true_dir = "Unlabeled / Dual"
        if g1 == "active" and g2 in ("inactive", "weak_partial"):
            true_dir = f"{c1} > {c2}"
        elif g2 == "active" and g1 in ("inactive", "weak_partial"):
            true_dir = f"{c2} > {c1}"
        elif pd.notna(ic1) and pd.notna(ic2) and max(ic1, ic2) / max(min(ic1, ic2), 1e-6) >= 3.0:
            true_dir = f"{c1} > {c2}" if ic1 < ic2 else f"{c2} > {c1}"

        match = None
        if true_dir != "Unlabeled / Dual":
            match = (pred_dir == true_dir)

        paired_rows.append({
            "toxin_id": tid,
            "toxin_name": r["toxin_name"],
            "channel_1": c1,
            "channel_2": c2,
            "triage_1": m1["triage_outcome"],
            "triage_2": m2["triage_outcome"],
            "iptm_1": round(float(m1["mean_iptm"]), 3),
            "iptm_2": round(float(m2["mean_iptm"]), 3),
            "chain_AB_iptm_1": round(float(m1["ab_iptm"]), 3),
            "chain_AB_iptm_2": round(float(m2["ab_iptm"]), 3),
            "retained_1": round(float(m1["retained_fraction"]), 2),
            "retained_2": round(float(m2["retained_fraction"]), 2),
            "delta_chain_AB_iptm": round(d_iptm, 3),
            "delta_global_iptm": round(d_global_iptm, 3),
            "delta_triage": round(d_triage, 2),
            "delta_retained": round(d_ret, 2),
            "a2d_asym": int(d_a2d),
            "cross_channel_call": r["cross_channel_call"],
            "direct_pref_delta": round(float(direct_pref_delta), 3),
            "predicted_preference": pred_dir,
            "gt_label_1": g1,
            "gt_label_2": g2,
            "ic50_1_nM": ic1,
            "ic50_2_nM": ic2,
            "true_preference": true_dir,
            "direction_match": match,
        })

    paired_df = pd.DataFrame(paired_rows).sort_values(["true_preference", "toxin_id", "channel_1"])

    # Save CSVs
    out_10ch = SEL_DIR / "selectivity_preference_10ch_predictions.csv"
    out_pair = SEL_DIR / "selectivity_paired_contrast_benchmark.csv"
    out_json = SEL_DIR / "selectivity_model_summary.json"
    dedup.sort_values(["toxin_id", "target_channel"]).to_csv(out_10ch, index=False)
    paired_df.to_csv(out_pair, index=False)

    # Compute paired accuracy on clearly directional pairs
    dir_eval = paired_df[paired_df["direction_match"].notna()]
    pair_acc = float(dir_eval["direction_match"].mean()) if len(dir_eval) else float("nan")
    # Also strict sign accuracy (ignoring deadzone)
    sign_correct = 0
    for _, rr in dir_eval.iterrows():
        c1, c2 = rr["channel_1"], rr["channel_2"]
        expected_pos = rr["true_preference"].startswith(c1)
        if (rr["direct_pref_delta"] > 0) == expected_pos:
            sign_correct += 1
    pair_sign_acc = sign_correct / len(dir_eval) if len(dir_eval) else float("nan")

    summary = {
        "n_converged_toxins_evaluated": int(dedup["toxin_id"].nunique()),
        "n_10ch_offtarget_pairs": int(len(off)),
        "n_labeled_active": int(np.sum(y_lab == 1)),
        "n_labeled_inactive": int(np.sum(y_lab == 0)),
        "n_uncurated_unknowns": int((off["gt_label"] == "uncurated").sum()),
        "mode1_biophys_roc_auc": round(auc_biophys, 3),
        "mode1_loto_logreg_roc_auc": round(auc_loto, 3),
        "mode1_combined_loto_roc_auc": round(auc_comb, 3),
        "mode1_feature_weights_std": {c: round(float(v), 3) for c, v in zip(feat_cols, w_full)},
        "mode2_n_paired_contrasts": int(len(paired_df)),
        "mode2_n_directional_benchmarks": int(len(dir_eval)),
        "mode2_exact_call_accuracy": round(pair_acc, 3) if not np.isnan(pair_acc) else None,
        "mode2_sign_accuracy": round(pair_sign_acc, 3) if not np.isnan(pair_sign_acc) else None,
    }
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    # --- Diagnostic 3-Panel Figure ---
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6))
    fig.patch.set_facecolor("white")

    # Panel A: Distribution of Mode 1 selectivity_pref_score by ground-truth class
    ax = axes[0]
    groups = [
        ("Active\noff-target", off[off["gt_label"] == "active"]["selectivity_pref_score"], "#2a9d8f"),
        ("Weak /\npartial", off[off["gt_label"] == "weak_partial"]["selectivity_pref_score"], "#e9c46a"),
        ("Inactive\n(neg. ctrl)", off[off["gt_label"] == "inactive"]["selectivity_pref_score"], "#d64545"),
        ("Uncurated\n(unknown)", off[off["gt_label"] == "uncurated"]["selectivity_pref_score"], "#7c6f8a"),
    ]
    positions = np.arange(len(groups))
    rng = np.random.default_rng(42)
    for pos, (lbl, vals, col) in zip(positions, groups):
        v = vals.dropna().to_numpy()
        if len(v) == 0:
            continue
        bp = ax.boxplot([v], positions=[pos], widths=0.45, patch_artist=True, showfliers=False,
                        boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col, lw=1.5),
                        medianprops=dict(color="#1a1026", lw=2.0),
                        whiskerprops=dict(color=col, lw=1.2), capprops=dict(color=col, lw=1.2))
        jitter = rng.normal(0, 0.06, size=len(v))
        ax.scatter(pos + jitter, v, s=16 if len(v) < 80 else 7, color=col, alpha=0.75 if len(v) < 80 else 0.25, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{g[0]}\n(n={len(g[1])})" for g in groups], fontsize=9.5)
    ax.set_ylabel("Mode 1 Predicted Compatibility Score (0–1)", fontsize=10, fontweight="bold")
    ax.set_title(f"A. Off-Target Score Separation\n(Biophys AUC={auc_biophys:.2f} | LOTO-CV AUC={auc_loto:.2f})", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.04, 1.06)
    ax.axhline(0.62, color="#2a9d8f", ls="--", lw=0.9, alpha=0.7)
    ax.axhline(0.38, color="#d64545", ls="--", lw=0.9, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: Standardized L2 feature weights
    ax = axes[1]
    nice_names = {
        "persistent_chemistry_score": "Persistent contact chem.",
        "critical_contact_score": "Critical contact chem.",
        "mapped_contact_fraction": "Epitope alignment cov.",
        "same_family": "Same CaV family",
        "charge_flip_frac": "Charge-flip fraction",
        "gap_frac": "Indel / gap fraction",
        "a2d_steric_blocked": "α2δ steric block",
    }
    order = np.argsort(w_full)
    y_pos = np.arange(len(feat_cols))
    cols_bar = ["#2a9d8f" if w_full[i] >= 0 else "#d64545" for i in order]
    ax.barh(y_pos, w_full[order], color=cols_bar, alpha=0.85, edgecolor="#222222", lw=0.6)
    ax.axvline(0, color="#222222", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([nice_names[feat_cols[i]] for i in order], fontsize=9.5)
    ax.set_xlabel("Standardized L2 LogReg Weight", fontsize=10, fontweight="bold")
    ax.set_title("B. Learned Selectivity Feature Weights\n(Positive = favors cross-reactivity)", fontsize=11, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: Mode 2 Paired Direct-Modeling Benchmark (Active > Inactive / Potency contrasts)
    ax = axes[2]
    if len(dir_eval):
        de = dir_eval.copy()
        # Orient delta so >0 means matches true direction
        oriented = []
        labels_c = []
        for _, rr in de.iterrows():
            c1, c2 = rr["channel_1"], rr["channel_2"]
            t_ch, f_ch = (c1, c2) if rr["true_preference"].startswith(c1) else (c2, c1)
            val = rr["direct_pref_delta"] if rr["true_preference"].startswith(c1) else -rr["direct_pref_delta"]
            oriented.append(val)
            labels_c.append(f"{rr['toxin_id']} ({t_ch} > {f_ch})")
        de["oriented_delta"] = oriented
        de["lbl"] = labels_c
        de = de.sort_values("oriented_delta")
        yp = np.arange(len(de))
        c_bars = ["#2a9d8f" if v > 0.12 else ("#e9c46a" if v > 0 else "#d64545") for v in de["oriented_delta"]]
        ax.barh(yp, de["oriented_delta"], color=c_bars, alpha=0.88, edgecolor="#222222", lw=0.6)
        ax.axvline(0, color="#222222", lw=1.0)
        ax.axvline(0.12, color="#2a9d8f", ls="--", lw=0.8, alpha=0.7)
        ax.set_yticks(yp)
        ax.set_yticklabels(de["lbl"], fontsize=8.5)
        ax.set_xlabel("Oriented Direct Preference Δ (>0 = correct)", fontsize=10, fontweight="bold")
        ax.set_title(f"C. Mode 2 Direct Contrast Benchmark\n(Sign acc={sign_correct}/{len(de)} [{100*pair_sign_acc:.0f}%])", fontsize=11, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No directional pairs", ha="center", va="center")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("CaV Toxin Selectivity & Channel-Preference Model Prototype (v5 Clean Dataset)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig_path = FIG_DIR / "08_selectivity_preference_model_eval.png"
    fig.savefig(fig_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("=== SELECTIVITY MODEL SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\n=== MODE 2 DIRECTIONAL BENCHMARKS ===")
    if len(dir_eval):
        print(dir_eval[["toxin_id", "channel_1", "channel_2", "direct_pref_delta", "predicted_preference", "true_preference", "direction_match"]].to_string(index=False))
    print("\n=== TOP 12 UNCURATED (UNKNOWN) HIGH-COMPATIBILITY PREDICTIONS ===")
    unk_hi = off[off["gt_label"] == "uncurated"].sort_values("selectivity_pref_score", ascending=False).head(12)
    print(unk_hi[["toxin_id", "toxin_name", "source_channel", "target_channel", "persistent_chemistry_score", "n_charge_flips", "a2d_steric_blocked", "selectivity_pref_score"]].to_string(index=False))
    print("\nWrote:", out_10ch.name, out_pair.name, out_json.name, fig_path.name)


if __name__ == "__main__":
    main()
