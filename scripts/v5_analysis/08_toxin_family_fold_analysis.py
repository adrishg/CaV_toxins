#!/usr/bin/env python3
"""
Toxin Family / Structural Fold Binding-Mode Agreement vs. Divergence Analysis (v5)
==================================================================================
Tests whether toxins sharing the same structural fold or toxin family converge on
the same CaV binding site & mechanism ("agreement"), or whether the same fold/family
modulates CaV channels via different sites (e.g., Pore vs VSD-I/II/III/IV vs
Pore-shoulder / alpha2delta).

Outputs:
  outputs/v5/09_family_fold_analysis/
    - toxin_family_fold_assignments.csv
    - converged_family_binding_modes.csv
    - family_agreement_summary.csv
    - within_family_pairwise_similarity.csv
  outputs/v5/05_figures/family_fold/
    - F1_family_fold_binding_site_matrix.{png,pdf}
    - F2_within_family_seqid_vs_site_agreement.{png,pdf}
    - F3_family_fold_flexpepdock_validation.{png,pdf}
"""
from __future__ import annotations

import math
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex

REPO_ROOT = Path(__file__).resolve().parents[2]
MASTER_CSV = REPO_ROOT / "data" / "master" / "Toxin_unique.csv"
V5_OUT = REPO_ROOT / "outputs" / "v5"
ATLAS_CSV = V5_OUT / "03_contacts_and_atlas" / "v5_atlas_master_table.csv"
CONTACTS_CSV = V5_OUT / "03_contacts_and_atlas" / "interface_contacts_detail.csv"
FPD_CSV = V5_OUT / "08_flexpepdock" / "flexpepdock_summary.csv"

OUT_DIR = V5_OUT / "09_family_fold_analysis"
FIG_DIR = V5_OUT / "05_figures" / "family_fold"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

MAGMA = plt.get_cmap("magma")
INK = to_hex(MAGMA(0.13))
MUTED = "#5d6876"


def classify_fold_and_subfamily(row: pd.Series) -> tuple[str, str]:
    """Assign clean hierarchical (fold_superfamily, toxin_subfamily) from master metadata."""
    # Prefer standardized curated columns from Toxin_unique.csv when populated
    fs = str(row.get("Fold superfamily", "") or "").strip()
    ts = str(row.get("Toxin subfamily", "") or "").strip()
    if fs and ts and fs.lower() != "nan" and ts.lower() != "nan":
        return fs, ts

    ff = str(row.get("Family / fold", "") or "").strip()
    fl = ff.lower()
    org = str(row.get("Organism", "") or "").lower()
    name = str(row.get("Toxin (primary name)", "") or "").lower()
    mech = str(row.get("Mechanism class (analysis)", "") or "").lower()

    # 1. Three-finger toxins (snake 3FTx)
    if "three-finger" in fl or "3ftx" in fl:
        return "Three-finger toxin (3FTx)", "Snake 3FTx (Calciseptine-like)"

    # 2. Type-III omega-agatoxin (76-aa 12-Cys)
    if "type-iii" in fl or "76-aa" in fl or "agatoxin iiia" in name or "agatoxin iiib" in name:
        return "Type-III ω-agatoxin (12-Cys)", "Spider Type-III ω-Agatoxin"

    # 3. Kunitz-type (Calcicludine, etc.)
    if "kunitz" in fl:
        return "Kunitz-type", "Snake Kunitz-type"

    # 4. Sea anemone APETx-like
    if "apetx" in fl or "sea anemone" in fl or "sea-anemone" in fl or "anthopleura" in org or "bunodosoma" in org:
        return "APETx-like (Sea anemone)", "Sea Anemone APETx-like"

    # 5. Scorpion calcins (ICK) vs other scorpion toxins
    if "calcin" in name or "calcin" in fl:
        if any(k in name for k in ["calcin", "imperatoxin", "maurocalcin", "opicalcin", "hadrucalcin", "hemicalcin"]):
            return "ICK / Knottin", "ICK: Scorpion Calcin"
    if any(k in org for k in ["scorpio", "pandinus", "parabuthus", "mesobuthus", "tityus", "centruroides", "leiurus", "buthus", "androctonus", "hadrurus", "heterometrus", "opistophthalmus"]):
        if "calcin" in name:
            return "ICK / Knottin", "ICK: Scorpion Calcin"
        if "ick" in fl or "knottin" in fl:
            return "ICK / Knottin", "ICK: Scorpion Other"
        return "Scorpion non-ICK", "Scorpion α/β & Kurtoxin-like"

    # 6. Cone snail toxins (O1-superfamily ICK vs other conotoxins)
    if "conus" in org or "conotoxin" in fl or "conopeptide" in fl or "con-ikot" in fl:
        if "ick" in fl or "knottin" in fl or "o-superfamily" in fl or "o1-superfamily" in fl:
            return "ICK / Knottin", "ICK: ω-Conotoxin (O1-superfamily)"
        return "Non-ICK Conotoxin", "Conotoxin (other superfamilies)"

    # 7. Spider ICK / Knottin (sub-grouped into Gating-Modifier / ProTx-theraphotoxin vs ω-Agatoxin/Ctenitoxin/Other)
    if "ick" in fl or "knottin" in fl:
        if "protx" in fl or "gating modifier" in fl or "vsd-targeting" in fl or "protx" in name or "vstx" in name or "hatx" in name or "patx" in name or "pn3a" in name or "avsp" in name or "vsd gating" in mech:
            return "ICK / Knottin", "ICK: Spider Gating-Modifier (VSD-like)"
        if "agatoxin" in fl or "agatoxin" in name or "phoneutria" in fl or "tx3" in fl or "hwtx" in fl or "omega" in fl or "omega" in name or "ctenitoxin" in fl:
            return "ICK / Knottin", "ICK: Spider ω-Toxin / Agatoxin / Tx3"
        return "ICK / Knottin", "ICK: Spider Other / Unclassified"

    # 8. Other non-ICK animal venom scaffolds
    if "centipede" in fl or "scolopendra" in org:
        return "Other Venom Scaffold", "Centipede (Scoloptoxin)"
    if "ant" in fl:
        return "Other Venom Scaffold", "Ant (Ectatomin / Poneritoxin)"
    if "shrew" in fl or "blarina" in org:
        return "Other Venom Scaffold", "Shrew BPP2 (Helical)"

    return "Other Venom Scaffold", "Other / Unresolved Fold"


def seq_identity(s1: str, s2: str) -> float:
    """Fast normalized pairwise sequence identity (0..100%) via SequenceMatcher."""
    a = "".join(c for c in str(s1).upper() if c.isalpha())
    b = "".join(c for c in str(s2).upper() if c.isalpha())
    if not a or not b:
        return np.nan
    return 100.0 * SequenceMatcher(None, a, b).ratio()


def shannon_entropy(counts: list[int]) -> float:
    tot = sum(counts)
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def refine_binding_site(row: pd.Series) -> str:
    """Standardize predicted structural region into clean presentation categories."""
    reg = str(row.get("predicted_structural_region", "") or "").strip()
    if reg in {"Pore", "VSD-I", "VSD-II", "VSD-III", "VSD-IV"}:
        return reg
    # Distinguish alpha2delta-contacting outer-pore/linker vs channel-only linker
    if bool(row.get("touches_alpha2delta_persistent", False)):
        return "Outer-Turret / α2δ"
    return "Other / Linker"


def main() -> None:
    # 1. Load unique venom peptide toxins (123)
    tu = pd.read_csv(MASTER_CSV, low_memory=False)
    tu = tu[tu["Counts as unique toxin?"].astype(str).str.startswith("Yes")].copy()
    tu["toxin_id"] = tu["Unique toxin ID"].astype(str).str.strip()
    pairs = tu.apply(classify_fold_and_subfamily, axis=1)
    tu["fold_superfamily"] = [p[0] for p in pairs]
    tu["toxin_subfamily"] = [p[1] for p in pairs]

    assign_cols = [
        "toxin_id", "Toxin (primary name)", "Organism", "Family / fold",
        "fold_superfamily", "toxin_subfamily", "Mature length", "# Cys",
        "Mechanism class (analysis)", "VSD address (CaV; analysis)",
    ]
    tu[assign_cols].to_csv(OUT_DIR / "toxin_family_fold_assignments.csv", index=False)

    # 2. Load converged complexes from v5 atlas + FlexPepDock summary
    atlas = pd.read_csv(ATLAS_CSV, low_memory=False)
    conv = atlas[atlas["triage_outcome"].isin(
        ["DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"]
    )].copy()
    conv["toxin_id"] = conv["toxin_id"].astype(str).str.strip()
    conv = conv.merge(
        tu[["toxin_id", "Toxin (primary name)", "Organism", "Family / fold",
            "fold_superfamily", "toxin_subfamily", "Mature sequence",
            "Mechanism class (analysis)", "VSD address (CaV; analysis)"]],
        on="toxin_id", how="inner",
    )
    conv["binding_site"] = conv.apply(refine_binding_site, axis=1)

    # Merge best FlexPepDock score per complex_id
    if FPD_CSV.exists():
        fpd = pd.read_csv(FPD_CSV, low_memory=False)
        fpd["med10_I_sc"] = pd.to_numeric(fpd.get("med10_I_sc"), errors="coerce")
        fpd["med10_rmsBB_if"] = pd.to_numeric(fpd.get("med10_rmsBB_if"), errors="coerce")
        fpd["strong_funnel"] = (fpd["med10_I_sc"] <= -40.0) & (fpd["med10_rmsBB_if"] <= 2.0)
        fpd_best = (
            fpd.sort_values(["strong_funnel", "med10_I_sc"], ascending=[False, True])
               .groupby("complex_id", as_index=False)
               .first()[["complex_id", "med10_I_sc", "med10_rmsBB_if", "strong_funnel"]]
        )
        conv = conv.merge(fpd_best, on="complex_id", how="left")
    else:
        conv["med10_I_sc"] = np.nan
        conv["med10_rmsBB_if"] = np.nan
        conv["strong_funnel"] = False

    # 3. Build per-complex domain-contact profile from interface_contacts_detail.csv
    contacts = pd.read_csv(CONTACTS_CSV, low_memory=False)
    contacts = contacts[contacts["complex_id"].isin(set(conv["complex_id"]))].copy()
    contacts["domain_tag"] = np.where(
        contacts["partner_chain"].astype(str) == "D",
        "alpha2delta",
        contacts["region"].astype(str).fillna("Other"),
    )
    # Persistent domain contact sets (contact_freq >= 0.30) for cross-channel comparison
    pers = contacts[contacts["contact_freq"] >= 0.30]
    domain_sets: dict[str, set[str]] = (
        pers.groupby("complex_id")["domain_tag"].apply(set).to_dict()
    )
    # Fine-grained residue contact sets (for same-channel comparisons)
    res_sets: dict[str, set[tuple[str, int]]] = (
        pers.groupby("complex_id")
            .apply(lambda g: set(zip(g["partner_chain"].astype(str), g["resnum"].astype(int))))
            .to_dict()
    )
    conv["contact_domains"] = conv["complex_id"].map(
        lambda c: "; ".join(sorted(domain_sets.get(c, set())))
    )

    keep_cols = [
        "complex_id", "toxin_id", "Toxin (primary name)", "channel",
        "fold_superfamily", "toxin_subfamily", "Family / fold", "Organism",
        "triage_outcome", "n_retained", "cluster1_frac",
        "predicted_structural_region", "binding_site", "contact_domains",
        "retained_mean_chain_AB_iptm", "mean_chain_AD_iptm",
        "med10_I_sc", "med10_rmsBB_if", "strong_funnel",
        "Mechanism class (analysis)", "VSD address (CaV; analysis)",
    ]
    conv[keep_cols].sort_values(["toxin_subfamily", "binding_site", "toxin_id"]).to_csv(
        OUT_DIR / "converged_family_binding_modes.csv", index=False
    )

    # 4. Per-subfamily agreement vs. divergence summary
    site_order = ["Pore", "VSD-I", "VSD-II", "VSD-III", "VSD-IV", "Outer-Turret / α2δ", "Other / Linker"]
    rows = []
    for sf, g in conv.groupby("toxin_subfamily"):
        vc = g["binding_site"].value_counts()
        n_cplx = len(g)
        n_tox = g["toxin_id"].nunique()
        dom_site = vc.index[0]
        dom_cnt = int(vc.iloc[0])
        agree_pct = 100.0 * dom_cnt / n_cplx
        n_distinct_sites = int((vc > 0).sum())
        ent = shannon_entropy(vc.tolist())
        n_strong = int(g["strong_funnel"].fillna(False).sum())
        n_fpd = int(g["med10_I_sc"].notna().sum())
        if agree_pct >= 80.0 and n_cplx >= 2:
            verdict = "Strong agreement"
        elif n_distinct_sites >= 3 or agree_pct < 60.0:
            verdict = "Divergent multi-site"
        else:
            verdict = "Moderate / small-N"
        rec = {
            "toxin_subfamily": sf,
            "fold_superfamily": g["fold_superfamily"].iloc[0],
            "n_unique_toxins_converged": n_tox,
            "n_converged_complexes": n_cplx,
            "dominant_binding_site": dom_site,
            "agreement_pct": round(agree_pct, 1),
            "n_distinct_sites": n_distinct_sites,
            "site_entropy_bits": round(ent, 3),
            "fpd_scored": n_fpd,
            "fpd_strong_funnel": n_strong,
            "verdict": verdict,
        }
        for s in site_order:
            rec[f"n_{s}"] = int(vc.get(s, 0))
        rows.append(rec)
    summary_df = pd.DataFrame(rows).sort_values(
        ["n_converged_complexes", "agreement_pct"], ascending=[False, False]
    )
    summary_df.to_csv(OUT_DIR / "family_agreement_summary.csv", index=False)

    # 5. Pairwise within-subfamily sequence identity vs structural contact similarity
    # Use best representative complex per (toxin_id, channel) or per toxin_id
    best_per_tox = (
        conv.sort_values(["strong_funnel", "cluster1_frac", "n_retained"], ascending=[False, False, False])
            .groupby(["toxin_id", "channel"], as_index=False)
            .first()
    )
    pair_rows = []
    for sf, g in best_per_tox.groupby("toxin_subfamily"):
        recs = g.to_dict("records")
        if len(recs) < 2:
            continue
        for r1, r2 in combinations(recs, 2):
            if r1["toxin_id"] == r2["toxin_id"]:
                continue
            sid = seq_identity(r1["Mature sequence"], r2["Mature sequence"])
            d1 = domain_sets.get(r1["complex_id"], set())
            d2 = domain_sets.get(r2["complex_id"], set())
            dom_jacc = (len(d1 & d2) / len(d1 | d2)) if (d1 | d2) else np.nan
            same_ch = r1["channel"] == r2["channel"]
            res_jacc = np.nan
            if same_ch:
                rs1 = res_sets.get(r1["complex_id"], set())
                rs2 = res_sets.get(r2["complex_id"], set())
                res_jacc = (len(rs1 & rs2) / len(rs1 | rs2)) if (rs1 | rs2) else np.nan
            pair_rows.append({
                "toxin_subfamily": sf,
                "fold_superfamily": r1["fold_superfamily"],
                "toxin_1": r1["toxin_id"],
                "name_1": r1["Toxin (primary name)"],
                "channel_1": r1["channel"],
                "site_1": r1["binding_site"],
                "toxin_2": r2["toxin_id"],
                "name_2": r2["Toxin (primary name)"],
                "channel_2": r2["channel"],
                "site_2": r2["binding_site"],
                "same_channel": same_ch,
                "same_binding_site": r1["binding_site"] == r2["binding_site"],
                "seq_identity_pct": round(sid, 1) if pd.notna(sid) else np.nan,
                "domain_contact_jaccard": round(dom_jacc, 3) if pd.notna(dom_jacc) else np.nan,
                "residue_contact_jaccard_same_ch": round(res_jacc, 3) if pd.notna(res_jacc) else np.nan,
            })
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(OUT_DIR / "within_family_pairwise_similarity.csv", index=False)

    # =========================================================================
    # FIGURE F1: Family / Fold x Predicted Binding Region Matrix + Agreement %
    # =========================================================================
    site_colors = {
        "Pore": to_hex(MAGMA(0.18)),
        "VSD-I": to_hex(MAGMA(0.38)),
        "VSD-II": to_hex(MAGMA(0.50)),
        "VSD-III": to_hex(MAGMA(0.62)),
        "VSD-IV": to_hex(MAGMA(0.74)),
        "Outer-Turret / α2δ": to_hex(MAGMA(0.86)),
        "Other / Linker": "#c7cad4",
    }
    plot_df = summary_df.iloc[::-1].reset_index(drop=True)  # top = largest N

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.14}
    )
    fig.patch.set_facecolor("white")

    y = np.arange(len(plot_df))
    left = np.zeros(len(plot_df))
    for s in site_order:
        vals = plot_df[f"n_{s}"].values
        pct = 100.0 * vals / plot_df["n_converged_complexes"].values
        ax1.barh(y, pct, left=left, height=0.66, color=site_colors[s], edgecolor="white", linewidth=0.8, label=s)
        for i, (v, p) in enumerate(zip(vals, pct)):
            if p >= 11.0:
                txt_col = "white" if s in {"Pore", "VSD-I", "VSD-II", "VSD-III"} else INK
                ax1.text(left[i] + p / 2.0, y[i], f"{v}", ha="center", va="center",
                         fontsize=8.8, fontweight="bold", color=txt_col)
        left += pct

    ylabels = [
        f"{r['toxin_subfamily']}\n(n={r['n_unique_toxins_converged']} toxins, {r['n_converged_complexes']} cplx)"
        for _, r in plot_df.iterrows()
    ]
    ax1.set_yticks(y)
    ax1.set_yticklabels(ylabels, fontsize=9.2, fontweight="bold", color=INK)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Pose-Converged Complexes (%)", fontsize=10.5, fontweight="bold", color=INK)
    ax1.set_title("A. Predicted CaV Binding-Site Composition by Toxin Family / Fold",
                  fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False, fontsize=8.8)

    # Panel B: Agreement % bar colored by verdict (magma dark purple = agreement, warm coral = divergent)
    verdict_colors = {
        "Strong agreement": to_hex(MAGMA(0.24)),
        "Moderate / small-N": to_hex(MAGMA(0.56)),
        "Divergent multi-site": to_hex(MAGMA(0.76)),
    }
    bar_cols = [verdict_colors[v] for v in plot_df["verdict"]]
    ax2.barh(y, plot_df["agreement_pct"], height=0.62, color=bar_cols, edgecolor="white", linewidth=0.8)
    for i, (_, r) in enumerate(plot_df.iterrows()):
        ax2.text(
            min(r["agreement_pct"] + 2.2, 101.0), y[i],
            f"{r['agreement_pct']:.0f}% ({r['dominant_binding_site']})\nH={r['site_entropy_bits']:.2f} bits",
            va="center", ha="left", fontsize=8.1, fontweight="bold", color=INK,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 152)
    ax2.axvline(80, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xlabel("Within-Family Site Agreement (%)", fontsize=10.5, fontweight="bold", color=INK)
    ax2.set_title("B. Agreement vs. Multi-Site Divergence", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Small legend for Panel B verdicts
    from matplotlib.patches import Patch
    v_handles = [Patch(facecolor=c, label=k) for k, c in verdict_colors.items()]
    ax2.legend(handles=v_handles, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=1, frameon=False, fontsize=8.5)

    fig.suptitle(
        "Toxin Family & Fold Binding-Mode Agreement vs. Divergence Across CaV Channels",
        fontsize=14.2, fontweight="bold", color=INK, y=0.99,
    )
    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.23, right=0.97)
    fig.savefig(FIG_DIR / "F1_family_fold_binding_site_matrix.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "F1_family_fold_binding_site_matrix.pdf", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # =========================================================================
    # FIGURE F2: Within-Family Sequence Identity vs Structural Contact Overlap
    # =========================================================================
    major_fams = [
        "ICK: ω-Conotoxin (O1-superfamily)",
        "ICK: Spider Gating-Modifier (VSD-like)",
        "ICK: Spider ω-Toxin / Agatoxin / Tx3",
        "ICK: Spider Other / Unclassified",
    ]
    sub_p = pairs_df[pairs_df["toxin_subfamily"].isin(major_fams) & pairs_df["domain_contact_jaccard"].notna()].copy()

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.4), sharey=True, sharex=True)
    fig.patch.set_facecolor("white")
    c_agree = to_hex(MAGMA(0.24))
    c_div = to_hex(MAGMA(0.74))

    for ax, fam in zip(axes, major_fams):
        g = sub_p[sub_p["toxin_subfamily"] == fam]
        g_same = g[g["same_binding_site"]]
        g_diff = g[~g["same_binding_site"]]
        ax.scatter(g_diff["seq_identity_pct"], g_diff["domain_contact_jaccard"],
                   s=26, alpha=0.55, color=c_div, edgecolors="white", linewidth=0.4, label="Different site")
        ax.scatter(g_same["seq_identity_pct"], g_same["domain_contact_jaccard"],
                   s=30, alpha=0.65, color=c_agree, edgecolors="white", linewidth=0.4, label="Same site")
        pct_same = 100.0 * len(g_same) / len(g) if len(g) else 0.0
        short_title = fam.replace("ICK: ", "")
        ax.set_title(f"{short_title}\n({pct_same:.0f}% same-site pairs, n={len(g)})",
                     fontsize=9.6, fontweight="bold", color=INK)
        ax.set_xlabel("Pairwise Seq. Identity (%)", fontsize=9.2, color=INK)
        ax.grid(alpha=0.22, linestyle=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Channel Domain Contact Overlap (Jaccard)", fontsize=9.8, fontweight="bold", color=INK)
    axes[0].set_ylim(-0.05, 1.08)
    axes[0].set_xlim(15, 102)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9.8)
    fig.suptitle(
        "Same ICK Fold, Opposite Outcomes: Homolog Sequence Identity vs. Structural Contact Overlap",
        fontsize=13.2, fontweight="bold", color=INK, y=1.02,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    fig.savefig(FIG_DIR / "F2_within_family_seqid_vs_site_agreement.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "F2_within_family_seqid_vs_site_agreement.pdf", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # =========================================================================
    # FIGURE F3: FlexPepDock Validation Stratified by Toxin Family & Binding Site
    # =========================================================================
    fpd_plot = conv[conv["med10_I_sc"].notna()].copy()
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    fig.patch.set_facecolor("white")

    markers = {
        "ICK: ω-Conotoxin (O1-superfamily)": "o",
        "ICK: Spider Gating-Modifier (VSD-like)": "s",
        "ICK: Spider ω-Toxin / Agatoxin / Tx3": "^",
        "ICK: Spider Other / Unclassified": "D",
        "ICK: Scorpion Calcin": "P",
        "Snake 3FTx (Calciseptine-like)": "*",
        "Sea Anemone APETx-like": "X",
        "Spider Type-III ω-Agatoxin": "v",
    }
    ax.axvspan(0, 2.0, ymin=0, ymax=1, color="#f4eff8", alpha=0.55, zorder=0)
    ax.axvline(2.0, color=INK, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(-40.0, color=INK, linestyle="--", linewidth=1.0, alpha=0.7)

    for (sf, bs), g in fpd_plot.groupby(["toxin_subfamily", "binding_site"]):
        ax.scatter(
            g["med10_rmsBB_if"], g["med10_I_sc"],
            s=95 if markers.get(sf, "o") == "*" else 56,
            marker=markers.get(sf, "o"),
            color=site_colors.get(bs, MUTED),
            edgecolors=INK, linewidth=0.6, alpha=0.88, zorder=3,
        )

    # Annotate key illustrative toxins (convergent / divergent highlights)
    highlights = ["T001", "T009", "T014", "T016", "T040", "T059", "T098", "T099", "T100", "T061", "T087"]
    for _, r in fpd_plot[fpd_plot["toxin_id"].isin(highlights)].drop_duplicates("toxin_id").iterrows():
        ax.annotate(
            f"{r['toxin_id']} ({r['channel']})",
            (r["med10_rmsBB_if"], r["med10_I_sc"]),
            xytext=(5, 4), textcoords="offset points",
            fontsize=7.6, fontweight="bold", color=INK,
        )

    ax.text(0.15, -76, "Strong Rosetta Funnel\n(I_sc ≤ −40, rmsBB ≤ 2.0 Å)",
            fontsize=9.2, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=INK, alpha=0.85))
    ax.set_xlabel("FlexPepDock Interface Backbone RMSD (med10 rmsBB_if, Å)", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_ylabel("FlexPepDock Interface Score (med10 I_sc, REU)", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_title("Rosetta FlexPepDock Validation by Toxin Family (Marker) & Binding Site (Color)",
                 fontsize=12.0, fontweight="bold", color=INK, pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22, linestyle=":")

    # Dual legends: color = binding site, marker = toxin family
    from matplotlib.lines import Line2D
    site_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=site_colors[s],
               markeredgecolor=INK, markersize=8, label=s)
        for s in site_order if s in set(fpd_plot["binding_site"])
    ]
    fam_handles = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="#6b7280",
               markeredgecolor=INK, markersize=8, label=sf.replace("ICK: ", "ICK · "))
        for sf, m in markers.items() if sf in set(fpd_plot["toxin_subfamily"])
    ]
    leg1 = ax.legend(handles=site_handles, title="Binding Site (Color)", loc="upper right",
                     frameon=True, facecolor="white", fontsize=8.2, title_fontsize=8.6)
    ax.add_artist(leg1)
    ax.legend(handles=fam_handles, title="Toxin Family (Shape)", loc="lower right",
              frameon=True, facecolor="white", fontsize=7.9, title_fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "F3_family_fold_flexpepdock_validation.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "F3_family_fold_flexpepdock_validation.pdf", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("=== FAMILY / FOLD AGREEMENT SUMMARY ===")
    print(summary_df[["toxin_subfamily", "n_unique_toxins_converged", "n_converged_complexes",
                      "dominant_binding_site", "agreement_pct", "site_entropy_bits",
                      "fpd_strong_funnel", "verdict"]].to_string(index=False))

    # =========================================================================
    # SPATIAL TOP-VIEW & SIDE-VIEW FIGURES (F4, F5, F6a, F6b)
    # Reuses exact Gaussian-contour OPM channel overlays from style_utils.py
    # =========================================================================
    import sys
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "v5_plotting"))
    from style_utils import (
        CHANNEL_ORDER,
        add_channel_overlay,
        add_membrane_band,
        add_vsd_labels,
        add_vsd_side_labels,
        apply_paper_style,
        display_channel,
        load_channel_overlays,
        style_channel_axis,
        view_limits,
    )
    from make_v5_figures import load_v5_tables

    apply_paper_style()
    tables = load_v5_tables(V5_OUT)
    conv_reps = tables["conv_reps"].copy()
    conv_reps["toxin_id"] = conv_reps["toxin_id"].astype(str).str.strip()
    conv_reps = conv_reps.merge(
        tu[["toxin_id", "fold_superfamily", "toxin_subfamily"]],
        on="toxin_id", how="inner",
    )

    # Distinct, colorblind-friendly magma-anchored family palette
    FAMILY_ORDER = [
        "ICK: ω-Conotoxin (O1-superfamily)",
        "ICK: Spider Gating-Modifier (VSD-like)",
        "ICK: Spider ω-Toxin / Agatoxin / Tx3",
        "ICK: Spider Other / Unclassified",
        "ICK: Scorpion Calcin",
        "ICK: Scorpion Other",
        "Snake 3FTx (Calciseptine-like)",
        "Sea Anemone APETx-like",
        "Spider Type-III ω-Agatoxin",
    ]
    FAMILY_COLORS = {
        "ICK: ω-Conotoxin (O1-superfamily)":       "#2c115f",  # deep magma indigo
        "ICK: Spider Gating-Modifier (VSD-like)":  "#b63679",  # magma magenta
        "ICK: Spider ω-Toxin / Agatoxin / Tx3":    "#e65d2f",  # warm vermilion
        "ICK: Spider Other / Unclassified":        "#f7b05b",  # golden amber
        "ICK: Scorpion Calcin":                    "#1d70b8",  # crisp cobalt
        "ICK: Scorpion Other":                     "#5aa9e6",  # sky blue
        "Snake 3FTx (Calciseptine-like)":          "#1b9e77",  # emerald teal
        "Sea Anemone APETx-like":                  "#7570b3",  # slate violet
        "Spider Type-III ω-Agatoxin":              "#d95f02",  # burnt ochre
    }
    FAMILY_MARKERS = {
        "ICK: ω-Conotoxin (O1-superfamily)":       "o",
        "ICK: Spider Gating-Modifier (VSD-like)":  "s",
        "ICK: Spider ω-Toxin / Agatoxin / Tx3":    "^",
        "ICK: Spider Other / Unclassified":        "D",
        "ICK: Scorpion Calcin":                    "P",
        "ICK: Scorpion Other":                     "p",
        "Snake 3FTx (Calciseptine-like)":          "*",
        "Sea Anemone APETx-like":                  "X",
        "Spider Type-III ω-Agatoxin":              "v",
    }

    present_fams = [f for f in FAMILY_ORDER if f in set(conv_reps["toxin_subfamily"])]
    overlays = load_channel_overlays(sorted(set(conv_reps["channel"]) | {"Cav1.2"}))

    def draw_family_points(ax, df_sub, xcol, ycol, *, size=58, annotate=False):
        for fam in present_fams:
            g = df_sub[df_sub["toxin_subfamily"] == fam]
            if g.empty:
                continue
            mk = FAMILY_MARKERS.get(fam, "o")
            ax.scatter(
                g[xcol], g[ycol],
                s=size * (1.7 if mk == "*" else 1.0),
                marker=mk,
                color=FAMILY_COLORS.get(fam, "#555555"),
                edgecolors="white", linewidth=0.75, alpha=0.92, zorder=5,
            )
        if annotate and len(df_sub) > 0:
            # Lightweight non-crowded T### annotations (unique per toxin_id in panel)
            for _, r in df_sub.drop_duplicates(["toxin_id", "cluster_label"] if "cluster_label" in df_sub.columns else ["toxin_id"]).iterrows():
                ax.annotate(
                    str(r["toxin_id"]),
                    (r[xcol], r[ycol]),
                    xytext=(3.5, 3.0), textcoords="offset points",
                    fontsize=6.3, fontweight="bold", color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.68),
                )

    fam_legend_handles = [
        Line2D([0], [0], marker=FAMILY_MARKERS.get(f, "o"), color="w",
               markerfacecolor=FAMILY_COLORS.get(f, "#555555"), markeredgecolor="white",
               markersize=8.5 if FAMILY_MARKERS.get(f) != "*" else 11.5,
               label=f.replace("ICK: ", "ICK · "))
        for f in present_fams
    ]

    # -------------------------------------------------------------------------
    # F4: ALL Converged Poses Overlaid Together (Top View + Side View) by Family
    # -------------------------------------------------------------------------
    top_ov = overlays["Cav1.2"]["top"]
    side_ov = overlays["Cav1.2"]["side"]
    txlim, tylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_y_A"].tolist(), top_ov, "top")
    sxlim, sylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_z_A"].tolist(), side_ov, "side")
    tr = max(abs(txlim[0]), abs(txlim[1]))
    sr = max(abs(sxlim[0]), abs(sxlim[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.8), gridspec_kw={"width_ratios": [1, 1]})
    add_channel_overlay(axes[0], top_ov, tr)
    add_vsd_labels(axes[0], top_ov, axis_radius=tr, fontsize=7.6)
    draw_family_points(axes[0], conv_reps, "medoid_opm_x_A", "medoid_opm_y_A", size=64, annotate=False)
    style_channel_axis(axes[0], "Top View (Extracellular)", "Top View x (Å)", "Top View y (Å)", txlim, tylim)

    add_channel_overlay(axes[1], side_ov, sr)
    add_vsd_side_labels(axes[1], side_ov, fontsize=7.6)
    add_membrane_band(axes[1], show_text=True)
    draw_family_points(axes[1], conv_reps, "medoid_opm_x_A", "medoid_opm_z_A", size=64, annotate=False)
    style_channel_axis(axes[1], "Side View (Membrane Plane)", "Side View x (Å)", "Membrane normal z (Å)", sxlim, sylim)

    fig.suptitle(
        f"All Channels Overlaid | Converged Poses ({len(conv_reps)} poses, {conv_reps['complex_id'].nunique()} complexes) | Colored by Toxin Family / Fold",
        fontsize=13.4, fontweight="bold", color=INK, y=0.985,
    )
    fig.legend(handles=fam_legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(FIG_DIR / "F4_all_converged_by_family_top_side.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "F4_all_converged_by_family_top_side.pdf", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # F5: By Toxin Family — Side-by-side Top View + Side View for Each Family
    # -------------------------------------------------------------------------
    family_panels = [
        ("ICK: ω-Conotoxin (O1-superfamily)",       ["ICK: ω-Conotoxin (O1-superfamily)"]),
        ("ICK: Spider Gating-Modifier (VSD-like)",  ["ICK: Spider Gating-Modifier (VSD-like)"]),
        ("ICK: Spider ω-Toxin / Agatoxin / Tx3",    ["ICK: Spider ω-Toxin / Agatoxin / Tx3"]),
        ("ICK: Spider Other / Unclassified",        ["ICK: Spider Other / Unclassified"]),
        ("ICK: Scorpion Calcin & Other Scorpion",   ["ICK: Scorpion Calcin", "ICK: Scorpion Other"]),
        ("Non-ICK Scaffolds (3FTx, APETx, Type-III)", ["Snake 3FTx (Calciseptine-like)", "Sea Anemone APETx-like", "Spider Type-III ω-Agatoxin"]),
    ]
    fig, axes = plt.subplots(len(family_panels), 2, figsize=(13.2, 4.25 * len(family_panels)), gridspec_kw={"wspace": 0.24, "hspace": 0.34})
    for row_i, (panel_title, fams_in_row) in enumerate(family_panels):
        sub = conv_reps[conv_reps["toxin_subfamily"].isin(fams_in_row)]
        ax_t, ax_s = axes[row_i, 0], axes[row_i, 1]
        n_tox = sub["toxin_id"].nunique()
        n_cplx = sub["complex_id"].nunique()

        add_channel_overlay(ax_t, top_ov, tr)
        add_vsd_labels(ax_t, top_ov, axis_radius=tr, fontsize=6.6)
        draw_family_points(ax_t, sub, "medoid_opm_x_A", "medoid_opm_y_A", size=58, annotate=True)
        style_channel_axis(ax_t, f"{panel_title}\nTop View ({n_tox} toxins, {n_cplx} cplx)", "Top View x (Å)", "Top View y (Å)", txlim, tylim)
        ax_t.title.set_fontsize(10.0)

        add_channel_overlay(ax_s, side_ov, sr)
        add_vsd_side_labels(ax_s, side_ov, fontsize=6.6)
        add_membrane_band(ax_s, show_text=(row_i == 0))
        draw_family_points(ax_s, sub, "medoid_opm_x_A", "medoid_opm_z_A", size=58, annotate=True)
        style_channel_axis(ax_s, f"{panel_title}\nSide View ({len(sub)} poses)", "Side View x (Å)", "Membrane normal z (Å)", sxlim, sylim)
        ax_s.title.set_fontsize(10.0)

    fig.suptitle(
        "Spatial Binding-Site Distribution by Toxin Family / Fold (Top View & Side View)",
        fontsize=14.5, fontweight="bold", color=INK, y=0.996,
    )
    fig.legend(handles=fam_legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.002))
    fig.tight_layout(rect=(0, 0.032, 1, 0.985))
    fig.savefig(FIG_DIR / "F5_by_toxin_family_top_side.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / "F5_by_toxin_family_top_side.pdf", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # F6a & F6b: By Channel (3x3 Grid, Top View & Side View) Colored by Family
    # -------------------------------------------------------------------------
    chans = [c for c in CHANNEL_ORDER if c in set(conv_reps["channel"])]
    for view, tag, fname in [
        ("top",  "Top View",  "F6a_by_channel_colored_by_family_top"),
        ("side", "Side View", "F6b_by_channel_colored_by_family_side"),
    ]:
        ncols = 3
        nrows = max(1, int(np.ceil(len(chans) / ncols)))
        fig, axes = plt.subplots(nrows, ncols, figsize=(14.4, 4.75 * nrows), squeeze=False)
        ycol = "medoid_opm_y_A" if view == "top" else "medoid_opm_z_A"
        ylabel = "Top View y (Å)" if view == "top" else "Membrane normal z (Å)"
        xlabel = "Top View x (Å)" if view == "top" else "Side View x (Å)"
        for idx, ch in enumerate(chans):
            ax = axes[idx // ncols][idx % ncols]
            sub = conv_reps[conv_reps["channel"] == ch]
            ov = overlays[ch][view]
            xl, yl = view_limits(sub["medoid_opm_x_A"].tolist(), sub[ycol].tolist(), ov, view)
            rad = max(abs(xl[0]), abs(xl[1]))
            add_channel_overlay(ax, ov, rad)
            if view == "top":
                add_vsd_labels(ax, ov, axis_radius=rad, fontsize=6.5)
            else:
                add_vsd_side_labels(ax, ov, fontsize=6.5)
                add_membrane_band(ax, show_text=False)
            draw_family_points(ax, sub, "medoid_opm_x_A", ycol, size=54, annotate=True)
            nf = sub['toxin_subfamily'].nunique()
            flbl = "family" if nf == 1 else "families"
            style_channel_axis(
                ax,
                f"{display_channel(ch)} | {sub['complex_id'].nunique()} cplx ({nf} {flbl})",
                xlabel, ylabel, xl, yl,
            )
        for idx in range(len(chans), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")

        fig.suptitle(
            f"Converged Poses by Channel | {tag} | Colored by Toxin Family / Fold",
            fontsize=14.5, fontweight="bold", color=INK, y=0.992,
        )
        fig.legend(handles=fam_legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.002))
        fig.tight_layout(rect=(0, 0.065, 1, 0.968))
        fig.savefig(FIG_DIR / f"{fname}.png", dpi=220, bbox_inches="tight", facecolor="white")
        fig.savefig(FIG_DIR / f"{fname}.pdf", dpi=220, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    print(f"\nWrote CSVs to: {OUT_DIR}")
    print(f"Wrote figures (F1-F6b) to: {FIG_DIR}")


if __name__ == "__main__":
    main()
