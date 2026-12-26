#!/usr/bin/env python3
"""Live-plotting functions for Toxin Family & Structural Fold Agreement Analysis (v5).

Imported directly by notebooks/10_toxin_family_and_fold_agreement.ipynb (with
show=True, save=SAVE_FIGURES) so all 7 figures (F1, F2, F3, F4, F5, F6a, F6b)
are computed and rendered inline from the v5 CSVs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
V5_OUT = REPO_ROOT / "outputs" / "v5"
OUT_DIR = V5_OUT / "09_family_fold_analysis"
FIG_DIR = V5_OUT / "05_figures" / "family_fold"

MAGMA = plt.get_cmap("magma")
INK = to_hex(MAGMA(0.13))
MUTED = "#5d6876"

SITE_ORDER = [
    "Pore", "Pore-shoulder", "VSD-I", "VSD-II",
    "VSD-III", "VSD-IV", "α2δ-assisted / Cap", "Other / Mixed",
]
SITE_COLORS = {
    "Pore": to_hex(MAGMA(0.18)),
    "Pore-shoulder": to_hex(MAGMA(0.84)),
    "VSD-I": to_hex(MAGMA(0.36)),
    "VSD-II": to_hex(MAGMA(0.50)),
    "VSD-III": to_hex(MAGMA(0.62)),
    "VSD-IV": to_hex(MAGMA(0.73)),
    "α2δ-assisted / Cap": "#6b7280",
    "Other / Mixed": "#cbd5e1",
}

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
    "ICK: ω-Conotoxin (O1-superfamily)":       "#2c115f",
    "ICK: Spider Gating-Modifier (VSD-like)":  "#b63679",
    "ICK: Spider ω-Toxin / Agatoxin / Tx3":    "#e65d2f",
    "ICK: Spider Other / Unclassified":        "#f7b05b",
    "ICK: Scorpion Calcin":                    "#1d70b8",
    "ICK: Scorpion Other":                     "#5aa9e6",
    "Snake 3FTx (Calciseptine-like)":          "#1b9e77",
    "Sea Anemone APETx-like":                  "#7570b3",
    "Spider Type-III ω-Agatoxin":              "#d95f02",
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


def _finalize(fig, stem: str, *, save: bool, show: bool, dpi: int = 220):
    if save:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG_DIR / f"{stem}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=dpi, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def load_family_spatial_data(assign_df: pd.DataFrame):
    """Load converged representatives merged with family/fold assignments + OPM channel overlays."""
    plot_dir = str(REPO_ROOT / "scripts" / "v5_plotting")
    if plot_dir not in sys.path:
        sys.path.insert(0, plot_dir)
    from style_utils import apply_paper_style, load_channel_overlays
    from make_v5_figures import load_v5_tables

    apply_paper_style()
    tables = load_v5_tables(V5_OUT)
    conv_reps = tables["conv_reps"].copy()
    conv_reps["toxin_id"] = conv_reps["toxin_id"].astype(str).str.strip()
    a = assign_df.copy()
    a["toxin_id"] = a["toxin_id"].astype(str).str.strip()
    conv_reps = conv_reps.merge(
        a[["toxin_id", "fold_superfamily", "toxin_subfamily"]],
        on="toxin_id", how="inner",
    )
    overlays = load_channel_overlays(sorted(set(conv_reps["channel"]) | {"Cav1.2"}))
    return conv_reps, overlays


def _draw_family_points(ax, df_sub, xcol, ycol, present_fams, *, size=58, annotate=False):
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
        dedup_cols = ["toxin_id", "cluster_label"] if "cluster_label" in df_sub.columns else ["toxin_id"]
        for _, r in df_sub.drop_duplicates(dedup_cols).iterrows():
            ax.annotate(
                str(r["toxin_id"]),
                (r[xcol], r[ycol]),
                xytext=(3.5, 3.0), textcoords="offset points",
                fontsize=6.3, fontweight="bold", color=INK, zorder=6,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.68),
            )


def _fam_legend_handles(present_fams):
    return [
        Line2D(
            [0], [0], marker=FAMILY_MARKERS.get(f, "o"), color="w",
            markerfacecolor=FAMILY_COLORS.get(f, "#555555"), markeredgecolor="white",
            markersize=8.5 if FAMILY_MARKERS.get(f) != "*" else 11.5,
            label=f.replace("ICK: ", "ICK · "),
        )
        for f in present_fams
    ]


def plot_f1_family_binding_site_matrix(summary_df: pd.DataFrame, *, save: bool = False, show: bool = True):
    """F1: Stacked binding-site composition + agreement % by toxin family/fold."""
    plot_df = summary_df.iloc[::-1].reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.85, 1.0], "wspace": 0.14}
    )
    fig.patch.set_facecolor("white")

    y = np.arange(len(plot_df))
    left = np.zeros(len(plot_df))
    for s in SITE_ORDER:
        col = f"n_{s}"
        if col not in plot_df.columns:
            continue
        vals = plot_df[col].values
        pct = 100.0 * vals / plot_df["n_converged_complexes"].values
        ax1.barh(y, pct, left=left, height=0.66, color=SITE_COLORS[s], edgecolor="white", linewidth=0.8, label=s)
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

    v_handles = [Patch(facecolor=c, label=k) for k, c in verdict_colors.items()]
    ax2.legend(handles=v_handles, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=1, frameon=False, fontsize=8.5)

    fig.suptitle(
        "Toxin Family & Fold Binding-Mode Agreement vs. Divergence Across CaV Channels",
        fontsize=14.2, fontweight="bold", color=INK, y=0.99,
    )
    fig.subplots_adjust(bottom=0.22, top=0.88, left=0.23, right=0.97)
    return _finalize(fig, "F1_family_fold_binding_site_matrix", save=save, show=show, dpi=240)


def plot_f2_seqid_vs_site_agreement(pairs_df: pd.DataFrame, *, save: bool = False, show: bool = True):
    """F2: Within-family sequence identity vs channel-domain contact overlap (Jaccard)."""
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
    return _finalize(fig, "F2_within_family_seqid_vs_site_agreement", save=save, show=show, dpi=240)


def plot_f3_flexpepdock_by_family(modes_df: pd.DataFrame, *, save: bool = False, show: bool = True):
    """F3: Rosetta FlexPepDock validation stratified by toxin family (shape) & binding site (color)."""
    fpd_plot = modes_df[modes_df["med10_I_sc"].notna()].copy()
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    fig.patch.set_facecolor("white")

    ax.axvspan(0, 2.0, ymin=0, ymax=1, color="#f4eff8", alpha=0.55, zorder=0)
    ax.axvline(2.0, color=INK, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(-40.0, color=INK, linestyle="--", linewidth=1.0, alpha=0.7)

    for (sf, bs), g in fpd_plot.groupby(["toxin_subfamily", "binding_site"]):
        ax.scatter(
            g["med10_rmsBB_if"], g["med10_I_sc"],
            s=95 if FAMILY_MARKERS.get(sf, "o") == "*" else 56,
            marker=FAMILY_MARKERS.get(sf, "o"),
            color=SITE_COLORS.get(bs, MUTED),
            edgecolors=INK, linewidth=0.6, alpha=0.88, zorder=3,
        )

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

    site_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SITE_COLORS[s],
               markeredgecolor=INK, markersize=8, label=s)
        for s in SITE_ORDER if s in set(fpd_plot["binding_site"])
    ]
    fam_handles = [
        Line2D([0], [0], marker=m, color="w", markerfacecolor="#6b7280",
               markeredgecolor=INK, markersize=8, label=sf.replace("ICK: ", "ICK · "))
        for sf, m in FAMILY_MARKERS.items() if sf in set(fpd_plot["toxin_subfamily"])
    ]
    leg1 = ax.legend(handles=site_handles, title="Binding Site (Color)", loc="upper right",
                     frameon=True, facecolor="white", fontsize=8.2, title_fontsize=8.6)
    ax.add_artist(leg1)
    ax.legend(handles=fam_handles, title="Toxin Family (Shape)", loc="lower right",
              frameon=True, facecolor="white", fontsize=7.9, title_fontsize=8.5)

    fig.tight_layout()
    return _finalize(fig, "F3_family_fold_flexpepdock_validation", save=save, show=show, dpi=240)


def plot_f4_all_converged_by_family(conv_reps: pd.DataFrame, overlays: dict, *, save: bool = False, show: bool = True):
    """F4: All converged poses overlaid together (Top View + Side View) colored by family/fold."""
    from style_utils import (
        add_channel_overlay, add_membrane_band, add_vsd_labels,
        add_vsd_side_labels, style_channel_axis, view_limits,
    )
    present_fams = [f for f in FAMILY_ORDER if f in set(conv_reps["toxin_subfamily"])]
    top_ov, side_ov = overlays["Cav1.2"]["top"], overlays["Cav1.2"]["side"]
    txlim, tylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_y_A"].tolist(), top_ov, "top")
    sxlim, sylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_z_A"].tolist(), side_ov, "side")
    tr, sr = max(abs(txlim[0]), abs(txlim[1])), max(abs(sxlim[0]), abs(sxlim[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.8), gridspec_kw={"width_ratios": [1, 1]})
    add_channel_overlay(axes[0], top_ov, tr)
    add_vsd_labels(axes[0], top_ov, axis_radius=tr, fontsize=7.6)
    _draw_family_points(axes[0], conv_reps, "medoid_opm_x_A", "medoid_opm_y_A", present_fams, size=64, annotate=False)
    style_channel_axis(axes[0], "Top View (Extracellular)", "Top View x (Å)", "Top View y (Å)", txlim, tylim)

    add_channel_overlay(axes[1], side_ov, sr)
    add_vsd_side_labels(axes[1], side_ov, fontsize=7.6)
    add_membrane_band(axes[1], show_text=True)
    _draw_family_points(axes[1], conv_reps, "medoid_opm_x_A", "medoid_opm_z_A", present_fams, size=64, annotate=False)
    style_channel_axis(axes[1], "Side View (Membrane Plane)", "Side View x (Å)", "Membrane normal z (Å)", sxlim, sylim)

    fig.suptitle(
        f"All Channels Overlaid | Converged Poses ({len(conv_reps)} poses, {conv_reps['complex_id'].nunique()} complexes) | Colored by Toxin Family / Fold",
        fontsize=13.4, fontweight="bold", color=INK, y=0.985,
    )
    fig.legend(handles=_fam_legend_handles(present_fams), loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    return _finalize(fig, "F4_all_converged_by_family_top_side", save=save, show=show, dpi=240)


def plot_f5_by_toxin_family(conv_reps: pd.DataFrame, overlays: dict, *, save: bool = False, show: bool = True):
    """F5: Side-by-side Top View + Side View for each major toxin family/fold."""
    from style_utils import (
        add_channel_overlay, add_membrane_band, add_vsd_labels,
        add_vsd_side_labels, style_channel_axis, view_limits,
    )
    present_fams = [f for f in FAMILY_ORDER if f in set(conv_reps["toxin_subfamily"])]
    top_ov, side_ov = overlays["Cav1.2"]["top"], overlays["Cav1.2"]["side"]
    txlim, tylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_y_A"].tolist(), top_ov, "top")
    sxlim, sylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_z_A"].tolist(), side_ov, "side")
    tr, sr = max(abs(txlim[0]), abs(txlim[1])), max(abs(sxlim[0]), abs(sxlim[1]))

    family_panels = [
        ("ICK: ω-Conotoxin (O1-superfamily)", ["ICK: ω-Conotoxin (O1-superfamily)"]),
        ("ICK: Spider Gating-Modifier (VSD-like)", ["ICK: Spider Gating-Modifier (VSD-like)"]),
        ("ICK: Spider ω-Toxin / Agatoxin / Tx3", ["ICK: Spider ω-Toxin / Agatoxin / Tx3"]),
        ("ICK: Spider Other / Unclassified", ["ICK: Spider Other / Unclassified"]),
        ("ICK: Scorpion Calcin & Other Scorpion", ["ICK: Scorpion Calcin", "ICK: Scorpion Other"]),
        ("Non-ICK Scaffolds (3FTx, APETx, Type-III)", ["Snake 3FTx (Calciseptine-like)", "Sea Anemone APETx-like", "Spider Type-III ω-Agatoxin"]),
    ]
    fig, axes = plt.subplots(len(family_panels), 2, figsize=(13.2, 4.25 * len(family_panels)), gridspec_kw={"wspace": 0.24, "hspace": 0.34})
    for row_i, (panel_title, fams_in_row) in enumerate(family_panels):
        sub = conv_reps[conv_reps["toxin_subfamily"].isin(fams_in_row)]
        ax_t, ax_s = axes[row_i, 0], axes[row_i, 1]
        n_tox, n_cplx = sub["toxin_id"].nunique(), sub["complex_id"].nunique()

        add_channel_overlay(ax_t, top_ov, tr)
        add_vsd_labels(ax_t, top_ov, axis_radius=tr, fontsize=6.6)
        _draw_family_points(ax_t, sub, "medoid_opm_x_A", "medoid_opm_y_A", present_fams, size=58, annotate=True)
        style_channel_axis(ax_t, f"{panel_title}\nTop View ({n_tox} toxins, {n_cplx} cplx)", "Top View x (Å)", "Top View y (Å)", txlim, tylim)
        ax_t.title.set_fontsize(10.0)

        add_channel_overlay(ax_s, side_ov, sr)
        add_vsd_side_labels(ax_s, side_ov, fontsize=6.6)
        add_membrane_band(ax_s, show_text=(row_i == 0))
        _draw_family_points(ax_s, sub, "medoid_opm_x_A", "medoid_opm_z_A", present_fams, size=58, annotate=True)
        style_channel_axis(ax_s, f"{panel_title}\nSide View ({len(sub)} poses)", "Side View x (Å)", "Membrane normal z (Å)", sxlim, sylim)
        ax_s.title.set_fontsize(10.0)

    fig.suptitle(
        "Spatial Binding-Site Distribution by Toxin Family / Fold (Top View & Side View)",
        fontsize=14.5, fontweight="bold", color=INK, y=0.996,
    )
    fig.legend(handles=_fam_legend_handles(present_fams), loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.002))
    fig.tight_layout(rect=(0, 0.032, 1, 0.985))
    return _finalize(fig, "F5_by_toxin_family_top_side", save=save, show=show, dpi=220)


def plot_f6_by_channel_by_family(conv_reps: pd.DataFrame, overlays: dict, *, view: str = "top", save: bool = False, show: bool = True):
    """F6a/F6b: Per-channel grid (Top View or Side View) colored by toxin family/fold."""
    from style_utils import (
        CHANNEL_ORDER, add_channel_overlay, add_membrane_band,
        add_vsd_labels, add_vsd_side_labels, display_channel,
        style_channel_axis, view_limits,
    )
    present_fams = [f for f in FAMILY_ORDER if f in set(conv_reps["toxin_subfamily"])]
    chans = [c for c in CHANNEL_ORDER if c in set(conv_reps["channel"])]
    tag = "Top View" if view == "top" else "Side View"
    fname = "F6a_by_channel_colored_by_family_top" if view == "top" else "F6b_by_channel_colored_by_family_side"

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
        _draw_family_points(ax, sub, "medoid_opm_x_A", ycol, present_fams, size=54, annotate=True)
        nf = sub["toxin_subfamily"].nunique()
        flbl = "family" if nf == 1 else "families"
        style_channel_axis(ax, f"{display_channel(ch)} | {sub['complex_id'].nunique()} cplx ({nf} {flbl})", xlabel, ylabel, xl, yl)
    for idx in range(len(chans), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(
        f"Converged Poses by Channel | {tag} | Colored by Toxin Family / Fold",
        fontsize=14.5, fontweight="bold", color=INK, y=0.992,
    )
    fig.legend(handles=_fam_legend_handles(present_fams), loc="lower center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.002))
    fig.tight_layout(rect=(0, 0.065, 1, 0.968))
    return _finalize(fig, fname, save=save, show=show, dpi=220)
