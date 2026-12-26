#!/usr/bin/env python3
"""Publication-ready figures for Stage 4: Cross-Channel Pose Comparison &
Structure-Based Channel Selectivity Assessment.

Generates 4 crisp figures in outputs/v5/05_figures/selectivity/:
  01_cross_channel_pose_summary.png
  02_case_studies_T106_T095_T091.png
  03_selectivity_compatibility_heatmap.png
  04_T106_T095_contact_alignment_panels.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex

from style_utils import (
    COMMON_TOP_RADIUS_A,
    MAGMA,
    REMOVED_COLOR,
    REPO_ROOT,
    add_channel_overlay,
    add_membrane_band,
    add_vsd_labels,
    add_vsd_side_labels,
    apply_paper_style,
    display_channel,
    load_channel_overlays,
    style_channel_axis,
)

HUMAN_CAV_ORDER = [
    "Cav1.1", "Cav1.2", "Cav1.3", "Cav1.4",
    "Cav2.1", "Cav2.2", "Cav2.3",
    "Cav3.1", "Cav3.2", "Cav3.3",
]

CALL_ORDER = [
    "BOTH_CONVERGED_SAME_POSE",
    "BOTH_CONVERGED_SAME_REGION_SHIFTED",
    "BOTH_CONVERGED_SITE_SWITCH_FLAG",
    "CONVERGED_VS_UNCONVERGED_SEED_MATCH",
    "CONVERGED_VS_UNCONVERGED_DIVERGENT",
    "CONVERGED_VS_ALL_FILTERED",
    "BOTH_UNCONVERGED_SEED_OVERLAP",
    "BOTH_UNCONVERGED_OR_FILTERED",
]

CALL_LABELS = {
    "BOTH_CONVERGED_SAME_POSE": "Both converged: Same pose",
    "BOTH_CONVERGED_SAME_REGION_SHIFTED": "Both converged: Same region (shifted)",
    "BOTH_CONVERGED_SITE_SWITCH_FLAG": "Both converged: SITE SWITCH flag",
    "CONVERGED_VS_UNCONVERGED_SEED_MATCH": "Converged vs unconv: Seed match (≤10 Å)",
    "CONVERGED_VS_UNCONVERGED_DIVERGENT": "Converged vs unconv: Divergent",
    "CONVERGED_VS_ALL_FILTERED": "Converged vs all filtered (0 retained)",
    "BOTH_UNCONVERGED_SEED_OVERLAP": "Both unconv: Seed overlap (≤10 Å)",
    "BOTH_UNCONVERGED_OR_FILTERED": "Both unconv / filtered (divergent)",
}

CALL_COLORS = {
    "BOTH_CONVERGED_SAME_POSE": to_hex(MAGMA(0.24)),
    "BOTH_CONVERGED_SAME_REGION_SHIFTED": to_hex(MAGMA(0.38)),
    "BOTH_CONVERGED_SITE_SWITCH_FLAG": "#c93b2b",
    "CONVERGED_VS_UNCONVERGED_SEED_MATCH": to_hex(MAGMA(0.55)),
    "CONVERGED_VS_UNCONVERGED_DIVERGENT": to_hex(MAGMA(0.70)),
    "CONVERGED_VS_ALL_FILTERED": to_hex(MAGMA(0.82)),
    "BOTH_UNCONVERGED_SEED_OVERLAP": "#b5a6b8",
    "BOTH_UNCONVERGED_OR_FILTERED": REMOVED_COLOR,
}

CHANNEL_COLORS = {
    "Cav1.1": "#1b4332",
    "Cav1.2": to_hex(MAGMA(0.18)),
    "Cav1.3": to_hex(MAGMA(0.35)),
    "Cav1.4": "#52796f",
    "Cav2.1": "#277da1",
    "Cav2.2": to_hex(MAGMA(0.52)),
    "Cav2.3": "#e76f51",
    "Cav3.1": to_hex(MAGMA(0.68)),
    "Cav3.2": "#e9c46a",
    "Cav3.3": "#2a9d8f",
}

MATCH_COLORS = {
    "exact": "#2b2d6e",            # deep magma indigo
    "conservative": "#8f4b86",     # magma plum
    "non_conservative": "#f2c6a0", # warm pale peach
    "charge_flip": "#d63b2f",      # strong red alert
    "gap_indel": "#d9d9d9",        # neutral gray
}

MATCH_TEXT_COLORS = {
    "exact": "white",
    "conservative": "white",
    "non_conservative": "#222222",
    "charge_flip": "white",
    "gap_indel": "#555555",
}


def _finish_sel(fig: plt.Figure, out_path: Path | None, show: bool, dpi: int = 220) -> plt.Figure | None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
        return fig
    plt.close(fig)
    return None


def _plot_01_cross_channel_summary(pairs: pd.DataFrame, out_path: Path | None = None, show: bool = False) -> plt.Figure | None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: horizontal bar chart of cross-channel outcomes
    counts = pairs["cross_channel_call"].value_counts()
    present = [c for c in CALL_ORDER if counts.get(c, 0) > 0]
    y = np.arange(len(present))
    vals = [int(counts[c]) for c in present]
    cols = [CALL_COLORS[c] for c in present]
    bars = ax1.barh(y, vals, color=cols, edgecolor="#333333", linewidth=0.65, height=0.68)
    ax1.set_yticks(y)
    ax1.set_yticklabels([CALL_LABELS[c] for c in present], fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Toxin × channel pair count")
    ax1.set_title("Cross-channel pose concordance (82 pairs across 32 toxins)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", color="#e0e0e0", linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    xmax = max(vals) * 1.18
    ax1.set_xlim(0, xmax)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.6, b.get_y() + b.get_height() / 2, str(v), va="center", ha="left", fontsize=9.5, fontweight="bold", color="#222222")

    # Right: Scatter of COM separation vs Homologous Epitope Jaccard for all pairs with both reps
    sub = pairs.dropna(subset=["rep_dcom_A", "homologous_epitope_jaccard"]).copy()
    for call in [
        "BOTH_UNCONVERGED_OR_FILTERED",
        "BOTH_UNCONVERGED_SEED_OVERLAP",
        "CONVERGED_VS_UNCONVERGED_DIVERGENT",
        "CONVERGED_VS_UNCONVERGED_SEED_MATCH",
        "BOTH_CONVERGED_SAME_POSE",
        "BOTH_CONVERGED_SITE_SWITCH_FLAG",
    ]:
        g = sub[sub["cross_channel_call"] == call]
        if g.empty:
            continue
        is_bc = call.startswith("BOTH_CONVERGED")
        marker = "D" if call == "BOTH_CONVERGED_SITE_SWITCH_FLAG" else ("o" if is_bc else "s")
        size = 88 if is_bc else 36
        alpha = 0.95 if is_bc else 0.55
        z = 6 if is_bc else 3
        ax2.scatter(
            g["rep_dcom_A"], g["homologous_epitope_jaccard"],
            s=size, c=CALL_COLORS[call], marker=marker,
            edgecolors="#222222" if is_bc else "none", linewidths=0.8,
            alpha=alpha, zorder=z, label=CALL_LABELS[call] if is_bc else None,
        )

    ax2.axvline(10.0, color="#666666", lw=0.9, ls="--", zorder=2)
    ax2.text(11.2, 0.30, "10 Å same-pose\nthreshold", fontsize=8.2, color="#555555", va="center")

    # Clean non-overlapping callouts for all 8 BOTH_CONVERGED pairs
    bc = sub[sub["cross_channel_call"].str.startswith("BOTH_CONVERGED")].copy()
    offsets = {
        ("T086", "Cav3.1", "Cav3.2"): (9.0, 0.065),
        ("T017", "Cav2.1", "Cav2.2"): (11.5, 0.025),
        ("T016", "Cav2.1", "Cav2.2"): (11.5, 0.015),
        ("T022", "Cav2.1", "Cav2.2"): (11.5, -0.045),
        ("T106", "Cav3.1", "Cav3.3"): (11.5, -0.105),
        ("T091", "Cav2.2", "Cav3.1"): (-1.5, 0.165),
        ("T106", "Cav1.3", "Cav3.1"): (-14.5, 0.105),
        ("T106", "Cav1.3", "Cav3.3"): (-1.5, 0.055),
    }
    for _, r in bc.iterrows():
        key = (r["toxin_id"], r["channel_1"], r["channel_2"])
        dx, dy = offsets.get(key, (4.0, 0.04))
        lbl = f"{r['toxin_id']} ({r['channel_1'][3:]}/{r['channel_2'][3:]})"
        col = "#a82418" if "SITE_SWITCH" in r["cross_channel_call"] else "#222244"
        ax2.annotate(
            lbl,
            xy=(r["rep_dcom_A"], r["homologous_epitope_jaccard"]),
            xytext=(r["rep_dcom_A"] + dx, r["homologous_epitope_jaccard"] + dy),
            fontsize=8.2, fontweight="bold", color=col,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65},
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": col, "lw": 0.5, "alpha": 0.92},
            zorder=8,
        )

    ax2.set_xlabel("Common-frame toxin COM distance ΔCOM (Å)")
    ax2.set_ylabel("Homologous channel epitope Jaccard overlap")
    ax2.set_title("Representative pose divergence across channels", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlim(-2, 62)
    ax2.set_ylim(-0.05, 0.88)
    ax2.grid(True, color="#e0e0e0", linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white", edgecolor="#cccccc")

    fig.tight_layout()
    return _finish_sel(fig, out_path, show)


def _plot_02_case_studies(qc: pd.DataFrame, reps: pd.DataFrame, resolved: pd.DataFrame, out_path: Path | None = None, show: bool = False) -> plt.Figure | None:
    overlays = load_channel_overlays(["Cav3.1", "Cav2.2"])
    cases = [
        ("T106", "T106: Pn3a\nVSD-I vs Pore-shoulder site switch", "Cav3.1", ["Cav3.1", "Cav3.3", "Cav1.3", "Cav1.2"]),
        ("T095", "T095: Kurtoxin\nConverged Cav3.1 vs unconv / intracell", "Cav3.1", ["Cav3.1", "Cav3.3", "Cav1.2", "Cav3.2"]),
        ("T091", "T091: Cd1a\nCav2.2 VSD-IV vs Cav3.1 VSD-I attractor", "Cav2.2", ["Cav2.2", "Cav3.1", "Cav1.3"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 11.4))
    res_map = resolved.set_index("complex_id").to_dict("index")

    for col_idx, (tid, title, bg_ch, ch_order) in enumerate(cases):
        ax_top = axes[0, col_idx]
        ax_side = axes[1, col_idx]

        # Background channel silhouette (common membrane-aligned frame)
        ov = overlays[bg_ch]
        add_channel_overlay(ax_top, ov["top"], COMMON_TOP_RADIUS_A)
        add_vsd_labels(ax_top, ov["top"], axis_radius=COMMON_TOP_RADIUS_A, fontsize=7.5)
        add_channel_overlay(ax_side, ov["side"], COMMON_TOP_RADIUS_A)
        add_membrane_band(ax_side, show_text=(col_idx == 0))
        add_vsd_side_labels(ax_side, ov["side"], fontsize=7.5)

        qsub = qc[qc["toxin_id"] == tid]
        rsub = reps[(reps["toxin_id"] == tid) & (reps["cluster_rank"] == 1)]

        # Plot retained + filtered seeds and representative stars per channel
        legend_handles = []
        rep_pts_top = {}
        for ch in ch_order:
            g = qsub[qsub["channel"] == ch]
            if g.empty:
                continue
            color = CHANNEL_COLORS.get(ch, "#444444")
            ret = g[g["retained"] == 1]
            rem = g[g["retained"] == 0]

            if not rem.empty:
                ax_top.scatter(rem["opm_x_A"], rem["opm_y_A"], s=24, marker="x", color=REMOVED_COLOR, alpha=0.65, lw=1.0, zorder=4)
                ax_side.scatter(rem["opm_x_A"], rem["opm_z_A"], s=24, marker="x", color=REMOVED_COLOR, alpha=0.65, lw=1.0, zorder=4)
            if not ret.empty:
                ax_top.scatter(ret["opm_x_A"], ret["opm_y_A"], s=34, color=color, alpha=0.45, edgecolors="none", zorder=5)
                ax_side.scatter(ret["opm_x_A"], ret["opm_z_A"], s=34, color=color, alpha=0.45, edgecolors="none", zorder=5)

            rr = rsub[rsub["channel"] == ch]
            reg_lbl = ""
            conv_lbl = f"0/{len(g)} ret"
            if not rr.empty:
                r0 = rr.iloc[0]
                is_conv = r0["triage_outcome"] in {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"}
                reg_lbl = res_map.get(r0["complex_id"], {}).get("resolved_region", "")
                conv_lbl = f"CONV c={int(r0['cluster_size'])}/{len(ret)}" if is_conv else f"unconv {len(ret)}/{len(g)}"
                mk = "*" if is_conv else "D"
                sz = 240 if is_conv else 95
                ax_top.scatter(r0["medoid_opm_x_A"], r0["medoid_opm_y_A"], s=sz, marker=mk, color=color, edgecolors="#111111", linewidths=1.0, zorder=8)
                ax_side.scatter(r0["medoid_opm_x_A"], r0["medoid_opm_z_A"], s=sz, marker=mk, color=color, edgecolors="#111111", linewidths=1.0, zorder=8)
                rep_pts_top[ch] = (float(r0["medoid_opm_x_A"]), float(r0["medoid_opm_y_A"]), float(r0["medoid_opm_z_A"]))
            else:
                reg_lbl = "Intracellular" if g["opm_z_A"].median() < -15 else "Filtered"

            handle = plt.Line2D(
                [0], [0], marker=("*" if "CONV" in conv_lbl else ("D" if not rr.empty else "x")),
                color="w", markerfacecolor=(color if not rr.empty else REMOVED_COLOR),
                markeredgecolor="#222222", markersize=(10 if "CONV" in conv_lbl else 7),
                label=f"{ch} ({conv_lbl}; {reg_lbl})",
            )
            legend_handles.append(handle)

        # Draw dashed distance connector for key site-switch / divergence comparisons
        if tid == "T106" and "Cav1.3" in rep_pts_top and "Cav3.3" in rep_pts_top:
            p1, p2 = rep_pts_top["Cav1.3"], rep_pts_top["Cav3.3"]
            ax_top.plot([p1[0], p2[0]], [p1[1], p2[1]], ls="--", color="#c93b2b", lw=1.4, zorder=7)
            mx, my = (p1[0] + p2[0]) / 2 - 4, (p1[1] + p2[1]) / 2 - 4
            ax_top.text(mx, my, "44.8 Å\nswitch", fontsize=8.2, fontweight="bold", color="#a82418",
                        ha="center", va="center", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#c93b2b", "lw": 0.7})
        elif tid == "T095" and "Cav3.1" in rep_pts_top and "Cav3.3" in rep_pts_top:
            p1, p2 = rep_pts_top["Cav3.1"], rep_pts_top["Cav3.3"]
            ax_top.plot([p1[0], p2[0]], [p1[1], p2[1]], ls="--", color="#666666", lw=1.2, zorder=7)
            mx, my = (p1[0] + p2[0]) / 2 + 2, (p1[1] + p2[1]) / 2 - 6
            ax_top.text(mx, my, "46.7 Å", fontsize=8, fontweight="bold", color="#444444",
                        ha="center", va="center", bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#888888", "lw": 0.6})
        elif tid == "T091" and "Cav2.2" in rep_pts_top and "Cav3.1" in rep_pts_top:
            p1, p2 = rep_pts_top["Cav2.2"], rep_pts_top["Cav3.1"]
            ax_top.plot([p1[0], p2[0]], [p1[1], p2[1]], ls="--", color="#c93b2b", lw=1.4, zorder=7)
            mx, my = (p1[0] + p2[0]) / 2 + 6, (p1[1] + p2[1]) / 2 - 3
            ax_top.text(mx, my, "47.0 Å\nswitch", fontsize=8.2, fontweight="bold", color="#a82418",
                        ha="center", va="center", bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "#c93b2b", "lw": 0.7})

        style_channel_axis(ax_top, title, "x (Å)", "y (Å)", (-80, 80), (-80, 80))
        style_channel_axis(ax_side, f"{tid} — side view (membrane ±15 Å)", "x (Å)", "z (Å)", (-80, 80), (-80, 80))
        ax_side.legend(
            handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.15),
            ncol=1, fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#cccccc",
        )

    fig.suptitle("Cross-Channel Pose Overlays — Key Case Studies (★ converged medoid, ◆ unconverged top cluster, × filtered seed)",
                 fontsize=13, fontweight="bold", y=0.992)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.14, wspace=0.26, hspace=0.34)
    return _finish_sel(fig, out_path, show)


def _plot_03_selectivity_heatmap(smat: pd.DataFrame, ssum: pd.DataFrame, out_path: Path | None = None, show: bool = False) -> plt.Figure | None:
    # Sort poses cleanly by source channel order, then resolved_region, then toxin_id
    ch_rank = {c: i for i, c in enumerate(HUMAN_CAV_ORDER)}
    order_df = ssum.copy()
    order_df["ch_rank"] = order_df["source_channel"].map(lambda c: ch_rank.get(c, 99))
    order_df = order_df.sort_values(["ch_rank", "resolved_region", "toxin_id", "pose_id"]).reset_index(drop=True)
    pose_order = order_df["pose_id"].tolist()

    piv_score = smat.pivot(index="pose_id", columns="target_channel", values="contact_chemistry_score").reindex(index=pose_order, columns=HUMAN_CAV_ORDER)
    piv_call = smat.pivot(index="pose_id", columns="target_channel", values="selectivity_call").reindex(index=pose_order, columns=HUMAN_CAV_ORDER)
    piv_act = smat.pivot(index="pose_id", columns="target_channel", values="curated_activity_flag").reindex(index=pose_order, columns=HUMAN_CAV_ORDER)
    piv_a2d = smat.pivot(index="pose_id", columns="target_channel", values="a2d_steric_blocked").reindex(index=pose_order, columns=HUMAN_CAV_ORDER)

    n_rows = len(pose_order)
    fig, ax = plt.subplots(figsize=(11.8, max(12.5, n_rows * 0.28 + 2.4)))

    # Softened magma palette (light = low compatibility, dark/rich = high compatibility? Actually standard magma: dark=0, bright=1, or reversed magma_r so high=dark purple, low=cream!)
    cmap = LinearSegmentedColormap.from_list("magma_rev_clean", plt.get_cmap("magma_r")(np.linspace(0.05, 0.88, 256)))
    im = ax.imshow(piv_score.to_numpy(float), aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0)

    # Row labels: T### | CavX.Y | Region
    row_labels = []
    for _, r in order_df.iterrows():
        c_tag = " c2" if r["pose_id"].endswith("__c2") else ""
        row_labels.append(f"{r['toxin_id']}{c_tag}  ({r['source_channel']}, {r['resolved_region']})")

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=8.0)
    ax.set_xticks(np.arange(len(HUMAN_CAV_ORDER)))
    ax.set_xticklabels([display_channel(c) for c in HUMAN_CAV_ORDER], fontsize=9.8, fontweight="bold")
    ax.xaxis.tick_top()

    # Subfamily dividers (L-type | CaV2 | T-type)
    for xdiv in [3.5, 6.5]:
        ax.axvline(xdiv, color="white", lw=2.2, zorder=5)
        ax.axvline(xdiv, color="#333333", lw=0.8, zorder=6)

    # Horizontal dividers between source subfamilies
    src_fams = order_df["source_channel"].map(lambda c: c[:4]).tolist()
    for i in range(1, len(src_fams)):
        if src_fams[i] != src_fams[i - 1]:
            ax.axhline(i - 0.5, color="white", lw=2.2, zorder=5)
            ax.axhline(i - 0.5, color="#333333", lw=0.8, zorder=6)

    # Overlay markers: ★ reference, × alpha2delta blocked, ● curated active/reported, ○ curated inactive
    for i, pid in enumerate(pose_order):
        for j, ch in enumerate(HUMAN_CAV_ORDER):
            val = float(piv_score.loc[pid, ch])
            call = str(piv_call.loc[pid, ch])
            act = str(piv_act.loc[pid, ch]).lower()
            blk = int(piv_a2d.loc[pid, ch]) if pd.notna(piv_a2d.loc[pid, ch]) else 0
            txt_col = "white" if val >= 0.52 else "#1f1f1f"

            if call == "Reference pose":
                ax.text(j, i, "★", ha="center", va="center", fontsize=10, color="#ffe066", fontweight="bold", zorder=7)
            elif blk == 1:
                ax.text(j, i, "×", ha="center", va="center", fontsize=10.5, color="#ff6b6b" if val >= 0.45 else "#b82020", fontweight="bold", zorder=7)
            elif "inactive" in act:
                ax.text(j, i, "−", ha="center", va="center", fontsize=11, color="#00b4d8" if val >= 0.5 else "#0077b6", fontweight="bold", zorder=7)
            elif act not in {"not curated", "nan", ""}:
                ax.plot(j, i, marker="o", markersize=4.2, color="#2ec4b6", markeredgecolor="#111111", markeredgewidth=0.55, zorder=7)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Pose-transfer contact chemistry score (0 = divergent, 1 = identical)", fontsize=9.5)

    # Legend at bottom
    leg_items = [
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#e6b800", markeredgecolor="#333333", markersize=11, label="Reference converged pose"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ec4b6", markeredgecolor="#111111", markersize=6.5, label="Curated active / reported channel"),
        plt.Line2D([0], [0], marker="$−$", color="#0077b6", linestyle="None", markersize=9, label="Curated inactive negative control"),
        plt.Line2D([0], [0], marker="$×$", color="#b82020", linestyle="None", markersize=9, label="Sterically occluded by full-length α2δ"),
    ]
    ax.legend(handles=leg_items, loc="upper center", bbox_to_anchor=(0.48, -0.015), ncol=2, fontsize=8.8, frameon=True, facecolor="white", edgecolor="#cccccc")

    ax.set_title("Structure-Based Channel Selectivity Screen — All 57 Converged v5 Poses × 10 Human CaV Channels",
                 fontsize=12.5, fontweight="bold", pad=28)
    fig.tight_layout()
    return _finish_sel(fig, out_path, show)


def _plot_04_contact_alignment_panels(scon: pd.DataFrame, out_path: Path | None = None, show: bool = False) -> plt.Figure | None:
    panels = [
        ("T106__Cav3.3__c1", "T106 (Pn3a) on Cav3.3 — VSD-I pose\n(96% identical on Cav3.1 ctrl; loses 3 acidic anchors in Cav1.3)"),
        ("T106__Cav1.3__c1", "T106 (Pn3a) on Cav1.3 — Pore-shoulder pose\n(Conserved in Cav1.1–1.4; charge flips R910/R915→D/E in Cav3)"),
        ("T095__Cav3.1__c1", "T095 (Kurtoxin) on Cav3.1 — VSD-IV pose\n(Top 16 persistent contacts: 0.83 Cav3.2, 0.76 Cav3.3; divergent in HVA)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 7.2))
    for ax, (pid, title) in zip(axes, panels):
        sub = scon[scon["pose_id"] == pid].copy()
        # Sort by persistence desc then distance asc, cap at top 16 contacts for legibility
        sites = (
            sub.drop_duplicates("channel_resnum")
            .sort_values(["cluster_contact_freq", "distance_A"], ascending=[False, True])
            .head(16)
            .sort_values("channel_resnum")
        )
        res_order = sites["channel_resnum"].tolist()
        sub = sub[sub["channel_resnum"].isin(res_order)]

        piv_aa = sub.pivot(index="channel_resnum", columns="target_channel", values="target_aa").reindex(index=res_order, columns=HUMAN_CAV_ORDER)
        piv_mt = sub.pivot(index="channel_resnum", columns="target_channel", values="match_type").reindex(index=res_order, columns=HUMAN_CAV_ORDER)

        n_r = len(res_order)
        n_c = len(HUMAN_CAV_ORDER)
        ax.set_xlim(-0.5, n_c - 0.5)
        ax.set_ylim(-0.5, n_r - 0.5)
        ax.invert_yaxis()

        for i, rnum in enumerate(res_order):
            for j, ch in enumerate(HUMAN_CAV_ORDER):
                aa = str(piv_aa.loc[rnum, ch])
                mt = str(piv_mt.loc[rnum, ch])
                fc = MATCH_COLORS.get(mt, "#eeeeee")
                tc = MATCH_TEXT_COLORS.get(mt, "#222222")
                rect = mpatches.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor=fc, edgecolor="white", linewidth=0.8)
                ax.add_patch(rect)
                ax.text(j, i, aa, ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc)

        # Highlight reference channel column with gold outline
        src_ch = str(sub.iloc[0]["source_channel"])
        if src_ch in HUMAN_CAV_ORDER:
            jc = HUMAN_CAV_ORDER.index(src_ch)
            ax.add_patch(mpatches.Rectangle((jc - 0.49, -0.49), 0.98, n_r - 0.02, fill=False, edgecolor="#f4b400", linewidth=2.0, zorder=8))

        # Subfamily dividers
        for xdiv in [3.5, 6.5]:
            ax.axvline(xdiv, color="#222222", lw=1.3, zorder=6)

        row_lbls = []
        for _, sr in sites.iterrows():
            aa1 = sr["reference_aa"]
            dom = str(sr["domain_region"]).replace("Pore-", "P").replace("VSD-", "V")
            row_lbls.append(f"{aa1}{int(sr['channel_resnum'])} ({dom})")

        ax.set_yticks(np.arange(n_r))
        ax.set_yticklabels(row_lbls, fontsize=8.2)
        ax.set_xticks(np.arange(n_c))
        ax.set_xticklabels([c.replace("Cav", "") for c in HUMAN_CAV_ORDER], fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Human CaV α1 subtype (L-type | CaV2 | T-type)", fontsize=8.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=10)
        for sp in ax.spines.values():
            sp.set_visible(False)

    # Shared legend at bottom
    patches = [
        mpatches.Patch(facecolor=MATCH_COLORS["exact"], edgecolor="#333333", label="Exact identity (1.0)"),
        mpatches.Patch(facecolor=MATCH_COLORS["conservative"], edgecolor="#333333", label="Conservative class (0.6)"),
        mpatches.Patch(facecolor=MATCH_COLORS["non_conservative"], edgecolor="#333333", label="Non-conservative (0.0)"),
        mpatches.Patch(facecolor=MATCH_COLORS["charge_flip"], edgecolor="#333333", label="Charge flip +↔− (0.0)"),
        mpatches.Patch(facecolor=MATCH_COLORS["gap_indel"], edgecolor="#333333", label="Gap / indel (0.0)"),
        mpatches.Patch(facecolor="none", edgecolor="#f4b400", linewidth=2.0, label="Reference pose channel"),
    ]
    fig.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=6, fontsize=8.8, frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.suptitle("Contact-Site Sequence Conservation & Charge-Flip Determinants Across Human CaV1.1–CaV3.3",
                 fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.04, 1, 0.955])
    return _finish_sel(fig, out_path, show)


def _draw_toxin_overlay_on_axis(
    ax: plt.Axes,
    tid: str,
    qc: pd.DataFrame,
    reps: pd.DataFrame,
    res_map: dict,
    overlays: dict,
    view: str = "top",
    show_membrane_text: bool = False,
    vsd_fontsize: float = 7.0,
) -> list:
    """Draw all modeled channels for one toxin_id onto a single Top or Side axis."""
    qsub = qc[qc["toxin_id"] == tid]
    rsub = reps[(reps["toxin_id"] == tid) & (reps["cluster_rank"] == 1)]
    ch_present = [c for c in HUMAN_CAV_ORDER if c in set(qsub["channel"])]
    bg_ch = next((c for c in ch_present if c in overlays), "Cav2.2")
    ov = overlays[bg_ch]

    if view == "top":
        add_channel_overlay(ax, ov["top"], COMMON_TOP_RADIUS_A)
        add_vsd_labels(ax, ov["top"], axis_radius=COMMON_TOP_RADIUS_A, fontsize=vsd_fontsize)
    else:
        add_channel_overlay(ax, ov["side"], COMMON_TOP_RADIUS_A)
        add_membrane_band(ax, show_text=show_membrane_text)
        add_vsd_side_labels(ax, ov["side"], fontsize=vsd_fontsize)

    legend_handles = []
    for ch in ch_present:
        g = qsub[qsub["channel"] == ch]
        color = CHANNEL_COLORS.get(ch, "#444444")
        ret = g[g["retained"] == 1]
        rem = g[g["retained"] == 0]
        y_col = "opm_y_A" if view == "top" else "opm_z_A"
        ry_col = "medoid_opm_y_A" if view == "top" else "medoid_opm_z_A"

        if not rem.empty:
            ax.scatter(rem["opm_x_A"], rem[y_col], s=20, marker="x", color=REMOVED_COLOR, alpha=0.60, lw=0.9, zorder=4)
        if not ret.empty:
            ax.scatter(ret["opm_x_A"], ret[y_col], s=32, color=color, alpha=0.48, edgecolors="none", zorder=5)

        rr = rsub[rsub["channel"] == ch]
        if not rr.empty:
            # Prefer converged rep if multiple variants exist for same channel
            rr_s = rr.sort_values(by=["triage_outcome", "cluster_size"], ascending=[True, False])
            conv_rr = rr[rr["triage_outcome"].isin({"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"})]
            r0 = conv_rr.iloc[0] if not conv_rr.empty else rr_s.iloc[0]
            is_conv = r0["triage_outcome"] in {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"}
            reg_lbl = res_map.get(r0["complex_id"], {}).get("resolved_region", "")
            conv_lbl = f"CONV c={int(r0['cluster_size'])}/{len(ret)}" if is_conv else f"unconv {len(ret)}/{len(g)}"
            mk = "*" if is_conv else "D"
            sz = 210 if is_conv else 82
            ax.scatter(r0["medoid_opm_x_A"], r0[ry_col], s=sz, marker=mk, color=color, edgecolors="#111111", linewidths=0.9, zorder=8)
            handle = plt.Line2D(
                [0], [0], marker=mk, color="w", markerfacecolor=color, markeredgecolor="#111111",
                markersize=(9.5 if is_conv else 6.5), label=f"{ch} ({conv_lbl}; {reg_lbl})",
            )
        else:
            reg_lbl = "Intracell" if g["opm_z_A"].median() < -15 else "Filtered"
            handle = plt.Line2D(
                [0], [0], marker="x", color=REMOVED_COLOR, linestyle="None",
                markersize=6.5, label=f"{ch} (0/{len(g)} ret; {reg_lbl})",
            )
        legend_handles.append(handle)
    return legend_handles


def plot_single_toxin_across_channels(
    tid: str,
    qc: pd.DataFrame,
    reps: pd.DataFrame,
    resolved: pd.DataFrame,
    overlays: dict | None = None,
    out_path: Path | None = None,
    show: bool = False,
):
    """High-res Top + Side superimposed overlay of a single toxin across all its modeled channels."""
    apply_paper_style()
    if overlays is None:
        overlays = load_channel_overlays()
    res_map = resolved.set_index("complex_id").to_dict("index")
    qsub = qc[qc["toxin_id"] == tid]
    tname = str(qsub.iloc[0]["toxin_name"]) if not qsub.empty else tid

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(11.4, 5.8))
    handles = _draw_toxin_overlay_on_axis(ax_top, tid, qc, reps, res_map, overlays, view="top", vsd_fontsize=7.5)
    _draw_toxin_overlay_on_axis(ax_side, tid, qc, reps, res_map, overlays, view="side", show_membrane_text=True, vsd_fontsize=7.5)

    style_channel_axis(ax_top, f"{tid} — Top view (all modeled channels)", "x (Å)", "y (Å)", (-80, 80), (-80, 80))
    style_channel_axis(ax_side, f"{tid} — Side view (membrane ±15 Å)", "x (Å)", "z (Å)", (-80, 80), (-80, 80))

    fig.suptitle(f"{tid}: {tname} — Cross-Channel Pose Superposition (★ converged, ◆ unconv top cluster, × filtered)",
                 fontsize=11.5, fontweight="bold", y=0.98)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=min(2, max(1, len(handles))),
               fontsize=8.6, frameon=True, facecolor="white", edgecolor="#cccccc")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.19, wspace=0.25)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_multi_toxin_overlay_grid(
    tids: list[str],
    title: str,
    qc: pd.DataFrame,
    reps: pd.DataFrame,
    resolved: pd.DataFrame,
    overlays: dict | None = None,
    view: str = "top",
    ncols: int = 3,
    out_path: Path | None = None,
    show: bool = False,
):
    """Multi-panel grid comparing each multi-channel toxin across all its superimposed channels."""
    apply_paper_style()
    if overlays is None:
        overlays = load_channel_overlays()
    res_map = resolved.set_index("complex_id").to_dict("index")
    n = len(tids)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5.45 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx, tid in enumerate(tids):
        ax = axes_arr[idx]
        qsub = qc[qc["toxin_id"] == tid]
        short_name = str(qsub.iloc[0]["toxin_name"]).split("(")[0].strip()[:26] if not qsub.empty else tid
        handles = _draw_toxin_overlay_on_axis(
            ax, tid, qc, reps, res_map, overlays, view=view,
            show_membrane_text=(view == "side" and idx == 0), vsd_fontsize=6.5,
        )
        ylab = "y (Å)" if view == "top" else "z (Å)"
        style_channel_axis(ax, f"{tid}: {short_name}", "x (Å)", ylab, (-80, 80), (-80, 80))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1,
                  fontsize=7.3, frameon=True, facecolor="white", edgecolor="#cccccc")

    for idx in range(n, len(axes_arr)):
        axes_arr[idx].axis("off")

    fig.suptitle(title, fontsize=13.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.945 if nrows <= 2 else 0.965, bottom=0.08, wspace=0.26, hspace=0.52)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig



# Public notebook-friendly aliases
plot_cross_channel_summary = _plot_01_cross_channel_summary
plot_case_studies = _plot_02_case_studies
plot_selectivity_heatmap = _plot_03_selectivity_heatmap
plot_contact_alignment_panels = _plot_04_contact_alignment_panels

def generate_selectivity_figures(v5_out: Path | None = None, fig_dir: Path | None = None) -> list[Path]:
    apply_paper_style()
    v5_out = Path(v5_out).resolve() if v5_out else (REPO_ROOT / "outputs/v5")
    sel_dir = v5_out / "06_cross_channel_selectivity"
    out_dir = Path(fig_dir).resolve() if fig_dir else (v5_out / "05_figures/selectivity")
    out_dir.mkdir(parents=True, exist_ok=True)

    qc = pd.read_csv(v5_out / "01_qc_and_geometry/model_qc_and_opm.csv", low_memory=False)
    reps = pd.read_csv(v5_out / "04_representatives/representatives_manifest.csv", low_memory=False)
    resolved = pd.read_csv(sel_dir / "resolved_pose_regions.csv", low_memory=False)
    pairs = pd.read_csv(sel_dir / "cross_channel_pose_comparison.csv", low_memory=False)
    tox_sum = pd.read_csv(sel_dir / "cross_channel_toxin_summary.csv", low_memory=False)
    smat = pd.read_csv(sel_dir / "selectivity_assessment_matrix.csv", low_memory=False)
    ssum = pd.read_csv(sel_dir / "selectivity_pose_summary.csv", low_memory=False)
    scon = pd.read_csv(sel_dir / "selectivity_contact_alignment.csv", low_memory=False)
    overlays = load_channel_overlays()

    paths = [
        out_dir / "01_cross_channel_pose_summary.png",
        out_dir / "02_case_studies_T106_T095_T091.png",
        out_dir / "03_selectivity_compatibility_heatmap.png",
        out_dir / "04_T106_T095_contact_alignment_panels.png",
        out_dir / "05_groupA_both_converged_top.png",
        out_dir / "05_groupA_both_converged_side.png",
        out_dir / "06_groupB_one_converged_vs_unconv_top.png",
        out_dir / "06_groupB_one_converged_vs_unconv_side.png",
        out_dir / "07_groupC_all_unconverged_top.png",
        out_dir / "07_groupC_all_unconverged_side.png",
    ]
    _plot_01_cross_channel_summary(pairs, paths[0])
    _plot_02_case_studies(qc, reps, resolved, paths[1])
    _plot_03_selectivity_heatmap(smat, ssum, paths[2])
    _plot_04_contact_alignment_panels(scon, paths[3])

    grpA = sorted(tox_sum[tox_sum["n_channels_converged"] >= 2]["toxin_id"].tolist())
    grpB = sorted(tox_sum[tox_sum["n_channels_converged"] == 1]["toxin_id"].tolist())
    grpC = sorted(tox_sum[tox_sum["n_channels_converged"] == 0]["toxin_id"].tolist())

    plot_multi_toxin_overlay_grid(grpA, f"Group A ({len(grpA)} toxins, ≥2 converged channels) — Top View", qc, reps, resolved, overlays, view="top", ncols=3, out_path=paths[4])
    plot_multi_toxin_overlay_grid(grpA, f"Group A ({len(grpA)} toxins, ≥2 converged channels) — Side View (±15 Å membrane)", qc, reps, resolved, overlays, view="side", ncols=3, out_path=paths[5])
    plot_multi_toxin_overlay_grid(grpB, f"Group B ({len(grpB)} toxins, 1 converged + unconverged/filtered partners) — Top View", qc, reps, resolved, overlays, view="top", ncols=3, out_path=paths[6])
    plot_multi_toxin_overlay_grid(grpB, f"Group B ({len(grpB)} toxins, 1 converged + unconverged/filtered partners) — Side View (±15 Å membrane)", qc, reps, resolved, overlays, view="side", ncols=3, out_path=paths[7])
    plot_multi_toxin_overlay_grid(grpC, f"Group C ({len(grpC)} toxins, all channels unconverged/filtered) — Top View", qc, reps, resolved, overlays, view="top", ncols=3, out_path=paths[8])
    plot_multi_toxin_overlay_grid(grpC, f"Group C ({len(grpC)} toxins, all channels unconverged/filtered) — Side View (±15 Å membrane)", qc, reps, resolved, overlays, view="side", ncols=3, out_path=paths[9])

    for p in paths:
        print(f"[Selectivity Fig] Wrote {p}")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate v5 cross-channel & selectivity figures")
    ap.add_argument("--v5-out", type=Path, default=REPO_ROOT / "outputs/v5")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    generate_selectivity_figures(args.v5_out, args.out)


if __name__ == "__main__":
    main()
