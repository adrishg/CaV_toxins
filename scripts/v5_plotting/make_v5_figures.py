#!/usr/bin/env python3
"""Full v5 figure & dashboard plotting library (usable both from CLI and inline
inside notebooks with `show=True`).

Matches the original CaV_Tox dashboard style:
  - Gaussian-smoothed gray contour channel overlays (Top View & Side View)
  - Boxed VSD1–VSD4 (top) and VSD2/VSD4 (side) callouts with leader lines
  - Equal-scale square top (±80 Å) and side axes (membrane-aligned without 'OPM' in titles)
  - Curated per-toxin magma palette (fill) + paper-facing site-class colors (fill or edge)
  - Gray (#969696) strictly for filtered-out models
  - Generates:
      1. Pipeline filtering waterfall & triage overview
      2. All-channels stacked overlays (Top + Side): all-models audit, retained, and converged 1-dot-per-pose
      3. All-channels 3x3 grids (Top & Side): audit, retained, and converged 1-dot-per-pose
      4. Channel-by-channel figures (Top + Side per channel):
           - by_channel_all_models/  (all dots, filtered-out in gray)
           - by_channel_converged/   (ONLY converged complexes: 1 dot per proposed pose, 2 for bimodal)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style_utils import (
    CHANNEL_ORDER,
    REMOVED_COLOR,
    SITE_COLORS,
    TRIAGE_COLORS,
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

REPO_ROOT = Path(__file__).resolve().parents[2]


def _finish(fig: plt.Figure, out_path: Path | None, show: bool):
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
    if show:
        return fig
    plt.close(fig)
    return None


def _legend_handles(mode: str, audit: bool = False, converged_markers: bool = False):
    if mode == "toxin":
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", color="white",
                       markerfacecolor="white", markeredgecolor=col, markersize=7, label=lbl)
            for lbl, col in SITE_COLORS.items()
        ]
    else:
        handles = [
            plt.Line2D([], [], marker="o", linestyle="", color=col,
                       markeredgecolor="#444444", markersize=7, label=lbl)
            for lbl, col in SITE_COLORS.items()
        ]
    if audit:
        handles.append(
            plt.Line2D([], [], marker="o", linestyle="", color=REMOVED_COLOR,
                       markeredgecolor=REMOVED_COLOR, markersize=7, label="Filtered out")
        )
    if converged_markers:
        handles.append(plt.Line2D([], [], marker="o", linestyle="", color="#444444", markersize=6.5, label="Dominant / Cluster 1 pose"))
        handles.append(plt.Line2D([], [], marker="^", linestyle="", color="#444444", markersize=6.5, label="Competing Cluster 2 pose (bimodal)"))
    return handles


def _draw_all_models(ax: plt.Axes, frame: pd.DataFrame, xcol: str, ycol: str, mode: str, audit: bool, size: float = 26) -> None:
    rem = frame[frame["retained"] == 0]
    ret = frame[frame["retained"] == 1]
    if audit and not rem.empty:
        ax.scatter(
            rem[xcol], rem[ycol], s=size, color=REMOVED_COLOR,
            edgecolors=REMOVED_COLOR, linewidths=0.45, alpha=0.50, zorder=4,
        )
    if ret.empty:
        return
    if mode == "site":
        for sc, col in SITE_COLORS.items():
            sub = ret[ret["site_class"] == sc]
            if sub.empty:
                continue
            ax.scatter(
                sub[xcol], sub[ycol], s=size, color=col,
                edgecolors="#444444", linewidths=0.60, alpha=0.82, zorder=5,
            )
    else:
        edges = ret["site_class"].map(lambda s: SITE_COLORS.get(s, SITE_COLORS["Undefined/other"])).tolist()
        ax.scatter(
            ret[xcol], ret[ycol], s=size, c=ret["hex_code"].fillna("#666666").tolist(),
            edgecolors=edges, linewidths=0.75, alpha=0.85, zorder=5,
        )


def _place_non_overlapping_labels(
    ax: plt.Axes,
    items: list[tuple[float, float, str]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    fontsize: float = 6.3,
    view: str = "top",
    is_grid: bool = False,
    vsd_obstacles: list[tuple[float, float, float, float]] | None = None,
) -> None:
    """Deterministic radial-fan + bounding-box repulsion label placer with crisp leader lines.

    Eliminates T### label-on-label, label-on-dot, and label-on-VSD clashes even in dense
    pore-blocker clusters (e.g. CaV2.2), without external dependencies.
    """
    if not items:
        return

    x_span = float(xlim[1] - xlim[0])
    y_span = float(ylim[1] - ylim[0])
    # Physical data-units-per-point conversion (larger box estimate on smaller 3x3 grid panels)
    panel_in = 3.65 if is_grid else 5.25
    du_per_pt_x = x_span / (panel_in * 72.0)
    du_per_pt_y = y_span / (panel_in * 72.0)

    n = len(items)
    ax_pts = np.array([[it[0], it[1]] for it in items], dtype=float)
    texts = [str(it[2]) for it in items]

    # Exact bounding box (width, height) in data coordinates for each label + crisp padding
    ws = np.array([(len(t) * 0.62 * fontsize + 5.0) * du_per_pt_x for t in texts], dtype=float)
    hs = np.array([(fontsize * 1.38 + 3.6) * du_per_pt_y for _ in texts], dtype=float)

    # Initial radial fan placement so crowded clusters open cleanly without crossing leader lines
    pos = ax_pts.copy()
    if n > 1:
        # Compute local crowd density around each point
        dists = np.hypot(ax_pts[:, 0:1] - ax_pts[None, :, 0], ax_pts[:, 1:2] - ax_pts[None, :, 1])
        crowd_r = 0.14 * x_span
        for i in range(n):
            nbrs = np.where((dists[i] < crowd_r) & (dists[i] >= 0))[0]
            if len(nbrs) >= 2:
                cx, cy = float(np.mean(ax_pts[nbrs, 0])), float(np.mean(ax_pts[nbrs, 1]))
                dx, dy = ax_pts[i, 0] - cx, ax_pts[i, 1] - cy
                if np.hypot(dx, dy) < 1e-3:
                    # Deterministic angular spread for identical / near-identical coordinates
                    ang = 2.0 * np.pi * (i / max(n, 1))
                else:
                    ang = float(np.arctan2(dy, dx))
                if view == "side" and cy > 10.0 and dy < 0:
                    # Prefer fanning extracellular pore clusters upward/outward on Side View
                    ang = float(np.arctan2(abs(dy) + 0.4, dx))
                push = (0.065 + 0.012 * min(len(nbrs), 10)) * x_span
                pos[i, 0] = ax_pts[i, 0] + push * np.cos(ang)
                pos[i, 1] = ax_pts[i, 1] + push * np.sin(ang)
            else:
                # Uncrowded single point: nudge gently outward from origin
                ang = float(np.arctan2(ax_pts[i, 1], ax_pts[i, 0])) if np.hypot(ax_pts[i, 0], ax_pts[i, 1]) > 1e-3 else 0.78
                pos[i, 0] = ax_pts[i, 0] + (ws[i] * 0.55 + 2.5 * du_per_pt_x) * np.cos(ang)
                pos[i, 1] = ax_pts[i, 1] + (hs[i] * 0.65 + 2.5 * du_per_pt_y) * np.sin(ang)
    else:
        pos[0, 0] += ws[0] * 0.65
        pos[0, 1] += hs[0] * 0.85

    # Build fixed obstacle list: plotted dots + VSD boxes + extracellular/intracellular corner tags
    obs: list[tuple[float, float, float, float]] = []
    dot_r = (3.4 if is_grid else 3.8) * du_per_pt_x
    for i in range(n):
        obs.append((ax_pts[i, 0], ax_pts[i, 1], 2.0 * dot_r, 2.0 * dot_r))
    if vsd_obstacles:
        obs.extend(vsd_obstacles)
    if view == "top":
        rad = max(abs(xlim[0]), abs(xlim[1]))
        corner = 0.70 * rad
        vw, vh = 17.0 * (1.2 if is_grid else 1.0), 8.5 * (1.2 if is_grid else 1.0)
        obs.extend([
            (-corner + vw / 2, -corner + vh / 2, vw, vh),
            (-corner + vw / 2, corner - vh / 2, vw, vh),
            (corner - vw / 2, corner - vh / 2, vw, vh),
            (corner - vw / 2, -corner + vh / 2, vw, vh),
        ])
    else:
        # Keep out of top-left / bottom-left membrane captions on single-channel Side View
        if not is_grid:
            obs.append((xlim[0] + 0.18 * x_span, ylim[1] - 0.05 * y_span, 0.36 * x_span, 0.10 * y_span))
            obs.append((xlim[0] + 0.18 * x_span, ylim[0] + 0.05 * y_span, 0.36 * x_span, 0.10 * y_span))

    pad_x = 1.6 * du_per_pt_x
    pad_y = 1.4 * du_per_pt_y
    margin_x = 0.015 * x_span
    margin_y = 0.015 * y_span

    # Iterative AABB repulsion + gentle anchor attraction + hard clamping
    for it in range(280):
        step_scale = 0.55 if it < 180 else (0.35 if it < 240 else 0.18)
        disp = np.zeros_like(pos)

        # 1) Pairwise label-label box repulsion
        for i in range(n):
            for j in range(i + 1, n):
                dx = pos[i, 0] - pos[j, 0]
                dy = pos[i, 1] - pos[j, 1]
                min_x = 0.5 * (ws[i] + ws[j]) + pad_x
                min_y = 0.5 * (hs[i] + hs[j]) + pad_y
                ox = min_x - abs(dx)
                oy = min_y - abs(dy)
                if ox > 0.0 and oy > 0.0:
                    # Push apart primarily along minimum-penetration axis
                    if ox < oy:
                        sgn = 1.0 if dx > 0 else (-1.0 if dx < 0 else (1.0 if (i % 2 == 0) else -1.0))
                        push_x = 0.55 * ox * sgn
                        disp[i, 0] += push_x
                        disp[j, 0] -= push_x
                        # Tiny vertical tie-breaker
                        sy = 1.0 if dy >= 0 else -1.0
                        disp[i, 1] += 0.08 * oy * sy
                        disp[j, 1] -= 0.08 * oy * sy
                    else:
                        sgn = 1.0 if dy > 0 else (-1.0 if dy < 0 else (1.0 if (i % 2 == 0) else -1.0))
                        push_y = 0.55 * oy * sgn
                        disp[i, 1] += push_y
                        disp[j, 1] -= push_y
                        sx = 1.0 if dx >= 0 else -1.0
                        disp[i, 0] += 0.08 * ox * sx
                        disp[j, 0] -= 0.08 * ox * sx

        # 2) Label-obstacle box repulsion (dots + VSD tags)
        for i in range(n):
            for ox_c, oy_c, ow, oh in obs:
                dx = pos[i, 0] - ox_c
                dy = pos[i, 1] - oy_c
                min_x = 0.5 * (ws[i] + ow) + 0.6 * pad_x
                min_y = 0.5 * (hs[i] + oh) + 0.6 * pad_y
                ovx = min_x - abs(dx)
                ovy = min_y - abs(dy)
                if ovx > 0.0 and ovy > 0.0:
                    if ovx < ovy:
                        sgn = 1.0 if dx >= 0 else -1.0
                        disp[i, 0] += 0.70 * ovx * sgn
                    else:
                        sgn = 1.0 if dy >= 0 else -1.0
                        disp[i, 1] += 0.70 * ovy * sgn

        # 3) Very gentle spring pull back toward anchor (only in early/mid iterations so final polish stays 100% clash-free)
        if it < 200:
            pull = 0.025 * (1.0 - it / 220.0)
            disp += (ax_pts - pos) * pull

        pos += disp * step_scale

        # 4) Clamp cleanly inside axes bounds
        for i in range(n):
            pos[i, 0] = np.clip(pos[i, 0], xlim[0] + ws[i] * 0.5 + margin_x, xlim[1] - ws[i] * 0.5 - margin_x)
            pos[i, 1] = np.clip(pos[i, 1], ylim[0] + hs[i] * 0.5 + margin_y, ylim[1] - hs[i] * 0.5 - margin_y)

    # Render crisp annotations with subtle leader lines
    leader_thresh = 0.025 * x_span
    for i in range(n):
        ax_x, ax_y = float(ax_pts[i, 0]), float(ax_pts[i, 1])
        lx, ly = float(pos[i, 0]), float(pos[i, 1])
        dist = float(np.hypot(lx - ax_x, ly - ax_y))
        arrowprops = (
            {"arrowstyle": "-", "color": "#666666", "lw": 0.55, "alpha": 0.78, "shrinkA": 0.0, "shrinkB": 2.4}
            if dist > leader_thresh else None
        )
        ax.annotate(
            texts[i],
            xy=(ax_x, ax_y),
            xytext=(lx, ly),
            textcoords="data",
            ha="center", va="center",
            fontsize=fontsize,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "#cccccc", "lw": 0.35, "alpha": 0.88},
            arrowprops=arrowprops,
            zorder=6,
            clip_on=True,
        )


def _draw_converged_poses(
    ax: plt.Axes,
    poses: pd.DataFrame,
    xcol: str,
    ycol: str,
    mode: str,
    size: float = 54,
    annotate: bool = True,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    view: str = "top",
    is_grid: bool = False,
) -> None:
    """Plot ONE dot per proposed converged pose (circle=Cluster 1, triangle=Cluster 2 bimodal)."""
    if poses.empty:
        return
    label_items: list[tuple[float, float, str]] = []
    for rank, marker, sz, alpha in [(1, "o", size, 0.92), (2, "^", size * 0.95, 0.88)]:
        sub = poses[poses["cluster_rank"] == rank]
        if sub.empty:
            continue
        if mode == "site":
            cols = sub["site_class"].map(lambda s: SITE_COLORS.get(s, SITE_COLORS["Undefined/other"])).tolist()
            ax.scatter(
                sub[xcol], sub[ycol], s=sz, marker=marker, c=cols,
                edgecolors="#333333", linewidths=0.85, alpha=alpha, zorder=5,
            )
        else:
            edges = sub["site_class"].map(lambda s: SITE_COLORS.get(s, SITE_COLORS["Undefined/other"])).tolist()
            ax.scatter(
                sub[xcol], sub[ycol], s=sz, marker=marker,
                c=sub["hex_code"].fillna("#666666").tolist(),
                edgecolors=edges, linewidths=1.0, alpha=alpha, zorder=5,
            )
        if annotate:
            for _, r in sub.iterrows():
                lbl = f"{r['toxin_id']}" + (" (c2)" if rank == 2 else "")
                label_items.append((float(r[xcol]), float(r[ycol]), lbl))
    if annotate and label_items:
        xl = xlim if xlim is not None else (-80.0, 80.0)
        yl = ylim if ylim is not None else (-80.0, 80.0)
        _place_non_overlapping_labels(
            ax, label_items, xl, yl,
            fontsize=5.8 if is_grid else 6.4,
            view=view, is_grid=is_grid,
        )


def _annotate_retained_centroids(
    ax: plt.Axes,
    frame: pd.DataFrame,
    xcol: str,
    ycol: str,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    view: str = "top",
    is_grid: bool = False,
) -> None:
    ret = frame[frame["retained"] == 1]
    label_items: list[tuple[float, float, str]] = []
    for _, grp in ret.groupby("complex_id", sort=True):
        if grp.empty:
            continue
        tid = str(grp.iloc[0]["toxin_id"])
        label_items.append((float(grp[xcol].mean()), float(grp[ycol].mean()), tid))
    if label_items:
        xl = xlim if xlim is not None else (-80.0, 80.0)
        yl = ylim if ylim is not None else (-80.0, 80.0)
        _place_non_overlapping_labels(
            ax, label_items, xl, yl,
            fontsize=5.6 if is_grid else 6.0,
            view=view, is_grid=is_grid,
        )


def load_v5_tables(v5_out: Path) -> dict[str, pd.DataFrame]:
    qc = pd.read_csv(v5_out / "01_qc_and_geometry" / "model_qc_and_opm.csv")
    qc_sum = pd.read_csv(v5_out / "01_qc_and_geometry" / "complex_qc_summary.csv")
    conv = pd.read_csv(v5_out / "02_pose_convergence" / "pose_convergence_summary.csv")
    sweep = pd.read_csv(v5_out / "02_pose_convergence" / "pose_threshold_sweep.csv")
    queue = pd.read_csv(v5_out / "02_pose_convergence" / "next_sampling_queue.csv")
    reps = pd.read_csv(v5_out / "04_representatives" / "representatives_manifest.csv")
    atlas = pd.read_csv(v5_out / "03_contacts_and_atlas" / "v5_atlas_master_table.csv")

    # Build clean converged-only 1-dot-per-proposed-pose table (DOMINANT_POSE / DOMINANT_POSE_LOCAL=1 dot, BIMODAL=2 dots)
    conv_reps = reps[reps["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"])].merge(
        conv[["complex_id", "toxin_name", "hex_code", "site_class", "evidence_tier", "cluster1_mean_rmsd_A", "cluster1_mean_jaccard"]],
        on="complex_id", how="left",
    )
    return {
        "qc": qc, "qc_sum": qc_sum, "conv": conv, "sweep": sweep,
        "queue": queue, "reps": reps, "conv_reps": conv_reps, "atlas": atlas,
    }


# ---------------------------------------------------------------------------
# 1. Pipeline walkthrough figures (filtering waterfall + triage + sweep)
# ---------------------------------------------------------------------------

def plot_filtering_waterfall(qc: pd.DataFrame, out_path: Path | None = None, show: bool = False):
    n_tot = len(qc)
    steps = [
        ("All modeled\nseeds", n_tot),
        ("Extracellular / TM\ntopology", int(qc["topology_filter_pass"].sum())),
        ("No severe\nchain-B clash", int(((qc["topology_filter_pass"] == 1) & (qc["channel_clash_pass"] == 1)).sum())),
        ("Full exp. α2δ\npass", int(((qc["topology_filter_pass"] == 1) & (qc["channel_clash_pass"] == 1) & (qc["full_a2d_filter_pass"] == 1)).sum())),
        ("No D-only\nsticky", int(((qc["topology_filter_pass"] == 1) & (qc["channel_clash_pass"] == 1) & (qc["full_a2d_filter_pass"] == 1) & (qc["d_only_sticky"] == 0)).sum())),
        ("Disulfides OK\n(Retained)", int(qc["retained"].sum())),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), constrained_layout=True)

    labels = [s[0] for s in steps]
    vals = [s[1] for s in steps]
    cols = [SITE_COLORS["Pore"], SITE_COLORS["Allosteric"], SITE_COLORS["VSD"], SITE_COLORS["Undefined/other"], TRIAGE_COLORS["BIMODAL_2_CLUSTERS"], TRIAGE_COLORS["DOMINANT_POSE"]]
    axes[0].bar(range(len(labels)), vals, color=cols, edgecolor="black", linewidth=0.5)
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_xticklabels(labels, fontsize=8.2)
    axes[0].set_ylabel("Number of predicted models")
    axes[0].set_title("Sequential Model-Filtering Funnel")
    axes[0].set_ylim(0, n_tot * 1.15)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for i, v in enumerate(vals):
        axes[0].text(i, v + n_tot * 0.02, f"{v}\n({100*v/max(1,n_tot):.0f}%)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Right panel: breakdown of removed reasons
    stage_vc = qc["selection_stage"].value_counts()
    s_labels = [k.replace("troubleshoot_", "").replace("_", " ") for k in stage_vc.index]
    s_vals = stage_vc.values
    s_cols = [TRIAGE_COLORS["DOMINANT_POSE"] if k == "promising_candidate" else REMOVED_COLOR for k in stage_vc.index]
    y = np.arange(len(s_labels))
    axes[1].barh(y, s_vals, color=s_cols, edgecolor="black", linewidth=0.5)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(s_labels, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Number of models")
    axes[1].set_title("Per-Model Selection Outcome Breakdown")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for i, v in enumerate(s_vals):
        axes[1].text(v + n_tot * 0.01, i, f"{v} ({100*v/max(1,n_tot):.1f}%)", va="center", fontsize=8.5)

    fig.suptitle(f"v5 Model Quality-Control & Filtering Pipeline ({n_tot:,} models across {qc['complex_id'].nunique()} complexes)", fontsize=13.5, fontweight="bold")
    return _finish(fig, out_path, show)


def plot_triage_and_sweep(conv: pd.DataFrame, sweep: pd.DataFrame, out_path: Path | None = None, show: bool = False):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)

    # A: Stacked bar by channel
    order_ch = [c for c in CHANNEL_ORDER if c in set(conv["channel"])]
    outcomes = [
        "DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS",
        "SITE_CONVERGED_FLEXIBLE", "UNCONVERGED_NEEDS_MORE_SEEDS", "ALL_FILTERED_OUT",
    ]
    ct = pd.crosstab(conv["channel"], conv["triage_outcome"]).reindex(index=order_ch, columns=outcomes, fill_value=0)
    bottom = np.zeros(len(order_ch))
    x = np.arange(len(order_ch))
    for out_k in outcomes:
        vals = ct[out_k].to_numpy()
        axes[0].bar(x, vals, bottom=bottom, color=TRIAGE_COLORS[out_k], edgecolor="white", linewidth=0.5, label=out_k.replace("_", " "))
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([display_channel(c) for c in order_ch], fontsize=8.5)
    axes[0].set_ylabel("Complexes")
    axes[0].set_title("A. Convergence Triage by Channel")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].legend(fontsize=7.2, loc="upper right")

    # B: RMSD threshold sweep (2.0 -> 4.0 A)
    ret_sw = sweep[sweep["n_retained"] > 0]
    sw_agg = ret_sw.groupby("threshold_A").agg(
        mean_c1_frac=("cluster1_frac", "mean"),
        dom_rate=("cluster1_frac", lambda s: float(np.mean(s >= 0.50))),
        mean_jacc=("cluster1_mean_jaccard", "mean"),
    ).reset_index()
    axes[1].plot(sw_agg["threshold_A"], 100 * sw_agg["dom_rate"], "-o", color=SITE_COLORS["Pore"], lw=2.0, label="Complexes ≥50% in C1 (%)")
    axes[1].plot(sw_agg["threshold_A"], 100 * sw_agg["mean_c1_frac"], "-s", color=SITE_COLORS["Allosteric"], lw=1.8, label="Mean C1 fraction (%)")
    axes[1].plot(sw_agg["threshold_A"], 100 * sw_agg["mean_jacc"], "--^", color=SITE_COLORS["VSD"], lw=1.6, label="Mean C1 contact Jaccard (%)")
    axes[1].axvline(3.0, color="#666666", ls=":", lw=1.0)
    axes[1].set_xlabel("Clustering RMSD threshold (Å)")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("B. Clustering Threshold Sensitivity")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].legend(fontsize=7.5, loc="lower right")

    # C: Cluster-1 fraction vs intra-cluster RMSD (colored by curated toxin palette!)
    valid = conv[conv["n_retained"] > 0]
    axes[2].scatter(
        valid["cluster1_frac"], valid["cluster1_mean_rmsd_A"],
        c=valid["hex_code"], s=42, edgecolors="black", linewidths=0.45, alpha=0.90,
    )
    axes[2].axvline(0.50, color="#444444", ls="--", lw=0.9)
    axes[2].set_xlabel("Cluster-1 fraction of retained seeds (3.0 Å)")
    axes[2].set_ylabel("Cluster-1 mean toxin RMSD (Å)")
    axes[2].set_title("C. Pose Tightness (curated toxin palette)")
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    fig.suptitle(f"v5 Pose Convergence & Triage Overview (n={len(conv)} complexes)", fontsize=13.5, fontweight="bold")
    return _finish(fig, out_path, show)


# ---------------------------------------------------------------------------
# 2. All-channels stacked together on ONE channel overlay (Top + Side)
# ---------------------------------------------------------------------------

def plot_stacked_all_models(
    qc: pd.DataFrame, overlays: dict, mode: str = "toxin", audit: bool = True,
    out_path: Path | None = None, show: bool = False,
):
    top_ov = overlays["Cav1.2"]["top"]
    side_ov = overlays["Cav1.2"]["side"]
    sub = qc if audit else qc[qc["retained"] == 1]
    top_xlim, top_ylim = view_limits(sub["opm_x_A"].tolist(), sub["opm_y_A"].tolist(), top_ov, "top")
    side_xlim, side_ylim = view_limits(sub["opm_x_A"].tolist(), sub["opm_z_A"].tolist(), side_ov, "side")
    top_r = max(abs(top_xlim[0]), abs(top_xlim[1]))
    side_r = max(abs(side_xlim[0]), abs(side_xlim[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.4), gridspec_kw={"width_ratios": [1, 1]})
    add_channel_overlay(axes[0], top_ov, top_r)
    add_vsd_labels(axes[0], top_ov, axis_radius=top_r, fontsize=7.5)
    _draw_all_models(axes[0], qc, "opm_x_A", "opm_y_A", mode, audit, size=24)
    style_channel_axis(axes[0], "Top View", "Top View x (Å)", "Top View y (Å)", top_xlim, top_ylim)

    add_channel_overlay(axes[1], side_ov, side_r)
    add_vsd_side_labels(axes[1], side_ov, fontsize=7.5)
    add_membrane_band(axes[1], show_text=True)
    _draw_all_models(axes[1], qc, "opm_x_A", "opm_z_A", mode, audit, size=24)
    style_channel_axis(axes[1], "Side View", "Side View x (Å)", "Membrane normal z (Å)", side_xlim, side_ylim)

    mode_lbl = "Toxin identity" if mode == "toxin" else "Site class"
    stat_lbl = "all models before filtering (removed in gray)" if audit else "retained models only"
    fig.suptitle(f"All channels overlaid | {mode_lbl} | {stat_lbl}", fontsize=14.5, fontweight="bold", y=0.985)
    fig.legend(handles=_legend_handles(mode, audit=audit), loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return _finish(fig, out_path, show)


def plot_stacked_converged_poses(
    conv_reps: pd.DataFrame, overlays: dict, mode: str = "toxin", annotate: bool = False,
    out_path: Path | None = None, show: bool = False,
):
    """All channels stacked on ONE overlay — ONE dot per proposed converged pose (2 for bimodal)."""
    top_ov = overlays["Cav1.2"]["top"]
    side_ov = overlays["Cav1.2"]["side"]
    top_xlim, top_ylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_y_A"].tolist(), top_ov, "top")
    side_xlim, side_ylim = view_limits(conv_reps["medoid_opm_x_A"].tolist(), conv_reps["medoid_opm_z_A"].tolist(), side_ov, "side")
    top_r = max(abs(top_xlim[0]), abs(top_xlim[1]))
    side_r = max(abs(side_xlim[0]), abs(side_xlim[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.4), gridspec_kw={"width_ratios": [1, 1]})
    add_channel_overlay(axes[0], top_ov, top_r)
    add_vsd_labels(axes[0], top_ov, axis_radius=top_r, fontsize=7.5)
    _draw_converged_poses(axes[0], conv_reps, "medoid_opm_x_A", "medoid_opm_y_A", mode, size=54, annotate=annotate)
    style_channel_axis(axes[0], "Top View", "Top View x (Å)", "Top View y (Å)", top_xlim, top_ylim)

    add_channel_overlay(axes[1], side_ov, side_r)
    add_vsd_side_labels(axes[1], side_ov, fontsize=7.5)
    add_membrane_band(axes[1], show_text=True)
    _draw_converged_poses(axes[1], conv_reps, "medoid_opm_x_A", "medoid_opm_z_A", mode, size=54, annotate=annotate)
    style_channel_axis(axes[1], "Side View", "Side View x (Å)", "Membrane normal z (Å)", side_xlim, side_ylim)

    mode_lbl = "Toxin identity" if mode == "toxin" else "Site class"
    n_cpx = conv_reps["complex_id"].nunique()
    fig.suptitle(f"All channels overlaid | Converged poses ({len(conv_reps)} poses across {n_cpx} complexes) | {mode_lbl}", fontsize=14, fontweight="bold", y=0.985)
    fig.legend(handles=_legend_handles(mode, audit=False, converged_markers=True), loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return _finish(fig, out_path, show)


# ---------------------------------------------------------------------------
# 3. All-channels 3x3 grids (all-models audit AND converged 1-dot-per-pose)
# ---------------------------------------------------------------------------

def plot_channel_grid_all_models(
    qc: pd.DataFrame, overlays: dict, view: str = "top", mode: str = "toxin", audit: bool = True,
    out_path: Path | None = None, show: bool = False,
):
    chans = [c for c in CHANNEL_ORDER if c in set(qc["channel"])]
    ncols = 3
    nrows = max(1, int(np.ceil(len(chans) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.0, 4.65 * nrows), squeeze=False)
    for idx, ch in enumerate(chans):
        ax = axes[idx // ncols][idx % ncols]
        frame = qc[qc["channel"] == ch]
        ov = overlays[ch][view]
        sub = frame if audit else frame[frame["retained"] == 1]
        ycol = "opm_y_A" if view == "top" else "opm_z_A"
        xlim, ylim = view_limits(sub["opm_x_A"].tolist(), sub[ycol].tolist(), ov, view)
        rad = max(abs(xlim[0]), abs(xlim[1]))
        add_channel_overlay(ax, ov, rad)
        if view == "top":
            add_vsd_labels(ax, ov, axis_radius=rad, fontsize=6.5)
            _draw_all_models(ax, frame, "opm_x_A", "opm_y_A", mode, audit, size=22)
            style_channel_axis(ax, f"{display_channel(ch)} | Top View (n={frame['complex_id'].nunique()})", "Top View x (Å)", "Top View y (Å)", xlim, ylim)
        else:
            add_vsd_side_labels(ax, ov, fontsize=6.5)
            add_membrane_band(ax, show_text=False)
            _draw_all_models(ax, frame, "opm_x_A", "opm_z_A", mode, audit, size=22)
            style_channel_axis(ax, f"{display_channel(ch)} | Side View (n={frame['complex_id'].nunique()})", "Side View x (Å)", "Membrane normal z (Å)", xlim, ylim)
    for idx in range(len(chans), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    v_lbl = "Top View" if view == "top" else "Side View"
    m_lbl = "Toxin identity" if mode == "toxin" else "Site class"
    s_lbl = "all models (filtered out in gray)" if audit else "retained models only"
    fig.suptitle(f"All channels | {v_lbl} | {m_lbl} | {s_lbl}", fontsize=14.5, fontweight="bold", y=0.992)
    fig.legend(handles=_legend_handles(mode, audit=audit), loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.002))
    fig.tight_layout(rect=(0, 0.055, 1, 0.968))
    return _finish(fig, out_path, show)


def plot_channel_grid_converged(
    conv_reps: pd.DataFrame, all_channels: list[str], overlays: dict, view: str = "top", mode: str = "toxin",
    out_path: Path | None = None, show: bool = False,
):
    """3x3 grid across channels — ONE dot per proposed converged pose (2 for bimodal), T### labeled."""
    chans = [c for c in CHANNEL_ORDER if c in set(all_channels)]
    ncols = 3
    nrows = max(1, int(np.ceil(len(chans) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14.0, 4.65 * nrows), squeeze=False)
    for idx, ch in enumerate(chans):
        ax = axes[idx // ncols][idx % ncols]
        sub = conv_reps[conv_reps["channel"] == ch]
        ov = overlays[ch][view]
        ycol = "medoid_opm_y_A" if view == "top" else "medoid_opm_z_A"
        xlim, ylim = view_limits(sub["medoid_opm_x_A"].tolist(), sub[ycol].tolist(), ov, view)
        rad = max(abs(xlim[0]), abs(xlim[1]))
        add_channel_overlay(ax, ov, rad)
        n_cpx = sub["complex_id"].nunique()
        if view == "top":
            add_vsd_labels(ax, ov, axis_radius=rad, fontsize=6.5)
            _draw_converged_poses(ax, sub, "medoid_opm_x_A", "medoid_opm_y_A", mode, size=48, annotate=True, xlim=xlim, ylim=ylim, view="top", is_grid=True)
            style_channel_axis(ax, f"{display_channel(ch)} | Converged ({n_cpx} complexes / {len(sub)} poses)", "Top View x (Å)", "Top View y (Å)", xlim, ylim)
        else:
            add_vsd_side_labels(ax, ov, fontsize=6.5)
            add_membrane_band(ax, show_text=False)
            _draw_converged_poses(ax, sub, "medoid_opm_x_A", "medoid_opm_z_A", mode, size=48, annotate=True, xlim=xlim, ylim=ylim, view="side", is_grid=True)
            style_channel_axis(ax, f"{display_channel(ch)} | Converged ({n_cpx} complexes / {len(sub)} poses)", "Side View x (Å)", "Membrane normal z (Å)", xlim, ylim)
    for idx in range(len(chans), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    v_lbl = "Top View" if view == "top" else "Side View"
    m_lbl = "Toxin identity" if mode == "toxin" else "Site class"
    fig.suptitle(f"All channels | Converged Poses (1 dot per proposed pose) | {v_lbl} | {m_lbl}", fontsize=14.5, fontweight="bold", y=0.992)
    fig.legend(handles=_legend_handles(mode, audit=False, converged_markers=True), loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.002))
    fig.tight_layout(rect=(0, 0.055, 1, 0.968))
    return _finish(fig, out_path, show)


# ---------------------------------------------------------------------------
# 4. Individual channel-by-channel figures (Top + Side per channel!)
# ---------------------------------------------------------------------------

def plot_single_channel_all_models(
    frame: pd.DataFrame, channel: str, overlays: dict, mode: str = "toxin", audit: bool = True,
    out_path: Path | None = None, show: bool = False,
):
    """Per-channel Top + Side view showing ALL seeds (filtered-out in gray, retained colored & labeled)."""
    top_ov = overlays[channel]["top"]
    side_ov = overlays[channel]["side"]
    sub = frame if audit else frame[frame["retained"] == 1]
    top_xlim, top_ylim = view_limits(sub["opm_x_A"].tolist(), sub["opm_y_A"].tolist(), top_ov, "top")
    side_xlim, side_ylim = view_limits(sub["opm_x_A"].tolist(), sub["opm_z_A"].tolist(), side_ov, "side")
    top_r = max(abs(top_xlim[0]), abs(top_xlim[1]))
    side_r = max(abs(side_xlim[0]), abs(side_xlim[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1, 1]})
    add_channel_overlay(axes[0], top_ov, top_r)
    add_vsd_labels(axes[0], top_ov, axis_radius=top_r, fontsize=7.5)
    _draw_all_models(axes[0], frame, "opm_x_A", "opm_y_A", mode, audit, size=30)
    _annotate_retained_centroids(axes[0], frame, "opm_x_A", "opm_y_A", xlim=top_xlim, ylim=top_ylim, view="top", is_grid=False)
    style_channel_axis(axes[0], f"{display_channel(channel)} | Top View", "Top View x (Å)", "Top View y (Å)", top_xlim, top_ylim)

    add_channel_overlay(axes[1], side_ov, side_r)
    add_vsd_side_labels(axes[1], side_ov, fontsize=7.5)
    add_membrane_band(axes[1], show_text=True)
    _draw_all_models(axes[1], frame, "opm_x_A", "opm_z_A", mode, audit, size=30)
    _annotate_retained_centroids(axes[1], frame, "opm_x_A", "opm_z_A", xlim=side_xlim, ylim=side_ylim, view="side", is_grid=False)
    style_channel_axis(axes[1], f"{display_channel(channel)} | Side View", "Side View x (Å)", "Membrane normal z (Å)", side_xlim, side_ylim)

    n_ret = int(frame["retained"].sum())
    n_tot = len(frame)
    fig.suptitle(
        f"{display_channel(channel)} | All models ({frame['complex_id'].nunique()} complexes; {n_ret}/{n_tot} models retained, removed in gray)",
        fontsize=14, fontweight="bold", y=0.985,
    )
    fig.legend(handles=_legend_handles(mode, audit=audit), loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return _finish(fig, out_path, show)


def plot_single_channel_converged(
    sub_poses: pd.DataFrame, channel: str, overlays: dict, mode: str = "toxin",
    out_path: Path | None = None, show: bool = False,
):
    """Per-channel Top + Side view showing ONLY converged poses — 1 dot per proposed pose (2 for bimodal)."""
    top_ov = overlays[channel]["top"]
    side_ov = overlays[channel]["side"]
    top_xlim, top_ylim = view_limits(sub_poses["medoid_opm_x_A"].tolist(), sub_poses["medoid_opm_y_A"].tolist(), top_ov, "top")
    side_xlim, side_ylim = view_limits(sub_poses["medoid_opm_x_A"].tolist(), sub_poses["medoid_opm_z_A"].tolist(), side_ov, "side")
    top_r = max(abs(top_xlim[0]), abs(top_xlim[1]))
    side_r = max(abs(side_xlim[0]), abs(side_xlim[1]))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1, 1]})
    add_channel_overlay(axes[0], top_ov, top_r)
    add_vsd_labels(axes[0], top_ov, axis_radius=top_r, fontsize=7.5)
    _draw_converged_poses(axes[0], sub_poses, "medoid_opm_x_A", "medoid_opm_y_A", mode, size=62, annotate=True, xlim=top_xlim, ylim=top_ylim, view="top", is_grid=False)
    style_channel_axis(axes[0], f"{display_channel(channel)} | Top View", "Top View x (Å)", "Top View y (Å)", top_xlim, top_ylim)

    add_channel_overlay(axes[1], side_ov, side_r)
    add_vsd_side_labels(axes[1], side_ov, fontsize=7.5)
    add_membrane_band(axes[1], show_text=True)
    _draw_converged_poses(axes[1], sub_poses, "medoid_opm_x_A", "medoid_opm_z_A", mode, size=62, annotate=True, xlim=side_xlim, ylim=side_ylim, view="side", is_grid=False)
    style_channel_axis(axes[1], f"{display_channel(channel)} | Side View", "Side View x (Å)", "Membrane normal z (Å)", side_xlim, side_ylim)

    n_cpx = sub_poses["complex_id"].nunique()
    fig.suptitle(
        f"{display_channel(channel)} | Converged Poses — 1 dot per proposed pose ({n_cpx} complexes, {len(sub_poses)} poses)",
        fontsize=14, fontweight="bold", y=0.985,
    )
    fig.legend(handles=_legend_handles(mode, audit=False, converged_markers=True), loc="lower center", ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return _finish(fig, out_path, show)


def generate_all_figures(v5_out: Path, fig_root: Path | None = None) -> Path:
    apply_paper_style()
    tables = load_v5_tables(v5_out)
    qc, conv, sweep, conv_reps = tables["qc"], tables["conv"], tables["sweep"], tables["conv_reps"]
    chans = [c for c in CHANNEL_ORDER if c in set(qc["channel"])]
    overlays = load_channel_overlays(chans)

    root = fig_root or (v5_out / "05_figures")
    ov_dir = root / "overview"
    ch_all_dir = root / "by_channel_all_models"
    ch_conv_dir = root / "by_channel_converged"

    # 0. Latest-master (2026-11-24) & live v5 workflow flowcharts
    import make_workflow_flowcharts as wf
    wf_counts = wf.load_v5_flowchart_snapshot(REPO_ROOT / "data" / "master", v5_out)
    wf.make_evidence_flow_presentation(wf_counts, out_path=ov_dir / "00a_evidence_flow_presentation.png")
    wf.make_evidence_flow_presentation_with_a2(wf_counts, out_path=ov_dir / "00a_evidence_flow_presentation_with_A2.png")
    wf.make_evidence_flow_presentation_with_a2_and_x(wf_counts, out_path=ov_dir / "00a_evidence_flow_presentation_with_A2_and_X.png")
    wf.make_atlas_pair_flow_sankey(wf_counts, out_path=ov_dir / "00b_atlas_pair_flow_sankey.png")
    wf.make_v5_filtering_ribbon(wf_counts, out_path=ov_dir / "00c_v5_filtering_and_convergence_ribbon.png")
    wf.make_evidence_inventory_figure(wf_counts, out_path=ov_dir / "00d_evidence_inventory_routes.png")
    wf.make_modeling_pipeline_figure(wf_counts, out_path=ov_dir / "00e_modeling_pipeline_routes.png")

    # 1. Pipeline overview
    plot_filtering_waterfall(qc, ov_dir / "01_filtering_waterfall.png")
    plot_triage_and_sweep(conv, sweep, ov_dir / "02_pose_triage_and_threshold_sweep.png")

    # 2. All channels stacked on top of each other (Top + Side)
    plot_stacked_all_models(qc, overlays, mode="site", audit=True, out_path=ov_dir / "03_stacked_all_models_site_audit.png")
    plot_stacked_all_models(qc, overlays, mode="toxin", audit=True, out_path=ov_dir / "04_stacked_all_models_toxin_audit.png")
    plot_stacked_all_models(qc, overlays, mode="toxin", audit=False, out_path=ov_dir / "05_stacked_retained_models_toxin.png")
    plot_stacked_converged_poses(conv_reps, overlays, mode="toxin", annotate=False, out_path=ov_dir / "06_stacked_converged_poses_toxin.png")
    plot_stacked_converged_poses(conv_reps, overlays, mode="site", annotate=False, out_path=ov_dir / "07_stacked_converged_poses_site.png")

    # 3. 3x3 All-channels grids (Top & Side)
    plot_channel_grid_all_models(qc, overlays, view="top", mode="toxin", audit=True, out_path=ov_dir / "08_grid_all_models_top_audit.png")
    plot_channel_grid_all_models(qc, overlays, view="side", mode="toxin", audit=True, out_path=ov_dir / "09_grid_all_models_side_audit.png")
    plot_channel_grid_converged(conv_reps, chans, overlays, view="top", mode="toxin", out_path=ov_dir / "10_grid_converged_1dot_top_toxin.png")
    plot_channel_grid_converged(conv_reps, chans, overlays, view="side", mode="toxin", out_path=ov_dir / "11_grid_converged_1dot_side_toxin.png")
    plot_channel_grid_converged(conv_reps, chans, overlays, view="top", mode="site", out_path=ov_dir / "12_grid_converged_1dot_top_site.png")

    # 4. Individual channel-by-channel figures (Top + Side)
    for ch in chans:
        slug = ch.lower().replace(".", "")
        plot_single_channel_all_models(
            qc[qc["channel"] == ch], ch, overlays, mode="toxin", audit=True,
            out_path=ch_all_dir / f"{slug}_all_models_audit_top_side.png",
        )
        sub_p = conv_reps[conv_reps["channel"] == ch]
        if not sub_p.empty:
            plot_single_channel_converged(
                sub_p, ch, overlays, mode="toxin",
                out_path=ch_conv_dir / f"{slug}_converged_1dot_top_side.png",
            )

    # 5. Stage 4 cross-channel & selectivity figures (if Stage 4 outputs exist)
    sel_dir = v5_out / "06_cross_channel_selectivity"
    if (sel_dir / "selectivity_assessment_matrix.csv").exists():
        import make_selectivity_figures as sf
        sf.generate_selectivity_figures(v5_out, root / "selectivity")

    n_png = (
        len(list(ov_dir.glob("*.png")))
        + len(list(ch_all_dir.glob("*.png")))
        + len(list(ch_conv_dir.glob("*.png")))
        + (len(list((root / "selectivity").glob("*.png"))) if (root / "selectivity").exists() else 0)
    )
    print(f"Generated {n_png} figures across overview/, by_channel_all_models/, by_channel_converged/, and selectivity/ -> {root}")
    return root


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description="Generate full v5 figure suite (overview + stacked + per-channel audit & converged 1-dot)")
    ap.add_argument("--v5-out", type=Path, default=REPO_ROOT / "outputs" / "v5")
    ap.add_argument("--fig-dir", type=Path, default=None)
    args = ap.parse_args()
    generate_all_figures(args.v5_out, args.fig_dir)


if __name__ == "__main__":
    main()
