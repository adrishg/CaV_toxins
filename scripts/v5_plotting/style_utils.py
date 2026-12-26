"""Shared publication styling, curated per-toxin magma palette, site-class colors,
and Gaussian-smoothed contour channel overlays with VSD callouts matching the
original CaV_Tox dashboard style (OPM-aligned coordinates without 'OPM' in titles).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "v5_analysis"))
from v5_io import OPM_MAP, parse_pdb_fast


MAGMA = plt.get_cmap("magma")

# Exact paper-facing site-class colors sampled from magma (matching v4 dashboards)
SITE_COLORS = {
    "Pore": to_hex(MAGMA(0.22)),              # magma purple
    "Allosteric": to_hex(MAGMA(0.55)),        # magma pink
    "VSD": to_hex(MAGMA(0.68)),               # magma orange/coral
    "Undefined/other": to_hex(MAGMA(0.84)),   # light magma peach
}

# Triage outcome colors (harmonized with magma)
CONVERGED_TRIAGES = {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"}
TRIAGE_COLORS = {
    "DOMINANT_POSE": to_hex(MAGMA(0.24)),
    "DOMINANT_POSE_LOCAL": to_hex(MAGMA(0.42)),
    "BIMODAL_2_CLUSTERS": to_hex(MAGMA(0.58)),
    "SITE_CONVERGED_FLEXIBLE": to_hex(MAGMA(0.70)),
    "UNCONVERGED_NEEDS_MORE_SEEDS": to_hex(MAGMA(0.84)),
    "ALL_FILTERED_OUT": "#969696",
}

REMOVED_COLOR = "#969696"
MEMBRANE_HALF_THICKNESS_A = 15.0
COMMON_TOP_RADIUS_A = 80.0

CHANNEL_ORDER = ["Cav1.1", "Cav1.2", "Cav1.3", "Cav2.1", "Cav2.2", "Cav2.3", "Cav3.1", "Cav3.2", "Cav3.3"]


def apply_paper_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "savefig.dpi": 220,
    })


def display_channel(channel: str) -> str:
    m = re.search(r"([123]\.\d+)$", str(channel or ""))
    return rf"$\mathrm{{CaV}}_{{{m.group(1)}}}$" if m else str(channel)


def load_toxin_palette() -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / "data" / "master" / "unique_toxin_palette.csv")


def load_channel_overlays(channels: list[str] | None = None) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load membrane-aligned heavy-atom (top x/y, side x/z) projections per channel."""
    overlays: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for channel in channels or list(OPM_MAP.keys()):
        meta = OPM_MAP.get(channel, OPM_MAP["Cav1.2"])
        p = REPO_ROOT / "data" / "opm" / meta["file"]
        parsed = parse_pdb_fast(p)
        ca = parsed["ca_coords"].get(meta["chain"], {})
        ca_arr = np.asarray([ca[r] for r in sorted(ca)], dtype=float)
        # Center x, y at channel centroid; preserve membrane z=0 plane!
        origin = np.array([ca_arr[:, 0].mean(), ca_arr[:, 1].mean(), 0.0], dtype=float)
        heavy = parsed["heavy_coords"].get(meta["chain"], ca_arr) - origin
        overlays[channel] = {
            "top": (heavy[:, 0], heavy[:, 1]),
            "side": (heavy[:, 0], heavy[:, 2]),
        }
    return overlays


def add_channel_overlay(ax: plt.Axes, ref_xy: tuple[np.ndarray, np.ndarray], radius: float) -> None:
    """Draw the exact soft gray Gaussian contour silhouette from the full reference channel."""
    x_values, y_values = ref_xy
    if len(x_values) < 10:
        return
    histogram, x_edges, y_edges = np.histogram2d(
        x_values, y_values, bins=180, range=[[-radius, radius], [-radius, radius]],
    )
    density = gaussian_filter(histogram.T, sigma=2.4)
    maximum = float(density.max())
    if maximum <= 0:
        return
    x_centers = (x_edges[:-1] + x_edges[1:]) / 2
    y_centers = (y_edges[:-1] + y_edges[1:]) / 2
    grid_x, grid_y = np.meshgrid(x_centers, y_centers)
    levels = np.linspace(maximum * 0.06, maximum * 0.88, 7)
    fill_colors = ["#fbfbfb", "#f0f0f0", "#e4e4e4", "#d5d5d5", "#c6c6c6", "#b8b8b8"]
    ax.contourf(grid_x, grid_y, density, levels=levels, colors=fill_colors, alpha=0.82, zorder=1)
    ax.contour(grid_x, grid_y, density, levels=levels, colors="#969696", linewidths=0.55, alpha=0.9, zorder=2)


def vsd_label_anchors(ref_xy: tuple[np.ndarray, np.ndarray]) -> list[tuple[str, float, float]]:
    """Estimate the four peripheral VSD centers from the channel silhouette."""
    x_values = np.asarray(ref_xy[0], dtype=float)
    y_values = np.asarray(ref_xy[1], dtype=float)
    radial = np.hypot(x_values, y_values)
    if len(radial) < 20 or float(np.nanmax(radial)) <= 0:
        return []
    outer = float(np.nanpercentile(radial, 99.2))
    angles = np.arctan2(y_values, x_values)
    results = []
    for label, target_angle in (("VSD1", -np.pi / 2), ("VSD2", np.pi), ("VSD3", np.pi / 2), ("VSD4", 0.0)):
        delta = np.arctan2(np.sin(angles - target_angle), np.cos(angles - target_angle))
        keep = (np.abs(delta) <= np.deg2rad(35.0)) & (radial >= 0.35 * outer) & (radial <= 0.90 * outer)
        if not np.any(keep):
            continue
        results.append((label, float(np.mean(x_values[keep])), float(np.mean(y_values[keep]))))
    return results


def add_vsd_labels(
    ax: plt.Axes,
    ref_xy: tuple[np.ndarray, np.ndarray],
    axis_radius: float | None = None,
    fontsize: float = 7.0,
) -> None:
    """Place boxed VSD1–VSD4 tags in the four plot quadrants with leader lines."""
    x_values = np.asarray(ref_xy[0], dtype=float)
    y_values = np.asarray(ref_xy[1], dtype=float)
    radial = np.hypot(x_values, y_values)
    if len(radial) == 0:
        return
    outer = float(np.nanpercentile(radial, 99.2))
    radius = float(axis_radius) if axis_radius is not None else max(outer + 12.0, 60.0)
    corner = 0.70 * radius
    label_positions = {
        "VSD1": (-corner, -corner),
        "VSD2": (-corner, corner),
        "VSD3": (corner, corner),
        "VSD4": (corner, -corner),
    }
    alignments = {
        "VSD1": ("left", "bottom"),
        "VSD2": ("left", "top"),
        "VSD3": ("right", "top"),
        "VSD4": ("right", "bottom"),
    }
    for label, anchor_x, anchor_y in vsd_label_anchors(ref_xy):
        label_x, label_y = label_positions[label]
        ax.plot([anchor_x, label_x], [anchor_y, label_y], color="#666666", lw=0.65, alpha=0.9, zorder=3)
        ha, va = alignments[label]
        ax.text(
            label_x, label_y, label,
            ha=ha, va=va, fontsize=fontsize, color="#3f3f3f",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#8c8c8c", "lw": 0.55, "alpha": 0.94},
            zorder=7, clip_on=True,
        )


def add_vsd_side_labels(ax: plt.Axes, ref_xz: tuple[np.ndarray, np.ndarray], fontsize: float = 7.0) -> None:
    """Add lateral VSD2/VSD4 tags to the side projection."""
    x_values = np.asarray(ref_xz[0], dtype=float)
    if len(x_values) == 0:
        return
    outer_x = float(np.nanpercentile(np.abs(x_values), 99.2))
    label_x_abs = outer_x + 7.0
    anchors = {label: (ax_, az_) for label, ax_, az_ in vsd_label_anchors(ref_xz)}
    for label in ("VSD2", "VSD4"):
        if label not in anchors:
            continue
        anchor_x, anchor_z = anchors[label]
        side = -1.0 if label == "VSD2" else 1.0
        label_x = side * label_x_abs
        ax.plot([anchor_x, label_x], [anchor_z, anchor_z], color="#666666", lw=0.65, alpha=0.9, zorder=3)
        ax.text(
            label_x, anchor_z, label,
            ha="right" if side < 0 else "left", va="center",
            fontsize=fontsize, color="#3f3f3f",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#8c8c8c", "lw": 0.55, "alpha": 0.94},
            zorder=7, clip_on=False,
        )


def symmetric_limit(values: list[float], minimum: float = 35.0, pad: float = 12.0) -> float:
    finite = [abs(float(v)) for v in values if np.isfinite(float(v))]
    return max(minimum, min(135.0, (max(finite) if finite else minimum) + pad))


def view_limits(x_pts: list[float], y_pts: list[float], overlay: tuple[np.ndarray, np.ndarray], view: str) -> tuple[tuple[float, float], tuple[float, float]]:
    if view == "top":
        return (-COMMON_TOP_RADIUS_A, COMMON_TOP_RADIUS_A), (-COMMON_TOP_RADIUS_A, COMMON_TOP_RADIUS_A)
    x_rad = symmetric_limit(list(overlay[0]) + x_pts)
    y_rad = symmetric_limit(list(overlay[1]) + y_pts)
    radius = max(x_rad, y_rad)
    return (-radius, radius), (-radius, radius)


def style_channel_axis(ax: plt.Axes, title: str, xlabel: str, ylabel: str, xlim, ylim) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, color="#dedede", linewidth=0.55, alpha=0.65)
    ax.axhline(0, color="#777777", linewidth=0.55)
    ax.axvline(0, color="#777777", linewidth=0.55)
    ax.set_aspect("equal", adjustable="box")


def add_membrane_band(ax: plt.Axes, show_text: bool = False) -> None:
    ax.axhspan(-MEMBRANE_HALF_THICKNESS_A, MEMBRANE_HALF_THICKNESS_A, color="#e4e4e4", alpha=0.34, zorder=0)
    ax.axhline(MEMBRANE_HALF_THICKNESS_A, color="#777777", lw=0.7, ls="--", zorder=3)
    ax.axhline(-MEMBRANE_HALF_THICKNESS_A, color="#777777", lw=0.7, ls="--", zorder=3)
    if show_text:
        ax.text(0.02, 0.96, "extracellular (+z)", transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="#4c4c4c")
        ax.text(0.02, 0.04, "intracellular (−z)", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5, color="#4c4c4c")
