#!/usr/bin/env python3
"""Generate the updated 209-toxin CaV Toxin-Complex Modeling & Assessment Pipeline Sankey
directly from the live 2026-12-03 master (209 direct unique peptide toxins + 47 Tier-4 extras),
synced v5 analysis outputs (outputs/v5/), Wave 36-37 active manifest, and FlexPepDock summary.

Saves to:
  - outputs/v5/05_figures/overview/00a_complex_modeling_assessment_pipeline.{png,pdf}
  - /Users/ahernandezgonzalez/LabNotebook/26-12/CaV_ToX/figures/00a_complex_modeling_assessment_pipeline_209.{png,pdf}
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath

REPO_ROOT = Path(__file__).resolve().parents[2]
MASTER_CSV = REPO_ROOT / "data" / "master" / "Toxin_unique.csv"
V5_OUT = REPO_ROOT / "outputs" / "v5"
W36_MANIFEST = Path("/Users/ahernandezgonzalez/LabNotebook/26-12/CaV_ToX/data/boltz2x_new_35_mammalian_manifest.csv")
OUT_REPO = V5_OUT / "05_figures" / "overview" / "00a_complex_modeling_assessment_pipeline.png"
OUT_NB = Path("/Users/ahernandezgonzalez/LabNotebook/26-12/CaV_ToX/figures/00a_complex_modeling_assessment_pipeline_209.png")

MAGMA = plt.get_cmap("magma")
INK = to_hex(MAGMA(0.13))
MUTED = "#5d6876"


def magma_tint(pos: float, white_mix: float) -> str:
    rgba = MAGMA(pos)
    return to_hex(tuple(white_mix + (1.0 - white_mix) * v for v in rgba[:3]))


def load_live_209_counts() -> dict:
    tu = pd.read_csv(MASTER_CSV, low_memory=False)
    u = tu[tu["Counts as unique toxin?"].astype(str).str.startswith("Yes")].copy()
    u["toxin_id"] = u["Unique toxin ID"].astype(str).str.strip()

    is_t4 = u["Atlas tier"].astype(str).str.startswith("Tier 4")
    d209 = u[~is_t4].copy()
    n_t4 = int(is_t4.sum())
    n_all = len(d209)
    ids209 = set(d209["toxin_id"])

    # Column 2: Sequence
    seq_col = "Canonical sequence (1-letter)" if "Canonical sequence (1-letter)" in d209.columns else "Mature sequence"
    svals = d209[seq_col].astype(str).str.strip()
    is_x = svals.str.contains("X", case=False, na=False)
    is_comp = (~is_x) & (svals.str.len() > 0) & (svals != "nan")

    # Column 3: Literature Evidence
    ev = d209["Evidence subtype (paper)"].astype(str).str.strip()
    tss = d209["Toxin structure status"].astype(str)
    is_a1 = ev == "A1"
    is_a2 = ev == "A2"
    has_pdb = tss.str.contains("Direct experimental|Experimental PDB", case=False, na=False) & (~is_a1) & (~is_a2)
    is_struct = is_a1 | is_a2 | has_pdb

    # Exact cross-tab Col 2 -> Col 3
    n_comp_struct = int((is_comp & is_struct).sum())
    n_comp_toxfirst = int((is_comp & ~is_struct).sum())
    n_x_struct = int((is_x & is_struct).sum())
    n_x_toxfirst = int((is_x & ~is_struct).sum())

    # Column 4 & 5: Boltz2 v5 scored vs In-flight (W36-37) vs Queued/invert
    atlas = pd.read_csv(V5_OUT / "03_contacts_and_atlas" / "v5_atlas_master_table.csv", low_memory=False)
    qc = pd.read_csv(V5_OUT / "01_qc_and_geometry" / "model_qc_and_opm.csv", low_memory=False)
    a209 = atlas[atlas["toxin_id"].isin(ids209)].copy()
    q209 = qc[qc["toxin_id"].isin(ids209)].copy()

    tier_rank = {
        "DOMINANT_POSE": 5, "DOMINANT_POSE_LOCAL": 4, "BIMODAL_2_CLUSTERS": 3,
        "SITE_CONVERGED_FLEXIBLE": 2, "UNCONVERGED_NEEDS_MORE_SEEDS": 1, "ALL_FILTERED_OUT": 0,
    }
    best = {}
    for _, r in a209.iterrows():
        t = str(r["toxin_id"]).strip()
        st = str(r["triage_outcome"]).strip()
        if t not in best or tier_rank.get(st, -1) > tier_rank.get(best[t], -1):
            best[t] = st

    modeled_ids = set(best.keys())
    w36_ids = set()
    if W36_MANIFEST.exists():
        w36_df = pd.read_csv(W36_MANIFEST)
        w36_ids = (set(w36_df["Unique toxin ID"].astype(str).str.strip()) & ids209) - modeled_ids
    queued_ids = ids209 - modeled_ids - w36_ids

    struct_ids = set(d209.loc[is_struct, "toxin_id"])
    toxfirst_ids = ids209 - struct_ids

    # Exact cross-tab Col 3 -> Col 4
    n_struct_mod = len(struct_ids & modeled_ids)
    n_struct_inflight = len(struct_ids & w36_ids)
    n_struct_queued = len(struct_ids & queued_ids)
    n_tf_mod = len(toxfirst_ids & modeled_ids)
    n_tf_inflight = len(toxfirst_ids & w36_ids)
    n_tf_queued = len(toxfirst_ids & queued_ids)

    # Col 5: Pose Triage
    conv_cplx = a209[a209["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"])]
    n_dom_c = int(conv_cplx["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL"]).sum())
    n_bim_c = int((conv_cplx["triage_outcome"] == "BIMODAL_2_CLUSTERS").sum())
    n_poses = n_dom_c + 2 * n_bim_c

    conv_tox = {t for t, s in best.items() if tier_rank.get(s, -1) >= 3}
    site_tox = {t for t, s in best.items() if s == "SITE_CONVERGED_FLEXIBLE"}
    unconv_tox = {t for t, s in best.items() if s == "UNCONVERGED_NEEDS_MORE_SEEDS"}
    trbl_tox = {t for t, s in best.items() if s == "ALL_FILTERED_OUT"}

    # Col 6: FlexPepDock
    fpd = pd.read_csv(V5_OUT / "08_flexpepdock" / "flexpepdock_summary.csv", low_memory=False)
    fpd["med10_I_sc"] = pd.to_numeric(fpd["med10_I_sc"], errors="coerce")
    fpd["med10_rmsBB_if"] = pd.to_numeric(fpd["med10_rmsBB_if"], errors="coerce")
    fpd["is_strong"] = (fpd["med10_I_sc"] <= -40.0) & (fpd["med10_rmsBB_if"] <= 2.0)
    fsub = fpd[fpd["complex_id"].isin(set(conv_cplx["complex_id"]))].copy()

    tox_strong = set(fsub[fsub["is_strong"]]["toxin_id"]) & conv_tox
    tox_scored = set(fsub["toxin_id"]) & conv_tox
    tox_weak = tox_scored - tox_strong
    tox_pend = sorted(conv_tox - tox_scored)

    return {
        "n_all": n_all, "n_t4": n_t4,
        "n_comp": int(is_comp.sum()), "n_x": int(is_x.sum()),
        "n_struct": int(is_struct.sum()), "n_a1": int(is_a1.sum()), "n_a2": int(is_a2.sum()), "n_pdb": int(has_pdb.sum()),
        "n_toxfirst": int((~is_struct).sum()),
        "n_comp_struct": n_comp_struct, "n_comp_toxfirst": n_comp_toxfirst,
        "n_x_struct": n_x_struct, "n_x_toxfirst": n_x_toxfirst,
        "n_modeled": len(modeled_ids), "n_inflight": len(w36_ids), "n_queued": len(queued_ids),
        "n_models_total": len(q209), "n_constructs": len(a209),
        "n_struct_mod": n_struct_mod, "n_struct_inflight": n_struct_inflight, "n_struct_queued": n_struct_queued,
        "n_tf_mod": n_tf_mod, "n_tf_inflight": n_tf_inflight, "n_tf_queued": n_tf_queued,
        "n_conv": len(conv_tox), "n_conv_cplx": len(conv_cplx),
        "n_dom_c": n_dom_c, "n_bim_c": n_bim_c, "n_poses": n_poses,
        "n_site": len(site_tox), "n_unconv": len(unconv_tox), "n_trbl": len(trbl_tox),
        "fpd_poses_scored": len(fsub),
        "fpd_strong_tox": len(tox_strong),
        "fpd_strong_cplx": int(fsub[fsub["is_strong"]]["complex_id"].nunique()),
        "fpd_strong_poses": int(fsub["is_strong"].sum()),
        "fpd_weak_tox": len(tox_weak),
        "fpd_pend_tox": len(tox_pend),
        "fpd_pend_list": ", ".join(tox_pend),
    }


def main() -> None:
    c = load_live_209_counts()
    fig, ax = plt.subplots(figsize=(19.8, 8.9))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fig.suptitle(
        r"$\mathbf{Ca_V}$ Toxin–Complex Modeling & Assessment Pipeline",
        fontsize=22, fontweight="bold", color=INK, y=0.982,
    )
    ax.text(
        0.5, 0.942,
        f"Master (2026-12-03)  |  {c['n_all']} unique direct peptide toxins (+{c['n_t4']} Tier-4 extras)  →  "
        f"{c['n_modeled']} Boltz2 v5 scored ({c['n_models_total']:,} models, {c['n_constructs']} constructs) + {c['n_inflight']} active  →  "
        f"{c['n_conv']} pose-converged ({c['n_conv_cplx']} complexes)  →  Rosetta FlexPepDock",
        transform=ax.transAxes, ha="center", va="center", fontsize=10.3, color=MUTED,
    )

    xs = {"all": 0.040, "seq": 0.185, "route": 0.345, "boltz": 0.508, "conv": 0.665, "fpd": 0.822}
    scale = 0.00255  # 209 * 0.00255 = 0.533 height

    node_edge = "#5a5568"
    fill = {
        "all": magma_tint(0.14, 0.80),
        "seq_comp": magma_tint(0.24, 0.80),
        "seq_x": magma_tint(0.56, 0.72),
        "struct": magma_tint(0.36, 0.76),
        "toxfirst": magma_tint(0.50, 0.78),
        "modeled": magma_tint(0.62, 0.76),
        "inflight": "#d9e4f5",
        "queued": "#e4e6eb",
        "conv": magma_tint(0.75, 0.68),
        "site": magma_tint(0.84, 0.74),
        "unconv": "#e2e0e7",
        "trbl": "#d8dae0",
        "fpd_strong": magma_tint(0.80, 0.62),
        "fpd_weak": magma_tint(0.88, 0.76),
        "fpd_pend": "#d9e4f5",
    }

    def nh(count: int) -> float:
        if count <= 5:
            return 0.032
        return max(0.034, scale * count)

    def nw(count: int) -> float:
        return 0.028 if count >= 20 else 0.024

    nodes = {
        "all":        (xs["all"],   0.255, c["n_all"],        "Unique direct\npeptide toxins"),
        "seq_comp":   (xs["seq"],   0.295, c["n_comp"],       "Complete mature\nsequence"),
        "seq_x":      (xs["seq"],   0.185, c["n_x"],          "Partial (1–2 X)\n→ UNK"),
        "struct":     (xs["route"], 0.640, c["n_struct"],     f"Structure-based\n({c['n_a1']} A1 + {c['n_a2']} A2 + {c['n_pdb']} PDB)"),
        "toxfirst":   (xs["route"], 0.170, c["n_toxfirst"],   "Toxin-first / de novo\n(chain-A QC)"),
        "modeled":    (xs["boltz"], 0.460, c["n_modeled"],    f"Boltz2 v5 scored\n({c['n_constructs']} constructs)"),
        "inflight":   (xs["boltz"], 0.300, c["n_inflight"],   "Active on Hive\n(Waves 36–37)"),
        "queued":     (xs["boltz"], 0.115, c["n_queued"],     "Queued / invert.\n(non-mammalian)"),
        "conv":       (xs["conv"],  0.605, c["n_conv"],       f"Pose-converged\n{c['n_conv']} unique toxins\n{c['n_conv_cplx']} complexes"),
        "site":       (xs["conv"],  0.470, c["n_site"],       "Site-only / flexible"),
        "unconv":     (xs["conv"],  0.320, c["n_unconv"],     "Unconverged\n(sampling / rescue)"),
        "trbl":       (xs["conv"],  0.240, c["n_trbl"],       "Troubleshooting\n(0 retained)"),
        "fpd_strong": (xs["fpd"],   0.690, c["fpd_strong_tox"], f"Strong Rosetta funnel\n(I_sc ≤ −40, rmsBB ≤ 2 Å)\n{c['fpd_strong_cplx']} complexes · {c['fpd_strong_poses']} poses"),
        "fpd_weak":   (xs["fpd"],   0.575, c["fpd_weak_tox"], "Moderate / loose funnel\n(I_sc > −40 or rmsBB > 2 Å)\nreview / off-target"),
        "fpd_pend":   (xs["fpd"],   0.495, c["fpd_pend_tox"], f"Pending FlexPepDock\n({c['fpd_pend_list']})"),
    }

    c_purp = to_hex(MAGMA(0.28))
    c_pink = to_hex(MAGMA(0.55))
    c_coral = to_hex(MAGMA(0.70))
    c_amber = to_hex(MAGMA(0.84))
    c_strong = to_hex(MAGMA(0.80))
    c_gray = "#9ca3af"
    c_blue = "#9ecae1"

    flows = [
        ("all", "seq_comp", c["n_comp"], c_purp, 0.0, 0.42, 1),
        ("all", "seq_x", c["n_x"], c_pink, 0.008, 0.56, 2),

        ("seq_comp", "struct", c["n_comp_struct"], c_purp, 0.0, 0.42, 1),
        ("seq_comp", "toxfirst", c["n_comp_toxfirst"], c_pink, 0.0, 0.36, 1),
        ("seq_x", "struct", c["n_x_struct"], c_pink, 0.006, 0.55, 2),
        ("seq_x", "toxfirst", c["n_x_toxfirst"], c_pink, 0.008, 0.55, 2),

        ("struct", "modeled", c["n_struct_mod"], c_coral, 0.0, 0.42, 1),
        ("struct", "inflight", c["n_struct_inflight"], c_blue, 0.005, 0.55, 2),
        ("struct", "queued", c["n_struct_queued"], c_gray, 0.005, 0.35, 1),
        ("toxfirst", "modeled", c["n_tf_mod"], c_coral, 0.0, 0.36, 1),
        ("toxfirst", "inflight", c["n_tf_inflight"], c_blue, 0.0, 0.48, 2),
        ("toxfirst", "queued", c["n_tf_queued"], c_gray, 0.0, 0.34, 1),

        ("modeled", "conv", c["n_conv"], c_amber, 0.0, 0.50, 2),
        ("modeled", "site", c["n_site"], c_amber, 0.0, 0.36, 1),
        ("modeled", "unconv", c["n_unconv"], c_gray, 0.0, 0.34, 1),
        ("modeled", "trbl", c["n_trbl"], c_gray, 0.006, 0.40, 1),

        ("conv", "fpd_strong", c["fpd_strong_tox"], c_strong, 0.0, 0.54, 2),
        ("conv", "fpd_weak", c["fpd_weak_tox"], c_amber, 0.0, 0.42, 1),
        ("conv", "fpd_pend", c["fpd_pend_tox"], c_blue, 0.008, 0.55, 2),
    ]

    def draw_link(src: str, dst: str, val: int, src_off: float, dst_off: float, color: str,
                  *, min_thick: float = 0.0, alpha: float = 0.45, z: int = 1) -> None:
        if val <= 0:
            return
        sx, sy, sc, _ = nodes[src]
        tx, ty, tc, _ = nodes[dst]
        sh, th = nh(sc), nh(tc)
        sw = nw(sc)
        thick = max(min_thick, scale * val)
        s_top = sy + sh - src_off
        s_bot = s_top - thick
        t_top = ty + th - dst_off
        t_bot = t_top - thick
        x0, x1 = sx + sw, tx
        dx = x1 - x0
        path = MplPath(
            [(x0, s_top), (x0 + 0.36 * dx, s_top), (x1 - 0.36 * dx, t_top), (x1, t_top),
             (x1, t_bot), (x1 - 0.36 * dx, t_bot), (x0 + 0.36 * dx, s_bot), (x0, s_bot), (x0, s_top)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY],
        )
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, transform=ax.transAxes, zorder=z))

    src_used = {k: 0.0 for k in nodes}
    dst_used = {k: 0.0 for k in nodes}
    for k in ("seq_x", "trbl", "fpd_pend"):
        cv = nodes[k][2]
        eff = max(0.008, scale * cv)
        off = max(0.0, (nh(cv) - eff) / 2.0)
        src_used[k] = off
        dst_used[k] = off

    for s, d, v, col, mth, alp, z in flows:
        if v <= 0:
            continue
        draw_link(s, d, v, src_used[s], dst_used[d], col, min_thick=mth, alpha=alp, z=z)
        src_used[s] += max(mth if nodes[s][2] <= 5 else 0.0, scale * v)
        dst_used[d] += max(mth if nodes[d][2] <= 5 else 0.0, scale * v)

    # Stage headers (dark purple INK, matching title)
    for xh, htxt in [
        (xs["all"] + 0.014, "1. Unique Catalog"),
        (xs["seq"] + 0.014, "2. Sequence"),
        (xs["route"] + 0.014, "3. Literature Evidence"),
        (xs["boltz"] + 0.014, "4. Boltz2 Modeling"),
        (xs["conv"] + 0.014, "5. Pose Triage"),
        (xs["fpd"] + 0.014, "6. FlexPepDock"),
    ]:
        ax.text(xh, 0.892, htxt, transform=ax.transAxes, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=INK)

    right_lbls = {"fpd_strong", "fpd_weak", "fpd_pend", "site", "unconv", "trbl", "inflight", "queued"}
    for key, (x, y, count, label) in nodes.items():
        h = nh(count)
        w = nw(count)
        is_hi = key in {"conv", "fpd_strong"}
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor=fill[key], edgecolor=INK if key == "fpd_strong" else node_edge,
            linewidth=1.5 if key == "fpd_strong" else (1.15 if is_hi else 0.85),
            transform=ax.transAxes, zorder=3,
        ))
        fsize = 8.3 if key in right_lbls or key == "seq_x" else 9.2
        if key in right_lbls:
            lx, ly, ha, va = x + w + 0.010, y + h / 2, "left", "center"
        else:
            lx, ly, ha, va = x + w / 2, y + h + 0.012, "center", "bottom"
        ax.text(
            lx, ly, label, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fsize, fontweight="bold",
            color=MUTED if key in {"queued", "trbl"} else INK,
            zorder=4,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.84) if key in right_lbls else None,
        )
        ax.text(
            x + w / 2, y + h / 2, f"{count}", transform=ax.transAxes,
            ha="center", va="center", fontsize=8.9, fontweight="bold",
            color=INK, zorder=4,
        )

    # Badges
    ax.text(
        xs["fpd"] + 0.014, 0.835,
        f"FlexPepDock scored: {c['fpd_poses_scored']}/{c['n_poses']} poses",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.3, fontweight="bold",
        color=INK, zorder=5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=magma_tint(0.80, 0.88), edgecolor=INK, linewidth=0.9),
    )
    ax.text(
        xs["conv"] + 0.014, 0.580,
        f"{c['n_dom_c']} Dom + {c['n_bim_c']} Bimod complexes\n{c['n_poses']} proposed poses",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold",
        color=INK, zorder=5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=node_edge, linewidth=0.8, alpha=0.92),
    )

    ax.text(
        0.5, 0.016,
        f"Direct unique peptide toxins = {c['n_all']} (Tiers 1a+1b+2+3; +{c['n_t4']} Tier-4 family-level inference extras kept separate; 3 duplicates/non-venom excluded). "
        f"Currently {c['n_modeled']} scored in Boltz2 v5 ({c['n_models_total']:,} models, {c['n_constructs']} constructs) + {c['n_inflight']} active in Waves 36–37. "
        f"FlexPepDock: strong funnel = I_sc ≤ −40 REU and rmsBB ≤ 2.0 Å.",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.6, color=MUTED,
    )

    for out_p in [OUT_REPO, OUT_NB]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=240, bbox_inches="tight", facecolor="white", transparent=False)
        fig.savefig(out_p.with_suffix(".pdf"), dpi=240, bbox_inches="tight", facecolor="white", transparent=False)
    plt.close(fig)
    print("Saved 209-toxin pipeline Sankey to:")
    print(" ", OUT_REPO)
    print(" ", OUT_NB)


if __name__ == "__main__":
    main()
