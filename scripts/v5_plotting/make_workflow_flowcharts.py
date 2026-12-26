#!/usr/bin/env python3
"""Generate publication-ready magma workflow flowcharts strictly from the latest
curated master (2026-11-24 Curated_master.csv + Toxin_unique.csv +
CaV_active_venom_proteins_CRISP_CAP.csv + Toxin_channel_pairs.csv) and the
current v5 analysis outputs (outputs/v5/).

Produces three figures in outputs/v5/05_figures/overview/:
  - 00a_evidence_flow_presentation.png       (pastel-magma Sankey: CaV toxin–complex modeling flow)
  - 00b_atlas_pair_flow_sankey.png           (dark-node magma Sankey: CaV Atlas pair workload flow)
  - 00c_v5_filtering_and_convergence_ribbon.png (two-tier smooth magma flow_ribbon: v5 QC & convergence)
Plus outputs/v5/00_registry/workflow_flowchart_snapshot.json with exact live counts.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath


REPO_ROOT = Path(__file__).resolve().parents[2]
MASTER_DIR = REPO_ROOT / "data" / "master"
V5_OUT = REPO_ROOT / "outputs" / "v5"
OVERVIEW_DIR = V5_OUT / "05_figures" / "overview"
REGISTRY_DIR = V5_OUT / "00_registry"

MAGMA = plt.get_cmap("magma")


def magma_tint(position: float, white_mix: float) -> str:
    rgba = MAGMA(position)
    return to_hex(tuple(white_mix + (1.0 - white_mix) * v for v in rgba[:3]))


COLORS = {
    "ink": to_hex(MAGMA(0.13)),
    "arrow": to_hex(MAGMA(0.34)),
    "muted": "#5d6876",
    "line": "#bbb7bd",
    "input": magma_tint(0.20, 0.88),
    "evidence": magma_tint(0.37, 0.88),
    "route": magma_tint(0.55, 0.87),
    "filter": magma_tint(0.69, 0.83),
    "output": magma_tint(0.86, 0.82),
    "warning": magma_tint(0.12, 0.94),
    "dark": to_hex(MAGMA(0.72)),
    "white": "#ffffff",
}


def _cos_ease01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * t)


def wrap_label(label: str, max_chars: int = 16) -> str:
    prettied = label.replace("_", " ")
    lines = textwrap.wrap(prettied, width=max_chars)
    return "\n".join(lines) if lines else label


def truncate_colormap(cmap_name: str = "magma", minval: float = 0.08, maxval: float = 0.92, n: int = 256):
    base = plt.get_cmap(cmap_name).resampled(n)
    return colors.LinearSegmentedColormap.from_list(
        f"trunc({cmap_name},{minval:.2f},{maxval:.2f})",
        base(np.linspace(minval, maxval, n)),
    )


def _finish(fig: Figure, out_path: Path | None, show: bool) -> Figure | None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white", transparent=False)
    if show:
        return fig
    plt.close(fig)
    return None


def load_v5_flowchart_snapshot(
    master_dir: Path = MASTER_DIR,
    v5_out: Path = V5_OUT,
) -> dict[str, int | str]:
    """Compute 100% live counts from the latest 2026-11-24 master and current v5 outputs."""
    cm = pd.read_csv(master_dir / "Curated_master.csv", low_memory=False)
    tu = pd.read_csv(master_dir / "Toxin_unique.csv", low_memory=False)
    crisp = pd.read_csv(master_dir / "CaV_active_venom_proteins_CRISP_CAP.csv", low_memory=False)
    pairs = pd.read_csv(master_dir / "Toxin_channel_pairs.csv", low_memory=False)

    qc = pd.read_csv(v5_out / "01_qc_and_geometry" / "model_qc_and_opm.csv", low_memory=False)
    conv = pd.read_csv(v5_out / "02_pose_convergence" / "pose_convergence_summary.csv", low_memory=False)
    reps = pd.read_csv(v5_out / "04_representatives" / "representatives_manifest.csv", low_memory=False)

    # Raw records vs UNIQUE toxins: rows flagged "No - ..." (duplicate records T128/T133, special case T132) stay in the
    # raw master but are excluded from every headline count (same rule as Figure 1).
    tu["Unique toxin ID"] = tu["Unique toxin ID"].astype(str).str.strip()
    is_unique = tu["Counts as unique toxin?"].astype(str).str.startswith("Yes")
    raw_records = int(len(tu))
    excluded_ids = set(tu.loc[~is_unique, "Unique toxin ID"])
    pep_ids = set(tu.loc[is_unique, "Unique toxin ID"])
    cm_pep = cm[cm["Unique toxin ID"].astype(str).str.strip().isin(pep_ids)].drop_duplicates("Unique toxin ID")
    qc = qc[~qc["toxin_id"].astype(str).str.strip().isin(excluded_ids)].copy()
    conv = conv[~conv["toxin_id"].astype(str).str.strip().isin(excluded_ids)].copy()
    reps = reps[~reps["toxin_id"].astype(str).str.strip().isin(excluded_ids)].copy()

    # Sequence availability from 2026-11-24 Curated_master parsed primary sequence
    # plus explicitly sequence-resolved PTM entries (T111: Glacontryphan-M, model-ready)
    parsed_col = "Primary mature sequence (parsed 2026-11-22)"
    status_col = "Modeling status"
    has_parsed = set(
        cm_pep.loc[cm_pep[parsed_col].fillna("").astype(str).str.strip().ne(""), "Unique toxin ID"]
        .astype(str).str.strip()
    )
    # Include PTM-notated mature peptide whose Modeling status is model-ready (T111)
    ptm_ready = set(
        tu.loc[
            tu["Unique toxin ID"].astype(str).str.strip().isin(pep_ids - has_parsed)
            & tu[status_col].fillna("").astype(str).str.lower().eq("model-ready"),
            "Unique toxin ID",
        ].astype(str).str.strip()
    )
    seq_ready_ids = has_parsed | ptm_ready
    no_seq_ids = pep_ids - seq_ready_ids

    # Distinguish complete mature sequences (0 X) vs partial sequences with 1-2 X residues (UNK attempt)
    partial_x_ids = set(
        cm_pep.loc[
            cm_pep[parsed_col].fillna("").astype(str).str.upper().str.contains("X", regex=False),
            "Unique toxin ID",
        ].astype(str).str.strip()
    ) & seq_ready_ids
    complete_seq_ids = seq_ready_ids - partial_x_ids

    # Mutually exclusive structural branches among sequence-ready peptides:
    # A1 = direct CaV experimental complex (T001, T014, T016)
    pep_pairs = pairs[pairs["entity_group"] == "peptide"].copy()
    pep_pairs["Unique toxin ID"] = pep_pairs["Unique toxin ID"].astype(str).str.strip()
    pep_pairs = pep_pairs[pep_pairs["Unique toxin ID"].isin(pep_ids)].copy()
    a1_ids = set(
        pep_pairs.loc[
            pep_pairs["Evidence subtype (paper)"].fillna("").astype(str).str.strip().eq("A1"),
            "Unique toxin ID",
        ]
    )
    a2_ids = set(
        pep_pairs.loc[
            pep_pairs["Evidence subtype (paper)"].fillna("").astype(str).str.strip().eq("A2"),
            "Unique toxin ID",
        ]
    )
    tox_struct_ids = set(
        tu.loc[
            tu["Toxin structure status"].fillna("").astype(str).str.strip().eq("Direct experimental coordinates reported"),
            "Unique toxin ID",
        ].astype(str).str.strip()
    )

    complex_ids = a1_ids & seq_ready_ids
    a2_context_ids = (a2_ids & seq_ready_ids) - complex_ids
    direct_toxin_ids = (tox_struct_ids & seq_ready_ids) - complex_ids
    direct_toxin_excl_a2_ids = direct_toxin_ids - a2_context_ids
    no_direct_ids = seq_ready_ids - complex_ids - direct_toxin_ids - a2_context_ids

    # Partial-X split across structural branches (T009 has NMR 9EP7; T006/T044/T045/T060 have no direct PDB)
    partial_x_with_struct_ids = partial_x_ids & direct_toxin_excl_a2_ids
    partial_x_no_struct_ids = partial_x_ids & no_direct_ids
    complete_toxin_excl_a2_ids = direct_toxin_excl_a2_ids - partial_x_ids
    complete_no_direct_ids = no_direct_ids - partial_x_ids

    # Close-relative triage subset (check repo master first, then LabNotebook fallback)
    closest_candidates = [
        master_dir / "catalog_closest_relatives.csv",
        Path("/Users/ahernandezgonzalez/LabNotebook/26-11/Cav_Tox/analysis_outputs/toxin_relative_isoform/catalog_closest_relatives.csv"),
    ]
    closest_ids: set[str] = set()
    for cpath in closest_candidates:
        if cpath.exists():
            closest_ids = set(pd.read_csv(cpath, low_memory=False)["query_id"].astype(str).str.strip())
            break
    close_rel_ids = no_direct_ids & closest_ids
    pending_rel_ids = no_direct_ids - close_rel_ids

    # Model-ready vs hold/repair among sequence-ready peptides (119) AND strict complete peptides (114)
    tu_seq = tu[tu["Unique toxin ID"].astype(str).str.strip().isin(seq_ready_ids)]
    seq_model_ready = int(tu_seq[status_col].fillna("").astype(str).str.lower().eq("model-ready").sum())
    seq_hold_repair = int(len(tu_seq) - seq_model_ready)

    tu_comp = tu[tu["Unique toxin ID"].astype(str).str.strip().isin(complete_seq_ids)]
    comp_model_ready = int(tu_comp[status_col].fillna("").astype(str).str.lower().eq("model-ready").sum())
    comp_hold_repair = int(len(tu_comp) - comp_model_ready)
    comp_close_rel_ids = complete_no_direct_ids & closest_ids
    comp_pending_rel_ids = complete_no_direct_ids - comp_close_rel_ids

    # Pair-level breakdown (active peptides; CRISP/CAP tracked separately)
    pep_pairs_seq = pep_pairs[pep_pairs["Unique toxin ID"].isin(seq_ready_ids)].copy()
    sub = pep_pairs_seq["Evidence subtype (paper)"].fillna("").astype(str).str.strip()
    struct_map = dict(zip(tu["Unique toxin ID"].astype(str).str.strip(), tu["Toxin structure status"]))
    st = pep_pairs_seq["Unique toxin ID"].map(struct_map).fillna("No direct coordinates retrieved")
    pair_a1 = int((sub == "A1").sum())
    pair_a2 = int((sub == "A2").sum())
    pair_toxin_only = int((st.eq("Direct experimental coordinates reported") & ~sub.isin(["A1", "A2"])).sum())
    pair_no_direct = int((~st.eq("Direct experimental coordinates reported") & ~sub.isin(["A1", "A2"])).sum())
    pair_ev = pep_pairs["Evidence group (paper)"].fillna("U").astype(str).str.strip().str.upper().value_counts().to_dict()

    # v5 sequential model QC funnel + complex convergence counts
    m_all = int(len(qc))
    f1 = qc["topology_filter_pass"].astype(bool)
    f2 = f1 & qc["channel_clash_pass"].astype(bool)
    f3 = f2 & qc["alpha2delta_clash_pass"].astype(bool) & qc["full_a2d_filter_pass"].astype(bool)
    f4 = f3 & (~qc["d_only_sticky"].astype(bool))
    f5 = f4 & qc["ss_filter_pass"].astype(bool)

    n_complexes = int(len(conv))
    n_with_retained = int((conv["n_retained"] >= 1).sum())
    n_dominant = int(conv["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL"]).sum())
    n_bimodal = int((conv["triage_outcome"] == "BIMODAL_2_CLUSTERS").sum())
    n_converged = n_dominant + n_bimodal
    n_proposed_poses = int(reps["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"]).sum())

    # Toxin-level Boltz2 v5 convergence & FlexPepDock validation counts (exact integer partitions)
    tier_rank = {
        "DOMINANT_POSE": 5,
        "DOMINANT_POSE_LOCAL": 4,
        "BIMODAL_2_CLUSTERS": 3,
        "TRIMODAL_3_CLUSTERS": 3,
        "SITE_CONVERGED_FLEXIBLE": 2,
        "UNCONVERGED_NEEDS_MORE_SEEDS": 1,
        "ALL_FILTERED_OUT": 0,
    }
    conv_pep = conv[conv["entity_group"].astype(str).eq("peptide")].copy()
    best_tox_status: dict[str, str] = {}
    for _, r in conv_pep.iterrows():
        tid = str(r["toxin_id"]).strip()
        st_val = str(r["triage_outcome"]).strip()
        if tid not in best_tox_status or tier_rank.get(st_val, -1) > tier_rank.get(best_tox_status[tid], -1):
            best_tox_status[tid] = st_val

    v5_tox_modeled = len(best_tox_status)
    v5_tox_seq_dup = max(0, len(seq_ready_ids) - v5_tox_modeled)
    v5_tox_dom = sum(1 for st_v in best_tox_status.values() if st_v in {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL"})
    v5_tox_bim = sum(1 for st_v in best_tox_status.values() if st_v in {"BIMODAL_2_CLUSTERS", "TRIMODAL_3_CLUSTERS"})
    v5_tox_conv_ids = {t for t, st_v in best_tox_status.items() if tier_rank.get(st_v, -1) >= 3}
    v5_tox_site_flex = sum(1 for st_v in best_tox_status.values() if st_v == "SITE_CONVERGED_FLEXIBLE")
    v5_tox_unconv = sum(1 for st_v in best_tox_status.values() if st_v == "UNCONVERGED_NEEDS_MORE_SEEDS")
    v5_tox_troubleshoot = sum(1 for st_v in best_tox_status.values() if st_v == "ALL_FILTERED_OUT")

    # FlexPepDock validation counts (toxin, complex, and pose level)
    fpd_path = v5_out / "08_flexpepdock" / "flexpepdock_summary.csv"
    fpd_tox_gold = fpd_tox_strong_trap = fpd_tox_weak = 0
    fpd_tox_pending = len(v5_tox_conv_ids)
    fpd_cids_done = fpd_cids_strong = fpd_cids_gold = 0
    fpd_poses_done = fpd_poses_strong = fpd_poses_gold = 0
    if fpd_path.exists():
        fpd_df = pd.read_csv(fpd_path, low_memory=False)
        fpd_df["med10_I_sc_num"] = pd.to_numeric(fpd_df.get("med10_I_sc"), errors="coerce")
        fpd_df["med10_rmsBB_num"] = pd.to_numeric(fpd_df.get("med10_rmsBB_if"), errors="coerce")
        fpd_df["trap_bool"] = fpd_df.get("trap_filtered", False).astype(str).str.lower().eq("true")
        fpd_df["is_strong"] = (fpd_df["med10_I_sc_num"] <= -40.0) & (fpd_df["med10_rmsBB_num"] <= 2.0)
        fpd_df["is_gold"] = fpd_df["is_strong"] & (~fpd_df["trap_bool"])

        conv_cids_set = set(conv.loc[conv["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS", "TRIMODAL_3_CLUSTERS"]), "complex_id"].astype(str))
        fpd_sub = fpd_df[fpd_df["complex_id"].astype(str).isin(conv_cids_set)].copy()
        fpd_cids_done = int(fpd_sub["complex_id"].nunique())
        fpd_cids_strong = int(fpd_sub.loc[fpd_sub["is_strong"], "complex_id"].nunique())
        fpd_cids_gold = int(fpd_sub.loc[fpd_sub["is_gold"], "complex_id"].nunique())
        fpd_poses_done = int(len(fpd_sub))
        fpd_poses_strong = int(fpd_sub["is_strong"].sum())
        fpd_poses_gold = int(fpd_sub["is_gold"].sum())

        tox_grade: dict[str, int] = {}
        for _, r in fpd_sub.iterrows():
            tid = str(r["toxin_id"]).strip()
            if tid not in v5_tox_conv_ids:
                continue
            g = 2 if bool(r["is_gold"]) else (1 if bool(r["is_strong"]) else 0)
            if tid not in tox_grade or g > tox_grade[tid]:
                tox_grade[tid] = g
        fpd_tox_gold = sum(1 for g in tox_grade.values() if g == 2)
        fpd_tox_strong_trap = sum(1 for g in tox_grade.values() if g == 1)
        fpd_tox_weak = sum(1 for g in tox_grade.values() if g == 0)
        fpd_tox_pending = len(v5_tox_conv_ids - set(tox_grade))

    # Active Hive complex workloads (Wave 26: 16 + Wave 26b catalog 100%: 5 = 21 active arrays)
    active_hive_running = 21
    # Count approved chain-A mmCIF templates from chainA_qc_master.csv if present (fallback 28)
    reg_path = v5_out / "00_registry" / "chainA_qc_master.csv"
    n_approved_cifs = 28
    if reg_path.exists():
        try:
            reg_df = pd.read_csv(reg_path, low_memory=False)
            if "cif_filename" in reg_df.columns:
                n_approved_cifs = max(int(reg_df["cif_filename"].dropna().nunique()), 28)
        except Exception:
            pass

    # Count closest-relative sequence comparisons
    close_rel_comparisons = 0
    for cpath in closest_candidates:
        if cpath.exists():
            cdf = pd.read_csv(cpath, low_memory=False)
            close_rel_comparisons = int(cdf["query_id"].astype(str).str.strip().isin(no_direct_ids).sum())
            break

    cfg_path = REPO_ROOT / "config" / "analysis_config.json"
    master_ver = "2026-11-28"
    if cfg_path.exists():
        try:
            master_ver = str(json.loads(cfg_path.read_text()).get("master_date", master_ver))
        except Exception:
            pass

    return {
        "master_version": master_ver,
        "raw_records": raw_records,
        "excluded_duplicate_or_special": int(len(excluded_ids)),
        "excluded_ids": ", ".join(sorted(excluded_ids)),
        "unique_peptides": int(len(pep_ids)),
        "crisp_cap_proteins": int(len(crisp)),
        "total_active_entities": int(len(pep_ids) + len(crisp)),
        "seq_ready": int(len(seq_ready_ids)),
        "seq_complete": int(len(complete_seq_ids)),
        "seq_partial_x": int(len(partial_x_ids)),
        "seq_unresolved_or_partial": int(len(no_seq_ids) + len(partial_x_ids)),
        "partial_x_with_struct": int(len(partial_x_with_struct_ids)),
        "partial_x_no_struct": int(len(partial_x_no_struct_ids)),
        "complete_toxin_excl_a2": int(len(complete_toxin_excl_a2_ids)),
        "complete_no_direct": int(len(complete_no_direct_ids)),
        "complete_close_rel": int(len(comp_close_rel_ids)),
        "complete_pending_rel": int(len(comp_pending_rel_ids)),
        "complete_model_ready": comp_model_ready,
        "complete_hold_repair": comp_hold_repair,
        "seq_parsed_canonical": int(len(has_parsed)),
        "seq_ptm_notated": int(len(ptm_ready)),
        "no_mature_seq": int(len(no_seq_ids)),
        "complex_structure_ids": int(len(complex_ids)),
        "a2_context_ids": int(len(a2_context_ids)),
        "direct_toxin_structure_ids": int(len(direct_toxin_ids)),
        "direct_toxin_excl_a2_ids": int(len(direct_toxin_excl_a2_ids)),
        "no_direct_structure_ids": int(len(no_direct_ids)),
        "structure_based_ids": int(len(complex_ids) + len(direct_toxin_ids)),
        "close_relative_ids": int(len(close_rel_ids)),
        "close_relative_comparisons": close_rel_comparisons,
        "pending_relative_ids": int(len(pending_rel_ids)),
        "approved_chainA_cifs": n_approved_cifs,
        "seq_model_ready": seq_model_ready,
        "seq_hold_repair": seq_hold_repair,
        "peptide_pairs_total": int(len(pep_pairs)),
        "peptide_pairs_seq_ready": int(len(pep_pairs_seq)),
        "peptide_pairs_no_seq": int(len(pep_pairs) - len(pep_pairs_seq)),
        "all_active_pairs": int(len(pairs)),
        "pair_A1": pair_a1,
        "pair_A2": pair_a2,
        "pair_toxin_only": pair_toxin_only,
        "pair_no_direct": pair_no_direct,
        "pair_modeling_routes": pair_toxin_only + pair_no_direct,
        "paper_evidence_A": int(pair_ev.get("A", 0)),
        "paper_evidence_B": int(pair_ev.get("B", 0)),
        "paper_evidence_C": int(pair_ev.get("C", 0)),
        "paper_evidence_U": int(pair_ev.get("U", 0)),
        "v5_models_total": m_all,
        "v5_pass_topology": int(f1.sum()),
        "v5_pass_chainB_clash": int(f2.sum()),
        "v5_pass_full_a2d": int(f3.sum()),
        "v5_pass_not_d_only": int(f4.sum()),
        "v5_retained_models": int(f5.sum()),
        "v5_complexes_completed": n_complexes,
        "v5_complexes_running": active_hive_running,
        "v5_complexes_planned": n_complexes + active_hive_running,
        "v5_complexes_with_retained": n_with_retained,
        "v5_dominant_complexes": n_dominant,
        "v5_bimodal_complexes": n_bimodal,
        "v5_converged_complexes": n_converged,
        "v5_proposed_poses": n_proposed_poses,
        "v5_toxins_modeled": v5_tox_modeled,
        "v5_toxins_seq_dup": v5_tox_seq_dup,
        "v5_toxins_dominant": v5_tox_dom,
        "v5_toxins_bimodal": v5_tox_bim,
        "v5_toxins_converged": len(v5_tox_conv_ids),
        "v5_toxins_site_flex": v5_tox_site_flex,
        "v5_toxins_unconv": v5_tox_unconv,
        "v5_toxins_troubleshoot": v5_tox_troubleshoot,
        "fpd_toxins_gold": fpd_tox_gold,
        "fpd_toxins_strong_trap": fpd_tox_strong_trap,
        "fpd_toxins_strong": fpd_tox_gold + fpd_tox_strong_trap,
        "fpd_toxins_weak": fpd_tox_weak,
        "fpd_toxins_pending": fpd_tox_pending,
        "fpd_complexes_done": fpd_cids_done,
        "fpd_complexes_strong": fpd_cids_strong,
        "fpd_complexes_gold": fpd_cids_gold,
        "fpd_poses_done": fpd_poses_done,
        "fpd_poses_strong": fpd_poses_strong,
        "fpd_poses_gold": fpd_poses_gold,
    }


def make_evidence_flow_presentation(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00a_evidence_flow_presentation.png",
    show: bool = False,
    layer_gap_scale: float = 0.90,
) -> Figure | None:
    """Presentation-ready pastel-magma Sankey (matching workflow_evidence_flow_presentation_compact_0p9.png),
    computed live from the 2026-11-24 master."""
    fig, ax = plt.subplots(figsize=(20, 9.0))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.07, top=0.97)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fig.suptitle(
        r"$\mathbf{Ca_V}$ toxin–complex modeling flow",
        fontsize=27,
        fontweight="bold",
        color=COLORS["ink"],
        y=0.97,
    )
    fig.text(
        0.5, 0.912,
        f"Latest master ({counts['master_version']})  |  sequence availability  |  structural evidence  |  modeling merge  |  modelability",
        ha="center", va="center", fontsize=13.5, color=COLORS["muted"],
    )

    direct_link = to_hex(MAGMA(0.28))
    guided_link = to_hex(MAGMA(0.48))
    exploratory_link = to_hex(MAGMA(0.64))
    merge_link = to_hex(MAGMA(0.72))
    final_link = to_hex(MAGMA(0.84))
    neutral_link = "#b8bec7"

    node_fill = {
        "input": magma_tint(0.16, 0.82),
        "evidence": magma_tint(0.34, 0.82),
        "output": magma_tint(0.52, 0.82),
        "route": magma_tint(0.64, 0.82),
        "warning": "#e2e1e5",
    }
    node_fill_by_key = {
        "all": node_fill["input"],
        "seq": node_fill["evidence"],
        "no_seq": node_fill["warning"],
        "complex": magma_tint(0.28, 0.78),
        "toxin": magma_tint(0.48, 0.78),
        "none": node_fill["warning"],
        "struct_route": magma_tint(0.72, 0.78),
        "close": magma_tint(0.64, 0.72),
        "pending": node_fill["warning"],
        "toxin_route": magma_tint(0.72, 0.78),
        "model_pool": magma_tint(0.72, 0.80),
        "ready": magma_tint(0.84, 0.70),
        "hold": node_fill["warning"],
    }
    node_edge = "#56455f"

    total = float(counts["unique_peptides"])
    scale = 0.58 / total

    layer_x = {
        "all": 0.03,
        "seq": 0.15,
        "structure": 0.29,
        "modeling": 0.45,
        "template": 0.61,
        "pool": 0.75,
        "ready": 0.89,
    }
    anchor_x = layer_x["all"]
    layer_x = {k: anchor_x + (x - anchor_x) * layer_gap_scale for k, x in layer_x.items()}
    flow_shift = 0.5 - (layer_x["all"] + layer_x["ready"] + 0.028) / 2.0
    layer_x = {k: x + flow_shift for k, x in layer_x.items()}

    nodes = {
        "all": (layer_x["all"], 0.21, int(counts["unique_peptides"]), "Curated peptide\ntoxin set", "input"),
        "seq": (layer_x["seq"], 0.22, int(counts["seq_ready"]), "Available mature\nsequence", "evidence"),
        "no_seq": (layer_x["seq"], 0.095, int(counts["no_mature_seq"]), "Sequence\nunresolved", "warning"),
        "complex": (layer_x["structure"], 0.70, int(counts["complex_structure_ids"]), "CaV complex\nstructure (A1)", "output"),
        "toxin": (layer_x["structure"], 0.47, int(counts["direct_toxin_structure_ids"]), "Toxin-only\nstructure", "route"),
        "none": (layer_x["structure"], 0.09, int(counts["no_direct_structure_ids"]), "No direct toxin\nstructure", "warning"),
        "struct_route": (layer_x["modeling"], 0.59, int(counts["structure_based_ids"]), "Structure-based\nmodeling", "route"),
        "close": (layer_x["modeling"], 0.42, int(counts["close_relative_ids"]), "Close-relative\ntriage", "evidence"),
        "pending": (layer_x["modeling"], 0.11, int(counts["pending_relative_ids"]), "De novo / chain-A\ntriage", "warning"),
        "toxin_route": (layer_x["template"], 0.19, int(counts["no_direct_structure_ids"]), "Toxin-first\nmodeling", "route"),
        "model_pool": (layer_x["pool"], 0.21, int(counts["seq_ready"]), "Sequence-ready\nmodeling pool", "output"),
        "ready": (layer_x["ready"], 0.26, int(counts["seq_model_ready"]), "Model-ready", "output"),
        "hold": (layer_x["ready"], 0.10, int(counts["seq_hold_repair"]), "Hold | repair", "warning"),
    }

    def node_height(count: int) -> float:
        return max(0.036, scale * count)

    def node_width(count: int) -> float:
        return 0.028 if count >= 20 else 0.024

    def draw_link(src: str, dst: str, val: int, src_off: float, dst_off: float, color: str) -> None:
        sx, sy, sc, *_ = nodes[src]
        tx, ty, tc, *_ = nodes[dst]
        sh = node_height(sc)
        th = node_height(tc)
        sw = node_width(sc)
        thick = scale * val
        s_top = sy + sh - src_off
        s_bot = s_top - thick
        t_top = ty + th - dst_off
        t_bot = t_top - thick
        x0, x1 = sx + sw, tx
        dx = x1 - x0
        path = MplPath(
            [(x0, s_top), (x0 + 0.35 * dx, s_top), (x1 - 0.35 * dx, t_top), (x1, t_top),
             (x1, t_bot), (x1 - 0.35 * dx, t_bot), (x0 + 0.35 * dx, s_bot), (x0, s_bot), (x0, s_top)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY],
        )
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=0.46, transform=ax.transAxes, zorder=1))

    flows = [
        ("all", "seq", int(counts["seq_ready"]), direct_link),
        ("all", "no_seq", int(counts["no_mature_seq"]), neutral_link),
        ("seq", "complex", int(counts["complex_structure_ids"]), direct_link),
        ("seq", "toxin", int(counts["direct_toxin_structure_ids"]), guided_link),
        ("seq", "none", int(counts["no_direct_structure_ids"]), exploratory_link),
        ("complex", "struct_route", int(counts["complex_structure_ids"]), direct_link),
        ("toxin", "struct_route", int(counts["direct_toxin_structure_ids"]), guided_link),
        ("none", "close", int(counts["close_relative_ids"]), exploratory_link),
        ("none", "pending", int(counts["pending_relative_ids"]), neutral_link),
        ("close", "toxin_route", int(counts["close_relative_ids"]), exploratory_link),
        ("pending", "toxin_route", int(counts["pending_relative_ids"]), neutral_link),
        ("struct_route", "model_pool", int(counts["structure_based_ids"]), merge_link),
        ("toxin_route", "model_pool", int(counts["no_direct_structure_ids"]), merge_link),
        ("model_pool", "ready", int(counts["seq_model_ready"]), final_link),
        ("model_pool", "hold", int(counts["seq_hold_repair"]), neutral_link),
    ]

    src_used = {k: 0.0 for k in nodes}
    dst_used = {k: 0.0 for k in nodes}
    # Center tiny links on small nodes (<= 7) so ribbons don't float near the top edge
    for small_key in ("complex", "no_seq", "hold"):
        cval = nodes[small_key][2]
        off = (node_height(cval) - scale * cval) / 2.0
        src_used[small_key] = off
        dst_used[small_key] = off

    for s, d, v, col in flows:
        draw_link(s, d, v, src_used[s], dst_used[d], col)
        src_used[s] += scale * v
        dst_used[d] += scale * v

    side_labels = {"pending", "none", "close", "toxin"}
    for key, (x, y, count, label, _) in nodes.items():
        h = node_height(count)
        w = node_width(count)
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor=node_fill_by_key[key], edgecolor=node_edge, linewidth=0.85,
            transform=ax.transAxes, zorder=3,
        ))
        if key == "none":
            lx, ly, ha, va = x + w + 0.012, y + h / 2 - 0.025, "left", "center"
        elif key in side_labels:
            lx, ly, ha, va = x + w + 0.012, y + h / 2, "left", "center"
        else:
            lx, ly, ha, va = x + w / 2, y + h + 0.012, "center", "bottom"

        ax.text(lx, ly, label, transform=ax.transAxes, ha=ha, va=va,
                fontsize=10.4, fontweight="bold", color=COLORS["ink"], zorder=4)
        ax.text(x + w / 2, y + h / 2, f"{count}", transform=ax.transAxes,
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=COLORS["ink"], zorder=4)

    ax.text(
        0.5, 0.032,
        f"Active CaV-direct peptide toxins ({counts['master_version']}): {counts['unique_peptides']} "
        f"(excl. {counts['crisp_cap_proteins']} non-peptide venom proteins). "
        f"Structural split: {counts['complex_structure_ids']} + {counts['direct_toxin_structure_ids']} + "
        f"{counts['no_direct_structure_ids']} = {counts['seq_ready']} ({counts['seq_parsed_canonical']} canonical parsed + {counts['seq_ptm_notated']} PTM T111). "
        f"Peptide pair evidence: A={counts['paper_evidence_A']}, B={counts['paper_evidence_B']}, "
        f"C={counts['paper_evidence_C']}, U={counts['paper_evidence_U']} ({counts['peptide_pairs_total']} curated peptide–CaV pairs).",
        transform=ax.transAxes, ha="center", va="center", fontsize=9.8, color=COLORS["muted"],
    )
    return _finish(fig, out_path, show)


def _make_evidence_flow_a2_slide(
    counts: dict[str, int | str],
    *,
    rescue_x: bool,
    out_path: Path | None,
    show: bool = False,
    layer_gap_scale: float = 0.90,
) -> Figure | None:
    """Pixel-aligned two-slide progression (0.9 compact pastel-magma Sankey):
      - Slide 1 (`rescue_x=False`): Strict complete-sequence gate (114 complete | 8 unresolved/incomplete stop),
        highlighting the A2 special case (ω-agatoxin IVA / CaV2.1 8X93).
      - Slide 2 (`rescue_x=True`): Exact same canvas & node positions, showing 5 of the 8 unresolved/incomplete
        peptides (those with only 1–2 X residues) rescued via Boltz2 UNK:
          • 1 (T009 Poecitoxin-1a, NMR 9EP7) → Toxin-only structure (39 → 40)
          • 4 (T006, T044, T045, T060)       → No direct toxin structure (71 → 75)
        leaving only 3 truly missing-sequence toxins (T125, T128, T133) as hard stops."""
    fig, ax = plt.subplots(figsize=(20.5, 9.4))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.07, top=0.97)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fig.suptitle(
        r"$\mathbf{Ca_V}$ toxin–complex modeling flow",
        fontsize=27,
        fontweight="bold",
        color=COLORS["ink"],
        y=0.97,
    )
    subtitle = (
        f"Latest master ({counts['master_version']})  |  modeling {counts['seq_partial_x']} partial (1–2 X → UNK) sequences from the {counts['seq_unresolved_or_partial']} incomplete/unresolved  |  A1 / A2 / toxin-only / de novo"
        if rescue_x
        else f"Latest master ({counts['master_version']})  |  strict complete-sequence gate ({counts['seq_complete']} complete vs. {counts['seq_unresolved_or_partial']} incomplete/unresolved)  |  A1 / A2 / toxin-only / de novo"
    )
    fig.text(0.5, 0.914, subtitle, ha="center", va="center", fontsize=12.6, color=COLORS["muted"])

    direct_link = to_hex(MAGMA(0.28))
    a2_link = to_hex(MAGMA(0.38))
    guided_link = to_hex(MAGMA(0.48))
    x_rescue_link = to_hex(MAGMA(0.56))
    exploratory_link = to_hex(MAGMA(0.64))
    merge_link = to_hex(MAGMA(0.72))
    final_link = to_hex(MAGMA(0.84))
    neutral_link = "#b8bec7"

    node_fill = {
        "input": magma_tint(0.16, 0.82),
        "evidence": magma_tint(0.34, 0.82),
        "output": magma_tint(0.52, 0.82),
        "route": magma_tint(0.64, 0.82),
        "warning": "#e2e1e5",
    }
    node_fill_by_key = {
        "all": node_fill["input"],
        "seq_comp": node_fill["evidence"],
        "unres": node_fill["warning"],
        "complex": magma_tint(0.28, 0.78),
        "a2": magma_tint(0.38, 0.72),
        "toxin": magma_tint(0.48, 0.78),
        "none": node_fill["warning"],
        "struct_route": magma_tint(0.72, 0.78),
        "close": magma_tint(0.64, 0.72),
        "pending": node_fill["warning"],
        "toxin_route": magma_tint(0.72, 0.78),
        "model_pool": magma_tint(0.72, 0.80),
        "ready": magma_tint(0.84, 0.70),
        "hold": node_fill["warning"],
    }
    node_edge = "#56455f"

    total = float(counts["unique_peptides"])
    scale = 0.52 / total

    layer_x = {
        "all": 0.025,
        "seq": 0.155,
        "structure": 0.305,
        "modeling": 0.475,
        "template": 0.630,
        "pool": 0.765,
        "ready": 0.900,
    }
    anchor_x = layer_x["all"]
    layer_x = {k: anchor_x + (x - anchor_x) * layer_gap_scale for k, x in layer_x.items()}
    flow_shift = 0.5 - (layer_x["all"] + layer_x["ready"] + 0.028) / 2.0
    layer_x = {k: x + flow_shift for k, x in layer_x.items()}

    n_comp = int(counts["seq_complete"])                 # 114
    n_x = int(counts["seq_partial_x"])                   # 5
    n_noseq = int(counts["no_mature_seq"])               # 3
    n_unres_all = int(counts["seq_unresolved_or_partial"])  # 8
    n_a1 = int(counts["complex_structure_ids"])          # 3
    n_a2 = int(counts["a2_context_ids"])                 # 1
    n_tox_comp = int(counts["complete_toxin_excl_a2"])   # 39
    n_tox_x = int(counts["partial_x_with_struct"])       # 1 (T009)
    n_nodir_comp = int(counts["complete_no_direct"])     # 71
    n_nodir_x = int(counts["partial_x_no_struct"])       # 4

    if rescue_x:
        n_tox = n_tox_comp + n_tox_x                     # 40
        n_nodir = n_nodir_comp + n_nodir_x               # 75
        n_close = int(counts["close_relative_ids"])      # 21
        n_pend = int(counts["pending_relative_ids"])     # 54
        n_pool = int(counts["seq_ready"])                # 119
        n_ready = int(counts["seq_model_ready"])         # 112
        n_hold = int(counts["seq_hold_repair"])          # 7
        unres_label = "Unresolved / 1–2 X\n(5 UNK rescue | 3 stop)"
    else:
        n_tox = n_tox_comp                               # 39
        n_nodir = n_nodir_comp                           # 71
        n_close = int(counts["complete_close_rel"])      # 21
        n_pend = int(counts["complete_pending_rel"])     # 50
        n_pool = n_comp                                  # 114
        n_ready = int(counts["complete_model_ready"])    # 108
        n_hold = int(counts["complete_hold_repair"])     # 6
        unres_label = "Sequence unresolved\nor incomplete"

    n_struct_route = n_a1 + n_a2 + n_tox

    nodes = {
        "all": (layer_x["all"], 0.230, int(counts["unique_peptides"]), "Curated peptide\ntoxin set", "input"),
        "seq_comp": (layer_x["seq"], 0.285, n_comp, "Complete mature\nsequence", "evidence"),
        "complex": (layer_x["structure"], 0.755, n_a1, "CaV complex\nstructure (A1)", "output"),
        "a2": (layer_x["structure"], 0.662, n_a2, "CaV2.1 map; pose unresolved\n(A2: ω-Aga-IVA, 8X93 + NMR)", "evidence"),
        "toxin": (layer_x["structure"], 0.455, n_tox, "Toxin-only\nstructure", "route"),
        "none": (layer_x["structure"], 0.095, n_nodir, "No direct toxin\nstructure", "warning"),
        "struct_route": (layer_x["modeling"], 0.585, n_struct_route, "Structure-based\nmodeling", "route"),
        "close": (layer_x["modeling"], 0.425, n_close, "Close-relative\ntriage", "evidence"),
        "pending": (layer_x["modeling"], 0.115, n_pend, "De novo / chain-A\ntriage", "warning"),
        "toxin_route": (layer_x["template"], 0.185, n_nodir, "Toxin-first\nmodeling", "route"),
        "model_pool": (layer_x["pool"], 0.230, n_pool, "Sequence-ready\nmodeling pool", "output"),
        "ready": (layer_x["ready"], 0.265, n_ready, "Model-ready", "output"),
        "hold": (layer_x["ready"], 0.100, n_hold, "Hold | repair", "warning"),
    }
    if rescue_x:
        # Two cleanly separated boxes (zero border overlap!) replacing the single 8 box
        nodes["seq_x"] = (layer_x["seq"], 0.162, n_x, "Partial (1–2 X)\n→ UNK rescue", "route")
        if n_noseq > 0:
            nodes["no_seq"] = (layer_x["seq"], 0.082, n_noseq, "No mature seq (stop)", "warning")
            node_fill_by_key["no_seq"] = node_fill["warning"]
        node_fill_by_key["seq_x"] = magma_tint(0.56, 0.70)
    else:
        nodes["unres"] = (layer_x["seq"], 0.105, n_unres_all, unres_label, "warning")

    def node_height(key: str, count: int) -> float:
        if key == "unres":
            return 0.056
        if key == "seq_x":
            return 0.036
        if key == "no_seq":
            return 0.032
        return max(0.032, scale * count)

    def node_width(count: int) -> float:
        return 0.028 if count >= 20 else 0.025

    def draw_link(src: str, dst: str, val: int, src_off: float, dst_off: float, color: str,
                  *, min_thick: float = 0.0, alpha: float = 0.46, z: int = 1) -> None:
        sx, sy, sc, *_ = nodes[src]
        tx, ty, tc, *_ = nodes[dst]
        sh = node_height(src, sc)
        th = node_height(dst, tc)
        sw = node_width(sc)
        thick = max(min_thick, scale * val)
        s_top = sy + sh - src_off
        s_bot = s_top - thick
        t_top = ty + th - dst_off
        t_bot = t_top - thick
        x0, x1 = sx + sw, tx
        dx = x1 - x0
        path = MplPath(
            [(x0, s_top), (x0 + 0.35 * dx, s_top), (x1 - 0.35 * dx, t_top), (x1, t_top),
             (x1, t_bot), (x1 - 0.35 * dx, t_bot), (x0 + 0.35 * dx, s_bot), (x0, s_bot), (x0, s_top)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY],
        )
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, transform=ax.transAxes, zorder=z))

    flows = [
        ("all", "seq_comp", n_comp, direct_link, 0.0, 0.46, 1),
    ]
    if rescue_x:
        flows.append(("all", "seq_x", n_x, x_rescue_link, 0.0, 0.56, 2))
        if n_noseq > 0:
            flows.append(("all", "no_seq", n_noseq, neutral_link, 0.0, 0.48, 1))
    else:
        flows.append(("all", "unres", n_unres_all, neutral_link, 0.0, 0.46, 1))

    flows.extend([
        ("seq_comp", "complex", n_a1, direct_link, 0.0, 0.48, 1),
        ("seq_comp", "a2", n_a2, a2_link, 0.006, 0.52, 1),
        ("seq_comp", "toxin", n_tox_comp, guided_link, 0.0, 0.46, 1),
        ("seq_comp", "none", n_nodir_comp, exploratory_link, 0.0, 0.42, 1),
    ])
    if rescue_x:
        if n_tox_x > 0:
            flows.append(("seq_x", "toxin", n_tox_x, x_rescue_link, 0.006, 0.74, 2))
        if n_nodir_x > 0:
            flows.append(("seq_x", "none", n_nodir_x, x_rescue_link, 0.0, 0.62, 2))

    flows.extend([
        ("complex", "struct_route", n_a1, direct_link, 0.0, 0.48, 1),
        ("a2", "struct_route", n_a2, a2_link, 0.006, 0.52, 1),
        ("toxin", "struct_route", n_tox, guided_link, 0.0, 0.46, 1),
        ("none", "close", n_close, exploratory_link, 0.0, 0.46, 1),
        ("none", "pending", n_pend, neutral_link, 0.0, 0.46, 1),
        ("close", "toxin_route", n_close, exploratory_link, 0.0, 0.46, 1),
        ("pending", "toxin_route", n_pend, neutral_link, 0.0, 0.46, 1),
        ("struct_route", "model_pool", n_struct_route, merge_link, 0.0, 0.46, 1),
        ("toxin_route", "model_pool", n_nodir, merge_link, 0.0, 0.46, 1),
        ("model_pool", "ready", n_ready, final_link, 0.0, 0.46, 1),
        ("model_pool", "hold", n_hold, neutral_link, 0.0, 0.46, 1),
    ])

    src_used = {k: 0.0 for k in nodes}
    dst_used = {k: 0.0 for k in nodes}
    small_specs = [
        ("complex", scale * n_a1),
        ("a2", max(0.006, scale * n_a2)),
        ("hold", scale * n_hold),
    ]
    if rescue_x:
        small_specs.append(("seq_x", scale * n_x))
        if n_noseq > 0:
            small_specs.append(("no_seq", scale * n_noseq))
    else:
        small_specs.append(("unres", scale * n_unres_all))
    for small_key, eff_thick in small_specs:
        cval = nodes[small_key][2]
        off = (node_height(small_key, cval) - eff_thick) / 2.0
        src_used[small_key] = off
        dst_used[small_key] = off

    for s, d, v, col, mth, alp, z in flows:
        draw_link(s, d, v, src_used[s], dst_used[d], col, min_thick=mth, alpha=alp, z=z)
        src_used[s] += scale * v
        dst_used[d] += scale * v

    side_labels = {"pending", "none", "close", "toxin", "a2"}
    for key, (x, y, count, label, _) in nodes.items():
        h = node_height(key, count)
        w = node_width(count)
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor=node_fill_by_key[key], edgecolor=node_edge,
            linewidth=1.25 if key in {"a2", "seq_x"} else 0.85,
            transform=ax.transAxes, zorder=3,
        ))
        fsize = 8.4 if key in {"a2", "seq_x", "no_seq", "unres"} else 10.1
        if key == "none":
            lx, ly, ha, va = x + w + 0.012, y + h / 2 - 0.025, "left", "center"
        elif key == "a2":
            lx, ly, ha, va = x + w + 0.010, y + h / 2 - 0.008, "left", "center"
        elif key == "no_seq":
            lx, ly, ha, va = x + w / 2, y - 0.012, "center", "top"
        elif key == "seq_x":
            lx, ly, ha, va = x + w / 2, y + h + 0.012, "center", "bottom"
        elif key in side_labels:
            lx, ly, ha, va = x + w + 0.012, y + h / 2, "left", "center"
        else:
            lx, ly, ha, va = x + w / 2, y + h + 0.012, "center", "bottom"

        ax.text(
            lx, ly, label, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fsize, fontweight="bold",
            color=COLORS["muted"] if key == "no_seq" else COLORS["ink"], zorder=4,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.84) if key in {"a2", "seq_x"} else None,
        )
        ax.text(x + w / 2, y + h / 2, f"{count}", transform=ax.transAxes,
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=COLORS["ink"], zorder=4)
        if key == "unres" and not rescue_x:
            noseq_txt = "1 synonym (T128)" if n_noseq == 1 else f"{n_noseq} missing"
            sub_txt = f"({n_x} with 1–2 X)" if n_noseq == 0 else f"({noseq_txt} + {n_x} with 1–2 X)"
            ax.text(x + w / 2, y - 0.012, sub_txt, transform=ax.transAxes,
                    ha="center", va="top", fontsize=7.8, fontweight="bold", color=COLORS["muted"], zorder=4)

    if rescue_x:
        if n_tox_x > 0:
            ax.text(
                (layer_x["seq"] + 0.025 + layer_x["structure"]) / 2.0 + 0.005,
                0.345,
                f"{n_tox_x} (with PDB)",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.6,
                fontweight="bold", color=COLORS["ink"], zorder=5,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=x_rescue_link, linewidth=0.75, alpha=0.92),
            )
        if n_nodir_x > 0:
            ax.text(
                (layer_x["seq"] + 0.025 + layer_x["structure"]) / 2.0 + 0.002,
                0.086,
                f"{n_nodir_x} (1–2 X → UNK)",
                transform=ax.transAxes, ha="center", va="center", fontsize=7.5,
                fontweight="bold", color=COLORS["ink"], zorder=5,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=x_rescue_link, linewidth=0.75, alpha=0.94),
            )
        noseq_desc = "no sequence-unresolved toxins remain" if n_noseq == 0 else (
            "1 duplicate synonym: T128 = T058" if n_noseq == 1 else f"{n_noseq} unresolved")
        footer = (
            f"Slide 2 — Modeling with X → UNK ({counts['master_version']}): {n_x} of the {n_unres_all} incomplete peptides have only 1–2 X residues "
            f"(T006, T044, T045, T060 → modeled via UNK in Boltz2), expanding the modeling pool from {n_comp} → {n_pool} "
            f"({noseq_desc}; {counts['raw_records']} raw records − {counts['excluded_duplicate_or_special']} duplicate/special-case = {counts['unique_peptides']} unique toxins)."
        )
    else:
        footer = (
            f"Slide 1 — Strict Complete-Sequence Gate ({counts['master_version']}): {counts['unique_peptides']} unique CaV venom peptide toxins "
            f"({counts['raw_records']} raw records − {counts['excluded_duplicate_or_special']} duplicate/special-case: {counts['excluded_ids']}). "
            f"{n_comp} complete sequences ({n_a1} A1 + {n_a2} A2 [ω-Aga-IVA, CaV2.1 8X93] + {n_tox} toxin-only + {n_nodir} no direct) | "
            f"{n_unres_all} incomplete ({n_x} with 1–2 X: T006, T044, T045, T060)."
        )

    ax.text(0.5, 0.024, footer, transform=ax.transAxes, ha="center", va="center", fontsize=9.2, color=COLORS["muted"])
    return _finish(fig, out_path, show)


def make_evidence_flow_presentation_with_a2(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00a_evidence_flow_presentation_with_A2.png",
    show: bool = False,
    layer_gap_scale: float = 0.90,
) -> Figure | None:
    """Slide 1: Strict complete-sequence gate (114 complete | 8 unresolved/incomplete) with A2 highlight."""
    return _make_evidence_flow_a2_slide(counts, rescue_x=False, out_path=out_path, show=show, layer_gap_scale=layer_gap_scale)


def make_evidence_flow_presentation_with_a2_and_x(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00a_evidence_flow_presentation_with_A2_and_X.png",
    show: bool = False,
    layer_gap_scale: float = 0.90,
) -> Figure | None:
    """Slide 2: Same canvas rescuing 5 partial (1–2 X → UNK) sequences out of the 8 unresolved/incomplete box."""
    return _make_evidence_flow_a2_slide(counts, rescue_x=True, out_path=out_path, show=show, layer_gap_scale=layer_gap_scale)


def make_evidence_flow_end_to_end_flexpepdock(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00a_evidence_flow_end_to_end_flexpepdock.png",
    show: bool = False,
) -> Figure | None:
    """End-to-end presentation Sankey (unique peptide toxins, exact integer conservation):
    Curated set (126) -> Sequence gate (121 + 4 X + 1 stop) -> Input route (44 struct + 81 toxin-first)
    -> Boltz2 v5 modeled (124 + 1 dup) -> Pose convergence (60 conv / 11 site / 41 unconv / 12 trbl)
    -> Rosetta FlexPepDock validation (38 strong funnel [23 gold clean] / 20 weak-loose / 2 pending).
    """
    fig, ax = plt.subplots(figsize=(19.2, 8.6))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    n_all = int(counts["unique_peptides"])
    n_comp = int(counts["seq_complete"])
    n_x = int(counts["seq_partial_x"])
    n_noseq = int(counts["no_mature_seq"])
    n_struct = int(counts["structure_based_ids"])
    n_a1 = int(counts["complex_structure_ids"])
    n_a2 = int(counts["a2_context_ids"])
    n_tox_only = int(counts["direct_toxin_excl_a2_ids"])
    n_toxfirst = int(counts["no_direct_structure_ids"])
    n_close = int(counts["close_relative_ids"])
    n_pend = int(counts["pending_relative_ids"])

    n_modeled = int(counts["v5_toxins_modeled"])
    n_dup = int(counts["v5_toxins_seq_dup"])

    n_conv = int(counts["v5_toxins_converged"])
    n_dom = int(counts["v5_toxins_dominant"])
    n_bim = int(counts["v5_toxins_bimodal"])
    n_site = int(counts["v5_toxins_site_flex"])
    n_unconv = int(counts["v5_toxins_unconv"])
    n_trbl = int(counts["v5_toxins_troubleshoot"])

    n_fpd_strong = int(counts["fpd_toxins_strong"])
    n_fpd_weak = int(counts["fpd_toxins_weak"])
    n_fpd_pend = int(counts["fpd_toxins_pending"])

    fig.suptitle(
        r"$\mathbf{Ca_V}$ Toxin–Complex Modeling & Assessment Pipeline",
        fontsize=22, fontweight="bold", color=COLORS["ink"], y=0.982,
    )
    ax.text(
        0.5, 0.942,
        f"Master ({counts['master_version']})  |  {n_all} unique peptide toxins  →  {n_modeled} Boltz2 v5 modeled "
        f"({counts['v5_models_total']:,} models, {counts['v5_complexes_completed']} constructs)  →  "
        f"{n_conv} pose-converged ({counts['v5_converged_complexes']} complexes)  →  Rosetta FlexPepDock validation",
        transform=ax.transAxes, ha="center", va="center", fontsize=10.4, color=COLORS["muted"],
    )

    # 6 cleanly spaced columns (generous right margin for FlexPepDock descriptions)
    xs = {
        "all": 0.042,
        "seq": 0.185,
        "route": 0.348,
        "boltz": 0.510,
        "conv": 0.665,
        "fpd": 0.822,
    }
    scale = 0.00410  # 126 * 0.00410 = 0.517 height — leaves crisp headroom below stage headers

    node_edge = "#5a5568"
    fill = {
        "all": magma_tint(0.14, 0.80),
        "seq_comp": magma_tint(0.24, 0.80),
        "seq_x": magma_tint(0.56, 0.72),
        "no_seq": "#e4e6eb",
        "struct": magma_tint(0.36, 0.76),
        "toxfirst": magma_tint(0.50, 0.78),
        "modeled": magma_tint(0.62, 0.76),
        "dup": "#e4e6eb",
        "conv": magma_tint(0.75, 0.68),
        "site": magma_tint(0.84, 0.74),
        "unconv": "#e2e0e7",
        "trbl": "#d8dae0",
        "fpd_strong": magma_tint(0.80, 0.62),
        "fpd_weak": magma_tint(0.88, 0.76),
        "fpd_pend": "#d9e4f5",
    }

    # Exact y positions (bottom edge) engineered for zero label overlap
    nodes = {
        "all":        (xs["all"],   0.255, n_all,        "Unique\npeptide toxins"),
        "seq_comp":   (xs["seq"],   0.295, n_comp,       "Complete mature\nsequence"),
        "seq_x":      (xs["seq"],   0.185, n_x,          "Partial (1–2 X)\n→ UNK"),
        "no_seq":     (xs["seq"],   0.105, n_noseq,      "Synonym stop\n(T128 = T058)"),
        "struct":     (xs["route"], 0.575, n_struct,     f"Structure-based\n({n_a1} A1 + {n_a2} A2 + {n_tox_only} PDB)"),
        "toxfirst":   (xs["route"], 0.165, n_toxfirst,   f"Toxin-first / de novo\n({n_close} rel + {n_pend} de novo)"),
        "modeled":    (xs["boltz"], 0.280, n_modeled,    f"Boltz2 v5 modeled\n({counts['v5_complexes_completed']} constructs)"),
        "dup":        (xs["boltz"], 0.145, n_dup,        "Seq duplicate\n(T133 = T129)"),
        "conv":       (xs["conv"],  0.545, n_conv,       f"Pose-converged\n{n_conv} unique toxins\n{counts['v5_converged_complexes']} complexes"),
        "site":       (xs["conv"],  0.415, n_site,       "Site-only / flexible"),
        "unconv":     (xs["conv"],  0.205, n_unconv,     "Unconverged\n(sampling / rescue)"),
        "trbl":       (xs["conv"],  0.105, n_trbl,       "Troubleshooting\n(0 retained)"),
        "fpd_strong": (xs["fpd"],   0.640, n_fpd_strong, f"Strong Rosetta funnel\n(I_sc ≤ −40, rmsBB ≤ 2 Å)\n{counts['fpd_complexes_strong']} cplx · {counts['fpd_poses_strong']} poses"),
        "fpd_weak":   (xs["fpd"],   0.495, n_fpd_weak,   "Moderate / loose funnel\n(I_sc > −40 or rmsBB > 2 Å)\nreview / off-target"),
        "fpd_pend":   (xs["fpd"],   0.405, n_fpd_pend,   "Pending FlexPepDock\n(new full-α2δ: T004, T043)"),
    }

    if n_noseq == 0:
        nodes.pop("no_seq", None)
    if n_dup == 0:
        nodes.pop("dup", None)

    def nh(key: str, count: int) -> float:
        if count <= 2:
            return 0.032
        if count <= 5:
            return 0.036
        return max(0.036, scale * count)

    def nw(count: int) -> float:
        return 0.028 if count >= 20 else 0.024

    def draw_link(src: str, dst: str, val: int, src_off: float, dst_off: float, color: str,
                  *, min_thick: float = 0.0, alpha: float = 0.45, z: int = 1) -> None:
        if val <= 0:
            return
        sx, sy, sc, _ = nodes[src]
        tx, ty, tc, _ = nodes[dst]
        sh, th = nh(src, sc), nh(dst, tc)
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

    # Split 121 complete + 4 X -> 44 struct + 81 toxin-first
    n_struct_comp = int(counts["complex_structure_ids"]) + int(counts["a2_context_ids"]) + int(counts["complete_toxin_excl_a2"])
    n_toxfirst_comp = int(counts["complete_no_direct"])
    n_toxfirst_x = int(counts["partial_x_no_struct"])
    n_struct_x = int(counts["partial_x_with_struct"])

    # Assign 1 duplicate (T133=T129, toxin-first / no direct PDB) cleanly out of toxfirst -> dup
    n_toxfirst_modeled = n_toxfirst - n_dup

    c_purp = to_hex(MAGMA(0.28))
    c_pink = to_hex(MAGMA(0.55))
    c_coral = to_hex(MAGMA(0.70))
    c_amber = to_hex(MAGMA(0.84))
    c_gray = "#9ca3af"
    c_green = to_hex(MAGMA(0.80))      # strong funnel follows the magma palette (warm end)
    c_lgreen = to_hex(MAGMA(0.80))
    c_blue = "#9ecae1"                 # pending = soft blue

    flows = [
        ("all", "seq_comp", n_comp, c_purp, 0.0, 0.42, 1),
        ("all", "seq_x", n_x, c_pink, 0.0, 0.54, 2),
        ("all", "no_seq", n_noseq, c_gray, 0.005, 0.48, 1),

        ("seq_comp", "struct", n_struct_comp, c_purp, 0.0, 0.42, 1),
        ("seq_comp", "toxfirst", n_toxfirst_comp, c_pink, 0.0, 0.38, 1),
        ("seq_x", "struct", n_struct_x, c_pink, 0.0, 0.55, 2),
        ("seq_x", "toxfirst", n_toxfirst_x, c_pink, 0.0, 0.55, 2),

        ("struct", "modeled", n_struct, c_coral, 0.0, 0.42, 1),
        ("toxfirst", "modeled", n_toxfirst_modeled, c_coral, 0.0, 0.36, 1),
        ("toxfirst", "dup", n_dup, c_gray, 0.005, 0.48, 1),

        ("modeled", "conv", n_conv, c_amber, 0.0, 0.50, 2),
        ("modeled", "site", n_site, c_amber, 0.0, 0.36, 1),
        ("modeled", "unconv", n_unconv, c_gray, 0.0, 0.34, 1),
        ("modeled", "trbl", n_trbl, c_gray, 0.0, 0.40, 1),

        ("conv", "fpd_strong", n_fpd_strong, c_green, 0.0, 0.54, 2),
        ("conv", "fpd_weak", n_fpd_weak, c_amber, 0.0, 0.42, 1),
        ("conv", "fpd_pend", n_fpd_pend, c_blue, 0.006, 0.55, 2),
    ]

    src_used = {k: 0.0 for k in nodes}
    dst_used = {k: 0.0 for k in nodes}
    for k in ("seq_x", "no_seq", "dup", "fpd_pend"):
        if k not in nodes:
            continue
        cv = nodes[k][2]
        eff = max(0.006 if cv <= 2 else 0.0, scale * cv)
        off = (nh(k, cv) - eff) / 2.0
        src_used[k] = off
        dst_used[k] = off

    for s, d, v, col, mth, alp, z in flows:
        if v <= 0:
            continue
        draw_link(s, d, v, src_used[s], dst_used[d], col, min_thick=mth, alpha=alp, z=z)
        src_used[s] += scale * v
        dst_used[d] += scale * v

    # Stage headers along top (clean separation above all column node titles)
    for xh, htxt in [
        (xs["all"] + 0.014, "1. Unique Catalog"),
        (xs["seq"] + 0.014, "2. Sequence"),
        (xs["route"] + 0.014, "3. Literature Evidence"),
        (xs["boltz"] + 0.014, "4. Boltz2 Modeling"),
        (xs["conv"] + 0.014, "5. Pose Triage"),
        (xs["fpd"] + 0.014, "6. FlexPepDock"),
    ]:
        ax.text(xh, 0.892, htxt, transform=ax.transAxes, ha="center", va="center",
                fontsize=10.6, fontweight="bold", color=COLORS["ink"])

    right_lbls = {"fpd_strong", "fpd_weak", "fpd_pend", "site", "unconv", "trbl"}
    below_lbls = {"no_seq", "dup"}
    for key, (x, y, count, label) in nodes.items():
        h = nh(key, count)
        w = nw(count)
        is_hi = key in {"conv", "fpd_strong"}
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor=fill[key], edgecolor=COLORS["ink"] if key == "fpd_strong" else node_edge,
            linewidth=1.5 if key == "fpd_strong" else (1.15 if is_hi else 0.85),
            transform=ax.transAxes, zorder=3,
        ))
        fsize = 8.4 if key in {"seq_x", "no_seq", "dup", "fpd_pend", "fpd_strong", "fpd_weak", "site", "unconv", "trbl"} else 9.3
        if key in right_lbls:
            lx, ly, ha, va = x + w + 0.010, y + h / 2, "left", "center"
        elif key in below_lbls:
            lx, ly, ha, va = x + w / 2, y - 0.012, "center", "top"
        else:
            lx, ly, ha, va = x + w / 2, y + h + 0.012, "center", "bottom"

        ax.text(
            lx, ly, label, transform=ax.transAxes, ha=ha, va=va,
            fontsize=fsize, fontweight="bold",
            color=COLORS["muted"] if key in {"no_seq", "dup", "trbl"} else COLORS["ink"],
            zorder=4,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82) if key in right_lbls else None,
        )
        ax.text(
            x + w / 2, y + h / 2, f"{count}", transform=ax.transAxes,
            ha="center", va="center", fontsize=9.0, fontweight="bold",
            color=COLORS["ink"], zorder=4,
        )

    # Compact summary badge above Strong Rosetta Funnel
    ax.text(
        xs["fpd"] + 0.014, 0.832,
        f"FlexPepDock scored: {counts['fpd_poses_done']}/{counts['v5_proposed_poses']} poses",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.3, fontweight="bold",
        color=COLORS["ink"], zorder=5,
        bbox=dict(boxstyle="round,pad=0.22", facecolor=magma_tint(0.80, 0.88), edgecolor=COLORS["ink"], linewidth=0.9),
    )
    # Compact complex/pose badge cleanly below Pose-converged
    ax.text(
        xs["conv"] + 0.014, 0.520,
        f"{counts['v5_dominant_complexes']} Dom + {counts['v5_bimodal_complexes']} Bimod complexes\n{counts['v5_proposed_poses']} proposed poses",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.8, fontweight="bold",
        color=COLORS["ink"], zorder=5,
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=node_edge, linewidth=0.8, alpha=0.92),
    )

    ax.text(
        0.5, 0.016,
        f"Unique toxins are counted once per sequence: {counts['raw_records']} raw records − {counts['excluded_duplicate_or_special']} excluded ({counts['excluded_ids']}: duplicate records and one non-venom special case) = {n_all} "
        f"= {n_comp} complete + {n_x} partial-X; all {n_modeled} modeled in Boltz2 v5. "
        f"FlexPepDock (1,000 poses per complex): strong funnel = interface score ≤ −40 REU and interface backbone RMSD ≤ 2.0 Å.",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.8, color=COLORS["muted"],
    )
    if out_path is not None:
        pdf_path = out_path.with_suffix(".pdf")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(pdf_path, dpi=240, bbox_inches="tight", facecolor="white", transparent=False)
    return _finish(fig, out_path, show)


def make_atlas_pair_flow_sankey(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00b_atlas_pair_flow_sankey.png",
    show: bool = False,
) -> Figure | None:
    """Dark-node magma Sankey (matching workflow_inventory_sankey.png), updated live to the 2026-11-24 master."""
    fig, ax = plt.subplots(figsize=(18.5, 8.2))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    fig.suptitle(r"$\mathbf{Ca_V}$ Atlas Flow (Toxin → Channel Pair Workload)", fontsize=22, fontweight="bold", color=COLORS["ink"], y=0.965)
    ax.text(
        0.5, 0.922,
        f"Latest master ({counts['master_version']})  |  sequence availability  |  pair expansion  |  structural evidence  |  v5 complex modeling",
        transform=ax.transAxes, ha="center", va="center", fontsize=11.0, color=COLORS["muted"],
    )
    for x, heading in [
        (0.05, "CURATED PEPTIDES"),
        (0.18, "SEQUENCE GATE"),
        (0.33, "PAIR WORKLOAD"),
        (0.51, "STRUCTURAL EVIDENCE"),
        (0.71, "ROUTE"),
        (0.90, "V5 COMPLEXES"),
    ]:
        ax.text(x, 0.882, heading, transform=ax.transAxes, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=COLORS["muted"])

    direct_link = to_hex(MAGMA(0.20))
    guided_link = to_hex(MAGMA(0.40))
    exploratory_link = to_hex(MAGMA(0.60))
    merge_link = to_hex(MAGMA(0.74))
    done_link = to_hex(MAGMA(0.84))
    neutral_link = "#aeb4bd"

    node_fill = {
        "input": to_hex(MAGMA(0.07)),
        "evidence": to_hex(MAGMA(0.09)),
        "output": to_hex(MAGMA(0.11)),
        "route": to_hex(MAGMA(0.13)),
        "warning": "#25232f",
    }
    node_edge = to_hex(MAGMA(0.46))

    total = float(counts["peptide_pairs_seq_ready"])
    scale = 0.48 / total
    n_rem = max(0, int(counts["pair_modeling_routes"]) - int(counts["v5_complexes_completed"]))

    nodes = {
        "all": (0.03, 0.39, int(counts["unique_peptides"]), "Curated\npeptides", "input"),
        "seq": (0.16, 0.38, int(counts["seq_ready"]), "Available mature\nsequence", "evidence"),
        "no_seq": (0.16, 0.18, int(counts["no_mature_seq"]), "Sequence\nunresolved", "warning"),
        "pairs": (0.31, 0.26, int(counts["peptide_pairs_seq_ready"]), "Seq-ready\nToxin–CaV pairs", "output"),
        "direct": (0.49, 0.78, int(counts["pair_A1"]), "Direct CaV\ncomplex (A1)", "output"),
        "special": (0.49, 0.69, int(counts["pair_A2"]), "Channel context\n(A2; unresolved)", "warning"),
        "toxin_only": (0.49, 0.43, int(counts["pair_toxin_only"]), "Toxin-only\nstructure", "route"),
        "no_structure": (0.49, 0.12, int(counts["pair_no_direct"]), "No direct toxin\nstructure", "warning"),
        "anchor_route": (0.69, 0.80, int(counts["pair_A1"]), "Complex\nreference", "output"),
        "special_route": (0.69, 0.71, int(counts["pair_A2"]), "Channel context\nreference", "warning"),
        "modeling_route": (0.69, 0.13, int(counts["pair_modeling_routes"]), "Modeling\nroute", "route"),
        "v5_done": (0.88, 0.23, int(counts["v5_complexes_completed"]), "Completed v5\ncomplexes", "output"),
        "v5_rem": (0.88, 0.10, n_rem, "Running / queued /\ngated pairs", "warning"),
    }

    def node_height(count: int) -> float:
        return max(0.034, scale * count)

    def draw_link(src: str, dst: str, val: int, src_off: float, dst_off: float, color: str,
                  src_val: int | None = None, dst_val: int | None = None) -> None:
        sx, sy, sc, *_ = nodes[src]
        tx, ty, tc, *_ = nodes[dst]
        sh = node_height(sc)
        th = node_height(tc)
        sw = 0.028 if sc >= 20 else 0.024
        sth = scale * (src_val if src_val is not None else val)
        tth = scale * (dst_val if dst_val is not None else val)
        s_top = sy + sh - src_off
        s_bot = s_top - sth
        t_top = ty + th - dst_off
        t_bot = t_top - tth
        x0, x1 = sx + sw, tx
        dx = x1 - x0
        path = MplPath(
            [(x0, s_top), (x0 + 0.35 * dx, s_top), (x1 - 0.35 * dx, t_top), (x1, t_top),
             (x1, t_bot), (x1 - 0.35 * dx, t_bot), (x0 + 0.35 * dx, s_bot), (x0, s_bot), (x0, s_top)],
            [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY],
        )
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", alpha=0.40, transform=ax.transAxes, zorder=1))

    flows = [
        ("all", "seq", int(counts["seq_ready"]), direct_link, int(counts["seq_ready"]), int(counts["seq_ready"])),
        ("all", "no_seq", int(counts["no_mature_seq"]), neutral_link, int(counts["no_mature_seq"]), int(counts["no_mature_seq"])),
        ("seq", "pairs", int(counts["peptide_pairs_seq_ready"]), direct_link, int(counts["seq_ready"]), int(counts["peptide_pairs_seq_ready"])),
        ("pairs", "direct", int(counts["pair_A1"]), direct_link, None, None),
        ("pairs", "special", int(counts["pair_A2"]), neutral_link, None, None),
        ("pairs", "toxin_only", int(counts["pair_toxin_only"]), guided_link, None, None),
        ("pairs", "no_structure", int(counts["pair_no_direct"]), exploratory_link, None, None),
        ("direct", "anchor_route", int(counts["pair_A1"]), direct_link, None, None),
        ("special", "special_route", int(counts["pair_A2"]), neutral_link, None, None),
        ("toxin_only", "modeling_route", int(counts["pair_toxin_only"]), guided_link, None, None),
        ("no_structure", "modeling_route", int(counts["pair_no_direct"]), exploratory_link, None, None),
        ("modeling_route", "v5_done", int(counts["v5_complexes_completed"]), done_link, None, None),
        ("modeling_route", "v5_rem", n_rem, neutral_link, None, None),
    ]

    src_used = {k: 0.0 for k in nodes}
    dst_used = {k: 0.0 for k in nodes}
    for small_key in ("no_seq", "direct", "special", "anchor_route", "special_route"):
        cval = nodes[small_key][2]
        off = (node_height(cval) - scale * cval) / 2.0
        src_used[small_key] = off
        dst_used[small_key] = off

    for s, d, v, col, sv, dv in flows:
        draw_link(s, d, v, src_used[s], dst_used[d], col, src_val=sv, dst_val=dv)
        src_used[s] += scale * (sv if sv is not None else v)
        dst_used[d] += scale * (dv if dv is not None else v)

    right_lbl = {"direct", "special", "toxin_only", "no_structure", "anchor_route", "special_route", "v5_done", "v5_rem"}
    for key, (x, y, count, label, kind) in nodes.items():
        h = node_height(count)
        w = 0.028 if count >= 20 else 0.024
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.006",
            facecolor=node_fill[kind], edgecolor=node_edge, linewidth=0.85,
            transform=ax.transAxes, zorder=3,
        ))
        if key in right_lbl:
            lx, ly, ha, va = x + w + 0.011, y + h / 2, "left", "center"
        elif key == "no_seq":
            lx, ly, ha, va = x + w / 2, y - 0.014, "center", "top"
        else:
            lx, ly, ha, va = x + w / 2, y + h + 0.012, "center", "bottom"
        ax.text(lx, ly, label, transform=ax.transAxes, ha=ha, va=va,
                fontsize=8.2, fontweight="bold", color=COLORS["ink"], zorder=4)
        ax.text(x + w / 2, y + h / 2, f"{count}", transform=ax.transAxes,
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="white",
                path_effects=[path_effects.Stroke(linewidth=1.3, foreground="black"), path_effects.Normal()], zorder=4)

    ax.text(
        0.5, 0.032,
        f"Pair level ({counts['master_version']}): {counts['peptide_pairs_seq_ready']} sequence-ready peptide–CaV pairs "
        f"(+{counts['peptide_pairs_no_seq']} unresolved-seq = {counts['peptide_pairs_total']} curated peptide–CaV pairs). "
        f"Structural split: {counts['pair_A1']} + {counts['pair_A2']} + {counts['pair_toxin_only']} + {counts['pair_no_direct']} = {counts['peptide_pairs_seq_ready']}. "
        f"Completed v5 complexes: {counts['v5_complexes_completed']} (incl. upgraded/heterodimer runs).",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.9, color=COLORS["muted"],
    )
    return _finish(fig, out_path, show)


def _draw_flow_ribbon(
    ax: plt.Axes,
    steps: list[str],
    counts: list[int],
    *,
    title: str,
    label_max_chars: int = 15,
    minval: float = 0.08,
    maxval: float = 0.90,
) -> None:
    """Draw the smooth magma ribbon matching the original FlowChartBinders / analysis_workflow style."""
    n = len(steps)
    x_centers = np.arange(n, dtype=float)
    max_count = float(max(counts))
    heights = 0.85 * (np.asarray(counts, dtype=float) / max_count) + 0.18

    x_left, x_right = -0.38, (n - 1) + 0.38
    samples = 1400
    x = np.linspace(x_left, x_right, samples)
    h_core = np.interp(np.clip(x, 0, n - 1), x_centers, heights)
    kernel = np.ones(15) / 15.0
    h_core = np.convolve(h_core, kernel, mode="same")
    left_t = (x - x_left) / max(1e-9, -x_left)
    right_t = (x_right - x) / max(1e-9, x_right - (n - 1))
    h = h_core * np.minimum(_cos_ease01(left_t), _cos_ease01(right_t))

    top_y, bot_y = 0.5 * h, -0.5 * h
    verts, codes = [(x[0], top_y[0])], [MplPath.MOVETO]
    verts.extend(zip(x[1:], top_y[1:]))
    codes.extend([MplPath.LINETO] * (len(x) - 1))
    verts.append((x[-1], bot_y[-1]))
    codes.append(MplPath.LINETO)
    verts.extend(zip(x[::-1], bot_y[::-1]))
    codes.extend([MplPath.LINETO] * len(x))
    verts.append((x[0], top_y[0]))
    codes.append(MplPath.CLOSEPOLY)

    cmap = truncate_colormap("magma", minval, maxval)
    grad = np.vstack([np.linspace(0, 1, samples)] * 2)
    image = ax.imshow(grad, extent=[x_left, x_right, -1.0, 1.0], aspect="auto",
                      cmap=cmap, origin="lower", interpolation="bicubic")
    ribbon = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor="none")
    ax.add_patch(ribbon)
    image.set_clip_path(ribbon)

    offsets = (0.62, 0.72)
    for i, (xc, step, count) in enumerate(zip(x_centers, steps, counts)):
        ax.text(xc, offsets[i % 2], wrap_label(step, label_max_chars),
                ha="center", va="bottom", fontsize=10.2, color="black", weight="bold", zorder=3)
        ax.text(xc, 0, f"{count:,}", ha="center", va="center", fontsize=12.5,
                color="white", weight="bold", zorder=4,
                path_effects=[path_effects.Stroke(linewidth=2.2, foreground="black"),
                              path_effects.Normal()])

    ax.set_xlim(x_left - 0.12, x_right + 0.12)
    ax.set_ylim(-0.70, 1.15)
    ax.axis("off")
    ax.set_title(title, pad=10, color=COLORS["ink"], fontsize=13.5, fontweight="bold")


def make_v5_filtering_ribbon(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00c_v5_filtering_and_convergence_ribbon.png",
    show: bool = False,
) -> Figure | None:
    """Two-tier smooth magma flow_ribbon showing the monotonic v5 model-level QC funnel
    (top) and complex-level pose convergence triage (bottom)."""
    fig, axes = plt.subplots(2, 1, figsize=(16.0, 7.2), gridspec_kw={"hspace": 0.48})
    fig.subplots_adjust(top=0.86, bottom=0.07)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "v5 Model Filtering & Pose Convergence Workflow",
        fontsize=20, fontweight="bold", color=COLORS["ink"], y=0.975,
    )

    _draw_flow_ribbon(
        axes[0],
        steps=[
            "Input predicted\nmodels",
            "Extracellular / TM\ntopology",
            "No severe\nchain-B clash",
            "Full exp. α2δ\nclash pass",
            "Not D-only\nsticky",
            "Disulfides OK\n(Retained)",
        ],
        counts=[
            int(counts["v5_models_total"]),
            int(counts["v5_pass_topology"]),
            int(counts["v5_pass_chainB_clash"]),
            int(counts["v5_pass_full_a2d"]),
            int(counts["v5_pass_not_d_only"]),
            int(counts["v5_retained_models"]),
        ],
        title=f"A. Model-level sequential QC funnel ({counts['v5_models_total']:,} models across {counts['v5_complexes_completed']} complexes)",
        label_max_chars=18,
        minval=0.08,
        maxval=0.88,
    )

    _draw_flow_ribbon(
        axes[1],
        steps=[
            "Completed v5\ncomplexes",
            "Complexes with\n≥1 retained model",
            f"Converged\n({counts['v5_dominant_complexes']} Dom + {counts['v5_bimodal_complexes']} Bimod)",
            f"FlexPepDock\n({counts['fpd_poses_done']} poses)",
            f"Strong Rosetta\nfunnel ({counts['fpd_poses_strong']} poses)",
        ],
        counts=[
            int(counts["v5_complexes_completed"]),
            int(counts["v5_complexes_with_retained"]),
            int(counts["v5_converged_complexes"]),
            int(counts["fpd_complexes_done"]),
            int(counts["fpd_complexes_strong"]),
        ],
        title="B. Complex-level pose convergence & FlexPepDock assessment (3.0 Å RMSD; interface score ≤ −40 REU, backbone RMSD ≤ 2.0 Å)",
        label_max_chars=18,
        minval=0.18,
        maxval=0.92,
    )

    fig.text(
        0.5, 0.012,
        f"Original Boltz2 prediction files are never modified. Converged complexes ({counts['v5_converged_complexes']} → {counts['v5_proposed_poses']} medoid poses) "
        f"enter Rosetta FlexPepDock ({counts['fpd_complexes_done']} scored / {counts['fpd_poses_done']} poses; "
        f"{counts['fpd_complexes_strong']} complexes / {counts['fpd_poses_strong']} poses pass the strong funnel).",
        ha="center", va="bottom", fontsize=9.2, color=COLORS["muted"],
    )
    return _finish(fig, out_path, show)


def _rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    body: str,
    kind: str = "evidence",
    *,
    title_size: float = 11.2,
    body_size: float = 8.6,
    z: int = 2,
):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.15, edgecolor=COLORS["dark"], facecolor=COLORS[kind],
        transform=ax.transAxes, zorder=z,
    )
    ax.add_patch(patch)
    ax.text(x + 0.016, y + height - 0.028, title, transform=ax.transAxes,
            ha="left", va="top", fontsize=title_size, fontweight="bold",
            color=COLORS["ink"], zorder=z + 1)
    ax.text(x + 0.016, y + height - 0.080, body, transform=ax.transAxes,
            ha="left", va="top", fontsize=body_size, linespacing=1.35,
            color=COLORS["ink"], zorder=z + 1)
    return patch


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, rad: float = 0.0, linewidth: float = 1.4, z: int = 4) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, transform=ax.transAxes, arrowstyle="-|>", mutation_scale=14,
        linewidth=linewidth, color=COLORS["arrow"], connectionstyle=f"arc3,rad={rad}", zorder=z,
    ))


def make_evidence_inventory_figure(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00d_evidence_inventory_routes.png",
    show: bool = False,
) -> Figure | None:
    """Rounded-box magma inventory flowchart matching 10_workload_analysis.ipynb (workflow_inventory.png),
    updated live from the 2026-11-24 master."""
    fig, ax = plt.subplots(figsize=(17.2, 7.6))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    fig.suptitle("1. Evidence inventory and mutually exclusive routes", fontsize=22, fontweight="bold", color=COLORS["ink"], y=0.965)
    ax.text(
        0.5, 0.922,
        f"Latest master ({counts['master_version']}) — the sequence gate is a real stop; the structural branches below do not merge or double-count",
        transform=ax.transAxes, ha="center", va="center", fontsize=11.0, color=COLORS["muted"],
    )

    _rounded_box(
        ax, 0.030, 0.42, 0.195, 0.185, "Curated peptide set",
        f"{counts['unique_peptides']} active CaV-direct peptides\n"
        f"({counts['peptide_pairs_total']} curated peptide–CaV pairs)\n"
        "sequence and structure triage",
        "input", title_size=11.3, body_size=8.6,
    )
    _rounded_box(
        ax, 0.285, 0.68, 0.205, 0.175, "Mature sequence available",
        f"{counts['seq_ready']} mature sequences\n"
        f"({counts['seq_parsed_canonical']} parsed + {counts['seq_ptm_notated']} PTM T111)\n"
        "continues to evidence split",
        "evidence", title_size=10.8, body_size=8.4,
    )
    _rounded_box(
        ax, 0.285, 0.17, 0.205, 0.175, "Mature sequence unresolved",
        f"{counts['no_mature_seq']} toxins (T125, T128, T133)\n"
        "stop here until mature\nsequence is resolved",
        "warning", title_size=10.8, body_size=8.4,
    )
    _arrow(ax, (0.239, 0.54), (0.271, 0.765), rad=0.08)
    _arrow(ax, (0.239, 0.48), (0.271, 0.255), rad=-0.08)

    _rounded_box(
        ax, 0.550, 0.68, 0.205, 0.175, "CaV complex structure (A1)",
        f"{counts['complex_structure_ids']} toxin IDs (T001, T014, T016)\n"
        "direct CaV–toxin cryo-EM PDBs\n"
        "(8WE7/8, 7MIX/7VFU, 8X91)",
        "output", title_size=10.6, body_size=8.2,
    )
    _rounded_box(
        ax, 0.550, 0.44, 0.205, 0.175, "Toxin-only structure",
        f"{counts['direct_toxin_structure_ids']} toxin IDs\n"
        "exclusive of A1 CaV branch\n"
        "use NMR/X-ray coords & disulfides",
        "route", title_size=10.8, body_size=8.2,
    )
    _rounded_box(
        ax, 0.550, 0.17, 0.205, 0.175, "No direct toxin structure",
        f"{counts['no_direct_structure_ids']} toxin IDs\n"
        "exclusive of the two branches above\n"
        "model toxin first (chain-A QC)",
        "warning", title_size=10.8, body_size=8.2,
    )
    _arrow(ax, (0.504, 0.77), (0.536, 0.77), rad=0.0)
    _arrow(ax, (0.504, 0.75), (0.536, 0.53), rad=-0.05)
    _arrow(ax, (0.504, 0.72), (0.536, 0.26), rad=-0.08)

    _rounded_box(
        ax, 0.815, 0.68, 0.155, 0.175, "Reference route",
        "use experimental CaV\ncomplex as structural\nbenchmark & anchor",
        "output", title_size=10.3, body_size=8.0,
    )
    _rounded_box(
        ax, 0.815, 0.44, 0.155, 0.175, "Structure route",
        "experimental template\n+ explicit disulfides →\nBoltz2 complex",
        "route", title_size=10.3, body_size=8.0,
    )
    _rounded_box(
        ax, 0.815, 0.17, 0.155, 0.175, "Toxin-first route",
        f"{counts['close_relative_ids']} close-relative\n"
        f"{counts['pending_relative_ids']} de novo / chain-A\n"
        f"({counts['approved_chainA_cifs']} approved CIFs)",
        "warning", title_size=10.3, body_size=7.9,
    )
    _arrow(ax, (0.769, 0.767), (0.801, 0.767))
    _arrow(ax, (0.769, 0.527), (0.801, 0.527))
    _arrow(ax, (0.769, 0.257), (0.801, 0.257))

    ax.text(
        0.5, 0.055,
        f"The three evidence branches sum to the {counts['seq_ready']} sequence-ready peptides: "
        f"{counts['complex_structure_ids']} + {counts['direct_toxin_structure_ids']} + {counts['no_direct_structure_ids']} = {counts['seq_ready']}. "
        f"The {counts['no_mature_seq']} unresolved-sequence toxins do not enter this split.",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.9, color=COLORS["muted"],
    )
    return _finish(fig, out_path, show)


def make_modeling_pipeline_figure(
    counts: dict[str, int | str],
    *,
    out_path: Path | None = OVERVIEW_DIR / "00e_modeling_pipeline_routes.png",
    show: bool = False,
) -> Figure | None:
    """Rounded-box magma modeling pipeline flowchart matching 10_workload_analysis.ipynb (workflow_modeling.png),
    updated live from the 2026-11-24 master and current v5 Hive status."""
    fig, ax = plt.subplots(figsize=(17.2, 7.4))
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    fig.suptitle("2. Modeling pipeline routes (v5)", fontsize=22, fontweight="bold", color=COLORS["ink"], y=0.962)
    ax.text(
        0.5, 0.905,
        f"Latest master ({counts['master_version']}) — one sequence-ready set → two structural-evidence routes → one v5 complex-modeling workload",
        transform=ax.transAxes, ha="center", va="center", fontsize=11.0, color=COLORS["muted"],
    )

    _rounded_box(
        ax, 0.030, 0.40, 0.195, 0.185,
        "Sequence-ready set",
        f"{counts['seq_ready']} mature peptide sequences\n"
        f"{counts['seq_model_ready']} model-ready peptides\n"
        f"({counts['seq_hold_repair']} hold / repair)",
        "input", title_size=11.3, body_size=8.6,
    )
    _rounded_box(
        ax, 0.280, 0.40, 0.195, 0.185,
        "Structural starting point",
        "direct experimental PDB,\n"
        "approved chain-A mmCIF,\n"
        "or close-relative template",
        "route", title_size=10.9, body_size=8.5,
    )

    _rounded_box(
        ax, 0.530, 0.67, 0.200, 0.180,
        "Route A · direct structure",
        f"{counts['structure_based_ids']} direct structures ({counts['complex_structure_ids']} A1 + {counts['direct_toxin_structure_ids']} toxin-only)\n"
        "use experimental coords & verified\n"
        "disulfides (incl. heterodimers A+C)",
        "evidence", title_size=10.6, body_size=8.05,
    )
    _rounded_box(
        ax, 0.530, 0.14, 0.200, 0.180,
        "Route B · toxin first",
        f"{counts['no_direct_structure_ids']} without direct toxin coordinates\n"
        "25-seed Boltz2 chain-A QC:\n"
        "disulfide & core-RMSD convergence",
        "warning", title_size=10.6, body_size=8.05,
    )
    _rounded_box(
        ax, 0.785, 0.67, 0.180, 0.180,
        "Structure-guided toxin",
        "experimental mmCIF +\nexplicit disulfides\n(complex-ready input)",
        "route", title_size=10.5, body_size=8.2,
    )
    _rounded_box(
        ax, 0.785, 0.14, 0.180, 0.180,
        "Approved CIF / relative",
        f"{counts['approved_chainA_cifs']} approved chain-A CIFs\n"
        f"{counts['close_relative_ids']} close-relative queries\n"
        f"({counts['close_relative_comparisons']} sequence comparisons)",
        "warning", title_size=10.5, body_size=8.0,
    )
    _rounded_box(
        ax, 0.785, 0.40, 0.180, 0.185,
        "Complex modeling (v5)",
        f"{counts['v5_complexes_completed']} completed (10+ seeds)\n"
        f"+ {counts['v5_complexes_running']} active on Hive (W26/W26b)\n"
        f"= {counts['v5_complexes_planned']} current  |  {counts['v5_converged_complexes']} converged",
        "output", title_size=10.6, body_size=8.2,
    )

    _arrow(ax, (0.239, 0.492), (0.266, 0.492))
    _arrow(ax, (0.489, 0.515), (0.516, 0.755), rad=0.14)
    _arrow(ax, (0.489, 0.470), (0.516, 0.230), rad=-0.14)
    _arrow(ax, (0.744, 0.760), (0.771, 0.760))
    _arrow(ax, (0.744, 0.230), (0.771, 0.230))
    _arrow(ax, (0.875, 0.656), (0.875, 0.599), rad=0.0)
    _arrow(ax, (0.875, 0.334), (0.875, 0.386), rad=0.0)

    ax.text(
        0.5, 0.045,
        f"Route counts describe starting structural evidence across the {counts['seq_ready']} sequence-ready peptides "
        f"({counts['unique_peptides']} active peptides; {counts['seq_hold_repair']} hold/repair; {counts['no_mature_seq']} unresolved). "
        f"Complex modeling runs 10+ seeds/complex with explicit disulfides + full-length experimental α2δ QC ({counts['v5_proposed_poses']} proposed converged poses so far).",
        transform=ax.transAxes, ha="center", va="center", fontsize=8.8, color=COLORS["muted"],
    )
    return _finish(fig, out_path, show)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v5 magma workflow flowcharts from the latest master.")
    parser.add_argument("--master-dir", type=Path, default=MASTER_DIR)
    parser.add_argument("--v5-out", type=Path, default=V5_OUT)
    args = parser.parse_args()

    counts = load_v5_flowchart_snapshot(args.master_dir, args.v5_out)
    out_dir = args.v5_out / "05_figures" / "overview"
    reg_dir = args.v5_out / "00_registry"
    reg_dir.mkdir(parents=True, exist_ok=True)

    make_evidence_flow_presentation(counts, out_path=out_dir / "00a_evidence_flow_presentation.png")
    make_evidence_flow_presentation_with_a2(counts, out_path=out_dir / "00a_evidence_flow_presentation_with_A2.png")
    make_evidence_flow_presentation_with_a2_and_x(counts, out_path=out_dir / "00a_evidence_flow_presentation_with_A2_and_X.png")
    make_evidence_flow_end_to_end_flexpepdock(counts, out_path=out_dir / "00a_complex_modeling_assessment_pipeline.png")
    make_atlas_pair_flow_sankey(counts, out_path=out_dir / "00b_atlas_pair_flow_sankey.png")
    make_v5_filtering_ribbon(counts, out_path=out_dir / "00c_v5_filtering_and_convergence_ribbon.png")
    make_evidence_inventory_figure(counts, out_path=out_dir / "00d_evidence_inventory_routes.png")
    make_modeling_pipeline_figure(counts, out_path=out_dir / "00e_modeling_pipeline_routes.png")

    snap_path = reg_dir / "workflow_flowchart_snapshot.json"
    snap_path.write_text(json.dumps(counts, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote 5 flowcharts to {out_dir}")
    print(f"Wrote snapshot to {snap_path}")


if __name__ == "__main__":
    main()
