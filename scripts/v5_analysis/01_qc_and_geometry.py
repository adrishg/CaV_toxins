#!/usr/bin/env python3
"""Stage 1: v5 Complex QC, membrane orientation/topology, direct chain-B & chain-D clashes,
full-length experimental alpha2delta missing-part clash filter (sacredBinderPipeline / v4
standard), D-only sticky-fragment check, disulfide verification, and Boltz2 confidences.

Designed to run in parallel across CPU workers on Hive (-p high) or locally.
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from v5_io import (
    AA3_TO_1,
    OPM_MAP,
    REPO_ROOT,
    discover_v5_complexes,
    kabsch,
    load_config,
    load_master_lookup,
    parse_pdb_fast,
    read_confidence_json,
)


VDW_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
}
FULL_A2D_CLASH_OVERLAP_A = 0.40
FULL_A2D_SEVERE_OVERLAP_A = 0.80

# Full-length experimental cryo-EM complexes containing complete alpha2delta.
# Cav3.x (T-type) has no physiological alpha2delta subunit -> not_applicable.
FULL_A2D_REFS = {
    "Cav1.1": {"file": "CaV_Cav1.3_7UHG_chainA.pdb", "alpha1": "A", "a2d": "D", "status": "proxy"},
    "Cav1.2": {"file": "8WE7.pdb", "alpha1": "A", "a2d": "D", "status": "direct"},
    "Cav1.3": {"file": "CaV_Cav1.3_7UHG_chainA.pdb", "alpha1": "A", "a2d": "D", "status": "direct"},
    "Cav1.4": {"file": "8WE7.pdb", "alpha1": "A", "a2d": "D", "status": "proxy"},
    "Cav2.1": {"file": "8X93.pdb", "alpha1": "A", "a2d": "B", "status": "direct"},
    "Cav2.2": {"file": "7MIX.pdb", "alpha1": "A", "a2d": "D", "status": "direct"},
    "Cav2.3": {"file": "8EPL.pdb", "alpha1": "A", "a2d": "C", "status": "direct"},
}


def _chain_seq_and_coords(pdb_data: dict[str, Any], chain: str) -> tuple[str, list[int], np.ndarray]:
    ca = pdb_data["ca_coords"].get(chain, {})
    rnames = pdb_data["ca_resname"].get(chain, {})
    resnums = sorted(ca.keys())
    seq = "".join(AA3_TO_1.get(rnames[r], "X") for r in resnums)
    coords = np.asarray([ca[r] for r in resnums], dtype=float) if resnums else np.zeros((0, 3))
    return seq, resnums, coords


def _heavy_with_radii(path: Path, chains: list[str]) -> tuple[np.ndarray, np.ndarray]:
    want = set(chains)
    coords, rads = [], []
    for line in path.read_text().splitlines():
        rec = line[:6]
        if rec != "ATOM  " and rec != "HETATM":
            continue
        if line[21].strip() not in want:
            continue
        an = line[12:16].strip()
        el = (line[76:78].strip() if len(line) >= 78 else "") or re.sub(r"[^A-Za-z]", "", an)[:1]
        el = el.upper()
        if el == "H":
            continue
        try:
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            rads.append(VDW_RADII.get(el, 1.70))
        except ValueError:
            continue
    if not coords:
        return np.zeros((0, 3), dtype=float), np.zeros((0,), dtype=float)
    return np.asarray(coords, dtype=float), np.asarray(rads, dtype=float)


def _aligned_index_pairs(s1: str, s2: str) -> tuple[list[tuple[int, int]], float]:
    """Return 0-based matched residue index pairs and sequence identity via gemmi."""
    aln = gemmi.align_string_sequences(list(s1), list(s2), [])
    g1 = aln.add_gaps(s1, 1)
    g2 = aln.add_gaps(s2, 2)
    i1 = i2 = ident = 0
    pairs: list[tuple[int, int]] = []
    for c1, c2 in zip(g1, g2):
        if c1 != "-" and c2 != "-":
            pairs.append((i1, i2))
            if c1 == c2:
                ident += 1
        if c1 != "-":
            i1 += 1
        if c2 != "-":
            i2 += 1
    return pairs, ident / max(1, len(pairs))


def _load_opm_cache(opm_dir: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for ch, meta in OPM_MAP.items():
        p = opm_dir / meta["file"]
        if not p.exists():
            continue
        parsed = parse_pdb_fast(p)
        seq, resnums, coords = _chain_seq_and_coords(parsed, meta["chain"])
        origin = coords.mean(axis=0) if len(coords) else np.zeros(3)
        cache[ch] = {
            "seq": seq,
            "resnums": resnums,
            "coords": coords,
            "origin": origin,
            "file": meta["file"],
            "status": meta["status"],
        }
    return cache


def _exact_kmer_pairs(s_model: str, s_ref: str, k: int = 8) -> list[tuple[int, int]]:
    """Return 0-based (model_idx, ref_idx) pairs matched via exact k-mer anchors.

    Avoids terminal-gap alignment artifacts when matching a truncated 346-aa
    VWA+Cache1 alpha2delta fragment against a ~950-aa full-length cryo-EM chain.
    """
    pairs: list[tuple[int, int]] = []
    if len(s_model) < k or len(s_ref) < k:
        return pairs
    for i in range(len(s_model) - k + 1):
        pos = s_ref.find(s_model[i : i + k])
        if pos != -1:
            pairs.append((i, pos))
    return pairs


def _load_full_a2d_cache(a2d_dir: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    for ch, meta in FULL_A2D_REFS.items():
        p = a2d_dir / meta["file"]
        if not p.exists():
            continue
        parsed = parse_pdb_fast(p)
        seq, _, coords = _chain_seq_and_coords(parsed, meta["alpha1"])
        d_ca_seq, _, d_ca_coords = _chain_seq_and_coords(parsed, meta["a2d"])
        d_xyz, d_rad = _heavy_with_radii(p, [meta["a2d"]])
        if len(d_xyz) == 0:
            continue
        cache[ch] = {
            "ref_name": p.stem,
            "status": meta["status"],
            "a1_seq": seq,
            "a1_coords": coords,
            "a2d_ca_seq": d_ca_seq,
            "a2d_ca_coords": d_ca_coords,
            "a2d_xyz": d_xyz,
            "a2d_rad": d_rad,
        }
    return cache


def _clash_stats(
    tox_xyz: np.ndarray,
    target_xyz: np.ndarray | None,
    clash_cut: float,
    severe_cut: float,
) -> tuple[int, int, float]:
    if target_xyz is None or len(target_xyz) == 0 or len(tox_xyz) == 0:
        return 0, 0, float("nan")
    tree = cKDTree(target_xyz)
    dists, _ = tree.query(tox_xyz, k=1)
    return int(np.sum(dists < clash_cut)), int(np.sum(dists < severe_cut)), float(dists.min())


def _n_res_contacts(tox_xyz: np.ndarray, parsed: dict[str, Any], chain: str, cutoff: float = 4.0) -> int:
    tgt = parsed["heavy_coords"].get(chain)
    if tgt is None or len(tgt) == 0 or len(tox_xyz) == 0:
        return 0
    tree = cKDTree(tox_xyz)
    dists, _ = tree.query(tgt, k=1)
    idx = np.where(dists <= cutoff)[0]
    if len(idx) == 0:
        return 0
    rnums = parsed["heavy_resnums"][chain]
    return len({rnums[i] for i in idx})


def _process_complex(
    cpx: dict[str, Any],
    opm_cache: dict[str, dict[str, Any]],
    a2d_cache: dict[str, dict[str, Any]],
    cfg: dict[str, Any],
    master_lookup: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    pcfg = cfg["pose_clustering"]
    clash_cut = float(pcfg["clash_cutoff_A"])
    sev_cut = float(pcfg["severe_clash_cutoff_A"])
    mem_half = float(pcfg["membrane_half_thickness_A"])
    contact_cut = float(pcfg["contact_cutoff_A"])

    cid = cpx["complex_id"]
    tid = cpx["toxin_id"]
    channel = cpx["channel"]
    ent = cpx["entities"]
    tox_prots = ent["toxin_protein_chains"]
    tox_ligs = ent["toxin_ligand_chains"]
    tox_all_chains = tox_prots + tox_ligs
    gly_chs = ent["glycan_chains"]
    exp_ss = ent["explicit_toxin_ss"]

    meta = master_lookup.get(tid, {})
    opm_entry = opm_cache.get(channel)
    a2d_entry = a2d_cache.get(channel)
    a2d_tree = cKDTree(a2d_entry["a2d_xyz"]) if a2d_entry is not None else None

    rows = []
    opm_pairs_cache: list[tuple[int, int]] | None = None
    a2d_pairs_cache: list[tuple[int, int]] | None = None
    a2d_d_pairs_cache: list[tuple[int, int]] | None = None

    for m in cpx["models"]:
        pdb_path: Path = m["pdb"]
        seed: int = m["seed"]
        parsed = parse_pdb_fast(pdb_path)
        chain_order = cpx["entities"].get("chain_order") or parsed.get("chain_order") or []
        conf = read_confidence_json(m["confidence_json"], chain_order=chain_order, tox_prots=tox_prots)

        tox_ca_list = [
            parsed["ca_coords"][ch][r]
            for ch in tox_prots
            if ch in parsed["ca_coords"]
            for r in sorted(parsed["ca_coords"][ch])
        ]
        tox_ca = np.asarray(tox_ca_list, dtype=float) if tox_ca_list else np.zeros((0, 3))
        tox_pl = [
            parsed["ca_plddt"][ch][r]
            for ch in tox_prots
            if ch in parsed["ca_plddt"]
            for r in sorted(parsed["ca_plddt"][ch])
        ]
        tox_mean_pl = float(np.mean(tox_pl)) if tox_pl else float("nan")

        tox_heavy_parts = [parsed["heavy_coords"][ch] for ch in tox_all_chains if ch in parsed["heavy_coords"]]
        tox_heavy = np.vstack(tox_heavy_parts) if tox_heavy_parts else np.zeros((0, 3))

        # Direct clashes: toxin vs channel B, vs modeled fragment D, vs glycans
        b_heavy = parsed["heavy_coords"].get("B")
        d_heavy = parsed["heavy_coords"].get("D") if ("D" in parsed["heavy_coords"]) else None
        g_parts = [parsed["heavy_coords"][g] for g in gly_chs if g in parsed["heavy_coords"]]
        g_heavy = np.vstack(g_parts) if g_parts else None

        clash_b, sev_b, min_b = _clash_stats(tox_heavy, b_heavy, clash_cut, sev_cut)
        clash_d, sev_d, min_d = _clash_stats(tox_heavy, d_heavy, clash_cut, sev_cut)
        _, _, min_g = _clash_stats(tox_heavy, g_heavy, clash_cut, sev_cut)

        # Fraction of toxin heavy atoms encapsulated within 4.5 A of channel B
        # (catches central-cavity / transmembrane-interior swallowing even when Boltz2 dilates S6)
        tox_buried_frac_45 = float("nan")
        if b_heavy is not None and len(b_heavy) > 0 and len(tox_heavy) > 0:
            b_tree_45 = cKDTree(b_heavy)
            d_tox_to_b, _ = b_tree_45.query(tox_heavy, k=1)
            tox_buried_frac_45 = float(np.mean(d_tox_to_b < 4.5))
        buried_in_channel = int(np.isfinite(tox_buried_frac_45) and tox_buried_frac_45 > 0.75)

        # Quick residue contact counts (detects sticky truncated-D-only binding!)
        n_b_4a = _n_res_contacts(tox_heavy, parsed, "B", contact_cut)
        n_d_4a = _n_res_contacts(tox_heavy, parsed, "D", contact_cut) if d_heavy is not None else 0
        d_only_sticky = int(d_heavy is not None and n_d_4a > 0 and n_b_4a == 0)

        # Explicit toxin disulfide check
        n_ss_exp = len(exp_ss)
        n_ss_ok = 0
        max_ss_dist = float("nan")
        if n_ss_exp > 0:
            dists = []
            for c1, p1, c2, p2 in exp_ss:
                s1 = parsed["cys_sg"].get((c1, p1))
                s2 = parsed["cys_sg"].get((c2, p2))
                if s1 is not None and s2 is not None:
                    d = float(np.linalg.norm(s1 - s2))
                    dists.append(d)
                    if d <= 2.5:
                        n_ss_ok += 1
            if dists:
                max_ss_dist = float(max(dists))
        ss_pass = int(n_ss_ok == n_ss_exp)

        b_seq, _, b_coords = _chain_seq_and_coords(parsed, "B") if "B" in parsed["ca_coords"] else ("", [], np.zeros((0, 3)))

        # Membrane orientation & topology (OPM frame)
        opm_x = opm_y = opm_z = opm_r = opm_theta = opm_rmsd = float("nan")
        vside = "unknown"
        topo_pass = 0
        R_opm = t_opm = None
        if opm_entry is not None and len(b_coords) >= 50 and len(tox_ca) > 0:
            if opm_pairs_cache is None:
                opm_pairs_cache, _ = _aligned_index_pairs(b_seq, opm_entry["seq"])
            if len(opm_pairs_cache) >= 50:
                mob = np.asarray([b_coords[i] for i, _ in opm_pairs_cache], dtype=float)
                tgt = np.asarray([opm_entry["coords"][j] for _, j in opm_pairs_cache], dtype=float)
                R, t, opm_rmsd = kabsch(mob, tgt)
                R_opm, t_opm = R, t
                aligned_tox = tox_ca @ R + t
                rel = aligned_tox.mean(axis=0) - opm_entry["origin"]
                opm_x, opm_y = float(rel[0]), float(rel[1])
                opm_z = float(aligned_tox[:, 2].mean())
                opm_r = float(np.hypot(opm_x, opm_y))
                opm_theta = float(np.degrees(np.arctan2(opm_y, opm_x)))
                if opm_z > mem_half:
                    vside = "extracellular"
                elif opm_z < -mem_half:
                    vside = "intracellular"
                elif opm_z < 10.0 and opm_r < 25.0:
                    vside = "central_pore_cavity"
                elif opm_z < 0.0:
                    vside = "inner_leaflet"
                else:
                    vside = "outer_leaflet"
                topo_pass = int(vside in ("extracellular", "outer_leaflet"))

        # Full-length experimental alpha2delta missing-part clash filter + modeled chain-D pose verification
        full_a2d_status = "not_applicable"
        full_a2d_clash = 0
        full_a2d_sev = 0
        full_a2d_max_ov = 0.0
        full_a2d_min_d = float("nan")
        full_a2d_pass = 1
        a2d_d_opm_z = float("nan")
        a2d_d_com_shift = float("nan")
        a2d_d_rmsd_bframe = float("nan")
        a2d_d_self_rmsd = float("nan")
        a2d_d_pose_status = "not_applicable"
        a2d_d_pose_pass = 1
        R_a = t_a = None
        if a2d_entry is not None and a2d_tree is not None and len(b_coords) >= 50:
            full_a2d_status = a2d_entry["status"]
            if a2d_pairs_cache is None:
                a2d_pairs_cache, _ = _aligned_index_pairs(b_seq, a2d_entry["a1_seq"])
            tox_h_xyz, tox_h_rad = _heavy_with_radii(pdb_path, tox_all_chains)
            if len(a2d_pairs_cache) >= 50 and len(tox_h_xyz) > 0:
                mob = np.asarray([b_coords[i] for i, _ in a2d_pairs_cache], dtype=float)
                tgt = np.asarray([a2d_entry["a1_coords"][j] for _, j in a2d_pairs_cache], dtype=float)
                R_a, t_a, _ = kabsch(mob, tgt)
                tox_aln = tox_h_xyz @ R_a + t_a
                nbrs = a2d_tree.query_ball_point(tox_aln, r=4.0)
                min_dist = float("inf")
                for ti, d_idxs in enumerate(nbrs):
                    if not d_idxs:
                        continue
                    dists = np.linalg.norm(a2d_entry["a2d_xyz"][d_idxs] - tox_aln[ti], axis=1)
                    ov = (tox_h_rad[ti] + a2d_entry["a2d_rad"][d_idxs]) - dists
                    md = float(dists.min())
                    if md < min_dist:
                        min_dist = md
                    mo = float(ov.max())
                    if mo > full_a2d_max_ov:
                        full_a2d_max_ov = mo
                    full_a2d_clash += int(np.sum(ov > FULL_A2D_CLASH_OVERLAP_A))
                    full_a2d_sev += int(np.sum(ov > FULL_A2D_SEVERE_OVERLAP_A))
                if np.isfinite(min_dist):
                    full_a2d_min_d = min_dist
                full_a2d_pass = int(full_a2d_sev == 0 and full_a2d_clash < 5)

            # Verify modeled chain D (alpha2delta) position, orientation, and OPM side vs experimental cryo-EM
            if d_heavy is not None and "D" in parsed["ca_coords"] and R_a is not None:
                d_seq, _, d_coords = _chain_seq_and_coords(parsed, "D")
                if len(d_coords) >= 50 and len(a2d_entry["a2d_ca_coords"]) >= 50:
                    if R_opm is not None and t_opm is not None:
                        d_opm = d_coords @ R_opm + t_opm
                        a2d_d_opm_z = float(d_opm[:, 2].mean())
                    if a2d_d_pairs_cache is None:
                        a2d_d_pairs_cache = _exact_kmer_pairs(d_seq, a2d_entry["a2d_ca_seq"], k=8)
                        if len(a2d_d_pairs_cache) < 50:
                            a2d_d_pairs_cache, _ = _aligned_index_pairs(d_seq, a2d_entry["a2d_ca_seq"])
                    if len(a2d_d_pairs_cache) >= 50:
                        dm_idx = [i for i, _ in a2d_d_pairs_cache]
                        dr_idx = [j for _, j in a2d_d_pairs_cache]
                        d_in_ref = d_coords @ R_a + t_a
                        ref_d_core = a2d_entry["a2d_ca_coords"][dr_idx]
                        mod_d_core = d_in_ref[dm_idx]
                        a2d_d_com_shift = float(np.linalg.norm(mod_d_core.mean(axis=0) - ref_d_core.mean(axis=0)))
                        a2d_d_rmsd_bframe = float(np.sqrt(np.mean(np.sum((mod_d_core - ref_d_core) ** 2, axis=1))))
                        _, _, a2d_d_self_rmsd = kabsch(d_coords[dm_idx], ref_d_core)
                        if np.isfinite(a2d_d_opm_z) and a2d_d_opm_z <= 0.0:
                            a2d_d_pose_status = "MISPLACED_INTRACELLULAR"
                            a2d_d_pose_pass = 0
                        elif a2d_d_com_shift <= 10.0 and a2d_d_rmsd_bframe <= 12.0:
                            a2d_d_pose_status = "PASS"
                            a2d_d_pose_pass = 1
                        else:
                            a2d_d_pose_status = "SHIFTED_OR_ROTATED"
                            a2d_d_pose_pass = 0
                        # When full-length alpha2delta (>=800 aa) is explicitly modeled,
                        # trust explicit chain-D pose + direct A-vs-D clash checks rather than
                        # the rigid missing-Cache2-4 proxy overlay (designed for truncated 346-aa D).
                        if len(d_coords) >= 800:
                            full_a2d_status = "explicit_full_a2d_modeled"
                            full_a2d_pass = int(a2d_d_pose_pass == 1)

        b_clash_pass = int(sev_b == 0)
        d_clash_pass = int(sev_d == 0)
        if not topo_pass:
            if vside == "central_pore_cavity":
                stage = "troubleshoot_central_cavity"
            elif vside == "inner_leaflet":
                stage = "troubleshoot_inner_leaflet"
            else:
                stage = "troubleshoot_intracellular"
        elif buried_in_channel:
            stage = "troubleshoot_buried_in_channel"
        elif not b_clash_pass:
            stage = "troubleshoot_channel_B_clash"
        elif not d_clash_pass:
            stage = "troubleshoot_alpha2delta_D_clash"
        elif not full_a2d_pass:
            stage = "troubleshoot_full_alpha2delta_clash"
        elif d_only_sticky:
            stage = "troubleshoot_D_only_sticky"
        elif not ss_pass:
            stage = "troubleshoot_disulfide"
        else:
            stage = "promising_candidate"

        rows.append({
            "complex_id": cid,
            "toxin_id": tid,
            "entity_group": meta.get("entity_group", "peptide"),
            "toxin_name": meta.get("toxin_name", ""),
            "channel": channel,
            "seed": seed,
            "pdb_path": str(pdb_path),
            "toxin_chains": "+".join(tox_prots),
            "has_alpha2delta_D": int(d_heavy is not None),
            "confidence_score": round(conf["confidence_score"], 4) if pd.notna(conf["confidence_score"]) else np.nan,
            "iptm": round(conf["iptm"], 4) if pd.notna(conf["iptm"]) else np.nan,
            "chain_AB_iptm": round(conf["chain_AB_iptm"], 4) if pd.notna(conf["chain_AB_iptm"]) else np.nan,
            "chain_A_to_B_iptm": round(conf["chain_A_to_B_iptm"], 4) if pd.notna(conf["chain_A_to_B_iptm"]) else np.nan,
            "chain_B_to_A_iptm": round(conf["chain_B_to_A_iptm"], 4) if pd.notna(conf["chain_B_to_A_iptm"]) else np.nan,
            "chain_AD_iptm": round(conf["chain_AD_iptm"], 4) if pd.notna(conf["chain_AD_iptm"]) else np.nan,
            "chain_BD_iptm": round(conf["chain_BD_iptm"], 4) if pd.notna(conf["chain_BD_iptm"]) else np.nan,
            "complex_ipde": round(conf["complex_ipde"], 4) if pd.notna(conf["complex_ipde"]) else np.nan,
            "ptm": round(conf["ptm"], 4) if pd.notna(conf["ptm"]) else np.nan,
            "complex_plddt": round(conf["complex_plddt"], 4) if pd.notna(conf["complex_plddt"]) else np.nan,
            "toxin_mean_plddt": round(tox_mean_pl, 2) if pd.notna(tox_mean_pl) else np.nan,
            "n_ss_expected": n_ss_exp,
            "n_ss_formed": n_ss_ok,
            "max_ss_dist_A": round(max_ss_dist, 2) if pd.notna(max_ss_dist) else np.nan,
            "ss_filter_pass": ss_pass,
            "n_B_contacts_4A": n_b_4a,
            "n_D_contacts_4A": n_d_4a,
            "d_only_sticky": d_only_sticky,
            "toxin_buried_frac_45A": round(tox_buried_frac_45, 3) if pd.notna(tox_buried_frac_45) else np.nan,
            "buried_in_channel": buried_in_channel,
            "clash_B_pairs": clash_b,
            "severe_clash_B": sev_b,
            "min_dist_B_A": round(min_b, 2) if pd.notna(min_b) else np.nan,
            "clash_D_pairs": clash_d,
            "severe_clash_D": sev_d,
            "min_dist_D_A": round(min_d, 2) if pd.notna(min_d) else np.nan,
            "min_dist_glycan_A": round(min_g, 2) if pd.notna(min_g) else np.nan,
            "full_a2d_ref_status": full_a2d_status,
            "full_a2d_clash_pairs": full_a2d_clash,
            "full_a2d_severe_clashes": full_a2d_sev,
            "full_a2d_max_overlap_A": round(full_a2d_max_ov, 2),
            "full_a2d_min_dist_A": round(full_a2d_min_d, 2) if pd.notna(full_a2d_min_d) else np.nan,
            "full_a2d_filter_pass": full_a2d_pass,
            "a2d_D_opm_z_A": round(a2d_d_opm_z, 2) if pd.notna(a2d_d_opm_z) else np.nan,
            "a2d_D_com_shift_A": round(a2d_d_com_shift, 2) if pd.notna(a2d_d_com_shift) else np.nan,
            "a2d_D_rmsd_in_Bframe_A": round(a2d_d_rmsd_bframe, 2) if pd.notna(a2d_d_rmsd_bframe) else np.nan,
            "a2d_D_self_fold_rmsd_A": round(a2d_d_self_rmsd, 2) if pd.notna(a2d_d_self_rmsd) else np.nan,
            "a2d_D_pose_status": a2d_d_pose_status,
            "a2d_D_pose_pass": a2d_d_pose_pass,
            "opm_x_A": round(opm_x, 2) if pd.notna(opm_x) else np.nan,
            "opm_y_A": round(opm_y, 2) if pd.notna(opm_y) else np.nan,
            "opm_z_A": round(opm_z, 2) if pd.notna(opm_z) else np.nan,
            "opm_r_A": round(opm_r, 2) if pd.notna(opm_r) else np.nan,
            "opm_theta_deg": round(opm_theta, 1) if pd.notna(opm_theta) else np.nan,
            "opm_fit_rmsd_A": round(opm_rmsd, 2) if pd.notna(opm_rmsd) else np.nan,
            "vertical_side": vside,
            "topology_filter_pass": topo_pass,
            "channel_clash_pass": b_clash_pass,
            "alpha2delta_clash_pass": d_clash_pass,
            "selection_stage": stage,
            "retained": int(stage == "promising_candidate"),
            "site_class": meta.get("site_class", "Undefined/other"),
            "predicted_location": meta.get("predicted_location", "Other"),
            "evidence_tier": meta.get("evidence_tier", ""),
            "hex_code": meta.get("hex_code", "#666666"),
        })
    return rows


def run_stage1(
    predictions_dir: Path,
    out_dir: Path,
    opm_dir: Path,
    workers: int = 4,
    filter_ids: set[str] | None = None,
    a2d_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg = load_config()
    master_lookup = load_master_lookup()
    opm_cache = _load_opm_cache(opm_dir)
    a2d_root = a2d_dir or (REPO_ROOT / "data" / "references" / "alpha2delta_full")
    a2d_cache = _load_full_a2d_cache(a2d_root)
    print(f"[Stage 1] Loaded {len(a2d_cache)} full-length experimental alpha2delta references from {a2d_root}")

    complexes = discover_v5_complexes(predictions_dir, filter_ids=filter_ids)
    if not complexes:
        raise SystemExit(f"No v5 complexes found in {predictions_dir}")

    all_rows: list[dict[str, Any]] = []
    if workers <= 1:
        for cpx in complexes:
            all_rows.extend(_process_complex(cpx, opm_cache, a2d_cache, cfg, master_lookup))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_complex, cpx, opm_cache, a2d_cache, cfg, master_lookup) for cpx in complexes]
            for fut in as_completed(futs):
                all_rows.extend(fut.result())

    df = pd.DataFrame(all_rows).sort_values(["complex_id", "seed"]).reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "model_qc_and_opm.csv", index=False)

    summary = (
        df.groupby(["complex_id", "toxin_id", "entity_group", "toxin_name", "channel", "site_class", "evidence_tier", "hex_code"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            n_retained=("retained", "sum"),
            retained_fraction=("retained", "mean"),
            topo_pass_fraction=("topology_filter_pass", "mean"),
            clash_B_pass_fraction=("channel_clash_pass", "mean"),
            clash_D_pass_fraction=("alpha2delta_clash_pass", "mean"),
            full_a2d_pass_fraction=("full_a2d_filter_pass", "mean"),
            d_only_sticky_fraction=("d_only_sticky", "mean"),
            ss_pass_fraction=("ss_filter_pass", "mean"),
            has_alpha2delta_D=("has_alpha2delta_D", "max"),
            a2d_D_pose_pass_fraction=("a2d_D_pose_pass", "mean"),
            a2d_D_median_com_shift_A=("a2d_D_com_shift_A", "median"),
            a2d_D_median_rmsd_in_Bframe_A=("a2d_D_rmsd_in_Bframe_A", "median"),
            a2d_D_median_opm_z_A=("a2d_D_opm_z_A", "median"),
            mean_iptm=("iptm", "mean"),
            mean_chain_AB_iptm=("chain_AB_iptm", "mean"),
            median_chain_AB_iptm=("chain_AB_iptm", "median"),
            mean_chain_B_to_A_iptm=("chain_B_to_A_iptm", "mean"),
            mean_chain_AD_iptm=("chain_AD_iptm", "mean"),
            mean_complex_ipde=("complex_ipde", "mean"),
            mean_toxin_plddt=("toxin_mean_plddt", "mean"),
            median_opm_z_A=("opm_z_A", "median"),
            min_dist_D_median_A=("min_dist_D_A", "median"),
            touches_alpha2delta_frac=("min_dist_D_A", lambda s: float(np.mean(s.dropna() <= 4.0)) if s.notna().any() else np.nan),
        )
    )
    ret_ab = (
        df[df["retained"] == 1]
        .groupby("complex_id", as_index=False)
        .agg(
            retained_mean_chain_AB_iptm=("chain_AB_iptm", "mean"),
            retained_mean_chain_B_to_A_iptm=("chain_B_to_A_iptm", "mean"),
        )
    )
    summary = summary.merge(ret_ab, on="complex_id", how="left")
    summary["retained_fraction"] = summary["retained_fraction"].round(3)
    summary["full_a2d_pass_fraction"] = summary["full_a2d_pass_fraction"].round(3)
    summary["a2d_D_pose_pass_fraction"] = summary["a2d_D_pose_pass_fraction"].round(3)
    summary.to_csv(out_dir / "complex_qc_summary.csv", index=False)
    print(f"[Stage 1] Scored {len(df)} models across {len(summary)} complexes -> {out_dir}")
    print(f"[Stage 1] Model stage counts: {df['selection_stage'].value_counts().to_dict()}")
    sub_d = df[df["a2d_D_pose_status"] != "not_applicable"]
    if len(sub_d):
        ch_audit = (
            sub_d.groupby("channel")
            .agg(
                n_models=("seed", "count"),
                n_pass=("a2d_D_pose_pass", "sum"),
                med_opm_z=("a2d_D_opm_z_A", "median"),
                med_com_shift=("a2d_D_com_shift_A", "median"),
                med_rmsd_Bframe=("a2d_D_rmsd_in_Bframe_A", "median"),
                max_rmsd_Bframe=("a2d_D_rmsd_in_Bframe_A", "max"),
            )
            .round(2)
        )
        print("[Stage 1] Modeled chain-D (alpha2delta) pose vs experimental cryo-EM & OPM:")
        print(ch_audit.to_string())
    return df, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1: v5 QC, topology, direct B/D + full-length experimental a2d clashes, disulfides")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opm-dir", type=Path, default=REPO_ROOT / "data" / "opm")
    ap.add_argument("--a2d-dir", type=Path, default=REPO_ROOT / "data" / "references" / "alpha2delta_full")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="Optional comma-separated complex IDs for smoke testing")
    args = ap.parse_args()
    fids = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    run_stage1(args.predictions, args.out, args.opm_dir, workers=args.workers, filter_ids=fids, a2d_dir=args.a2d_dir)


if __name__ == "__main__":
    main()
