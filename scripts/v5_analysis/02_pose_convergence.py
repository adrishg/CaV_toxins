#!/usr/bin/env python3
"""Stage 2: Channel-core-aligned toxin pose convergence, multi-threshold sweep
(2.0 - 4.0 A), interface contact-Jaccard validation, pose outcome triage,
representative PDB export (1 medoid for dominant, 2 medoids for bimodal), and
next_sampling_queue.csv for higher-sampling expansion.
"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from v5_io import REPO_ROOT, kabsch, load_config, load_master_lookup, parse_pdb_fast


def _load_core_windows(config_path: Path) -> dict[str, list[tuple[int, int]]]:
    data = json.loads(config_path.read_text())
    windows: dict[str, list[tuple[int, int]]] = {}
    for ch, info in data.get("channels", {}).items():
        windows[ch] = [(int(s["range"][0]), int(s["range"][1])) for s in info.get("segments", [])]
    return windows


def _in_windows(resnum: int, wins: list[tuple[int, int]]) -> bool:
    return any(lo <= resnum <= hi for lo, hi in wins)


def _contact_set_B(parsed: dict[str, Any], tox_chains: list[str], cutoff: float = 4.0) -> set[int]:
    """Return set of chain-B residue numbers within cutoff A of toxin heavy atoms."""
    tox_parts = [parsed["heavy_coords"][c] for c in tox_chains if c in parsed["heavy_coords"]]
    b_xyz = parsed["heavy_coords"].get("B")
    if not tox_parts or b_xyz is None or len(b_xyz) == 0:
        return set()
    tox_xyz = np.vstack(tox_parts)
    tree = cKDTree(tox_xyz)
    dists, _ = tree.query(b_xyz, k=1)
    b_res = parsed["heavy_resnums"]["B"]
    return {b_res[i] for i in np.where(dists <= cutoff)[0]}


def _contact_pairs_AB(parsed: dict[str, Any], tox_chains: list[str], cutoff: float = 4.0) -> set[tuple[str, int, int]]:
    """Return set of (toxin_chain, toxin_resnum, channel_B_resnum) residue-pair contacts
    within cutoff A of heavy atoms — catches small-peptide flips/rotations inside the same pocket."""
    b_xyz = parsed["heavy_coords"].get("B")
    if b_xyz is None or len(b_xyz) == 0:
        return set()
    b_res = parsed["heavy_resnums"]["B"]
    b_tree = cKDTree(b_xyz)
    pairs: set[tuple[str, int, int]] = set()
    for ch in tox_chains:
        t_xyz = parsed["heavy_coords"].get(ch)
        if t_xyz is None or len(t_xyz) == 0:
            continue
        t_res = parsed["heavy_resnums"][ch]
        t_tree = cKDTree(t_xyz)
        hits = t_tree.query_ball_tree(b_tree, r=cutoff)
        for ti, b_indices in enumerate(hits):
            if not b_indices:
                continue
            tr = int(t_res[ti])
            for bi in b_indices:
                pairs.add((ch, tr, int(b_res[bi])))
    return pairs


def _greedy_medoid_clusters(rmsd_mat: np.ndarray, threshold: float) -> list[list[int]]:
    """Deterministic greedy medoid-seeded clustering at `threshold` A (largest cluster first)."""
    n = rmsd_mat.shape[0]
    unassigned = set(range(n))
    clusters: list[list[int]] = []
    while unassigned:
        # Pick seed with most unassigned neighbors within threshold (tie-break: lowest mean RMSD)
        best_seed = None
        best_nbrs: list[int] = []
        best_mean = float("inf")
        for i in sorted(unassigned):
            nbrs = sorted(j for j in unassigned if rmsd_mat[i, j] <= threshold)
            m_rmsd = float(np.mean([rmsd_mat[i, j] for j in nbrs])) if nbrs else float("inf")
            if len(nbrs) > len(best_nbrs) or (len(nbrs) == len(best_nbrs) and m_rmsd < best_mean):
                best_seed, best_nbrs, best_mean = i, nbrs, m_rmsd
        clusters.append(best_nbrs)
        unassigned -= set(best_nbrs)
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters


def _cluster_medoid(members: list[int], rmsd_mat: np.ndarray, conf_scores: list[float]) -> int:
    """Return medoid index inside `members` (lowest mean intra-cluster RMSD, tie-break highest confidence)."""
    if len(members) == 1:
        return members[0]
    return min(
        members,
        key=lambda i: (
            float(np.mean([rmsd_mat[i, j] for j in members])),
            -(conf_scores[i] if pd.notna(conf_scores[i]) else -1.0),
        ),
    )


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    v1 = a - b
    v2 = c - b
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denom < 1e-12:
        return 104.0
    return float(np.degrees(np.arccos(np.clip(float(np.dot(v1, v2)) / denom, -1.0, 1.0))))


def _dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = float(np.linalg.norm(b1))
    if n1 < 1e-12:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))


def _ss_strain_kj(chi1: float, chi2: float, chi3: float, chi2p: float, chi1p: float) -> float:
    """Katz & Kossiakoff / Schmidt-Hogg empirical disulfide torsional strain energy (kJ/mol)."""
    r = np.radians
    return float(
        8.37 * (1.0 + np.cos(3.0 * r(chi1)))
        + 8.37 * (1.0 + np.cos(3.0 * r(chi1p)))
        + 4.18 * (1.0 + np.cos(3.0 * r(chi2)))
        + 4.18 * (1.0 + np.cos(3.0 * r(chi2p)))
        + 14.64 * (1.0 + np.cos(2.0 * r(chi3)))
        + 2.51 * (1.0 + np.cos(3.0 * r(chi3)))
    )


def _score_toxin_chemistry(
    parsed: dict[str, Any],
    tox_chains: list[str],
    n_ss_expected: float,
    clash_b_pairs: float,
) -> dict[str, Any]:
    """Evaluate toxin stereochemistry: disulfide bond lengths/angles/chi3/strain energy,
    cis non-Pro peptide bonds, backbone C-N breaks, and intramolecular steric clashes."""
    res_atoms: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    res_names: dict[tuple[str, int], str] = {}
    tox_heavy_xyz: list[np.ndarray] = []
    tox_heavy_meta: list[tuple[str, int, str]] = []

    for ch in tox_chains:
        coords = parsed["heavy_coords"].get(ch)
        rnums = parsed["heavy_resnums"].get(ch, [])
        anames = parsed["heavy_atoms"].get(ch, [])
        rname_map = parsed["ca_resname"].get(ch, {})
        if coords is None or len(coords) == 0:
            continue
        for xyz, rnum, raw_aname in zip(coords, rnums, anames):
            aname = str(raw_aname).split(":")[-1]
            key = (ch, int(rnum))
            if key not in res_atoms:
                res_atoms[key] = {}
                res_names[key] = str(rname_map.get(int(rnum), "UNK"))
            if aname not in res_atoms[key]:
                res_atoms[key][aname] = xyz
            tox_heavy_xyz.append(xyz)
            tox_heavy_meta.append((ch, int(rnum), aname))

    # 1. Pair all CYS SG atoms across toxin chains by greedy shortest distance <= 2.8 A
    cys_keys = [
        k for k, amap in sorted(res_atoms.items())
        if res_names.get(k) == "CYS" and all(a in amap for a in ("N", "CA", "CB", "SG"))
    ]
    pair_cands: list[tuple[float, int, int]] = []
    for i in range(len(cys_keys)):
        sg1 = res_atoms[cys_keys[i]]["SG"]
        for j in range(i + 1, len(cys_keys)):
            sg2 = res_atoms[cys_keys[j]]["SG"]
            d = float(np.linalg.norm(sg1 - sg2))
            if d <= 2.8:
                pair_cands.append((d, i, j))
    pair_cands.sort(key=lambda x: x[0])

    used_cys: set[int] = set()
    ss_pairs_keys: set[tuple[tuple[str, int], tuple[str, int]]] = set()
    ss_dists: list[float] = []
    ss_angs: list[float] = []
    ss_chi3s: list[float] = []
    ss_energies: list[float] = []

    for d, i, j in pair_cands:
        if i in used_cys or j in used_cys:
            continue
        used_cys.add(i)
        used_cys.add(j)
        k1, k2 = cys_keys[i], cys_keys[j]
        ss_pairs_keys.add((k1, k2))
        ss_pairs_keys.add((k2, k1))
        a1, a2 = res_atoms[k1], res_atoms[k2]
        n1, ca1, cb1, sg1 = a1["N"], a1["CA"], a1["CB"], a1["SG"]
        n2, ca2, cb2, sg2 = a2["N"], a2["CA"], a2["CB"], a2["SG"]
        ang1 = _angle_deg(cb1, sg1, sg2)
        ang2 = _angle_deg(cb2, sg2, sg1)
        c1 = _dihedral_deg(n1, ca1, cb1, sg1)
        c2 = _dihedral_deg(ca1, cb1, sg1, sg2)
        c3 = _dihedral_deg(cb1, sg1, sg2, cb2)
        c2p = _dihedral_deg(ca2, cb2, sg2, sg1)
        c1p = _dihedral_deg(n2, ca2, cb2, sg2)
        ss_dists.append(d)
        ss_angs.extend([ang1, ang2])
        ss_chi3s.append(c3)
        ss_energies.append(_ss_strain_kj(c1, c2, c3, c2p, c1p))

    # 2. Backbone peptide bond lengths & cis non-Pro omega dihedrals
    n_cis_nonpro = 0
    n_cn_breaks = 0
    for ch in tox_chains:
        ch_res = sorted(r for (c, r) in res_atoms.keys() if c == ch)
        for r1, r2 in zip(ch_res, ch_res[1:]):
            if r2 != r1 + 1:
                continue
            a1, a2 = res_atoms[(ch, r1)], res_atoms[(ch, r2)]
            if "C" in a1 and "N" in a2:
                d_cn = float(np.linalg.norm(a1["C"] - a2["N"]))
                if abs(d_cn - 1.33) > 0.15:
                    n_cn_breaks += 1
                if res_names.get((ch, r2)) != "PRO" and "CA" in a1 and "CA" in a2:
                    om = _dihedral_deg(a1["CA"], a1["C"], a2["N"], a2["CA"])
                    if abs(om) < 35.0:
                        n_cis_nonpro += 1

    # 3. Intramolecular toxin steric clashes (non-bonded heavy atoms < 1.90 A)
    n_intra_clashes = 0
    if len(tox_heavy_xyz) > 4:
        arr = np.asarray(tox_heavy_xyz, dtype=float)
        tree = cKDTree(arr)
        for i, j in tree.query_pairs(r=1.90):
            c1, r1, at1 = tox_heavy_meta[i]
            c2, r2, at2 = tox_heavy_meta[j]
            if c1 == c2 and abs(r1 - r2) <= 1:
                continue
            if at1 == "SG" and at2 == "SG" and ((c1, r1), (c2, r2)) in ss_pairs_keys:
                continue
            n_intra_clashes += 1

    # 4. Composite stereochemical penalty (lower is cleaner; balanced across SS distance,
    #    CB-SG-SG angles, chi3/torsional strain energy, backbone cis/breaks, and clashes)
    n_exp = int(n_ss_expected) if pd.notna(n_ss_expected) else 0
    missing_ss = max(0, n_exp - len(ss_dists)) if n_exp > 0 else 0
    d_pen = sum((max(0.0, abs(d - 2.03) - 0.05) / 0.15) ** 2 for d in ss_dists)
    severe_d = sum(1 for d in ss_dists if d < 1.50 or d > 2.35)
    ang_pen = sum((max(0.0, abs(a - 104.0) - 6.0) / 8.0) ** 2 for a in ss_angs)
    chi3_pen = sum((max(0.0, abs(abs(c3) - 87.0) - 18.0) / 18.0) ** 2 for c3 in ss_chi3s)
    mean_e = float(np.mean(ss_energies)) if ss_energies else 0.0
    max_e = float(np.max(ss_energies)) if ss_energies else 0.0
    e_pen = (0.4 * mean_e + 0.6 * max_e) / 5.0 if ss_energies else 0.0
    clash_b = float(clash_b_pairs) if pd.notna(clash_b_pairs) else 0.0

    chem_penalty = (
        200.0 * missing_ss
        + 40.0 * severe_d
        + 6.0 * d_pen
        + 3.0 * ang_pen
        + 5.0 * chi3_pen
        + 2.5 * e_pen
        + 80.0 * n_cis_nonpro
        + 50.0 * n_cn_breaks
        + 15.0 * n_intra_clashes
        + 5.0 * clash_b
    )

    min_d = min(ss_dists) if ss_dists else np.nan
    max_d = max(ss_dists) if ss_dists else np.nan
    max_d_dev = max((abs(d - 2.03) for d in ss_dists), default=np.nan)
    max_ang_dev = max((abs(a - 104.0) for a in ss_angs), default=np.nan)
    min_abs_chi3 = min((abs(c3) for c3 in ss_chi3s), default=np.nan)
    max_abs_chi3 = max((abs(c3) for c3 in ss_chi3s), default=np.nan)

    if (
        missing_ss == 0
        and n_cis_nonpro == 0
        and n_cn_breaks == 0
        and n_intra_clashes == 0
        and (not ss_dists or (min_d >= 1.85 and max_d <= 2.20))
        and (pd.isna(max_ang_dev) or max_ang_dev <= 15.0)
        and (not ss_energies or max_e <= 22.0)
    ):
        chem_grade = "CLEAN"
    elif (
        missing_ss == 0
        and n_cis_nonpro == 0
        and n_cn_breaks == 0
        and n_intra_clashes == 0
        and (not ss_dists or (min_d >= 1.60 and max_d <= 2.30))
        and (not ss_energies or max_e <= 25.0)
    ):
        chem_grade = "BOLTZ_COMPRESSED_SS"
    else:
        chem_grade = "NEEDS_RELAXATION"

    return {
        "chem_n_ss_geom": len(ss_dists),
        "chem_missing_ss": missing_ss,
        "chem_ss_min_d_A": round(float(min_d), 3) if pd.notna(min_d) else np.nan,
        "chem_ss_mean_d_A": round(float(np.mean(ss_dists)), 3) if ss_dists else np.nan,
        "chem_ss_max_d_dev_A": round(float(max_d_dev), 3) if pd.notna(max_d_dev) else np.nan,
        "chem_ss_max_ang_dev_deg": round(float(max_ang_dev), 1) if pd.notna(max_ang_dev) else np.nan,
        "chem_ss_min_abs_chi3_deg": round(float(min_abs_chi3), 1) if pd.notna(min_abs_chi3) else np.nan,
        "chem_ss_max_abs_chi3_deg": round(float(max_abs_chi3), 1) if pd.notna(max_abs_chi3) else np.nan,
        "chem_ss_mean_E_kJ": round(mean_e, 1) if ss_energies else np.nan,
        "chem_ss_max_E_kJ": round(max_e, 1) if ss_energies else np.nan,
        "chem_n_cis_nonpro": n_cis_nonpro,
        "chem_n_cn_breaks": n_cn_breaks,
        "chem_n_intra_clashes": n_intra_clashes,
        "chem_penalty": round(float(chem_penalty), 2),
        "chem_grade": chem_grade,
    }


def _pick_best_chemistry_rep(
    members: list[int],
    rmsd_mat: np.ndarray,
    conf_scores: list[float],
    chem_scores: list[dict[str, Any]],
) -> int:
    """Select the stereochemically cleanest representative inside a converged pose cluster,
    with gentle tie-breaking toward pose centrality (mean RMSD) and confidence."""
    if len(members) == 1:
        return members[0]

    def _rank_key(i: int) -> float:
        mean_r = float(np.mean([rmsd_mat[i, j] for j in members]))
        conf = conf_scores[i] if pd.notna(conf_scores[i]) else 0.0
        return float(chem_scores[i]["chem_penalty"]) + 1.5 * mean_r - 2.0 * conf

    return min(members, key=_rank_key)


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _build_local_receptor_window(
    s1_members: list[int],
    c_sets: list[set[int]],
    b_common: list[int],
    parsed_list: list[dict[str, Any]],
    tox_chains: list[str],
    pad_aa: int = 15,
    min_ca: int = 30,
) -> list[int]:
    """Automatically derive a local binding-site chain-B residue window from the
    dominant site cluster's 4 A contact residues (+/- pad_aa), supplemented by any
    chain-B C-alpha within 16 A of the site cluster's toxin centroid if needed."""
    if not b_common:
        return []
    b_common_set = set(b_common)
    # Count how many models in the dominant site cluster contact each chain-B residue
    counts: dict[int, int] = {}
    for idx in s1_members:
        for r in c_sets[idx]:
            counts[r] = counts.get(r, 0) + 1
    min_hits = 2 if len(s1_members) >= 3 else 1
    core_contacts = [r for r, cnt in counts.items() if cnt >= min_hits]
    if not core_contacts:
        core_contacts = list(counts.keys())

    local_set: set[int] = set()
    for r in core_contacts:
        for k in range(r - pad_aa, r + pad_aa + 1):
            if k in b_common_set:
                local_set.add(k)

    # Supplement with spatial shell (16 A around toxin heavy centroid of first s1 member)
    # if sequence-padded window is small
    if len(local_set) < min_ca and s1_members:
        p0 = parsed_list[s1_members[0]]
        tox_parts = [p0["heavy_coords"][c] for c in tox_chains if c in p0["heavy_coords"]]
        if tox_parts:
            tox_center = np.vstack(tox_parts).mean(axis=0)
            b_ca_map = p0["ca_coords"].get("B", {})
            for r in b_common:
                xyz = b_ca_map.get(r)
                if xyz is not None and float(np.linalg.norm(xyz - tox_center)) <= 16.0:
                    local_set.add(r)

    return sorted(local_set)


def _cluster_complex(
    cid: str,
    group_rows: list[dict[str, Any]],
    core_windows: dict[str, list[tuple[int, int]]],
    cfg: dict[str, Any],
    master_lookup: dict[str, dict[str, Any]],
    rep_dir: Path,
) -> dict[str, Any]:
    pcfg = cfg["pose_clustering"]
    thresholds = [float(x) for x in pcfg["thresholds_A"]]
    primary_t = float(pcfg["primary_threshold_A"])
    dom_min_frac = float(pcfg["dominant_min_fraction"])
    dom_min_n = int(pcfg["dominant_min_count"])
    global_min_jc = float(pcfg.get("global_min_jaccard", 0.50))
    bi_min_frac = float(pcfg["bimodal_second_min_fraction"])
    bi_min_n = int(pcfg["bimodal_second_min_count"])
    bi_min_jc = float(pcfg.get("bimodal_min_jaccard", 0.50))
    contact_cut = float(pcfg["contact_cutoff_A"])
    site_com_thr = float(pcfg.get("site_com_threshold_A", 5.0))
    local_pad_aa = int(pcfg.get("local_window_pad_aa", 15))
    local_min_ca = int(pcfg.get("local_window_min_ca", 30))
    local_prim_t = float(pcfg.get("local_primary_threshold_A", 3.0))
    local_relax_t = float(pcfg.get("local_relaxed_threshold_A", 3.5))
    local_min_jc_prim = float(pcfg.get("local_min_jaccard_primary", 0.50))
    local_min_jc_relax = float(pcfg.get("local_min_jaccard_relaxed", 0.55))
    site_flex_frac = float(pcfg.get("site_flexible_min_fraction", 0.50))
    site_flex_n = int(pcfg.get("site_flexible_min_count", 4))
    site_flex_jc = float(pcfg.get("site_flexible_min_jaccard", 0.45))

    group_rows = sorted(group_rows, key=lambda r: int(r["seed"]))
    r0 = group_rows[0]
    tid = r0["toxin_id"]
    channel = r0["channel"]
    tox_chains = [c for c in str(r0["toxin_chains"]).split("+") if c]
    meta = master_lookup.get(tid, {})

    n_total = len(group_rows)
    retained_rows = [r for r in group_rows if int(r["retained"]) == 1]
    n_ret = len(retained_rows)

    # Parse retained models (or all models if 0 retained, for diagnostic only)
    active_rows = retained_rows if n_ret > 0 else group_rows
    parsed_list = [parse_pdb_fast(Path(r["pdb_path"])) for r in active_rows]
    conf_scores = [float(r["confidence_score"]) if pd.notna(r["confidence_score"]) else np.nan for r in active_rows]

    # Build aligned CA vectors: channel B core (fallback: all common B) & toxin (A or A+C)
    # Note: __tmCore constructs already have disordered tails/linkers removed so all b_common ARE the TM core
    wins = core_windows.get(channel, [])
    b_common = sorted(set.intersection(*(set(p["ca_coords"].get("B", {}).keys()) for p in parsed_list))) if parsed_list else []
    if "__tmCore" in cid:
        b_fit_keys = b_common
    else:
        b_core = [r for r in b_common if _in_windows(r, wins)] if wins else []
        b_fit_keys = b_core if len(b_core) >= 80 else b_common

    tox_keys = []
    for ch in tox_chains:
        ch_common = sorted(set.intersection(*(set(p["ca_coords"].get(ch, {}).keys()) for p in parsed_list))) if parsed_list else []
        for r in ch_common:
            tox_keys.append((ch, r))

    n = len(active_rows)
    b_arrs = [np.asarray([p["ca_coords"]["B"][r] for r in b_fit_keys], dtype=float) for p in parsed_list]
    t_arrs = [np.asarray([p["ca_coords"][ch][r] for ch, r in tox_keys], dtype=float) for p in parsed_list]
    c_sets = [_contact_set_B(p, tox_chains, contact_cut) for p in parsed_list]
    cp_sets = [_contact_pairs_AB(p, tox_chains, contact_cut) for p in parsed_list]

    # Stage 2a: Global channel-core-aligned toxin pose RMSD, channel-residue Jaccard,
    # and residue-pair (toxin_res, channel_res) Jaccard
    rmsd_mat = np.zeros((n, n), dtype=float)
    jacc_mat = np.ones((n, n), dtype=float)
    pair_jacc_mat = np.ones((n, n), dtype=float)
    com_mat = np.zeros((n, n), dtype=float)
    opm_xyz = np.asarray(
        [[r.get("opm_x_A", np.nan), r.get("opm_y_A", np.nan), r.get("opm_z_A", np.nan)] for r in active_rows],
        dtype=float,
    )
    use_opm_com = n > 0 and not np.isnan(opm_xyz).any()

    for i in range(n):
        for j in range(i + 1, n):
            R, t_vec, _ = kabsch(b_arrs[i], b_arrs[j])
            aligned_t = t_arrs[i] @ R + t_vec
            p_rmsd = float(np.sqrt(np.mean(np.sum((aligned_t - t_arrs[j]) ** 2, axis=1))))
            rmsd_mat[i, j] = rmsd_mat[j, i] = p_rmsd
            jc = _jaccard(c_sets[i], c_sets[j])
            jacc_mat[i, j] = jacc_mat[j, i] = jc
            pjc = _jaccard(cp_sets[i], cp_sets[j])
            pair_jacc_mat[i, j] = pair_jacc_mat[j, i] = pjc
            if use_opm_com:
                d_com = float(np.linalg.norm(opm_xyz[i] - opm_xyz[j]))
            else:
                d_com = float(np.linalg.norm(aligned_t.mean(axis=0) - t_arrs[j].mean(axis=0)))
            com_mat[i, j] = com_mat[j, i] = d_com

    # Stage 2b-1: Site-level pocket clustering by OPM COM distance (<= 5.0 A)
    site_clusters = _greedy_medoid_clusters(com_mat, site_com_thr) if n > 0 else []
    s1 = site_clusters[0] if site_clusters else []
    s1_n = len(s1)
    s1_frac = s1_n / max(1, n_ret) if n_ret > 0 else 0.0
    s1_med_dcom = (
        float(np.median([com_mat[a, b] for ia, a in enumerate(s1) for b in s1[ia + 1:]]))
        if s1_n > 1 else 0.0
    )
    s1_mean_jacc = (
        float(np.mean([jacc_mat[a, b] for ia, a in enumerate(s1) for b in s1[ia + 1:]]))
        if s1_n > 1 else 1.0
    )
    s1_mean_pair_jacc = (
        float(np.mean([pair_jacc_mat[a, b] for ia, a in enumerate(s1) for b in s1[ia + 1:]]))
        if s1_n > 1 else 1.0
    )

    # Stage 2b-2: Automatic local-binding-site receptor window refitting
    b_local_keys = _build_local_receptor_window(
        s1 if s1 else list(range(n)),
        c_sets, b_common, parsed_list, tox_chains,
        pad_aa=local_pad_aa, min_ca=local_min_ca,
    )
    if len(b_local_keys) < 12:
        b_local_keys = b_fit_keys
    b_local_arrs = [np.asarray([p["ca_coords"]["B"][r] for r in b_local_keys], dtype=float) for p in parsed_list]

    local_rmsd_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            R_loc, t_loc, _ = kabsch(b_local_arrs[i], b_local_arrs[j])
            aligned_t_loc = t_arrs[i] @ R_loc + t_loc
            l_rmsd = float(np.sqrt(np.mean(np.sum((aligned_t_loc - t_arrs[j]) ** 2, axis=1))))
            local_rmsd_mat[i, j] = local_rmsd_mat[j, i] = l_rmsd

    # Threshold sweep (both global and local-site refit!)
    sweep_rows = []
    primary_clusters: list[list[int]] = []
    local_clusters_by_thr: dict[float, list[list[int]]] = {}
    for thr in thresholds:
        cls = _greedy_medoid_clusters(rmsd_mat, thr)
        c1_n_t = len(cls[0]) if cls else 0
        c2_n_t = len(cls[1]) if len(cls) > 1 else 0
        c1_jc_t = float(np.mean([jacc_mat[a, b] for idx_a, a in enumerate(cls[0]) for b in cls[0][idx_a + 1:]])) if c1_n_t > 1 else 1.0
        c1_pjc_t = float(np.mean([pair_jacc_mat[a, b] for idx_a, a in enumerate(cls[0]) for b in cls[0][idx_a + 1:]])) if c1_n_t > 1 else 1.0

        lcls = _greedy_medoid_clusters(local_rmsd_mat, thr)
        local_clusters_by_thr[thr] = lcls
        lc1_n_t = len(lcls[0]) if lcls else 0
        lc1_jc_t = float(np.mean([jacc_mat[a, b] for idx_a, a in enumerate(lcls[0]) for b in lcls[0][idx_a + 1:]])) if lc1_n_t > 1 else 1.0
        lc1_pjc_t = float(np.mean([pair_jacc_mat[a, b] for idx_a, a in enumerate(lcls[0]) for b in lcls[0][idx_a + 1:]])) if lc1_n_t > 1 else 1.0

        sweep_rows.append({
            "complex_id": cid,
            "toxin_id": tid,
            "channel": channel,
            "threshold_A": thr,
            "n_scored": n,
            "n_retained": n_ret,
            "n_clusters": len(cls),
            "cluster1_size": c1_n_t,
            "cluster1_frac": round(c1_n_t / max(1, n), 3),
            "cluster1_mean_jaccard": round(c1_jc_t, 3),
            "cluster1_mean_pair_jaccard": round(c1_pjc_t, 3),
            "cluster2_size": c2_n_t,
            "cluster2_frac": round(c2_n_t / max(1, n), 3),
            "local_n_clusters": len(lcls),
            "local_cluster1_size": lc1_n_t,
            "local_cluster1_frac": round(lc1_n_t / max(1, n), 3),
            "local_cluster1_mean_jaccard": round(lc1_jc_t, 3),
            "local_cluster1_mean_pair_jaccard": round(lc1_pjc_t, 3),
        })
        if abs(thr - primary_t) < 1e-6:
            primary_clusters = cls

    c1 = primary_clusters[0] if primary_clusters else []
    c2 = primary_clusters[1] if len(primary_clusters) > 1 else []
    c1_n, c2_n = len(c1), len(c2)
    c1_frac = c1_n / max(1, n_ret) if n_ret > 0 else 0.0
    c2_frac = c2_n / max(1, n_ret) if n_ret > 0 else 0.0

    # Local-site cluster stats at 3.0 A and 3.5 A
    lcls_30 = local_clusters_by_thr.get(local_prim_t, _greedy_medoid_clusters(local_rmsd_mat, local_prim_t))
    lcls_35 = local_clusters_by_thr.get(local_relax_t, _greedy_medoid_clusters(local_rmsd_mat, local_relax_t))
    lc1_30 = lcls_30[0] if lcls_30 else []
    lc1_35 = lcls_35[0] if lcls_35 else []
    lc1_30_n = len(lc1_30)
    lc1_35_n = len(lc1_35)
    lc1_30_frac = lc1_30_n / max(1, n_ret) if n_ret > 0 else 0.0
    lc1_35_frac = lc1_35_n / max(1, n_ret) if n_ret > 0 else 0.0
    lc1_30_rmsd = float(np.mean([local_rmsd_mat[a, b] for ia, a in enumerate(lc1_30) for b in lc1_30[ia + 1:]])) if lc1_30_n > 1 else 0.0
    lc1_30_jacc = float(np.mean([jacc_mat[a, b] for ia, a in enumerate(lc1_30) for b in lc1_30[ia + 1:]])) if lc1_30_n > 1 else 1.0
    lc1_30_pjacc = float(np.mean([pair_jacc_mat[a, b] for ia, a in enumerate(lc1_30) for b in lc1_30[ia + 1:]])) if lc1_30_n > 1 else 1.0
    lc1_35_rmsd = float(np.mean([local_rmsd_mat[a, b] for ia, a in enumerate(lc1_35) for b in lc1_35[ia + 1:]])) if lc1_35_n > 1 else 0.0
    lc1_35_jacc = float(np.mean([jacc_mat[a, b] for ia, a in enumerate(lc1_35) for b in lc1_35[ia + 1:]])) if lc1_35_n > 1 else 1.0
    lc1_35_pjacc = float(np.mean([pair_jacc_mat[a, b] for ia, a in enumerate(lc1_35) for b in lc1_35[ia + 1:]])) if lc1_35_n > 1 else 1.0

    # Intra-cluster global RMSD, channel-residue Jaccard, and residue-pair Jaccard
    c1_rmsd = float(np.mean([rmsd_mat[a, b] for ia, a in enumerate(c1) for b in c1[ia + 1:]])) if c1_n > 1 else 0.0
    c1_jacc = float(np.mean([jacc_mat[a, b] for ia, a in enumerate(c1) for b in c1[ia + 1:]])) if c1_n > 1 else 1.0
    c1_pjacc = float(np.mean([pair_jacc_mat[a, b] for ia, a in enumerate(c1) for b in c1[ia + 1:]])) if c1_n > 1 else 1.0
    c2_rmsd = float(np.mean([rmsd_mat[a, b] for ia, a in enumerate(c2) for b in c2[ia + 1:]])) if c2_n > 1 else np.nan
    c2_jacc = float(np.mean([jacc_mat[a, b] for ia, a in enumerate(c2) for b in c2[ia + 1:]])) if c2_n > 1 else np.nan
    c2_pjacc = float(np.mean([pair_jacc_mat[a, b] for ia, a in enumerate(c2) for b in c2[ia + 1:]])) if c2_n > 1 else np.nan

    # Two-stage region-aware triage classification (with hard Jaccard gate on global & bimodal!)
    global_dom_pass = (
        c1_frac >= dom_min_frac and c1_n >= dom_min_n
        and c1_jacc >= global_min_jc
    )
    bimodal_pass = (
        c1_n >= bi_min_n and c2_n >= bi_min_n and c2_frac >= bi_min_frac
        and c1_jacc >= bi_min_jc and (pd.notna(c2_jacc) and c2_jacc >= bi_min_jc)
    )
    local_pass_30 = (
        s1_frac >= dom_min_frac and s1_n >= dom_min_n
        and lc1_30_frac >= dom_min_frac and lc1_30_n >= dom_min_n
        and lc1_30_jacc >= local_min_jc_prim
    )
    local_pass_35 = (
        s1_frac >= dom_min_frac and s1_n >= dom_min_n
        and lc1_35_frac >= dom_min_frac and lc1_35_n >= dom_min_n
        and lc1_35_jacc >= local_min_jc_relax
    )
    site_flex_pass = (
        s1_frac >= site_flex_frac and s1_n >= site_flex_n
        and s1_mean_jacc >= site_flex_jc
    )

    if n_ret == 0:
        outcome = "ALL_FILTERED_OUT"
        selected_frame = "none"
        selected_clusters = primary_clusters
        selected_rmsd_mat = rmsd_mat
        n_reps_export = 0
        needs_more_seeds = 1
        rec_extra = 0
    elif global_dom_pass:
        outcome = "DOMINANT_POSE"
        selected_frame = "global_3.0A"
        selected_clusters = primary_clusters
        selected_rmsd_mat = rmsd_mat
        n_reps_export = 1
        needs_more_seeds = 0
        rec_extra = 0
    elif local_pass_30:
        outcome = "DOMINANT_POSE_LOCAL"
        selected_frame = "local_3.0A"
        selected_clusters = lcls_30
        selected_rmsd_mat = local_rmsd_mat
        n_reps_export = 1
        needs_more_seeds = 0
        rec_extra = 0
    elif local_pass_35:
        outcome = "DOMINANT_POSE_LOCAL"
        selected_frame = "local_3.5A"
        selected_clusters = lcls_35
        selected_rmsd_mat = local_rmsd_mat
        n_reps_export = 1
        needs_more_seeds = 0
        rec_extra = 0
    elif bimodal_pass:
        outcome = "BIMODAL_2_CLUSTERS"
        selected_frame = "global_3.0A"
        selected_clusters = primary_clusters
        selected_rmsd_mat = rmsd_mat
        n_reps_export = 2
        needs_more_seeds = 1
        rec_extra = 10
    elif site_flex_pass:
        outcome = "SITE_CONVERGED_FLEXIBLE"
        selected_frame = "site_com5.0A"
        selected_clusters = site_clusters
        selected_rmsd_mat = local_rmsd_mat
        n_reps_export = 1
        needs_more_seeds = 1
        rec_extra = 10
    else:
        outcome = "UNCONVERGED_NEEDS_MORE_SEEDS"
        selected_frame = "global_3.0A"
        selected_clusters = primary_clusters
        selected_rmsd_mat = rmsd_mat
        n_reps_export = 1 if n_ret > 0 else 0
        needs_more_seeds = 1
        rec_extra = 15

    # Score toxin stereochemistry (disulfide distances, CB-SG-SG angles, chi3/strain energy,
    # cis non-Pro peptide bonds, C-N breaks, intra-toxin clashes) for every active model
    chem_scores = [
        _score_toxin_chemistry(
            parsed_list[idx],
            tox_chains,
            active_rows[idx].get("n_ss_expected", 0),
            active_rows[idx].get("clash_B_pairs", 0),
        )
        for idx in range(n)
    ]

    # Export 1 (or 2 if bimodal!) stereochemically best representative PDB(s) from winning cluster
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_manifest_rows = []
    chem_audit_rows = []
    exported_paths = []
    if n_ret > 0:
        for rank_idx, members in enumerate(selected_clusters[:n_reps_export], start=1):
            geom_i = _cluster_medoid(members, selected_rmsd_mat, conf_scores)
            best_i = _pick_best_chemistry_rep(members, selected_rmsd_mat, conf_scores, chem_scores)
            med_row = active_rows[best_i]
            geom_row = active_rows[geom_i]
            best_chem = chem_scores[best_i]
            geom_chem = chem_scores[geom_i]
            switched = int(best_i != geom_i)

            src_pdb = Path(med_row["pdb_path"])
            dst_name = f"{cid}__cluster{rank_idx}_seed{med_row['seed']}_medoid.pdb"
            dst_pdb = rep_dir / dst_name
            shutil.copy2(src_pdb, dst_pdb)
            exported_paths.append(dst_name)
            rep_manifest_rows.append({
                "complex_id": cid,
                "toxin_id": tid,
                "entity_group": meta.get("entity_group", "peptide"),
                "channel": channel,
                "triage_outcome": outcome,
                "selected_frame": selected_frame,
                "cluster_rank": rank_idx,
                "cluster_size": len(members),
                "cluster_frac_of_retained": round(len(members) / max(1, n_ret), 3),
                "medoid_seed": int(med_row["seed"]),
                "geom_medoid_seed": int(geom_row["seed"]),
                "rep_switched_for_chem": switched,
                "medoid_confidence": med_row["confidence_score"],
                "medoid_iptm": med_row["iptm"],
                "medoid_opm_x_A": med_row["opm_x_A"],
                "medoid_opm_y_A": med_row["opm_y_A"],
                "medoid_opm_z_A": med_row["opm_z_A"],
                **best_chem,
                "rep_pdb_filename": dst_name,
                "src_pdb_path": str(src_pdb),
            })
            chem_audit_rows.append({
                "complex_id": cid,
                "toxin_id": tid,
                "channel": channel,
                "triage_outcome": outcome,
                "selected_frame": selected_frame,
                "cluster_rank": rank_idx,
                "cluster_size": len(members),
                "geom_medoid_seed": int(geom_row["seed"]),
                "chem_rep_seed": int(med_row["seed"]),
                "rep_switched_for_chem": switched,
                "rmsd_between_geom_and_chem_A": round(float(selected_rmsd_mat[geom_i, best_i]), 2),
                "geom_chem_penalty": geom_chem["chem_penalty"],
                "chem_rep_penalty": best_chem["chem_penalty"],
                "penalty_reduction": round(float(geom_chem["chem_penalty"] - best_chem["chem_penalty"]), 2),
                "geom_grade": geom_chem["chem_grade"],
                "chem_rep_grade": best_chem["chem_grade"],
                "geom_ss_max_d_dev_A": geom_chem["chem_ss_max_d_dev_A"],
                "chem_ss_max_d_dev_A": best_chem["chem_ss_max_d_dev_A"],
                "geom_ss_max_ang_dev_deg": geom_chem["chem_ss_max_ang_dev_deg"],
                "chem_ss_max_ang_dev_deg": best_chem["chem_ss_max_ang_dev_deg"],
                "geom_ss_max_E_kJ": geom_chem["chem_ss_max_E_kJ"],
                "chem_ss_max_E_kJ": best_chem["chem_ss_max_E_kJ"],
                "geom_n_cis_nonpro": geom_chem["chem_n_cis_nonpro"],
                "chem_n_cis_nonpro": best_chem["chem_n_cis_nonpro"],
                "chem_n_intra_clashes": best_chem["chem_n_intra_clashes"],
                "rep_pdb_filename": dst_name,
            })

    # Per-model cluster assignment rows (global, local, site, winning frame, and stereochemistry)
    cluster_of = {idx: r_i for r_i, mems in enumerate(primary_clusters, start=1) for idx in mems}
    local_cluster_of = {idx: r_i for r_i, mems in enumerate(lcls_30, start=1) for idx in mems}
    site_cluster_of = {idx: r_i for r_i, mems in enumerate(site_clusters, start=1) for idx in mems}
    selected_cluster_of = {idx: r_i for r_i, mems in enumerate(selected_clusters, start=1) for idx in mems}

    model_rows = []
    for idx, r in enumerate(active_rows):
        model_rows.append({
            "complex_id": cid,
            "toxin_id": tid,
            "channel": channel,
            "seed": int(r["seed"]),
            "retained": int(r["retained"]),
            "cluster_rank_3A": cluster_of.get(idx, -1),
            "local_cluster_rank_3A": local_cluster_of.get(idx, -1),
            "site_cluster_rank_com5": site_cluster_of.get(idx, -1),
            "selected_cluster_rank": selected_cluster_of.get(idx, -1),
            "n_contacts_B_4A": len(c_sets[idx]),
            "confidence_score": r["confidence_score"],
            "iptm": r["iptm"],
            "opm_x_A": r["opm_x_A"],
            "opm_y_A": r["opm_y_A"],
            "opm_z_A": r["opm_z_A"],
            **chem_scores[idx],
        })

    c1_med_seed = int(active_rows[_cluster_medoid(c1, rmsd_mat, conf_scores)]["seed"]) if c1 else -1
    c2_med_seed = int(active_rows[_cluster_medoid(c2, rmsd_mat, conf_scores)]["seed"]) if c2 else -1
    sel_c1 = selected_clusters[0] if selected_clusters else []
    sel_c1_jacc = float(np.mean([jacc_mat[a, b] for ia, a in enumerate(sel_c1) for b in sel_c1[ia + 1:]])) if len(sel_c1) > 1 else 1.0
    sel_c1_pjacc = float(np.mean([pair_jacc_mat[a, b] for ia, a in enumerate(sel_c1) for b in sel_c1[ia + 1:]])) if len(sel_c1) > 1 else 1.0
    sel_best_i = _pick_best_chemistry_rep(sel_c1, selected_rmsd_mat, conf_scores, chem_scores) if sel_c1 else -1
    sel_med_seed = int(active_rows[sel_best_i]["seed"]) if sel_best_i >= 0 else -1
    sel_chem = chem_scores[sel_best_i] if sel_best_i >= 0 else {}

    summary_row = {
        "complex_id": cid,
        "toxin_id": tid,
        "entity_group": meta.get("entity_group", "peptide"),
        "toxin_name": meta.get("toxin_name", ""),
        "channel": channel,
        "site_class": meta.get("site_class", "Undefined/other"),
        "evidence_tier": meta.get("evidence_tier", ""),
        "evidence_tier_rank": meta.get("evidence_tier_rank", 99),
        "hex_code": meta.get("hex_code", "#666666"),
        "n_seeds": n_total,
        "n_retained": n_ret,
        "triage_outcome": outcome,
        "selected_frame": selected_frame,
        "primary_threshold_A": primary_t,
        "n_clusters_3A": len(primary_clusters),
        "cluster1_size": c1_n,
        "cluster1_frac": round(c1_frac, 3),
        "cluster1_mean_rmsd_A": round(c1_rmsd, 2),
        "cluster1_mean_jaccard": round(c1_jacc, 3),
        "cluster1_mean_pair_jaccard": round(c1_pjacc, 3),
        "cluster1_medoid_seed": c1_med_seed,
        "cluster2_size": c2_n,
        "cluster2_frac": round(c2_frac, 3),
        "cluster2_mean_rmsd_A": round(c2_rmsd, 2) if pd.notna(c2_rmsd) else np.nan,
        "cluster2_mean_jaccard": round(c2_jacc, 3) if pd.notna(c2_jacc) else np.nan,
        "cluster2_mean_pair_jaccard": round(c2_pjacc, 3) if pd.notna(c2_pjacc) else np.nan,
        "cluster2_medoid_seed": c2_med_seed,
        "site_com5_cluster1_size": s1_n,
        "site_com5_cluster1_frac": round(s1_frac, 3),
        "site_com5_median_dcom_A": round(s1_med_dcom, 2),
        "site_com5_mean_jaccard": round(s1_mean_jacc, 3),
        "site_com5_mean_pair_jaccard": round(s1_mean_pair_jacc, 3),
        "local_window_n_res": len(b_local_keys),
        "local_cluster1_size_3A": lc1_30_n,
        "local_cluster1_frac_3A": round(lc1_30_frac, 3),
        "local_cluster1_mean_rmsd_3A": round(lc1_30_rmsd, 2),
        "local_cluster1_mean_jaccard_3A": round(lc1_30_jacc, 3),
        "local_cluster1_mean_pair_jaccard_3A": round(lc1_30_pjacc, 3),
        "local_cluster1_size_35A": lc1_35_n,
        "local_cluster1_frac_35A": round(lc1_35_frac, 3),
        "local_cluster1_mean_rmsd_35A": round(lc1_35_rmsd, 2),
        "local_cluster1_mean_jaccard_35A": round(lc1_35_jacc, 3),
        "local_cluster1_mean_pair_jaccard_35A": round(lc1_35_pjacc, 3),
        "selected_cluster1_size": len(sel_c1),
        "selected_cluster1_frac": round(len(sel_c1) / max(1, n_ret), 3) if n_ret > 0 else 0.0,
        "selected_cluster1_mean_jaccard": round(sel_c1_jacc, 3),
        "selected_cluster1_mean_pair_jaccard": round(sel_c1_pjacc, 3),
        "selected_medoid_seed": sel_med_seed,
        "rep_chem_grade": sel_chem.get("chem_grade", ""),
        "rep_chem_penalty": sel_chem.get("chem_penalty", np.nan),
        "rep_ss_max_d_dev_A": sel_chem.get("chem_ss_max_d_dev_A", np.nan),
        "rep_ss_max_ang_dev_deg": sel_chem.get("chem_ss_max_ang_dev_deg", np.nan),
        "rep_ss_max_E_kJ": sel_chem.get("chem_ss_max_E_kJ", np.nan),
        "rep_n_cis_nonpro": sel_chem.get("chem_n_cis_nonpro", np.nan),
        "n_reps_exported": len(exported_paths),
        "exported_rep_pdbs": "; ".join(exported_paths),
        "needs_more_seeds": needs_more_seeds,
        "recommended_extra_seeds": rec_extra,
    }
    return {
        "summary": summary_row,
        "sweep": sweep_rows,
        "models": model_rows,
        "reps": rep_manifest_rows,
        "chem_audit": chem_audit_rows,
    }


def run_stage2(
    qc_csv: Path,
    out_dir: Path,
    rep_dir: Path,
    workers: int = 4,
) -> pd.DataFrame:
    cfg = load_config()
    master_lookup = load_master_lookup()
    core_windows = _load_core_windows(REPO_ROOT / "config" / "channel_core_alignment.json")
    qc = pd.read_csv(qc_csv)

    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    for old_pdb in rep_dir.glob("*.pdb"):
        old_pdb.unlink()
    groups = [(cid, df_g.to_dict("records")) for cid, df_g in qc.groupby("complex_id", sort=True)]
    results = []
    if workers <= 1:
        for cid, recs in groups:
            results.append(_cluster_complex(cid, recs, core_windows, cfg, master_lookup, rep_dir))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_cluster_complex, cid, recs, core_windows, cfg, master_lookup, rep_dir) for cid, recs in groups]
            for fut in as_completed(futs):
                results.append(fut.result())

    summaries = pd.DataFrame([r["summary"] for r in results]).sort_values("complex_id").reset_index(drop=True)
    sweeps = pd.DataFrame([row for r in results for row in r["sweep"]]).sort_values(["complex_id", "threshold_A"]).reset_index(drop=True)
    models = pd.DataFrame([row for r in results for row in r["models"]]).sort_values(["complex_id", "seed"]).reset_index(drop=True)
    reps = pd.DataFrame([row for r in results for row in r["reps"]]).sort_values(["complex_id", "cluster_rank"]).reset_index(drop=True)
    chem_audit = pd.DataFrame([row for r in results for row in r["chem_audit"]]).sort_values(["triage_outcome", "complex_id", "cluster_rank"]).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(out_dir / "pose_convergence_summary.csv", index=False)
    sweeps.to_csv(out_dir / "pose_threshold_sweep.csv", index=False)
    models.to_csv(out_dir / "pose_model_clusters.csv", index=False)
    reps.to_csv(rep_dir / "representatives_manifest.csv", index=False)
    chem_audit.to_csv(rep_dir / "representative_chemistry_audit.csv", index=False)

    # Actionable higher-sampling queue (priority-sorted by evidence tier, then outcome)
    qc_sum = pd.read_csv(qc_csv.parent / "complex_qc_summary.csv")
    queue = summaries[summaries["needs_more_seeds"].eq(1)].merge(
        qc_sum[["complex_id", "has_alpha2delta_D", "topo_pass_fraction", "full_a2d_pass_fraction", "d_only_sticky_fraction", "ss_pass_fraction"]],
        on="complex_id", how="left",
    )
    def pick_action(row):
        if pd.notna(row.get("ss_pass_fraction")) and row["ss_pass_fraction"] < 0.50:
            return "FIX_DISULFIDE_YAML"
        if row.get("has_alpha2delta_D", 0) == 1 and (
            (pd.notna(row.get("full_a2d_pass_fraction")) and row["full_a2d_pass_fraction"] < 0.30)
            or (pd.notna(row.get("d_only_sticky_fraction")) and row["d_only_sticky_fraction"] >= 0.50)
        ):
            return "RERUN_ALPHA1_ONLY_NO_D"
        if pd.notna(row.get("topo_pass_fraction")) and row["topo_pass_fraction"] < 0.30:
            return "TROUBLESHOOT_INTRACELLULAR"
        return "ADD_MORE_SEEDS_V5"
    queue["recommended_action"] = queue.apply(pick_action, axis=1)
    queue = queue.sort_values(
        ["evidence_tier_rank", "recommended_action", "triage_outcome", "complex_id"]
    ).reset_index(drop=True)
    queue.to_csv(out_dir / "next_sampling_queue.csv", index=False)

    vc = summaries["triage_outcome"].value_counts().to_dict()
    ac = queue["recommended_action"].value_counts().to_dict() if not queue.empty else {}
    print(f"[Stage 2] Triaged {len(summaries)} complexes: {vc}")
    print(f"[Stage 2] Exported {len(reps)} representative PDBs -> {rep_dir}")
    print(f"[Stage 2] Next-sampling queue: {len(queue)} complexes ({ac}) -> {out_dir / 'next_sampling_queue.csv'}")
    return summaries


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Pose convergence, triage, representative export & sampling queue")
    ap.add_argument("--qc-csv", type=Path, required=True, help="Stage 1 model_qc_and_opm.csv")
    ap.add_argument("--out", type=Path, required=True, help="Output dir for convergence CSVs")
    ap.add_argument("--rep-dir", type=Path, required=True, help="Output dir for 1-2 representative PDBs per complex")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run_stage2(args.qc_csv, args.out, args.rep_dir, workers=args.workers)


if __name__ == "__main__":
    main()
