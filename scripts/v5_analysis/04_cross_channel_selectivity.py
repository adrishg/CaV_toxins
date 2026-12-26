#!/usr/bin/env python3
"""Stage 4: Cross-Channel Pose Comparison & Structure-Based Selectivity Assessment.

Runs locally on synced outputs/v5/ or automatically inside run_v5_pipeline.py on Hive.

Part 1 — Cross-Channel Pose Comparison (same toxin across all its modeled channels):
  * Resolves structural domain annotations across ALL 10 human CaV channels (including
    Cav1.3, Cav3.2, Cav3.3) by projecting curated transmembrane/pore segments across
    the FULL-LENGTH human CaV1.1–CaV3.3 alpha1-subunit sequences (zero cryo-EM loop gaps!)
    with BLOSUM62 affine-gap global alignment + OPM membrane geometry.
  * Compares every multi-channel toxin pair (ch1, ch2) — both converged AND unconverged
    retained extracellular seeds — reporting:
      - Common-frame COM separation (rep_dcom_A) and aligned toxin C-alpha RMSD
      - Toxin paratope Jaccard overlap (same pharmacophore face?)
      - Homologous channel epitope Jaccard overlap (same aligned pocket?)
      - Closest retained extracellular seed distance across unconverged partner runs
        (e.g., Kurtoxin T095 Cav3.1 vs Cav1.2 / Cav3.3)
      - Automatic SITE_SWITCH_FLAG audit (e.g., Pn3a T106 Cav3.1/Cav3.3 VSD-I vs
        Cav1.3 Pore-shoulder; Cd1a T091 Cav2.2 VSD-IV vs Cav3.1 VSD-I) with steric
        alpha2delta overlap and sequence-divergence diagnostics.

Part 2 — Structure-Based Channel Selectivity Assessment (all converged poses):
  * Maps every converged representative pose's 4.0 A chain-B contact residues onto ALL
    10 full-length human CaV1.1–CaV3.3 alpha1-subunit sequences via BLOSUM62 affine-gap
    alignment (avoiding fake gaps from unresolved cryo-EM extracellular loops!), weighted
    with Stage 3 cluster persistence and <=3.2 A critical contacts.
  * Classifies each contact substitution across all 10 human CaV subtypes
    (exact, conservative, charge_flip, non_conservative, gap_indel) AND evaluates steric
    compatibility against full-length experimental alpha2delta complexes for HVA channels.
  * Cross-references predicted pose-transfer compatibility against curated experimental
    activity in data/master/Toxin_channel_pairs.csv and v5 modeling triage.

Disclaimer:
  Pose-transfer contact chemistry is a structural compatibility screen, NOT a calibrated
  binding-affinity prediction. Experimental activity from the curated master database is
  always reported alongside structure-based calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.spatial import cKDTree

from v5_io import (
    AA3_TO_1,
    OPM_MAP,
    REPO_ROOT,
    kabsch,
    load_config,
    parse_pdb_fast,
)

# ---------------------------------------------------------------------------
# Constants & reference paths
# ---------------------------------------------------------------------------

FULL_SEQS_FASTA = REPO_ROOT / "data/references/channel_alignment/human_cav_alpha1_full_sequences.fasta"
FULL_SEQS_META = REPO_ROOT / "data/references/channel_alignment/human_cav_alpha1_full_metadata.csv"
FULL_A2D_DIR = REPO_ROOT / "data/references/alpha2delta_full"
CHANNEL_SEGMENTS_JSON = REPO_ROOT / "config/channel_core_alignment.json"
PAIRS_MASTER_CSV = REPO_ROOT / "data/master/Toxin_channel_pairs.csv"

HUMAN_CAV_ORDER = [
    "Cav1.1", "Cav1.2", "Cav1.3", "Cav1.4",
    "Cav2.1", "Cav2.2", "Cav2.3",
    "Cav3.1", "Cav3.2", "Cav3.3",
]

CONVERGED_TRIAGES = {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"}

CONTACT_CUTOFF_A = 4.0
CRITICAL_CONTACT_CUTOFF_A = 3.2
SAME_POSE_DCOM_A = 10.0
SEED_MATCH_DCOM_A = 10.0

VDW_RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
    "P": 1.80, "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90,
}
A2D_CLASH_OVERLAP_A = 0.40
A2D_SEVERE_OVERLAP_A = 0.80

FULL_A2D_REFS = {
    "Cav1.1": {"file": "CaV_Cav1.3_7UHG_chainA.pdb", "alpha1": "A", "a2d": "D", "status": "proxy"},
    "Cav1.2": {"file": "8WE7.pdb", "alpha1": "A", "a2d": "D", "status": "direct"},
    "Cav1.3": {"file": "CaV_Cav1.3_7UHG_chainA.pdb", "alpha1": "A", "a2d": "D", "status": "direct"},
    "Cav1.4": {"file": "8WE7.pdb", "alpha1": "A", "a2d": "D", "status": "proxy"},
    "Cav2.1": {"file": "8X93.pdb", "alpha1": "A", "a2d": "B", "status": "direct"},
    "Cav2.2": {"file": "7MIX.pdb", "alpha1": "A", "a2d": "D", "status": "direct"},
    "Cav2.3": {"file": "8EPL.pdb", "alpha1": "A", "a2d": "C", "status": "direct"},
}

RESIDUE_GROUPS = {
    "positive": set("KRH"),
    "negative": set("DE"),
    "polar": set("NQST"),
    "hydrophobic": set("AVILM"),
    "aromatic": set("FWY"),
    "special": set("CGP"),
}


# ---------------------------------------------------------------------------
# FASTA / BLOSUM62 Alignment / Chemistry Helpers
# ---------------------------------------------------------------------------

def parse_fasta(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    header: str | None = None
    parts: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if header is not None:
                entries[header] = "".join(parts)
            header = line[1:].strip().split()[0]
            parts = []
        else:
            parts.append(line.strip())
    if header is not None:
        entries[header] = "".join(parts)
    return entries


def residue_class(aa: str) -> str:
    for name, members in RESIDUE_GROUPS.items():
        if aa in members:
            return name
    return "other"


def chemistry_score(ref_aa: str, tgt_aa: str) -> tuple[float, str]:
    if ref_aa == "-" or tgt_aa == "-" or ref_aa == "X" or tgt_aa == "X":
        return 0.0, "gap_indel"
    if ref_aa == tgt_aa:
        return 1.0, "exact"
    rc = residue_class(ref_aa)
    tc = residue_class(tgt_aa)
    if rc == tc and rc != "other":
        return 0.6, "conservative"
    if (rc == "positive" and tc == "negative") or (rc == "negative" and tc == "positive"):
        return 0.0, "charge_flip"
    return 0.0, "non_conservative"


def aligned_index_pairs_gemmi(s1: str, s2: str) -> tuple[list[tuple[int, int]], float]:
    """Fast C++ global alignment (for 3D PDB structural superposition)."""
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


class HumanCaVFullAligner:
    """Full-length 10-channel human CaV1.1–CaV3.3 BLOSUM62 aligner + universal domain map.

    Using full-length sequences eliminates fake gaps caused by unresolved extracellular
    loops in experimental cryo-EM PDB sequences (especially VSD S1-S2 / S3-S4 loops!).
    """

    def __init__(self, fasta_path: Path = FULL_SEQS_FASTA, meta_path: Path = FULL_SEQS_META):
        seqs = parse_fasta(fasta_path)
        meta_df = pd.read_csv(meta_path)
        self.channels: list[str] = [c for c in HUMAN_CAV_ORDER if c in seqs]
        self.seq: dict[str, str] = {c: seqs[c] for c in self.channels}
        self.family: dict[str, str] = meta_df.set_index("channel")["family"].to_dict()

        self._blosum = PairwiseAligner()
        self._blosum.mode = "global"
        self._blosum.substitution_matrix = substitution_matrices.load("BLOSUM62")
        self._blosum.open_gap_score = -10.0
        self._blosum.extend_gap_score = -0.5

        self._pair_cache: dict[tuple[str, str], dict[int, int | None]] = {}
        self._pdb_to_ref_cache: dict[tuple[str, str], dict[int, int | None]] = {}
        self.domain_map: dict[str, dict[int, str]] = self._build_universal_domain_maps()

    def _align_1based(self, sA: str, sB: str) -> dict[int, int | None]:
        """Return 1-based index in sA -> 1-based index in sB (or None if gapped)."""
        # Replace any non-BLOSUM characters (e.g. U/O) cleanly with X
        cleanA = re.sub(r"[^ARNDCQEGHILKMFPSTWYVBZX]", "X", sA.upper())
        cleanB = re.sub(r"[^ARNDCQEGHILKMFPSTWYVBZX]", "X", sB.upper())
        aln = self._blosum.align(cleanA, cleanB)[0]
        mapping: dict[int, int | None] = {i: None for i in range(1, len(sA) + 1)}
        for (a0, a1), (b0, b1) in zip(*aln.aligned):
            for k in range(a1 - a0):
                mapping[a0 + k + 1] = b0 + k + 1
        return mapping

    def map_channel_pair(self, src_ch: str, tgt_ch: str) -> dict[int, int | None]:
        """Return 1-based full-seq index in src_ch -> 1-based full-seq index in tgt_ch."""
        if src_ch == tgt_ch:
            return {i: i for i in range(1, len(self.seq[src_ch]) + 1)}
        key = (src_ch, tgt_ch)
        if key not in self._pair_cache:
            fwd = self._align_1based(self.seq[src_ch], self.seq[tgt_ch])
            self._pair_cache[key] = fwd
            # Also store exact reverse
            rev: dict[int, int | None] = {j: None for j in range(1, len(self.seq[tgt_ch]) + 1)}
            for i, j in fwd.items():
                if j is not None:
                    rev[j] = i
            self._pair_cache[(tgt_ch, src_ch)] = rev
        return self._pair_cache[key]

    def map_pdb_chain_b_to_ref(self, channel: str, parsed_pdb: dict[str, Any]) -> dict[int, int | None]:
        """Map chain-B PDB residue number -> 1-based index in full-length reference seq."""
        if channel not in self.seq:
            return {}
        ca = parsed_pdb["ca_coords"].get("B", {})
        rn = parsed_pdb["ca_resname"].get("B", {})
        resnums = sorted(ca.keys())
        if not resnums:
            return {}
        pdb_seq = "".join(AA3_TO_1.get(rn[r], "X") for r in resnums)
        # Fast exact identity shortcut (true for almost all v5 Boltz models!)
        if pdb_seq == self.seq[channel]:
            return {r: idx + 1 for idx, r in enumerate(resnums)}
        key = (channel, hashlib.md5(f"{len(resnums)}:{resnums[0]}:{resnums[-1]}:{pdb_seq}".encode()).hexdigest())
        if key not in self._pdb_to_ref_cache:
            m_idx = self._align_1based(pdb_seq, self.seq[channel])
            self._pdb_to_ref_cache[key] = {resnums[i - 1]: j for i, j in m_idx.items()}
        return self._pdb_to_ref_cache[key]

    def _build_universal_domain_maps(self) -> dict[str, dict[int, str]]:
        """Assign VSD-I..IV and Pore-I..IV to every residue of all 10 full-length channels."""
        if not CHANNEL_SEGMENTS_JSON.exists():
            return {c: {} for c in self.channels}
        cfg = json.loads(CHANNEL_SEGMENTS_JSON.read_text())
        annotated_seeds: dict[str, dict[int, str]] = {}

        # Step 1: Assign curated segments directly on full-length numbering for the 6 annotated channels
        for ch, info in cfg.get("channels", {}).items():
            if ch not in self.seq:
                continue
            segs = [(s["name"], s["kind"], int(s["range"][0]), int(s["range"][1])) for s in info.get("segments", [])]
            if not segs:
                continue
            seq_len = len(self.seq[ch])
            dom: dict[int, str] = {}
            for rnum in range(1, seq_len + 1):
                best_lbl = None
                best_dist = 25
                for name, kind, lo, hi in segs:
                    d = 0 if lo <= rnum <= hi else (lo - rnum if rnum < lo else rnum - hi)
                    if d < best_dist:
                        best_dist = d
                        rep = name.split("-")[0]
                        best_lbl = f"Pore-{rep}" if (kind == "pore" or name.endswith(("S5", "S6"))) else f"VSD-{rep}"
                if best_lbl:
                    dom[rnum] = best_lbl
            dom = self._smooth_domain_spans(dom)
            annotated_seeds[ch] = dom

        # Step 2: Transfer to remaining channels (Cav1.3, Cav1.4, Cav3.2, Cav3.3) from closest family seed!
        proxy_source = {
            "Cav1.3": "Cav1.2",
            "Cav1.4": "Cav1.2",
            "Cav3.2": "Cav3.1",
            "Cav3.3": "Cav3.1",
        }
        full_maps: dict[str, dict[int, str]] = {}
        for ch in self.channels:
            if ch in annotated_seeds:
                full_maps[ch] = annotated_seeds[ch]
            else:
                src = proxy_source.get(ch, "Cav1.2")
                src_dom = annotated_seeds.get(src, {})
                m = self.map_channel_pair(ch, src)
                dom = {i: src_dom[j] for i, j in m.items() if j is not None and j in src_dom}
                full_maps[ch] = self._smooth_domain_spans(dom)
        return full_maps

    @staticmethod
    def _smooth_domain_spans(dom: dict[int, str]) -> dict[int, str]:
        out = dict(dom)
        skeys = sorted(out.keys())
        for a, b in zip(skeys, skeys[1:]):
            if out[a] == out[b]:
                max_gap = 70 if out[a].startswith("Pore-") else 45
                if b - a <= max_gap:
                    for k in range(a + 1, b):
                        out[k] = out[a]
        return out

    def domain_for_ref_pos(self, channel: str, ref_pos: int | None) -> str:
        if ref_pos is None:
            return "Other/Linker"
        return self.domain_map.get(channel, {}).get(int(ref_pos), "Other/Linker")


# ---------------------------------------------------------------------------
# Structural / OPM / Alpha2Delta Helpers
# ---------------------------------------------------------------------------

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
    for line in path.read_text(errors="replace").splitlines():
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


class CommonFrameAligner:
    """Aligns rep PDBs & full-length alpha2delta references into the common OPM frame.

    Note: v5_io.kabsch(mobile, target) returns (R, t, rmsd) such that:
        aligned = mobile @ R + t
    """

    def __init__(self, opm_dir: Path = REPO_ROOT / "data/opm", a2d_dir: Path = FULL_A2D_DIR):
        self.opm: dict[str, dict[str, Any]] = {}
        for ch, meta in OPM_MAP.items():
            p = opm_dir / meta["file"]
            if not p.exists():
                continue
            parsed = parse_pdb_fast(p)
            seq, _, coords = _chain_seq_and_coords(parsed, meta["chain"])
            # Center x, y at OPM channel centroid while keeping z=0 at membrane midplane
            origin = np.array([coords[:, 0].mean(), coords[:, 1].mean(), 0.0], dtype=float) if len(coords) else np.zeros(3)
            self.opm[ch] = {"seq": seq, "coords": coords, "origin": origin}

        self.a2d_opm: dict[str, dict[str, Any]] = {}
        for ch, meta in FULL_A2D_REFS.items():
            p = a2d_dir / meta["file"]
            if not p.exists() or ch not in self.opm:
                continue
            parsed = parse_pdb_fast(p)
            a1_seq, _, a1_coords = _chain_seq_and_coords(parsed, meta["alpha1"])
            d_xyz, d_rad = _heavy_with_radii(p, [meta["a2d"]])
            if len(a1_coords) < 50 or len(d_xyz) == 0:
                continue
            ref = self.opm[ch]
            pairs, _ = aligned_index_pairs_gemmi(a1_seq, ref["seq"])
            if len(pairs) < 50:
                continue
            P = np.asarray([a1_coords[i] for i, _ in pairs], dtype=float)
            Q = np.asarray([ref["coords"][j] for _, j in pairs], dtype=float)
            R, t, _ = kabsch(P, Q)
            d_aligned = (d_xyz @ R + t) - ref["origin"]
            self.a2d_opm[ch] = {
                "xyz": d_aligned,
                "rad": d_rad,
                "tree": cKDTree(d_aligned),
                "status": meta["status"],
                "ref_name": p.stem,
            }

        self._rt_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def transform_to_opm(self, pdb_path: Path, channel: str, parsed: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        key = f"{pdb_path.resolve()}::{channel}"
        if key in self._rt_cache:
            return self._rt_cache[key]
        ref = self.opm.get(channel)
        if ref is None:
            return None
        b_seq, _, b_coords = _chain_seq_and_coords(parsed, "B")
        if len(b_coords) < 50:
            return None
        pairs, _ = aligned_index_pairs_gemmi(b_seq, ref["seq"])
        if len(pairs) < 50:
            return None
        P = np.asarray([b_coords[i] for i, _ in pairs], dtype=float)
        Q = np.asarray([ref["coords"][j] for _, j in pairs], dtype=float)
        R, t, _ = kabsch(P, Q)
        res = (R, t, ref["origin"])
        self._rt_cache[key] = res
        return res

    def check_a2d_steric_clash(
        self,
        tox_opm_xyz: np.ndarray,
        tox_rads: np.ndarray,
        target_channel: str,
    ) -> dict[str, Any]:
        if target_channel.startswith("Cav3."):
            return {
                "a2d_ref_status": "not_applicable_T_type",
                "a2d_clash_pairs": 0,
                "a2d_severe_clashes": 0,
                "a2d_max_overlap_A": 0.0,
                "a2d_min_dist_A": np.nan,
                "a2d_steric_blocked": 0,
            }
        ref = self.a2d_opm.get(target_channel)
        if ref is None or len(tox_opm_xyz) == 0:
            return {
                "a2d_ref_status": "no_a2d_reference",
                "a2d_clash_pairs": np.nan,
                "a2d_severe_clashes": np.nan,
                "a2d_max_overlap_A": np.nan,
                "a2d_min_dist_A": np.nan,
                "a2d_steric_blocked": 0,
            }
        dists, _ = ref["tree"].query(tox_opm_xyz, k=1)
        min_dist = float(dists.min())
        hit_lists = ref["tree"].query_ball_point(tox_opm_xyz, 3.6)
        n_clash = 0
        n_severe = 0
        max_ov = 0.0
        d_xyz = ref["xyz"]
        d_rad = ref["rad"]
        for i_t, hits in enumerate(hit_lists):
            if not hits:
                continue
            d_vec = np.linalg.norm(d_xyz[hits] - tox_opm_xyz[i_t], axis=1)
            overlaps = (tox_rads[i_t] + d_rad[hits]) - d_vec
            ov_max = float(overlaps.max())
            if ov_max > max_ov:
                max_ov = ov_max
            n_clash += int(np.sum(overlaps > A2D_CLASH_OVERLAP_A))
            n_severe += int(np.sum(overlaps > A2D_SEVERE_OVERLAP_A))
        blocked = int(n_severe >= 10 or n_clash >= 25 or max_ov >= 1.5)
        return {
            "a2d_ref_status": ref["status"],
            "a2d_clash_pairs": n_clash,
            "a2d_severe_clashes": n_severe,
            "a2d_max_overlap_A": round(max_ov, 3),
            "a2d_min_dist_A": round(min_dist, 3),
            "a2d_steric_blocked": blocked,
        }


def geometric_opm_region(x: float, y: float, z: float) -> str:
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
        return "Unknown"
    if z < -15.0:
        return "Intracellular"
    r = float(np.hypot(x, y))
    if r < 24.0:
        return "Pore"
    theta = float(np.rad2deg(np.arctan2(y, x)))
    if -135.0 <= theta < -45.0:
        vsd = "VSD-I"
    elif -45.0 <= theta < 45.0:
        vsd = "VSD-IV"
    elif 45.0 <= theta < 135.0:
        vsd = "VSD-III"
    else:
        vsd = "VSD-II"
    if r < 37.0:
        return f"Pore-shoulder/{vsd}"
    return vsd


def extract_pose_contacts_detailed(
    pdb_path: Path,
    toxin_chains: list[str],
    cutoff: float = CONTACT_CUTOFF_A,
) -> tuple[pd.DataFrame, set[tuple[str, int]]]:
    residues_a: dict[tuple[str, int, str], list[np.ndarray]] = {}
    residues_b: dict[tuple[int, str], list[np.ndarray]] = {}
    tox_set = set(toxin_chains)

    for line in pdb_path.read_text(errors="replace").splitlines():
        rec = line[:6]
        if rec != "ATOM  " and rec != "HETATM":
            continue
        ch = line[21].strip()
        if ch not in tox_set and ch != "B":
            continue
        an = line[12:16].strip()
        el = (line[76:78].strip() if len(line) >= 78 else "") or re.sub(r"[^A-Za-z]", "", an)[:1]
        if el.upper() == "H":
            continue
        try:
            rnum = int(line[22:26])
            rname = line[17:20].strip()
            coord = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
        except (ValueError, IndexError):
            continue
        if ch == "B":
            residues_b.setdefault((rnum, rname), []).append(coord)
        else:
            residues_a.setdefault((ch, rnum, rname), []).append(coord)

    if not residues_a or not residues_b:
        return pd.DataFrame(), set()

    b_keys = list(residues_b.keys())
    b_arrays = [np.asarray(residues_b[k], dtype=float) for k in b_keys]
    b_all = np.vstack(b_arrays)
    b_owner = [k for k, arr in zip(b_keys, b_arrays) for _ in range(len(arr))]
    tree = cKDTree(b_all)

    site_rows: dict[tuple[int, str], dict[str, Any]] = {}
    paratope: set[tuple[str, int]] = set()

    for (tch, trnum, trname), tlist in residues_a.items():
        tarr = np.asarray(tlist, dtype=float)
        hits = tree.query_ball_point(tarr, cutoff)
        flat_hits = sorted({int(i) for grp in hits for i in grp})
        if flat_hits:
            paratope.add((tch, trnum))
        for idx in flat_hits:
            bkey = b_owner[idx]
            d = float(np.min(np.linalg.norm(b_all[idx] - tarr, axis=1)))
            cur = site_rows.get(bkey)
            if cur is None or d < cur["distance_A"]:
                site_rows[bkey] = {
                    "channel_resnum": bkey[0],
                    "channel_resname": bkey[1],
                    "closest_toxin_chain": tch,
                    "closest_toxin_resnum": trnum,
                    "closest_toxin_resname": trname,
                    "distance_A": round(d, 3),
                }

    df = pd.DataFrame(sorted(site_rows.values(), key=lambda r: (r["distance_A"], r["channel_resnum"])))
    return df, paratope


def summarize_contact_domain(
    channel: str,
    ref_positions: list[int | None],
    seq_aligner: HumanCaVFullAligner,
    opm_x: float,
    opm_y: float,
    opm_z: float,
) -> tuple[str, str, dict[str, int]]:
    counts: Counter = Counter()
    for pos in ref_positions:
        dom = seq_aligner.domain_for_ref_pos(channel, pos)
        if dom != "Other/Linker":
            counts[dom] += 1

    pore_hits = sum(v for k, v in counts.items() if k.startswith("Pore-"))
    vsd_hits = {k: v for k, v in counts.items() if k.startswith("VSD-")}
    vsd_tot = sum(vsd_hits.values())
    geo = geometric_opm_region(opm_x, opm_y, opm_z)

    if pore_hits + vsd_tot == 0:
        resolved = "Pore-shoulder" if geo.startswith("Pore-shoulder/") else geo
        return resolved, f"{geo} (geometry)", dict(counts)

    if pore_hits >= vsd_tot:
        if geo.startswith("Pore-shoulder/") and vsd_tot > 0:
            top_vsd = max(vsd_hits, key=vsd_hits.get)
            return "Pore-shoulder", f"Pore-shoulder ({top_vsd})", dict(counts)
        if geo.startswith("Pore-shoulder/") and pore_hits >= 3:
            return "Pore-shoulder", geo, dict(counts)
        return "Pore", f"Pore ({', '.join(sorted(k for k in counts if k.startswith('Pore-'))[:3])})", dict(counts)

    top_vsd = max(vsd_hits, key=vsd_hits.get)
    if pore_hits > 0 and geo.startswith("Pore-shoulder/"):
        return top_vsd, f"{top_vsd}/Pore-shoulder", dict(counts)
    return top_vsd, top_vsd, dict(counts)


def coarse_region(reg: str) -> str:
    r = str(reg)
    if r.startswith("Pore"):
        return "Pore"
    if r.startswith("VSD-"):
        return r
    return r


def load_curated_pairs_lookup(pairs_csv: Path = PAIRS_MASTER_CSV) -> dict[tuple[str, str], dict[str, str]]:
    if not pairs_csv.exists():
        return {}
    df = pd.read_csv(pairs_csv, low_memory=False)
    lookup: dict[tuple[str, str], dict[str, str]] = {}
    for _, r in df.iterrows():
        tid = str(r.get("Unique toxin ID", "")).strip()
        ch = str(r.get("Cav channel", "")).strip()
        if not tid or not ch:
            continue
        key = (tid, ch.lower())
        act = str(r.get("Activity on this channel (auto flag)", "")).strip()
        tier = str(r.get("Effect tier on this channel (reviewed)", "")).strip()
        pot = str(r.get("Potency literal (as reported; auto-extracted - verify)", "")).strip()
        cur = lookup.setdefault(key, {"activity": set(), "tier": set(), "potency": set()})
        if act and act.lower() != "nan":
            cur["activity"].add(act)
        if tier and tier.lower() != "nan":
            cur["tier"].add(tier)
        if pot and pot.lower() != "nan":
            cur["potency"].add(pot)
    out: dict[tuple[str, str], dict[str, str]] = {}
    for k, v in lookup.items():
        out[k] = {
            "curated_activity_flag": " | ".join(sorted(v["activity"])) or "Not curated",
            "curated_effect_tier": " | ".join(sorted(v["tier"])) or "Not curated",
            "curated_potency_literal": " | ".join(sorted(v["potency"])) or "",
        }
    return out


# ---------------------------------------------------------------------------
# Main Stage 4 Runner
# ---------------------------------------------------------------------------

def run_stage4(
    v5_out_dir: Path,
    out_dir: Path | None = None,
    opm_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    v5_out_dir = Path(v5_out_dir).resolve()
    out_dir = Path(out_dir).resolve() if out_dir else (v5_out_dir / "06_cross_channel_selectivity")
    out_dir.mkdir(parents=True, exist_ok=True)
    opm_dir = Path(opm_dir).resolve() if opm_dir else (REPO_ROOT / "data/opm")

    qc = pd.read_csv(v5_out_dir / "01_qc_and_geometry/model_qc_and_opm.csv", low_memory=False)
    atlas = pd.read_csv(v5_out_dir / "03_contacts_and_atlas/v5_atlas_master_table.csv", low_memory=False)
    contact_det = pd.read_csv(v5_out_dir / "03_contacts_and_atlas/interface_contacts_detail.csv", low_memory=False)
    reps = pd.read_csv(v5_out_dir / "04_representatives/representatives_manifest.csv", low_memory=False)
    rep_dir = v5_out_dir / "04_representatives"

    seq_aligner = HumanCaVFullAligner()
    frame_aligner = CommonFrameAligner(opm_dir=opm_dir)
    pairs_lookup = load_curated_pairs_lookup()

    b_persist: dict[tuple[str, int], float] = {}
    b_det = contact_det[contact_det["partner_chain"] == "B"]
    for cid, rnum, freq in zip(b_det["complex_id"], b_det["resnum"], b_det["contact_freq"]):
        b_persist[(str(cid), int(rnum))] = float(freq)

    atlas_by_cid = atlas.set_index("complex_id").to_dict("index")
    tox_chains_by_cid: dict[str, list[str]] = {}
    for cid, g in qc.groupby("complex_id"):
        tc = str(g.iloc[0].get("toxin_chains", "A"))
        tox_chains_by_cid[str(cid)] = [c for c in tc.split("+") if c] or ["A"]

    # -----------------------------------------------------------------------
    # Step A: Parse every exported representative PDB once
    # -----------------------------------------------------------------------
    rep_cache: dict[tuple[str, int], dict[str, Any]] = {}
    resolved_rows: list[dict[str, Any]] = []

    for _, rr in reps.iterrows():
        cid = str(rr["complex_id"])
        crank = int(rr["cluster_rank"])
        ch = str(rr["channel"])
        pdb_path = rep_dir / str(rr["rep_pdb_filename"])
        if not pdb_path.exists():
            continue
        parsed = parse_pdb_fast(pdb_path)
        tchains = tox_chains_by_cid.get(cid, ["A"])
        sites_df, paratope = extract_pose_contacts_detailed(pdb_path, tchains, CONTACT_CUTOFF_A)
        b_to_ref = seq_aligner.map_pdb_chain_b_to_ref(ch, parsed)

        ref_positions: set[int] = set()
        if not sites_df.empty:
            sites_df["ref_pos"] = sites_df["channel_resnum"].map(lambda r: b_to_ref.get(int(r)))
            sites_df["domain_region"] = sites_df["ref_pos"].map(lambda p: seq_aligner.domain_for_ref_pos(ch, int(p) if pd.notna(p) else None))
            sites_df["cluster_contact_freq"] = sites_df["channel_resnum"].map(lambda r: b_persist.get((cid, int(r)), np.nan))
            ref_positions = {int(p) for p in sites_df["ref_pos"].dropna().tolist()}

        opm_x = float(rr["medoid_opm_x_A"])
        opm_y = float(rr["medoid_opm_y_A"])
        opm_z = float(rr["medoid_opm_z_A"])
        pos_list = [int(p) if pd.notna(p) else None for p in sites_df["ref_pos"].tolist()] if not sites_df.empty else []
        res_reg, det_reg, dom_counts = summarize_contact_domain(ch, pos_list, seq_aligner, opm_x, opm_y, opm_z)

        # Common OPM-frame coordinates (exact mobile @ R + t - origin!)
        tf = frame_aligner.transform_to_opm(pdb_path, ch, parsed)
        tox_ca_opm: dict[tuple[str, int], np.ndarray] = {}
        tox_heavy_opm = np.zeros((0, 3), dtype=float)
        tox_heavy_rad = np.zeros((0,), dtype=float)
        if tf is not None:
            R, t, origin = tf
            for tc in tchains:
                for rnum, xyz in parsed["ca_coords"].get(tc, {}).items():
                    tox_ca_opm[(tc, rnum)] = (xyz @ R + t) - origin
            h_xyz, h_rad = _heavy_with_radii(pdb_path, tchains)
            if len(h_xyz):
                tox_heavy_opm = (h_xyz @ R + t) - origin
                tox_heavy_rad = h_rad

        rep_cache[(cid, crank)] = {
            "row": rr.to_dict(),
            "pdb_path": pdb_path,
            "channel": ch,
            "sites_df": sites_df,
            "paratope": paratope,
            "ref_positions": ref_positions,
            "resolved_region": res_reg,
            "detailed_region": det_reg,
            "domain_counts": dom_counts,
            "opm_com": np.array([opm_x, opm_y, opm_z], dtype=float),
            "tox_ca_opm": tox_ca_opm,
            "tox_heavy_opm": tox_heavy_opm,
            "tox_heavy_rad": tox_heavy_rad,
        }

        if crank == 1:
            arow = atlas_by_cid.get(cid, {})
            resolved_rows.append({
                "complex_id": cid,
                "toxin_id": str(rr["toxin_id"]),
                "toxin_name": str(arow.get("toxin_name", "")),
                "channel": ch,
                "triage_outcome": str(rr["triage_outcome"]),
                "stage3_region": str(arow.get("predicted_structural_region", "")),
                "resolved_region": res_reg,
                "detailed_region": det_reg,
                "geometric_opm_region": geometric_opm_region(opm_x, opm_y, opm_z),
                "medoid_opm_x_A": round(opm_x, 2),
                "medoid_opm_y_A": round(opm_y, 2),
                "medoid_opm_z_A": round(opm_z, 2),
                "n_contacts_4A": len(sites_df),
                "domain_contact_breakdown": "; ".join(f"{k}:{v}" for k, v in sorted(dom_counts.items(), key=lambda kv: -kv[1])),
            })

    seen_cids = {r["complex_id"] for r in resolved_rows}
    for _, ar in atlas.iterrows():
        cid = str(ar["complex_id"])
        if cid in seen_cids:
            continue
        qsub = qc[qc["complex_id"] == cid]
        mx = float(qsub["opm_x_A"].median()) if not qsub.empty else np.nan
        my = float(qsub["opm_y_A"].median()) if not qsub.empty else np.nan
        mz = float(qsub["opm_z_A"].median()) if not qsub.empty else np.nan
        geo = geometric_opm_region(mx, my, mz)
        resolved_rows.append({
            "complex_id": cid,
            "toxin_id": str(ar["toxin_id"]),
            "toxin_name": str(ar.get("toxin_name", "")),
            "channel": str(ar["channel"]),
            "triage_outcome": str(ar["triage_outcome"]),
            "stage3_region": str(ar.get("predicted_structural_region", "")),
            "resolved_region": geo,
            "detailed_region": f"{geo} (filtered/no rep)",
            "geometric_opm_region": geo,
            "medoid_opm_x_A": round(mx, 2) if np.isfinite(mx) else np.nan,
            "medoid_opm_y_A": round(my, 2) if np.isfinite(my) else np.nan,
            "medoid_opm_z_A": round(mz, 2) if np.isfinite(mz) else np.nan,
            "n_contacts_4A": 0,
            "domain_contact_breakdown": "",
        })

    df_resolved = pd.DataFrame(resolved_rows).sort_values(["toxin_id", "channel", "complex_id"]).reset_index(drop=True)
    df_resolved.to_csv(out_dir / "resolved_pose_regions.csv", index=False)
    resolved_by_cid = df_resolved.set_index("complex_id").to_dict("index")

    # -----------------------------------------------------------------------
    # Step B (Part 1): Cross-Channel Pose Comparison
    # -----------------------------------------------------------------------
    def _rank_cid(row: pd.Series) -> tuple:
        conv_flag = 1 if row["triage_outcome"] in CONVERGED_TRIAGES else 0
        canonical = 1 if row["complex_id"] == f"{row['toxin_id']}__{row['channel']}" else 0
        return (conv_flag, int(row["cluster1_size"]), int(row["n_retained"]), canonical, float(row.get("mean_iptm", 0.0)))

    primary_rows = []
    for (_, _), grp in atlas.groupby(["toxin_id", "channel"], sort=True):
        primary_rows.append(max([r for _, r in grp.iterrows()], key=_rank_cid))
    df_primary = pd.DataFrame(primary_rows).sort_values(["toxin_id", "channel"]).reset_index(drop=True)

    ret_qc = qc[qc["retained"] == 1].copy()
    ret_by_cid: dict[str, pd.DataFrame] = {str(cid): g for cid, g in ret_qc.groupby("complex_id")}

    mc_counts = df_primary.groupby("toxin_id")["channel"].nunique()
    mc_tids = sorted(mc_counts[mc_counts >= 2].index.tolist())

    pair_rows: list[dict[str, Any]] = []
    switch_rows: list[dict[str, Any]] = []
    toxin_sum_rows: list[dict[str, Any]] = []

    for tid in mc_tids:
        sub = df_primary[df_primary["toxin_id"] == tid].sort_values("channel")
        tname = str(sub.iloc[0]["toxin_name"])
        sclass = str(sub.iloc[0]["site_class"])
        etier = str(sub.iloc[0]["evidence_tier"])

        c_records = sub.to_dict("records")
        toxin_calls: list[str] = []
        toxin_regions: list[str] = []

        for r1, r2 in combinations(c_records, 2):
            cid1, cid2 = str(r1["complex_id"]), str(r2["complex_id"])
            ch1, ch2 = str(r1["channel"]), str(r2["channel"])
            tr1, tr2 = str(r1["triage_outcome"]), str(r2["triage_outcome"])
            c1_conv = tr1 in CONVERGED_TRIAGES
            c2_conv = tr2 in CONVERGED_TRIAGES

            if (not c1_conv) and c2_conv:
                r1, r2 = r2, r1
                cid1, cid2 = cid2, cid1
                ch1, ch2 = ch2, ch1
                tr1, tr2 = tr2, tr1
                c1_conv, c2_conv = c2_conv, c1_conv

            reg1 = resolved_by_cid.get(cid1, {}).get("resolved_region", str(r1["predicted_structural_region"]))
            reg2 = resolved_by_cid.get(cid2, {}).get("resolved_region", str(r2["predicted_structural_region"]))
            det1 = resolved_by_cid.get(cid1, {}).get("detailed_region", reg1)
            det2 = resolved_by_cid.get(cid2, {}).get("detailed_region", reg2)

            rep1 = rep_cache.get((cid1, 1))
            rep2 = rep_cache.get((cid2, 1))

            rep_dcom = np.nan
            aligned_ca_rmsd = np.nan
            paratope_jacc = np.nan
            hom_ep_jacc = np.nan
            shared_hom_sites = 0

            if rep1 is not None and rep2 is not None:
                rep_dcom = float(np.linalg.norm(rep1["opm_com"] - rep2["opm_com"]))
                common_ca = sorted(set(rep1["tox_ca_opm"].keys()) & set(rep2["tox_ca_opm"].keys()))
                if len(common_ca) >= 5:
                    arr1 = np.asarray([rep1["tox_ca_opm"][k] for k in common_ca], dtype=float)
                    arr2 = np.asarray([rep2["tox_ca_opm"][k] for k in common_ca], dtype=float)
                    aligned_ca_rmsd = float(np.sqrt(np.mean(np.sum((arr1 - arr2) ** 2, axis=1))))
                p1, p2 = rep1["paratope"], rep2["paratope"]
                if p1 or p2:
                    paratope_jacc = len(p1 & p2) / max(1, len(p1 | p2))
                # Map ch1 contact positions -> ch2 full-seq coordinates via BLOSUM62!
                m12 = seq_aligner.map_channel_pair(ch1, ch2)
                mapped_1_to_2 = {m12[p] for p in rep1["ref_positions"] if m12.get(p) is not None}
                e2 = rep2["ref_positions"]
                shared_hom_sites = len(mapped_1_to_2 & e2)
                if mapped_1_to_2 or e2:
                    hom_ep_jacc = shared_hom_sites / max(1, len(mapped_1_to_2 | e2))

            s1_df = ret_by_cid.get(cid1, pd.DataFrame())
            s2_df = ret_by_cid.get(cid2, pd.DataFrame())
            min_seed_dcom = np.nan
            best_s1 = np.nan
            best_s2 = np.nan
            best_s2_iptm = np.nan
            frac_s2_near_rep1 = np.nan
            min_s2_to_rep1 = np.nan

            if not s1_df.empty and not s2_df.empty:
                xyz1 = s1_df[["opm_x_A", "opm_y_A", "opm_z_A"]].to_numpy(float)
                xyz2 = s2_df[["opm_x_A", "opm_y_A", "opm_z_A"]].to_numpy(float)
                dmat = np.linalg.norm(xyz1[:, None, :] - xyz2[None, :, :], axis=2)
                i1, i2 = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
                min_seed_dcom = float(dmat[i1, i2])
                best_s1 = int(s1_df.iloc[i1]["seed"])
                best_s2 = int(s2_df.iloc[i2]["seed"])
                best_s2_iptm = float(s2_df.iloc[i2]["iptm"])

            if rep1 is not None and not s2_df.empty:
                xyz2 = s2_df[["opm_x_A", "opm_y_A", "opm_z_A"]].to_numpy(float)
                d_to_r1 = np.linalg.norm(xyz2 - rep1["opm_com"][None, :], axis=1)
                min_s2_to_rep1 = float(d_to_r1.min())
                frac_s2_near_rep1 = float(np.mean(d_to_r1 <= SEED_MATCH_DCOM_A))

            a2d_1_on_2 = (
                frame_aligner.check_a2d_steric_clash(rep1["tox_heavy_opm"], rep1["tox_heavy_rad"], ch2)
                if rep1 is not None else {"a2d_steric_blocked": 0, "a2d_clash_pairs": np.nan, "a2d_severe_clashes": np.nan}
            )
            a2d_2_on_1 = (
                frame_aligner.check_a2d_steric_clash(rep2["tox_heavy_opm"], rep2["tox_heavy_rad"], ch1)
                if rep2 is not None else {"a2d_steric_blocked": 0, "a2d_clash_pairs": np.nan, "a2d_severe_clashes": np.nan}
            )

            same_coarse = coarse_region(reg1) == coarse_region(reg2)
            if c1_conv and c2_conv:
                if (np.isfinite(rep_dcom) and rep_dcom <= SAME_POSE_DCOM_A) or (same_coarse and np.isfinite(hom_ep_jacc) and hom_ep_jacc >= 0.25):
                    call = "BOTH_CONVERGED_SAME_POSE"
                elif same_coarse:
                    call = "BOTH_CONVERGED_SAME_REGION_SHIFTED"
                else:
                    call = "BOTH_CONVERGED_SITE_SWITCH_FLAG"
            elif c1_conv and not c2_conv:
                if int(r2["n_retained"]) == 0:
                    call = "CONVERGED_VS_ALL_FILTERED"
                elif np.isfinite(min_s2_to_rep1) and min_s2_to_rep1 <= SEED_MATCH_DCOM_A:
                    call = "CONVERGED_VS_UNCONVERGED_SEED_MATCH"
                else:
                    call = "CONVERGED_VS_UNCONVERGED_DIVERGENT"
            else:
                if np.isfinite(min_seed_dcom) and min_seed_dcom <= SEED_MATCH_DCOM_A:
                    call = "BOTH_UNCONVERGED_SEED_OVERLAP"
                else:
                    call = "BOTH_UNCONVERGED_OR_FILTERED"

            toxin_calls.append(call)
            pair_rec = {
                "toxin_id": tid,
                "toxin_name": tname,
                "site_class": sclass,
                "evidence_tier": etier,
                "complex_1": cid1,
                "channel_1": ch1,
                "triage_1": tr1,
                "n_retained_1": int(r1["n_retained"]),
                "cluster1_size_1": int(r1["cluster1_size"]),
                "mean_iptm_1": round(float(r1["mean_iptm"]), 3),
                "resolved_region_1": reg1,
                "detailed_region_1": det1,
                "complex_2": cid2,
                "channel_2": ch2,
                "triage_2": tr2,
                "n_retained_2": int(r2["n_retained"]),
                "cluster1_size_2": int(r2["cluster1_size"]),
                "mean_iptm_2": round(float(r2["mean_iptm"]), 3),
                "resolved_region_2": reg2,
                "detailed_region_2": det2,
                "rep_dcom_A": round(rep_dcom, 2) if np.isfinite(rep_dcom) else np.nan,
                "rep_aligned_toxin_ca_rmsd_A": round(aligned_ca_rmsd, 2) if np.isfinite(aligned_ca_rmsd) else np.nan,
                "paratope_jaccard": round(paratope_jacc, 3) if np.isfinite(paratope_jacc) else np.nan,
                "homologous_epitope_jaccard": round(hom_ep_jacc, 3) if np.isfinite(hom_ep_jacc) else np.nan,
                "shared_homologous_sites": shared_hom_sites,
                "min_retained_seed_dcom_A": round(min_seed_dcom, 2) if np.isfinite(min_seed_dcom) else np.nan,
                "min_ch2_seed_to_ch1_rep_A": round(min_s2_to_rep1, 2) if np.isfinite(min_s2_to_rep1) else np.nan,
                "frac_ch2_seeds_within_10A_of_ch1_rep": round(frac_s2_near_rep1, 3) if np.isfinite(frac_s2_near_rep1) else np.nan,
                "best_match_seed_1": best_s1,
                "best_match_seed_2": best_s2,
                "best_match_seed_2_iptm": round(best_s2_iptm, 3) if np.isfinite(best_s2_iptm) else np.nan,
                "pose1_blocked_by_ch2_a2d": int(a2d_1_on_2["a2d_steric_blocked"]),
                "pose1_vs_ch2_a2d_clashes": a2d_1_on_2["a2d_clash_pairs"],
                "pose2_blocked_by_ch1_a2d": int(a2d_2_on_1["a2d_steric_blocked"]),
                "pose2_vs_ch1_a2d_clashes": a2d_2_on_1["a2d_clash_pairs"],
                "cross_channel_call": call,
            }
            pair_rows.append(pair_rec)
            if call == "BOTH_CONVERGED_SITE_SWITCH_FLAG":
                switch_rows.append(pair_rec)

        for r in c_records:
            cid = str(r["complex_id"])
            reg = resolved_by_cid.get(cid, {}).get("resolved_region", str(r["predicted_structural_region"]))
            tag = "CONV" if r["triage_outcome"] in CONVERGED_TRIAGES else ("0ret" if int(r["n_retained"]) == 0 else f"unconv({int(r['n_retained'])})")
            toxin_regions.append(f"{r['channel']}:{tag}:{reg}")

        n_conv = sum(r["triage_outcome"] in CONVERGED_TRIAGES for r in c_records)
        toxin_sum_rows.append({
            "toxin_id": tid,
            "toxin_name": tname,
            "site_class": sclass,
            "evidence_tier": etier,
            "n_channels_modeled": len(c_records),
            "n_channels_converged": n_conv,
            "has_site_switch_flag": int("BOTH_CONVERGED_SITE_SWITCH_FLAG" in toxin_calls),
            "has_same_pose_pair": int("BOTH_CONVERGED_SAME_POSE" in toxin_calls),
            "has_unconv_seed_match": int("CONVERGED_VS_UNCONVERGED_SEED_MATCH" in toxin_calls),
            "channel_breakdown": " | ".join(toxin_regions),
        })

    df_pairs = pd.DataFrame(pair_rows).sort_values(["cross_channel_call", "toxin_id", "channel_1", "channel_2"]).reset_index(drop=True)
    df_switches = pd.DataFrame(switch_rows).sort_values(["toxin_id", "channel_1", "channel_2"]).reset_index(drop=True) if switch_rows else pd.DataFrame(columns=df_pairs.columns)
    df_tox_sum = pd.DataFrame(toxin_sum_rows).sort_values(["has_site_switch_flag", "n_channels_converged", "toxin_id"], ascending=[False, False, True]).reset_index(drop=True)

    df_pairs.to_csv(out_dir / "cross_channel_pose_comparison.csv", index=False)
    df_switches.to_csv(out_dir / "cross_channel_site_switch_audit.csv", index=False)
    df_tox_sum.to_csv(out_dir / "cross_channel_toxin_summary.csv", index=False)

    # -----------------------------------------------------------------------
    # Step C (Part 2): Structure-Based Channel Selectivity Assessment
    # -----------------------------------------------------------------------
    v5_triage_map: dict[tuple[str, str], str] = {
        (str(pr["toxin_id"]), str(pr["channel"])): str(pr["triage_outcome"])
        for _, pr in df_primary.iterrows()
    }

    sel_matrix_rows: list[dict[str, Any]] = []
    sel_contact_rows: list[dict[str, Any]] = []
    sel_pose_summary_rows: list[dict[str, Any]] = []

    conv_reps = reps[reps["triage_outcome"].isin(CONVERGED_TRIAGES)].sort_values(["toxin_id", "channel", "complex_id", "cluster_rank"])

    for _, rr in conv_reps.iterrows():
        cid = str(rr["complex_id"])
        crank = int(rr["cluster_rank"])
        tid = str(rr["toxin_id"])
        src_ch = str(rr["channel"])
        pose_id = f"{cid}__c{crank}"
        rc = rep_cache.get((cid, crank))
        if rc is None or rc["sites_df"].empty:
            continue
        arow = atlas_by_cid.get(cid, {})
        tname = str(arow.get("toxin_name", ""))
        sclass = str(arow.get("site_class", ""))
        etier = str(arow.get("evidence_tier", ""))
        sites_df = rc["sites_df"].copy()

        per_ch_scores: dict[str, dict[str, Any]] = {}
        for tgt_ch in seq_aligner.channels:
            ch_map = seq_aligner.map_channel_pair(src_ch, tgt_ch)
            src_seq = seq_aligner.seq[src_ch]
            tgt_seq = seq_aligner.seq[tgt_ch]
            tgt_family = seq_aligner.family[tgt_ch]

            site_scores = []
            persist_scores = []
            crit_scores = []
            match_counts = Counter()
            n_mapped = 0
            key_breakers: list[str] = []

            for s in sites_df.itertuples(index=False):
                src_pos = int(s.ref_pos) if pd.notna(s.ref_pos) else None
                ref_aa = src_seq[src_pos - 1] if src_pos else AA3_TO_1.get(str(s.channel_resname), "X")
                tgt_pos = ch_map.get(src_pos) if src_pos else None
                tgt_aa = tgt_seq[tgt_pos - 1] if tgt_pos else "-"
                sc, mtype = chemistry_score(ref_aa, tgt_aa)
                if tgt_aa != "-" and tgt_pos is not None:
                    n_mapped += 1
                match_counts[mtype] += 1
                site_scores.append(sc)
                is_crit = float(s.distance_A) <= CRITICAL_CONTACT_CUTOFF_A
                if is_crit:
                    crit_scores.append(sc)
                is_pers = bool(pd.notna(s.cluster_contact_freq) and float(s.cluster_contact_freq) >= 0.5)
                if is_pers:
                    persist_scores.append(sc)

                if mtype in {"charge_flip", "gap_indel"} and (is_crit or is_pers):
                    key_breakers.append(f"{ref_aa}{int(s.channel_resnum)}->{tgt_aa}({mtype[:4]})")

                sel_contact_rows.append({
                    "pose_id": pose_id,
                    "complex_id": cid,
                    "cluster_rank": crank,
                    "toxin_id": tid,
                    "source_channel": src_ch,
                    "resolved_region": rc["resolved_region"],
                    "channel_resnum": int(s.channel_resnum),
                    "channel_resname": str(s.channel_resname),
                    "domain_region": str(s.domain_region),
                    "closest_toxin_res": f"{s.closest_toxin_chain}:{s.closest_toxin_resname}{int(s.closest_toxin_resnum)}",
                    "distance_A": float(s.distance_A),
                    "is_critical_3p2A": int(is_crit),
                    "cluster_contact_freq": float(s.cluster_contact_freq) if pd.notna(s.cluster_contact_freq) else np.nan,
                    "is_persistent_50pct": int(is_pers),
                    "reference_aa": ref_aa,
                    "target_channel": tgt_ch,
                    "target_pos": tgt_pos if tgt_pos is not None else np.nan,
                    "target_aa": tgt_aa,
                    "chemistry_score": sc,
                    "match_type": mtype,
                })

            n_tot = len(site_scores)
            mapped_frac = n_mapped / max(1, n_tot)
            chem_score = float(np.mean(site_scores))
            pers_score = float(np.mean(persist_scores)) if persist_scores else chem_score
            crit_score = float(np.mean(crit_scores)) if crit_scores else chem_score

            a2d_chk = frame_aligner.check_a2d_steric_clash(rc["tox_heavy_opm"], rc["tox_heavy_rad"], tgt_ch)

            if tgt_ch == src_ch:
                call = "Reference pose"
            elif a2d_chk["a2d_steric_blocked"] == 1:
                call = "Sterically occluded (alpha2delta)"
            elif mapped_frac >= 0.85 and chem_score >= 0.75 and crit_score >= 0.65 and match_counts["charge_flip"] == 0:
                call = "Likely compatible"
            elif mapped_frac >= 0.70 and chem_score >= 0.45:
                call = "Possible / partial"
            else:
                call = "Likely selective / incompatible"

            cur_ev = pairs_lookup.get((tid, tgt_ch.lower()), {
                "curated_activity_flag": "Not curated",
                "curated_effect_tier": "Not curated",
                "curated_potency_literal": "",
            })

            row_m = {
                "pose_id": pose_id,
                "complex_id": cid,
                "cluster_rank": crank,
                "cluster_size": int(rr["cluster_size"]),
                "toxin_id": tid,
                "toxin_name": tname,
                "site_class": sclass,
                "evidence_tier": etier,
                "source_channel": src_ch,
                "triage_outcome": str(rr["triage_outcome"]),
                "resolved_region": rc["resolved_region"],
                "detailed_region": rc["detailed_region"],
                "medoid_iptm": round(float(rr["medoid_iptm"]), 3),
                "target_channel": tgt_ch,
                "target_family": tgt_family,
                "n_contacts_4A": n_tot,
                "mapped_contact_fraction": round(mapped_frac, 3),
                "contact_chemistry_score": round(chem_score, 3),
                "persistent_chemistry_score": round(pers_score, 3),
                "critical_contact_score": round(crit_score, 3),
                "n_exact": int(match_counts["exact"]),
                "n_conservative": int(match_counts["conservative"]),
                "n_charge_flips": int(match_counts["charge_flip"]),
                "n_nonconservative": int(match_counts["non_conservative"]),
                "n_gaps": int(match_counts["gap_indel"]),
                "a2d_ref_status": a2d_chk["a2d_ref_status"],
                "a2d_clash_pairs": a2d_chk["a2d_clash_pairs"],
                "a2d_severe_clashes": a2d_chk["a2d_severe_clashes"],
                "a2d_max_overlap_A": a2d_chk["a2d_max_overlap_A"],
                "a2d_min_dist_A": a2d_chk["a2d_min_dist_A"],
                "a2d_steric_blocked": int(a2d_chk["a2d_steric_blocked"]),
                "selectivity_call": call,
                "key_divergence_sites": "; ".join(key_breakers[:6]),
                "curated_activity_flag": cur_ev["curated_activity_flag"],
                "curated_effect_tier": cur_ev["curated_effect_tier"],
                "curated_potency_literal": cur_ev["curated_potency_literal"],
                "modeled_in_v5_triage": v5_triage_map.get((tid, tgt_ch), "Not modeled"),
            }
            sel_matrix_rows.append(row_m)
            per_ch_scores[tgt_ch] = row_m

        compat = [c for c, d in per_ch_scores.items() if d["selectivity_call"] == "Likely compatible"]
        partial = [c for c, d in per_ch_scores.items() if d["selectivity_call"] == "Possible / partial"]
        occl = [c for c, d in per_ch_scores.items() if d["selectivity_call"] == "Sterically occluded (alpha2delta)"]
        incompat = [c for c, d in per_ch_scores.items() if d["selectivity_call"] == "Likely selective / incompatible"]

        fam_means = {}
        for fam, chs in [("L", ["Cav1.1", "Cav1.2", "Cav1.3", "Cav1.4"]), ("CaV2", ["Cav2.1", "Cav2.2", "Cav2.3"]), ("T", ["Cav3.1", "Cav3.2", "Cav3.3"])]:
            vals = [per_ch_scores[c]["contact_chemistry_score"] for c in chs if c in per_ch_scores]
            fam_means[fam] = round(float(np.mean(vals)), 3) if vals else np.nan

        sel_pose_summary_rows.append({
            "pose_id": pose_id,
            "complex_id": cid,
            "toxin_id": tid,
            "toxin_name": tname,
            "source_channel": src_ch,
            "site_class": sclass,
            "evidence_tier": etier,
            "resolved_region": rc["resolved_region"],
            "detailed_region": rc["detailed_region"],
            "cluster_size": int(rr["cluster_size"]),
            "medoid_iptm": round(float(rr["medoid_iptm"]), 3),
            "n_contacts_4A": len(sites_df),
            "mean_chem_L_type": fam_means["L"],
            "mean_chem_CaV2": fam_means["CaV2"],
            "mean_chem_T_type": fam_means["T"],
            "n_likely_compatible_other": len(compat),
            "likely_compatible_channels": ", ".join(compat) or "None (subtype-selective)",
            "possible_partial_channels": ", ".join(partial),
            "a2d_occluded_channels": ", ".join(occl),
            "n_incompatible_channels": len(incompat),
        })

    df_sel_mat = pd.DataFrame(sel_matrix_rows)
    df_sel_con = pd.DataFrame(sel_contact_rows)
    df_sel_sum = pd.DataFrame(sel_pose_summary_rows)

    df_sel_mat.to_csv(out_dir / "selectivity_assessment_matrix.csv", index=False)
    df_sel_con.to_csv(out_dir / "selectivity_contact_alignment.csv", index=False)
    df_sel_sum.to_csv(out_dir / "selectivity_pose_summary.csv", index=False)

    print(f"[Stage 4] Resolved regions for {len(df_resolved)} complexes -> {out_dir / 'resolved_pose_regions.csv'}")
    print(f"[Stage 4] Cross-channel pose pairs: {len(df_pairs)} pairs across {len(df_tox_sum)} multi-channel toxins")
    print(f"[Stage 4]   BOTH_CONVERGED_SITE_SWITCH_FLAG: {len(df_switches)} pairs")
    print(f"[Stage 4] Selectivity assessment: {len(df_sel_sum)} converged poses x {len(seq_aligner.channels)} human CaV channels ({len(df_sel_mat)} rows)")

    return {
        "resolved": df_resolved,
        "pairs": df_pairs,
        "switches": df_switches,
        "toxin_summary": df_tox_sum,
        "selectivity_matrix": df_sel_mat,
        "selectivity_contacts": df_sel_con,
        "selectivity_summary": df_sel_sum,
    }


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Stage 4: Cross-channel pose comparison & channel selectivity assessment")
    ap.add_argument("--v5-out", type=Path, default=REPO_ROOT / cfg["local_output_dir"])
    ap.add_argument("--out", type=Path, default=None, help="Output dir (default: <v5-out>/06_cross_channel_selectivity)")
    ap.add_argument("--opm-dir", type=Path, default=REPO_ROOT / cfg["opm_dir"])
    args = ap.parse_args()
    run_stage4(args.v5_out, out_dir=args.out, opm_dir=args.opm_dir)


if __name__ == "__main__":
    main()
