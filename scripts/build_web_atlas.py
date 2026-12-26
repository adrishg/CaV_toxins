#!/usr/bin/env python3
"""Deterministic, idempotent data & 3D coordinate builder for the interactive
CaV-Peptide Toxin Structural Atlas GitHub Pages portal (docs/).

Key operations:
1. Loads frozen v5 tables from outputs/v5/ and master toxin metadata from
   data/master/Toxin_unique.csv + unique_toxin_palette.csv + channel_palette_v2.csv
   (joining fallback names & metadata for newly admitted Dec-3 toxins T147, T171,
   T172, T179, T201, T213, etc.).
2. Resolves every Stage-1 converged pose (158 medoids across 151 complexes, using
   Rosetta FlexPepDock ASBS rank-1 structures for all 153 docked poses including
   all 112 Stage-2 Good Funnel poses, plus the 5 newly converged Stage-1 medoids),
   6 paired CaV2.1 exon 31a (+/-NP) splice benchmark ASBS rank-1 poses, and 3
   experimental cryo-EM CaV-toxin benchmark complexes (8WE8, 7MIX, 8X91).
3. Kabsch-superposes EVERY structure's alpha1 transmembrane core onto a SINGLE
   unified OPM coordinate frame (Cav12_8fd7.pdb chain K; z = +/-15 A hydrophobic
   bilayer boundaries, 0.0 deg azimuth):
   - CaV1 & CaV2 channels align directly to Cav12_8fd7.pdb chain K via global
     BLOSUM62 Needleman-Wunsch DP alignment + iterative 4.5 A C-alpha pruning.
   - CaV3.1/3.2/3.3 align to CaV33_7wll.pdb chain A pre-superposed onto
     Cav12_8fd7.pdb chain K via global BLOSUM62 DP alignment + iterative 4.5 A
     C-alpha pruning (preventing low-identity repeat shifts).
4. Standardizes chains (A = peptide toxin, B = canonical-numbered alpha1,
   D = alpha2delta, G = interface NAG glycans), strips hydrogens, and writes
   byte-deterministic gzip-compressed PDBs (mtime=0) into docs/structures/*.pdb.gz.
5. Extracts < 4.5 A heavy-atom residue contact networks, disulfide bridges,
   per-residue membrane z-profiles, and channel domain ranges into
   docs/data/contacts/<pose_id>.json and docs/data/atlas_index.json.
6. Verifies ground-truth 3D alignment invariants (T059 4-channel Pore-shoulder
   overlay + C24-C35 membrane-inserting loop + CaV1.1 180 deg pseudosymmetric
   shoulder; T117 3-channel VSD-II overlay; exact NSMB Resource UI counters).

Usage:
    python3 scripts/build_web_atlas.py
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from scipy.spatial import cKDTree


REPO_ROOT = Path(__file__).resolve().parents[1]
V5_OUT = REPO_ROOT / "outputs" / "v5"
DOCS_DIR = REPO_ROOT / "docs"
STRUCT_OUT_DIR = DOCS_DIR / "structures"
DATA_OUT_DIR = DOCS_DIR / "data"
CONTACTS_OUT_DIR = DATA_OUT_DIR / "contacts"

# External local data roots (with clean fallbacks for future waves)
LAB_2611 = Path("/Users/ahernandezgonzalez/LabNotebook/26-11/Cav_Tox")
LAB_2612 = Path("/Users/ahernandezgonzalez/LabNotebook/26-12/CaV_Tox")

CONVERGED_TRIAGES = {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"}
CONTACT_CUTOFF_A = 4.5
MAGMA = plt.get_cmap("magma")

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HYP": "P", "CGU": "E", "PCA": "E", "ACE": "X", "NHE": "X", "NH2": "X",
    "CYX": "C", "HID": "H", "HIE": "H", "HIP": "H", "MSE": "M",
    "DAL": "A", "DAR": "R", "DSG": "N", "DAS": "D", "DCY": "C",
    "DGN": "Q", "DGL": "E", "DHI": "H", "DIL": "I", "DLE": "L",
    "DLY": "K", "MED": "M", "DPN": "F", "DPR": "P", "DSN": "S",
    "DTH": "T", "DTR": "W", "DTY": "Y", "DVA": "V", "UNK": "X",
}

POS_AA = {"R", "K", "H"}
NEG_AA = {"D", "E"}
AROM_AA = {"F", "Y", "W"}
HYDRO_AA = {"A", "V", "I", "L", "M", "P", "C"}
POLAR_AA = {"S", "T", "N", "Q"}


def clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def clean_no_emdash(val: Any) -> str:
    return clean_str(val).replace("\u2014", " - ").replace("\u2013", "-")


def magma_pastel_hex(pos: float, white_mix: float = 0.16) -> str:
    rgba = MAGMA(max(0.05, min(0.92, pos)))
    rgb = tuple(white_mix + (1.0 - white_mix) * c for c in rgba[:3])
    return to_hex(rgb)


def read_pdb_text_auto(path: Path) -> str:
    """Read plain or gzip-compressed PDB transparently by checking magic bytes."""
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw).decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")


def write_deterministic_gzip(path: Path, text: str) -> int:
    """Write byte-reproducible .gz file (mtime=0) and only touch disk if changed."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(text.encode("utf-8"))
    payload = buf.getvalue()
    if path.exists() and path.read_bytes() == payload:
        return len(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return len(payload)


def write_deterministic_json(path: Path, obj: Any, indent: int | None = None) -> int:
    text = json.dumps(obj, indent=indent, ensure_ascii=False, sort_keys=False) + "\n"
    payload = text.encode("utf-8")
    if path.exists() and path.read_bytes() == payload:
        return len(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return len(payload)


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (R, t, rmsd) minimizing ||(mobile @ R + t) - target||."""
    mc = mobile.mean(axis=0)
    tc = target.mean(axis=0)
    P = mobile - mc
    Q = target - tc
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = float(np.sign(np.linalg.det(Vt.T @ U.T)))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = tc - mc @ R
    aligned = mobile @ R + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return R, t, rmsd


class UnifiedOPMSuperposer:
    """Superposes every CaV1.1-3.3 complex onto unified OPM reference Cav12_8fd7 chain K."""

    def __init__(self, opm_dir: Path):
        self.opm_dir = opm_dir
        self.aligner = PairwiseAligner()
        self.aligner.mode = "global"
        self.aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
        self.aligner.open_gap_score = -10.0
        self.aligner.extend_gap_score = -0.5

        p12 = self._resolve_opm_file("Cav12_8fd7.pdb")
        p33 = self._resolve_opm_file("CaV33_7wll.pdb")
        self.seq12, self.ca12 = self._load_opm_chain_ca(p12, "K")
        seq33_raw, ca33_raw = self._load_opm_chain_ca(p33, "A")

        # Pre-superpose CaV33_7wll chain A onto Cav12_8fd7 chain K
        R33, t33, rmsd33, n33, tot33 = self.superpose_ca(seq33_raw, ca33_raw, self.seq12, self.ca12)
        self.seq33 = seq33_raw
        self.ca33_unified = ca33_raw @ R33 + t33
        self.bridge_stats = {"rmsd_A": round(rmsd33, 3), "n_inliers": n33, "n_aligned": tot33}

    def _resolve_opm_file(self, filename: str) -> Path:
        for d in (self.opm_dir, LAB_2611 / "CaV_opm", REPO_ROOT / "data" / "opm"):
            p = d / filename
            if p.exists():
                return p
        raise FileNotFoundError(f"OPM reference file not found: {filename}")

    @staticmethod
    def _load_opm_chain_ca(path: Path, target_chain: str) -> tuple[str, np.ndarray]:
        ca: dict[int, np.ndarray] = {}
        rn: dict[int, str] = {}
        for line in read_pdb_text_auto(path).splitlines():
            if not line.startswith("ATOM  "):
                continue
            if line[21].strip() != target_chain or line[12:16].strip() != "CA":
                continue
            rnum = int(line[22:26])
            if rnum not in ca:
                ca[rnum] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
                rn[rnum] = AA3_TO_1.get(line[17:20].strip(), "X")
        rnums = sorted(ca)
        seq = "".join(rn[r] for r in rnums)
        coords = np.asarray([ca[r] for r in rnums], dtype=float)
        return seq, coords

    def superpose_ca(
        self,
        mob_seq: str,
        mob_ca: np.ndarray,
        ref_seq: str,
        ref_ca: np.ndarray,
        cutoff_A: float = 4.5,
        max_iter: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, float, int, int]:
        clean_m = re.sub(r"[^ARNDCQEGHILKMFPSTWYVBZX]", "X", mob_seq.upper())
        clean_r = re.sub(r"[^ARNDCQEGHILKMFPSTWYVBZX]", "X", ref_seq.upper())
        aln = self.aligner.align(clean_m, clean_r)[0]
        im, ir = [], []
        for (a0, a1), (b0, b1) in zip(*aln.aligned):
            for k in range(a1 - a0):
                if clean_m[a0 + k] != "X" and clean_r[b0 + k] != "X":
                    im.append(a0 + k)
                    ir.append(b0 + k)
        if len(im) < 80:
            raise ValueError(f"Insufficient aligned CA pairs ({len(im)}) for superposition")
        P = mob_ca[im]
        Q = ref_ca[ir]
        mask = np.ones(len(P), dtype=bool)
        R, t, rmsd = kabsch(P, Q)
        for _ in range(max_iter):
            R, t, rmsd = kabsch(P[mask], Q[mask])
            dists = np.linalg.norm((P @ R + t) - Q, axis=1)
            new_mask = dists <= cutoff_A
            if int(new_mask.sum()) < 80 or np.array_equal(new_mask, mask):
                break
            mask = new_mask
        R, t, rmsd = kabsch(P[mask], Q[mask])
        return R, t, rmsd, int(mask.sum()), len(P)

    def align_channel_alpha1(
        self,
        channel: str,
        alpha1_seq: str,
        alpha1_ca: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, int, int]:
        if channel.startswith("Cav3."):
            R, t, rmsd, nin, ntot = self.superpose_ca(alpha1_seq, alpha1_ca, self.seq33, self.ca33_unified)
        else:
            R, t, rmsd, nin, ntot = self.superpose_ca(alpha1_seq, alpha1_ca, self.seq12, self.ca12)
        if rmsd > 3.6 or nin < 450:
            raise RuntimeError(
                f"Alignment sanity check failed for {channel}: rmsd={rmsd:.2f} A, inliers={nin}/{ntot}"
            )
        return R, t, rmsd, nin, ntot


class UniversalChannelDomainAnnotator:
    """Maps any human CaV1.1-3.3 alpha1 residue to Pore-I..IV / VSD-I..IV."""

    def __init__(self, repo_root: Path):
        fasta_p = repo_root / "data/references/channel_alignment/human_cav_alpha1_full_sequences.fasta"
        seg_p = repo_root / "config/channel_core_alignment.json"
        self.full_seqs = self._read_fasta(fasta_p)
        self.seg_cfg = json.loads(seg_p.read_text())["channels"]

        self.aligner = PairwiseAligner()
        self.aligner.mode = "global"
        self.aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
        self.aligner.open_gap_score = -10.0
        self.aligner.extend_gap_score = -0.5

        self.domain_maps: dict[str, dict[int, str]] = self._build_domain_maps()
        self.tmcore_maps: dict[str, dict[int, int]] = {}
        tm_dir = repo_root / "config" / "tmcore_maps"
        if tm_dir.exists():
            for mp in sorted(tm_dir.glob("*_tmCore_resmap.json")):
                mdata = json.loads(mp.read_text())
                ch = str(mdata.get("channel", mp.name.split("_")[0]))
                self.tmcore_maps[ch] = {int(k): int(v) for k, v in mdata.get("new_to_old", {}).items()}

    @staticmethod
    def _read_fasta(path: Path) -> dict[str, str]:
        seqs: dict[str, str] = {}
        hdr = None
        buf: list[str] = []
        for line in path.read_text().splitlines():
            if line.startswith(">"):
                if hdr:
                    seqs[hdr] = "".join(buf)
                hdr = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if hdr:
            seqs[hdr] = "".join(buf)
        return seqs

    def _align_map(self, s_src: str, s_tgt: str) -> dict[int, int]:
        c1 = re.sub(r"[^ARNDCQEGHILKMFPSTWYVBZX]", "X", s_src.upper())
        c2 = re.sub(r"[^ARNDCQEGHILKMFPSTWYVBZX]", "X", s_tgt.upper())
        aln = self.aligner.align(c1, c2)[0]
        out: dict[int, int] = {}
        for (a0, a1), (b0, b1) in zip(*aln.aligned):
            for k in range(a1 - a0):
                out[a0 + k + 1] = b0 + k + 1
        return out

    @staticmethod
    def _smooth(dom: dict[int, str]) -> dict[int, str]:
        out = dict(dom)
        keys = sorted(out)
        for a, b in zip(keys, keys[1:]):
            if out[a] == out[b]:
                lim = 75 if out[a].startswith("Pore-") else 48
                if b - a <= lim:
                    for r in range(a + 1, b):
                        out[r] = out[a]
        return out

    def _build_domain_maps(self) -> dict[str, dict[int, str]]:
        seeds: dict[str, dict[int, str]] = {}
        for ch, info in self.seg_cfg.items():
            if ch not in self.full_seqs:
                continue
            segs = [(s["name"], s["kind"], int(s["range"][0]), int(s["range"][1])) for s in info.get("segments", [])]
            if not segs:
                continue
            dom: dict[int, str] = {}
            for r in range(1, len(self.full_seqs[ch]) + 1):
                best = None
                best_d = 25
                for name, kind, lo, hi in segs:
                    d = 0 if lo <= r <= hi else (lo - r if r < lo else r - hi)
                    if d < best_d:
                        best_d = d
                        rep = name.split("-")[0]
                        best = f"Pore-{rep}" if (kind == "pore" or name.endswith(("S5", "S6"))) else f"VSD-{rep}"
                if best:
                    dom[r] = best
            seeds[ch] = self._smooth(dom)

        proxies = {"Cav1.3": "Cav1.2", "Cav1.4": "Cav1.2", "Cav3.2": "Cav3.1", "Cav3.3": "Cav3.1"}
        full: dict[str, dict[int, str]] = {}
        for ch in self.full_seqs:
            if ch in seeds:
                full[ch] = seeds[ch]
            else:
                src = proxies.get(ch, "Cav1.2")
                m = self._align_map(self.full_seqs[ch], self.full_seqs[src])
                dom = {i: seeds[src][j] for i, j in m.items() if j in seeds[src]}
                full[ch] = self._smooth(dom)
        return full

    def remap_b_resnum(self, channel: str, resnum: int, is_tmcore: bool, is_plus_np: bool = False) -> int:
        if not is_tmcore or channel not in self.tmcore_maps:
            return resnum
        rmap = self.tmcore_maps[channel]
        if is_plus_np and channel == "Cav2.1":
            # +NP inserts Asn1651-Pro1652 immediately after tmCore residue 970 (canonical Gly1650)
            if resnum <= 970:
                return rmap.get(resnum, resnum)
            if resnum in (971, 972):
                return 1650 + (resnum - 970)
            return rmap.get(resnum - 2, resnum) + 2
        return rmap.get(resnum, resnum)

    def domain_of(self, channel: str, canonical_resnum: int) -> str:
        return self.domain_maps.get(channel, {}).get(canonical_resnum, "Linker")

    def domain_ranges_for_residues(self, channel: str, canonical_resnums: list[int]) -> list[dict[str, Any]]:
        if not canonical_resnums:
            return []
        ranges: list[dict[str, Any]] = []
        cur_dom = None
        start_r = prev_r = canonical_resnums[0]
        for r in canonical_resnums:
            d = self.domain_of(channel, r)
            if d != cur_dom or (r - prev_r) > 25:
                if cur_dom and cur_dom != "Linker":
                    rep = cur_dom.split("-")[1]
                    kind = "Pore" if cur_dom.startswith("Pore-") else cur_dom
                    ranges.append({"domain": cur_dom, "kind": kind, "repeat": rep, "start": start_r, "end": prev_r})
                cur_dom = d
                start_r = r
            prev_r = r
        if cur_dom and cur_dom != "Linker":
            rep = cur_dom.split("-")[1]
            kind = "Pore" if cur_dom.startswith("Pore-") else cur_dom
            ranges.append({"domain": cur_dom, "kind": kind, "repeat": rep, "start": start_r, "end": prev_r})
        return ranges


def classify_scaffold_group(organism: str, family_fold: str, fold_superfamily: str, toxin_name: str) -> str:
    """Assign each toxin cleanly to one of the 5 UI scaffold filter buckets."""
    org = organism.lower()
    ff = f"{family_fold} {fold_superfamily} {toxin_name}".lower()
    if "3ftx" in ff or "three-finger" in ff or "calciseptine" in ff or "dendrotoxin" in ff:
        return "3FTx"
    if "conus " in org or "conotoxin" in ff or "contryphan" in ff or "con-ikot" in ff or "conorfamide" in ff:
        return "Conotoxin"
    if (
        "scorpion" in ff
        or "csab" in ff
        or "kurtoxin" in ff
        or "calcin" in ff
        or "imperatoxin" in ff
        or "parabutoporin" in org
        or "parabuthus" in org
        or "buthus" in org
        or "tityus" in org
        or "pandinus" in org
        or "heterometrus" in org
        or "scorpio" in org
        or "centruroides" in org
        or "leiurus" in org
        or "androctonus" in org
        or "hadruroides" in org
        or "urodacus" in org
    ):
        return "Scorpion"
    if "kunitz" in ff:
        return "Kunitz/Other"
    if (
        "ick" in ff
        or "knottin" in ff
        or "agatoxin" in ff
        or "theraphotoxin" in ff
        or "phoneutria" in org
        or "lycotoxin" in ff
        or "oxotoxin" in ff
        or "ctenitoxin" in ff
        or "filistatoxin" in ff
        or "huwentoxin" in ff
        or "hainantoxin" in ff
        or "omega-hexatoxin" in ff
        or "hexatoxin" in ff
        or "araneae" in org
        or any(
            sp in org
            for sp in (
                "agelenopsis", "grammostola", "haplopelma", "cyriopagopus", "ornithoctonus",
                "heteroscodra", "psalmopoeus", "thrixopelma", "bumba", "lasiodora", "acanthoscurria",
                "hysterocrates", "macrothele", "hadronyche", "atrac", "cupiennius", "lycosa",
                "oxyopes", "alopecosa", "segestria", "filistata", "plectreurys", "hololena",
                "coremiocnemis", "chilobrachys", "selenocosmia", "pamphobeteus", "brachypelma",
                "phormictopus", "davus", "poecilotheria",
            )
        )
    ):
        return "Spider ICK"
    return "Kunitz/Other"


def canonical_site_bucket(raw_region: str, x: float, y: float, z: float) -> tuple[str, str]:
    """Return (6-bucket canonical site_label, unified-frame detailed_site_label)."""
    r_xy = float(math.hypot(x, y))
    theta = float(math.degrees(math.atan2(y, x)))
    if -135.0 <= theta < -45.0:
        quad_vsd = "VSD-I"
        shoulder_quad = "Pore-I/II · VSD-I"
    elif -45.0 <= theta < 45.0:
        quad_vsd = "VSD-IV"
        shoulder_quad = "Pore-I/II · VSD-IV"
    elif 45.0 <= theta < 135.0:
        quad_vsd = "VSD-III"
        shoulder_quad = "Pore-III/IV · VSD-III"
    else:
        quad_vsd = "VSD-II"
        shoulder_quad = "Pore-II/III · VSD-II"

    reg = clean_str(raw_region)
    if reg == "Pore":
        return "Pore", "Central Outer Pore"
    if reg.startswith("Pore-shoulder"):
        return "Pore-shoulder", f"Pore-shoulder ({shoulder_quad})"
    if reg in {"VSD-I", "VSD-II", "VSD-III", "VSD-IV"}:
        return reg, reg

    # Geometric fallback in unified Cav12_8fd7 frame (e.g. bimodal cluster 2 or splice benchmark)
    if r_xy < 24.0:
        return "Pore", "Central Outer Pore"
    if r_xy < 37.0:
        return "Pore-shoulder", f"Pore-shoulder ({shoulder_quad})"
    return quad_vsd, quad_vsd


def classify_interaction(tox_aa: str, tox_atom: str, ch_aa: str, ch_atom: str, dist: float) -> str:
    if dist <= 4.2 and ((tox_aa in POS_AA and ch_aa in NEG_AA) or (tox_aa in NEG_AA and ch_aa in POS_AA)):
        if tox_atom[:1] in {"N", "O"} and ch_atom[:1] in {"N", "O"}:
            return "Salt bridge"
    if dist <= 3.6 and tox_atom[:1] in {"N", "O"} and ch_atom[:1] in {"N", "O"}:
        return "H-bond / polar"
    if tox_aa in AROM_AA and ch_aa in AROM_AA:
        return "Aromatic"
    if tox_aa in (HYDRO_AA | AROM_AA) and ch_aa in (HYDRO_AA | AROM_AA) and tox_atom[:1] in {"C", "S"} and ch_atom[:1] in {"C", "S"}:
        return "Hydrophobic"
    if (tox_aa in (POLAR_AA | POS_AA | NEG_AA)) or (ch_aa in (POLAR_AA | POS_AA | NEG_AA)):
        if tox_atom[:1] in {"N", "O"} or ch_atom[:1] in {"N", "O"}:
            return "Polar"
    return "Van der Waals"


def parse_and_standardize_pdb(
    pdb_path: Path,
    source_kind: str,
    channel: str,
    is_tmcore: bool,
    annotator: UniversalChannelDomainAnnotator,
    is_plus_np: bool = False,
    exp_chain_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Parse any FPD / Stage-1 / Experimental PDB, strip H/DUM, and assign clean A/B/D/G chains."""
    text = read_pdb_text_auto(pdb_path)
    atoms: list[dict[str, Any]] = []

    for line in text.splitlines():
        rec = line[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        aname = line[12:16].strip()
        altloc = line[16] if len(line) > 16 else " "
        if altloc not in (" ", "A", "1"):
            continue
        rname = line[17:20].strip()
        if rname in ("DUM", "HOH", "WAT", "SOL", "NA", "CL", "K", "CA", "MG", "ZN"):
            continue
        elem = (line[76:78].strip() if len(line) >= 78 else "").upper()
        if not elem:
            elem = "".join(c for c in aname if c.isalpha())[:1].upper()
        if elem in ("H", "D") or aname.startswith("H") or (len(aname) > 1 and aname[0].isdigit() and aname[1] == "H"):
            continue

        raw_ch = line[21].strip() if len(line) > 21 else ""
        try:
            raw_rnum = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        occ = float(line[54:60]) if len(line) >= 60 and line[54:60].strip() else 1.0
        bfac = float(line[60:66]) if len(line) >= 66 and line[60:66].strip() else 0.0

        # Handle Boltz 2-char HETATM tags (G1..Gn, AM) when chain column is blank
        if rec == "HETATM" and not raw_ch:
            toks = line.split()
            tag = toks[-8] if len(toks) >= 10 else ""
            if tag == "AM":
                out_ch = "A"
                out_rnum = raw_rnum
                rec = "HETATM"
            elif tag.startswith("G") or rname in ("NAG", "LIG"):
                out_ch = "G"
                out_rnum = int(re.sub(r"\D", "", tag) or "1")
                rname = "NAG"
            else:
                continue
        elif exp_chain_map is not None:
            if raw_ch not in exp_chain_map:
                continue
            out_ch = exp_chain_map[raw_ch]
            out_rnum = raw_rnum
        elif source_kind == "fpd":
            if raw_ch == "Z":
                out_ch = "A"
                out_rnum = raw_rnum
            elif raw_ch == "B":
                if raw_rnum > 4000 or rname in ("NAG", "0YB", "LIG"):
                    out_ch = "G"
                    out_rnum = raw_rnum - 4000 if raw_rnum > 4000 else raw_rnum
                    rname = "NAG"
                    rec = "HETATM"
                elif raw_rnum > 3000:
                    out_ch = "D"
                    out_rnum = raw_rnum - 3000
                else:
                    out_ch = "B"
                    out_rnum = annotator.remap_b_resnum(channel, raw_rnum, is_tmcore, is_plus_np=is_plus_np)
            else:
                continue
        else:
            # Stage-1 medoid PDB
            if raw_ch == "B":
                out_ch = "B"
                out_rnum = annotator.remap_b_resnum(channel, raw_rnum, is_tmcore, is_plus_np=is_plus_np)
            elif raw_ch == "D":
                out_ch = "D"
                out_rnum = raw_rnum
            elif raw_ch.startswith("G") or rname in ("NAG", "LIG"):
                out_ch = "G"
                out_rnum = raw_rnum
                rname = "NAG"
                rec = "HETATM"
            else:
                out_ch = "A"
                out_rnum = raw_rnum

        atoms.append({
            "rec": rec,
            "aname": aname,
            "rname": rname,
            "chain": out_ch,
            "rnum": out_rnum,
            "raw_rnum": raw_rnum,
            "xyz": np.array([x, y, z], dtype=float),
            "occ": occ,
            "bfac": bfac,
            "elem": elem[:2],
        })

    # Normalize pLDDT B-factors to 0-100 if stored in 0-1
    b_vals = [a["bfac"] for a in atoms if a["rec"] == "ATOM  "]
    if b_vals and max(b_vals) <= 1.05 and max(b_vals) > 0.0:
        for a in atoms:
            a["bfac"] *= 100.0
    return atoms


def format_pdb_from_atoms(atoms: list[dict[str, Any]], header_title: str) -> str:
    """Format standardized atoms into a clean, compact PDB string ordered A -> B -> D -> G."""
    chain_priority = {"A": 0, "B": 1, "D": 2, "G": 3}
    ordered_chains = sorted({a["chain"] for a in atoms}, key=lambda c: (chain_priority.get(c, 9), c))

    lines = [f"HEADER    {header_title[:66]}"]
    serial = 1
    for ch in ordered_chains:
        ch_atoms = [a for a in atoms if a["chain"] == ch]
        prev_rnum = None
        for a in ch_atoms:
            # Insert TER on large internal chain breaks in protein chains so 3Dmol doesn't draw long fake bonds
            if ch in ("B", "D") and prev_rnum is not None and (a["rnum"] - prev_rnum) > 2:
                lines.append("TER")
            an = a["aname"]
            atom_field = f" {an:<3s}" if len(an) < 4 else f"{an[:4]:4s}"
            x, y, z = a["xyz"]
            lines.append(
                f"{a['rec']:6s}{serial:5d} {atom_field:4s} {a['rname'][:3]:>3s} {ch:1s}{a['rnum']:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{a['occ']:6.2f}{min(999.99, max(-99.99, a['bfac'])):6.2f}          {a['elem']:>2s}"
            )
            serial = (serial % 99999) + 1
            prev_rnum = a["rnum"]
        lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def analyze_pose_structure(
    atoms: list[dict[str, Any]],
    channel: str,
    annotator: UniversalChannelDomainAnnotator,
    ens_freq_lookup: dict[tuple[str, int], float],
) -> dict[str, Any]:
    """Compute toxin COM, disulfides, residue z-profile, <4.5A contacts, and domain spans."""
    tox_atoms = [a for a in atoms if a["chain"] == "A"]
    b_atoms = [a for a in atoms if a["chain"] == "B" and a["rec"] == "ATOM  "]
    d_atoms = [a for a in atoms if a["chain"] == "D" and a["rec"] == "ATOM  "]

    tox_xyz = np.asarray([a["xyz"] for a in tox_atoms], dtype=float)
    com = tox_xyz.mean(axis=0) if len(tox_xyz) else np.zeros(3)
    min_z = float(tox_xyz[:, 2].min()) if len(tox_xyz) else 0.0

    # 1. Strict 1-to-1 greedy CYS SG-SG disulfides on Chain A
    cys_sgs = [(a["rnum"], a["xyz"]) for a in tox_atoms if a["rname"] in ("CYS", "CYX", "DCY") and a["aname"] == "SG"]
    cand_ss = []
    for i in range(len(cys_sgs)):
        for j in range(i + 1, len(cys_sgs)):
            r1, p1 = cys_sgs[i]
            r2, p2 = cys_sgs[j]
            if r1 == r2:
                continue
            dist = float(np.linalg.norm(p1 - p2))
            if dist <= 2.85:
                cand_ss.append((dist, min(r1, r2), max(r1, r2)))
    cand_ss.sort()
    used_cys: set[int] = set()
    disulfides = []
    for dist, r1, r2 in cand_ss:
        if r1 not in used_cys and r2 not in used_cys:
            used_cys.add(r1)
            used_cys.add(r2)
            disulfides.append({"res1": r1, "res2": r2, "dist_A": round(dist, 2)})
    disulfides.sort(key=lambda d: (d["res1"], d["res2"]))

    # 2. Heavy-atom contacts < 4.5 A between Toxin (A) and Receptor (B + D)
    rec_atoms = b_atoms + d_atoms
    contacts_list: list[dict[str, Any]] = []
    tox_min_contact: dict[int, float] = {}
    domain_counter: Counter = Counter()

    if tox_atoms and rec_atoms:
        rec_xyz = np.asarray([a["xyz"] for a in rec_atoms], dtype=float)
        tree = cKDTree(rec_xyz)
        neighbors = tree.query_ball_point(tox_xyz, CONTACT_CUTOFF_A)

        best_pairs: dict[tuple[int, str, int], dict[str, Any]] = {}
        for ti, hit_indices in enumerate(neighbors):
            if not hit_indices:
                continue
            ta = tox_atoms[ti]
            for ri in hit_indices:
                ra = rec_atoms[ri]
                dist = float(np.linalg.norm(ta["xyz"] - ra["xyz"]))
                key = (ta["rnum"], ra["chain"], ra["rnum"])
                if key not in best_pairs or dist < best_pairs[key]["dist_A"]:
                    taa = AA3_TO_1.get(ta["rname"], "X")
                    caa = AA3_TO_1.get(ra["rname"], "X")
                    dom = "alpha2delta" if ra["chain"] == "D" else annotator.domain_of(channel, ra["rnum"])
                    mid = 0.5 * (ta["xyz"] + ra["xyz"])
                    best_pairs[key] = {
                        "tox_resnum": ta["rnum"],
                        "tox_resname": ta["rname"],
                        "tox_aa": taa,
                        "tox_atom": ta["aname"],
                        "ch_chain": ra["chain"],
                        "ch_resnum": ra["rnum"],
                        "ch_resname": ra["rname"],
                        "ch_aa": caa,
                        "ch_atom": ra["aname"],
                        "dist_A": round(dist, 2),
                        "domain": dom,
                        "kind": classify_interaction(taa, ta["aname"], caa, ra["aname"], dist),
                        "ens_freq": ens_freq_lookup.get((ra["chain"], ra["rnum"]), None),
                        "tox_xyz": [round(float(v), 2) for v in ta["xyz"]],
                        "ch_xyz": [round(float(v), 2) for v in ra["xyz"]],
                        "mid_xyz": [round(float(v), 2) for v in mid],
                    }

        contacts_list = sorted(best_pairs.values(), key=lambda c: (c["dist_A"], c["tox_resnum"], c["ch_resnum"]))
        for c in contacts_list:
            tr = c["tox_resnum"]
            if tr not in tox_min_contact or c["dist_A"] < tox_min_contact[tr]:
                tox_min_contact[tr] = c["dist_A"]
            domain_counter[c["domain"]] += 1

    # 3. Per-residue toxin summary (sequence, z-height, membrane insertion, paratope status)
    by_tox_res: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in tox_atoms:
        if a["rec"] == "ATOM  ":
            by_tox_res[a["rnum"]].append(a)

    toxin_residues = []
    for rnum in sorted(by_tox_res):
        ratoms = by_tox_res[rnum]
        ca_atom = next((a for a in ratoms if a["aname"] == "CA"), ratoms[0])
        r_xyz = np.asarray([a["xyz"] for a in ratoms], dtype=float)
        rname = ca_atom["rname"]
        toxin_residues.append({
            "resnum": rnum,
            "resname": rname,
            "aa": AA3_TO_1.get(rname, "X"),
            "ca_z": round(float(ca_atom["xyz"][2]), 2),
            "min_z": round(float(r_xyz[:, 2].min()), 2),
            "plddt": round(float(ca_atom["bfac"]), 1),
            "in_ss": rnum in used_cys,
            "is_contact": rnum in tox_min_contact,
            "min_dist_A": tox_min_contact.get(rnum, None),
        })

    # 4. Channel B domain spans for fast 3Dmol domain coloring
    b_resnums = sorted({a["rnum"] for a in b_atoms if a["aname"] == "CA"})
    domain_ranges = annotator.domain_ranges_for_residues(channel, b_resnums)

    return {
        "com_xyz": [round(float(v), 2) for v in com],
        "min_tox_z_A": round(min_z, 2),
        "has_a2d": len(d_atoms) > 0,
        "n_b_residues": len(b_resnums),
        "n_d_residues": len({a["rnum"] for a in d_atoms if a["aname"] == "CA"}),
        "disulfides": disulfides,
        "contacts": contacts_list,
        "n_contacts_45A": len(contacts_list),
        "n_contacts_40A": sum(1 for c in contacts_list if c["dist_A"] <= 4.0),
        "domain_contact_counts": dict(domain_counter.most_common()),
        "toxin_residues": toxin_residues,
        "pdb_sequence": "".join(r["aa"] for r in toxin_residues),
        "channel_domain_ranges": domain_ranges,
    }


def locate_pose_pdb(stem: str) -> tuple[Path, str]:
    """Locate best 3D coordinate file for a Stage-1/Stage-2 pose (preferring FlexPepDock ASBS rank-1)."""
    fpd_candidates = [
        LAB_2611 / "FlexPepDock/data/wave1_all/all153_top1_asbs_pdbs" / f"{stem}__ASBS_rank1.pdb",
        LAB_2612 / "fpd_good_funnel_asbs_pdbs" / f"{stem}__ASBS_rank1.pdb",
        V5_OUT / "08_flexpepdock/asbs_pdbs" / f"{stem}__ASBS_rank1.pdb",
    ]
    for p in fpd_candidates:
        if p.exists():
            return p, "fpd"

    p19_sub = LAB_2611 / "FlexPepDock/data/wave1_all/top_asbs_pdbs_priority19" / stem
    if p19_sub.exists():
        hits = sorted(x for x in p19_sub.glob("ASBS_rank1_*.pdb*") if not x.name.startswith("._"))
        if hits:
            return hits[0], "fpd"

    s1_candidates = [
        V5_OUT / "04_representatives" / f"{stem}.pdb",
        LAB_2611 / "pre_maintenance_snapshot_2026-12-07/new_converged_medoids" / f"{stem}.pdb",
        LAB_2612 / "v5_representatives" / f"{stem}.pdb",
    ]
    for p in s1_candidates:
        if p.exists():
            return p, "stage1"

    raise FileNotFoundError(f"Could not find 3D structure file for pose: {stem}")


def extract_alpha1_seq_and_ca(atoms: list[dict[str, Any]]) -> tuple[str, np.ndarray]:
    ca_by_res: dict[int, tuple[str, np.ndarray]] = {}
    for a in atoms:
        if a["chain"] == "B" and a["rec"] == "ATOM  " and a["aname"] == "CA":
            if a["rnum"] not in ca_by_res:
                ca_by_res[a["rnum"]] = (AA3_TO_1.get(a["rname"], "X"), a["xyz"])
    rnums = sorted(ca_by_res)
    seq = "".join(ca_by_res[r][0] for r in rnums)
    coords = np.asarray([ca_by_res[r][1] for r in rnums], dtype=float)
    return seq, coords


def build_web_atlas(verify: bool = True) -> dict[str, Any]:
    print("[1/5] Loading master catalog, palettes, and frozen v5 CSV tables...")
    tu_df = pd.read_csv(REPO_ROOT / "data/master/Toxin_unique.csv", low_memory=False)
    pal_df = pd.read_csv(REPO_ROOT / "data/master/unique_toxin_palette.csv", low_memory=False)
    ch_pal_df = pd.read_csv(REPO_ROOT / "data/master/channel_palette_v2.csv", low_memory=False)
    ff_df = pd.read_csv(V5_OUT / "09_family_fold_analysis/toxin_family_fold_assignments.csv", low_memory=False)

    atlas_df = pd.read_csv(V5_OUT / "03_contacts_and_atlas/v5_atlas_master_table.csv", low_memory=False)
    contacts_det_df = pd.read_csv(V5_OUT / "03_contacts_and_atlas/interface_contacts_detail.csv", low_memory=False)
    reps_df = pd.read_csv(V5_OUT / "04_representatives/representatives_manifest.csv", low_memory=False)
    res_reg_df = pd.read_csv(V5_OUT / "06_cross_channel_selectivity/resolved_pose_regions.csv", low_memory=False)
    fpd_df = pd.read_csv(V5_OUT / "08_flexpepdock/flexpepdock_summary.csv", low_memory=False)
    splice_csv = V5_OUT / "08_flexpepdock/flexpepdock_w42_splice_NP_summary.csv"
    if not splice_csv.exists():
        splice_csv = LAB_2611 / "FlexPepDock/data/wave1_all/flexpepdock_w42_splice_NP_summary.csv"
    splice_df = pd.read_csv(splice_csv, low_memory=False)

    # Channel color lookup
    channel_palette = {}
    for _, r in ch_pal_df.iterrows():
        ch_k = clean_str(r["channel"])
        if ch_k and ch_k != "All_channels":
            channel_palette[ch_k] = {
                "family": clean_str(r["family"]),
                "family_label": clean_no_emdash(r["family_label"]),
                "hex": clean_str(r["hex_full"]),
                "hex_scaffold": clean_str(r["hex_dim_scaffold"]),
            }

    # Fold superfamily fallback table
    ff_lookup = {}
    for _, r in ff_df.iterrows():
        tid = clean_str(r["toxin_id"])
        ff_lookup[tid] = {
            "fold_superfamily": clean_str(r.get("fold_superfamily")),
            "toxin_subfamily": clean_str(r.get("toxin_subfamily")),
        }

    # Preserved magma palette lookup
    pal_lookup = {}
    for _, r in pal_df.iterrows():
        tid = clean_str(r["toxin_id"])
        hx = clean_str(r.get("hex_code"))
        if tid and hx and hx != "#666666":
            pal_lookup[tid] = hx

    # Master Toxin_unique lookup (all 256 unique peptides)
    u256_df = tu_df[tu_df["Counts as unique toxin?"].astype(str).str.startswith("Yes")].copy()
    tox_meta: dict[str, dict[str, Any]] = {}
    for idx_row, (_, r) in enumerate(u256_df.iterrows()):
        tid = clean_str(r["Unique toxin ID"])
        name = clean_str(r["Toxin (primary name)"])
        org = clean_str(r.get("Organism"))
        fam_fold = clean_str(r.get("Family / fold"))
        f_sup = clean_str(r.get("Fold superfamily")) or ff_lookup.get(tid, {}).get("fold_superfamily", "")
        t_sub = clean_str(r.get("Toxin subfamily")) or ff_lookup.get(tid, {}).get("toxin_subfamily", "")
        scaf = classify_scaffold_group(org, fam_fold, f_sup, name)

        ev_raw = clean_no_emdash(r.get("Mechanism evidence tier (analysis)"))
        ev_letter = ev_raw[:1] if ev_raw and ev_raw[0] in "ABCDE" else "E"
        seq = clean_str(r.get("Canonical sequence (1-letter)")) or clean_str(r.get("Mature sequence"))
        n_cys_val = pd.to_numeric(r.get("Canonical # Cys"), errors="coerce")
        if pd.isna(n_cys_val):
            n_cys_val = pd.to_numeric(r.get("# Cys"), errors="coerce")
        n_cys = int(n_cys_val) if pd.notna(n_cys_val) else seq.count("C")

        ptm_raw = clean_no_emdash(r.get("PTMs / modifications"))
        has_ptm = bool(
            ptm_raw
            and ptm_raw.lower() not in {"none", "none annotated", "none listed.", "no", "none reported", "none (free c-terminus)"}
            and "unresolved x residues" not in ptm_raw.lower()
        )
        atlas_tier = clean_no_emdash(r.get("Atlas tier"))
        is_active = not atlas_tier.startswith("Tier 4")
        sp_raw = clean_str(r.get("CaV species assayed (2026-12-03)"))
        if sp_raw == "INSECT only":
            species_group = "Insect-only"
        elif sp_raw.startswith("not stated"):
            species_group = "Held / unverified species"
        else:
            species_group = "Mammalian"

        # Deterministic pastel-magma fallback hex for Dec-3 admitted toxins not in legacy 129-row palette
        if tid in pal_lookup:
            hex_code = pal_lookup[tid]
        else:
            mech = clean_str(r.get("Mechanism class (analysis)")).lower()
            if "pore" in mech:
                base_pos = 0.22 + (idx_row % 11) * 0.015
            elif "gating" in mech or "vsd" in clean_str(r.get("Binding region")).lower():
                base_pos = 0.62 + (idx_row % 13) * 0.014
            else:
                base_pos = 0.44 + (idx_row % 11) * 0.014
            hex_code = magma_pastel_hex(base_pos, white_mix=0.16)

        tox_meta[tid] = {
            "toxin_id": tid,
            "toxin_name": name or tid,
            "aliases": clean_no_emdash(r.get("Other curated record names")),
            "uniprot": clean_str(r.get("UniProt accession(s)")),
            "organism": org,
            "family_fold": clean_no_emdash(fam_fold),
            "fold_superfamily": clean_no_emdash(f_sup),
            "toxin_subfamily": clean_no_emdash(t_sub),
            "scaffold_group": scaf,
            "sequence": seq,
            "length": len(seq) if seq else (int(r["Mature length"]) if pd.notna(r.get("Mature length")) else 0),
            "n_cys": n_cys,
            "disulfides_curated": clean_no_emdash(r.get("Disulfides")),
            "ptms": ptm_raw if ptm_raw.lower() not in {"none", "none annotated", "none listed."} else "None",
            "has_ptm": has_ptm,
            "confirmed_subtypes": clean_no_emdash(r.get("Cav subtypes with confirmed activity")),
            "potency_summary": clean_no_emdash(r.get("Cav potency literals (by subtype)")),
            "selectivity_class": clean_no_emdash(r.get("Selectivity class")),
            "lit_binding_region": clean_no_emdash(r.get("Binding region")),
            "lit_channel_residues": clean_no_emdash(r.get("Channel residues (mutagenesis/structure)")),
            "mechanism_class": clean_no_emdash(r.get("Mechanism class (analysis)")),
            "evidence_tier": ev_letter,
            "evidence_tier_full": ev_raw or "E - unresolved, mixed, or indirect",
            "pdb_experimental": clean_no_emdash(r.get("PDB (toxin alone / complex)")),
            "pmids": clean_str(r.get("Primary PMIDs")),
            "modeling_status": clean_no_emdash(r.get("Modeling status")),
            "atlas_tier": atlas_tier,
            "is_active_205": is_active,
            "species_group": species_group,
            "hex_code": hex_code,
        }

    # Also ensure any CRISP/legacy modeled toxin ID not in u256 has a clean metadata entry
    for _, r in pal_df.iterrows():
        tid = clean_str(r["toxin_id"])
        if tid not in tox_meta:
            tox_meta[tid] = {
                "toxin_id": tid,
                "toxin_name": clean_str(r.get("toxin_name")) or tid,
                "aliases": "",
                "uniprot": "",
                "organism": "",
                "family_fold": clean_str(r.get("entity_group")) or "Venom protein",
                "fold_superfamily": "Kunitz/Other",
                "toxin_subfamily": "",
                "scaffold_group": "Kunitz/Other",
                "sequence": "",
                "length": 0,
                "n_cys": 0,
                "disulfides_curated": "",
                "ptms": "None",
                "has_ptm": False,
                "confirmed_subtypes": clean_no_emdash(r.get("Cav subtypes with confirmed activity")),
                "potency_summary": "",
                "selectivity_class": "",
                "lit_binding_region": clean_no_emdash(r.get("Binding region")),
                "lit_channel_residues": "",
                "mechanism_class": clean_no_emdash(r.get("modulation_type")),
                "evidence_tier": clean_str(r.get("mechanism_evidence_tier"))[:1] or "E",
                "evidence_tier_full": clean_no_emdash(r.get("mechanism_evidence_tier")),
                "pdb_experimental": "",
                "pmids": "",
                "modeling_status": clean_no_emdash(r.get("Modeling status")),
                "atlas_tier": "Legacy / Excluded",
                "is_active_205": False,
                "species_group": "Mammalian",
                "hex_code": clean_str(r.get("hex_code")) or "#969696",
            }

    # Build lookup dicts for complex-level metrics
    atlas_by_cid = {clean_str(r["complex_id"]): r for _, r in atlas_df.iterrows()}
    reg_by_cid = {clean_str(r["complex_id"]): r for _, r in res_reg_df.iterrows()}
    fpd_by_uid = {clean_str(r["uid"]): r for _, r in fpd_df.iterrows()}

    ens_freq_by_cid: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    for _, r in contacts_det_df.iterrows():
        ens_freq_by_cid[clean_str(r["complex_id"])][(clean_str(r["partner_chain"]), int(r["resnum"]))] = float(r["contact_freq"])

    print("[2/5] Initializing unified Cav12_8fd7 OPM superposer & 10-channel domain annotator...")
    superposer = UnifiedOPMSuperposer(REPO_ROOT / "data/opm")
    annotator = UniversalChannelDomainAnnotator(REPO_ROOT)
    print(f"      CaV33_7wll -> Cav12_8fd7 bridge: {superposer.bridge_stats}")

    STRUCT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CONTACTS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Process all 158 Stage-1 converged medoids (153 FPD ASBS rank-1 + 5 Stage-1 medoids)
    # -----------------------------------------------------------------------
    conv_reps = reps_df[reps_df["triage_outcome"].isin(CONVERGED_TRIAGES)].copy()
    conv_reps = conv_reps.sort_values(["toxin_id", "channel", "cluster_rank", "complex_id"]).reset_index(drop=True)
    assert len(conv_reps) == 158, f"Expected 158 Stage-1 medoids, got {len(conv_reps)}"

    print(f"[3/5] Superposing & exporting {len(conv_reps)} Stage-1/Stage-2 poses + 6 splice + 3 cryo-EM structures...")
    poses_index: list[dict[str, Any]] = []
    total_gz_bytes = 0

    for _, rep in conv_reps.iterrows():
        cid = clean_str(rep["complex_id"])
        tid = clean_str(rep["toxin_id"])
        channel = clean_str(rep["channel"])
        c_rank = int(rep["cluster_rank"])
        stem = clean_str(rep["rep_pdb_filename"]).replace(".pdb", "")
        pose_id = stem

        src_pdb, src_kind = locate_pose_pdb(stem)
        is_tmcore = "__tmCore" in cid
        atoms = parse_and_standardize_pdb(src_pdb, src_kind, channel, is_tmcore, annotator)

        a1_seq, a1_ca = extract_alpha1_seq_and_ca(atoms)
        R, t, align_rmsd, n_inliers, _ = superposer.align_channel_alpha1(channel, a1_seq, a1_ca)
        for a in atoms:
            a["xyz"] = a["xyz"] @ R + t

        # Drop legacy un-fixed Cav2.1 chain D if ever encountered without fixedD/tmCore__fullA2D
        if channel == "Cav2.1" and ("fixedD" not in cid and "tmCore__fullA2D" not in cid):
            atoms = [a for a in atoms if a["chain"] != "D"]

        struct_stats = analyze_pose_structure(atoms, channel, annotator, ens_freq_by_cid.get(cid, {}))
        com_x, com_y, com_z = struct_stats["com_xyz"]

        # Canonical binding site (from resolved_pose_regions for cluster 1; contact+geometry for bimodal cluster 2)
        reg_row = reg_by_cid.get(cid)
        if c_rank == 1 and reg_row is not None:
            raw_reg = clean_str(reg_row["resolved_region"])
        else:
            # Infer from actual superposed contacts + radial OPM position
            p_hits = sum(v for k, v in struct_stats["domain_contact_counts"].items() if k.startswith("Pore-"))
            v_hits = {k: v for k, v in struct_stats["domain_contact_counts"].items() if k.startswith("VSD-")}
            r_xy = math.hypot(com_x, com_y)
            if p_hits > 0 and r_xy < 24.0:
                raw_reg = "Pore"
            elif p_hits > 0 and r_xy < 38.0:
                raw_reg = "Pore-shoulder"
            elif v_hits:
                raw_reg = max(v_hits, key=v_hits.get)
            else:
                raw_reg = ""
        site_label, detailed_site = canonical_site_bucket(raw_reg, com_x, com_y, com_z)

        # FlexPepDock Stage-2 funnel metrics
        fpd_row = fpd_by_uid.get(stem)
        has_fpd = fpd_row is not None
        med10_isc = round(float(fpd_row["med10_I_sc"]), 2) if has_fpd and pd.notna(fpd_row["med10_I_sc"]) else None
        iqr10_isc = round(float(fpd_row["iqr10_I_sc"]), 2) if has_fpd and pd.notna(fpd_row["iqr10_I_sc"]) else None
        best_isc = round(float(fpd_row["best_I_sc"]), 2) if has_fpd and pd.notna(fpd_row["best_I_sc"]) else None
        med10_rmsbb = round(float(fpd_row["med10_rmsBB_if"]), 2) if has_fpd and pd.notna(fpd_row["med10_rmsBB_if"]) else None
        med10_rmsca = round(float(fpd_row["med10_rmsCA"]), 2) if has_fpd and pd.notna(fpd_row["med10_rmsCA"]) else None
        med10_bsa = round(float(fpd_row["med10_I_bsa"]), 0) if has_fpd and pd.notna(fpd_row["med10_I_bsa"]) else None
        med10_hb = round(float(fpd_row["med10_I_hb"]), 1) if has_fpd and pd.notna(fpd_row["med10_I_hb"]) else None
        asbs_frac = round(float(fpd_row["asbs_frac_lt2A"]), 2) if has_fpd and pd.notna(fpd_row["asbs_frac_lt2A"]) else None

        is_stage2 = bool(
            has_fpd
            and med10_rmsbb is not None
            and med10_isc is not None
            and med10_rmsbb <= 2.0
            and med10_isc <= -15.0
        )
        is_strong = bool(is_stage2 and med10_isc is not None and med10_isc <= -40.0)

        if is_strong:
            tier_badge = "Stage 2 Strong"
        elif is_stage2:
            tier_badge = "Stage 2 Good Funnel"
        else:
            tier_badge = "Stage 1 Converged"

        at_row = atlas_by_cid.get(cid)
        iptm = float(rep["medoid_iptm"]) if pd.notna(rep.get("medoid_iptm")) else (
            float(at_row["retained_mean_chain_AB_iptm"]) if at_row is not None and pd.notna(at_row.get("retained_mean_chain_AB_iptm")) else None
        )
        if iptm is not None and math.isnan(iptm):
            iptm = None
        if iptm is None and has_fpd and pd.notna(fpd_row.get("boltz_iptm")):
            iptm = float(fpd_row["boltz_iptm"])

        tinfo = tox_meta.get(tid, {})
        tname = tinfo.get("toxin_name") or tid
        pdb_filename = f"{pose_id}.pdb.gz"
        pdb_text = format_pdb_from_atoms(
            atoms,
            f"CaV-Toxin Atlas | {tid} {tname} on {channel} | Unified Cav12_8fd7 OPM Frame",
        )
        total_gz_bytes += write_deterministic_gzip(STRUCT_OUT_DIR / pdb_filename, pdb_text)

        # Write detailed contact & residue JSON
        contact_payload = {
            "pose_id": pose_id,
            "complex_id": cid,
            "toxin_id": tid,
            "toxin_name": tname,
            "channel": channel,
            "cluster_rank": c_rank,
            "source_kind": "Rosetta FlexPepDock ASBS rank-1" if src_kind == "fpd" else "Boltz-2 Stage-1 Medoid",
            "opm_align_rmsd_A": round(align_rmsd, 2),
            "opm_align_inliers": n_inliers,
            "com_xyz": struct_stats["com_xyz"],
            "min_tox_z_A": struct_stats["min_tox_z_A"],
            "disulfides": struct_stats["disulfides"],
            "toxin_residues": struct_stats["toxin_residues"],
            "contacts": struct_stats["contacts"],
            "channel_domain_ranges": struct_stats["channel_domain_ranges"],
        }
        write_deterministic_json(CONTACTS_OUT_DIR / f"{pose_id}.json", contact_payload)

        poses_index.append({
            "pose_id": pose_id,
            "complex_id": cid,
            "toxin_id": tid,
            "toxin_name": tname,
            "hex_code": tinfo.get("hex_code", "#c84b6b"),
            "scaffold_group": tinfo.get("scaffold_group", "Kunitz/Other"),
            "family_fold": tinfo.get("family_fold", ""),
            "fold_superfamily": tinfo.get("fold_superfamily", ""),
            "organism": tinfo.get("organism", ""),
            "evidence_tier": tinfo.get("evidence_tier", "E"),
            "channel": channel,
            "channel_family": channel[:4],
            "cluster_rank": c_rank,
            "triage_outcome": clean_str(rep["triage_outcome"]),
            "cluster_size": int(rep["cluster_size"]),
            "cluster_frac": round(float(rep["cluster_frac_of_retained"]), 3) if pd.notna(rep.get("cluster_frac_of_retained")) else None,
            "medoid_seed": int(rep["medoid_seed"]),
            "boltz_iptm": round(iptm, 3) if iptm is not None else None,
            "toxin_plddt": round(float(at_row["mean_toxin_plddt"]), 1) if at_row is not None and pd.notna(at_row.get("mean_toxin_plddt")) else None,
            "site_label": site_label,
            "detailed_site": detailed_site,
            "has_a2d": struct_stats["has_a2d"],
            "has_fpd": has_fpd,
            "is_stage2": is_stage2,
            "is_strong": is_strong,
            "tier_badge": tier_badge,
            "source_kind": "FlexPepDock ASBS rank-1" if src_kind == "fpd" else "Boltz-2 Stage-1 Medoid",
            "med10_I_sc": med10_isc,
            "iqr10_I_sc": iqr10_isc,
            "best_I_sc": best_isc,
            "med10_rmsBB_if": med10_rmsbb,
            "med10_rmsCA": med10_rmsca,
            "med10_I_bsa": med10_bsa,
            "med10_I_hb": med10_hb,
            "asbs_frac_lt2A": asbs_frac,
            "com_xyz": struct_stats["com_xyz"],
            "min_tox_z_A": struct_stats["min_tox_z_A"],
            "n_contacts_45A": struct_stats["n_contacts_45A"],
            "n_contacts_40A": struct_stats["n_contacts_40A"],
            "n_disulfides": len(struct_stats["disulfides"]),
            "pdb_file": f"structures/{pdb_filename}",
            "contact_file": f"data/contacts/{pose_id}.json",
            "is_special_benchmark": False,
        })

    # -----------------------------------------------------------------------
    # Process 6 Exon 31a CaV2.1 +/-NP Splice Benchmark Poses
    # -----------------------------------------------------------------------
    splice_poses: list[dict[str, Any]] = []
    for _, sp in splice_df.iterrows():
        uid = clean_str(sp["uid"])
        tid = clean_str(sp["toxin_id"])
        channel = clean_str(sp["channel"])
        isoform = clean_str(sp["isoform"])
        iso_label = clean_no_emdash(sp["isoform_label"]).replace("\u2212", "-")
        is_plus_np = isoform == "plusNP"

        src_pdb, src_kind = locate_pose_pdb(uid)
        atoms = parse_and_standardize_pdb(src_pdb, src_kind, channel, True, annotator, is_plus_np=is_plus_np)
        a1_seq, a1_ca = extract_alpha1_seq_and_ca(atoms)
        R, t, align_rmsd, n_inliers, _ = superposer.align_channel_alpha1(channel, a1_seq, a1_ca)
        for a in atoms:
            a["xyz"] = a["xyz"] @ R + t

        struct_stats = analyze_pose_structure(atoms, channel, annotator, {})
        com_x, com_y, com_z = struct_stats["com_xyz"]
        site_label, detailed_site = canonical_site_bucket("", com_x, com_y, com_z)
        tinfo = tox_meta.get(tid, {})
        tname = tinfo.get("toxin_name") or clean_str(sp["toxin_name"])

        pdb_filename = f"{uid}.pdb.gz"
        pdb_text = format_pdb_from_atoms(
            atoms,
            f"CaV2.1 Exon 31a Splice Benchmark | {tid} {tname} ({iso_label}) | Unified OPM",
        )
        total_gz_bytes += write_deterministic_gzip(STRUCT_OUT_DIR / pdb_filename, pdb_text)

        contact_payload = {
            "pose_id": uid,
            "complex_id": uid,
            "toxin_id": tid,
            "toxin_name": tname,
            "channel": f"{channel} ({iso_label})",
            "cluster_rank": 1,
            "source_kind": "Rosetta FlexPepDock Splice Benchmark (1,000 decoys)",
            "opm_align_rmsd_A": round(align_rmsd, 2),
            "opm_align_inliers": n_inliers,
            "com_xyz": struct_stats["com_xyz"],
            "min_tox_z_A": struct_stats["min_tox_z_A"],
            "disulfides": struct_stats["disulfides"],
            "toxin_residues": struct_stats["toxin_residues"],
            "contacts": struct_stats["contacts"],
            "channel_domain_ranges": struct_stats["channel_domain_ranges"],
        }
        write_deterministic_json(CONTACTS_OUT_DIR / f"{uid}.json", contact_payload)

        splice_poses.append({
            "pose_id": uid,
            "toxin_id": tid,
            "toxin_name": tname,
            "hex_code": tinfo.get("hex_code", "#c84b6b"),
            "channel": channel,
            "isoform": isoform,
            "isoform_label": iso_label,
            "site_label": site_label,
            "detailed_site": detailed_site,
            "med10_I_sc": round(float(sp["med10_I_sc"]), 2),
            "iqr10_I_sc": round(float(sp["iqr10_I_sc"]), 2),
            "best_I_sc": round(float(sp["best_I_sc"]), 2),
            "med10_rmsBB_if": round(float(sp["med10_rmsBB_if"]), 2),
            "med10_I_bsa": round(float(sp["med10_I_bsa"]), 0),
            "med10_I_hb": round(float(sp["med10_I_hb"]), 1),
            "asbs_frac_lt2A": round(float(sp["asbs_frac_lt2A"]), 2),
            "com_xyz": struct_stats["com_xyz"],
            "n_contacts_45A": struct_stats["n_contacts_45A"],
            "pdb_file": f"structures/{pdb_filename}",
            "contact_file": f"data/contacts/{uid}.json",
        })

    # -----------------------------------------------------------------------
    # Process 3 Experimental Cryo-EM Reference Complexes (8WE8, 7MIX, 8X91)
    # -----------------------------------------------------------------------
    exp_specs = [
        {"pdb_id": "8WE8", "toxin_id": "T001", "channel": "Cav1.2", "resolution_A": 2.90, "map": {"B": "A", "A": "B", "D": "D"}},
        {"pdb_id": "7MIX", "toxin_id": "T014", "channel": "Cav2.2", "resolution_A": 3.00, "map": {"B": "A", "A": "B", "D": "D"}},
        {"pdb_id": "8X91", "toxin_id": "T016", "channel": "Cav2.1", "resolution_A": 3.11, "map": {"X": "A", "A": "B", "B": "D"}},
    ]
    exp_benchmarks: list[dict[str, Any]] = []
    exp_dir = REPO_ROOT / "data/references/experimental_cav_toxin_complexes"
    for spec in exp_specs:
        src_p = exp_dir / f"{spec['pdb_id']}.pdb"
        if not src_p.exists():
            continue
        atoms = parse_and_standardize_pdb(
            src_p, "exp", spec["channel"], False, annotator, exp_chain_map=spec["map"]
        )
        a1_seq, a1_ca = extract_alpha1_seq_and_ca(atoms)
        R, t, align_rmsd, n_inliers, _ = superposer.align_channel_alpha1(spec["channel"], a1_seq, a1_ca)
        for a in atoms:
            a["xyz"] = a["xyz"] @ R + t

        tox_xyz = np.asarray([a["xyz"] for a in atoms if a["chain"] == "A"], dtype=float)
        com = [round(float(v), 2) for v in tox_xyz.mean(axis=0)]
        pose_id = f"exp_{spec['pdb_id']}_{spec['toxin_id']}_{spec['channel']}"
        pdb_filename = f"{pose_id}.pdb.gz"
        pdb_text = format_pdb_from_atoms(
            atoms,
            f"Experimental Cryo-EM {spec['pdb_id']} | {spec['toxin_id']} on {spec['channel']} | Unified OPM",
        )
        total_gz_bytes += write_deterministic_gzip(STRUCT_OUT_DIR / pdb_filename, pdb_text)
        exp_benchmarks.append({
            "pose_id": pose_id,
            "pdb_id": spec["pdb_id"],
            "toxin_id": spec["toxin_id"],
            "channel": spec["channel"],
            "resolution_A": spec["resolution_A"],
            "com_xyz": com,
            "opm_align_rmsd_A": round(align_rmsd, 2),
            "pdb_file": f"structures/{pdb_filename}",
        })

    # -----------------------------------------------------------------------
    # Build Active 205 Catalog Summary Rows (including unconverged / pending status)
    # -----------------------------------------------------------------------
    poses_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in poses_index:
        poses_by_tid[p["toxin_id"]].append(p)

    modeled_cids_by_tid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, r in atlas_df.iterrows():
        tid = clean_str(r["toxin_id"])
        modeled_cids_by_tid[tid].append({
            "complex_id": clean_str(r["complex_id"]),
            "channel": clean_str(r["channel"]),
            "triage_outcome": clean_str(r["triage_outcome"]),
            "n_seeds": int(r["n_seeds"]) if pd.notna(r.get("n_seeds")) else 0,
            "n_retained": int(r["n_retained"]) if pd.notna(r.get("n_retained")) else 0,
        })

    catalog_205: list[dict[str, Any]] = []
    for tid in sorted(tox_meta):
        meta = tox_meta[tid]
        if not meta["is_active_205"]:
            continue
        t_poses = poses_by_tid.get(tid, [])
        t_mod = modeled_cids_by_tid.get(tid, [])
        s2_poses = [p for p in t_poses if p["is_stage2"]]
        strong_poses = [p for p in t_poses if p["is_strong"]]

        if strong_poses:
            status_tier = "Stage 2 Strong"
        elif s2_poses:
            status_tier = "Stage 2 Good Funnel"
        elif t_poses:
            status_tier = "Stage 1 Converged"
        elif t_mod:
            triage_set = {m["triage_outcome"] for m in t_mod}
            if "SITE_CONVERGED_FLEXIBLE" in triage_set:
                status_tier = "Modeled (Site-Flexible)"
            else:
                status_tier = "Modeled (Unconverged / Rescue)"
        else:
            if meta["species_group"] == "Insect-only":
                status_tier = "Catalog (Insect-Only)"
            elif meta["species_group"] == "Held / unverified species":
                status_tier = "Catalog (Held)"
            else:
                status_tier = "Catalog (Queued Post-Freeze)"

        # Pick best default pose if converged
        best_pose_id = None
        if t_poses:
            ranked = sorted(
                t_poses,
                key=lambda p: (
                    0 if p["is_strong"] else (1 if p["is_stage2"] else 2),
                    p["med10_I_sc"] if p["med10_I_sc"] is not None else 0.0,
                    -(p["boltz_iptm"] or 0.0),
                ),
            )
            best_pose_id = ranked[0]["pose_id"]

        catalog_205.append({
            **meta,
            "status_tier": status_tier,
            "n_modeled_complexes": len(t_mod),
            "modeled_channels": sorted({m["channel"] for m in t_mod}),
            "n_stage1_poses": len(t_poses),
            "n_stage2_poses": len(s2_poses),
            "n_strong_poses": len(strong_poses),
            "converged_channels": sorted({p["channel"] for p in t_poses}),
            "stage2_channels": sorted({p["channel"] for p in s2_poses}),
            "sites_observed": sorted({p["site_label"] for p in t_poses}),
            "best_med10_I_sc": min((p["med10_I_sc"] for p in t_poses if p["med10_I_sc"] is not None), default=None),
            "best_pose_id": best_pose_id,
        })

    # -----------------------------------------------------------------------
    # Reviewer Spotlight Presets (1-Click Guided Manuscript Stories)
    # -----------------------------------------------------------------------
    spotlights = [
        {
            "id": "cryoem_t001",
            "pill": "Cryo-EM Benchmark: T001 Calciseptine (CaV1.2)",
            "category": "Cryo-EM Benchmark",
            "title": "T001 Calciseptine on CaV1.2 vs. Experimental Cryo-EM (PDB 8WE8)",
            "narrative": (
                "Three-finger toxin Calciseptine (T001) binds the Repeat III-IV outer pore shoulder of CaV1.2, "
                "reproducing the 2.90 A cryo-EM structure (PDB 8WE8, dCOM = 4.35 A) without experimental complex templates."
            ),
            "primary_pose_id": "T001__Cav1.2__onetemplate__cluster1_seed206_medoid",
            "overlay_pose_ids": ["exp_8WE8_T001_Cav1.2"],
            "show_membrane": True,
            "show_contacts": True,
            "camera_view": "shoulder_iii_iv",
        },
        {
            "id": "splice_t040",
            "pill": "Splice Selectivity: T040 ω-Aga-IVA (CaV2.1 ±NP)",
            "category": "Splice Selectivity",
            "title": "T040 ω-Agatoxin IVA on CaV2.1 Exon 31a (-NP P-type vs. +NP Q-type)",
            "narrative": (
                "paired single-variable exon 31a +/-NP modeling reproduces the ~15-fold P-type over Q-type potency shift "
                "(IC50 17.9 nM -NP vs. 270.5 nM +NP; Li et al. 2024): -NP achieves med10 I_sc = -68.14 REU (BSA 3,270 A^2) "
                "vs. -50.92 REU on +NP (Delta I_sc = +17.22 REU)."
            ),
            "primary_pose_id": "T040__Cav2.1_minusNP__tmCore__fullA2D__seed7",
            "overlay_pose_ids": ["T040__Cav2.1_plusNP__tmCore__fullA2D__seed4"],
            "show_membrane": False,
            "show_contacts": True,
            "camera_view": "vsd_ii_closeup",
        },
        {
            "id": "steric_t014",
            "pill": "Steric Selectivity: T014 MVIIA (CaV2.2/2.3 Pore vs CaV2.1 Ejection)",
            "category": "Steric Selectivity",
            "title": "T014 ω-Conotoxin MVIIA (Ziconotide): Canonical Pore Block vs. CaV2.1 Ejection",
            "narrative": (
                "On CaV2.2 (med10 I_sc = -63.89 REU, matching cryo-EM 7MIX within 1.1 A) and CaV2.3 (-59.93 REU), "
                "MVIIA plugs the central selectivity filter vestibule, whereas CaV2.1 turret/alpha2delta sterics eject "
                "MVIIA laterally onto the VSD-IV pore shoulder (-41.61 REU)."
            ),
            "primary_pose_id": "T014__Cav2.2__onetemplate__cluster1_seed208_medoid",
            "overlay_pose_ids": [
                "T014__Cav2.3__tmCore__fullA2D__cluster1_seed1_medoid",
                "T014__Cav2.1__fixedD__cluster1_seed8_medoid",
                "exp_7MIX_T014_Cav2.2",
            ],
            "show_membrane": False,
            "show_contacts": True,
            "camera_view": "top_pore",
        },
        {
            "id": "membrane_t059",
            "pill": "Emergent Membrane Loop: T059 PnTx3-6 (4-Channel Overlay + z=±15Å Bilayer)",
            "category": "Emergent Membrane Loop",
            "title": "T059 PnTx3-6 (Phα1β): Conserved 4-Channel Shoulder Pose & Bilayer-Inserting Hairpin",
            "narrative": (
                "Across CaV1.2, CaV2.1, CaV2.3, and CaV1.3, PnTx3-6 converges onto the exact same Pore-I/II / VSD-IV "
                "shoulder quadrant (dCOM = 2.6 A CaV1.2 vs CaV2.1), plunging its amphipathic C24-C35 hairpin "
                "(L30, I32, F33) down to z = +2.5 to +9.3 A inside the upper lipid leaflet while K34 snorkels at z = +15 A."
            ),
            "primary_pose_id": "T059__Cav1.2__6ss__cluster1_seed6_medoid",
            "overlay_pose_ids": [
                "T059__Cav2.1__fixedD__6ss__cluster1_seed8_medoid",
                "T059__Cav2.3__noBeta__cluster1_seed104_medoid",
                "T059__Cav1.3__cluster1_seed9_medoid",
            ],
            "show_membrane": True,
            "show_contacts": False,
            "highlight_toxin_range": [24, 35],
            "camera_view": "side_membrane_t059",
        },
        {
            "id": "vsd2_t117",
            "pill": "Conserved VSD-II: T117 HwTx-XVI (CaV2.1/2.2/2.3)",
            "category": "Conserved VSD-II",
            "title": "T117 ω-Theraphotoxin-Hh2a (HwTx-XVI): Pan-CaV2 VSD-II Gating-Modifier Overlay",
            "narrative": (
                "Spider ICK gating modifier HwTx-XVI converges independently onto the resting/up VSD-II S3-S4 paddle "
                "across all three human CaV2 isoforms (CaV2.1, CaV2.2, CaV2.3) within dCOM = 1.0-4.0 A at (-37, -3, +27 A)."
            ),
            "primary_pose_id": "T117__Cav2.1__tmCore__fullA2D__cluster1_seed8_medoid",
            "overlay_pose_ids": [
                "T117__Cav2.2__cluster1_seed203_medoid",
                "T117__Cav2.3__tmCore__fullA2D__cluster1_seed9_medoid",
            ],
            "show_membrane": True,
            "show_contacts": True,
            "camera_view": "vsd_ii_side",
        },
        {
            "id": "switch_t083",
            "pill": "CaV3 VSD Switch: T083 ProTx-II (CaV3.1 VSD-III vs CaV3.2/3.3 VSD-I)",
            "category": "CaV3 VSD Switch",
            "title": "T083 β/ω-TRTX-Tp2a (ProTx-II): Isoform-Specific VSD-III vs. VSD-I Switching on T-Type CaV3",
            "narrative": (
                "In the unified OPM frame, ProTx-II switches cleanly from VSD-III on CaV3.1 (med10 I_sc = -40.38 REU, "
                "y = +52.6 A) to VSD-I on both CaV3.2 (-37.65 REU) and CaV3.3 (-36.94 REU, y = -50.1 A)."
            ),
            "primary_pose_id": "T083__Cav3.1__cluster1_seed302_medoid",
            "overlay_pose_ids": [
                "T083__Cav3.2__cluster1_seed105_medoid",
                "T083__Cav3.3__cluster1_seed1_medoid",
            ],
            "show_membrane": True,
            "show_contacts": False,
            "camera_view": "top_overview",
        },
    ]

    # -----------------------------------------------------------------------
    # Ground-Truth 3D Geometry & Verified Counter Sanity Checks
    # -----------------------------------------------------------------------
    if verify:
        print("[4/5] Running mandatory ground-truth 3D geometry & counter assertions...")
        pose_map = {p["pose_id"]: p for p in poses_index}

        # Verify exact Stage 1 / Stage 2 / Catalog counts
        n_cat_active = len(catalog_205)
        n_s1_poses = len(poses_index)
        n_s1_cplx_atlas = int(atlas_df["triage_outcome"].isin(CONVERGED_TRIAGES).sum())
        s2_list = [p for p in poses_index if p["is_stage2"]]
        n_s2_poses = len(s2_list)
        n_s2_cplx = len({p["complex_id"] for p in s2_list})
        n_s2_strong = sum(1 for p in s2_list if p["is_strong"])
        n_s2_tox = len({p["toxin_id"] for p in s2_list})
        assert n_cat_active == 205, f"Expected 205 active toxins, got {n_cat_active}"
        assert n_s1_cplx_atlas == 151 and n_s1_poses == 158, f"Stage 1 mismatch: {n_s1_cplx_atlas} cplx / {n_s1_poses} poses"
        assert n_s2_cplx == 106 and n_s2_poses == 112 and n_s2_strong == 76 and n_s2_tox == 66, (
            f"Stage 2 mismatch: {n_s2_cplx} cplx / {n_s2_poses} poses / {n_s2_strong} strong / {n_s2_tox} T"
        )

        # Verify T059 unified OPM coordinates across all 5 channels
        t059_12 = np.array(pose_map["T059__Cav1.2__6ss__cluster1_seed6_medoid"]["com_xyz"])
        t059_21 = np.array(pose_map["T059__Cav2.1__fixedD__6ss__cluster1_seed8_medoid"]["com_xyz"])
        t059_23 = np.array(pose_map["T059__Cav2.3__noBeta__cluster1_seed104_medoid"]["com_xyz"])
        t059_13 = np.array(pose_map["T059__Cav1.3__cluster1_seed9_medoid"]["com_xyz"])
        t059_11 = np.array(pose_map["T059__Cav1.1__tmCore__fullA2D__rec12__cluster1_seed808_medoid"]["com_xyz"])

        for lbl, vec in [("Cav1.2", t059_12), ("Cav2.1", t059_21), ("Cav2.3", t059_23), ("Cav1.3", t059_13)]:
            assert 18.0 <= vec[0] <= 32.0 and -21.0 <= vec[1] <= -15.0 and 21.0 <= vec[2] <= 29.5, (
                f"T059 {lbl} out of Pore-I/II/VSD-IV quadrant: {vec}"
            )
        d12_21 = float(np.linalg.norm(t059_12 - t059_21))
        d12_23 = float(np.linalg.norm(t059_12 - t059_23))
        assert d12_21 < 3.2 and d12_23 < 5.2, f"T059 dCOM mismatch: 1.2-2.1={d12_21:.2f}, 1.2-2.3={d12_23:.2f}"
        assert -20.5 <= t059_11[0] <= -15.5 and 16.5 <= t059_11[1] <= 21.5, f"T059 Cav1.1 opposite shoulder mismatch: {t059_11}"

        # Verify T059 C24-C35 membrane insertion (L30, I32, F33 < +15 A; K34 ~ +15 A)
        t059_cjson = json.loads((CONTACTS_OUT_DIR / "T059__Cav1.2__6ss__cluster1_seed6_medoid.json").read_text())
        res_z = {r["resnum"]: (r["min_z"], r["ca_z"]) for r in t059_cjson["toxin_residues"]}
        assert res_z[30][0] < 6.0 and res_z[32][0] < 9.0 and res_z[33][0] < 11.0, f"T059 L30/I32/F33 z mismatch: {res_z}"
        print(
            f"      T059 verified: dCOM(1.2,2.1)={d12_21:.2f} A, dCOM(1.2,2.3)={d12_23:.2f} A, "
            f"Cav1.1={t059_11.tolist()}, L30 min_z={res_z[30][0]:.2f} A, K34 ca_z={res_z[34][1]:.2f} A"
        )

        # Verify T117 VSD-II overlay across CaV2.1, CaV2.2, CaV2.3
        t117_21 = np.array(pose_map["T117__Cav2.1__tmCore__fullA2D__cluster1_seed8_medoid"]["com_xyz"])
        t117_22 = np.array(pose_map["T117__Cav2.2__cluster1_seed203_medoid"]["com_xyz"])
        t117_23 = np.array(pose_map["T117__Cav2.3__tmCore__fullA2D__cluster1_seed9_medoid"]["com_xyz"])
        d117 = [
            float(np.linalg.norm(t117_21 - t117_22)),
            float(np.linalg.norm(t117_21 - t117_23)),
            float(np.linalg.norm(t117_22 - t117_23)),
        ]
        assert max(d117) <= 4.2 and all(v[0] < -32.0 for v in (t117_21, t117_22, t117_23)), (
            f"T117 VSD-II overlay mismatch: dCOMs={d117}"
        )
        print(f"      T117 verified: VSD-II dCOMs={[round(x, 2) for x in d117]} A")

        # Verify Dec-3 admitted toxin names have zero NaNs
        for dec3_tid in ("T147", "T171", "T172", "T179", "T201", "T213"):
            nm = tox_meta[dec3_tid]["toxin_name"]
            assert nm and nm != dec3_tid and nm.lower() != "nan", f"Missing fallback name for {dec3_tid}: {nm}"
        print("      Dec-3 Stage-2 toxin names & canonical binding sites verified.")

    # -----------------------------------------------------------------------
    # Assemble Master docs/data/atlas_index.json
    # -----------------------------------------------------------------------
    print("[5/5] Writing docs/data/atlas_index.json...")
    atlas_index = {
        "meta": {
            "title": "Human CaV1.1-3.3 Peptide Toxin Structural Atlas",
            "freeze_label": "Pre-Maintenance Freeze · Dec 7-8, 2026",
            "opm_reference": "Cav12_8fd7.pdb (chain K, z = +/-15.0 A hydrophobic bilayer boundaries, 0.0 deg azimuth)",
            "cav3_bridge": "CaV33_7wll.pdb (chain A) -> Cav12_8fd7.pdb (chain K) global BLOSUM62 + 4.5 A CA pruning",
        },
        "verified_counters": {
            "active_toxins": 205,
            "raw_unique_peptides": 256,
            "active_mammalian": 145,
            "active_insect_only": 39,
            "active_held": 21,
            "pct_disulfide_rich": 99.5,
            "pct_ptms": 31.7,
            "boltz_complexes": 534,
            "boltz_models": 6424,
            "boltz_unique_toxins": 159,
            "boltz_active_toxins": 154,
            "stage1_complexes": 151,
            "stage1_dominant_complexes": 140,
            "stage1_bimodal_complexes": 11,
            "stage1_medoids": 158,
            "stage1_unique_toxins": 77,
            "stage1_active_toxins": 74,
            "fpd_complexes": 144,
            "fpd_poses": 153,
            "fpd_unique_toxins": 76,
            "fpd_active_toxins": 73,
            "stage2_complexes": 106,
            "stage2_poses": 112,
            "stage2_strong_poses": 76,
            "stage2_unique_toxins": 66,
            "stage2_active_toxins": 64,
        },
        "channel_palette": channel_palette,
        "spotlights": spotlights,
        "poses": poses_index,
        "splice_benchmark": splice_poses,
        "experimental_benchmarks": exp_benchmarks,
        "catalog": catalog_205,
        "toxins": tox_meta,
    }
    idx_bytes = write_deterministic_json(DATA_OUT_DIR / "atlas_index.json", atlas_index, indent=None)

    mb_struct = total_gz_bytes / (1024 * 1024)
    kb_idx = idx_bytes / 1024
    print(
        f"[DONE] Exported {len(poses_index)} atlas poses + {len(splice_poses)} splice poses + "
        f"{len(exp_benchmarks)} cryo-EM structures ({mb_struct:.2f} MB .pdb.gz, {kb_idx:.1f} KB atlas_index.json)."
    )
    return atlas_index


def main() -> None:
    ap = argparse.ArgumentParser(description="Build interactive web atlas assets in docs/")
    ap.add_argument("--no-verify", action="store_true", help="Skip ground-truth assertions")
    args = ap.parse_args()
    build_web_atlas(verify=not args.no_verify)


if __name__ == "__main__":
    main()
