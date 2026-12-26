#!/usr/bin/env python3
"""Shared v5 I/O, PDB parsing, multi-chain entity grouping, OPM reference lookup,
and 2026-11-24 master DB joins for both Hive compute nodes and local Mac plotting.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from classification_helpers import classify_location_class, normalize_mechanism_class


REPO_ROOT = Path(__file__).resolve().parents[2]

# Standard 3-letter -> 1-letter map (including modified residues used in Boltz2 v5)
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HYP": "P", "CGU": "E", "DTR": "W", "MSE": "M", "UNK": "X",
}

OPM_MAP = {
    "Cav1.1": {"file": "Cav11_8e57.pdb", "chain": "A", "relative_to": "Cav1.1", "status": "direct OPM"},
    "Cav1.2": {"file": "Cav12_8fd7.pdb", "chain": "K", "relative_to": "Cav1.2", "status": "direct OPM"},
    "Cav1.3": {"file": "CaV13_7uhg.pdb", "chain": "A", "relative_to": "Cav1.3", "status": "direct OPM"},
    "Cav1.4": {"file": "Cav12_8fd7.pdb", "chain": "K", "relative_to": "Cav1.2", "status": "closest OPM relative"},
    "Cav2.1": {"file": "CaV21_7mix.pdb", "chain": "A", "relative_to": "Cav2.1", "status": "direct OPM"},
    "Cav2.2": {"file": "CaV21_7mix.pdb", "chain": "A", "relative_to": "Cav2.1", "status": "closest OPM relative"},
    "Cav2.3": {"file": "CaV23_7xlq.pdb", "chain": "A", "relative_to": "Cav2.3", "status": "direct OPM"},
    "Cav3.1": {"file": "CaV33_7wll.pdb", "chain": "A", "relative_to": "Cav3.3", "status": "closest OPM relative"},
    "Cav3.2": {"file": "CaV33_7wll.pdb", "chain": "A", "relative_to": "Cav3.3", "status": "closest OPM relative"},
    "Cav3.3": {"file": "CaV33_7wll.pdb", "chain": "A", "relative_to": "Cav3.3", "status": "direct OPM"},
}

LEGACY_FOLDER_TID = {
    "37_bp1a": "T082",
    "03_calciseptine": "T001",
    "13_omega_conotoxin_cvid": "T022",
    "15_omega_conotoxin_mviid": "T017",
}


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (REPO_ROOT / "config" / "analysis_config.json")
    return json.loads(path.read_text())


def parse_complex_id(folder_name: str) -> tuple[str, str]:
    """Extract canonical (toxin_id, channel) from v5 folder name e.g. T001__Cav1.2 or T001__Cav1.2__onetemplate."""
    m_ch = re.search(r"__(cav[123]\.\d+)(?:__|$)", folder_name, flags=re.I)
    channel = ("Cav" + m_ch.group(1)[3:]) if m_ch else "Unknown"
    m_tid = re.match(r"^(T\d{3})(?:_|$)", folder_name)
    if m_tid:
        return m_tid.group(1), channel
    low = folder_name.lower()
    for prefix, tid in LEGACY_FOLDER_TID.items():
        if low.startswith(prefix):
            return tid, channel
    return folder_name.split("__")[0], channel


def parse_yaml_entities(yaml_path: Path | None) -> dict[str, Any]:
    """Extract toxin/channel chain roles, exact Boltz2 entity order, and explicit toxin disulfides from a v5 YAML."""
    info = {
        "toxin_protein_chains": ["A"],
        "toxin_ligand_chains": [],
        "channel_chain": "B",
        "alpha2delta_chain": None,
        "glycan_chains": [],
        "chain_order": [],
        "explicit_toxin_ss": [],
    }
    if yaml_path is None or not yaml_path.exists():
        return info
    doc = yaml.safe_load(yaml_path.text() if hasattr(yaml_path, "text") else yaml_path.read_text()) or {}
    tox_prots, tox_ligs, glycans, chain_order = [], [], [], []
    a2d = None
    for item in doc.get("sequences", []) or []:
        if "protein" in item:
            raw_id = item["protein"]["id"]
            cids = [str(x) for x in raw_id] if isinstance(raw_id, list) else [str(raw_id)]
            for cid in cids:
                chain_order.append(cid)
                if cid == "B":
                    continue
                elif cid == "D":
                    a2d = "D"
                else:
                    tox_prots.append(cid)
        elif "ligand" in item:
            raw_id = item["ligand"]["id"]
            cids = [str(x) for x in raw_id] if isinstance(raw_id, list) else [str(raw_id)]
            ccd = str(item["ligand"].get("ccd", "")).upper()
            for cid in cids:
                chain_order.append(cid)
                if ccd == "NAG" or cid.startswith("G"):
                    glycans.append(cid)
                else:
                    tox_ligs.append(cid)
        else:
            for k in ("dna", "rna"):
                if k in item:
                    raw_id = item[k]["id"]
                    cids = [str(x) for x in raw_id] if isinstance(raw_id, list) else [str(raw_id)]
                    chain_order.extend(cids)
    if tox_prots:
        info["toxin_protein_chains"] = tox_prots
    info["toxin_ligand_chains"] = tox_ligs
    info["alpha2delta_chain"] = a2d
    info["glycan_chains"] = glycans
    info["chain_order"] = chain_order

    tox_set = set(info["toxin_protein_chains"])
    ss = []
    for c in doc.get("constraints", []) or []:
        if "bond" in c:
            a1 = c["bond"]["atom1"]
            a2 = c["bond"]["atom2"]
            if a1[2] == "SG" and a2[2] == "SG" and (a1[0] in tox_set or a2[0] in tox_set):
                ss.append((str(a1[0]), int(a1[1]), str(a2[0]), int(a2[1])))
    info["explicit_toxin_ss"] = ss
    return info


def discover_v5_complexes(predictions_root: Path, filter_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Discover all v5 complex folders and their sorted seed_0..N PDB + confidence JSON paths.

    Supports both:
      - Consolidated layout: <root>/<CID>/seed_<N>/boltz_results_*/predictions/*/*_model_0.pdb
      - Flat legacy layout : <root>/<CID>/*_model_<N>.pdb
    """
    complexes = []
    for folder in sorted(predictions_root.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        if folder.name in ("logs", "scripts", "inputs", "templates", "archive"):
            continue
        cid = folder.name
        if filter_ids and cid not in filter_ids:
            continue
        tid, channel = parse_complex_id(cid)
        if channel == "Unknown":
            continue

        # Locate YAML inside input/ (consolidated) or ../inputs/<cid>/ (batch dir)
        yaml_hits = list((folder / "input").glob("*.yaml")) if (folder / "input").exists() else []
        if not yaml_hits and (predictions_root.parent / "inputs" / cid).exists():
            yaml_hits = list((predictions_root.parent / "inputs" / cid).glob("*.yaml"))
        yaml_path = yaml_hits[0] if yaml_hits else None

        # Discover seeds (seed_0, seed_1, ..., seed_24, ...)
        seed_models: list[dict[str, Any]] = []
        seed_dirs = sorted(
            [d for d in folder.iterdir() if d.is_dir() and re.match(r"^seed_(\d+)$", d.name)],
            key=lambda d: int(d.name.split("_")[1]),
        )
        if seed_dirs:
            for sd in seed_dirs:
                s_num = int(sd.name.split("_")[1])
                pdbs = sorted(sd.glob("boltz_results_*/predictions/*/*_model_0.pdb"))
                if not pdbs:
                    pdbs = sorted(sd.glob("boltz_results_*/predictions/*/*.pdb"))
                if not pdbs:
                    pdbs = sorted(sd.glob("predictions/*/*_model_0.pdb")) or sorted(sd.glob("predictions/*/*.pdb"))
                if not pdbs:
                    pdbs = sorted(sd.glob("*.pdb"))
                if not pdbs:
                    continue
                pdb = pdbs[0]
                conf = pdb.parent / f"confidence_{pdb.stem}.json"
                if not conf.exists():
                    cands = sorted(pdb.parent.glob("confidence_*_model_0.json"))
                    conf = cands[0] if cands else None
                seed_models.append({"seed": s_num, "pdb": pdb, "confidence_json": conf})
        else:
            # Fallback flat layout
            for pdb in sorted(folder.glob("*_model_*.pdb")):
                m = re.search(r"_model_(\d+)\.pdb$", pdb.name)
                s_num = int(m.group(1)) if m else len(seed_models)
                conf = pdb.parent / f"confidence_{pdb.stem}.json"
                seed_models.append({"seed": s_num, "pdb": pdb, "confidence_json": conf if conf.exists() else None})

        if not seed_models:
            continue
        seed_models.sort(key=lambda x: x["seed"])
        complexes.append({
            "complex_id": cid,
            "toxin_id": tid,
            "channel": channel,
            "folder": folder,
            "yaml_path": yaml_path,
            "entities": parse_yaml_entities(yaml_path),
            "models": seed_models,
        })
    return complexes


def parse_pdb_fast(path: Path) -> dict[str, Any]:
    """Fast line-slicing PDB parser returning per-chain CA maps, heavy-atom coords,
    Cys SG positions, and per-residue pLDDTs.
    """
    ca_coords: dict[str, dict[int, np.ndarray]] = {}
    ca_resname: dict[str, dict[int, str]] = {}
    ca_plddt: dict[str, dict[int, float]] = {}
    heavy_coords: dict[str, list[np.ndarray]] = {}
    heavy_resnums: dict[str, list[int]] = {}
    heavy_atoms: dict[str, list[str]] = {}
    cys_sg: dict[tuple[str, int], np.ndarray] = {}

    for line in path.read_text().splitlines():
        rec = line[:6]
        if rec != "ATOM  " and rec != "HETATM":
            continue
        aname = line[12:16].strip()
        elem = line[76:78].strip() if len(line) >= 78 else ""
        if elem == "H" or (not elem and aname.startswith("H")):
            continue
        rname = line[17:20].strip()
        ch = line[21].strip()
        if not ch:
            continue
        try:
            rnum = int(line[22:26])
            xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
            bfac = float(line[60:66])
        except ValueError:
            continue

        heavy_coords.setdefault(ch, []).append(xyz)
        heavy_resnums.setdefault(ch, []).append(rnum)
        heavy_atoms.setdefault(ch, []).append(f"{rname}{rnum}:{aname}")

        if aname == "CA" and rnum not in ca_coords.get(ch, {}):
            ca_coords.setdefault(ch, {})[rnum] = xyz
            ca_resname.setdefault(ch, {})[rnum] = rname
            ca_plddt.setdefault(ch, {})[rnum] = bfac
        if rname == "CYS" and aname == "SG":
            cys_sg[(ch, rnum)] = xyz

    # Normalize pLDDT to 0-100 if Boltz wrote 0-1
    all_bf = [v for d in ca_plddt.values() for v in d.values()]
    scale = 100.0 if (all_bf and max(all_bf) <= 1.05) else 1.0
    if scale != 1.0:
        for ch in ca_plddt:
            for r in ca_plddt[ch]:
                ca_plddt[ch][r] *= scale

    heavy_np = {ch: np.asarray(v, dtype=float) for ch, v in heavy_coords.items()}
    return {
        "ca_coords": ca_coords,
        "ca_resname": ca_resname,
        "ca_plddt": ca_plddt,
        "heavy_coords": heavy_np,
        "heavy_resnums": heavy_resnums,
        "heavy_atoms": heavy_atoms,
        "cys_sg": cys_sg,
        "chain_order": list(heavy_coords.keys()),
    }


def read_confidence_json(
    path: Path | None,
    chain_order: list[str] | None = None,
    tox_prots: list[str] | None = None,
) -> dict[str, float]:
    out = {
        "confidence_score": np.nan,
        "ptm": np.nan,
        "iptm": np.nan,
        "protein_iptm": np.nan,
        "complex_plddt": np.nan,
        "complex_iplddt": np.nan,
        "complex_ipde": np.nan,
        "chain_AB_iptm": np.nan,
        "chain_A_to_B_iptm": np.nan,
        "chain_B_to_A_iptm": np.nan,
        "chain_AD_iptm": np.nan,
        "chain_BD_iptm": np.nan,
    }
    if path is None or not path.exists():
        return out
    try:
        data = json.loads(path.read_text())
        for k in ("confidence_score", "ptm", "iptm", "protein_iptm", "complex_plddt", "complex_iplddt", "complex_ipde"):
            if k in data and data[k] is not None:
                out[k] = float(data[k])

        pair_m = data.get("pair_chains_iptm")
        chains_ptm = data.get("chains_ptm") or {}
        if isinstance(pair_m, dict) and pair_m:
            # Resolve chain ID -> Boltz2 integer index string ("0", "1", ...)
            order = list(chain_order or [])
            n_json = len(chains_ptm) if chains_ptm else len(pair_m)
            # Legacy fallback when YAML is missing and PDB truncated 2-letter ligand AM into A:
            # Boltz2 sets chains_ptm["1"] == 0.0 for single-heavy-atom NH2 cap placed right after chain A.
            if order and len(order) < n_json and "B" in order:
                b_pos = order.index("B")
                if str(b_pos) in chains_ptm and float(chains_ptm[str(b_pos)]) == 0.0:
                    order = order[:b_pos] + ["AM"] + order[b_pos:]
            ch_to_idx = {ch: str(i) for i, ch in enumerate(order)}
            t_chains = list(tox_prots or ["A"])
            b_idx = ch_to_idx.get("B")
            d_idx = ch_to_idx.get("D")

            def _pair(i1: str | None, i2: str | None) -> float:
                if i1 is None or i2 is None:
                    return np.nan
                v = pair_m.get(i1, {}).get(i2)
                return float(v) if v is not None else np.nan

            ab_fwd, ab_rev, ad_vals = [], [], []
            for tc in t_chains:
                t_idx = ch_to_idx.get(tc)
                if t_idx is not None and b_idx is not None:
                    v1 = _pair(t_idx, b_idx)
                    v2 = _pair(b_idx, t_idx)
                    if np.isfinite(v1):
                        ab_fwd.append(v1)
                    if np.isfinite(v2):
                        ab_rev.append(v2)
                if t_idx is not None and d_idx is not None:
                    v1 = _pair(t_idx, d_idx)
                    v2 = _pair(d_idx, t_idx)
                    if np.isfinite(v1) and np.isfinite(v2):
                        ad_vals.append(0.5 * (v1 + v2))
            if ab_fwd:
                out["chain_A_to_B_iptm"] = float(np.mean(ab_fwd))
            if ab_rev:
                out["chain_B_to_A_iptm"] = float(np.mean(ab_rev))
            if ab_fwd and ab_rev:
                out["chain_AB_iptm"] = float(0.5 * (out["chain_A_to_B_iptm"] + out["chain_B_to_A_iptm"]))
            if ad_vals:
                out["chain_AD_iptm"] = float(np.mean(ad_vals))
            if b_idx is not None and d_idx is not None:
                v1, v2 = _pair(b_idx, d_idx), _pair(d_idx, b_idx)
                if np.isfinite(v1) and np.isfinite(v2):
                    out["chain_BD_iptm"] = float(0.5 * (v1 + v2))
    except Exception:
        pass
    return out


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (R, t, rmsd) such that aligned = mobile @ R + t minimizes RMSD to target."""
    mc = mobile.mean(axis=0)
    tc = target.mean(axis=0)
    P = mobile - mc
    Q = target - tc
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    t = tc - mc @ R
    aligned = mobile @ R + t
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return R, t, rmsd


def load_master_lookup(repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load unified 2026-11-24 master metadata + preserved magma hex colors keyed by toxin_id."""
    root = repo_root or REPO_ROOT
    master = root / "data" / "master"
    pal = pd.read_csv(master / "unique_toxin_palette.csv")
    peps = pd.read_csv(master / "Toxin_unique.csv")
    crisps = pd.read_csv(master / "CaV_active_venom_proteins_CRISP_CAP.csv")

    lookup: dict[str, dict[str, Any]] = {}
    for _, r in pal.iterrows():
        tid = str(r["toxin_id"]).strip()
        # Map palette site_group -> paper site_class (Pore / VSD / Allosteric / Undefined/other)
        pc = str(r.get("palette_class", "")).lower()
        if "vsd" in pc:
            sc = "VSD"
        elif "allosteric" in pc:
            sc = "Allosteric"
        elif "pore" in pc:
            sc = "Pore"
        else:
            sc = "Undefined/other"
        lookup[tid] = {
            "toxin_id": tid,
            "entity_group": str(r.get("entity_group", "peptide")).strip(),
            "toxin_name": str(r.get("toxin_name", "")).strip(),
            "hex_code": str(r.get("hex_code", "#666666")).strip(),
            "site_class": sc,
            "palette_class": str(r.get("palette_class", "")).strip(),
            "modulation_type": str(r.get("modulation_type", "")).strip(),
            "predicted_location": str(r.get("predicted_location", "")).strip(),
            "evidence_tier": str(r.get("mechanism_evidence_tier", "")).strip(),
            "evidence_tier_rank": int(r.get("evidence_tier_rank", 99)) if pd.notna(r.get("evidence_tier_rank")) else 99,
            "modeling_status": str(r.get("Modeling status", "")).strip(),
            "reported_subtypes": str(r.get("Cav subtypes with confirmed activity", "")).strip(),
        }

    # Add organism & fold from Toxin_unique / CRISP_CAP
    for _, r in peps.iterrows():
        tid = str(r["Unique toxin ID"]).strip()
        if tid in lookup:
            lookup[tid]["family_fold"] = str(r.get("Family / fold", "")).strip()
            lookup[tid]["organism"] = str(r.get("Organism", "")).strip()
    for _, r in crisps.iterrows():
        tid = str(r["Unique toxin ID"]).strip()
        if tid in lookup:
            lookup[tid]["family_fold"] = str(r.get("Group / fold", "") or "CRISP/CAP").strip()
            lookup[tid]["organism"] = str(r.get("Organism", "")).strip()
    return lookup
