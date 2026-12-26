"""CaV_Toxins Boltz-2 Colab Helper Library.

Powers the three CaV_Toxins Colab notebooks:
  1. CaV_Toxin_Complex_Boltz2.ipynb        (Complex modeling + v5 analysis)
  2. CaV_Toxin_Monomer_Template_Boltz2.ipynb (Toxin-only folding + mmCIF template prep)
  3. CaV_Toxin_Ensemble_Analysis.ipynb     (Standalone analysis from a folder of models)

Provides:
  - Curated 12-channel CaV catalog (10 human CaV1.1-3.3 + DmCa1A + DmCa1G) & PTM catalog
  - Forgiving parsers for explicit disulfides, PTMs (CCD), and N-glycosylation (NAG) sites
  - Boltz-2 YAML generators (monomer, built-in channel complex, custom channel complex)
  - 2-step multi-seed Boltz-2 runner (calls --use_msa_server once on seed 1, caches MSAs for seeds 2..N)
  - Monomer diagnostics (2 A clustering, SG-SG integrity) & gemmi mmCIF template preparation
  - v5 Complex QC filtering, OPM membrane-frame Top/Side views, convergence clustering & medoid selection
  - Interactive py3Dmol 3D visualization helpers
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

COLAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = COLAB_DIR.parent
CHANNEL_CATALOG_PATH = COLAB_DIR / "data" / "channel_constructs_colab.json"
PTM_CATALOG_PATH = COLAB_DIR / "data" / "ptm_catalog.json"
OPM_DIR_DEFAULT = REPO_ROOT / "data" / "opm"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "HYP": "P", "CGU": "E", "MHO": "M", "TYS": "Y", "PTR": "Y",
    "SEP": "S", "TPO": "T", "PCA": "Q", "BTR": "W", "DTR": "W",
    "DSN": "S", "DPH": "F", "DLE": "L", "DVA": "V", "ALY": "K",
    "MSE": "M", "UNK": "X",
}
CHANNEL_COLORS = {
    "Cav1": "#3B66B2",
    "Cav2": "#0D6E7A",
    "Cav3": "#1A7A58",
    "DmCa": "#B86B27",
    "Custom": "#4B5563",
}
CLUSTER_PALETTE = [
    "#721f81", "#f1605d", "#0D6E7A", "#3B66B2", "#1A7A58",
    "#d97706", "#db2777", "#4f46e5", "#059669", "#9333ea",
]


# =============================================================================
# 1. Catalog Loaders & Display Tables
# =============================================================================

def load_channel_catalog(path: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else CHANNEL_CATALOG_PATH
    return json.loads(p.read_text())


def load_ptm_catalog(path: Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else PTM_CATALOG_PATH
    return json.loads(p.read_text())


def channel_summary_df(path: Path | None = None) -> pd.DataFrame:
    cat = load_channel_catalog(path)
    rows = []
    for ch, info in cat["channels"].items():
        rows.append({
            "Channel": ch,
            "Family": info["family"],
            "Species": info["species"],
            "Gene": info["gene"],
            "alpha1 (B) aa": info["alpha1_length"],
            "alpha2delta (D) aa": info["alpha2delta_length"] if info["has_alpha2delta"] else 0,
            "Channel SS": len(info["channel_disulfides"]),
            "Channel NAGs": len(info["channel_nag_positions"]) + info.get("channel_free_nag_count", 0),
            "a2d NAGs": len(info["alpha2delta_nag_positions"]),
            "extHemisphere anchors": len(info["ext_hemisphere_anchors"]),
        })
    return pd.DataFrame(rows)


def ptm_summary_df(path: Path | None = None) -> pd.DataFrame:
    cat = load_ptm_catalog(path)
    return pd.DataFrame([
        {
            "CCD": p["ccd"],
            "Name": p["name"],
            "Canonical AA": p["canonical_aa"],
            "Category": p["category"],
            "Notes": p["notes"],
        }
        for p in cat["ptms"]
    ])


# =============================================================================
# 2. Sequence, Disulfide, PTM & Glycan Parsers
# =============================================================================

def clean_sequence(seq: str) -> str:
    """Strip whitespace, FASTA headers, digits, and uppercase a protein sequence."""
    lines = [ln.strip() for ln in str(seq).splitlines() if ln.strip() and not ln.strip().startswith(">")]
    cleaned = re.sub(r"[^A-Za-z]", "", "".join(lines)).upper()
    bad = sorted(set(cleaned) - STANDARD_AA)
    if bad:
        raise ValueError(f"Sequence contains non-standard amino acid characters: {bad}")
    if not cleaned:
        raise ValueError("Protein sequence is empty.")
    return cleaned


def parse_disulfides(
    spec: str,
    sequence: str,
    chain_id: str = "A",
    strict_cys: bool = True,
) -> list[tuple[int, int]]:
    """Parse disulfide pairs such as '4-25, 8-31, 17-36' or 'C4-C25; C8-C31'."""
    if not spec or not str(spec).strip():
        return []
    pairs: list[tuple[int, int]] = []
    tokens = [t.strip() for t in re.split(r"[,;\n]+", str(spec)) if t.strip()]
    for tok in tokens:
        m = re.match(r"^[A-Za-z]?(\d+)\s*[-–—:]\s*[A-Za-z]?(\d+)$", tok)
        if not m:
            raise ValueError(
                f"Could not parse disulfide token '{tok}'. Use format like '4-25, 8-31, 17-36'."
            )
        i, j = int(m.group(1)), int(m.group(2))
        if i == j:
            raise ValueError(f"Invalid disulfide {i}-{j}: positions must be distinct.")
        for pos in (i, j):
            if pos < 1 or pos > len(sequence):
                raise ValueError(f"Disulfide position {pos} out of range for chain {chain_id} (length {len(sequence)}).")
            if strict_cys and sequence[pos - 1] != "C":
                raise ValueError(
                    f"Chain {chain_id} position {pos} is '{sequence[pos - 1]}', not 'C' (Cys). "
                    f"Check 1-based numbering for disulfide '{tok}'."
                )
        pairs.append((min(i, j), max(i, j)))
    return sorted(set(pairs))


def parse_ptms(
    spec: str,
    sequence: str,
    ptm_catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Parse PTM entries like '7:HYP, 12:CGU' or 'P7:HYP; E12:CGU' -> Boltz-2 modifications list."""
    if not spec or not str(spec).strip():
        return []
    cat_map = {}
    if ptm_catalog is None:
        try:
            ptm_catalog = load_ptm_catalog()
        except Exception:
            ptm_catalog = {"ptms": []}
    for p in ptm_catalog.get("ptms", []):
        cat_map[p["ccd"].upper()] = p

    mods: list[dict[str, Any]] = []
    seen_pos: set[int] = set()
    tokens = [t.strip() for t in re.split(r"[,;\n]+", str(spec)) if t.strip()]
    for tok in tokens:
        m = re.match(r"^[A-Za-z]?(\d+)\s*[:=-]\s*([A-Za-z0-9_]+)$", tok)
        if not m:
            raise ValueError(
                f"Could not parse PTM token '{tok}'. Use format like '7:HYP, 12:CGU' (1-based position:CCD)."
            )
        pos = int(m.group(1))
        ccd = m.group(2).upper()
        if pos < 1 or pos > len(sequence):
            raise ValueError(f"PTM position {pos} out of range for toxin sequence (length {len(sequence)}).")
        if pos in seen_pos:
            raise ValueError(f"Duplicate PTM specified at position {pos}.")
        seen_pos.add(pos)
        expected_aa = cat_map.get(ccd, {}).get("canonical_aa")
        actual_aa = sequence[pos - 1]
        if expected_aa and actual_aa != expected_aa and not (ccd == "PCA" and actual_aa in ("Q", "E")):
            print(
                f"[Warning] PTM {ccd} at pos {pos}: sequence has '{actual_aa}', "
                f"typical canonical residue for {ccd} is '{expected_aa}'."
            )
        mods.append({"position": pos, "ccd": ccd})
    return sorted(mods, key=lambda x: x["position"])


def parse_nag_sites(
    spec: str,
    sequence: str,
    chain_id: str = "B",
    strict_asn: bool = True,
) -> list[int]:
    """Parse N-glycosylation positions such as '150, 283, 307' or 'N150, N283'."""
    if not spec or not str(spec).strip():
        return []
    positions: list[int] = []
    tokens = [t.strip() for t in re.split(r"[,;\s]+", str(spec)) if t.strip()]
    for tok in tokens:
        m = re.match(r"^[Nn]?(\d+)$", tok)
        if not m:
            raise ValueError(f"Could not parse NAG position '{tok}'. Use integers like '150, 283, 307'.")
        pos = int(m.group(1))
        if pos < 1 or pos > len(sequence):
            raise ValueError(f"NAG position {pos} out of range for chain {chain_id} (length {len(sequence)}).")
        if strict_asn and sequence[pos - 1] != "N":
            raise ValueError(
                f"Chain {chain_id} position {pos} is '{sequence[pos - 1]}', not 'N' (Asn)."
            )
        positions.append(pos)
    return sorted(set(positions))


def parse_int_list(spec: str, max_len: int | None = None) -> list[int]:
    if not spec or not str(spec).strip():
        return []
    out = []
    for tok in re.split(r"[,;\s]+", str(spec).strip()):
        if not tok:
            continue
        m = re.match(r"^[A-Za-z]?(\d+)$", tok)
        if not m:
            raise ValueError(f"Could not parse residue index '{tok}'.")
        v = int(m.group(1))
        if max_len is not None and (v < 1 or v > max_len):
            raise ValueError(f"Residue index {v} out of range (1..{max_len}).")
        out.append(v)
    return sorted(set(out))


# =============================================================================
# 3. Boltz-2 YAML Builders
# =============================================================================

def _make_protein_entry(
    chain_id: str,
    sequence: str,
    msa: str | None = None,
    modifications: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    p: dict[str, Any] = {"id": chain_id, "sequence": sequence}
    if msa is not None:
        p["msa"] = msa
    if modifications:
        p["modifications"] = modifications
    return {"protein": p}


def build_monomer_yaml(
    toxin_sequence: str,
    disulfides_spec: str = "",
    ptms_spec: str = "",
    c_term_amide: bool = False,
    use_msa_for_toxin: bool = False,
    toxin_msa_path: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a Boltz-2 YAML dict for standalone toxin-only (chain A) monomer folding."""
    seqA = clean_sequence(toxin_sequence)
    ss_pairs = parse_disulfides(disulfides_spec, seqA, chain_id="A")
    mods = parse_ptms(ptms_spec, seqA)

    msa_val = toxin_msa_path if toxin_msa_path else (None if use_msa_for_toxin else "empty")
    sequences: list[dict[str, Any]] = [_make_protein_entry("A", seqA, msa=msa_val, modifications=mods)]
    constraints: list[dict[str, Any]] = []

    if c_term_amide:
        sequences.append({"ligand": {"id": "AM", "ccd": "NH2"}})
        constraints.append({"bond": {"atom1": ["A", len(seqA), "C"], "atom2": ["AM", 1, "N"]}})

    for c1, c2 in ss_pairs:
        constraints.append({"bond": {"atom1": ["A", c1, "SG"], "atom2": ["A", c2, "SG"]}})

    doc: dict[str, Any] = {"version": 1, "sequences": sequences}
    if constraints:
        doc["constraints"] = constraints

    meta = {
        "toxin_length": len(seqA),
        "disulfides": ss_pairs,
        "modifications": mods,
        "c_term_amide": c_term_amide,
    }
    return doc, meta


def build_complex_yaml(
    channel_name: str,
    toxin_sequence: str,
    toxin_disulfides_spec: str = "",
    toxin_ptms_spec: str = "",
    c_term_amide: bool = False,
    toxin_template_path: str | None = None,
    toxin_template_chain_id: str = "A",
    use_msa_for_toxin: bool = False,
    use_msa_for_channel: bool = True,
    include_alpha2delta: bool = True,
    include_channel_disulfides: bool = True,
    include_channel_glycans: bool = True,
    include_a2d_glycans: bool = True,
    use_ext_hemisphere_pocket: bool = True,
    pocket_max_distance: float = 20.0,
    pocket_force: bool = True,
    # Custom channel overrides (used when channel_name == "Custom")
    custom_alpha1_seq: str = "",
    custom_a2d_seq: str = "",
    custom_channel_disulfides_spec: str = "",
    custom_channel_nags_spec: str = "",
    custom_a2d_nags_spec: str = "",
    custom_pocket_anchors_spec: str = "",
    # Optional extra channel disulfides/NAGs appended to built-in channel
    extra_channel_disulfides_spec: str = "",
    extra_channel_nags_spec: str = "",
    # Optional pre-cached MSA files
    toxin_msa_path: str | None = None,
    channel_msa_path: str | None = None,
    a2d_msa_path: str | None = None,
    channel_catalog: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a Boltz-2 v5 YAML dict for any of the 12 built-in CaV channels or a Custom channel."""
    seqA = clean_sequence(toxin_sequence)
    tox_ss = parse_disulfides(toxin_disulfides_spec, seqA, chain_id="A")
    tox_mods = parse_ptms(toxin_ptms_spec, seqA)

    is_custom = channel_name.strip().lower() in ("custom", "custom channel")
    if is_custom:
        seqB = clean_sequence(custom_alpha1_seq)
        seqD = clean_sequence(custom_a2d_seq) if (include_alpha2delta and custom_a2d_seq.strip()) else None
        b_ss = parse_disulfides(custom_channel_disulfides_spec, seqB, chain_id="B") if include_channel_disulfides else []
        b_nags = parse_nag_sites(custom_channel_nags_spec, seqB, chain_id="B") if include_channel_glycans else []
        b_free_nags = 0
        d_nags = parse_nag_sites(custom_a2d_nags_spec, seqD, chain_id="D") if (seqD and include_a2d_glycans) else []
        ext_anchors = parse_int_list(custom_pocket_anchors_spec, max_len=len(seqB)) if use_ext_hemisphere_pocket else []
    else:
        cat = channel_catalog or load_channel_catalog()
        if channel_name not in cat["channels"]:
            raise ValueError(f"Unknown channel '{channel_name}'. Available: {list(cat['channels'].keys())} + ['Custom']")
        ch_info = cat["channels"][channel_name]
        seqB = ch_info["alpha1_sequence"]
        seqD = ch_info["alpha2delta_sequence"] if (include_alpha2delta and ch_info["has_alpha2delta"]) else None
        b_ss = [tuple(x) for x in ch_info["channel_disulfides"]] if include_channel_disulfides else []
        b_nags = list(ch_info["channel_nag_positions"]) if include_channel_glycans else []
        b_free_nags = int(ch_info.get("channel_free_nag_count", 0)) if include_channel_glycans else 0
        d_nags = list(ch_info["alpha2delta_nag_positions"]) if (seqD and include_a2d_glycans) else []
        ext_anchors = list(ch_info["ext_hemisphere_anchors"]) if use_ext_hemisphere_pocket else []

        if extra_channel_disulfides_spec.strip():
            b_ss = sorted(set(b_ss + parse_disulfides(extra_channel_disulfides_spec, seqB, chain_id="B")))
        if extra_channel_nags_spec.strip():
            b_nags = sorted(set(b_nags + parse_nag_sites(extra_channel_nags_spec, seqB, chain_id="B")))

    msaA = toxin_msa_path if toxin_msa_path else (None if use_msa_for_toxin else "empty")
    msaB = channel_msa_path if channel_msa_path else (None if use_msa_for_channel else "empty")
    msaD = a2d_msa_path if a2d_msa_path else (None if use_msa_for_channel else "empty")

    sequences: list[dict[str, Any]] = [
        _make_protein_entry("A", seqA, msa=msaA, modifications=tox_mods),
    ]
    constraints: list[dict[str, Any]] = []

    if c_term_amide:
        sequences.append({"ligand": {"id": "AM", "ccd": "NH2"}})
        constraints.append({"bond": {"atom1": ["A", len(seqA), "C"], "atom2": ["AM", 1, "N"]}})

    sequences.append(_make_protein_entry("B", seqB, msa=msaB))
    if seqD:
        sequences.append(_make_protein_entry("D", seqD, msa=msaD))

    # Channel glycans (bonded N-linked NAGs + any free NAGs from Hive v5 scaffold)
    g_idx = 1
    for pos in b_nags:
        gid = f"G{g_idx}"
        g_idx += 1
        sequences.append({"ligand": {"id": gid, "ccd": "NAG"}})
        constraints.append({"bond": {"atom1": ["B", int(pos), "ND2"], "atom2": [gid, 1, "C1"]}})
    for _ in range(b_free_nags):
        gid = f"G{g_idx}"
        g_idx += 1
        sequences.append({"ligand": {"id": gid, "ccd": "NAG"}})

    # alpha2delta glycans (N1..Nk)
    for k, pos in enumerate(d_nags, start=1):
        nid = f"N{k}"
        sequences.append({"ligand": {"id": nid, "ccd": "NAG"}})
        constraints.append({"bond": {"atom1": ["D", int(pos), "ND2"], "atom2": [nid, 1, "C1"]}})

    # Explicit toxin disulfides
    for c1, c2 in tox_ss:
        constraints.append({"bond": {"atom1": ["A", int(c1), "SG"], "atom2": ["A", int(c2), "SG"]}})

    # Channel extracellular disulfides
    for c1, c2 in b_ss:
        constraints.append({"bond": {"atom1": ["B", int(c1), "SG"], "atom2": ["B", int(c2), "SG"]}})

    # Extracellular-hemisphere pocket restraint
    if use_ext_hemisphere_pocket and ext_anchors:
        constraints.append({
            "pocket": {
                "binder": "A",
                "contacts": [["B", int(i)] for i in ext_anchors],
                "max_distance": float(pocket_max_distance),
                "force": bool(pocket_force),
            }
        })

    doc: dict[str, Any] = {"version": 1, "sequences": sequences}
    if constraints:
        doc["constraints"] = constraints

    # Optional toxin template (.cif or .pdb)
    if toxin_template_path and str(toxin_template_path).strip():
        tp = Path(toxin_template_path)
        key = "cif" if tp.suffix.lower() in (".cif", ".mmcif") else "pdb"
        doc["templates"] = [{key: str(tp), "chain_id": "A", "template_id": toxin_template_chain_id}]

    meta = {
        "channel": channel_name,
        "toxin_length": len(seqA),
        "alpha1_length": len(seqB),
        "alpha2delta_length": len(seqD) if seqD else 0,
        "toxin_disulfides": tox_ss,
        "toxin_modifications": tox_mods,
        "c_term_amide": c_term_amide,
        "channel_disulfides": b_ss,
        "channel_nags": b_nags,
        "channel_free_nags": b_free_nags,
        "a2d_nags": d_nags,
        "ext_hemisphere_anchors": ext_anchors,
        "has_toxin_template": bool(toxin_template_path and str(toxin_template_path).strip()),
    }
    return doc, meta


# =============================================================================
# 4. Two-Step Multi-Seed Boltz-2 Runner (Single MSA Server Call!)
# =============================================================================

def _chains_needing_msa(yaml_doc: dict[str, Any]) -> list[tuple[int, str]]:
    """Return list of (protein_entity_idx, chain_id) for proteins that do not have a local/empty MSA."""
    needs = []
    prot_idx = 0
    for e in yaml_doc.get("sequences", []):
        if "protein" in e:
            p = e["protein"]
            cid = p["id"] if isinstance(p["id"], str) else p["id"][0]
            msa = p.get("msa")
            if not msa:
                needs.append((prot_idx, cid))
            prot_idx += 1
    return needs


def _inject_generated_msas(
    yaml_doc: dict[str, Any],
    seed0_out_dir: Path,
    stem: str,
    msa_cache_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Find MSA CSVs generated by Boltz-2 on seed 0, optionally cache them, and inject into YAML."""
    msa_dir = seed0_out_dir / f"boltz_results_{stem}" / "msa"
    patched = copy.deepcopy(yaml_doc)
    mapped: dict[str, str] = {}
    if not msa_dir.is_dir():
        return patched, mapped

    csvs = sorted(msa_dir.glob("*.csv"))
    # Boltz-2 names MSA files <stem>_<entity_idx>.csv (or <stem>_<chain_id>.csv)
    prot_idx = 0
    for e in patched.get("sequences", []):
        if "protein" not in e:
            continue
        p = e["protein"]
        cid = p["id"] if isinstance(p["id"], str) else p["id"][0]
        if not p.get("msa"):
            cand_by_idx = msa_dir / f"{stem}_{prot_idx}.csv"
            cand_by_cid = msa_dir / f"{stem}_{cid}.csv"
            src = cand_by_idx if cand_by_idx.is_file() else (cand_by_cid if cand_by_cid.is_file() else None)
            if src is None and prot_idx < len(csvs):
                src = csvs[prot_idx]
            if src is not None and src.is_file():
                target = src
                if msa_cache_dir is not None:
                    msa_cache_dir.mkdir(parents=True, exist_ok=True)
                    target = msa_cache_dir / f"{stem}_chain{cid}.csv"
                    shutil.copy2(src, target)
                p["msa"] = str(target.resolve())
                mapped[cid] = str(target.resolve())
        prot_idx += 1
    return patched, mapped


def run_boltz2_multiseed(
    yaml_path: Path,
    out_root: Path,
    seeds: list[int],
    *,
    use_msa_server: bool = True,
    recycling_steps: int = 16,
    diffusion_samples: int = 1,
    use_potentials: bool = True,
    output_format: str = "pdb",
    write_full_pae: bool = True,
    no_kernels: bool = True,
    num_workers: int = 1,
    msa_cache_dir: Path | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run Boltz-2 across multiple independent seeds with AT MOST ONE MSA server call.

    Step 1: Runs seeds[0] with --use_msa_server (if needed).
    Step 2: Injects the generated local MSA CSV paths into <stem>_msa_resolved.yaml
            and runs seeds[1:] WITHOUT --use_msa_server.
    """
    yaml_path = Path(yaml_path).resolve()
    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    stem = yaml_path.stem
    base_doc = yaml.safe_load(yaml_path.read_text())
    needs_msa = bool(_chains_needing_msa(base_doc))

    seed_dirs: list[Path] = []
    resolved_yaml_path = yaml_path
    msa_files: dict[str, str] = {}

    for idx, seed in enumerate(seeds):
        seed_dir = out_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_dirs.append(seed_dir)

        call_msa_server = bool(use_msa_server and needs_msa and idx == 0)
        active_yaml = yaml_path if idx == 0 else resolved_yaml_path

        cmd = [
            "boltz", "predict", str(active_yaml),
            "--out_dir", str(seed_dir),
            "--output_format", output_format,
            "--seed", str(seed),
            "--diffusion_samples", str(diffusion_samples),
            "--recycling_steps", str(recycling_steps),
            "--num_workers", str(num_workers),
        ]
        if call_msa_server:
            cmd.append("--use_msa_server")
        if use_potentials:
            cmd.append("--use_potentials")
        if write_full_pae:
            cmd.append("--write_full_pae")
        if no_kernels:
            cmd.append("--no_kernels")
        if extra_args:
            cmd.extend(extra_args)

        tag = "with --use_msa_server (1x MSA fetch)" if call_msa_server else "reusing cached local MSAs (0 server calls)"
        print(f"\n[{idx + 1}/{len(seeds)}] Running seed {seed} ({tag})...")
        print("  CMD:", " ".join(cmd))
        subprocess.run(cmd, check=True)

        if idx == 0 and call_msa_server and len(seeds) > 1:
            patched_doc, msa_files = _inject_generated_msas(
                base_doc, seed_dir, stem, msa_cache_dir=msa_cache_dir or (out_root / "cached_msa")
            )
            resolved_yaml_path = out_root / f"{stem}_msa_resolved.yaml"
            resolved_yaml_path.write_text(yaml.safe_dump(patched_doc, sort_keys=False))
            print(f"  Cached MSAs for seeds 2..{len(seeds)}: {msa_files}")

    models = discover_model_files(out_root)
    return {
        "out_root": out_root,
        "seed_dirs": seed_dirs,
        "resolved_yaml": resolved_yaml_path,
        "msa_files": msa_files,
        "models": models,
    }


# =============================================================================
# 5. Structure Parsing, Alignment & Monomer Template Preparation
# =============================================================================

def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Superimpose P onto Q (Nx3). Returns (R, t, rmsd) such that P @ R.T + t ~ Q."""
    if len(P) < 3 or len(Q) < 3 or len(P) != len(Q):
        return np.eye(3), np.zeros(3), float("nan")
    p_mu = P.mean(axis=0)
    q_mu = Q.mean(axis=0)
    p_c = P - p_mu
    q_c = Q - q_mu
    H = p_c.T @ q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = q_mu - p_mu @ R.T
    diff = (P @ R.T + t) - Q
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return R, t, rmsd


def parse_structure_gemmi(path: Path) -> dict[str, Any]:
    """Parse any .pdb or .cif/.mmcif structure via gemmi into CA, heavy-atom, and Cys SG arrays."""
    import gemmi

    st = gemmi.read_structure(str(path))
    model = st[0]
    ca_coords: dict[str, dict[int, np.ndarray]] = {}
    ca_plddt: dict[str, dict[int, float]] = {}
    ca_resname: dict[str, dict[int, str]] = {}
    heavy_coords: dict[str, list[np.ndarray]] = {}
    heavy_resnums: dict[str, list[int]] = {}
    sgs: list[tuple[str, int, np.ndarray]] = []
    chains: list[str] = []

    for ch in model:
        cid = ch.name
        if cid not in chains:
            chains.append(cid)
        ca_coords.setdefault(cid, {})
        ca_plddt.setdefault(cid, {})
        ca_resname.setdefault(cid, {})
        heavy_coords.setdefault(cid, [])
        heavy_resnums.setdefault(cid, [])
        for res in ch:
            rnum = int(res.seqid.num)
            rname = res.name.strip().upper()
            for atom in res:
                if atom.is_hydrogen():
                    continue
                xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
                aname = atom.name.strip().upper()
                if aname == "CA" and rnum not in ca_coords[cid]:
                    ca_coords[cid][rnum] = xyz
                    ca_plddt[cid][rnum] = float(atom.b_iso)
                    ca_resname[cid][rnum] = rname
                if rname == "CYS" and aname == "SG":
                    sgs.append((cid, rnum, xyz))
                heavy_coords[cid].append(xyz)
                heavy_resnums[cid].append(rnum)

    # Auto-scale pLDDT to 0-100 if stored in 0-1
    all_b = [v for d in ca_plddt.values() for v in d.values()]
    if all_b and max(all_b) <= 1.05:
        for cid in ca_plddt:
            for r in ca_plddt[cid]:
                ca_plddt[cid][r] *= 100.0

    heavy_np = {
        c: (np.asarray(v, dtype=float) if v else np.zeros((0, 3), dtype=float))
        for c, v in heavy_coords.items()
    }
    return {
        "path": Path(path),
        "chains": chains,
        "ca_coords": ca_coords,
        "ca_plddt": ca_plddt,
        "ca_resname": ca_resname,
        "heavy_coords": heavy_np,
        "heavy_resnums": heavy_resnums,
        "sgs": sgs,
    }


def diagnose_monomer_ensemble(
    model_paths: list[Path],
    expected_disulfides: list[tuple[int, int]] | None = None,
    cluster_cutoff_A: float = 2.0,
    ss_cutoff_A: float = 2.5,
) -> dict[str, Any]:
    """Diagnose toxin-only monomer ensemble (2 A clustering, pLDDT, SG-SG integrity, medoid)."""
    parsed = [parse_structure_gemmi(p) for p in model_paths]
    n = len(parsed)
    if n == 0:
        raise ValueError("No monomer model files found.")

    resnums0 = sorted(parsed[0]["ca_coords"].get("A", {}).keys())
    coords_list = []
    plddt_list = []
    for d in parsed:
        ca = d["ca_coords"].get("A", {})
        pl = d["ca_plddt"].get("A", {})
        coords_list.append(np.asarray([ca[r] for r in resnums0], dtype=float))
        plddt_list.append(np.asarray([pl[r] for r in resnums0], dtype=float))

    # Pairwise RMSD matrix (full chain A)
    rmsd_mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            _, _, r = kabsch(coords_list[i], coords_list[j])
            rmsd_mat[i, j] = rmsd_mat[j, i] = r

    # Largest cluster within cluster_cutoff_A
    best_members = [0]
    for i in range(n):
        nbrs = [j for j in range(n) if rmsd_mat[i, j] <= cluster_cutoff_A]
        if len(nbrs) > len(best_members):
            best_members = nbrs
    medoid_idx = min(best_members, key=lambda i: float(np.mean([rmsd_mat[i, j] for j in best_members])))

    # Cys SG-SG analysis
    rows = []
    for i, d in enumerate(parsed):
        sg_map = {rnum: xyz for ch, rnum, xyz in d["sgs"] if ch == "A"}
        intact = 0
        ss_dists = []
        if expected_disulfides:
            for c1, c2 in expected_disulfides:
                if c1 in sg_map and c2 in sg_map:
                    dist = float(np.linalg.norm(sg_map[c1] - sg_map[c2]))
                    ss_dists.append(dist)
                    if dist <= ss_cutoff_A:
                        intact += 1
        rows.append({
            "model_idx": i,
            "model_name": d["path"].name,
            "path": str(d["path"]),
            "mean_plddt": float(np.mean(plddt_list[i])),
            "min_plddt": float(np.min(plddt_list[i])),
            "in_main_cluster": i in best_members,
            "is_medoid": i == medoid_idx,
            "rmsd_to_medoid_A": float(rmsd_mat[i, medoid_idx]),
            "ss_intact": intact,
            "ss_expected": len(expected_disulfides or []),
            "max_ss_dist_A": float(max(ss_dists)) if ss_dists else np.nan,
        })

    df = pd.DataFrame(rows).sort_values(["in_main_cluster", "rmsd_to_medoid_A", "mean_plddt"], ascending=[False, True, False]).reset_index(drop=True)
    frac = len(best_members) / n
    med_plddt = float(np.mean(plddt_list[medoid_idx]))
    status = "CONVERGED_FULL" if (frac >= 0.70 and med_plddt >= 75.0) else ("PARTIAL_CONVERGENCE" if frac >= 0.40 else "FLEXIBLE")
    return {
        "status": status,
        "n_models": n,
        "cluster_size": len(best_members),
        "cluster_fraction": frac,
        "medoid_idx": medoid_idx,
        "medoid_path": parsed[medoid_idx]["path"],
        "medoid_plddt": med_plddt,
        "rmsd_matrix": rmsd_mat,
        "per_model_df": df,
    }


def prepare_boltz2_cif_template(
    in_structure_path: Path,
    out_cif_path: Path,
    src_chain: str = "A",
    dst_chain: str = "A",
    template_name: str | None = None,
) -> dict[str, Any]:
    """Convert a monomer PDB/mmCIF into a Boltz-2-verified mmCIF template.

    Applies the gemmi _struct_asym.id == dst_chain fix, strips non-amino-acid hetero
    caps (NH2, waters), preserves PTM heavy-atom coordinates, and verifies _entity_poly_seq.
    """
    import gemmi

    in_path = Path(in_structure_path)
    out_path = Path(out_cif_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    st_in = gemmi.read_structure(str(in_path))
    st = gemmi.Structure()
    st.name = template_name or out_path.stem
    st.cell = st_in.cell
    st.spacegroup_hm = st_in.spacegroup_hm
    st.add_model(gemmi.Model("1"))

    ch_in = st_in[0][src_chain]
    ch_out = gemmi.Chain(dst_chain)
    mons: list[str] = []
    for res in ch_in:
        info = gemmi.find_tabulated_residue(res.name)
        is_aa = (info is not None and info.is_amino_acid()) or (res.name.strip().upper() in AA3_TO_1)
        if is_aa:
            rc = res.clone()
            rc.subchain = dst_chain
            ch_out.add_residue(rc)
            mons.append(rc.name)

    if not mons:
        raise ValueError(f"No amino acid residues found in chain {src_chain} of {in_path}")

    st[0].add_chain(ch_out)
    st.entities.clear()
    ent = gemmi.Entity(dst_chain)
    ent.entity_type = gemmi.EntityType.Polymer
    ent.polymer_type = gemmi.PolymerType.PeptideL
    ent.subchains = [dst_chain]
    ent.full_sequence = mons
    st.entities.append(ent)
    st.assign_label_seq_id()
    st.make_mmcif_document().write_file(str(out_path))

    # Verify _entity_poly_seq length
    doc_cif = gemmi.cif.read(str(out_path)).sole_block()
    eps = list(doc_cif.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]))
    if len(eps) != len(mons):
        raise RuntimeError(f"Template _entity_poly_seq mismatch: {len(eps)} != {len(mons)}")

    seq = "".join(AA3_TO_1.get(m.strip().upper(), "X") for m in mons)
    return {
        "cif_path": out_path,
        "chain_id": dst_chain,
        "n_residues": len(mons),
        "sequence": seq,
    }


# =============================================================================
# 6. Complex Ensemble Discovery, v5 QC Filtering & Convergence Analysis
# =============================================================================

def discover_model_files(models_dir: Path) -> list[dict[str, Any]]:
    """Discover .pdb/.cif model files (recursive) and pair each with its confidence JSON if present."""
    root = Path(models_dir)
    if not root.exists():
        raise FileNotFoundError(f"Models folder not found: {root}")

    candidates: list[Path] = []
    for ext in ("*.pdb", "*.cif", "*.mmcif"):
        for p in sorted(root.rglob(ext)):
            if any(part.startswith(".") or part == "processed" for part in p.parts):
                continue
            if p.name.endswith("_template.cif"):
                continue
            candidates.append(p)

    # Prefer .pdb if both .pdb and .cif exist with identical stem in the same folder
    by_key: dict[tuple[Path, str], Path] = {}
    for p in candidates:
        key = (p.parent, p.stem)
        if key not in by_key or p.suffix.lower() == ".pdb":
            by_key[key] = p

    entries = []
    for p in sorted(by_key.values(), key=lambda x: str(x)):
        # Look for Boltz-2 confidence JSON: confidence_<stem>.json
        conf_path = p.parent / f"confidence_{p.stem}.json"
        if not conf_path.is_file():
            m = re.match(r"(.+)_model_(\d+)$", p.stem)
            if m:
                alt = p.parent / f"confidence_{m.group(1)}_model_{m.group(2)}.json"
                if alt.is_file():
                    conf_path = alt
        seed_m = re.search(r"seed_(\d+)", str(p))
        model_m = re.search(r"_model_(\d+)", p.stem)
        label = f"seed{seed_m.group(1)}" if seed_m else p.stem
        if seed_m and model_m and int(model_m.group(1)) > 0:
            label = f"{label}_m{model_m.group(1)}"
        entries.append({
            "label": label,
            "path": p,
            "confidence_path": conf_path if conf_path.is_file() else None,
        })
    return entries


def _aligned_pairs_gemmi(s1: str, s2: str) -> tuple[list[tuple[int, int]], float]:
    import gemmi
    aln = gemmi.align_string_sequences(list(s1), list(s2), [])
    g1 = aln.add_gaps(s1, 1)
    g2 = aln.add_gaps(s2, 2)
    i1 = i2 = ident = 0
    pairs = []
    for c1, c2 in zip(g1, g2):
        if c1 != "-" and c2 != "-":
            pairs.append((i1, i2))
            if c1 == c2:
                ident += 1
        if c1 != "-":
            i1 += 1
        if c2 != "-":
            i2 += 1
    frac = ident / max(1, len(pairs))
    return pairs, frac


def _chain_seq_and_ca(parsed: dict[str, Any], chain: str) -> tuple[str, list[int], np.ndarray]:
    ca = parsed["ca_coords"].get(chain, {})
    rnames = parsed["ca_resname"].get(chain, {})
    resnums = sorted(ca.keys())
    seq = "".join(AA3_TO_1.get(rnames.get(r, "UNK"), "X") for r in resnums)
    coords = np.asarray([ca[r] for r in resnums], dtype=float) if resnums else np.zeros((0, 3))
    return seq, resnums, coords


def _greedy_medoid_clusters(rmsd_mat: np.ndarray, threshold: float) -> list[list[int]]:
    n = rmsd_mat.shape[0]
    unassigned = set(range(n))
    clusters: list[list[int]] = []
    while unassigned:
        best_seed, best_nbrs, best_mean = None, [], float("inf")
        for i in sorted(unassigned):
            nbrs = sorted(j for j in unassigned if rmsd_mat[i, j] <= threshold)
            m_rmsd = float(np.mean([rmsd_mat[i, j] for j in nbrs])) if nbrs else float("inf")
            if len(nbrs) > len(best_nbrs) or (len(nbrs) == len(best_nbrs) and m_rmsd < best_mean):
                best_seed, best_nbrs, best_mean = i, nbrs, m_rmsd
        clusters.append(best_nbrs)
        unassigned -= set(best_nbrs)
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters


def analyze_complex_ensemble(
    models_dir: Path,
    channel_name: str = "Cav2.2",
    *,
    opm_dir: Path | None = None,
    custom_opm_pdb: Path | None = None,
    custom_opm_chain: str = "A",
    expected_toxin_ss: list[tuple[int, int]] | None = None,
    toxin_chain: str = "A",
    channel_chain: str = "B",
    a2d_chain: str = "D",
    rmsd_threshold: float = 3.0,
    contact_cutoff_A: float = 4.0,
    clash_cutoff_A: float = 2.0,
    ss_cutoff_A: float = 2.5,
    membrane_half_thickness_A: float = 15.0,
    channel_catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full v5 complex QC filtering, OPM membrane orientation, convergence clustering, and medoid selection."""
    from scipy.spatial import cKDTree

    entries = discover_model_files(models_dir)
    if not entries:
        raise ValueError(f"No .pdb or .cif model files found inside {models_dir}")

    cat = channel_catalog or load_channel_catalog()
    opm_root = Path(opm_dir) if opm_dir else OPM_DIR_DEFAULT

    # Load OPM reference structure if available
    opm_seq, opm_coords, opm_label = "", np.zeros((0, 3)), "self-aligned (no OPM)"
    opm_path: Path | None = None
    opm_ch = custom_opm_chain
    if custom_opm_pdb and Path(custom_opm_pdb).is_file():
        opm_path = Path(custom_opm_pdb)
        opm_label = opm_path.name
    elif channel_name in cat["channels"]:
        info = cat["channels"][channel_name]
        cand = opm_root / info["opm_file"]
        if cand.is_file():
            opm_path = cand
            opm_ch = info["opm_chain"]
            opm_label = f"{info['opm_file']} (chain {opm_ch})"

    if opm_path is not None:
        opm_parsed = parse_structure_gemmi(opm_path)
        opm_seq, _, opm_coords = _chain_seq_and_ca(opm_parsed, opm_ch)

    parsed_list = [parse_structure_gemmi(e["path"]) for e in entries]
    # Reference channel B from model 0 (for channel-aligned RMSD)
    refB_seq, refB_resnums, refB_coords = _chain_seq_and_ca(parsed_list[0], channel_chain)
    refA_resnums = sorted(parsed_list[0]["ca_coords"].get(toxin_chain, {}).keys())

    # Pre-align model 0 chain B to OPM if available
    opm_align_pairs: list[tuple[int, int]] = []
    opm_seq_id = 0.0
    if len(opm_coords) >= 50 and len(refB_coords) >= 50:
        pairs, seq_id = _aligned_pairs_gemmi(refB_seq, opm_seq)
        if len(pairs) >= 50 and seq_id >= 0.25:
            opm_align_pairs = pairs
            opm_seq_id = seq_id

    rows = []
    aligned_tox_ca: list[np.ndarray] = []
    contact_sets_B: list[set[int]] = []
    contact_pairs_AB: list[set[tuple[int, int]]] = []

    for idx, (entry, pdata) in enumerate(zip(entries, parsed_list)):
        b_seq, b_resnums, b_coords = _chain_seq_and_ca(pdata, channel_chain)
        a_ca_map = pdata["ca_coords"].get(toxin_chain, {})
        a_pl_map = pdata["ca_plddt"].get(toxin_chain, {})
        a_coords = np.asarray([a_ca_map[r] for r in refA_resnums if r in a_ca_map], dtype=float)
        a_plddts = np.asarray([a_pl_map[r] for r in refA_resnums if r in a_pl_map], dtype=float)

        # Align chain B to OPM frame (or model 0 frame)
        if opm_align_pairs and len(b_coords) == len(refB_coords):
            P = np.asarray([b_coords[i] for i, _ in opm_align_pairs], dtype=float)
            Q = np.asarray([opm_coords[j] for _, j in opm_align_pairs], dtype=float)
            R, t, aln_rmsd = kabsch(P, Q)
        elif len(b_coords) == len(refB_coords) and len(b_coords) >= 3:
            R, t, aln_rmsd = kabsch(b_coords, refB_coords)
        else:
            R, t, aln_rmsd = np.eye(3), np.zeros(3), 0.0

        tox_aligned = a_coords @ R.T + t if len(a_coords) else np.zeros((0, 3))
        aligned_tox_ca.append(tox_aligned)

        com = tox_aligned.mean(axis=0) if len(tox_aligned) else np.array([np.nan, np.nan, np.nan])
        z_min = float(tox_aligned[:, 2].min()) if len(tox_aligned) else np.nan
        z_max = float(tox_aligned[:, 2].max()) if len(tox_aligned) else np.nan

        if np.isnan(com[2]):
            topo = "unknown"
        elif com[2] > membrane_half_thickness_A or (com[2] > 5.0 and z_max > membrane_half_thickness_A):
            topo = "extracellular"
        elif com[2] < -membrane_half_thickness_A:
            topo = "intracellular"
        else:
            topo = "transmembrane"

        # Contacts & Clashes (heavy atoms)
        tox_heavy = pdata["heavy_coords"].get(toxin_chain, np.zeros((0, 3)))
        b_heavy = pdata["heavy_coords"].get(channel_chain, np.zeros((0, 3)))
        d_heavy = pdata["heavy_coords"].get(a2d_chain, np.zeros((0, 3)))

        n_clashes_B = 0
        n_clashes_D = 0
        cset_B: set[int] = set()
        cpairs: set[tuple[int, int]] = set()

        if len(tox_heavy) > 0 and len(b_heavy) > 0:
            t_tree = cKDTree(tox_heavy)
            dists_B, idx_T = t_tree.query(b_heavy, k=1)
            n_clashes_B = int(np.sum(dists_B < clash_cutoff_A))
            b_res_arr = pdata["heavy_resnums"][channel_chain]
            t_res_arr = pdata["heavy_resnums"][toxin_chain]
            hit_idx = np.where(dists_B <= contact_cutoff_A)[0]
            cset_B = {int(b_res_arr[k]) for k in hit_idx}
            cpairs = {(int(t_res_arr[idx_T[k]]), int(b_res_arr[k])) for k in hit_idx}

        if len(tox_heavy) > 0 and len(d_heavy) > 0:
            t_tree = cKDTree(tox_heavy)
            dists_D, _ = t_tree.query(d_heavy, k=1)
            n_clashes_D = int(np.sum(dists_D < clash_cutoff_A))

        contact_sets_B.append(cset_B)
        contact_pairs_AB.append(cpairs)

        # Disulfide integrity
        sg_map = {rnum: xyz for ch, rnum, xyz in pdata["sgs"] if ch == toxin_chain}
        ss_intact, ss_expected = 0, len(expected_toxin_ss or [])
        for c1, c2 in (expected_toxin_ss or []):
            if c1 in sg_map and c2 in sg_map and float(np.linalg.norm(sg_map[c1] - sg_map[c2])) <= ss_cutoff_A:
                ss_intact += 1
        ss_ok = (ss_expected == 0) or (ss_intact == ss_expected)

        # Boltz-2 confidence JSON
        conf_score = iptm = ptm = complex_plddt = np.nan
        if entry["confidence_path"] is not None:
            try:
                cj = json.loads(entry["confidence_path"].read_text())
                conf_score = float(cj.get("confidence_score", np.nan))
                iptm = float(cj.get("iptm", np.nan))
                ptm = float(cj.get("ptm", np.nan))
                complex_plddt = float(cj.get("complex_plddt", np.nan))
                if not np.isnan(complex_plddt) and complex_plddt <= 1.05:
                    complex_plddt *= 100.0
            except Exception:
                pass

        # QC Filter rules (v5 standard)
        reasons = []
        if opm_align_pairs and topo == "intracellular":
            reasons.append("intracellular")
        if len(cset_B) == 0:
            reasons.append("no_channel_contact")
        if n_clashes_B >= 10:
            reasons.append(f"severe_B_clash({n_clashes_B})")
        if n_clashes_D >= 10:
            reasons.append(f"a2d_clash({n_clashes_D})")
        if not ss_ok:
            reasons.append(f"broken_SS({ss_intact}/{ss_expected})")

        retained = 1 if not reasons else 0
        rows.append({
            "idx": idx,
            "label": entry["label"],
            "path": str(entry["path"]),
            "com_x": float(com[0]),
            "com_y": float(com[1]),
            "com_z": float(com[2]),
            "z_min": z_min,
            "z_max": z_max,
            "topology": topo,
            "n_contacts_B": len(cset_B),
            "clashes_B": n_clashes_B,
            "clashes_D": n_clashes_D,
            "ss_intact": ss_intact,
            "ss_expected": ss_expected,
            "toxin_plddt": float(np.mean(a_plddts)) if len(a_plddts) else np.nan,
            "iptm": iptm,
            "ptm": ptm,
            "confidence_score": conf_score,
            "retained": retained,
            "filter_reason": "; ".join(reasons) if reasons else "PASS",
        })

    df = pd.DataFrame(rows)
    n_all = len(df)

    # Full pairwise channel-aligned toxin RMSD & Contact-Jaccard matrices (all models)
    rmsd_all = np.full((n_all, n_all), np.nan, dtype=float)
    jaccard_all = np.zeros((n_all, n_all), dtype=float)
    for i in range(n_all):
        rmsd_all[i, i] = 0.0
        jaccard_all[i, i] = 1.0
        for j in range(i + 1, n_all):
            if len(aligned_tox_ca[i]) > 0 and len(aligned_tox_ca[i]) == len(aligned_tox_ca[j]):
                diff = aligned_tox_ca[i] - aligned_tox_ca[j]
                r = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
            else:
                r = np.nan
            rmsd_all[i, j] = rmsd_all[j, i] = r
            u = len(contact_sets_B[i] | contact_sets_B[j])
            jac = (len(contact_sets_B[i] & contact_sets_B[j]) / u) if u > 0 else 0.0
            jaccard_all[i, j] = jaccard_all[j, i] = jac

    # Convergence clustering on retained models
    ret_indices = df.index[df["retained"] == 1].tolist()
    df["cluster_id"] = 0
    df["is_selected_medoid"] = False
    selected_poses: list[dict[str, Any]] = []
    outcome = "NO_RETAINED_MODELS"
    clusters_global: list[list[int]] = []

    if ret_indices:
        sub_rmsd = rmsd_all[np.ix_(ret_indices, ret_indices)]
        sub_clusters = _greedy_medoid_clusters(np.nan_to_num(sub_rmsd, nan=999.0), threshold=rmsd_threshold)
        clusters_global = [[ret_indices[k] for k in cl] for cl in sub_clusters]

        for cid, members in enumerate(clusters_global, start=1):
            for m in members:
                df.loc[m, "cluster_id"] = cid

        n_ret = len(ret_indices)
        c1 = clusters_global[0]
        c1_frac = len(c1) / n_ret
        c1_jac = float(np.mean([jaccard_all[a, b] for idx_a, a in enumerate(c1) for b in c1[idx_a + 1:]])) if len(c1) > 1 else 1.0

        def pick_medoid(members: list[int]) -> int:
            return min(
                members,
                key=lambda m: (
                    float(np.mean([rmsd_all[m, k] for k in members])),
                    -(df.loc[m, "confidence_score"] if not np.isnan(df.loc[m, "confidence_score"]) else df.loc[m, "toxin_plddt"]),
                ),
            )

        med1 = pick_medoid(c1)
        df.loc[med1, "is_selected_medoid"] = True
        selected_poses.append({
            "cluster_id": 1,
            "role": "Primary (Cluster 1 Medoid)",
            "idx": med1,
            "label": df.loc[med1, "label"],
            "path": Path(df.loc[med1, "path"]),
            "cluster_size": len(c1),
            "cluster_fraction": c1_frac,
            "mean_jaccard": c1_jac,
            "contacts_B": sorted(contact_sets_B[med1]),
            "iptm": df.loc[med1, "iptm"],
            "toxin_plddt": df.loc[med1, "toxin_plddt"],
        })

        # Check bimodal second cluster
        c2_ok = False
        if len(clusters_global) >= 2:
            c2 = clusters_global[1]
            c2_frac = len(c2) / n_ret
            c2_jac = float(np.mean([jaccard_all[a, b] for idx_a, a in enumerate(c2) for b in c2[idx_a + 1:]])) if len(c2) > 1 else 1.0
            if len(c2) >= max(2, int(math.ceil(0.25 * n_ret))) and c2_frac >= 0.25 and c2_jac >= 0.45:
                c2_ok = True
                med2 = pick_medoid(c2)
                df.loc[med2, "is_selected_medoid"] = True
                selected_poses.append({
                    "cluster_id": 2,
                    "role": "Secondary (Cluster 2 Medoid — Bimodal)",
                    "idx": med2,
                    "label": df.loc[med2, "label"],
                    "path": Path(df.loc[med2, "path"]),
                    "cluster_size": len(c2),
                    "cluster_fraction": c2_frac,
                    "mean_jaccard": c2_jac,
                    "contacts_B": sorted(contact_sets_B[med2]),
                    "iptm": df.loc[med2, "iptm"],
                    "toxin_plddt": df.loc[med2, "toxin_plddt"],
                })

        if len(c1) >= min(4, n_ret) and c1_frac >= 0.50 and c1_jac >= 0.45:
            outcome = "CONVERGED_BIMODAL" if c2_ok else "CONVERGED_DOMINANT"
        elif c1_frac >= 0.40:
            outcome = "PARTIAL_CONVERGENCE"
        else:
            outcome = "UNCONVERGED"

    return {
        "channel_name": channel_name,
        "opm_label": opm_label,
        "opm_seq_id": opm_seq_id,
        "opm_coords": opm_coords,
        "outcome": outcome,
        "rmsd_threshold": rmsd_threshold,
        "n_total": n_all,
        "n_retained": len(ret_indices),
        "per_model_df": df,
        "rmsd_matrix": rmsd_all,
        "jaccard_matrix": jaccard_all,
        "clusters": clusters_global,
        "selected_poses": selected_poses,
    }


# =============================================================================
# 7. Plotting (Top View, Side View, Filtering, Convergence) & py3Dmol Viewer
# =============================================================================

def plot_top_and_side_views(analysis: dict[str, Any], figsize: tuple[float, float] = (12.5, 5.6)):
    """Plot OPM membrane-frame Top View (X-Y) and Side View (X-Z, bilayer z = ±15 A)."""
    import matplotlib.pyplot as plt

    df = analysis["per_model_df"]
    opm_xyz = analysis.get("opm_coords", np.zeros((0, 3)))
    ch_name = analysis.get("channel_name", "Channel")

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=figsize, dpi=150)

    # Channel background footprint
    if len(opm_xyz) > 0:
        ax_top.scatter(opm_xyz[:, 0], opm_xyz[:, 1], s=14, c="#d4d4d8", alpha=0.45, edgecolors="none", zorder=1, label=f"{ch_name} (OPM Cα)")
        ax_side.scatter(opm_xyz[:, 0], opm_xyz[:, 2], s=14, c="#d4d4d8", alpha=0.45, edgecolors="none", zorder=1)

    # Membrane bilayer band on Side View
    ax_side.axhspan(-15.0, 15.0, color="#fef3c7", alpha=0.45, zorder=0, label="Membrane bilayer (z = ±15 Å)")
    ax_side.axhline(15.0, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.8, zorder=2)
    ax_side.axhline(-15.0, color="#d97706", linestyle="--", linewidth=1.0, alpha=0.8, zorder=2)
    ax_side.text(-72, 18, "Extracellular (+z)", fontsize=8.5, color="#374151", fontweight="bold")
    ax_side.text(-72, -23, "Intracellular (−z)", fontsize=8.5, color="#6b7280")

    # Filtered-out models in gray
    rem = df[df["retained"] == 0]
    if not rem.empty:
        ax_top.scatter(rem["com_x"], rem["com_y"], s=52, c="#969696", edgecolors="#525252", linewidths=0.7, alpha=0.65, zorder=3, label=f"Filtered out ({len(rem)})")
        ax_side.scatter(rem["com_x"], rem["com_z"], s=52, c="#969696", edgecolors="#525252", linewidths=0.7, alpha=0.65, zorder=3)

    # Retained models colored by cluster
    ret = df[df["retained"] == 1]
    for cid in sorted(ret["cluster_id"].unique()):
        sub = ret[ret["cluster_id"] == cid]
        col = CLUSTER_PALETTE[(cid - 1) % len(CLUSTER_PALETTE)] if cid > 0 else "#6b7280"
        ax_top.scatter(sub["com_x"], sub["com_y"], s=68, c=col, edgecolors="#18181b", linewidths=0.8, alpha=0.90, zorder=4, label=f"Cluster {cid} (n={len(sub)})")
        ax_side.scatter(sub["com_x"], sub["com_z"], s=68, c=col, edgecolors="#18181b", linewidths=0.8, alpha=0.90, zorder=4)

    # Highlight selected medoid pose(s) with star marker
    sel = df[df["is_selected_medoid"]]
    if not sel.empty:
        ax_top.scatter(sel["com_x"], sel["com_y"], s=230, marker="*", c="#facc15", edgecolors="#18181b", linewidths=1.1, zorder=6, label="Selected pose (medoid)")
        ax_side.scatter(sel["com_x"], sel["com_z"], s=230, marker="*", c="#facc15", edgecolors="#18181b", linewidths=1.1, zorder=6)
        for _, r in sel.iterrows():
            ax_top.annotate(f"C{int(r['cluster_id'])}: {r['label']}", (r["com_x"], r["com_y"]), xytext=(6, 6), textcoords="offset points", fontsize=8, fontweight="bold", color="#18181b")
            ax_side.annotate(f"C{int(r['cluster_id'])}: {r['label']}", (r["com_x"], r["com_z"]), xytext=(6, 6), textcoords="offset points", fontsize=8, fontweight="bold", color="#18181b")

    for ax, title, xl, yl in [
        (ax_top, f"{ch_name} — Top View (Extracellular X–Y)", "X (Å)", "Y (Å)"),
        (ax_side, f"{ch_name} — Side View (Membrane X–Z)", "X (Å)", "Z (Å)"),
    ]:
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel(xl, fontsize=10)
        ax.set_ylabel(yl, fontsize=10)
        ax.set_xlim(-80, 80)
        ax.set_ylim(-80, 80)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.35)

    ax_top.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)
    ax_side.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.92)
    fig.suptitle(
        f"Outcome: {analysis['outcome']}  |  Retained: {analysis['n_retained']}/{analysis['n_total']}  |  Frame: {analysis['opm_label']}",
        fontsize=11, y=1.02, color="#1f2937",
    )
    plt.tight_layout()
    return fig


def plot_convergence_dashboard(analysis: dict[str, Any], figsize: tuple[float, float] = (14.0, 4.8)):
    """Plot 3-panel convergence dashboard: Pairwise RMSD heatmap, Contact-Jaccard heatmap, and QC/Confidence."""
    import matplotlib.pyplot as plt

    df = analysis["per_model_df"]
    rmsd = analysis["rmsd_matrix"]
    jac = analysis["jaccard_matrix"]

    # Sort models by retained desc, cluster_id asc, label asc
    order = df.sort_values(["retained", "cluster_id", "label"], ascending=[False, True, True])["idx"].tolist()
    labels = [df.loc[i, "label"] for i in order]
    rmsd_ord = rmsd[np.ix_(order, order)]
    jac_ord = jac[np.ix_(order, order)]

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=150)

    # Panel 1: Pairwise RMSD
    im0 = axes[0].imshow(rmsd_ord, cmap="magma_r", vmin=0.0, vmax=max(12.0, float(np.nanpercentile(rmsd_ord, 90)) if len(order) > 1 else 12.0))
    axes[0].set_title(f"Pairwise Toxin RMSD (Å)\n(threshold ≤ {analysis['rmsd_threshold']} Å)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(range(len(labels)))
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_xticklabels(labels, rotation=90, fontsize=7.5)
    axes[0].set_yticklabels(labels, fontsize=7.5)
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="RMSD (Å)")

    # Panel 2: Contact Jaccard
    im1 = axes[1].imshow(jac_ord, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1].set_title("Interface Contact Jaccard\n(Chain B ≤ 4.0 Å)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=90, fontsize=7.5)
    axes[1].set_yticklabels(labels, fontsize=7.5)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Jaccard")

    # Panel 3: Confidence scatter (Toxin pLDDT vs ipTM or n_contacts_B)
    has_iptm = df["iptm"].notna().any()
    ycol = "iptm" if has_iptm else "n_contacts_B"
    ylabel = "Boltz-2 ipTM" if has_iptm else "Channel B Contacting Residues"
    for _, r in df.iterrows():
        col = "#969696" if r["retained"] == 0 else CLUSTER_PALETTE[(int(r["cluster_id"]) - 1) % len(CLUSTER_PALETTE)]
        mk = "*" if r["is_selected_medoid"] else "o"
        sz = 200 if r["is_selected_medoid"] else 65
        axes[2].scatter(r["toxin_plddt"], r[ycol], c=col, marker=mk, s=sz, edgecolors="#18181b", linewidths=0.8, alpha=0.9)
        if r["is_selected_medoid"]:
            axes[2].annotate(f"C{int(r['cluster_id'])}", (r["toxin_plddt"], r[ycol]), xytext=(5, 5), textcoords="offset points", fontsize=8, fontweight="bold")
    axes[2].set_title("Model Confidence & QC", fontsize=10.5, fontweight="bold")
    axes[2].set_xlabel("Toxin Mean pLDDT", fontsize=9.5)
    axes[2].set_ylabel(ylabel, fontsize=9.5)
    axes[2].grid(True, linestyle=":", alpha=0.35)

    plt.tight_layout()
    return fig


def render_py3dmol_structure(
    structure_path: Path,
    *,
    toxin_chain: str = "A",
    channel_chain: str = "B",
    a2d_chain: str = "D",
    contacts_B: list[int] | None = None,
    color_by: str = "chain",
    show_disulfides: bool = True,
    show_glycans: bool = True,
    width: int = 920,
    height: int = 560,
):
    """Render an interactive py3Dmol view of a CaV-toxin complex or toxin monomer."""
    import py3Dmol

    p = Path(structure_path)
    fmt = "cif" if p.suffix.lower() in (".cif", ".mmcif") else "pdb"
    view = py3Dmol.view(width=width, height=height)
    view.addModel(p.read_text(), fmt)

    if color_by == "pLDDT":
        view.setStyle({"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb", "min": 50, "max": 95}}})
    else:
        view.setStyle({"chain": channel_chain}, {"cartoon": {"color": "#94a3b8", "opacity": 0.88}})
        view.setStyle({"chain": a2d_chain}, {"cartoon": {"color": "#93c5fd", "opacity": 0.65}})
        view.setStyle({"chain": toxin_chain}, {"cartoon": {"color": "#721f81"}})

    if show_disulfides:
        view.addStyle({"chain": toxin_chain, "resn": "CYS"}, {"stick": {"colorscheme": "yellowCarbon", "radius": 0.22}})
    if show_glycans:
        view.addStyle({"resn": "NAG"}, {"stick": {"colorscheme": "greenCarbon", "radius": 0.18}})
        view.addStyle({"resn": "NH2"}, {"sphere": {"color": "#f1605d", "radius": 0.35}})
    if contacts_B:
        view.addStyle({"chain": channel_chain, "resi": contacts_B}, {"stick": {"color": "#0D6E7A", "radius": 0.18}})

    view.zoomTo({"chain": toxin_chain} if contacts_B else {})
    return view
