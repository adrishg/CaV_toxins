#!/usr/bin/env python3
"""Production preprocessing + GPU OpenMM relaxation for Boltz-2 v5 CaV-toxin complexes -> Rosetta FlexPepDock.

End-to-end steps per complex:
1. Parse Boltz-2 v5 PDB (ATOM protein chains + HETATM glycans G* and C-term amidation AM).
2. pLDDT trim (receptor only): remove contiguous runs of CA pLDDT < plddt_cut with length >= min_run.
   Toxin (chain A) is never trimmed. Optionally drop specified receptor chains (e.g. --drop-chains D).
3. Detect disulfides via strict 1-to-1 greedy shortest-distance matching (CYS SG-SG < disulf_cut, default 2.6 A)
   so no Cys can ever be double-bonded.
4. Detect C-terminal toxin amidation (LIG AM atom N within 2.5 A of toxin C-term C):
   - In OpenMM: modeled explicitly as AMBER NHE cap (ff14SB native).
   - In FlexPepDock PDB: written as atom NT on the C-terminal toxin residue (Rosetta CTERM_AMIDATION patch).
5. Detect N-linked NAG glycans (Boltz LIG G* attached to kept receptor ASN ND2 within 2.5 A):
   - --glycans interface (default): keep glycans within glycan_cutoff A (default 6.0 A) of toxin CA.
   - --glycans all: keep all attached glycans.
   - --glycans none: drop all glycans.
   - In OpenMM: modeled explicitly via GLYCAM_06j-1 (ASN -> NLN, LIG -> 0YB without leaving O1,
     atoms C7/O7/C8 -> C2N/O2N/CME, covalent ND2-C1 bond).
   - In FlexPepDock PDB: written as HETATM NAG on receptor chain B (resseq 4001+) with LINK record to ASN ND2.
6. Run 2-stage GPU OpenMM relaxation (amber14/protein.ff14SB.xml [+ GLYCAM_06j-1.xml] + implicit/gbn2.xml):
   - Internal chain breaks split with TER (and 1-res orphans capped with temporary ACE/NME).
   - Stage 1: k_bb=10 kcal/mol/A^2 (N,CA,C,O), k_sc=2 kcal/mol/A^2 (non-CYX side chains + NAG), CYX free.
   - Stage 2: k_bb=10 kcal/mol/A^2, all side chains & NAG & CYX free.
7. Export:
   - <out_prefix>_relaxed_archival.pdb : original chain IDs (B, D, Z) with TER at all internal breaks + pLDDT B-factors.
   - <out_prefix>_fpd_input.pdb        : FlexPepDock-ready PDB (B + merged D at +3000 + kept NAGs + single TER + toxin Z,
                                         exact pLDDT B-factors, NT for amidated C-term, LINK for NAGs).
   - <out_prefix>_fix_disulf.txt       : 1-based Rosetta pose indices matching <out_prefix>_fpd_input.pdb.
   - <out_prefix>_metrics.json         : full runtime, RMSD, clash, disulfide, glycan, and amidation QC report.
"""
import argparse
import io
import json
import math
import os
import re
import time
from collections import defaultdict

import numpy as np
import openmm
from openmm import app, unit
from pdbfixer import PDBFixer
from scipy.spatial import cKDTree


VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80}

# Boltz LIG (NAG) -> GLYCAM 0YB heavy-atom rename map (O1 is the leaving hydroxyl removed on N-linkage)
BOLTZ_TO_GLYCAM = {"C7": "C2N", "O7": "O2N", "C8": "CME"}
GLYCAM_TO_PDB_NAG = {"C2N": "C7", "O2N": "O7", "CME": "C8"}
PDB_NAG_ATOM_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "N2", "O3", "O4", "O5", "O6", "O7"]
# D-amino acid PDB 3-letter codes -> mirror-symmetric L-AA templates in AMBER ff14SB
# (written back with original D-AA resname into archival + Rosetta FlexPepDock PDBs)
D_TO_L_OPENMM = {
    "DAL": "ALA", "DAR": "ARG", "DSG": "ASN", "DAS": "ASP", "DCY": "CYS",
    "DGN": "GLN", "DGL": "GLU", "DHI": "HIS", "DIL": "ILE", "DLE": "LEU",
    "DLY": "LYS", "MED": "MET", "DPN": "PHE", "DPR": "PRO", "DSN": "SER",
    "DTH": "THR", "DTR": "TRP", "DTY": "TYR", "DVA": "VAL",
}


def parse_boltz_pdb(pdb_path, pep_chain_in="A"):
    """Parse ATOM residues and HETATM ligands (Boltz 2-char chain IDs safe)."""
    residues = []
    cur_key = None
    cur_res = None
    het_groups = defaultdict(list)  # tag -> list of atom dicts

    with open(pdb_path) as f:
        for line in f:
            if line.startswith("TER"):
                cur_key = None
                continue
            if line.startswith("ATOM"):
                aname = line[12:16].strip()
                altloc = line[16]
                if altloc not in (" ", "A", "1"):
                    continue
                rname = line[17:20].strip()
                chain = line[21]
                resseq = int(line[22:26])
                icode = line[26]
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                occ = float(line[54:60]) if line[54:60].strip() else 1.0
                bfac = float(line[60:66]) if line[60:66].strip() else 0.0
                elem = line[76:78].strip() if len(line) >= 78 else ""
                if not elem:
                    elem = "".join(c for c in aname if c.isalpha())[:1]
                is_h = elem.upper() in ("H", "D") or aname.startswith("H") or (
                    len(aname) > 1 and aname[0].isdigit() and aname[1] == "H"
                )
                if is_h:
                    continue
                key = (chain, resseq, icode)
                if key != cur_key:
                    cur_key = key
                    cur_res = {
                        "orig_chain": chain,
                        "resseq": resseq,
                        "icode": icode,
                        "resname": rname,
                        "atoms": {},
                        "ca_bfac": bfac,
                    }
                    residues.append(cur_res)
                cur_res["atoms"][aname] = {
                    "name": aname,
                    "xyz": np.array([x, y, z], dtype=np.float64),
                    "occ": occ,
                    "bfac": bfac,
                    "elem": elem.upper(),
                }
                if aname == "CA":
                    cur_res["ca_bfac"] = bfac
            elif line.startswith("HETATM"):
                t = line.split()
                if len(t) < 10:
                    continue
                elem = t[-1].upper()
                if elem in ("H", "D"):
                    continue
                bfac = float(t[-2])
                occ = float(t[-3])
                xyz = np.array([float(t[-6]), float(t[-5]), float(t[-4])], dtype=np.float64)
                tag = t[-8]  # e.g. G1, G2, AM
                resname = t[-9]
                aname = line[12:16].strip()
                het_groups[(tag, resname)].append({
                    "name": aname,
                    "xyz": xyz,
                    "occ": occ,
                    "bfac": bfac,
                    "elem": elem,
                })
    return residues, het_groups


def apply_plddt_trim(residues, pep_chain_in="A", drop_chains=(), plddt_cut=50.0, min_run=10):
    """Apply receptor-only pLDDT trim (remove contiguous runs of CA pLDDT < plddt_cut of length >= min_run)."""
    drop_set = set(drop_chains)
    by_chain = defaultdict(list)
    for r in residues:
        if r["orig_chain"] in drop_set:
            continue
        by_chain[r["orig_chain"]].append(r)

    trimmed_runs = []
    trim_keys = set()
    for ch, rlist in sorted(by_chain.items()):
        if ch == pep_chain_in:
            continue
        run = []
        for r in rlist + [None]:
            if r is not None and r["ca_bfac"] < plddt_cut and (not run or r["resseq"] == run[-1]["resseq"] + 1):
                run.append(r)
            else:
                if len(run) >= min_run:
                    trimmed_runs.append({
                        "chain": ch,
                        "start": run[0]["resseq"],
                        "end": run[-1]["resseq"],
                        "length": len(run),
                        "mean_plddt": round(float(np.mean([x["ca_bfac"] for x in run])), 1),
                    })
                    for x in run:
                        trim_keys.add((x["orig_chain"], x["resseq"], x["icode"]))
                run = [r] if (r is not None and r["ca_bfac"] < plddt_cut) else []

    # Order: receptor chains sorted (B, D, ...), then peptide renamed to Z last
    kept = []
    rec_chains = sorted(ch for ch in by_chain if ch != pep_chain_in)
    for ch in rec_chains:
        for r in by_chain[ch]:
            if (r["orig_chain"], r["resseq"], r["icode"]) not in trim_keys:
                rc = dict(r)
                rc["chain"] = ch
                kept.append(rc)
    for r in by_chain[pep_chain_in]:
        rc = dict(r)
        rc["chain"] = "Z"
        kept.append(rc)

    for idx, r in enumerate(kept, start=1):
        r["prot_idx"] = idx  # 1-based protein-only index
    return kept, trimmed_runs


def detect_disulfides_1to1(residues, cutoff=2.6):
    """Strict 1-to-1 greedy shortest-distance CYS SG-SG matching (prevents double-bonded Cys!)."""
    cys = [r for r in residues if r["resname"] == "CYS" and "SG" in r["atoms"]]
    cands = []
    for i in range(len(cys)):
        for j in range(i + 1, len(cys)):
            if cys[i]["chain"] != cys[j]["chain"]:
                continue  # intra-chain disulfides only
            d = float(np.linalg.norm(cys[i]["atoms"]["SG"]["xyz"] - cys[j]["atoms"]["SG"]["xyz"]))
            if d < cutoff:
                cands.append((d, cys[i]["prot_idx"], cys[j]["prot_idx"]))
    cands.sort(key=lambda x: x[0])

    used = set()
    accepted = []
    rejected = []
    for d, i, j in cands:
        if i in used or j in used:
            rejected.append({
                "pair": f"{residues[i-1]['chain']}{residues[i-1]['resseq']}-{residues[j-1]['chain']}{residues[j-1]['resseq']}",
                "SG_SG_A": round(d, 3),
                "reason": "cys_already_paired_closer",
            })
            continue
        used.add(i)
        used.add(j)
        accepted.append((min(i, j), max(i, j), round(d, 3)))
    accepted.sort()
    return [(i, j) for i, j, _ in accepted], rejected


def detect_glycans_and_amidation(residues, het_groups, glycan_mode="interface", glycan_cutoff=6.0):
    """Link Boltz LIG G* to kept receptor ASN ND2 and LIG AM to toxin C-term C."""
    tox_ca = np.array([r["atoms"]["CA"]["xyz"] for r in residues if r["chain"] == "Z" and "CA" in r["atoms"]])
    tox_res = [r for r in residues if r["chain"] == "Z"]
    last_tox = tox_res[-1]

    asns = [r for r in residues if r["chain"] != "Z" and r["resname"] == "ASN" and "ND2" in r["atoms"]]

    glycans_audit = []
    kept_glycans = []
    amidation = None

    for (tag, resname), atom_list in sorted(het_groups.items()):
        ad = {a["name"]: a for a in atom_list}
        if tag == "AM" and "N" in ad:
            d_c = float(np.linalg.norm(ad["N"]["xyz"] - last_tox["atoms"]["C"]["xyz"]))
            if d_c < 2.5:
                amidation = {
                    "tag": tag,
                    "xyz": ad["N"]["xyz"],
                    "bfac": ad["N"]["bfac"],
                    "dist_to_C_A": round(d_c, 3),
                    "last_tox_res": f"Z{last_tox['resseq']}:{last_tox['resname']}",
                }
        elif tag.startswith(("G", "N")) and "C1" in ad and len(ad) >= 14:
            # Find nearest kept ASN ND2
            best = None
            best_d = 999.0
            for asn in asns:
                d = float(np.linalg.norm(ad["C1"]["xyz"] - asn["atoms"]["ND2"]["xyz"]))
                if d < best_d:
                    best_d = d
                    best = asn
            pts = np.array([a["xyz"] for a in atom_list])
            min_d_tox_ca = float(np.sqrt(((pts[:, None, :] - tox_ca[None, :, :]) ** 2).sum(-1)).min())
            keep = False
            if best is not None and best_d < 2.5:
                if glycan_mode == "all":
                    keep = True
                elif glycan_mode == "interface" and min_d_tox_ca < glycan_cutoff:
                    keep = True
            rec = {
                "tag": tag,
                "attached_asn": f"{best['chain']}{best['resseq']}" if best else None,
                "asn_prot_idx": best["prot_idx"] if best else None,
                "C1_ND2_A": round(best_d, 3),
                "min_dist_to_toxin_CA_A": round(min_d_tox_ca, 2),
                "kept": keep,
            }
            glycans_audit.append(rec)
            if keep:
                # Build 14-atom NAG dict (drop leaving O1)
                nag_atoms = {}
                for aname, arec in ad.items():
                    if aname == "O1":
                        continue
                    nag_atoms[aname] = arec
                rec["atoms"] = nag_atoms
                kept_glycans.append(rec)

    return kept_glycans, glycans_audit, amidation


def detect_segments(residues, cn_cutoff=2.2):
    segments, breaks = [], []
    cur = []
    for r in residues:
        if not cur:
            cur = [r]
            continue
        prev = cur[-1]
        is_break = False
        reason = None
        if r["chain"] != prev["chain"]:
            is_break = True
            reason = "chain_change"
        elif r["resseq"] != prev["resseq"] + 1:
            is_break = True
            reason = f"resseq_jump({prev['resseq']}->{r['resseq']})"
        elif "C" in prev["atoms"] and "N" in r["atoms"]:
            d_cn = float(np.linalg.norm(prev["atoms"]["C"]["xyz"] - r["atoms"]["N"]["xyz"]))
            if d_cn > cn_cutoff:
                is_break = True
                reason = f"CN_dist({d_cn:.2f}A)"
        if is_break:
            if r["chain"] == prev["chain"]:
                d_cn = float(np.linalg.norm(prev["atoms"]["C"]["xyz"] - r["atoms"]["N"]["xyz"])) if (
                    "C" in prev["atoms"] and "N" in r["atoms"]
                ) else -1.0
                breaks.append({
                    "chain": prev["chain"], "res1": prev["resseq"], "res2": r["resseq"],
                    "d_cn_A": round(d_cn, 2), "reason": reason,
                })
            segments.append(cur)
            cur = [r]
        else:
            cur.append(r)
    if cur:
        segments.append(cur)
    return segments, breaks


def make_ace_atoms(res):
    n, ca, c = res["atoms"]["N"]["xyz"], res["atoms"]["CA"]["xyz"], res["atoms"]["C"]["xyz"]
    u = n - ca; u /= np.linalg.norm(u) + 1e-12
    v = c - ca; v -= np.dot(v, u) * u
    if np.linalg.norm(v) < 1e-6:
        v = np.array([1.0, 0.0, 0.0]); v -= np.dot(v, u) * u
    v /= np.linalg.norm(v)
    c_ace = n + 1.33 * (math.cos(math.radians(59.0)) * u + math.sin(math.radians(59.0)) * v)
    ch3_ace = c_ace + 1.52 * (math.cos(math.radians(20.0)) * u - math.sin(math.radians(20.0)) * v)
    o_ace = c_ace + 1.23 * (-math.cos(math.radians(60.0)) * u + math.sin(math.radians(60.0)) * v)
    return [("CH3", ch3_ace, "C"), ("C", c_ace, "C"), ("O", o_ace, "O")]


def make_nme_atoms(res):
    ca, c = res["atoms"]["CA"]["xyz"], res["atoms"]["C"]["xyz"]
    o = res["atoms"]["O"]["xyz"] if "O" in res["atoms"] else ca + np.array([0.0, 1.0, 0.0])
    u = c - ca; u /= np.linalg.norm(u) + 1e-12
    v = c - o; v -= np.dot(v, u) * u
    if np.linalg.norm(v) < 1e-6:
        v = np.array([0.0, 1.0, 0.0]); v -= np.dot(v, u) * u
    v /= np.linalg.norm(v)
    n_nme = c + 1.33 * (math.cos(math.radians(63.0)) * u + math.sin(math.radians(63.0)) * v)
    c_nme = n_nme + 1.46 * (math.cos(math.radians(20.0)) * u - math.sin(math.radians(20.0)) * v)
    return [("N", n_nme, "N"), ("C", c_nme, "C")]


def build_openmm_pdb_string(segments, disulfide_pairs, kept_glycans, amidation):
    """Build segmented PDB for OpenMM (GLYCAM NLN/0YB for glycans, NHE for C-term amidation, ACE/NME for 1-res orphans)."""
    pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    glyc_by_asn = {g["asn_prot_idx"]: idx for idx, g in enumerate(kept_glycans)}

    # Assign temporary chain/resseq
    prot_to_seg = {}
    for seg_idx, seg in enumerate(segments):
        tch = pool[seg_idx]
        cur_num = 2 if len(seg) == 1 else 1
        for res in seg:
            prot_to_seg[res["prot_idx"]] = (tch, cur_num)
            cur_num += 1

    lines = []
    # SSBOND records
    for idx, (p1, p2) in enumerate(disulfide_pairs, start=1):
        c1, r1 = prot_to_seg[p1]
        c2, r2 = prot_to_seg[p2]
        lines.append(f"SSBOND {idx:3d} CYS {c1} {r1:4d}    CYS {c2} {r2:4d}                          1555   1555  2.05")

    openmm_res_map = []  # list of ("prot", prot_idx) | ("cap", None) | ("nhe", None) | ("glyc", glyc_idx)
    serial = 1
    for seg_idx, seg in enumerate(segments):
        tch = pool[seg_idx]
        local_idx = 1
        is_orphan = (len(seg) == 1)
        is_last_pep_seg = (seg_idx == len(segments) - 1 and seg[-1]["chain"] == "Z")

        if is_orphan:
            for aname, xyz, elem in make_ace_atoms(seg[0]):
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                lines.append(
                    f"ATOM  {serial % 100000:5d} {aname_fmt} ACE {tch}{local_idx:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}"
                )
                serial += 1
            openmm_res_map.append(("cap", None))
            local_idx += 1

        for res in seg:
            rname_out = "NLN" if res["prot_idx"] in glyc_by_asn else D_TO_L_OPENMM.get(res["resname"], res["resname"])
            for aname, arec in res["atoms"].items():
                if aname == "OXT":
                    continue
                x, y, z = arec["xyz"]
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                lines.append(
                    f"ATOM  {serial % 100000:5d} {aname_fmt} {rname_out:>3s} {tch}{local_idx:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{arec['occ']:6.2f}{arec['bfac']:6.2f}          {arec['elem']:>2s}"
                )
                serial += 1
            openmm_res_map.append(("prot", res["prot_idx"]))
            local_idx += 1

        if is_orphan:
            for aname, xyz, elem in make_nme_atoms(seg[0]):
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                lines.append(
                    f"ATOM  {serial % 100000:5d} {aname_fmt} NME {tch}{local_idx:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {elem:>2s}"
                )
                serial += 1
            openmm_res_map.append(("cap", None))
            local_idx += 1
        elif is_last_pep_seg and amidation is not None:
            # Append AMBER NHE C-terminal amide cap directly on toxin chain
            xyz = amidation["xyz"]
            lines.append(
                f"ATOM  {serial % 100000:5d}  N   NHE {tch}{local_idx:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00{amidation['bfac']:6.2f}           N"
            )
            serial += 1
            openmm_res_map.append(("nhe", None))
            local_idx += 1
        lines.append("TER")

    # Append kept glycans as separate 0YB residues (covalent ND2-C1 bond added explicitly in Topology)
    for g_idx, g in enumerate(kept_glycans):
        gch = pool[len(segments) + g_idx]
        for aname, arec in g["atoms"].items():
            ganame = BOLTZ_TO_GLYCAM.get(aname, aname)
            x, y, z = arec["xyz"]
            aname_fmt = f" {ganame:<3s}" if len(ganame) < 4 else f"{ganame:<4s}"
            lines.append(
                f"HETATM{serial % 100000:5d} {aname_fmt} 0YB {gch}{1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{arec['occ']:6.2f}{arec['bfac']:6.2f}          {arec['elem']:>2s}"
            )
            serial += 1
        openmm_res_map.append(("glyc", g_idx))
        lines.append("TER")

    lines.append("END")
    return "\n".join(lines) + "\n", openmm_res_map


def dihedral_deg(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 /= np.linalg.norm(b1) + 1e-12
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w))))


def angle_deg(p0, p1, p2):
    v1, v2 = p0 - p1, p2 - p1
    c = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def compute_metrics(ref_residues, coords_by_prot, disulfide_pairs, kept_glycans=(), glyc_coords=None):
    all_sh, by_ch, iface_sh = [], defaultdict(list), []
    pep_xyz_ref = np.array([a["xyz"] for r in ref_residues if r["chain"] == "Z" for a in r["atoms"].values()])
    iface_ids = set()
    for r in ref_residues:
        if r["chain"] == "Z":
            continue
        r_xyz = np.array([a["xyz"] for a in r["atoms"].values()])
        if float(np.sqrt(((r_xyz[:, None, :] - pep_xyz_ref[None, :, :]) ** 2).sum(-1)).min()) < 8.0:
            iface_ids.add(r["prot_idx"])

    for r in ref_residues:
        p = r["prot_idx"]
        if "CA" in r["atoms"] and "CA" in coords_by_prot[p]:
            d = float(np.linalg.norm(coords_by_prot[p]["CA"] - r["atoms"]["CA"]["xyz"]))
            all_sh.append(d)
            by_ch[r["chain"]].append(d)
            if p in iface_ids:
                iface_sh.append(d)

    def summ(arr):
        a = np.array(arr, dtype=np.float64)
        if len(a) == 0:
            return {}
        return {
            "n": int(len(a)), "rms_A": round(float(np.sqrt(np.mean(a ** 2))), 4),
            "median_A": round(float(np.median(a)), 4), "max_A": round(float(np.max(a)), 4),
            "gt_1A": int((a > 1.0).sum()), "gt_2A": int((a > 2.0).sum()),
        }

    ss_set = set()
    disulfs = []
    for p1, p2 in disulfide_pairs:
        ss_set.add((p1, p2)); ss_set.add((p2, p1))
        r1, r2 = ref_residues[p1 - 1], ref_residues[p2 - 1]
        c1, c2 = coords_by_prot[p1], coords_by_prot[p2]
        d_ss = float(np.linalg.norm(c1["SG"] - c2["SG"]))
        a1 = angle_deg(c1["CB"], c1["SG"], c2["SG"])
        a2 = angle_deg(c2["CB"], c2["SG"], c1["SG"])
        chi3 = dihedral_deg(c1["CB"], c1["SG"], c2["SG"], c2["CB"])
        disulfs.append({
            "res1": f"{r1['chain']}{r1['resseq']}", "res2": f"{r2['chain']}{r2['resseq']}",
            "SG_SG_A": round(d_ss, 3), "CB_SG_SG_deg": [round(a1, 1), round(a2, 1)],
            "abs_chi3_deg": round(abs(chi3), 1),
        })

    # Glycan linkage check
    glyc_links = []
    glyc_asn_pairs = set()
    for g_idx, g in enumerate(kept_glycans):
        asn_p = g["asn_prot_idx"]
        glyc_asn_pairs.add((asn_p, -1 - g_idx))
        glyc_asn_pairs.add((-1 - g_idx, asn_p))
        if glyc_coords and g_idx in glyc_coords and "C1" in glyc_coords[g_idx]:
            d_link = float(np.linalg.norm(coords_by_prot[asn_p]["ND2"] - glyc_coords[g_idx]["C1"]))
            glyc_links.append({"tag": g["tag"], "asn": g["attached_asn"], "ND2_C1_A": round(d_link, 3)})

    # Heavy-atom steric clashes (including kept NAGs!)
    coords, meta = [], []
    for r in ref_residues:
        p = r["prot_idx"]
        for an, xyz in coords_by_prot[p].items():
            if an == "OXT":
                continue
            el = r["atoms"][an]["elem"] if an in r["atoms"] else an[0]
            coords.append(xyz)
            meta.append((p, r["chain"], r["resseq"], an, VDW_RADII.get(el, 1.70)))
    if glyc_coords:
        for g_idx, g in enumerate(kept_glycans):
            for an, xyz in glyc_coords[g_idx].items():
                el = "".join(c for c in an if c.isalpha())[:1].upper()
                coords.append(xyz)
                meta.append((-1 - g_idx, "G", g_idx + 1, an, VDW_RADII.get(el, 1.70)))

    coords = np.array(coords, dtype=np.float64)
    tree = cKDTree(coords)
    cl = {"total_lt_2.0A": 0, "total_lt_2.5A": 0, "total_ov_0.6A": 0, "iface_ov_0.4A": 0}
    for i, j in tree.query_pairs(r=3.2):
        p1, ch1, rn1, an1, r1 = meta[i]
        p2, ch2, rn2, an2, r2 = meta[j]
        if p1 == p2:
            continue
        if ch1 == ch2 and ch1 != "G" and abs(rn1 - rn2) <= 1:
            continue
        if (p1, p2) in ss_set and an1 in ("SG", "CB") and an2 in ("SG", "CB"):
            continue
        if (p1, p2) in glyc_asn_pairs and ((an1 in ("ND2", "CG") and an2 in ("C1", "C2", "O5")) or (an2 in ("ND2", "CG") and an1 in ("C1", "C2", "O5"))):
            continue
        d = float(np.linalg.norm(coords[i] - coords[j]))
        ov = (r1 + r2) - d
        is_if = (ch1 == "Z") != (ch2 == "Z")
        if d < 2.0:
            cl["total_lt_2.0A"] += 1
        if d < 2.5:
            cl["total_lt_2.5A"] += 1
        if ov > 0.6:
            cl["total_ov_0.6A"] += 1
        if ov > 0.4 and is_if:
            cl["iface_ov_0.4A"] += 1

    return {
        "rmsd_all_CA": summ(all_sh),
        "rmsd_by_chain_CA": {c: summ(v) for c, v in sorted(by_ch.items())},
        "rmsd_iface_8A_CA": summ(iface_sh),
        "clashes": cl,
        "disulfides": disulfs,
        "glycan_links": glyc_links,
    }


def write_outputs(out_prefix, residues, segments, relaxed_prot, kept_glycans, relaxed_glyc, amidation, relaxed_nhe_xyz, disulfide_pairs):
    """Write archival PDB (TER at breaks), FlexPepDock-ready PDB (merged B(+D)+NAG + TER + Z), and exact fix_disulf.txt."""
    # 1. Archival PDB (original chains B, D, Z with TER at internal breaks)
    arch_lines = []
    serial = 1
    for seg in segments:
        for res in seg:
            p = res["prot_idx"]
            for aname, arec in res["atoms"].items():
                if aname == "OXT" or aname not in relaxed_prot[p]:
                    continue
                x, y, z = relaxed_prot[p][aname]
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                arch_lines.append(
                    f"ATOM  {serial % 100000:5d} {aname_fmt} {res['resname']:>3s} {res['chain']}{res['resseq']:4d}{res['icode']}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}{arec['occ']:6.2f}{arec['bfac']:6.2f}          {arec['elem']:>2s}"
                )
                serial += 1
            if amidation is not None and res is residues[-1] and relaxed_nhe_xyz is not None:
                x, y, z = relaxed_nhe_xyz
                arch_lines.append(
                    f"ATOM  {serial % 100000:5d}  NT  {res['resname']:>3s} {res['chain']}{res['resseq']:4d}{res['icode']}   "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{amidation['bfac']:6.2f}           N"
                )
                serial += 1
        arch_lines.append("TER")
    for g_idx, g in enumerate(kept_glycans):
        gres = 4001 + g_idx
        for aname in PDB_NAG_ATOM_ORDER:
            if aname not in relaxed_glyc[g_idx]:
                continue
            x, y, z = relaxed_glyc[g_idx][aname]
            bfac = g["atoms"][aname]["bfac"] if aname in g["atoms"] else 50.0
            el = "".join(c for c in aname if c.isalpha())[:1].upper()
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            arch_lines.append(
                f"HETATM{serial % 100000:5d} {aname_fmt} NAG B{gres:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}          {el:>2s}"
            )
            serial += 1
        arch_lines.append("TER")
    arch_lines.append("END")
    arch_path = f"{out_prefix}_relaxed_archival.pdb"
    with open(arch_path, "w") as f:
        f.write("\n".join(arch_lines) + "\n")

    # 2. FlexPepDock-ready PDB:
    #    - LINK records for any kept NAGs
    #    - All receptor residues merged into chain B (B native resseq, D offset +3000), NO internal TER inside B
    #    - Any kept NAGs written on chain B (resseq 4001+) BEFORE the single TER separating receptor and peptide Z
    #    - Peptide chain Z last (with atom NT on last residue if C-term amidated)
    fpd_lines = []
    # Map prot_idx -> final Rosetta 1-based pose index
    prot_to_fpd_pose = {}
    asn_fpd_num = {}

    rec_res = [r for r in residues if r["chain"] != "Z"]
    pep_res = [r for r in residues if r["chain"] == "Z"]

    # Precompute residue numbers for LINK records
    for r in rec_res:
        out_rn = r["resseq"] if r["chain"] == "B" else (r["resseq"] + 3000)
        asn_fpd_num[r["prot_idx"]] = out_rn

    for g_idx, g in enumerate(kept_glycans):
        asn_rn = asn_fpd_num[g["asn_prot_idx"]]
        nag_rn = 4001 + g_idx
        fpd_lines.append(
            f"LINK         ND2 ASN B{asn_rn:4d}                 C1  NAG B{nag_rn:4d}     1555   1555  1.45"
        )

    serial = 1
    fpd_pose_idx = 0
    for r in rec_res:
        fpd_pose_idx += 1
        p = r["prot_idx"]
        prot_to_fpd_pose[p] = fpd_pose_idx
        out_rn = asn_fpd_num[p]
        for aname, arec in r["atoms"].items():
            if aname == "OXT" or aname not in relaxed_prot[p]:
                continue
            x, y, z = relaxed_prot[p][aname]
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            fpd_lines.append(
                f"ATOM  {serial % 100000:5d} {aname_fmt} {r['resname']:>3s} B{out_rn:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{arec['occ']:6.2f}{arec['bfac']:6.2f}          {arec['elem']:>2s}"
            )
            serial += 1

    # Kept NAGs appended as part of receptor (before peptide Z)
    if kept_glycans:
        fpd_lines.append("TER")
        for g_idx, g in enumerate(kept_glycans):
            fpd_pose_idx += 1
            nag_rn = 4001 + g_idx
            for aname in PDB_NAG_ATOM_ORDER:
                if aname not in relaxed_glyc[g_idx]:
                    continue
                x, y, z = relaxed_glyc[g_idx][aname]
                bfac = g["atoms"][aname]["bfac"] if aname in g["atoms"] else 50.0
                el = "".join(c for c in aname if c.isalpha())[:1].upper()
                aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
                fpd_lines.append(
                    f"HETATM{serial % 100000:5d} {aname_fmt} NAG B{nag_rn:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}          {el:>2s}"
                )
                serial += 1
            fpd_lines.append("TER")
    else:
        fpd_lines.append("TER")

    for r in pep_res:
        fpd_pose_idx += 1
        p = r["prot_idx"]
        prot_to_fpd_pose[p] = fpd_pose_idx
        for aname, arec in r["atoms"].items():
            if aname == "OXT" or aname not in relaxed_prot[p]:
                continue
            x, y, z = relaxed_prot[p][aname]
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            fpd_lines.append(
                f"ATOM  {serial % 100000:5d} {aname_fmt} {r['resname']:>3s} Z{r['resseq']:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{arec['occ']:6.2f}{arec['bfac']:6.2f}          {arec['elem']:>2s}"
            )
            serial += 1
        if amidation is not None and r is pep_res[-1] and relaxed_nhe_xyz is not None:
            x, y, z = relaxed_nhe_xyz
            fpd_lines.append(
                f"ATOM  {serial % 100000:5d}  NT  {r['resname']:>3s} Z{r['resseq']:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{amidation['bfac']:6.2f}           N"
            )
            serial += 1
    fpd_lines.append("TER")
    fpd_lines.append("END")

    fpd_path = f"{out_prefix}_fpd_input.pdb"
    with open(fpd_path, "w") as f:
        f.write("\n".join(fpd_lines) + "\n")

    # 3. Exact fix_disulf.txt matching fpd_input.pdb pose numbering
    dis_path = f"{out_prefix}_fix_disulf.txt"
    with open(dis_path, "w") as f:
        for p1, p2 in disulfide_pairs:
            f.write(f"{prot_to_fpd_pose[p1]} {prot_to_fpd_pose[p2]}\n")

    return arch_path, fpd_path, dis_path


def run_pipeline(args):
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_prefix)), exist_ok=True)

    raw_res, het_groups = parse_boltz_pdb(args.input, pep_chain_in=args.pep_chain_in)
    drop_chains = [c.strip() for c in args.drop_chains.split(",") if c.strip()]
    residues, trimmed_runs = apply_plddt_trim(
        raw_res, pep_chain_in=args.pep_chain_in, drop_chains=drop_chains,
        plddt_cut=args.plddt_cut, min_run=args.min_run,
    )
    # Normalize Boltz UNK stub (N,CA,C,O,CB) -> ALA so OpenMM & Rosetta can parameterize it, and record it
    unk_mapped = []
    for r in residues:
        if r["resname"] == "UNK":
            unk_mapped.append(f"{r['chain']}{r['resseq']}")
            r["resname"] = "ALA"
    if unk_mapped:
        print(f"  [INFO] Mapped UNK residue(s) -> ALA: {unk_mapped}")

    disulfide_pairs, rejected_ss = detect_disulfides_1to1(residues, cutoff=args.disulf_cut)
    if getattr(args, "force_disulf", ""):
        res_lookup = {(r["chain"], r["resseq"]): r for r in residues}
        used_ss = {p for pair in disulfide_pairs for p in pair}
        for spec in [s.strip() for s in args.force_disulf.split(",") if s.strip()]:
            a_str, b_str = [x.strip() for x in spec.split("-")]
            c1, r1 = a_str.split(":")[0], int(a_str.split(":")[1])
            c2, r2 = b_str.split(":")[0], int(b_str.split(":")[1])
            if c1 == args.pep_chain_in:
                c1 = "Z"
            if c2 == args.pep_chain_in:
                c2 = "Z"
            res1, res2 = res_lookup.get((c1, r1)), res_lookup.get((c2, r2))
            if res1 is None or res2 is None:
                raise ValueError(f"--force-disulf pair {spec} not found in kept residues")
            if res1["resname"] != "CYS" or res2["resname"] != "CYS":
                raise ValueError(f"--force-disulf pair {spec} is not CYS-CYS ({res1['resname']}-{res2['resname']})")
            p1, p2 = min(res1["prot_idx"], res2["prot_idx"]), max(res1["prot_idx"], res2["prot_idx"])
            if (p1, p2) in disulfide_pairs:
                continue
            if p1 in used_ss or p2 in used_ss:
                raise ValueError(f"--force-disulf pair {spec} conflicts with an already paired Cys")
            d0 = float(np.linalg.norm(res1["atoms"]["SG"]["xyz"] - res2["atoms"]["SG"]["xyz"]))
            disulfide_pairs.append((p1, p2))
            used_ss.update((p1, p2))
            print(f"  [FORCE_DISULF] Added explicit S-S {c1}:{r1}-{c2}:{r2} (prot_idx {p1}-{p2}, init SG-SG={d0:.2f} A)")
        disulfide_pairs.sort()
    kept_glycans, glycans_audit, amidation = detect_glycans_and_amidation(
        residues, het_groups, glycan_mode=args.glycans, glycan_cutoff=args.glycan_cutoff,
    )
    segments, breaks = detect_segments(residues, cn_cutoff=2.2)

    print(
        f"[INFO] {os.path.basename(args.input)} -> kept {len(residues)} prot res "
        f"({len(segments)} segs, {len(breaks)} breaks), {len(disulfide_pairs)} disulfides (rejected {len(rejected_ss)}), "
        f"{len(kept_glycans)}/{len(glycans_audit)} NAGs kept, amidation={amidation is not None}"
    )
    if rejected_ss:
        print(f"  [DISULF_1TO1] Rejected ambiguous CYS pairs: {rejected_ss}")

    # Baseline metrics
    in_prot_coords = {r["prot_idx"]: {an: a["xyz"] for an, a in r["atoms"].items()} for r in residues}
    in_glyc_coords = {i: {an: a["xyz"] for an, a in g["atoms"].items()} for i, g in enumerate(kept_glycans)}
    metrics_before = compute_metrics(residues, in_prot_coords, disulfide_pairs, kept_glycans, in_glyc_coords)

    # Build segmented PDB for OpenMM
    t_prep0 = time.perf_counter()
    seg_pdb_str, openmm_res_map = build_openmm_pdb_string(segments, disulfide_pairs, kept_glycans, amidation)

    fixer = PDBFixer(pdbfile=io.StringIO(seg_pdb_str))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    # Prevent PDBFixer from adding OXT to an amidated C-terminal residue (bonded to NHE),
    # to residues preceding NLN or HYP (non-standard residue names), or to NLN/HYP/0YB/NHE/ACE/NME
    topo_res_pre = list(fixer.topology.residues())
    nhe_idx = next((i for i, (k, _) in enumerate(openmm_res_map) if k == "nhe"), None)
    if nhe_idx is not None:
        prev_res = topo_res_pre[nhe_idx - 1]
        fixer.missingTerminals.pop(prev_res, None)
        fixer.missingTerminals.pop(topo_res_pre[nhe_idx], None)
    glyc_asn_set = {g["asn_prot_idx"] for g in kept_glycans}
    hyp_prot_set = {r["prot_idx"] for r in residues if r["resname"] == "HYP"}
    nonstd_prot_set = glyc_asn_set | hyp_prot_set
    for i, (k, v) in enumerate(openmm_res_map):
        if k in ("glyc", "cap"):
            fixer.missingTerminals.pop(topo_res_pre[i], None)
            fixer.missingAtoms.pop(topo_res_pre[i], None)
        elif k == "prot" and v in nonstd_prot_set:
            fixer.missingTerminals.pop(topo_res_pre[i], None)
            fixer.missingAtoms.pop(topo_res_pre[i], None)
            if i > 0 and topo_res_pre[i - 1].chain == topo_res_pre[i].chain:
                fixer.missingTerminals.pop(topo_res_pre[i - 1], None)
    fixer.addMissingAtoms()

    topo_res = list(fixer.topology.residues())
    if len(topo_res) != len(openmm_res_map):
        raise RuntimeError(f"OpenMM residue count mismatch: {len(topo_res)} vs {len(openmm_res_map)}")

    # Ensure covalent peptide bond between amidated C-term residue C and NHE N
    if nhe_idx is not None:
        r_prev = topo_res[nhe_idx - 1]
        r_nhe = topo_res[nhe_idx]
        c_atom = next(a for a in r_prev.atoms() if a.name == "C")
        n_atom = next(a for a in r_nhe.atoms() if a.name == "N")
        has_bond = any((b[0] == c_atom and b[1] == n_atom) or (b[1] == c_atom and b[0] == n_atom) for b in fixer.topology.bonds())
        if not has_bond:
            fixer.topology.addBond(c_atom, n_atom)

    prot_to_topo = {val: idx for idx, (kind, val) in enumerate(openmm_res_map) if kind == "prot"}
    glyc_to_topo = {val: idx for idx, (kind, val) in enumerate(openmm_res_map) if kind == "glyc"}

    # Enforce exact 1-to-1 disulfide bonds (remove any unwanted auto-detected SG-SG first!)
    target_ss = set(disulfide_pairs)
    # OpenMM Topology bonds are stored in topology._bonds; rebuild cleanly if any spurious SG-SG exists
    existing_ss = set()
    spurious_bonds = []
    for b in fixer.topology.bonds():
        a1, a2 = b[0], b[1]
        if a1.name == "SG" and a2.name == "SG":
            k1, v1 = openmm_res_map[a1.residue.index]
            k2, v2 = openmm_res_map[a2.residue.index]
            if k1 == "prot" and k2 == "prot":
                pair = (min(v1, v2), max(v1, v2))
                if pair in target_ss:
                    existing_ss.add(pair)
                else:
                    spurious_bonds.append(b)
    if spurious_bonds:
        fixer.topology._bonds = [b for b in fixer.topology._bonds if b not in set(spurious_bonds)]
        print(f"  [INFO] Removed {len(spurious_bonds)} spurious auto-detected SG-SG bonds")

    for p1, p2 in disulfide_pairs:
        if (p1, p2) not in existing_ss:
            sg1 = next(a for a in topo_res[prot_to_topo[p1]].atoms() if a.name == "SG")
            sg2 = next(a for a in topo_res[prot_to_topo[p2]].atoms() if a.name == "SG")
            fixer.topology.addBond(sg1, sg2)

    # Add covalent NLN.ND2 -- 0YB.C1 bonds, internal heavy-atom bonds for NLN & 0YB
    # (OpenMM PDBFile only auto-bonds standard 20 AA names), and NLN peptide bonds!
    NLN_BONDS = [("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "CG"), ("CG", "OD1"), ("CG", "ND2")]
    GLY_0YB_BONDS = [
        ("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("C5", "O5"), ("O5", "C1"),
        ("C5", "C6"), ("C6", "O6"), ("C4", "O4"), ("C3", "O3"),
        ("C2", "N2"), ("N2", "C2N"), ("C2N", "O2N"), ("C2N", "CME"),
    ]
    existing_bonds = {(b[0], b[1]) for b in fixer.topology.bonds()} | {(b[1], b[0]) for b in fixer.topology.bonds()}
    def add_bond_safe(a1, a2):
        if a1 is not None and a2 is not None and (a1, a2) not in existing_bonds:
            fixer.topology.addBond(a1, a2)
            existing_bonds.add((a1, a2))
            existing_bonds.add((a2, a1))

    for g_idx, g in enumerate(kept_glycans):
        asn_topo_idx = prot_to_topo[g["asn_prot_idx"]]
        r_asn = topo_res[asn_topo_idx]
        r_gly = topo_res[glyc_to_topo[g_idx]]
        asn_map = {a.name: a for a in r_asn.atoms()}
        gly_map = {a.name: a for a in r_gly.atoms()}
        for u, v in NLN_BONDS:
            add_bond_safe(asn_map.get(u), asn_map.get(v))
        for u, v in GLY_0YB_BONDS:
            add_bond_safe(gly_map.get(u), gly_map.get(v))
        add_bond_safe(asn_map.get("ND2"), gly_map.get("C1"))
        # Peptide bond with previous residue in same chain
        if asn_topo_idx > 0 and topo_res[asn_topo_idx - 1].chain == r_asn.chain:
            c_prev = next((a for a in topo_res[asn_topo_idx - 1].atoms() if a.name == "C"), None)
            add_bond_safe(c_prev, asn_map.get("N"))
        # Peptide bond with next residue in same chain
        if asn_topo_idx + 1 < len(topo_res) and topo_res[asn_topo_idx + 1].chain == r_asn.chain:
            n_next = next((a for a in topo_res[asn_topo_idx + 1].atoms() if a.name == "N"), None)
            add_bond_safe(asn_map.get("C"), n_next)

    # Add internal heavy-atom bonds and peptide bonds for HYP (4-hydroxyproline)
    HYP_BONDS = [
        ("N", "CD"), ("N", "CA"), ("CD", "CG"), ("CG", "OD1"),
        ("CG", "CB"), ("CB", "CA"), ("CA", "C"), ("C", "O"),
    ]
    for hyp_p in hyp_prot_set:
        h_idx = prot_to_topo[hyp_p]
        r_hyp = topo_res[h_idx]
        h_map = {a.name: a for a in r_hyp.atoms()}
        for u, v in HYP_BONDS:
            add_bond_safe(h_map.get(u), h_map.get(v))
        if h_idx > 0 and topo_res[h_idx - 1].chain == r_hyp.chain:
            c_prev = next((a for a in topo_res[h_idx - 1].atoms() if a.name == "C"), None)
            add_bond_safe(c_prev, h_map.get("N"))
        if h_idx + 1 < len(topo_res) and topo_res[h_idx + 1].chain == r_hyp.chain:
            n_next = next((a for a in topo_res[h_idx + 1].atoms() if a.name == "N"), None)
            add_bond_safe(h_map.get("C"), n_next)

    # Load force fields (strip unused GLYCAM ACX template to avoid ACE/ACX ambiguity on 1-res orphan caps)
    # Note: glycam-hydrogens.xml also provides hydrogen definitions for 4-hydroxyproline (HYP).
    ff_files = ["amber14/protein.ff14SB.xml"]
    if kept_glycans or hyp_prot_set:
        glycam_path = os.path.join(os.path.dirname(app.__file__), "data", "amber14", "GLYCAM_06j-1.xml")
        glycam_xml = re.sub(r'<Residue[^>]*name="ACX"[^>]*>.*?</Residue>', "", open(glycam_path).read(), flags=re.S)
        ff_files.append(io.StringIO(glycam_xml))
        app.Modeller.loadHydrogenDefinitions("glycam-hydrogens.xml")
    if args.solvent == "gbn2":
        ff_files.append("implicit/gbn2.xml")
    elif args.solvent == "obc2":
        ff_files.append("implicit/obc2.xml")
    forcefield = app.ForceField(*ff_files)

    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.addHydrogens(forcefield, pH=7.0)
    t_prep = time.perf_counter() - t_prep0
    print(f"[INFO] Prep + addHydrogens: {t_prep:.2f} s; total atoms (with H) = {modeller.topology.getNumAtoms()}")

    # Build System
    t_sys0 = time.perf_counter()
    sys_kwargs = {"constraints": app.HBonds, "rigidWater": True}
    if args.solvent in ("gbn2", "obc2"):
        sys_kwargs["implicitSolventKappa"] = 1.274 / unit.nanometer
    if args.cutoff_nm > 0:
        sys_kwargs["nonbondedMethod"] = app.CutoffNonPeriodic
        sys_kwargs["nonbondedCutoff"] = args.cutoff_nm * unit.nanometer
    else:
        sys_kwargs["nonbondedMethod"] = app.NoCutoff

    system = forcefield.createSystem(modeller.topology, **sys_kwargs)

    # Harmonic positional restraints (backbone k_bb, non-CYX sidechains & NAG k_sc1 in Stage 1, 0 in Stage 2)
    cyx_set = {p for pair in disulfide_pairs for p in pair}
    bb_atoms = {"N", "CA", "C", "O"}

    r_bb = openmm.CustomExternalForce("0.5 * k_bb * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)")
    r_bb.addGlobalParameter("k_bb", 0.0)
    for pnm in ("x0", "y0", "z0"):
        r_bb.addPerParticleParameter(pnm)

    r_sc = openmm.CustomExternalForce("0.5 * k_sc * ((x - x0)^2 + (y - y0)^2 + (z - z0)^2)")
    r_sc.addGlobalParameter("k_sc", 0.0)
    for pnm in ("x0", "y0", "z0"):
        r_sc.addPerParticleParameter(pnm)

    pos_nm = modeller.positions.value_in_unit(unit.nanometer)
    for atom in modeller.topology.atoms():
        if atom.element is None or atom.element.symbol == "H":
            continue
        kind, val = openmm_res_map[atom.residue.index]
        if kind == "cap":
            continue
        x0, y0, z0 = pos_nm[atom.index]
        if kind == "prot":
            if atom.name in bb_atoms:
                r_bb.addParticle(atom.index, [x0, y0, z0])
            elif atom.name != "OXT" and val not in cyx_set:
                r_sc.addParticle(atom.index, [x0, y0, z0])
        elif kind in ("glyc", "nhe"):
            r_sc.addParticle(atom.index, [x0, y0, z0])

    system.addForce(r_bb)
    system.addForce(r_sc)

    integrator = openmm.LangevinMiddleIntegrator(300 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picoseconds)
    platform = openmm.Platform.getPlatformByName(args.platform)
    props = {"Precision": "mixed"} if args.platform == "CUDA" else {}
    sim = app.Simulation(modeller.topology, system, integrator, platform, props)
    sim.context.setPositions(modeller.positions)
    t_sys = time.perf_counter() - t_sys0

    KCAL_A2_TO_KJ_NM2 = 418.4
    e0 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    # Stage 1
    t_s1 = time.perf_counter()
    sim.context.setParameter("k_bb", args.k_bb * KCAL_A2_TO_KJ_NM2)
    sim.context.setParameter("k_sc", args.k_sc1 * KCAL_A2_TO_KJ_NM2)
    sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=2000)
    e1 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    t_s1 = time.perf_counter() - t_s1

    # Stage 2
    t_s2 = time.perf_counter()
    sim.context.setParameter("k_bb", args.k_bb * KCAL_A2_TO_KJ_NM2)
    sim.context.setParameter("k_sc", 0.0)
    sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=5000)
    e2 = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    t_s2 = time.perf_counter() - t_s2

    pos_A = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)

    relaxed_prot = defaultdict(dict)
    relaxed_glyc = defaultdict(dict)
    relaxed_nhe_xyz = None
    for atom in modeller.topology.atoms():
        if atom.element is None or atom.element.symbol == "H":
            continue
        kind, val = openmm_res_map[atom.residue.index]
        xyz = np.array(pos_A[atom.index], dtype=np.float64)
        if kind == "prot":
            relaxed_prot[val][atom.name] = xyz
        elif kind == "glyc":
            pdb_an = GLYCAM_TO_PDB_NAG.get(atom.name, atom.name)
            relaxed_glyc[val][pdb_an] = xyz
        elif kind == "nhe" and atom.name == "N":
            relaxed_nhe_xyz = xyz

    # Check D-amino acid CA chirality preservation before vs after relaxation
    d_aa_audit = []
    for r in residues:
        if r["resname"] in D_TO_L_OPENMM:
            p_id = r["prot_idx"]
            def _chiral_vol(cmap):
                if not all(k in cmap for k in ("N", "CA", "C", "CB")):
                    return 0.0
                return float(np.dot(cmap["N"] - cmap["CA"], np.cross(cmap["C"] - cmap["CA"], cmap["CB"] - cmap["CA"])))
            v_in = _chiral_vol(in_prot_coords[p_id])
            v_out = _chiral_vol(relaxed_prot[p_id])
            d_aa_audit.append({
                "res": f"{r['chain']}{r['resseq']}:{r['resname']}",
                "vol_before": round(v_in, 3), "vol_after": round(v_out, 3),
                "preserved": bool((v_in * v_out) > 0),
            })
            print(f"  [D-AA QC] {r['chain']}{r['resseq']}:{r['resname']} chiral_vol: {v_in:+.3f} -> {v_out:+.3f} (preserved={(v_in * v_out) > 0})")

    arch_path, fpd_path, dis_path = write_outputs(
        args.out_prefix, residues, segments, relaxed_prot, kept_glycans,
        relaxed_glyc, amidation, relaxed_nhe_xyz, disulfide_pairs,
    )
    t_total = time.perf_counter() - t0

    metrics_after = compute_metrics(residues, relaxed_prot, disulfide_pairs, kept_glycans, relaxed_glyc)
    report = {
        "input": args.input,
        "outputs": {"archival_pdb": arch_path, "fpd_input_pdb": fpd_path, "fix_disulf": dis_path},
        "options": {
            "plddt_cut": args.plddt_cut, "min_run": args.min_run, "drop_chains": drop_chains,
            "glycans_mode": args.glycans, "glycan_cutoff_A": args.glycan_cutoff,
            "solvent": args.solvent, "k_bb": args.k_bb, "k_sc1": args.k_sc1, "platform": args.platform,
        },
        "trimmed_runs": trimmed_runs,
        "breaks": breaks,
        "rejected_disulfides": rejected_ss,
        "glycans_audit": [{k: v for k, v in g.items() if k != "atoms"} for g in glycans_audit],
        "amidation": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in amidation.items()} if amidation else None,
        "unk_mapped_to_ala": unk_mapped,
        "hyp_residues": [f"{residues[p-1]['chain']}{residues[p-1]['resseq']}" for p in sorted(hyp_prot_set)],
        "runtime_sec": {
            "prep_H": round(t_prep, 2), "sys_ctx": round(t_sys, 2),
            "stage1": round(t_s1, 2), "stage2": round(t_s2, 2), "total_wall": round(t_total, 2),
        },
        "energies_kJ_mol": {"initial": round(e0, 1), "stage1": round(e1, 1), "stage2": round(e2, 1)},
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
    }
    json_path = f"{args.out_prefix}_metrics.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    ss_a = [d["SG_SG_A"] for d in metrics_after["disulfides"]]
    print(
        f"[DONE] {t_total:.2f} s (GPU min {t_s1+t_s2:.2f} s) | E: {e0:.0f} -> {e2:.0f} kJ/mol | "
        f"CA RMSD={metrics_after['rmsd_all_CA']['rms_A']:.3f}A (max {metrics_after['rmsd_all_CA']['max_A']:.2f}A) | "
        f"clashes(<2/<2.5/ov0.6/if0.4): {metrics_before['clashes']['total_lt_2.0A']}/{metrics_before['clashes']['total_lt_2.5A']}/{metrics_before['clashes']['total_ov_0.6A']}/{metrics_before['clashes']['iface_ov_0.4A']} -> "
        f"{metrics_after['clashes']['total_lt_2.0A']}/{metrics_after['clashes']['total_lt_2.5A']}/{metrics_after['clashes']['total_ov_0.6A']}/{metrics_after['clashes']['iface_ov_0.4A']} | "
        f"SS=[{min(ss_a):.3f},{max(ss_a):.3f}]A (n={len(ss_a)}) | NAG_links={metrics_after['glycan_links']}"
    )


def main():
    p = argparse.ArgumentParser(description="Boltz-2 v5 -> OpenMM GPU Relax -> Rosetta FlexPepDock prep")
    p.add_argument("--input", required=True)
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--pep-chain-in", default="A")
    p.add_argument("--drop-chains", default="", help="Comma-separated receptor chains to drop (e.g. D)")
    p.add_argument("--plddt-cut", type=float, default=50.0)
    p.add_argument("--min-run", type=int, default=10)
    p.add_argument("--disulf-cut", type=float, default=2.6)
    p.add_argument("--force-disulf", default="", help="Comma-separated forced CYS pairs, e.g. Z:1-Z:15,Z:6-Z:11")
    p.add_argument("--glycans", default="interface", choices=["interface", "all", "none"])
    p.add_argument("--glycan-cutoff", type=float, default=6.0)
    p.add_argument("--solvent", default="gbn2", choices=["gbn2", "obc2", "vacuum"])
    p.add_argument("--cutoff-nm", type=float, default=2.0)
    p.add_argument("--k-bb", type=float, default=10.0)
    p.add_argument("--k-sc1", type=float, default=2.0)
    p.add_argument("--platform", default="CUDA", choices=["CUDA", "CPU"])
    args = p.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
