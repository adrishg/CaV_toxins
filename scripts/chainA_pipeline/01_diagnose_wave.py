#!/usr/bin/env python3
"""Diagnose convergence, structured-core RMSD, medoid selection, and disulfide
(SG-SG) contact frequencies for any Boltz2 chain-A toxin-only wave directory.

Usage:
    python3 01_diagnose_wave.py <wave_dir> [--out <results.csv>]

Handles both single-chain toxins (chain A) and heterodimers (e.g. A + B),
detecting both intra-chain and inter-chain SG-SG contacts across all models.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    """Superimpose P onto Q (Nx3) and return CA RMSD in Angstroms."""
    if len(P) < 3:
        return float("nan")
    p_c = P - P.mean(axis=0)
    q_c = Q - Q.mean(axis=0)
    H = p_c.T @ q_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    diff = p_c @ R.T - q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def parse_pdb_chainA(path: Path):
    """Return chain-A CA coords/pLDDTs, residue keys, all chains present, and all Cys SG atoms."""
    ca_A: list[tuple[int, np.ndarray, float]] = []
    seen_A: set[int] = set()
    chains: set[str] = set()
    sgs: list[tuple[str, int, np.ndarray]] = []
    for line in path.read_text().splitlines():
        if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
            continue
        aname = line[12:16].strip()
        rname = line[17:20].strip()
        ch = line[21].strip()
        if not ch:
            continue
        try:
            rnum = int(line[22:26])
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            bfac = float(line[60:66])
        except ValueError:
            continue
        if aname == "CA":
            chains.add(ch)
            if ch == "A" and rnum not in seen_A:
                seen_A.add(rnum)
                ca_A.append((rnum, np.array([x, y, z], dtype=float), bfac))
        if rname == "CYS" and aname == "SG":
            sgs.append((ch, rnum, np.array([x, y, z], dtype=float)))
    ca_A.sort(key=lambda t: t[0])
    # Auto-scale pLDDT to 0-100 if stored in 0-1
    plddts = np.array([t[2] for t in ca_A], dtype=float)
    if len(plddts) and plddts.max() <= 1.05:
        plddts = plddts * 100.0
    coords = np.array([t[1] for t in ca_A], dtype=float) if ca_A else np.zeros((0, 3))
    resnums = [t[0] for t in ca_A]
    return resnums, coords, plddts, sorted(chains), sgs


def cluster_2A(coords_list: list[np.ndarray], idx_mask: list[int]):
    """Compute pairwise RMSD on idx_mask, largest 2.0 A cluster fraction, mean RMSD, and medoid index."""
    n = len(coords_list)
    if n == 0 or len(idx_mask) < 3:
        return 0, 0.0, float("nan"), 0
    sub = [c[idx_mask] for c in coords_list]
    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            r = kabsch_rmsd(sub[i], sub[j])
            mat[i, j] = mat[j, i] = r
    # Largest neighbor set within 2.0 A (medoid-centered cluster)
    best_i, best_members = 0, [0]
    for i in range(n):
        members = [j for j in range(n) if mat[i, j] <= 2.0]
        if len(members) > len(best_members):
            best_i, best_members = i, members
    # Medoid inside best cluster
    med = min(best_members, key=lambda i: float(np.mean([mat[i, j] for j in best_members])))
    if len(best_members) > 1:
        pair_vals = [mat[a, b] for idx_a, a in enumerate(best_members) for b in best_members[idx_a + 1:]]
        mean_rmsd = float(np.mean(pair_vals))
    else:
        mean_rmsd = 0.0
    return len(best_members), len(best_members) / n, mean_rmsd, med


def discover_targets(wave_dir: Path) -> dict[str, list[Path]]:
    """Find all target -> sorted model PDB lists inside wave_dir."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(wave_dir.rglob("*_model_*.pdb")):
        if "predictions" in p.parts:
            target = p.parent.name
        else:
            target = p.parent.name
        groups[target].append(p)
    # Sort models numerically by _model_N
    def mnum(path: Path) -> int:
        m = re.search(r"_model_(\d+)\.pdb$", path.name)
        return int(m.group(1)) if m else -1
    return {k: sorted(v, key=mnum) for k, v in sorted(groups.items())}


def classify_run(full_frac: float, cys_frac: float, hi_frac: float, mean_pl: float, core_pl: float) -> str:
    if full_frac >= 0.80 and mean_pl >= 75.0:
        return "CONVERGED_FULL"
    if max(cys_frac, hi_frac) >= 0.80 and max(mean_pl, core_pl) >= 70.0:
        return "CONVERGED_CORE"
    if max(full_frac, cys_frac, hi_frac) >= 0.60 and max(mean_pl, core_pl) >= 65.0:
        return "CONDITIONAL_CORE"
    return "ITERATE_SS"


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnose chain-A toxin convergence & SG-SG pairing")
    ap.add_argument("wave_dir", type=Path, help="Wave directory containing Boltz2 chain-A results")
    ap.add_argument("--out", type=Path, default=None, help="Output CSV path (default: <wave_dir>/chainA_diagnostics.csv)")
    args = ap.parse_args()

    wave_dir = args.wave_dir.resolve()
    out_csv = args.out or (wave_dir / "chainA_diagnostics.csv")
    targets = discover_targets(wave_dir)
    if not targets:
        raise SystemExit(f"No *_model_*.pdb files found under {wave_dir}")

    rows = []
    for target, pdbs in targets.items():
        parsed = [parse_pdb_chainA(p) for p in pdbs]
        ref_res = parsed[0][0]
        L = len(ref_res)
        # Keep only models with identical chain-A length
        valid = [(p, d) for p, d in zip(pdbs, parsed) if len(d[0]) == L and L >= 3]
        if not valid:
            continue
        v_pdbs = [p for p, _ in valid]
        coords_list = [d[1] for _, d in valid]
        pl_mat = np.array([d[2] for _, d in valid], dtype=float)
        mean_pl_per_res = pl_mat.mean(axis=0)
        mean_pl = float(pl_mat.mean())
        chains = valid[0][1][3]

        # Full chain A
        full_n, full_frac, full_rmsd, full_med = cluster_2A(coords_list, list(range(L)))

        # Cys-span core on chain A
        cys_A = sorted({r for ch, r, _ in valid[0][1][4] if ch == "A"})
        if len(cys_A) >= 2:
            c0, c1 = cys_A[0], cys_A[-1]
            cys_idx = [i for i, r in enumerate(ref_res) if c0 <= r <= c1]
            cys_span = f"{c0}-{c1}"
        else:
            cys_idx, cys_span = [], "none"
        cys_n, cys_frac, cys_rmsd, cys_med = cluster_2A(coords_list, cys_idx)

        # High-confidence pLDDT >= 75 core
        hi_idx = [i for i, v in enumerate(mean_pl_per_res) if v >= 75.0]
        hi_n, hi_frac, hi_rmsd, hi_med = cluster_2A(coords_list, hi_idx)
        core_pl = float(mean_pl_per_res[hi_idx].mean()) if hi_idx else (
            float(mean_pl_per_res[cys_idx].mean()) if cys_idx else mean_pl
        )

        # SG-SG contact frequencies (< 3.5 A) across all chains (detects intra-A and interchain A-B!)
        sg_counts: Counter = Counter()
        sg_dists: dict[tuple, list[float]] = defaultdict(list)
        for _, d in valid:
            sgs = d[4]
            for i in range(len(sgs)):
                for j in range(i + 1, len(sgs)):
                    dist = float(np.linalg.norm(sgs[i][2] - sgs[j][2]))
                    if dist < 3.5:
                        pair = tuple(sorted([(sgs[i][0], sgs[i][1]), (sgs[j][0], sgs[j][1])]))
                        sg_counts[pair] += 1
                        sg_dists[pair].append(dist)
        n_v = len(valid)
        sg_summary = "; ".join(
            f"{a[0]}{a[1]}-{b[0]}{b[1]}:{cnt}/{n_v}({np.median(sg_dists[(a,b)]):.2f}A)"
            for (a, b), cnt in sg_counts.most_common()
            if cnt >= max(3, int(0.2 * n_v))
        )

        # Pick best medoid (full if full converged, else core)
        med_idx = full_med if full_frac >= 0.80 else (hi_med if len(hi_idx) >= 5 else cys_med)
        status = classify_run(full_frac, cys_frac, hi_frac, mean_pl, core_pl)

        row = {
            "target": target,
            "status": status,
            "n_models": n_v,
            "chains": "+".join(chains),
            "len_A": L,
            "mean_pLDDT": round(mean_pl, 1),
            "core_pLDDT": round(core_pl, 1),
            "full_2A": f"{full_n}/{n_v} ({full_frac:.2f})",
            "full_rmsd_A": round(full_rmsd, 2) if not math.isnan(full_rmsd) else "",
            "cys_span": cys_span,
            "cys_2A": f"{cys_n}/{n_v} ({cys_frac:.2f})" if cys_idx else "n/a",
            "cys_rmsd_A": round(cys_rmsd, 2) if cys_idx and not math.isnan(cys_rmsd) else "",
            "hi75_n": f"{len(hi_idx)}/{L}",
            "hi75_2A": f"{hi_n}/{n_v} ({hi_frac:.2f})" if len(hi_idx) >= 3 else "n/a",
            "hi75_rmsd_A": round(hi_rmsd, 2) if len(hi_idx) >= 3 and not math.isnan(hi_rmsd) else "",
            "medoid_pdb": str(v_pdbs[med_idx]),
            "sg_contacts_lt3p5A": sg_summary or "none",
        }
        rows.append(row)
        print(
            f"[{status:16s}] {target:14s} | n={n_v:2d} lenA={L:3d} pL={mean_pl:4.1f} | "
            f"full={row['full_2A']} cys={row['cys_2A']} hi75={row['hi75_2A']} | SS: {sg_summary[:90]}"
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} diagnostics -> {out_csv}")


if __name__ == "__main__":
    main()
