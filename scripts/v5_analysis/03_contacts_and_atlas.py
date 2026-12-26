#!/usr/bin/env python3
"""Stage 3: 4.0 A interface contacts (channel alpha1 chain B & modeled alpha2delta
chain D separately), structural region assignment (Pore vs VSD I-IV), and unified
paper-facing v5_atlas_master_table.csv (cleanly separating 122 peptides vs 2 CRISP/CAP).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from v5_io import REPO_ROOT, load_config, load_master_lookup, parse_pdb_fast


def _load_region_annotator(config_path: Path) -> dict[str, list[tuple[str, str, int, int]]]:
    data = json.loads(config_path.read_text())
    out: dict[str, list[tuple[str, str, int, int]]] = {}
    for ch, info in data.get("channels", {}).items():
        segs = []
        for s in info.get("segments", []):
            segs.append((s["name"], s["kind"], int(s["range"][0]), int(s["range"][1])))
        out[ch] = segs
    return out


def _annotate_b_residue(resnum: int, segs: list[tuple[str, str, int, int]]) -> str:
    """Assign a chain-B residue to VSD-I..IV or Pore (with +/- 20 aa extracellular loop padding)."""
    best = None
    best_dist = 25
    for name, kind, lo, hi in segs:
        if lo <= resnum <= hi:
            d = 0
        elif resnum < lo:
            d = lo - resnum
        else:
            d = resnum - hi
        if d < best_dist:
            best_dist = d
            rep = name.split("-")[0]  # I, II, III, IV
            if kind == "pore" or name.endswith(("S5", "S6")):
                best = f"Pore-{rep}"
            else:
                best = f"VSD-{rep}"
    return best or "Other/Linker"


def _contacts_for_complex(
    cid: str,
    cluster_models: list[dict[str, Any]],
    segs: list[tuple[str, str, int, int]],
    cutoff: float,
    tmcore_new_to_old: dict[int, int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute residue contact frequencies on chain B and chain D across cluster-1 (or retained) models."""
    b_counts: Counter = Counter()
    d_counts: Counter = Counter()
    region_counts: Counter = Counter()
    n_models = len(cluster_models)
    tox_chains = [c for c in str(cluster_models[0]["toxin_chains"]).split("+") if c]
    n_d_present = 0

    for row in cluster_models:
        parsed = parse_pdb_fast(Path(row["pdb_path"]))
        tox_parts = [parsed["heavy_coords"][c] for c in tox_chains if c in parsed["heavy_coords"]]
        if not tox_parts:
            continue
        tox_xyz = np.vstack(tox_parts)
        tree = cKDTree(tox_xyz)

        # Chain B contacts (remap __tmCore back to canonical full-length numbering when map provided!)
        if "B" in parsed["heavy_coords"]:
            dists, _ = tree.query(parsed["heavy_coords"]["B"], k=1)
            hit_idx = np.where(dists <= cutoff)[0]
            raw_res = {parsed["heavy_resnums"]["B"][i] for i in hit_idx}
            if tmcore_new_to_old is not None:
                hit_res = sorted({tmcore_new_to_old[r] for r in raw_res if r in tmcore_new_to_old})
            else:
                hit_res = sorted(raw_res)
            for r in hit_res:
                b_counts[r] += 1
                region_counts[_annotate_b_residue(r, segs)] += 1

        # Chain D (alpha2delta) contacts
        if "D" in parsed["heavy_coords"]:
            n_d_present += 1
            dists_d, _ = tree.query(parsed["heavy_coords"]["D"], k=1)
            hit_idx_d = np.where(dists_d <= cutoff)[0]
            hit_res_d = sorted({parsed["heavy_resnums"]["D"][i] for i in hit_idx_d})
            for r in hit_res_d:
                d_counts[r] += 1

    # Dominant predicted region on channel B
    pore_hits = sum(v for k, v in region_counts.items() if k.startswith("Pore-"))
    vsd_hits = {k: v for k, v in region_counts.items() if k.startswith("VSD-")}
    tot_reg = pore_hits + sum(vsd_hits.values())
    if tot_reg == 0:
        pred_region = "Other/Linker"
    elif pore_hits >= sum(vsd_hits.values()):
        pred_region = "Pore"
    else:
        pred_region = max(vsd_hits, key=vsd_hits.get)

    # Top persistent contacts (>= 50% of scored models)
    top_b = [f"B{r}({cnt}/{n_models})" for r, cnt in b_counts.most_common(12) if cnt >= max(1, int(0.5 * n_models))]
    top_d = [f"D{r}({cnt}/{n_d_present})" for r, cnt in d_counts.most_common(8) if n_d_present and cnt >= max(1, int(0.5 * n_d_present))]

    detail_rows = []
    for r, cnt in b_counts.most_common():
        detail_rows.append({
            "complex_id": cid, "partner_chain": "B", "resnum": r,
            "region": _annotate_b_residue(r, segs),
            "n_models_hit": cnt, "n_models_scored": n_models,
            "contact_freq": round(cnt / max(1, n_models), 3),
        })
    for r, cnt in d_counts.most_common():
        detail_rows.append({
            "complex_id": cid, "partner_chain": "D", "resnum": r,
            "region": "alpha2delta",
            "n_models_hit": cnt, "n_models_scored": n_d_present,
            "contact_freq": round(cnt / max(1, n_d_present), 3),
        })

    summary = {
        "complex_id": cid,
        "n_models_contact_scored": n_models,
        "predicted_structural_region": pred_region,
        "n_persistent_B_contacts": len(top_b),
        "top_B_contacts": "; ".join(top_b),
        "n_persistent_D_contacts": len(top_d),
        "touches_alpha2delta_persistent": int(len(top_d) > 0),
        "top_D_contacts": "; ".join(top_d),
    }
    return summary, detail_rows


def run_stage3(
    qc_csv: Path,
    conv_summary_csv: Path,
    conv_models_csv: Path,
    out_dir: Path,
    workers: int = 4,
) -> pd.DataFrame:
    cfg = load_config()
    cutoff = float(cfg["pose_clustering"]["contact_cutoff_A"])
    reg_map = _load_region_annotator(REPO_ROOT / "config" / "channel_core_alignment.json")

    qc = pd.read_csv(qc_csv)
    conv_sum = pd.read_csv(conv_summary_csv)
    conv_mod = pd.read_csv(conv_models_csv)
    rank_cols = [c for c in ["cluster_rank_3A", "selected_cluster_rank"] if c in conv_mod.columns]
    merged = qc.merge(conv_mod[["complex_id", "seed"] + rank_cols], on=["complex_id", "seed"], how="left")

    # Load optional __tmCore -> canonical full-length residue maps
    tmcore_maps: dict[str, dict[int, int]] = {}
    tm_dir = REPO_ROOT / "config" / "tmcore_maps"
    if tm_dir.exists():
        for mp in tm_dir.glob("*_tmCore_resmap.json"):
            mdata = json.loads(mp.read_text())
            ch_k = str(mdata.get("channel", mp.name.split("_")[0]))
            tmcore_maps[ch_k] = {int(k): int(v) for k, v in mdata.get("new_to_old", {}).items()}

    tasks = []
    for cid, g in merged.groupby("complex_id", sort=True):
        # Score selected winning cluster-1 retained models (global, local-refit, or site-COM), else all retained, else all
        rank_col = "selected_cluster_rank" if "selected_cluster_rank" in g.columns else "cluster_rank_3A"
        c1 = g[(g["retained"] == 1) & (g[rank_col] == 1)]
        if c1.empty:
            c1 = g[(g["retained"] == 1) & (g["cluster_rank_3A"] == 1)]
        if c1.empty:
            c1 = g[g["retained"] == 1]
        if c1.empty:
            c1 = g
        ch = str(c1.iloc[0]["channel"])
        rmap = tmcore_maps.get(ch) if "__tmCore" in str(cid) else None
        tasks.append((cid, c1.to_dict("records"), reg_map.get(ch, []), cutoff, rmap))

    summaries, details = [], []
    if workers <= 1:
        for cid, recs, segs, cut, rmap in tasks:
            s, d = _contacts_for_complex(cid, recs, segs, cut, rmap)
            summaries.append(s)
            details.extend(d)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_contacts_for_complex, cid, recs, segs, cut, rmap) for cid, recs, segs, cut, rmap in tasks]
            for fut in as_completed(futs):
                s, d = fut.result()
                summaries.append(s)
                details.extend(d)

    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum = pd.DataFrame(summaries).sort_values("complex_id").reset_index(drop=True)
    df_det = pd.DataFrame(details).sort_values(["complex_id", "partner_chain", "contact_freq"], ascending=[True, True, False]).reset_index(drop=True)
    df_sum.to_csv(out_dir / "interface_contacts_summary.csv", index=False)
    df_det.to_csv(out_dir / "interface_contacts_detail.csv", index=False)

    # Unified paper-facing master atlas table (Stage 1 QC + Stage 2 Triage + Stage 3 Contacts)
    qc_sum = pd.read_csv(qc_csv.parent / "complex_qc_summary.csv")
    atlas = (
        conv_sum
        .merge(
            qc_sum[[
                "complex_id", "retained_fraction", "topo_pass_fraction",
                "clash_B_pass_fraction", "clash_D_pass_fraction",
                "full_a2d_pass_fraction", "d_only_sticky_fraction", "ss_pass_fraction",
                "has_alpha2delta_D", "mean_iptm", "mean_chain_AB_iptm", "retained_mean_chain_AB_iptm",
                "mean_chain_B_to_A_iptm", "retained_mean_chain_B_to_A_iptm", "mean_chain_AD_iptm",
                "mean_complex_ipde", "mean_toxin_plddt", "median_opm_z_A",
                "min_dist_D_median_A", "touches_alpha2delta_frac",
            ]],
            on="complex_id", how="left",
        )
        .merge(df_sum, on="complex_id", how="left")
        .sort_values(["entity_group", "complex_id"])
        .reset_index(drop=True)
    )
    atlas.to_csv(out_dir / "v5_atlas_master_table.csv", index=False)
    print(f"[Stage 3] Computed 4.0 A contacts for {len(df_sum)} complexes -> {out_dir}")
    print(f"[Stage 3] Master atlas table: {len(atlas)} rows ({(atlas['entity_group']=='peptide').sum()} peptide, {(atlas['entity_group']=='CRISP_CAP').sum()} CRISP_CAP)")
    return atlas


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Interface contacts (B & D) + v5 master atlas")
    ap.add_argument("--qc-csv", type=Path, required=True)
    ap.add_argument("--conv-summary", type=Path, required=True)
    ap.add_argument("--conv-models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    run_stage3(args.qc_csv, args.conv_summary, args.conv_models, args.out, workers=args.workers)


if __name__ == "__main__":
    main()
