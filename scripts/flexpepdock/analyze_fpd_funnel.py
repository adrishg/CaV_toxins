#!/usr/bin/env python3
"""Merge FlexPepDock chunk scorefiles, apply Mateos-2023 ASBS ranking (top 10% total_score -> best I_sc),
and extract top-K PDBs from binary silent files.
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np
import pandas as pd


def load_scores(dock_dir):
    files = sorted(glob.glob(os.path.join(dock_dir, "chunk_*", "score_*.sc")))
    rows = []
    cols = None
    for fpath in files:
        chunk_dir = os.path.dirname(fpath)
        silent_files = glob.glob(os.path.join(chunk_dir, "decoys_*.silent"))
        silent = silent_files[0] if silent_files else ""
        with open(fpath) as f:
            for line in f:
                if not line.startswith("SCORE:"):
                    continue
                parts = line.split()
                if parts[1] == "total_score":
                    cols = parts[1:]
                    continue
                if cols and len(parts[1:]) == len(cols):
                    rec = {}
                    for k, v in zip(cols, parts[1:]):
                        if k == "description":
                            rec[k] = v
                        else:
                            try:
                                rec[k] = float(v)
                            except ValueError:
                                rec[k] = v
                    rec["silent_file"] = silent
                    rows.append(rec)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dock-dir", required=True)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--extract-pdbs", action="store_true")
    p.add_argument("--has-glycans", action="store_true")
    args = p.parse_args()

    df = load_scores(args.dock_dir)
    if df.empty:
        print(f"No scores found in {args.dock_dir}", file=sys.stderr)
        sys.exit(1)

    df.to_csv(os.path.join(args.dock_dir, "all_scores_merged.csv"), index=False)

    # ASBS (Mateos & Yarov-Yarovoy 2023): top 10% by total_score, then rank by I_sc
    n_tot = len(df)
    n_top10 = max(1, int(round(0.10 * n_tot)))
    top10 = df.nsmallest(n_top10, "total_score").sort_values("I_sc", ascending=True).reset_index(drop=True)
    top10.to_csv(os.path.join(args.dock_dir, "asbs_top10pct_by_Isc.csv"), index=False)

    best_asbs = top10.iloc[0]
    best_tot = df.nsmallest(1, "total_score").iloc[0]
    best_isc = df.nsmallest(1, "I_sc").iloc[0]

    print(f"Total poses: {n_tot} | Top-10% ASBS pool: {n_top10}")
    print(f"  Best ASBS (top10% total -> best I_sc): {best_asbs['description']} | total={best_asbs['total_score']:.2f} I_sc={best_asbs['I_sc']:.2f} rmsCA={best_asbs.get('rmsCA', np.nan):.2f}A rmsBB_if={best_asbs.get('rmsBB_CAPRI_if', np.nan):.2f}A")
    print(f"  Best total_score overall:             {best_tot['description']} | total={best_tot['total_score']:.2f} I_sc={best_tot['I_sc']:.2f} rmsCA={best_tot.get('rmsCA', np.nan):.2f}A")
    print(f"  Best I_sc overall:                    {best_isc['description']} | total={best_isc['total_score']:.2f} I_sc={best_isc['I_sc']:.2f} rmsCA={best_isc.get('rmsCA', np.nan):.2f}A")
    print(f"  Top-10 ASBS rmsCA median={top10.head(10)['rmsCA'].median():.2f}A, I_sc median={top10.head(10)['I_sc'].median():.2f}, total_score median={top10.head(10)['total_score'].median():.2f}")

    if args.extract_pdbs:
        out_pdb_dir = os.path.join(args.dock_dir, "top_asbs_pdbs")
        os.makedirs(out_pdb_dir, exist_ok=True)
        ros_main = "/quobyte/yarovoygrp/ahgz/apps/rosetta/rosetta_2024_371/main"
        ext_bin = f"{ros_main}/source/bin/extract_pdbs.linuxgccrelease"
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = (
            f"/quobyte/yarovoygrp/ahgz/mamba_envs/envs/bioadri/lib:"
            f"{ros_main}/source/build/src/release/linux/6.5/64/x86/gcc/13.2/default:"
            f"{ros_main}/source/build/external/release/linux/6.5/64/x86/gcc/13.2/default"
        )
        sel = top10.head(args.top_k)
        for sf, grp in sel.groupby("silent_file"):
            tags = list(grp["description"])
            cmd = [
                ext_bin, "-database", f"{ros_main}/database",
                "-in:file:silent", sf,
                "-in:file:silent_struct_type", "binary",
                "-in:file:tags", *tags,
                "-out:path:pdb", out_pdb_dir,
            ]
            if args.has_glycans:
                cmd += ["-include_sugars", "-alternate_3_letter_codes", "pdb_sugar"]
            subprocess.run(cmd, env=env, cwd=out_pdb_dir, check=True, stdout=subprocess.DEVNULL)
        print(f"Extracted top {len(sel)} ASBS PDBs into {out_pdb_dir}")


if __name__ == "__main__":
    main()
