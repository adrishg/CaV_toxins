#!/usr/bin/env python3
"""Single entrypoint for the v5 complex analysis pipeline (Stages 1 -> 2 -> 3).

Runs identically on Hive (-p high CPU nodes) or locally on Mac.
Exports compact CSVs + ONLY the 1-2 picked representative PDBs per complex!

Usage:
    python3 run_v5_pipeline.py \
        --predictions /quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/predictions \
        --out /quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5 \
        --workers 8 [--only T001__Cav1.2,T022__Cav2.2]
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v5_io import REPO_ROOT, load_config


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Run v5 complex QC, pose convergence triage, rep export, and contacts")
    ap.add_argument("--predictions", type=Path, default=Path(cfg["hive_predictions_dir"]))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / cfg["local_output_dir"])
    ap.add_argument("--opm-dir", type=Path, default=REPO_ROOT / cfg["opm_dir"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stages", default="1,2,3,4", help="Comma-separated stages to run (default 1,2,3,4)")
    ap.add_argument("--only", default="", help="Optional comma-separated complex IDs for smoke testing")
    args = ap.parse_args()

    stages = {s.strip() for s in args.stages.split(",") if s.strip()}
    out = args.out.resolve()
    d1 = out / "01_qc_and_geometry"
    d2 = out / "02_pose_convergence"
    d3 = out / "03_contacts_and_atlas"
    d4 = out / "04_representatives"
    d6 = out / "06_cross_channel_selectivity"

    fids = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    if "1" in stages:
        m1 = importlib.import_module("01_qc_and_geometry")
        m1.run_stage1(args.predictions, d1, args.opm_dir, workers=args.workers, filter_ids=fids)

    if "2" in stages:
        m2 = importlib.import_module("02_pose_convergence")
        m2.run_stage2(d1 / "model_qc_and_opm.csv", d2, d4, workers=args.workers)

    if "3" in stages:
        m3 = importlib.import_module("03_contacts_and_atlas")
        m3.run_stage3(
            d1 / "model_qc_and_opm.csv",
            d2 / "pose_convergence_summary.csv",
            d2 / "pose_model_clusters.csv",
            d3,
            workers=args.workers,
        )

    if "4" in stages:
        m4 = importlib.import_module("04_cross_channel_selectivity")
        m4.run_stage4(out, out_dir=d6, opm_dir=args.opm_dir)

    print(f"\n=== v5 pipeline finished cleanly -> {out} ===")


if __name__ == "__main__":
    main()
