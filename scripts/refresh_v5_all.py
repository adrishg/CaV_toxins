#!/usr/bin/env python3
"""Master local refresh orchestrator for CaV_toxins v5 analysis, figures,
ChimeraX sessions, and pre-executed Jupyter dashboards.

Run this anytime after pulling fresh v5 outputs from Hive to rebuild everything
cleanly in dependency order:
  0. (Optional --sync-hive) Pull compact CSVs + representative PDBs via sync_from_hive.sh
  1. Stage 4: Cross-channel pose comparison & 10-channel structure-based selectivity
     (scripts/v5_analysis/04_cross_channel_selectivity.py)
  2. Full v5 publication figure suite: flowcharts + overview + per-channel audit &
     converged 1-dot plots + selectivity & all-32 multi-channel overlay grids
     (scripts/v5_plotting/make_v5_figures.py)
  3. Per-channel & cross-channel ChimeraX sessions (.cxc + .cxs, lighting soft & flat,
     OPM hidden as #1, beige alpha1 /B, #b7a5de lavender alpha2delta /D, magma toxins)
     (scripts/v5_plotting/make_chimerax_sessions.py)
  4. Re-execute Jupyter dashboards (01 through 06) so every notebook has fresh inline plots

Examples:
    # Full local rebuild (Stage 4 + all figures + all ChimeraX .cxs + all dashboards)
    python3 scripts/refresh_v5_all.py

    # Pull latest from Hive first, then rebuild everything
    python3 scripts/refresh_v5_all.py --sync-hive

    # Fast refresh: only Stage 4 + figures (skip ChimeraX and notebook execution)
    python3 scripts/refresh_v5_all.py --skip-chimerax --skip-notebooks

    # Only rebuild ChimeraX sessions (e.g. for Cav2.2 and Cav3.1)
    python3 scripts/refresh_v5_all.py --only chimerax --chimerax-channels Cav2.2,Cav3.1
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DASHBOARD_NOTEBOOKS = [
    "01_pipeline_walkthrough_toxin_first_and_convergence.ipynb",
    "02_all_models_analysis_dashboard.ipynb",
    "03_converged_poses_dashboard.ipynb",
    "04_workload_and_modeling_flowcharts.ipynb",
    "05_cross_channel_selectivity_dashboard.ipynb",
    "06_same_toxin_across_channels.ipynb",
]


def _run(cmd: list[str], label: str, extra_env: dict[str, str] | None = None) -> None:
    t0 = time.time()
    print(f"\n{'=' * 72}\n[RUN] {label}\n      {' '.join(cmd)}\n{'=' * 72}", flush=True)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    if extra_env:
        env.update(extra_env)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    dt = time.time() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({label}) with exit code {res.returncode} after {dt:.1f}s")
    print(f"[OK]  {label} finished in {dt:.1f}s", flush=True)


def print_status(v5_out: Path | None = None) -> dict[str, int]:
    """Print a compact live inventory of current v5 CSVs, figures, and ChimeraX sessions."""
    import pandas as pd

    v5 = (v5_out or (REPO_ROOT / "outputs" / "v5")).resolve()
    qc_p = v5 / "01_qc_and_geometry" / "model_qc_and_opm.csv"
    conv_p = v5 / "02_pose_convergence" / "pose_convergence_summary.csv"
    rep_p = v5 / "04_representatives" / "representatives_manifest.csv"
    sel_p = v5 / "06_cross_channel_selectivity" / "selectivity_pose_summary.csv"
    pair_p = v5 / "06_cross_channel_selectivity" / "cross_channel_pose_comparison.csv"
    fig_dir = v5 / "05_figures"
    cx_dir = v5 / "07_chimerax_sessions"

    stats = {
        "models_total": len(pd.read_csv(qc_p)) if qc_p.exists() else 0,
        "complexes_total": len(pd.read_csv(conv_p)) if conv_p.exists() else 0,
        "converged_poses": int(pd.read_csv(rep_p)["triage_outcome"].isin(["DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"]).sum()) if rep_p.exists() else 0,
        "rep_pdbs": len(list((v5 / "04_representatives").glob("*.pdb"))) if (v5 / "04_representatives").exists() else 0,
        "selectivity_poses": len(pd.read_csv(sel_p)) if sel_p.exists() else 0,
        "cross_channel_pairs": len(pd.read_csv(pair_p)) if pair_p.exists() else 0,
        "figures_png": len(list(fig_dir.rglob("*.png"))) if fig_dir.exists() else 0,
        "chimerax_cxs": len(list(cx_dir.rglob("*.cxs"))) if cx_dir.exists() else 0,
    }
    print("=== Current CaV_toxins v5 Inventory ===")
    for k, v in stats.items():
        print(f"  {k:22s}: {v:,}")
    return stats


def refresh_all(
    *,
    sync_hive: bool = False,
    run_stage4: bool = True,
    run_figures: bool = True,
    run_chimerax: bool = True,
    run_notebooks: bool = True,
    chimerax_channels: str = "",
    chimerax_also_flat: bool = True,
    chimerax_cross_channel: str = "T106,T095,T091",
    v5_out: Path | None = None,
) -> dict[str, int]:
    py = sys.executable
    v5 = (v5_out or (REPO_ROOT / "outputs" / "v5")).resolve()

    if sync_hive:
        _run(["bash", str(REPO_ROOT / "scripts" / "sync_from_hive.sh")], "Step 0: Sync compact CSVs & rep PDBs from Hive")

    if run_stage4:
        _run(
            [py, str(REPO_ROOT / "scripts" / "v5_analysis" / "04_cross_channel_selectivity.py"), "--v5-out", str(v5)],
            "Step 1: Stage 4 Cross-Channel & Selectivity Analysis",
        )

    if run_figures:
        _run(
            [py, str(REPO_ROOT / "scripts" / "v5_plotting" / "make_v5_figures.py"), "--v5-out", str(v5)],
            "Step 2: Full v5 Figures (Flowcharts + Overview + Channels + Selectivity)",
        )

    if run_chimerax:
        cx_cmd = [
            py, str(REPO_ROOT / "scripts" / "v5_plotting" / "make_chimerax_sessions.py"),
            "--v5-out", str(v5),
            "--cross-channel", chimerax_cross_channel,
        ]
        if chimerax_channels.strip():
            cx_cmd += ["--channels", chimerax_channels.strip()]
        if not chimerax_also_flat:
            cx_cmd += ["--no-flat"]
        _run(cx_cmd, "Step 3: Build ChimeraX .cxc + .cxs Sessions (OPM-aligned)")

    if run_notebooks:
        nb_dir = REPO_ROOT / "notebooks"
        for nb_name in DASHBOARD_NOTEBOOKS:
            nb_path = nb_dir / nb_name
            if not nb_path.exists():
                continue
            _run(
                ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", str(nb_path)],
                f"Step 4: Execute Dashboard {nb_name}",
            )

    print("\n=== Refresh Complete ===")
    return print_status(v5)


def main() -> None:
    ap = argparse.ArgumentParser(description="Master local refresh for CaV_toxins v5 analysis, figures, ChimeraX, and notebooks")
    ap.add_argument("--v5-out", type=Path, default=REPO_ROOT / "outputs" / "v5")
    ap.add_argument("--sync-hive", action="store_true", help="Pull latest compact CSVs & rep PDBs from Hive first")
    ap.add_argument("--only", default="", help="Run ONLY comma-separated steps from: stage4,figures,chimerax,notebooks")
    ap.add_argument("--skip-stage4", action="store_true")
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--skip-chimerax", action="store_true")
    ap.add_argument("--skip-notebooks", action="store_true")
    ap.add_argument("--chimerax-channels", default="", help="Optional channel subset for ChimeraX (e.g. Cav2.2,Cav3.1)")
    ap.add_argument("--chimerax-no-flat", action="store_true", help="Skip _flat.cxs copies (build lighting soft only)")
    ap.add_argument("--chimerax-cross-channel", default="T106,T095,T091", help="Comma-separated toxin IDs for cross-channel .cxs")
    ap.add_argument("--status", action="store_true", help="Print current inventory only without running anything")
    args = ap.parse_args()

    if args.status:
        print_status(args.v5_out)
        return

    only = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    if only:
        r_s4 = "stage4" in only
        r_fig = "figures" in only
        r_cx = "chimerax" in only
        r_nb = "notebooks" in only
    else:
        r_s4 = not args.skip_stage4
        r_fig = not args.skip_figures
        r_cx = not args.skip_chimerax
        r_nb = not args.skip_notebooks

    refresh_all(
        sync_hive=args.sync_hive,
        run_stage4=r_s4,
        run_figures=r_fig,
        run_chimerax=r_cx,
        run_notebooks=r_nb,
        chimerax_channels=args.chimerax_channels,
        chimerax_also_flat=not args.chimerax_no_flat,
        chimerax_cross_channel=args.chimerax_cross_channel,
        v5_out=args.v5_out,
    )


if __name__ == "__main__":
    main()
