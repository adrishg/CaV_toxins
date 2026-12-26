#!/bin/bash
#SBATCH --job-name=v5-analysis
#SBATCH --account=genome-center-grp
#SBATCH --partition=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5/logs/v5-analysis-%j.out
#SBATCH --error=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5/logs/v5-analysis-%j.err
#
# Run full v5 complex QC, pose convergence triage, representative PDB export (1-2/complex),
# and 4 A B/D interface contacts on a Hive CPU node (-p high).
#
# Usage:
#   sbatch run_v5_hive.sh [predictions_dir] [out_dir] [optional --only T001__Cav1.2,...]

export PATH=/quobyte/yarovoygrp/ahgz/mamba_envs/envs/boltz2_cu12_clean/bin:$PATH
set -euo pipefail

REPO=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/CaV_toxins
PRED="${1:-/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/predictions}"
OUT="${2:-/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5}"
EXTRA="${3:-}"

mkdir -p "$OUT/logs" "$OUT/00_registry"
echo "=== v5 Complex Analysis on Hive ==="
echo "Predictions : $PRED"
echo "Output      : $OUT"
echo "Host        : $(hostname) | CPUs: ${SLURM_CPUS_PER_TASK:-8} | $(date)"

python3 "$REPO/scripts/chainA_pipeline/03_build_registry.py" \
    --out "$OUT/00_registry/chainA_qc_master.csv"

python3 "$REPO/scripts/v5_analysis/run_v5_pipeline.py" \
    --predictions "$PRED" \
    --out "$OUT" \
    --opm-dir "$REPO/data/opm" \
    --workers "${SLURM_CPUS_PER_TASK:-8}" \
    $EXTRA

echo "=== Finished v5 analysis at $(date) ==="
