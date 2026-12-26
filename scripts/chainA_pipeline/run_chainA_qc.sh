#!/bin/bash
#SBATCH --job-name=chainA-qc
#SBATCH --account=genome-center-grp
#SBATCH --partition=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/chainAs/pipeline/logs/chainA-qc-%j.out
#SBATCH --error=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/chainAs/pipeline/logs/chainA-qc-%j.err
#
# Run chain-A convergence + SG-SG disulfide diagnostics on any wave directory.
# Usage:
#   sbatch /quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/chainAs/pipeline/run_chainA_qc.sh \
#       /quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/chainAs/wave16_tiny_2026-11-24

export PATH=/quobyte/yarovoygrp/ahgz/mamba_envs/envs/boltz2_cu12_clean/bin:$PATH
set -euo pipefail

WAVE_DIR="${1:?Usage: sbatch run_chainA_qc.sh <wave_dir> [out_csv]}"
OUT_CSV="${2:-$WAVE_DIR/chainA_diagnostics.csv}"
PIPE=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/chainAs/pipeline
REGISTRY=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5/00_registry/chainA_qc_master.csv

mkdir -p "$PIPE/logs" "$(dirname "$REGISTRY")"
echo "=== Chain-A QC Pipeline ==="
echo "Wave : $WAVE_DIR | Out: $OUT_CSV | Host: $(hostname) | $(date)"

python3 "$PIPE/01_diagnose_wave.py" "$WAVE_DIR" --out "$OUT_CSV"
python3 "$PIPE/03_build_registry.py" --out "$REGISTRY"

echo "Done at $(date)"
