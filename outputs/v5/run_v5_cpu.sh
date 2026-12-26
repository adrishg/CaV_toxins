#!/bin/bash
#SBATCH --job-name=v5-analysis-regaware
#SBATCH --account=genome-center-grp
#SBATCH --partition=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5/logs/v5-analysis-%j.out
#SBATCH --error=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5/logs/v5-analysis-%j.err

set -euo pipefail
PY=/quobyte/yarovoygrp/ahgz/mamba_envs/envs/boltz2_cu12_clean/bin/python
REPO=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/CaV_toxins
OUT=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5
PRED=/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/predictions

echo "Starting v5 pipeline (Stages 1,2,3,4) on $(hostname) at $(date)"
$PY "$REPO/scripts/v5_analysis/run_v5_pipeline.py" \
    --predictions "$PRED" \
    --out "$OUT" \
    --opm-dir "$REPO/data/opm" \
    --workers 16 \
    --stages 1,2,3,4
echo "Finished cleanly at $(date)"
