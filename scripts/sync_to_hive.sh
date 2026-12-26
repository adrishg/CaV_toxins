#!/bin/bash
# Push repo code, config, 2026-11-24 master CSVs, and OPM references to Hive
# in clean single-connection rsync calls.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
HIVE_HOST="${HIVE_HOST:-hive}"
HIVE_REPO="/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/CaV_toxins"
HIVE_CHAINA_PIPE="/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/chainAs/pipeline"

ssh "$HIVE_HOST" "mkdir -p '$HIVE_REPO' '$HIVE_CHAINA_PIPE/logs' /quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5/logs"

rsync -av --delete \
    --exclude='.git/' \
    --exclude='outputs/' \
    --exclude='__pycache__/' \
    --exclude='.DS_Store' \
    "$REPO/" "${HIVE_HOST}:${HIVE_REPO}/"

rsync -av \
    "$REPO/scripts/chainA_pipeline/" "${HIVE_HOST}:${HIVE_CHAINA_PIPE}/"

echo "Synced repo -> ${HIVE_HOST}:${HIVE_REPO} and ${HIVE_CHAINA_PIPE}"
