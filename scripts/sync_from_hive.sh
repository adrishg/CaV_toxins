#!/bin/bash
# Pull ONLY compact v5 analysis CSVs + the 1-2 picked representative PDBs per complex
# from Hive into local outputs/v5/ (leaves gigabytes of raw seed PDBs on Hive!).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
HIVE_HOST="${HIVE_HOST:-hive}"
HIVE_OUT="/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/version_5/analysis_v5"
LOCAL_OUT="$REPO/outputs/v5"

mkdir -p "$LOCAL_OUT"
rsync -av --delete \
    --exclude='logs/' \
    --exclude='05_figures/' \
    --exclude='06_cross_channel_selectivity/' \
    --exclude='07_chimerax_sessions/' \
    --exclude='00_registry/wave16_chainA_diagnostics.csv' \
    --exclude='00_registry/unique_toxin_palette*' \
    --exclude='00_registry/Toxin_channel_pairs.csv' \
    --exclude='03_contacts_and_atlas/v5_vs_v4_alpha2delta_comparison.csv' \
    "${HIVE_HOST}:${HIVE_OUT}/" "$LOCAL_OUT/"

echo "Synced compact CSVs + picked representative PDBs -> $LOCAL_OUT"
