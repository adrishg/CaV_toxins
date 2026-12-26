#!/bin/bash
# Submit individual per-complex FlexPepDock array jobs for a slice of a manifest.
#
# Usage:
#   bash submit_fpd_list.sh <manifest.tsv> <start_line> <end_line> [n_chunks=40] [nstruct=25] [max_conc_per_complex=20] [time_limit=12:00:00]
#
# Examples:
#   # Submit complexes 1..10 (40 chunks x 25 poses = 1,000 poses each, up to 20 concurrent/complex)
#   bash submit_fpd_list.sh /quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/v5_converged/manifest_81_clean.tsv 1 10 40 25 20 12:00:00
#
#   # Submit a single complex (line 18 only)
#   bash submit_fpd_list.sh /quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/v5_converged/manifest_81_clean.tsv 18 18 40 25 40 12:00:00
set -euo pipefail

MANIFEST="${1:?Usage: submit_fpd_list.sh <manifest.tsv> <start> <end> [n_chunks] [nstruct] [conc] [time]}"
START="${2:?Specify start line (1-indexed)}"
END="${3:?Specify end line (inclusive)}"
N_CHUNKS="${4:-40}"
NSTRUCT="${5:-25}"
CONC="${6:-20}"
TIME_LIM="${7:-12:00:00}"

SCRIPT="/quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/scripts/run_fpd_one_complex.sbatch"
DOCK_ROOT="/quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/v5_converged/dock_1000"

N_SUB=0
N_SKIP=0
for IDX in $(seq "$START" "$END"); do
  LINE=$(sed -n "${IDX}p" "$MANIFEST")
  [[ -z "$LINE" ]] && continue
  UID_NAME=$(echo "$LINE" | cut -f1)
  OUT_DIR="${DOCK_ROOT}/${UID_NAME}"
  if [[ -d "${OUT_DIR}" ]]; then
    DONE_CNT=$(find "${OUT_DIR}" -maxdepth 2 -name DONE 2>/dev/null | wc -l | tr -d ' ')
  else
    DONE_CNT=0
  fi
  if [[ "$DONE_CNT" -ge "$N_CHUNKS" ]]; then
    echo "[SKIP] #${IDX} ${UID_NAME} already has ${DONE_CNT}/${N_CHUNKS} DONE"
    N_SKIP=$((N_SKIP + 1))
    continue
  fi
  # Short readable Slurm job name (e.g., T018_Cav2.2_c1)
  SHORT=$(echo "$UID_NAME" | sed -E 's/__cluster([0-9]+)_seed.*/_c\1/; s/__onetemplate//; s/__fixedD/_fD/; s/__tmCore/_tm/; s/__noBeta/_nB/; s/__/_/g' | cut -c1-22)
  JID=$(sbatch --parsable \
    --job-name="$SHORT" \
    --time="$TIME_LIM" \
    --array="1-${N_CHUNKS}%${CONC}" \
    --export="NONE,UID_NAME=${UID_NAME},NSTRUCT=${NSTRUCT},HAS_GLYCANS=1" \
    "$SCRIPT")
  echo "[SUB]  #${IDX} job=${JID} name=${SHORT} array=1-${N_CHUNKS}%${CONC} (${NSTRUCT}/chunk) | ${UID_NAME}"
  N_SUB=$((N_SUB + 1))
done
echo "=== Summary: submitted=${N_SUB}, skipped_complete=${N_SKIP} ==="
