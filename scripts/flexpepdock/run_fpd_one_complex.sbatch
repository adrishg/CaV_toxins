#!/bin/bash
#SBATCH --job-name=v5_fpd
#SBATCH --account=publicgrp
#SBATCH --partition=low
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=/quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/logs/fpd_%x_%A_%a.out
#SBATCH --error=/quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/logs/fpd_%x_%A_%a.err
set -euo pipefail
export PATH="/usr/local/bin:/usr/bin:/bin${PATH:+:$PATH}"

# Reusable single-complex FlexPepDock (-pep_refine) array script.
# Default: 40 array tasks x 25 poses = 1,000 poses/complex (or override --array=1-20 with NSTRUCT=50).
#
# Example (single complex):
#   sbatch --job-name=T018_Cav2.2 --array=1-40%20 \
#     --export=ALL,UID_NAME=T018__Cav2.2__cluster1_seed309_medoid,NSTRUCT=25 \
#     /quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/scripts/run_fpd_one_complex.sbatch

ROS_MAIN=/quobyte/yarovoygrp/ahgz/apps/rosetta/rosetta_2024_371/main
MAMBA_LIB=/quobyte/yarovoygrp/ahgz/mamba_envs/envs/bioadri/lib
SRC_LIB=$ROS_MAIN/source/build/src/release/linux/6.5/64/x86/gcc/13.2/default
EXT_LIB=$ROS_MAIN/source/build/external/release/linux/6.5/64/x86/gcc/13.2/default
ROS_BIN=$ROS_MAIN/source/bin
ROS_DB=$ROS_MAIN/database
export LD_LIBRARY_PATH="$MAMBA_LIB:$SRC_LIB:$EXT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

RELAX_ROOT="${RELAX_ROOT:-/quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/v5_converged/relaxed}"
DOCK_ROOT="${DOCK_ROOT:-/quobyte/yarovoygrp/ahgz/cav_txs/2-Relax/v5_converged/dock_1000}"
NSTRUCT="${NSTRUCT:-25}"
HAS_GLYCANS="${HAS_GLYCANS:-1}"

if [[ -z "${UID_NAME:-}" && -z "${FPD_PDB:-}" ]]; then
  echo "[ERROR] Must pass UID_NAME (or FPD_PDB, FIX_DISULF, OUT_DIR) via --export." >&2
  exit 2
fi

FPD_PDB="${FPD_PDB:-${RELAX_ROOT}/${UID_NAME}/${UID_NAME}_fpd_input.pdb}"
FIX_DISULF="${FIX_DISULF:-${RELAX_ROOT}/${UID_NAME}/${UID_NAME}_fix_disulf.txt}"
OUT_DIR="${OUT_DIR:-${DOCK_ROOT}/${UID_NAME}}"

T=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")
TASK_DIR="${OUT_DIR}/chunk_${T}"
mkdir -p "$TASK_DIR"

# Safe skip on --requeue or re-submission of only failed chunks
if [[ -f "$TASK_DIR/DONE" && -f "$TASK_DIR/decoys_${T}.tar" ]]; then
  echo "[SKIP] ${UID_NAME:-$FPD_PDB} chunk ${T} already DONE."
  exit 0
fi

if [[ ! -f "$FPD_PDB" || ! -f "$FIX_DISULF" ]]; then
  echo "[ERROR] Missing relaxed input: $FPD_PDB or $FIX_DISULF" >&2
  exit 2
fi

# Node-local scratch (zero small-file pressure on Quobyte; atomic tar at end)
LOCAL_BASE="${SLURM_TMPDIR:-/tmp}"
WORK_TMP=$(mktemp -d "${LOCAL_BASE}/fpd_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}_XXXXXX")
trap 'rm -rf "$WORK_TMP"' EXIT

SUGAR_FLAGS=()
if [[ "$HAS_GLYCANS" == "1" ]]; then
  SUGAR_FLAGS=(-include_sugars -alternate_3_letter_codes pdb_sugar -maintain_links true -auto_detect_glycan_connections -mute core.kinematics.AtomTree)
fi

# Unique deterministic seed per (complex, chunk)
NAME_HASH=$(printf "%s" "${UID_NAME:-$FPD_PDB}" | cksum | awk '{print $1 % 500000}')
SEED=$(( 100000 + NAME_HASH + SLURM_ARRAY_TASK_ID * 1009 ))

echo "=== ${UID_NAME:-$FPD_PDB} | Chunk ${T} (nstruct=${NSTRUCT}, seed=${SEED}) | host=$(hostname) | $(date) ==="
t0=$(date +%s)
cd "$WORK_TMP"
"$ROS_BIN/FlexPepDocking.linuxgccrelease" \
  -database "$ROS_DB" \
  -s "$FPD_PDB" \
  -native "$FPD_PDB" \
  -fix_disulf "$FIX_DISULF" \
  -flexPepDocking:pep_refine \
  -ex1 -ex2aro -use_input_sc \
  -nstruct "$NSTRUCT" \
  -run:jran "$SEED" \
  -out:pdb_gz \
  -out:file:scorefile "$WORK_TMP/score_${T}.sc" \
  -out:prefix "c${T}_" \
  -out:overwrite \
  "${SUGAR_FLAGS[@]}" \
  > "$WORK_TMP/log.txt" 2>&1
t1=$(date +%s)

N_DONE=$(awk '$1=="SCORE:" && $2!="total_score"{n++} END{print n+0}' "$WORK_TMP/score_${T}.sc" 2>/dev/null || echo 0)
N_PDB=$(ls -1 "$WORK_TMP"/c${T}_*.pdb.gz 2>/dev/null | wc -l || echo 0)
echo "Finished chunk ${T} in $((t1-t0)) s: scores=${N_DONE}/${NSTRUCT}, pdbs=${N_PDB}/${NSTRUCT}"

if [[ "$N_DONE" -ge "$NSTRUCT" && "$N_PDB" -ge "$NSTRUCT" ]]; then
  tar -cf "$TASK_DIR/decoys_${T}.tar.tmp" -C "$WORK_TMP" $(cd "$WORK_TMP" && ls -1 c${T}_*.pdb.gz)
  mv -f "$TASK_DIR/decoys_${T}.tar.tmp" "$TASK_DIR/decoys_${T}.tar"
  cp -f "$WORK_TMP/score_${T}.sc" "$TASK_DIR/score_${T}.sc"
  tail -n 80 "$WORK_TMP/log.txt" > "$TASK_DIR/log_tail.txt"
  touch "$TASK_DIR/DONE"
else
  cp -f "$WORK_TMP/log.txt" "$TASK_DIR/log_failed.txt" 2>/dev/null || true
  cp -f "$WORK_TMP/score_${T}.sc" "$TASK_DIR/score_${T}.sc" 2>/dev/null || true
  echo "[ERROR] Incomplete chunk: scores=${N_DONE}/${NSTRUCT}, pdbs=${N_PDB}/${NSTRUCT}" >&2
  exit 1
fi
