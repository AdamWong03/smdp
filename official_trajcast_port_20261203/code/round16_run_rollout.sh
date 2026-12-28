#!/usr/bin/env bash
# Round-16B 500 ps round6-com-v1 rollout for one seed/arm checkpoint.
# Usage: bash code/round16_run_rollout.sh <seed1|seed2|seed3> <R16_Aug|R16_Rev1|R16_Rev2> <gpu_id>
set -u
SEED_NAME=$1
ARM=$2
GPU=${3:-0}
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
ROOT=$(pwd)
OUT="$ROOT/results/round16/rollout_metrics/rollouts/${SEED_NAME}_${ARM}"
CK="$ROOT/runs/round16_16b_${SEED_NAME}_${ARM}/final.pt"
LOG="$ROOT/logs/round16_rollout_${SEED_NAME}_${ARM}.log"
mkdir -p "$OUT" "$ROOT/logs"
if [ -f "$OUT/ARM_COMPLETED" ]; then echo "already complete $OUT"; exit 0; fi
if [ -f "$OUT/failure.json" ]; then echo "failed artifact already present, not retrying $OUT"; exit 2; fi
if [ ! -f "$CK" ]; then echo "missing final checkpoint $CK" >&2; exit 3; fi
CASE_SEED=20261204
if [ "$SEED_NAME" = "seed2" ]; then CASE_SEED=20261214; fi
if [ "$SEED_NAME" = "seed3" ]; then CASE_SEED=20261218; fi
echo "[$(date -Is)] start Round16 rollout $SEED_NAME $ARM gpu=$GPU ckpt=$CK"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/round15_rollout.py --seed-name "$SEED_NAME" --seed "$CASE_SEED" \
  --arm "$ARM" --checkpoint "$CK" --out-dir "$OUT" --frames 0 600 \
  --safety-steps 20000 --total-steps 100000 --device cuda > "$LOG" 2>&1
rc=$?
echo "[$(date -Is)] done Round16 rollout $SEED_NAME $ARM rc=$rc"
exit $rc
