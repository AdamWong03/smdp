#!/usr/bin/env bash
# Round-15 P1 formal fixed-budget training for one seed/arm on one available GPU.
# Usage: round15_run_p1_arm.sh <seed_name> <arm> [gpu_visible]
set -u
SEED_NAME=$1; ARM=$2; GPU=${3:-0}
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=runs/round15_${SEED_NAME}_${ARM}
LOG=logs/round15_p1_${SEED_NAME}_${ARM}.log
mkdir -p "$OUT" logs
if [ -f "$OUT/result.json" ] || [ -f "$OUT/failure.json" ]; then echo "already finalized $OUT"; exit 0; fi
echo "[$(date -Is)] start P1 $SEED_NAME $ARM gpu=$GPU"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/round15_train.py --seed "$SEED_NAME" --arm "$ARM" --device cuda > "$LOG" 2>&1
rc=$?
echo "[$(date -Is)] done P1 $SEED_NAME $ARM rc=$rc"
exit $rc
