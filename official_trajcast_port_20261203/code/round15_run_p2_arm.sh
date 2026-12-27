#!/usr/bin/env bash
# Round-15 P2 formal rollout for one seed/arm on one available GPU.
# Usage: round15_run_p2_arm.sh <seed_name> <arm> [gpu_visible]
set -u
SEED_NAME=$1; ARM=$2; GPU=${3:-0}
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/round15/p2_rollouts/rollouts/${SEED_NAME}_${ARM}
CK=runs/round15_${SEED_NAME}_${ARM}/final.pt
LOG=logs/round15_p2_${SEED_NAME}_${ARM}.log
mkdir -p "$OUT" logs
if [ -f "$OUT/ARM_COMPLETED" ]; then echo "already complete $OUT"; exit 0; fi
if [ -f "$OUT/failure.json" ]; then echo "failed artifact already present, not retrying $OUT"; exit 2; fi
if [ ! -f "$CK" ]; then echo "missing final checkpoint $CK" >&2; exit 3; fi
CASE_SEED=20261204
if [ "$SEED_NAME" = "seed2" ]; then CASE_SEED=20261214; fi
if [ "$SEED_NAME" = "seed3" ]; then CASE_SEED=20261218; fi
echo "[$(date -Is)] start P2 $SEED_NAME $ARM gpu=$GPU"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/round15_rollout.py --seed-name "$SEED_NAME" --seed "$CASE_SEED" \
  --arm "$ARM" --checkpoint "$CK" --out-dir "$OUT" --frames 0 600 \
  --safety-steps 20000 --total-steps 100000 --device cuda > "$LOG" 2>&1
rc=$?
echo "[$(date -Is)] done P2 $SEED_NAME $ARM rc=$rc"
exit $rc
