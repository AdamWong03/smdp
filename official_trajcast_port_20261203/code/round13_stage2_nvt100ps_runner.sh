#!/usr/bin/env bash
# Round-13 Stage-2 100 ps matched NVT runner (VAL0/VAL600, round6-com-v1 protocol).
# Usage: round13_stage2_nvt100ps_runner.sh <outdir> <checkpoint> <frame> <steps> <gpu_uuid>
set -u
if [ $# -lt 5 ]; then echo "usage: $0 outdir ckpt frame steps gpu" >&2; exit 2; fi
OUT=$1; CK=$2; FRAME=$3; STEPS=$4; GPU=$5
EXP=/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
cd "$EXP" || exit 1
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
mkdir -p "$OUT"
LOG="$OUT/rollout.log"
if [ -f "$OUT/COMPLETED" ]; then echo "already complete $OUT"; exit 0; fi
echo "[$(date -Is)] start $OUT steps=$STEPS frame=$FRAME on $GPU" | tee "$LOG"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/round13_stage2_run_dsrt_rollout.py --checkpoint "$CK" --initial "$VAL" \
    --frame "$FRAME" --ensemble nvt --steps "$STEPS" --timestep 5 --tdamp 50 \
    --temperature 300 --seed 42 --extra-dof 6 --zero-angular-every 100 \
    --zero-linear-every 1 --write-every 1 --diagnostics-log "$OUT/diagnostics.csv" \
    --diagnostics-every 1000 --output "$OUT/trajectory.extxyz" >> "$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo completed > "$OUT/COMPLETED"; fi
echo "[$(date -Is)] done $OUT rc=$rc" | tee -a "$LOG"
exit $rc
