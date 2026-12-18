#!/usr/bin/env bash
# Generic Round-11 Water rollout launcher.
# Usage: round11_water_rollout_runner.sh <out_dir> <checkpoint> <frame> <steps> <gpu_uuid> [extra flags...]
# Always uses formal round6-com-v1 Water protocol: 5 fs, 50 fs CSVR, linear
# momentum every step, angular every 100, extra_dof 6, stored VAL velocities.
set -u
if [ $# -lt 5 ]; then echo "usage: $0 outdir ckpt frame steps gpu [extra...]" >&2; exit 2; fi
OUT=$1; CK=$2; FRAME=$3; STEPS=$4; GPU=$5; shift 5
EXTRA="$*"
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
LOG=logs/round11_rollout_$(echo "$OUT" | tr '/' '_').log
mkdir -p "$OUT"
if [ -f "$OUT/COMPLETED" ]; then echo "already complete $OUT"; exit 0; fi
echo "[$(date -Is)] start $OUT steps=$STEPS frame=$FRAME on $GPU"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/run_dsrt_rollout.py --checkpoint "$CK" --initial "$VAL" \
    --frame "$FRAME" --ensemble nvt --steps "$STEPS" --timestep 5 --tdamp 50 \
    --temperature 300 --seed 42 --extra-dof 6 --zero-angular-every 100 \
    --zero-linear-every 1 --write-every 1 --diagnostics-log "$OUT/diagnostics.csv" \
    --diagnostics-every 1000 $EXTRA --output "$OUT/trajectory.extxyz" > "$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo completed > "$OUT/COMPLETED"; fi
echo "[$(date -Is)] done $OUT rc=$rc"
exit $rc
