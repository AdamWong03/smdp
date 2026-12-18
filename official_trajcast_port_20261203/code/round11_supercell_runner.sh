#!/usr/bin/env bash
# Round-11 P1-A supercell launcher. Usage:
#   round11_supercell_runner.sh <label> <init_file> <variant> <steps> <gpu_uuid>
# Variants: A, S1_B, S2_B, S3_B, fixed_C, seed2_S1_B, seed2_S2_B, seed2_S3_B
set -u
if [ $# -lt 5 ]; then echo "usage: $0 label init variant steps gpu_uuid" >&2; exit 2; fi
LABEL=$1; INIT=$2; VARIANT=$3; STEPS=$4; GPU=$5
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/round11/supercell/runs/${LABEL}
LOG=logs/round11_supercell_${LABEL}.log
mkdir -p "$OUT"
if [ -f "$OUT/COMPLETED" ]; then echo "already complete $LABEL"; exit 0; fi
case "$VARIANT" in
  A) CK=runs/dsrt_c_v2_water_A_50k/best.pt; EXTRA="" ;;
  S1_B) CK=runs/dsrt_c_v2_water_B_50k/best.pt; EXTRA="" ;;
  S2_B) CK=runs/dsrt_c_v2_water_B_50k/best.pt; EXTRA="--spectral-fixed-physical --spectral-system water" ;;
  S3_B) CK=runs/dsrt_c_v2_water_B_50k/best.pt; EXTRA="--spectral-fixed-physical --spectral-system water --spectral-normalization-mode current_cell" ;;
  fixed_C) CK=runs/dsrt_c_v2_water_C_50k/best.pt; EXTRA="--spectral-fixed-physical --spectral-system water --spectral-phase current" ;;
  seed2_S1_B) CK=runs/dsrt_independent_water_B_50k/best.pt; EXTRA="" ;;
  seed2_S2_B) CK=runs/dsrt_independent_water_B_50k/best.pt; EXTRA="--spectral-fixed-physical --spectral-system water" ;;
  seed2_S3_B) CK=runs/dsrt_independent_water_B_50k/best.pt; EXTRA="--spectral-fixed-physical --spectral-system water --spectral-normalization-mode current_cell" ;;
  *) echo "unknown variant $VARIANT" >&2; exit 2 ;;
esac
echo "[$(date -Is)] start supercell $LABEL variant=$VARIANT steps=$STEPS on $GPU"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/run_dsrt_rollout.py --checkpoint "$CK" --initial "$INIT" --frame 0 \
    --ensemble nvt --steps "$STEPS" --timestep 5 --tdamp 50 --temperature 300 \
    --seed 42 --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
    --write-every 1 --diagnostics-log "$OUT/diagnostics.csv" --diagnostics-every 1000 \
    $EXTRA --output "$OUT/trajectory.extxyz" > "$LOG" 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo completed > "$OUT/COMPLETED"; fi
echo "[$(date -Is)] done supercell $LABEL rc=$rc"
exit $rc
