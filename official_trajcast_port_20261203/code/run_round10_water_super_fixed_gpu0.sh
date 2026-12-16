#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
out=results/round10_water_super_500ps/fixed_B
log=logs/round10_water_super_fixed_B_500ps.log
mkdir -p "$out"
echo "[$(date -Is)] start fixed_B on GPU0"
env CUDA_VISIBLE_DEVICES=GPU-f48b2c84-f983-64e3-000b-d669b9e64454 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/run_dsrt_rollout.py --checkpoint runs/dsrt_c_v2_water_B_50k/best.pt \
    --initial size_generalization/water_super_initial.extxyz --frame 0 --ensemble nvt \
    --steps 100000 --timestep 5 --tdamp 50 --temperature 300 --seed 42 \
    --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 --write-every 1 \
    --diagnostics-log "$out/diagnostics.csv" --diagnostics-every 1000 \
    --spectral-fixed-physical --spectral-system water \
    --output "$out/trajectory.extxyz" > "$log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo completed > "$out/COMPLETED"; fi
echo "[$(date -Is)] fixed_B done rc=$rc"
