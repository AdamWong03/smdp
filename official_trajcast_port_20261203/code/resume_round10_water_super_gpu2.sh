#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
INIT=size_generalization/water_super_initial.extxyz
GPU=${GPU:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
launch() {
  local variant=$1 ckpt=$2 extra=$3
  local out=results/round10_water_super_500ps/${variant}
  local log=logs/round10_water_super_${variant}_500ps.log
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo "already complete $variant"; return 0; fi
  echo "[$(date -Is)] start $variant on $GPU"
  env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py --checkpoint "$ckpt" --initial "$INIT" \
      --frame 0 --ensemble nvt --steps 100000 --timestep 5 --tdamp 50 \
      --temperature 300 --seed 42 --extra-dof 6 --zero-angular-every 100 \
      --zero-linear-every 1 --write-every 1 \
      --diagnostics-log "$out/diagnostics.csv" --diagnostics-every 1000 \
      $extra --output "$out/trajectory.extxyz" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "completed" > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $variant rc=$rc"
  return $rc
}
launch A runs/dsrt_c_v2_water_A_50k/best.pt "" & p1=$!
launch fixed_B runs/dsrt_c_v2_water_B_50k/best.pt "--spectral-fixed-physical --spectral-system water" & p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "[$(date -Is)] A/fixed_B done rcs=$r1,$r2"
