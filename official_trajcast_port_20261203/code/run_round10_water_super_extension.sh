#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
launch() {
  local label=$1 init=$2 steps=$3 gpu=$4
  local out=results/round10_water_super_extension/${label}
  local log=logs/round10_water_super_ext_${label}.log
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo already $label; return 0; fi
  echo "[$(date -Is)] start $label on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py \
      --checkpoint runs/dsrt_c_v2_water_B_50k/best.pt \
      --initial "$init" --frame 0 --ensemble nvt --steps "$steps" \
      --timestep 5 --tdamp 50 --temperature 300 --seed 42 \
      --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --diagnostics-log "$out/diagnostics.csv" \
      --diagnostics-every 1000 --spectral-fixed-physical --spectral-system water \
      --output "$out/trajectory.extxyz" > "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then echo completed > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $label rc=$rc"
}
G_2P5=GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900
G_IND=GPU-e021d5a1-42fd-70cc-8dd1-08de8f1d8987
launch fixed_B_2p5ns size_generalization/water_super_initial.extxyz 500000 "$G_2P5" & p1=$!
launch fixed_B_frame250ps_500ps size_generalization/water_super_initial_frame250ps.extxyz 100000 "$G_IND" & p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "[$(date -Is)] extension done rcs=$r1,$r2"
