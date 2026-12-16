#!/usr/bin/env bash
# Round 10 priority experiment: matched 500 ps zero-shot 2x2x2 Water supercell
# rollouts for A (no spectral), orig_B (relative cutoff), fixed_B
# (spectral_fixed_physical). Same initial state, protocol, thermostat seed.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
INIT=size_generalization/water_super_initial.extxyz
GPU_A=${GPU_A:-GPU-f48b2c84-f983-64e3-000b-d669b9e64454}
GPU_B=${GPU_B:-GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85}
GPU_F=${GPU_F:-GPU-ed405bf3-4069-2d20-0432-9ecda26de366}

launch() {
  local variant=$1 ckpt=$2 gpu=$3 extra=$4
  local out=results/round10_water_super_500ps/${variant}
  local log=logs/round10_water_super_${variant}_500ps.log
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo "already complete $variant"; return 0; fi
  echo "[$(date -Is)] start $variant on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py \
      --checkpoint "$ckpt" --initial "$INIT" --frame 0 --ensemble nvt \
      --steps 100000 --timestep 5 --tdamp 50 --temperature 300 \
      --seed 42 --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --diagnostics-log "$out/diagnostics.csv" \
      --diagnostics-every 1000 $extra \
      --output "$out/trajectory.extxyz" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "completed" > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $variant rc=$rc"
  return $rc
}

launch A runs/dsrt_c_v2_water_A_50k/best.pt "$GPU_A" "" & p1=$!
launch orig_B runs/dsrt_c_v2_water_B_50k/best.pt "$GPU_B" "" & p2=$!
launch fixed_B runs/dsrt_c_v2_water_B_50k/best.pt "$GPU_F" "--spectral-fixed-physical --spectral-system water" & p3=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
echo "[$(date -Is)] all Round10 supercell 500ps done rcs=$r1,$r2,$r3"
