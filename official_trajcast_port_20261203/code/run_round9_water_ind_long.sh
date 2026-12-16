#!/usr/bin/env bash
# Round-9 independent-seed Water B/C VAL0/VAL600 matched long runs.
# Two 1.25 ns segments -> 2.5 ns total, round6-com-v1 protocol:
#   5 fs, CSVR Tdamp 50 fs, linear momentum removal every step,
#   angular every 100 steps, stored official VAL velocities, 3N-6 DOF.
# Segment boundaries save state+RNG at 250k (1.25 ns) and 500k (2.5 ns).
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
GPU_B=GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900
GPU_C=GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85

run_phase1() {
  local tag=$1 state=$2 gpu=$3
  local out=results/round9_water_ind_2p5ns/${tag}_val${state}_seed42_2p5ns
  local log=logs/round9_water_ind_${tag}_val${state}_part1.log
  mkdir -p "$out"
  if [ -f "$out/state_250k.extxyz" ] && tail -c 80 "$log" 2>/dev/null | grep -q completed; then
    echo "phase1 already complete $tag $state"; return 0
  fi
  echo "[$(date -Is)] phase1 $tag $state"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py \
      --checkpoint "runs/dsrt_independent_water_${tag}_50k/best.pt" \
      --initial "$VAL" --frame "$state" --ensemble nvt \
      --steps 250000 --timestep 5 --tdamp 50 --temperature 300 \
      --seed 42 --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --diagnostics-log "$out/diagnostics_part1.csv" \
      --diagnostics-every 1000 \
      --save-rng-at-step 250000 --rng-output "$out/rng_250k.pt" \
      --save-state-at-step 250000 --state-output "$out/state_250k.extxyz" \
      --output "$out/trajectory_part1.extxyz" > "$log" 2>&1
  local rc=$?
  echo "[$(date -Is)] phase1 done $tag $state rc=$rc"
  return $rc
}

run_phase2() {
  local tag=$1 state=$2 gpu=$3
  local out=results/round9_water_ind_2p5ns/${tag}_val${state}_seed42_2p5ns
  local log=logs/round9_water_ind_${tag}_val${state}_part2.log
  if [ -f "$out/state_500k.extxyz" ] && tail -c 80 "$log" 2>/dev/null | grep -q completed; then
    echo "phase2 already complete $tag $state"; return 0
  fi
  if [ ! -f "$out/state_250k.extxyz" ] || [ ! -f "$out/rng_250k.pt" ]; then
    echo "missing 250k checkpoint $tag $state"; return 1
  fi
  echo "[$(date -Is)] phase2 $tag $state"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py \
      --checkpoint "runs/dsrt_independent_water_${tag}_50k/best.pt" \
      --initial "$out/state_250k.extxyz" --frame 0 --ensemble nvt \
      --steps 250000 --timestep 5 --tdamp 50 --temperature 300 \
      --seed 42 --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --load-rng "$out/rng_250k.pt" \
      --diagnostics-log "$out/diagnostics_part2.csv" --diagnostics-every 1000 \
      --save-rng-at-step 250000 --rng-output "$out/rng_500k.pt" \
      --save-state-at-step 250000 --state-output "$out/state_500k.extxyz" \
      --output "$out/trajectory_part2.extxyz" > "$log" 2>&1
  local rc=$?
  echo "[$(date -Is)] phase2 done $tag $state rc=$rc"
  return $rc
}

echo "[$(date -Is)] START independent Water 2.5 ns (two 1.25 ns segments)"
run_phase1 B 0 "$GPU_B" &  p1=$!
run_phase1 B 600 "$GPU_B" & p2=$!
run_phase1 C 0 "$GPU_C" &  p3=$!
run_phase1 C 600 "$GPU_C" & p4=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
wait $p4; r4=$?
echo "[$(date -Is)] PHASE1 complete rcs=$r1,$r2,$r3,$r4"

run_phase2 B 0 "$GPU_B" &  q1=$!
run_phase2 B 600 "$GPU_B" & q2=$!
run_phase2 C 0 "$GPU_C" &  q3=$!
run_phase2 C 600 "$GPU_C" & q4=$!
wait $q1; s1=$?
wait $q2; s2=$?
wait $q3; s3=$?
wait $q4; s4=$?
echo "[$(date -Is)] PHASE2 complete rcs=$s1,$s2,$s3,$s4"
echo "[$(date -Is)] ALL independent Water 2.5 ns segments finished"
