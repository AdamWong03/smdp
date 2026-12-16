#!/usr/bin/env bash
# Resume independent Water B/C VAL0/VAL600 phase 2 (250k -> 500k steps)
# from verified state_250k + rng_250k. One job per assigned GPU; memory
# footprint is ~0.55 GiB/job. Previous GPU2/4 double placement OOM'd due
# external occupancy and GPU5 all-four placement was too slow; this script
# assigns single jobs across available GPUs.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU_B0=${GPU_B0:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
GPU_B600=${GPU_B600:-GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85}
GPU_C0=${GPU_C0:-GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85}
GPU_C600=${GPU_C600:-GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95}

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
  echo "[$(date -Is)] phase2 $tag $state on $gpu"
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

run_phase2 B 0 "$GPU_B0" & p1=$!
run_phase2 B 600 "$GPU_B600" & p2=$!
run_phase2 C 0 "$GPU_C0" & p3=$!
run_phase2 C 600 "$GPU_C600" & p4=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
wait $p4; r4=$?
echo "[$(date -Is)] PHASE2 complete rcs=$r1,$r2,$r3,$r4"
