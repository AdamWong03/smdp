#!/usr/bin/env bash
# Resume the four Water B/C VAL0/VAL600 2.5 ns runs from the verified
# 300k-step states (state_300k.extxyz + rng_300k.pt), 200k steps remaining.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
G4=GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366

launch() {
  local tag=$1 state=$2 gpu=$3
  local out=results/round7_water_2p5ns/${tag}_val${state}_seed42_2p5ns
  local log=logs/round7_water_${tag}_val${state}_seed42_2p5ns_part2.log
  if [ -f "$out/trajectory_part2.extxyz" ] && tail -c 50 "$log" 2>/dev/null | grep -q completed; then
    echo "already complete $tag $state"; return
  fi
  echo "launch $tag $state on $gpu"
  env CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    $PY code/run_dsrt_rollout.py \
      --checkpoint runs/dsrt_c_v2_water_${tag}_50k/best.pt \
      --initial "$out/state_300k.extxyz" --frame 0 \
      --ensemble nvt --steps 200000 --timestep 5 --tdamp 50 \
      --temperature 300 --seed 42 --extra-dof 6 \
      --zero-angular-every 100 --zero-linear-every 1 --write-every 1 \
      --diagnostics-log "$out/diagnostics_part2.csv" --diagnostics-every 1000 \
      --load-rng "$out/rng_300k.pt" \
      --save-rng-at-step 100000 --rng-output "$out/rng_400k.pt" \
      --save-state-at-step 100000 --state-output "$out/state_400k.extxyz" \
      --output "$out/trajectory_part2.extxyz" > "$log" 2>&1
  echo "done $tag $state rc=$?"
}

launch B 0 $G4 &
launch B 600 $G4 &
launch C 0 $G5 &
launch C 600 $G5 &
wait
echo "all Water 2.5ns continuations finished"
