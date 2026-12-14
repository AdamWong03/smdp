#!/usr/bin/env bash
# Launch the 8 pre-fixed Quartz B/C VAL300/VAL600 15 ns paired runs
# (both training seeds), one bounded process per assigned GPU slot.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454
G2=GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900
G3=GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95
G4=GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366

launch() {
  local tag=$1 state=$2 gpu=$3 ckpt=$4
  local out=results/round7_quartz_15ns/${tag}_val${state}_seed42_15ns
  local log=logs/round7_quartz15_${tag}_val${state}.log
  mkdir -p "$out"
  setsid nohup env CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    $PY code/run_dsrt_rollout.py \
      --checkpoint "$ckpt" \
      --initial results/round7_quartz_init/val${state}_seed42.extxyz \
      --frame 0 --ensemble nvt --steps 500000 --timestep 30 --tdamp 75 \
      --temperature 300 --seed 42 --extra-dof 3 --zero-angular-every 0 \
      --zero-linear-every 1 --write-every 1 \
      --diagnostics-log "$out/diagnostics.csv" --diagnostics-every 1000 \
      --save-rng-at-step 250000 --rng-output "$out/rng_250k.pt" \
      --save-state-at-step 250000 --state-output "$out/state_250k.extxyz" \
      --output "$out/trajectory.extxyz" > "$log" 2>&1 < /dev/null &
  echo "[$(date -Is)] $tag $state -> $gpu pid=$!"
}

launch orig_B 300 $G0 runs/dsrt_c_v2_quartz_B_50k/best.pt
launch orig_C 300 $G0 runs/dsrt_c_v2_quartz_C_50k/best.pt
launch orig_B 600 $G2 runs/dsrt_c_v2_quartz_B_50k/best.pt
launch orig_C 600 $G2 runs/dsrt_c_v2_quartz_C_50k/best.pt
launch ind_B 300 $G3 runs/dsrt_independent_quartz_B_50k/best.pt
launch ind_B 600 $G3 runs/dsrt_independent_quartz_B_50k/best.pt
launch ind_C 300 $G4 runs/dsrt_independent_quartz_C_50k/best.pt
launch ind_C 600 $G5 runs/dsrt_independent_quartz_C_50k/best.pt
wait
echo "[$(date -Is)] all Quartz 15ns launches returned"
