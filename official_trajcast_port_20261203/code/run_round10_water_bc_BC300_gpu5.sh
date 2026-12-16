#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
GPU=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
launch() {
  local tag=$1 state=$2
  local out=results/round10_water_formal_bc/${tag}_val${state}_seed42_2p5ns
  local log=logs/round10_water_bc_${tag}_val${state}_seed42_2p5ns.log
  mkdir -p "$out"
  echo "[$(date -Is)] start $tag VAL$state on GPU5"
  env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py \
      --checkpoint "runs/dsrt_c_v2_water_${tag}_50k/best.pt" \
      --initial "$VAL" --frame "$state" --ensemble nvt \
      --steps 500000 --timestep 5 --tdamp 50 --temperature 300 \
      --seed 42 --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --diagnostics-log "$out/diagnostics.csv" \
      --diagnostics-every 1000 --save-rng-at-step 250000 \
      --rng-output "$out/rng_250k.pt" --save-state-at-step 250000 \
      --state-output "$out/state_250k.extxyz" \
      --output "$out/trajectory.extxyz" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo completed > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $tag VAL$state rc=$rc"
}
launch B 300 & p1=$!
launch C 300 & p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "[$(date -Is)] BC300 done rcs=$r1,$r2"
