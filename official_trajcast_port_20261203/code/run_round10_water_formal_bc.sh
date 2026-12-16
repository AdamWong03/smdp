#!/usr/bin/env bash
# Round 10 section 6: B/C matched Water 2.5 ns control on pre-declared
# validation states VAL300 and VAL900 (original training seed, thermostat
# seed 42), round6-com-v1 protocol.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
launch() {
  local tag=$1 state=$2 gpu=$3
  local out=results/round10_water_formal_bc/${tag}_val${state}_seed42_2p5ns
  local log=logs/round10_water_bc_${tag}_val${state}_seed42_2p5ns.log
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo "already complete $tag $state"; return 0; fi
  echo "[$(date -Is)] start $tag VAL$state on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py \
      --checkpoint "runs/dsrt_c_v2_water_${tag}_50k/best.pt" \
      --initial "$VAL" --frame "$state" --ensemble nvt \
      --steps 500000 --timestep 5 --tdamp 50 --temperature 300 \
      --seed 42 --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --diagnostics-log "$out/diagnostics.csv" \
      --diagnostics-every 1000 \
      --save-rng-at-step 250000 --rng-output "$out/rng_250k.pt" \
      --save-state-at-step 250000 --state-output "$out/state_250k.extxyz" \
      --output "$out/trajectory.extxyz" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo completed > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $tag VAL$state rc=$rc"
  return $rc
}
GPU_1=${GPU_1:-GPU-e021d5a1-42fd-70cc-8dd1-08de8f1d8987}
GPU_3=${GPU_3:-GPU-e021d5a1-42fd-70cc-8dd1-08de8f1d8987}
GPU_5=${GPU_5:-GPU-ed405bf3-4069-2d20-0432-9ecda26de366}
launch B 300 "$GPU_1" & p1=$!
launch C 300 "$GPU_3" & p2=$!
launch B 900 "$GPU_3" & p3=$!
launch C 900 "$GPU_5" & p4=$!
wait $p1; r1=$?
wait $p2; r2=$?
wait $p3; r3=$?
wait $p4; r4=$?
echo "[$(date -Is)] all Round10 Water B/C VAL300/900 done rcs=$r1,$r2,$r3,$r4"
