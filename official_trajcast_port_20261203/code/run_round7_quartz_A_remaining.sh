#!/usr/bin/env bash
# Complete the remaining 12 Quartz A states (orig + independent seeds, six VAL
# states) with a concurrency-limited queue: three GPU worker groups, two
# sequential streams per GPU (max 2 concurrent processes per GPU).
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454
G4=GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
CK_ORIG=runs/dsrt_c_v2_quartz_A_50k/best.pt
CK_IND=runs/dsrt_independent_quartz_A_50k/best.pt

run_job() {
  local tag=$1 state=$2 gpu=$3 ckpt=$4
  local out=results/round7_quartz_1ns/${tag}_val${state}_1ns
  local log=logs/round7_quartz_${tag}_val${state}_1ns.log
  if [ -f "$out/analysis.json" ]; then
    echo "[$(date -Is)] skip completed $tag $state"
    return 0
  fi
  mkdir -p "$out"
  echo "[$(date -Is)] start $tag $state on $gpu"
  env CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    $PY code/run_dsrt_rollout.py \
      --checkpoint "$ckpt" \
      --initial results/round7_quartz_init/val${state}_seed42.extxyz \
      --frame 0 --ensemble nvt --steps 33333 --timestep 30 --tdamp 75 \
      --temperature 300 --seed 42 --extra-dof 3 --zero-angular-every 0 \
      --zero-linear-every 1 --write-every 1 --output "$out/trajectory.extxyz" \
      > "$log" 2>&1
  echo "[$(date -Is)] done $tag $state rc=$?"
}

run_stream() {
  local gpu=$1 tag=$2 ckpt=$3; shift 3
  for state in "$@"; do
    run_job "$tag" "$state" "$gpu" "$ckpt"
  done
}

run_stream $G4 orig_A $CK_ORIG 0 150 &
run_stream $G4 orig_A $CK_ORIG 450 750 &
run_stream $G5 orig_A $CK_ORIG 900 1050 &
run_stream $G5 ind_A $CK_IND 0 150 &
run_stream $G0 ind_A $CK_IND 450 750 &
run_stream $G0 ind_A $CK_IND 900 1050 &
wait
echo "[$(date -Is)] all Quartz A jobs finished"
