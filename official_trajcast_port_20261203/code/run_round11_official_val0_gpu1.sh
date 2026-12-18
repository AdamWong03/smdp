#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
CK=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
out=results/round11/official_trajcast/traj_published_matched_val0_500ps/trajectory.extxyz
mkdir -p "$(dirname "$out")"
echo "[$(date -Is)] start official matched VAL0 on GPU1"
env CUDA_VISIBLE_DEVICES=GPU-e021d5a1-42fd-70cc-8dd1-08de8f1d8987 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/run_official_rollout.py --checkpoint "$CK" --initial "$VAL" \
    --frame 0 --ensemble nvt --steps 100000 --tdamp 50 --temperature 300 \
    --seed 42 --write-every 1 --zero-linear-every 1 --zero-angular-every 100 \
    --output "$out" > logs/round11_official_matched_val0_500ps.log 2>&1
rc=$?
if [ $rc -eq 0 ]; then echo completed > "$(dirname "$out")/COMPLETED"; fi
echo "[$(date -Is)] official matched VAL0 done rc=$rc"
