#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
CK=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
launch() {
  local state=$1 gpu=$2
  local out=results/round11/official_trajcast/traj_published_matched_val${state}_500ps/trajectory.extxyz
  local log=logs/round11_official_matched_val${state}_500ps.log
  mkdir -p "$(dirname "$out")"
  echo "[$(date -Is)] start official matched VAL$state on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_official_rollout.py --checkpoint "$CK" --initial "$VAL" \
      --frame "$state" --ensemble nvt --steps 100000 --tdamp 50 --temperature 300 \
      --seed 42 --write-every 1 --zero-linear-every 1 --zero-angular-every 100 \
      --output "$out" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo completed > "$(dirname "$out")/COMPLETED"; fi
  echo "[$(date -Is)] done official matched VAL$state rc=$rc"
  return $rc
}
G0=${G0:-GPU-f48b2c84-f983-64e3-000b-d669b9e64454}
G4=${G4:-GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85}
launch 0 "$G0" & p1=$!
launch 600 "$G4" & p2=$!
wait $p1; r1=$?
wait $p2; r2=$?
echo "[$(date -Is)] all official matched done rcs=$r1,$r2"
