#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
launch() {
  local var=$1 seed=$2 init=$3 gpu=$4
  local run=runs/round11_water_${var}_seed${seed}_50k
  local log=logs/round11_mech_${var}_seed${seed}_50k.log
  mkdir -p "$run"
  echo "[$(date -Is)] start $var seed$seed on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/train_official_dsrt.py --run "$run" --init-checkpoint "$init" \
    > "$log" 2>&1
  local rc=$?
  echo "[$(date -Is)] $var seed$seed train rc=$rc"
  if [ $rc -eq 0 ]; then
    env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
      "$PY" code/train_official_dsrt.py --run "$run" --evaluate-best \
      > logs/round11_mech_${var}_seed${seed}_eval.log 2>&1
    echo "[$(date -Is)] $var seed$seed eval rc=$?"
  fi
}
export -f launch
# args from environment/command line: "var seed gpu" triples; init resolved here
launch_from_spec() {
  local var=$1 seed=$2 gpu=$3 init
  if [ "$seed" = 20261204 ]; then init=runs/dsrt_official_water_5fs_6A_mass/best.pt; else init=runs/dsrt_independent_water_v1_seed20261214/best.pt; fi
  launch "$var" "$seed" "$init" "$gpu"
}
export -f launch_from_spec
