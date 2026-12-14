#!/usr/bin/env bash
# COM / internal-temperature analysis of existing (original-protocol) runs.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/round6_com_existing
mkdir -p "$OUT"

run() {
  local name=$1 system=$2 dt=$3 dof=$4 traj=$5 stride=${6:-100}
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
    --trajectory "$traj" --output "$OUT/${name}.json" --system "$system" \
    --dt-fs "$dt" --extra-dof "$dof" --stride "$stride" --window-ps 100 \
    > "logs/round6_com_${name}.log" 2>&1
  echo "[$(date -Is)] $name exit=$?"
}

for tag in A B C; do
  for src in "quartz_v2_${tag}_val0_1ns" "quartz_independent_${tag}_val0_1ns"; do
    run "${src}" quartz 30 3 "results/${src}/trajectory.extxyz" 100
  done
done
run quartz_v2_B_val0_15ns quartz 30 3 results/quartz_v2_B_val0_15ns/trajectory.extxyz 100
run quartz_v2_C_val300_15ns quartz 30 3 results/quartz_v2_C_val300_15ns/trajectory.extxyz 100
run quartz_independent_B_val300_15ns quartz 30 3 results/quartz_independent_B_val300_15ns/trajectory.extxyz 100
run water_C_500ps_val0 water 5 6 results/dsrt_c_v2_water_C/nvt_500ps_val0/trajectory.extxyz 100
run water_B_500ps_val0 water 5 6 results/dsrt_c_v2_water_B/nvt_500ps_val0/trajectory.extxyz 100
