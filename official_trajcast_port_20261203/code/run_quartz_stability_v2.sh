#!/usr/bin/env bash
# Corrected stability audit for Quartz screens and long runs.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python

run() {
  local tag=$1 traj=$2 mode=$3 out
  out=$(dirname "$traj")/stability_v2.json
  if [ -f "$out" ]; then echo "skip $tag"; return; fi
  if [ ! -f "$traj" ]; then echo "missing $tag $traj"; return; fi
  if [ "$mode" = "long" ]; then
    mt=0,1,5,10,15; fit=100-5000
  else
    mt=0,0.5,1.0; fit=100-900
  fi
  echo "[$(date -Is)] $tag"
  env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 $PY code/analyze_quartz_stability_v2.py \
    --trajectory "$traj" --output "$out" --stride 10 \
    --metric-times-ns $mt --equilibration-ps 100 --msd-fit-ps $fit \
    > logs/stability_v2_${tag}.log 2>&1
  echo "  exit=$?"
}

# original A 1 ns (combined where present)
for f in 0 150 300 450 600 750 900 1050; do
  d=results/quartz_v2_A_val${f}_1ns
  t=$d/trajectory.extxyz
  [ -f "$d/trajectory_1ns_combined.extxyz" ] && t=$d/trajectory_1ns_combined.extxyz
  run "origA_${f}_1ns" "$t" short
done
# original B/C 1 ns
for tag in B C; do
  for f in 0 150 300 450 600 750 900 1050; do
    run "orig${tag}_${f}_1ns" "results/quartz_v2_${tag}_val${f}_1ns/trajectory.extxyz" short
  done
done
# independent A/B/C 1 ns
for tag in A B; do  # C screens still running; rerun separately
  for f in 0 150 300 450 600 750 900 1050; do
    run "ind${tag}_${f}_1ns" "results/quartz_independent_${tag}_val${f}_1ns/trajectory.extxyz" short
  done
done
# original long runs
for f in 0 300 600 900; do
  run "origB_${f}_15ns" "results/quartz_v2_B_val${f}_15ns/trajectory.extxyz" long
done
for f in 300 600; do
  run "origC_${f}_15ns" "results/quartz_v2_C_val${f}_15ns/trajectory.extxyz" long
done
run "v1_0_15ns" "results/quartz_30fs_full/trajectory.extxyz" long
run "v1_900_15ns" "results/quartz_30fs_full_tdamp75_val900_1ns/trajectory_15ns.extxyz" long
# independent B long runs
for f in 300 600; do
  run "indB_${f}_15ns" "results/quartz_independent_B_val${f}_15ns/trajectory.extxyz" long
done
echo "[$(date -Is)] stability audit pass done"
