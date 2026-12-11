#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
out=results/quartz_v2_B_val600_15ns
echo "[$(date -Is)] waiting for Quartz B VAL600 15 ns"
while pgrep -f 'run_dsrt_rollout.py.*quartz_v2_B_val600_15ns' >/dev/null; do sleep 60; done
n=$(grep -c '^Lattice' "$out/trajectory.extxyz" 2>/dev/null || echo 0)
echo "[$(date -Is)] frames=$n"
if [ "$n" -lt 500000 ]; then echo "incomplete"; exit 1; fi
env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
  $PY code/analyze_quartz_instability.py --trajectory "$out/trajectory.extxyz" \
  --output "$out/instability_15ns.json" --stride 100 --times-ns 0,1,5,10,15 \
  > logs/quartz_v2_B_val600_15ns_instability.log 2>&1
echo "[$(date -Is)] instability exit=$?"
env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
  $PY code/analyze_quartz_15ns.py --trajectory "$out/trajectory.extxyz" \
  --output "$out/analysis_15ns.json" --thermalization-ps 100 \
  --fit-intervals 100-1000,500-2000,1000-5000 \
  > logs/quartz_v2_B_val600_15ns_thermal_msd.log 2>&1
echo "[$(date -Is)] thermal/MSD exit=$?"
