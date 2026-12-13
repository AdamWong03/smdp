#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz

declare -A RUNS=(
  [val0_seed42]="results/dsrt_c_v2_water_B/nvt_2p5ns_val0"
  [val0_seed43]="results/water_B_formal/val0_seed43"
  [val300_seed42]="results/water_B_formal/val300_seed42"
  [val300_seed43]="results/water_B_formal/val300_seed43"
  [val600_seed42]="results/water_B_formal/val600_seed42"
  [val600_seed43]="results/dsrt_c_v2_water_B/nvt_2p5ns_val600"
  [val900_seed42]="results/water_B_formal/val900_seed42"
  [val900_seed43]="results/water_B_formal/val900_seed43"
)

echo "[$(date -Is)] waiting for Water formal rollouts"
while pgrep -f 'run_dsrt_rollout.py.*water_B_formal' >/dev/null; do sleep 120; done

for name in "${!RUNS[@]}"; do
  out=${RUNS[$name]}
  traj=$out/trajectory.extxyz
  n=$(grep -c '^Lattice' "$traj" 2>/dev/null || echo 0)
  echo "[$(date -Is)] $name frames=$n"
  if [ "$n" -lt 499000 ]; then echo "skip $name incomplete"; continue; fi
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/detect_water_events.py --trajectory "$traj" \
      --output "$out/events.json" --stride 100 \
      > "logs/formal_water_${name}_events.log" 2>&1
  if [ ! -f "$out/analysis_v2.json" ]; then
    env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 15 $PY code/analyze_rollout_v2.py --trajectory "$traj" --reference "$REF" \
      --output "$out/analysis_v2.json" --thermalization-frames 4000 \
      --rdf-stride 50 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
      --fit-intervals 50-400,100-400,200-2000 --block-ps 100 \
      --block-fit 10-90 --motion-stride 20 \
      > "logs/formal_water_${name}_analysis.log" 2>&1
  fi
  if [ ! -f "$out/vdos_windows.json" ]; then
    env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 nice -n 15 $PY code/analyze_vdos_windows.py --trajectory "$traj" \
      --output "$out/vdos_windows.json" --thermalization-frames 4000 \
      --window-frames 20000 --stride-frames 20000 \
      > "logs/formal_water_${name}_vdos.log" 2>&1
  fi
  echo "[$(date -Is)] $name done"
done
echo "[$(date -Is)] formal Water analysis complete"
