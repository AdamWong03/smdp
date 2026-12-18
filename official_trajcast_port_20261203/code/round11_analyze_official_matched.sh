#!/usr/bin/env bash
# Analyze completed Round-11 official matched trajectories with the same formal
# analysis scripts used for DSRT Water. Usage: round11_analyze_official_matched.sh [val...]
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz
states=("$@"); [ ${#states[@]} -eq 0 ] && states=(0 600)
for s in "${states[@]}"; do
  out=results/round11/official_trajcast/traj_published_matched_val${s}_500ps
  [ -f "$out/COMPLETED" ] || { echo "not complete $s"; continue; }
  [ -f "$out/analysis_v2.json" ] && [ -f "$out/com_coupling.json" ] && [ -f "$out/events.json" ] && [ -f "$out/vdos_windows.json" ] && { echo "already analyzed $s"; continue; }
  echo "[$(date -Is)] analyze official matched val$s"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_com_coupling.py --trajectory "$out/trajectory.extxyz" --output "$out/com_coupling.json" --system water --dt-fs 5 --extra-dof 6 --stride 100 --window-ps 100 --vdos-stride 2 > "$out/com_coupling.log" 2>&1
  echo "[$(date -Is)] com val$s rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_rollout_v2.py --trajectory "$out/trajectory.extxyz" --reference "$REF" --output "$out/analysis_v2.json" --thermalization-frames 4000 --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 --fit-intervals 50-400,100-400,200-500 --block-ps 100 --block-fit 10-90 --motion-stride 100 --skip-vacf --skip-block-rdf > "$out/analysis_v2.log" 2>&1
  echo "[$(date -Is)] analysis val$s rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/detect_water_events.py --trajectory "$out/trajectory.extxyz" --output "$out/events.json" --stride 20 > "$out/events.log" 2>&1
  echo "[$(date -Is)] events val$s rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_vdos_windows.py --trajectory "$out/trajectory.extxyz" --output "$out/vdos_windows.json" --thermalization-frames 4000 --window-frames 20000 --stride-frames 20000 > "$out/vdos.log" 2>&1
  echo "[$(date -Is)] vdos val$s rc=$?"
done
