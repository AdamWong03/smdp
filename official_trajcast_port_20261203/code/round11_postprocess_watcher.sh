#!/usr/bin/env bash
# Continuously post-process newly completed Round-11 trajectories.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
LOG=logs/round11_postprocess_watcher.log
exec 9>/tmp/round11_postprocess.lock
flock -n 9 || { echo "another postprocess watcher running"; exit 0; }
echo "[$(date -Is)] postprocess watcher start" >> "$LOG"
while true; do
  # short rollouts analysis if any new COMPLETED
  ncomp=$(ls results/round11/mechanism/rollouts/*/COMPLETED 2>/dev/null | wc -l)
  last=$(cat logs/round11_postprocess_last_short 2>/dev/null || echo -1)
  if [ "$ncomp" != "$last" ] && [ "$ncomp" -gt 0 ]; then
    env OMP_NUM_THREADS=2 nice -n 15 /data1/wyd/envs/mlip/bin/python code/round11_analyze_short_rollouts.py >> logs/round11_analyze_short_rollouts.log 2>&1
    echo "$ncomp" > logs/round11_postprocess_last_short
    echo "[$(date -Is)] analyzed short rollouts count=$ncomp" >> "$LOG"
  fi
  # official matched
  for s in 0 600; do
    out=results/round11/official_trajcast/traj_published_matched_val${s}_500ps
    if [ -f "$out/COMPLETED" ] && [ ! -f "$out/analysis_v2.json" ]; then
      bash code/round11_analyze_official_matched.sh "$s" >> "$LOG" 2>&1
    fi
  done
  # D/E 500ps rollouts
  for d in results/round11/mechanism/rollouts/500ps/*_500ps; do
    [ -d "$d" ] || continue
    if [ -f "$d/COMPLETED" ] && [ ! -f "$d/analysis_v2.json" ]; then
      echo "[$(date -Is)] analyzing D/E $d" >> "$LOG"
      bash code/round11_analyze_water_rollout.sh "$d" 500ps >> "$LOG" 2>&1
    fi
  done
  # third seed rollouts
  for d in results/round11/water_three_seed/rollouts/*; do
    [ -d "$d" ] || continue
    if [ -f "$d/COMPLETED" ] && [ ! -f "$d/analysis_v2.json" ]; then
      case "$d" in
        *500ps) bash code/round11_analyze_water_rollout.sh "$d" 500ps >> "$LOG" 2>&1 ;;
        *2p5ns)
          bash code/round11_analyze_water_rollout.sh "$d" 2500ps >> "$LOG" 2>&1
          nested="$d/nested_500ps"
          mkdir -p "$nested"
          if [ ! -f "$nested/trajectory.extxyz" ]; then
            /data1/wyd/envs/mlip/bin/python code/round11_trim_extxyz.py --input "$d/trajectory.extxyz" --output "$nested/trajectory.extxyz" --max-frames 100001 >> "$LOG" 2>&1
          fi
          bash code/round11_analyze_water_rollout.sh "$d" 500ps "$nested/trajectory.extxyz" >> "$LOG" 2>&1
          ;;
      esac
    fi
  done
  sleep 300
done
