#!/usr/bin/env bash
# Analyze completed Round-7 Water 2.5 ns corrected runs.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
for tag in B C; do
  for f in 0 600; do
    out=results/round7_water_2p5ns/${tag}_val${f}_seed42_2p5ns
    traj=$out/trajectory.extxyz
    if [ ! -f "$traj" ] || ! tail -c 200 "logs/round7_water_${tag}_val${f}_seed42_2p5ns.log" | grep -q completed; then
      echo "incomplete $tag$f"; continue
    fi
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
      --trajectory "$traj" --output "$out/com_coupling.json" --system water \
      --dt-fs 5 --extra-dof 6 --stride 100 --window-ps 100 --vdos-stride 2 \
      > "logs/r7_${tag}${f}_com.log" 2>&1
    echo "com $tag$f=$?"
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
      --trajectory "$traj" \
      --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz \
      --output "$out/analysis_v2.json" --thermalization-frames 4000 \
      --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
      --fit-intervals 50-400,100-400,200-2000 --block-ps 100 --block-fit 10-90 \
      --motion-stride 100 --skip-vacf --skip-block-rdf > "logs/r7_${tag}${f}_analysis.log" 2>&1
    echo "analysis $tag$f=$?"
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/detect_water_events.py \
      --trajectory "$traj" --output "$out/events.json" --stride 100 \
      > "logs/r7_${tag}${f}_events.log" 2>&1
    echo "events $tag$f=$?"
  done
done
