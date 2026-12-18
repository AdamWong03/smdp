#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz
TRAJ=results/long_published_val0_500ps/trajectory.extxyz
OUT=results/round11/official_trajcast/native_val0_500ps_reanalysis
env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_rollout_v2.py --trajectory "$TRAJ" --reference "$REF" --output "$OUT/analysis_v2.json" --thermalization-frames 4000 --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 --fit-intervals 50-400,100-400,200-500 --block-ps 100 --block-fit 10-90 --motion-stride 100 --skip-vacf --skip-block-rdf > "$OUT/analysis_v2.log" 2>&1
echo "analysis rc=$?"
env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/detect_water_events.py --trajectory "$TRAJ" --output "$OUT/events.json" --stride 20 > "$OUT/events.log" 2>&1
echo "events rc=$?"
