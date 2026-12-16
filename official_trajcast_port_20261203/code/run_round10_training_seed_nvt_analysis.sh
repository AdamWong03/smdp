#!/usr/bin/env bash
# Analyze completed Round-10 training-stage 50 ps NVT trajectories.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz

run_one() {
  local dir=$1
  local name=$(basename "$dir")
  local out=results/round10_training_seed_nvt/$name
  if [ ! -f "$out/COMPLETED" ] || [ ! -f "$out/trajectory.extxyz" ]; then
    echo "skip incomplete $name"; return 0
  fi
  if [ -f "$out/analysis_v2.json" ] && [ -f "$out/com_coupling.json" ] && [ -f "$out/events.json" ]; then
    echo "skip analyzed $name"; return 0
  fi
  echo "[$(date -Is)] analyze $name"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_rollout_v2.py \
    --trajectory "$out/trajectory.extxyz" --reference "$REF" \
    --output "$out/analysis_v2.json" --thermalization-frames 4000 \
    --rdf-stride 10 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
    --fit-intervals 5-25,10-25 --block-ps 5 --block-fit 1-4 \
    --motion-stride 20 --skip-block-rdf > "$out/analysis_v2.log" 2>&1
  echo "[$(date -Is)] analysis $name rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_com_coupling.py \
    --trajectory "$out/trajectory.extxyz" --output "$out/com_coupling.json" \
    --system water --dt-fs 5 --extra-dof 6 --stride 100 \
    --window-ps 10 --vdos-stride 2 > "$out/com_coupling.log" 2>&1
  echo "[$(date -Is)] com $name rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/detect_water_events.py \
    --trajectory "$out/trajectory.extxyz" --output "$out/events.json" \
    --stride 20 > "$out/events.log" 2>&1
  echo "[$(date -Is)] events $name rc=$?"
}

export PY REF
export -f run_one
find results/round10_training_seed_nvt -mindepth 1 -maxdepth 1 -type d | sort | \
  xargs -P 4 -I{} bash -c 'run_one "$@"' _ {}
echo "[$(date -Is)] all Round10 NVT stage analyses done"
