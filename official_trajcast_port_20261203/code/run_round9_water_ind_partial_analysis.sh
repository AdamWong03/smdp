#!/usr/bin/env bash
# Interim analysis of completed phase-1 (1.25 ns) segments only.
# Phase-2 (to 2.5 ns) continues separately; these outputs are clearly
# labeled partial and must not be reported as the full 2.5 ns matrix.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz
BASE=results/round9_water_ind_1p25ns_partial

run_one() {
  local tag=$1 state=$2
  local src=results/round9_water_ind_2p5ns/${tag}_val${state}_seed42_2p5ns/trajectory_part1.extxyz
  local out=$BASE/${tag}_val${state}_seed42_1p25ns
  mkdir -p "$out"
  mkdir -p "$out"
  if [ ! -f "$src" ]; then echo "missing $src"; return 0; fi
  echo "[$(date -Is)] start partial $tag $state"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
    --trajectory "$src" --reference "$REF" \
    --output "$out/analysis_v2.json" --thermalization-frames 4000 \
    --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
    --fit-intervals 50-400,100-400,200-1000 \
    --block-ps 100 --block-fit 10-90 --motion-stride 100 \
    --skip-vacf --skip-block-rdf > "$out/analysis.log" 2>&1
  echo "[$(date -Is)] analysis $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/detect_water_events.py \
    --trajectory "$src" --output "$out/events.json" --stride 20 \
    > "$out/events.log" 2>&1
  echo "[$(date -Is)] events $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
    --trajectory "$src" --output "$out/com_coupling.json" \
    --system water --dt-fs 5 --extra-dof 6 --stride 100 \
    --window-ps 100 --vdos-stride 2 > "$out/com.log" 2>&1
  echo "[$(date -Is)] com $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_vdos_windows.py \
    --trajectory "$src" --output "$out/vdos_windows.json" \
    --thermalization-frames 4000 --window-frames 20000 \
    --stride-frames 20000 > "$out/vdos.log" 2>&1
  echo "[$(date -Is)] vdos $tag $state rc=$?"
}
export PY REF BASE
export -f run_one
printf "%s\n" "B:0" "B:600" "C:0" "C:600" | \
  xargs -P 4 -I{} bash -c 'tag=${1%%:*}; state=${1##*:}; run_one "$tag" "$state"' _ {}
echo "[$(date -Is)] partial 1.25ns analyses done"
