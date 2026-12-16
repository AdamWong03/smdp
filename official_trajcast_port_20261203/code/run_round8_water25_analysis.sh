#!/usr/bin/env bash
# Analyze completed 2.5 ns Water B/C VAL0/VAL600 runs using trimmed part1
# (frames 0..300000) plus part2 (frames 1..200000 via analyzer skip-first).
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz

run_tag() {
  local tag=$1
  local out=results/round7_water_2p5ns/${tag}_seed42_2p5ns
  local p1=$out/trajectory_part1_trimmed.extxyz
  local p2=$out/trajectory_part2.extxyz
  if [ ! -f "$p2" ] || ! tail -c 100 "$out/trajectory_part2.protocol.json" >/dev/null 2>&1; then
    echo "missing part2 for $tag"; return 0
  fi
  if ! tail -c 80 "logs/round7_water_${tag}_seed42_2p5ns_part2.log" 2>/dev/null | grep -q completed; then
    echo "incomplete part2 for $tag"; return 0
  fi
  echo "[$(date -Is)] start $tag"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
    --trajectory "$p1" "$p2" --output "$out/com_coupling.json" \
    --system water --dt-fs 5 --extra-dof 6 --stride 100 \
    --window-ps 100 --vdos-stride 2 > "logs/r8_${tag}_com.log" 2>&1
  echo "[$(date -Is)] com $tag rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
    --trajectory "$p1" "$p2" --reference "$REF" \
    --output "$out/analysis_v2.json" --thermalization-frames 4000 \
    --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
    --fit-intervals 50-400,100-400,200-2000 \
    --block-ps 100 --block-fit 10-90 --motion-stride 100 \
    --skip-vacf --skip-block-rdf > "logs/r8_${tag}_analysis.log" 2>&1
  echo "[$(date -Is)] analysis $tag rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/detect_water_events.py \
    --trajectory "$p1" "$p2" --output "$out/events.json" --stride 20 \
    > "logs/r8_${tag}_events.log" 2>&1
  echo "[$(date -Is)] events $tag rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_vdos_windows.py \
    --trajectory "$p1" "$p2" --output "$out/vdos_windows.json" \
    --thermalization-frames 4000 --window-frames 20000 \
    --stride-frames 20000 > "logs/r8_${tag}_vdos.log" 2>&1
  echo "[$(date -Is)] vdos $tag rc=$?"
}

export PY
export REF 2>/dev/null || true
export -f run_tag
printf "%s\n" B_val0 B_val600 C_val0 C_val600 | xargs -P 2 -I{} bash -c 'run_tag "$@"' _ {}
echo "[$(date -Is)] all 2.5ns analyses done"
