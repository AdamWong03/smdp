#!/usr/bin/env bash
# Analyze completed independent-seed Water B/C VAL0/VAL600 2.5 ns runs.
# Two segments per run; analyzers skip the duplicate first frame of part2.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz

run_one() {
  local tag=$1 state=$2
  local out=results/round9_water_ind_2p5ns/${tag}_val${state}_seed42_2p5ns
  local p1=$out/trajectory_part1.extxyz
  local p2=$out/trajectory_part2.extxyz
  if [ ! -f "$p1" ] || [ ! -f "$p2" ] || [ ! -f "$out/state_500k.extxyz" ]; then
    echo "incomplete $tag $state"; return 0
  fi
  if ! tail -c 80 "logs/round9_water_ind_${tag}_val${state}_part2.log" 2>/dev/null | grep -q completed; then
    echo "phase2 not complete $tag $state"; return 0
  fi
  echo "[$(date -Is)] start $tag $state"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
    --trajectory "$p1" "$p2" --output "$out/com_coupling.json" \
    --system water --dt-fs 5 --extra-dof 6 --stride 100 \
    --window-ps 100 --vdos-stride 2 > "logs/r9_${tag}_${state}_com.log" 2>&1
  echo "[$(date -Is)] com $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
    --trajectory "$p1" "$p2" --reference "$REF" \
    --output "$out/analysis_v2.json" --thermalization-frames 4000 \
    --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
    --fit-intervals 50-400,100-400,200-2000 \
    --block-ps 100 --block-fit 10-90 --motion-stride 100 \
    --skip-vacf --skip-block-rdf > "logs/r9_${tag}_${state}_analysis.log" 2>&1
  echo "[$(date -Is)] analysis $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/detect_water_events.py \
    --trajectory "$p1" "$p2" --output "$out/events.json" --stride 20 \
    > "logs/r9_${tag}_${state}_events.log" 2>&1
  echo "[$(date -Is)] events $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_vdos_windows.py \
    --trajectory "$p1" "$p2" --output "$out/vdos_windows.json" \
    --thermalization-frames 4000 --window-frames 20000 \
    --stride-frames 20000 > "logs/r9_${tag}_${state}_vdos.log" 2>&1
  echo "[$(date -Is)] vdos $tag $state rc=$?"
  # If a sustained event exists, also produce normal-state statistics
  # before the event (same rule as Round 8 C VAL0).
  local ev_ps
  ev_ps=$($PY - <<PY
import json
d=json.load(open("$out/events.json"))
print(d.get("first_sustained_exchange_ps") or 0)
PY
)
  if [ "$ev_ps" != "0" ] && [ "$ev_ps" != "0.0" ]; then
    local nframes
    nframes=$(python3 - "$ev_ps" <<'PY'
import sys
print(max(10,int(float(sys.argv[1])*1000/5)+1))
PY
)
    mkdir -p "$out/normal_state"
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
      --trajectory "$p1" "$p2" --reference "$REF" \
      --output "$out/normal_state/analysis_v2.json" \
      --thermalization-frames 4000 --max-frames "$nframes" \
      --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
      --fit-intervals 50-400,100-400,200-2000 \
      --block-ps 100 --block-fit 10-90 --motion-stride 100 \
      --skip-vacf --skip-block-rdf > "logs/r9_${tag}_${state}_normal.log" 2>&1
    echo "[$(date -Is)] normal $tag $state rc=$?"
  fi
}

export PY REF 2>/dev/null || true
export -f run_one
printf "%s\n" "B:0" "B:600" "C:0" "C:600" | \
  xargs -P 4 -I{} bash -c 'tag=${1%%:*}; state=${1##*:}; run_one "$tag" "$state"' _ {}
echo "[$(date -Is)] all independent Water long analyses done"
