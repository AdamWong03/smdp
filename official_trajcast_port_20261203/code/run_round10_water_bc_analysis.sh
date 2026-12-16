#!/usr/bin/env bash
# Analyze completed Round-10 Water B/C VAL300/VAL900 2.5 ns controls.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz

run_one() {
  local tag=$1 state=$2
  local out=results/round10_water_formal_bc/${tag}_val${state}_seed42_2p5ns
  if [ ! -f "$out/COMPLETED" ] || [ ! -f "$out/trajectory.extxyz" ]; then
    echo "skip incomplete $tag $state"; return 0
  fi
  if [ -f "$out/analysis_v2.json" ] && [ -f "$out/com_coupling.json" ] && [ -f "$out/events.json" ] && [ -f "$out/vdos_windows.json" ]; then
    echo "skip analyzed $tag $state"; return 0
  fi
  echo "[$(date -Is)] start $tag $state"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
    --trajectory "$out/trajectory.extxyz" --output "$out/com_coupling.json" \
    --system water --dt-fs 5 --extra-dof 6 --stride 100 \
    --window-ps 100 --vdos-stride 2 > "$out/com_coupling.log" 2>&1
  echo "[$(date -Is)] com $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
    --trajectory "$out/trajectory.extxyz" --reference "$REF" \
    --output "$out/analysis_v2.json" --thermalization-frames 4000 \
    --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
    --fit-intervals 50-400,100-400,200-2000 \
    --block-ps 100 --block-fit 10-90 --motion-stride 100 \
    --skip-vacf --skip-block-rdf > "$out/analysis_v2.log" 2>&1
  echo "[$(date -Is)] analysis $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/detect_water_events.py \
    --trajectory "$out/trajectory.extxyz" --output "$out/events.json" \
    --stride 20 > "$out/events.log" 2>&1
  echo "[$(date -Is)] events $tag $state rc=$?"
  env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_vdos_windows.py \
    --trajectory "$out/trajectory.extxyz" --output "$out/vdos_windows.json" \
    --thermalization-frames 4000 --window-frames 20000 \
    --stride-frames 20000 > "$out/vdos.log" 2>&1
  echo "[$(date -Is)] vdos $tag $state rc=$?"
  local ev
  ev=$($PY - <<PY
import json
d=json.load(open("$out/events.json"))
print(d.get("first_sustained_exchange_ps") or 0)
PY
)
  if [ "$ev" != "0" ] && [ "$ev" != "0.0" ]; then
    local nframes
    nframes=$(python3 - "$ev" <<'PY'
import sys
print(max(4001, int(float(sys.argv[1]) * 1000 / 5) + 1))
PY
)
    mkdir -p "$out/normal_state"
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_rollout_v2.py \
      --trajectory "$out/trajectory.extxyz" --reference "$REF" \
      --output "$out/normal_state/analysis_v2.json" \
      --thermalization-frames 4000 --max-frames "$nframes" \
      --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
      --fit-intervals 50-400,100-400,200-2000 \
      --block-ps 100 --block-fit 10-90 --motion-stride 100 \
      --skip-vacf --skip-block-rdf > "$out/normal_state.log" 2>&1
    echo "[$(date -Is)] normal $tag $state rc=$?"
  fi
}

export PY REF
export -f run_one
printf "%s\n" "B:300" "C:300" "B:900" "C:900" | \
  xargs -P 4 -I{} bash -c 'tag=${1%%:*}; state=${1##*:}; run_one "$tag" "$state"' _ {}
echo "[$(date -Is)] all Round10 Water B/C VAL300/900 analyses done"
