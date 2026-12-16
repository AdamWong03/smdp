#!/usr/bin/env bash
# Analyze completed Quartz B/C VAL300/VAL600 15 ns paired runs.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python

run_tag() {
  local tag=$1 state=$2
  local out=results/round7_quartz_15ns/${tag}_val${state}_seed42_15ns
  local log=logs/round7_quartz15_${tag}_val${state}.log
  if [ ! -f "$out/trajectory.extxyz" ]; then
    echo "incomplete $tag $state (no trajectory)"; return 0
  fi
  if [ ! -f "$out/COMPLETED" ] && ! tail -c 80 "$log" 2>/dev/null | grep -q completed; then
    echo "incomplete $tag $state (log)"; return 0
  fi
  echo "[$(date -Is)] start $tag $state"
  if [ ! -f "$out/com_coupling.json" ]; then
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
      --trajectory "$out/trajectory.extxyz" --output "$out/com_coupling.json" \
      --system quartz --dt-fs 30 --extra-dof 3 --stride 100 \
      --window-ps 100 --vdos-stride 2 > "logs/r8_q15_${tag}_${state}_com.log" 2>&1
  fi
  echo "[$(date -Is)] com $tag $state rc=$?"
  if [ ! -f "$out/stability_v2.json" ]; then
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_quartz_stability_v2.py \
      --trajectory "$out/trajectory.extxyz" --output "$out/stability_v2.json" \
      --stride 10 --metric-times-ns 0,0.5,1,2,5,10,15 --equilibration-ps 100 \
      --msd-fit-ps 100-1400 > "logs/r8_q15_${tag}_${state}_stability.log" 2>&1
  fi
  echo "[$(date -Is)] stability $tag $state rc=$?"
  if [ ! -f "$out/analysis.json" ]; then
    env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_quartz.py \
      --trajectory "$out/trajectory.extxyz" --reference-rdf results/quartz_reference_rdf_official_snapshot.json \
      --output "$out/analysis.json" --thermalization-frames 3333 \
      --block-ps 1000 > "logs/r8_q15_${tag}_${state}_rdf.log" 2>&1
  fi
  echo "[$(date -Is)] rdf $tag $state rc=$?"
}

export PY
export REF 2>/dev/null || true
export -f run_tag
printf "%s\n" "orig_B:300" "orig_B:600" "orig_C:300" "orig_C:600" \
  "ind_B:300" "ind_B:600" "ind_C:300" "ind_C:600" | \
  xargs -P 2 -I{} bash -c 'tag=${1%%:*}; state=${1##*:}; run_tag "$tag" "$state"' _ {}
echo "[$(date -Is)] all Quartz 15ns analyses done"
