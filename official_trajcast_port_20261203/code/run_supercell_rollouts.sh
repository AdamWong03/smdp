#!/usr/bin/env bash
# Short zero-shot supercell rollouts for frozen A/B/C (Water 1536, Quartz 1296).
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU=${GPU:-GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85}
STEPS=${STEPS:-200}
TIMINGS=size_generalization/rollout_timings.tsv
printf "system\ttag\tsteps\twall_seconds\tseconds_per_step\tinitial_T_K\n" > "$TIMINGS"

run_one() {
  local system=$1 tag=$2
  local out=size_generalization/rollout_${system}_${tag}
  local log=logs/supercell_rollout_${system}_${tag}.log
  if [ "$system" = water ]; then
    extra=(--timestep 5 --tdamp 50 --extra-dof 6 --zero-angular-every 100)
  else
    extra=(--timestep 30 --tdamp 75 --extra-dof 3 --zero-angular-every 0)
  fi
  mkdir -p "$out"
  local t0=$(date +%s.%N)
  env CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    $PY code/run_dsrt_rollout.py \
      --checkpoint runs/dsrt_c_v2_${system}_${tag}_50k/best.pt \
      --initial size_generalization/${system}_super_initial.extxyz --frame 0 \
      --ensemble nvt --steps $STEPS --temperature 300 --seed 42 \
      --zero-linear-every 1 --write-every 1 --output "$out/trajectory.extxyz" \
      "${extra[@]}" > "$log" 2>&1
  local rc=$?
  local t1=$(date +%s.%N)
  local dt=$(python3 -c "print($t1-$t0)")
  local tin=$(/data1/wyd/envs/mlip/bin/python -c "import json;print(json.load(open('$out/trajectory.protocol.json'))['initial_temperature_K'])" 2>/dev/null || echo NA)
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$system" "$tag" "$STEPS" "$dt" \
    "$(python3 -c "print($dt/$STEPS)")" "$tin" >> "$TIMINGS"
  echo "[$(date -Is)] $system $tag rc=$rc wall=${dt}s"
}

for system in water quartz; do
  for tag in A B C; do
    run_one "$system" "$tag"
  done
done
