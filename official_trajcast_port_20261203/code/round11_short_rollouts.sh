#!/usr/bin/env bash
# Round-11 D2 frozen-checkpoint short rollouts (20 ps = 4000 steps).
# Usage: round11_short_rollouts.sh <gpu_uuid> <label> [label...]
# Labels: <seed1|seed2>_<B|C>_<C|D|E|B>_val<0|600>
set -u
if [ $# -lt 2 ]; then echo "usage: $0 gpu_uuid label..." >&2; exit 2; fi
GPU=$1; shift
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
run_one() {
  local label=$1 gpu=$2
  local seed ckpt_tag variant val src seed_dir ck
  IFS='_' read -r seed ckpt_tag variant val <<< "$label"
  if [ "$seed" = "seed1" ]; then seed_dir=runs/dsrt_c_v2_water_${ckpt_tag}_50k; else seed_dir=runs/dsrt_independent_water_${ckpt_tag}_50k; fi
  ck="${seed_dir}/best.pt"
  case "$variant" in
    C) src="--collective-position-source current --collective-velocity-source current" ;;
    D) src="--collective-position-source proposed --collective-velocity-source current" ;;
    E) src="--collective-position-source current --collective-velocity-source proposed" ;;
    B) src="--collective-position-source proposed --collective-velocity-source proposed" ;;
    *) echo "unknown variant $variant" >&2; return 2 ;;
  esac
  local frame=${val#val}
  local out=results/round11/mechanism/rollouts/${label}_20ps
  local log=logs/round11_mech_rollout_${label}_20ps.log
  exec 8>"/tmp/r11_short_${label}.lock"
  if ! flock -n 8; then echo "locked $label"; return 0; fi
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo "skip completed $label"; return 0; fi
  echo "[$(date -Is)] start $label on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py --checkpoint "$ck" --initial "$VAL" \
      --frame "$frame" --ensemble nvt --steps 4000 --timestep 5 --tdamp 50 \
      --temperature 300 --seed 42 --extra-dof 6 --zero-angular-every 100 \
      --zero-linear-every 1 --write-every 1 --diagnostics-log "$out/diagnostics.csv" \
      --diagnostics-every 200 $src --output "$out/trajectory.extxyz" > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo completed > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $label rc=$rc"
  return $rc
}
export -f run_one
for label in "$@"; do run_one "$label" "$GPU"; done
