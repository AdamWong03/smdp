#!/usr/bin/env bash
# Round 10 task 3: matched 50 ps NVT evaluation of preselected B training
# stages (epoch20/40/60/best) for original and independent Water seeds.
# Same initial state (official VAL frame 0), stored velocities, round6-com-v1
# protocol (5 fs, 50 fs CSVR, linear every step, angular every 100, 3N-6).
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
VAL=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz
run_one() {
  local seed=$1 stage=$2 ckpt=$3
  local out=results/round10_training_seed_nvt/${seed}_${stage}_val0_50ps
  local log=logs/round10_nvt_${seed}_${stage}.log
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo "skip $seed $stage"; return 0; fi
  echo "[$(date -Is)] start $seed $stage"
  env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
    "$PY" code/run_dsrt_rollout.py --device cpu --checkpoint "$ckpt" \
      --initial "$VAL" --frame 0 --ensemble nvt --steps 10000 \
      --timestep 5 --tdamp 50 --temperature 300 --seed 42 \
      --extra-dof 6 --zero-angular-every 100 --zero-linear-every 1 \
      --write-every 1 --diagnostics-log "$out/diagnostics.csv" \
      --diagnostics-every 500 --output "$out/trajectory.extxyz" \
      > "$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo completed > "$out/COMPLETED"; fi
  echo "[$(date -Is)] done $seed $stage rc=$rc"
  return $rc
}
export PY VAL
export -f run_one
# Build job list: seed|stage|checkpoint
for seed in original independent; do
  if [ "$seed" = original ]; then base=runs/dsrt_c_v2_water_B_50k; else base=runs/dsrt_independent_water_B_50k; fi
  printf "%s\n" \
    "$seed|epoch20|$base/checkpoints/epoch_0020.pt" \
    "$seed|epoch40|$base/checkpoints/epoch_0040.pt" \
    "$seed|epoch60|$base/checkpoints/epoch_0060.pt" \
    "$seed|best|$base/best.pt"
done | xargs -P 4 -I{} bash -c 'IFS="|" read -r s st ck <<< "$1"; run_one "$s" "$st" "$ck"' _ {}
echo "[$(date -Is)] all Round10 NVT stage runs done"
