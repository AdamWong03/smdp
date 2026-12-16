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
  local seed=$1 stage=$2 ckpt=$3 gpu=$4
  local out=results/round10_training_seed_nvt/${seed}_${stage}_val0_50ps
  local log=logs/round10_nvt_${seed}_${stage}.log
  mkdir -p "$out"
  if [ -f "$out/COMPLETED" ]; then echo "skip $seed $stage"; return 0; fi
  echo "[$(date -Is)] start $seed $stage on $gpu"
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/run_dsrt_rollout.py --checkpoint "$ckpt" \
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

G1=GPU-e021d5a1-42fd-70cc-8dd1-08de8f1d8987
G3=GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454

# original wave
run_one original epoch20 runs/dsrt_c_v2_water_B_50k/checkpoints/epoch_0020.pt "$G1" & a=$!
run_one original epoch40 runs/dsrt_c_v2_water_B_50k/checkpoints/epoch_0040.pt "$G3" & b=$!
run_one original epoch60 runs/dsrt_c_v2_water_B_50k/checkpoints/epoch_0060.pt "$G5" & c=$!
run_one original best runs/dsrt_c_v2_water_B_50k/best.pt "$G0" & d=$!
wait $a; r1=$?; wait $b; r2=$?; wait $c; r3=$?; wait $d; r4=$?
echo "[$(date -Is)] original wave done rcs=$r1,$r2,$r3,$r4"

# independent wave
run_one independent epoch20 runs/dsrt_independent_water_B_50k/checkpoints/epoch_0020.pt "$G1" & a=$!
run_one independent epoch40 runs/dsrt_independent_water_B_50k/checkpoints/epoch_0040.pt "$G3" & b=$!
run_one independent epoch60 runs/dsrt_independent_water_B_50k/checkpoints/epoch_0060.pt "$G5" & c=$!
run_one independent best runs/dsrt_independent_water_B_50k/best.pt "$G0" & d=$!
wait $a; r1=$?; wait $b; r2=$?; wait $c; r3=$?; wait $d; r4=$?
echo "[$(date -Is)] independent wave done rcs=$r1,$r2,$r3,$r4"
echo "[$(date -Is)] all Round10 NVT stage runs done"
