#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
BASE_RUN=runs/dsrt_round11_water_v1_seed20261218
LOG=logs/round11_third_seed_watcher.log
echo "[$(date -Is)] watcher start" >> $LOG
# 1. wait for base training/eval driver done
while true; do
  if [ -f "$BASE_RUN/test_metrics.json" ] && ! pgrep -f "train_official_dsrt.py --run $BASE_RUN" >/dev/null; then break; fi
  sleep 120
done
echo "[$(date -Is)] third-seed base complete; launching A/B/C continuations" >> $LOG
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
G2=GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900
launch_cont() {
  local tag=$1 gpu=$2
  local run=runs/round11_water_${tag}_seed20261218_50k
  local log=logs/round11_third_seed_${tag}_train.log
  env CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/train_official_dsrt.py --run "$run" --init-checkpoint "$BASE_RUN/best.pt" \
    > "$log" 2>&1
  echo "[$(date -Is)] continuation $tag rc=$?" >> $LOG
}
launch_cont A "$G0" & p1=$!
launch_cont B "$G5" & p2=$!
launch_cont C "$G2" & p3=$!
wait $p1; wait $p2; wait $p3
echo "[$(date -Is)] all third-seed continuations done" >> $LOG
# 2. wait for all three test metrics (written by train_relational end)
while true; do
  ok=1
  for t in A B C; do [ -f "runs/round11_water_${t}_seed20261218_50k/test_metrics.json" ] || ok=0; done
  [ $ok -eq 1 ] && break
  sleep 120
done
echo "[$(date -Is)] launching third-seed rollouts" >> $LOG
# A 500 ps VAL0/VAL600
bash code/round11_water_rollout_runner.sh results/round11/water_three_seed/rollouts/A_val0_500ps runs/round11_water_A_seed20261218_50k/best.pt 0 100000 "$G0" > logs/round11_third_A0_runner.log 2>&1 &
bash code/round11_water_rollout_runner.sh results/round11/water_three_seed/rollouts/A_val600_500ps runs/round11_water_A_seed20261218_50k/best.pt 600 100000 "$G5" > logs/round11_third_A600_runner.log 2>&1 &
# B/C 2.5 ns with state/rng save at 500 ps
for spec in "B 0 $G0" "B 600 $G5" "C 0 $G2" "C 600 $G0"; do
  set -- $spec; tag=$1; fr=$2; gpu=$3
  out=results/round11/water_three_seed/rollouts/${tag}_val${fr}_2p5ns
  mkdir -p "$out"
  bash code/round11_water_rollout_runner.sh "$out" "runs/round11_water_${tag}_seed20261218_50k/best.pt" "$fr" 500000 "$gpu" \
    --save-state-at-step 100000 --state-output "$out/state_500ps.extxyz" \
    --save-rng-at-step 100000 --rng-output "$out/rng_500ps.pt" \
    > "logs/round11_third_${tag}${fr}_runner.log" 2>&1 &
done
wait
echo "[$(date -Is)] all third-seed rollouts finished" >> $LOG
