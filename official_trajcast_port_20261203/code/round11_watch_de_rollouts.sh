#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
LOG=logs/round11_de_rollout_watcher.log
echo "[$(date -Is)] watcher start" >> $LOG
while true; do
  ok=1
  for spec in D_seed20261204 E_seed20261204 D_seed20261214 E_seed20261214; do
    [ -f "runs/round11_water_${spec}_50k/test_metrics.json" ] || ok=0
  done
  if [ $ok -eq 1 ] && ! pgrep -f 'train_official_dsrt.py --run runs/round11_water_' >/dev/null; then break; fi
  sleep 120
done
echo "[$(date -Is)] launching D/E 8x500ps rollouts" >> $LOG
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
specs=("D_seed20261204 0 $G0" "D_seed20261204 600 $G0" "E_seed20261204 0 $G0" "E_seed20261204 600 $G0" \
       "D_seed20261214 0 $G5" "D_seed20261214 600 $G5" "E_seed20261214 0 $G5" "E_seed20261214 600 $G5")
for spec in "${specs[@]}"; do
  set -- $spec; model=$1; fr=$2; gpu=$3
  out=results/round11/mechanism/rollouts/500ps/${model}_val${fr}_500ps
  bash code/round11_water_rollout_runner.sh "$out" "runs/round11_water_${model}_50k/best.pt" "$fr" 100000 "$gpu" \
    > "logs/round11_de_${model}_val${fr}_500ps_runner.log" 2>&1 &
done
wait
echo "[$(date -Is)] all D/E 500ps rollouts finished" >> $LOG
