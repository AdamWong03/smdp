#!/usr/bin/env bash
# Extra worker draining any uncompleted/unlocked short labels on a free GPU slot.
set -u
GPU=${1:?gpu uuid}
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
labels=()
for seed in seed2 seed1; do
  for ck in C B; do
    for var in B D E C; do
      for val in 600 0; do
        labels+=("${seed}_${ck}_${var}_val${val}")
      done
    done
  done
done
while true; do
  done_any=0
  for label in "${labels[@]}"; do
    out=results/round11/mechanism/rollouts/${label}_20ps
    [ -f "$out/COMPLETED" ] && continue
    # nonblocking quick skip if lock held
    if (exec 9>"/tmp/r11_short_${label}.lock"; flock -n 9) 2>/dev/null; then
      done_any=1
      bash code/round11_short_rollouts.sh "$GPU" "$label" || true
      break
    fi
  done
  [ $done_any -eq 0 ] && break
  sleep 3
done
echo "[$(date -Is)] helper done" >> logs/round11_short_helper.log
