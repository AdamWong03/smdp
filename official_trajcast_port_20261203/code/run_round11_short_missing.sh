#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
G2=GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900
G4=GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85
vals=(seed1_B_C_val600 seed1_B_E_val600 seed1_C_C_val600 seed1_C_E_val600 seed2_B_C_val600 seed2_B_E_val600 seed2_C_C_val600 seed2_C_E_val600)
printf '%s\n' "${vals[@]}" | xargs -P 2 -I{} bash code/round11_short_rollouts.sh "$G2" {} > logs/round11_short_group1_restart.log 2>&1 &
p1=$!
DB=(seed1_B_D_val600 seed1_B_B_val600 seed1_C_D_val600 seed1_C_B_val600 seed2_B_D_val600 seed2_B_B_val600 seed2_C_D_val600 seed2_C_B_val600)
printf '%s\n' "${DB[@]}" | xargs -P 1 -I{} bash code/round11_short_rollouts.sh "$G4" {} > logs/round11_short_group3_restart.log 2>&1 &
p2=$!
wait $p1; wait $p2
echo "[$(date -Is)] missing short groups done" >> logs/round11_short_missing_done.log
