#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
source code/run_round11_train_mech.sh
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
launch_from_spec D 20261204 "$G0" & p1=$!
launch_from_spec E 20261204 "$G0" & p2=$!
launch_from_spec D 20261214 "$G5" & p3=$!
launch_from_spec E 20261214 "$G5" & p4=$!
wait $p1; r1=$?; wait $p2; r2=$?; wait $p3; r3=$?; wait $p4; r4=$?
echo "[$(date -Is)] all mech trainings done rcs=$r1,$r2,$r3,$r4"
