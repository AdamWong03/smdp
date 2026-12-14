#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
for tag in orig_B orig_C ind_B ind_C orig_A ind_A; do
  for f in 0 150 450 750 900 1050; do
    out=results/round7_quartz_1ns/${tag}_val${f}_1ns
    traj=$out/trajectory.extxyz
    if [ ! -f "$traj" ]; then echo "missing $tag$f"; continue; fi
    if ! tail -c 200 "logs/round7_quartz_${tag}_val${f}_1ns.log" | grep -q completed; then
      echo "incomplete $tag$f"; continue
    fi
    if [ ! -f "$out/com_coupling.json" ]; then
      env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_com_coupling.py \
        --trajectory "$traj" --output "$out/com_coupling.json" --system quartz \
        --dt-fs 30 --extra-dof 3 --stride 100 --window-ps 100 --vdos-stride 2 \
        > "logs/r7_q_${tag}_${f}_com.log" 2>&1
    fi
    if [ ! -f "$out/stability_v2.json" ]; then
      env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_quartz_stability_v2.py \
        --trajectory "$traj" --output "$out/stability_v2.json" --stride 10 \
        --metric-times-ns 0,0.5,1.0 --equilibration-ps 100 --msd-fit-ps 100-900 \
        > "logs/r7_q_${tag}_${f}_stability.log" 2>&1
    fi
    if [ ! -f "$out/analysis.json" ]; then
      env OMP_NUM_THREADS=1 nice -n 15 $PY code/analyze_quartz.py \
        --trajectory "$traj" --reference-rdf results/quartz_reference_rdf.json \
        --output "$out/analysis.json" --thermalization-frames 5000 \
        --block-ps 500 > "logs/r7_q_${tag}_${f}_rdf.log" 2>&1
    fi
    echo "[$(date -Is)] $tag$f done"
  done
done
