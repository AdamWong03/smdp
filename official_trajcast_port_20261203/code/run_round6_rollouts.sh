#!/usr/bin/env bash
# Round-6 corrected-protocol rollouts: zero linear momentum every step.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU=${GPU:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
MODE=${1:-quartz}

if [ "$MODE" = "quartz" ]; then
  for spec in \
    "orig_A runs/dsrt_c_v2_quartz_A_50k/best.pt" \
    "orig_B runs/dsrt_c_v2_quartz_B_50k/best.pt" \
    "orig_C runs/dsrt_c_v2_quartz_C_50k/best.pt" \
    "ind_A runs/dsrt_independent_quartz_A_50k/best.pt" \
    "ind_B runs/dsrt_independent_quartz_B_50k/best.pt" \
    "ind_C runs/dsrt_independent_quartz_C_50k/best.pt"; do
    set -- $spec; tag=$1; ck=$2
    for f in 300 600; do
      out=results/round6_quartz_linear/${tag}_val${f}_1ns
      mkdir -p "$out"
      setsid nohup env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 \
        MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        nice -n 10 $PY code/run_dsrt_rollout.py --checkpoint "$ck" \
        --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_quartz/dataset/quartz/val.extxyz \
        --frame "$f" --ensemble nvt --steps 33333 --timestep 30 --tdamp 75 \
        --temperature 300 --seed 42 --extra-dof 3 --zero-angular-every 0 \
        --zero-linear-every 1 --init-velocities --write-every 1 \
        --output "$out/trajectory.extxyz" \
        > "logs/round6_quartz_${tag}_val${f}_1ns.log" 2>&1 < /dev/null &
    done
  done
fi

if [ "$MODE" = "water" ]; then
  for spec in \
    "A runs/dsrt_c_v2_water_A_50k/best.pt" \
    "B runs/dsrt_c_v2_water_B_50k/best.pt" \
    "C runs/dsrt_c_v2_water_C_50k/best.pt"; do
    set -- $spec; tag=$1; ck=$2
    for f in 0 600; do
      out=results/round6_water_linear/${tag}_val${f}_500ps
      mkdir -p "$out"
      setsid nohup env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 \
        MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        nice -n 10 $PY code/run_dsrt_rollout.py --checkpoint "$ck" \
        --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz \
        --frame "$f" --ensemble nvt --steps 100000 --timestep 5 --tdamp 50 \
        --temperature 300 --seed 42 --extra-dof 6 --zero-angular-every 100 \
        --zero-linear-every 1 --write-every 1 \
        --diagnostics-log "$out/diagnostics.csv" --diagnostics-every 100 \
        --output "$out/trajectory.extxyz" \
        > "logs/round6_water_${tag}_val${f}_500ps.log" 2>&1 < /dev/null &
    done
  done
fi
