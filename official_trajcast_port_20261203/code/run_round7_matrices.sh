#!/usr/bin/env bash
# Round-7 medium-time matrix under the unified COM protocol.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU_Q=${GPU_Q:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
GPU_W=${GPU_W:-GPU-ed405bf3-4069-2d20-0432-9ecda26de366}
MODE=${1:-all}

if [ "$MODE" = "quartz1" ] || [ "$MODE" = "all" ]; then
  for spec in \
    "orig_A runs/dsrt_c_v2_quartz_A_50k/best.pt" \
    "orig_B runs/dsrt_c_v2_quartz_B_50k/best.pt" \
    "orig_C runs/dsrt_c_v2_quartz_C_50k/best.pt" \
    "ind_A runs/dsrt_independent_quartz_A_50k/best.pt" \
    "ind_B runs/dsrt_independent_quartz_B_50k/best.pt" \
    "ind_C runs/dsrt_independent_quartz_C_50k/best.pt"; do
    set -- $spec; tag=$1; ck=$2
    for f in 0 150 450 750 900 1050; do
      out=results/round7_quartz_1ns/${tag}_val${f}_1ns
      mkdir -p "$out"
      setsid nohup env CUDA_VISIBLE_DEVICES="$GPU_Q" OMP_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        nice -n 10 $PY code/run_dsrt_rollout.py --checkpoint "$ck" \
        --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_quartz/dataset/quartz/val.extxyz \
        --frame "$f" --ensemble nvt --steps 33333 --timestep 30 --tdamp 75 \
        --temperature 300 --seed 42 --extra-dof 3 --zero-angular-every 0 \
        --zero-linear-every 1 --init-velocities --write-every 1 \
        --output "$out/trajectory.extxyz" \
        > "logs/round7_quartz_${tag}_val${f}_1ns.log" 2>&1 < /dev/null &
    done
  done
fi

if [ "$MODE" = "water05" ] || [ "$MODE" = "all" ]; then
  for spec in \
    "B runs/dsrt_c_v2_water_B_50k/best.pt" \
    "C runs/dsrt_c_v2_water_C_50k/best.pt"; do
    set -- $spec; tag=$1; ck=$2
    for seed in 42 43; do
      for f in 0 300 600 900; do
        if [ "$seed" = "42" ] && { [ "$f" = "0" ] || [ "$f" = "600" ]; }; then continue; fi
        out=results/round7_water_05ns/${tag}_val${f}_seed${seed}_500ps
        mkdir -p "$out"
        setsid nohup env CUDA_VISIBLE_DEVICES="$GPU_W" OMP_NUM_THREADS=1 \
          MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          nice -n 10 $PY code/run_dsrt_rollout.py --checkpoint "$ck" \
          --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz \
          --frame "$f" --ensemble nvt --steps 100000 --timestep 5 --tdamp 50 \
          --temperature 300 --seed "$seed" --extra-dof 6 --zero-angular-every 100 \
          --zero-linear-every 1 --write-every 1 \
          --diagnostics-log "$out/diagnostics.csv" --diagnostics-every 100 \
          --output "$out/trajectory.extxyz" \
          > "logs/round7_water_${tag}_val${f}_seed${seed}_500ps.log" 2>&1 < /dev/null &
      done
    done
  done
  for f in 300 900; do
    out=results/round7_water_05ns/A_val${f}_seed42_500ps
    mkdir -p "$out"
    setsid nohup env CUDA_VISIBLE_DEVICES="$GPU_W" OMP_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      nice -n 10 $PY code/run_dsrt_rollout.py \
      --checkpoint runs/dsrt_c_v2_water_A_50k/best.pt \
      --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz \
      --frame "$f" --ensemble nvt --steps 100000 --timestep 5 --tdamp 50 \
      --temperature 300 --seed 42 --extra-dof 6 --zero-angular-every 100 \
      --zero-linear-every 1 --write-every 1 \
      --diagnostics-log "$out/diagnostics.csv" --diagnostics-every 100 \
      --output "$out/trajectory.extxyz" \
      > "logs/round7_water_A_val${f}_seed42_500ps.log" 2>&1 < /dev/null &
  done
fi
