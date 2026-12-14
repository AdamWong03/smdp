#!/usr/bin/env bash
# Quartz remaining 1 ns, in two batches of 18 to fit the shared GPU.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU=${GPU:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
GROUP=${1:-orig}

if [ "$GROUP" = "orig" ]; then
  LIST="orig_A runs/dsrt_c_v2_quartz_A_50k/best.pt|orig_B runs/dsrt_c_v2_quartz_B_50k/best.pt|orig_C runs/dsrt_c_v2_quartz_C_50k/best.pt"
else
  LIST="ind_A runs/dsrt_independent_quartz_A_50k/best.pt|ind_B runs/dsrt_independent_quartz_B_50k/best.pt|ind_C runs/dsrt_independent_quartz_C_50k/best.pt"
fi

echo "$LIST" | tr '|' '\n' | while read -r spec; do
  [ -z "$spec" ] && continue
  set -- $spec; tag=$1; ck=$2
  for f in 0 150 450 750 900 1050; do
    out=results/round7_quartz_1ns/${tag}_val${f}_1ns
    mkdir -p "$out"
    setsid nohup env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      nice -n 10 $PY code/run_dsrt_rollout.py --checkpoint "$ck" \
      --initial "results/round7_quartz_init/val${f}_seed42.extxyz" --frame 0 \
      --ensemble nvt --steps 33333 --timestep 30 --tdamp 75 --temperature 300 \
      --seed 42 --extra-dof 3 --zero-angular-every 0 --zero-linear-every 1 \
      --write-every 1 --output "$out/trajectory.extxyz" \
      > "logs/round7_quartz_${tag}_val${f}_1ns.log" 2>&1 < /dev/null &
  done
done
