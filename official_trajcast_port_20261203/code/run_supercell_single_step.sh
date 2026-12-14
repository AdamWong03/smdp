#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU=${GPU:-GPU-9e62da9a-1b28-25c8-e1a0-e96004a11a95}
for system in water quartz; do
  for tag in A B C; do
    out=size_generalization/single_step_${system}_${tag}.json
    if [ -f "$out" ]; then echo "skip $system $tag"; continue; fi
    echo "[$(date -Is)] single-step $system $tag"
    env CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
      $PY code/eval_supercell_single_step.py --system $system --model $tag \
      --checkpoint runs/dsrt_c_v2_${system}_${tag}_50k/best.pt \
      --output $out --batch-size 1 > logs/single_step_${system}_${tag}.log 2>&1
    echo "[$(date -Is)] rc=$? $system $tag"
  done
done
