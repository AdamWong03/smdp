#!/usr/bin/env bash
# Stage-by-stage momentum audit for the six Quartz checkpoints.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
GPU=${GPU:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
OUT=results/round6_momentum_audit
mkdir -p "$OUT"

for spec in \
  "orig_A runs/dsrt_c_v2_quartz_A_50k/best.pt" \
  "orig_B runs/dsrt_c_v2_quartz_B_50k/best.pt" \
  "orig_C runs/dsrt_c_v2_quartz_C_50k/best.pt" \
  "ind_A runs/dsrt_independent_quartz_A_50k/best.pt" \
  "ind_B runs/dsrt_independent_quartz_B_50k/best.pt" \
  "ind_C runs/dsrt_independent_quartz_C_50k/best.pt"; do
  set -- $spec; tag=$1; ck=$2
  for ens in nve nvt; do
    for inj in 0 0.00001; do
      env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=2 nice -n 15 \
        $PY code/audit_momentum_chain.py --checkpoint "$ck" \
        --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_quartz/dataset/quartz/val.extxyz \
        --frame 300 --ensemble "$ens" --timestep 30 --tdamp 75 \
        --extra-dof 3 --steps 200 --inject-com "$inj" \
        --output "$OUT/${tag}_${ens}_${inj}.json" \
        > "logs/round6_audit_${tag}_${ens}_${inj}.log" 2>&1
      echo "[$(date -Is)] $tag $ens $inj exit=$?"
    done
  done
done
