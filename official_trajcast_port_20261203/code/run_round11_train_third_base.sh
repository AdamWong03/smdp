#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
RUN=runs/dsrt_round11_water_v1_seed20261218
LOG=logs/round11_third_base_train.log
GPU=${GPU:-GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900}
echo "[$(date -Is)] start third-seed base on GPU2"
env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
  "$PY" code/train_official_dsrt.py --run "$RUN" > "$LOG" 2>&1
rc=$?
echo "[$(date -Is)] base train rc=$rc"
if [ $rc -eq 0 ]; then
  echo "[$(date -Is)] evaluate base best"
  env CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 \
    "$PY" code/train_official_dsrt.py --run "$RUN" --evaluate-best > logs/round11_third_base_eval.log 2>&1
  echo "[$(date -Is)] base eval rc=$?"
fi
echo "[$(date -Is)] done third-seed base"
