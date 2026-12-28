#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash code/round16_run_16a.sh <16A_official_fp32|16A_dsrtv3_direct|16A_dsrtv3_ballistic> <gpu_id> [microbatch_size]"
  exit 1
fi

ARM="$1"
GPU="$2"
MICRO="${3:-}"
PY="/data1/wyd/envs/mlip/bin/python"
ROOT="/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p runs logs

echo "[16A] Preflight check..."
$PY code/test_round16_arch.py

echo "[16A] Launching $ARM on GPU $GPU ${MICRO:+microbatch=$MICRO}..."
if [ -n "$MICRO" ]; then
  $PY code/round16_arch_train.py --arm "$ARM" --device cuda:0 --microbatch-size "$MICRO" \
    2>&1 | tee "runs/round16_${ARM}_seed1.stdout.log"
else
  $PY code/round16_arch_train.py --arm "$ARM" --device cuda:0 \
    2>&1 | tee "runs/round16_${ARM}_seed1.stdout.log"
fi
