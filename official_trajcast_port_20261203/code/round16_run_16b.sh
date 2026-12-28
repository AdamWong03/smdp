#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: bash code/round16_run_16b.sh <seed1|seed2|seed3> <R16_Aug|R16_Rev1|R16_Rev2> <gpu_id>"
  exit 1
fi

SEED="$1"
ARM="$2"
GPU="$3"
PY="/data1/wyd/envs/mlip/bin/python"
ROOT="/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p runs logs

echo "[16B] Preflight check..."
$PY code/test_round16_trev.py

echo "[16B] Launching $SEED $ARM on GPU $GPU..."
$PY code/round16_trev_train.py --seed "$SEED" --arm "$ARM" --device cuda:0 \
  2>&1 | tee "runs/round16_16b_${SEED}_${ARM}.stdout.log"
