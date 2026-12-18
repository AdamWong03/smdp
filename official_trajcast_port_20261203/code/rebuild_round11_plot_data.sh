#!/usr/bin/env bash
set -euo pipefail
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$PY" code/round11_build_plot_data.py
