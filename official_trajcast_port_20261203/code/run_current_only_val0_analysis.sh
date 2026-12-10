#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/dsrt6A_mass_current_only/nvt_500ps_val0
PID=${1:-}
echo "[$(date -Is)] waiting for Current-Only val0 0.5 ns ${PID:-}"
while [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; do sleep 120; done
n=$(grep -c '^Lattice' "$OUT/trajectory.extxyz" 2>/dev/null || echo 0)
echo "[$(date -Is)] frames=$n"
if [ "$n" -lt 100000 ]; then echo "incomplete"; exit 0; fi
$PY code/analyze_rollout_v2.py --trajectory "$OUT/trajectory.extxyz" \
  --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz \
  --output "$OUT/analysis_v2.json" --thermalization-frames 4000 \
  --rdf-stride 50 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
  --fit-intervals 50-400,100-400,200-400 --block-ps 50 --block-fit 10-40 \
  --motion-stride 20 > logs/dsrt6A_mass_current_only_nvt_500ps_val0_analysis.log 2>&1
echo "[$(date -Is)] analysis exit=$?"
