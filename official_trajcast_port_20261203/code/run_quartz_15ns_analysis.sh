#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/quartz_30fs_full
PID=${1:-}
echo "[$(date -Is)] waiting for Quartz 15 ns rollout ${PID:-}"
while [ -n "${PID:-}" ] && kill -0 "$PID" 2>/dev/null; do sleep 120; done
n=$(grep -c '^Lattice' "$OUT/trajectory.extxyz" 2>/dev/null || echo 0)
echo "[$(date -Is)] frames=$n"
if [ "$n" -lt 500000 ]; then echo "incomplete; preserving partial"; exit 0; fi
$PY code/analyze_quartz.py --trajectory "$OUT/trajectory.extxyz" \
  --reference-rdf results/quartz_reference_rdf.json \
  --output "$OUT/analysis.json" > logs/quartz_30fs_analysis.log 2>&1
echo "[$(date -Is)] analysis exit=$?"
