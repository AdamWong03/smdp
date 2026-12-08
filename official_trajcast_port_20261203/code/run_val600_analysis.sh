#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/long_6A_mass_val600_2p5ns
echo "[$(date -Is)] waiting for val600 rollout"
while pgrep -f 'run_dsrt_rollout.py.*val600_2p5ns' >/dev/null; do sleep 120; done
n=$(grep -c '^Lattice' "$OUT/trajectory.extxyz" 2>/dev/null || echo 0)
echo "[$(date -Is)] frames=$n"
if [ "$n" -lt 500000 ]; then echo "incomplete; preserving partial"; exit 0; fi
$PY code/analyze_combined_2p5ns.py --part1 "$OUT/trajectory.extxyz" \
  --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz \
  --output "$OUT/analysis_combined_2p5ns.json" --equilibration-frames 50000 \
  --stride 10 --motion-stride 50 --rdf-stride 50 --block-ps 100 --vdos-window-frames 20000 \
  > logs/long_6A_mass_val600_2p5ns_analysis.log 2>&1
echo "[$(date -Is)] analysis exit=$?"
$PY code/compare_official_source.py --analysis "$OUT/analysis_combined_2p5ns.json" \
  --label 'DSRT 6A mass val600 combined 2.5 ns' \
  --output "$OUT/official_source_comparison_combined.json" >> logs/long_6A_mass_val600_2p5ns_analysis.log 2>&1
echo "[$(date -Is)] comparison exit=$?"
