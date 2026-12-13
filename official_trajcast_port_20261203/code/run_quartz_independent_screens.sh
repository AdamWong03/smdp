#!/usr/bin/env bash
# Analyze independent-seed Quartz A/B/C 1 ns, eight-state screens.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
TAGS=${1:-"A B C"}

for tag in $TAGS; do
  for f in 0 150 300 450 600 750 900 1050; do
    out=results/quartz_independent_${tag}_val${f}_1ns
    traj=$out/trajectory.extxyz
    n=$(grep -c '^Lattice' "$traj" 2>/dev/null || echo 0)
    echo "[$(date -Is)] $tag VAL$f frames=$n"
    if [ "$n" -lt 33333 ]; then echo "  incomplete"; continue; fi
    if [ ! -f "$out/analysis.json" ]; then
      env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
        $PY code/analyze_quartz.py --trajectory "$traj" \
        --reference-rdf results/quartz_reference_rdf.json \
        --output "$out/analysis.json" --thermalization-frames 5000 \
        --block-ps 500 > logs/quartz_independent_${tag}_val${f}_1ns_analysis.log 2>&1
      echo "  analysis exit=$?"
    fi
    if [ ! -f "$out/instability.json" ]; then
      env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
        $PY code/analyze_quartz_instability.py --trajectory "$traj" \
        --output "$out/instability.json" --stride 100 --times-ns 0,0.5,1.0 \
        > logs/quartz_independent_${tag}_val${f}_1ns_instability.log 2>&1
      echo "  instability exit=$?"
    fi
  done
done
echo "[$(date -Is)] independent screen analysis done"
