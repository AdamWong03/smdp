#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
out=results/dsrt_c_v2_water_B/nvt_2p5ns_val600
echo "[$(date -Is)] waiting for 2.5 ns VAL600 rollout"
while pgrep -f 'run_dsrt_rollout.py.*nvt_2p5ns_val600' >/dev/null; do sleep 60; done
n=$(grep -c '^Lattice' "$out/trajectory.extxyz" 2>/dev/null || echo 0)
echo "[$(date -Is)] frames=$n"
if [ "$n" -lt 499730 ]; then echo "incomplete"; exit 1; fi
env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n 10 \
  $PY code/analyze_rollout_v2.py --trajectory "$out/trajectory.extxyz" \
  --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz \
  --output "$out/analysis_v2.json" --thermalization-frames 4000 \
  --rdf-stride 50 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
  --fit-intervals 1-10,2-8,50-400,100-1000,500-2000,1000-2250 \
  --block-ps 100 --block-fit 10-90 --motion-stride 20 \
  > logs/dsrt_c_v2_water_B_2p5ns_val600_analysis.log 2>&1
echo "[$(date -Is)] analysis exit=$?"
