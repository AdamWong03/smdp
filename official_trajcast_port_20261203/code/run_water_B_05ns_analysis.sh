#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
echo "[$(date -Is)] waiting for B 0.5 ns val0/val600"
while pgrep -f 'run_dsrt_rollout.py.*c_v2_water_B.*nvt_500ps' >/dev/null; do sleep 120; done
for name in nvt_500ps_val0 nvt_500ps_val600; do
 out=results/dsrt_c_v2_water_B/$name
 n=$(grep -c '^Lattice' "$out/trajectory.extxyz" 2>/dev/null || echo 0)
 echo "[$(date -Is)] $name frames=$n"
 if [ "$n" -lt 100000 ]; then continue; fi
 $PY code/analyze_rollout_v2.py --trajectory "$out/trajectory.extxyz" \
   --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz \
   --output "$out/analysis_v2.json" --thermalization-frames 4000 \
   --rdf-stride 50 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
   --fit-intervals 50-400,100-400,200-400 --block-ps 50 --block-fit 10-40 \
   --motion-stride 20 > logs/dsrt_c_v2_water_B_${name}_analysis.log 2>&1
 echo "[$(date -Is)] $name analysis exit=$?"
done
