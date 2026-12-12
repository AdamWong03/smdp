#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
for f in 300 600; do
  out=results/quartz_v2_C_val${f}_15ns
  if [ ! -f "$out/trajectory.extxyz" ] && [ -f "$out/trajectory.partial.extxyz" ] && [ -f "$out/trajectory.resume.extxyz" ]; then
    $PY code/combine_extxyz_frames.py --output "$out/trajectory.extxyz" --atoms 162 \
      --part "$out/trajectory.partial.extxyz:0:" \
      --part "$out/trajectory.resume.extxyz:1:" > "$out/combine.log" 2>&1
  fi
  n=$(grep -c '^Lattice' "$out/trajectory.extxyz" 2>/dev/null || echo 0)
  echo "[$(date -Is)] C$f frames=$n"
  if [ "$n" -lt 500000 ]; then echo "C$f incomplete"; continue; fi
  env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
    $PY code/analyze_quartz_instability.py --trajectory "$out/trajectory.extxyz" \
    --output "$out/instability_15ns.json" --stride 100 --times-ns 0,1,5,10,15 \
    > logs/quartz_v2_C_val${f}_15ns_instability.log 2>&1
  echo "[$(date -Is)] C$f instability exit=$?"
  env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
    $PY code/analyze_quartz_15ns.py --trajectory "$out/trajectory.extxyz" \
    --output "$out/analysis_15ns.json" --thermalization-ps 100 \
    --fit-intervals 100-1000,500-2000,1000-5000 \
    > logs/quartz_v2_C_val${f}_15ns_thermal_msd.log 2>&1
  echo "[$(date -Is)] C$f thermal/MSD exit=$?"
  env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 15 \
    $PY code/analyze_quartz.py --trajectory "$out/trajectory.extxyz" \
    --reference-rdf results/quartz_reference_rdf.json \
    --output "$out/analysis.json" --thermalization-frames 50000 \
    --block-ps 5000 > logs/quartz_v2_C_val${f}_15ns_rdf_vdos.log 2>&1
  echo "[$(date -Is)] C$f RDF/VDOS exit=$?"
done
