#!/usr/bin/env bash
# Rerun neural trajectories through the reference potentials with LAMMPS.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=reference_md
LMP=/data1/wyd/envs/mlip/bin/lmp

run_one() {
  local name=$1 system=$2 traj=$3
  $PY code/export_traj_for_lammps.py --trajectory "$traj" \
     --output "$REF/neural.${name}.dump" --system "$system" --stride 100 \
     > "logs/energy_export_${name}.log" 2>&1
  if [ "$system" = "water" ]; then
    sed "s/neural.water.B0.dump/neural.${name}.dump/" \
      "$REF/in.rerun.water" > "$REF/in.rerun.${name}"
  else
    sed "s/neural.quartz.B300.dump/neural.${name}.dump/" \
      "$REF/in.rerun.quartz" > "$REF/in.rerun.${name}"
  fi
  ( cd "$REF" && env LD_LIBRARY_PATH=/data1/wyd/envs/lammps-runtime/lib \
    OMP_NUM_THREADS=1 nice -n 15 $LMP -in "in.rerun.${name}" \
    -log "log.rerun.${name}" > "out.rerun.${name}" 2>&1 )
  echo "[$(date -Is)] $name exit=$?"
}

for tag in A B C; do
  for f in 0 600; do
    run_one "water_${tag}${f}" water \
      "results/round6_water_linear/${tag}_val${f}_500ps/trajectory.extxyz"
  done
done
for tag in orig_A orig_B orig_C ind_A ind_B ind_C; do
  for f in 300 600; do
    run_one "quartz_${tag}${f}" quartz \
      "results/round6_quartz_linear/${tag}_val${f}_1ns/trajectory.extxyz"
  done
done
