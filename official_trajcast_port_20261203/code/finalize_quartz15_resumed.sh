#!/usr/bin/env bash
# Combine resumed 250k + 250k Quartz 15 ns segments into trajectory.extxyz.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203

combine_one() {
  local tag=$1 state=$2 part1=$3 log=$4
  local out=results/round7_quartz_15ns/${tag}_val${state}_seed42_15ns
  if [ -f "$out/COMPLETED" ]; then echo "already $tag $state"; return 0; fi
  if ! tail -c 120 "$log" 2>/dev/null | grep -q completed; then
    echo "not complete $tag $state"; return 0
  fi
  cat "$part1" > "$out/trajectory.extxyz"
  tail -n +165 "$out/trajectory_part2.extxyz" >> "$out/trajectory.extxyz"
  local n=$(wc -l < "$out/trajectory.extxyz")
  echo "$tag $state lines=$n expected=82000164"
  if [ "$n" -ne 82000164 ]; then echo "BAD line count"; return 1; fi
  python3 - "$out" "$part1" "$tag" "$state" <<'PY'
import json,sys,datetime
out,part1,tag,state=sys.argv[1:]
json.dump({
 "tag": tag, "state": int(state), "timestep_fs": 30.0,
 "steps_part1": 250000, "steps_part2": 250000, "steps_total": 500000,
 "duration_ps": 15000.0, "part1_trajectory": part1,
 "part2_trajectory": out + "/trajectory_part2.extxyz",
 "combined_trajectory": out + "/trajectory.extxyz",
 "resume_source": "state_250k + rng_250k",
 "note": "part1 trimmed to frames 0..250000; part2 frames 1..250000"},
 open(out + "/continuation.json", "w"), indent=2)
PY
  touch "$out/COMPLETED"
}

combine_one orig_B 300 results/round7_quartz_15ns_partial/orig_B_val300_seed42_15ns_part1/trajectory_part1_trimmed_250k.extxyz logs/round7_quartz15_orig_B_val300_part2.log
combine_one orig_C 300 results/round7_quartz_15ns_partial/orig_C_val300_seed42_15ns_part1/trajectory_part1_trimmed_250k.extxyz logs/round7_quartz15_orig_C_val300_part2.log
combine_one ind_B 600 results/round7_quartz_15ns_partial/ind_B_val600_seed42_15ns_gpu5_part1/trajectory_part1_trimmed_250k.extxyz logs/round7_quartz15_ind_B_val600_part2.log
