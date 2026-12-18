#!/usr/bin/env bash
# Analyze one Round-11 Water rollout directory with formal round6-com-v1 scripts.
# Usage: round11_analyze_water_rollout.sh <dir> <length_tag:500ps|2500ps> [trajectory_override]
#
# For a 2.5 ns trajectory, call once with length_tag=2500ps and no override to
# produce the full-length analysis.  For a nested 500 ps window, create a trimmed
# first-100001-frame trajectory and call again with length_tag=500ps and that
# path as the override; outputs are written to <dir>/nested_500ps/.
set -u
if [ $# -lt 2 ]; then echo "usage: $0 dir length_tag [trajectory_override]" >&2; exit 2; fi
OUT=$1; LEN=$2; OVERRIDE=${3:-}
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
REF=/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz
TRAJ="$OUT/trajectory.extxyz"
WSRC="$OUT"
if [ -n "$OVERRIDE" ]; then
  TRAJ="$OVERRIDE"
  if [ "$LEN" = "500ps" ]; then WSRC="$OUT/nested_500ps"; mkdir -p "$WSRC"; fi
fi
if [ -z "$OVERRIDE" ] && [ ! -f "$OUT/COMPLETED" ]; then echo "not completed: $OUT"; exit 1; fi
if [ ! -f "$TRAJ" ]; then echo "missing trajectory: $TRAJ"; exit 1; fi
if [ "$LEN" = "500ps" ]; then
  FITS="50-400,100-400,200-500"
  VDOS_TH=4000
else
  FITS="50-400,100-400,200-2000"
  VDOS_TH=4000
fi
if [ -f "$WSRC/analysis_v2.json" ] && [ -f "$WSRC/com_coupling.json" ] && [ -f "$WSRC/events.json" ] && [ -f "$WSRC/vdos_windows.json" ]; then
  echo "already analyzed $OUT ($LEN, $TRAJ)"; exit 0
fi
echo "[$(date -Is)] analyze $OUT len=$LEN traj=$TRAJ"
env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_com_coupling.py \
  --trajectory "$TRAJ" --output "$WSRC/com_coupling.json" --system water \
  --dt-fs 5 --extra-dof 6 --stride 100 --window-ps 100 --vdos-stride 2 \
  > "$WSRC/com_coupling.log" 2>&1
echo "[$(date -Is)] com rc=$? out=$WSRC"
env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_rollout_v2.py \
  --trajectory "$TRAJ" --reference "$REF" --output "$WSRC/analysis_v2.json" \
  --thermalization-frames 4000 --rdf-stride 100 --rdf-rmax 6.2 --rdf-bins 155 \
  --msd-max-ps 0 --fit-intervals "$FITS" --block-ps 100 --block-fit 10-90 \
  --motion-stride 100 --skip-vacf --skip-block-rdf \
  > "$WSRC/analysis_v2.log" 2>&1
echo "[$(date -Is)] analysis rc=$? out=$WSRC"
env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/detect_water_events.py \
  --trajectory "$TRAJ" --output "$WSRC/events.json" --stride 20 \
  > "$WSRC/events.log" 2>&1
echo "[$(date -Is)] events rc=$? out=$WSRC"
env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_vdos_windows.py \
  --trajectory "$TRAJ" --output "$WSRC/vdos_windows.json" \
  --thermalization-frames "$VDOS_TH" --window-frames 20000 --stride-frames 20000 \
  > "$WSRC/vdos.log" 2>&1
echo "[$(date -Is)] vdos rc=$? out=$WSRC"
EV=$("$PY" - <<PY
import json
d=json.load(open("$WSRC/events.json"))
print(d.get("first_sustained_exchange_ps") or 0)
PY
)
if [ "$EV" != "0" ] && [ "$EV" != "0.0" ]; then
  NF=$("$PY" - <<PY
ev=float("$EV")
print(max(4001, int(ev*1000/5)+1))
PY
)
  mkdir -p "$WSRC/normal_state"
  env OMP_NUM_THREADS=1 nice -n 15 "$PY" code/analyze_rollout_v2.py \
    --trajectory "$TRAJ" --reference "$REF" --output "$WSRC/normal_state/analysis_v2.json" \
    --thermalization-frames 4000 --max-frames "$NF" --rdf-stride 100 \
    --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 0 \
    --fit-intervals 50-400,100-400,200-700 --block-ps 100 --block-fit 10-90 \
    --motion-stride 100 --skip-vacf --skip-block-rdf > "$WSRC/normal_state.log" 2>&1
  echo "[$(date -Is)] normal rc=$? out=$WSRC"
fi
