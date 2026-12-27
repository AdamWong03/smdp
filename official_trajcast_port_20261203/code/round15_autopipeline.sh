#!/usr/bin/env bash
# Wait for the safe GPU scheduler to finish all formal P1/P2 tasks, then run
# the unified analysis, aggregate, decision report, audit, and snapshot copy.
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
LOG=logs/round15_autopipeline.log
echo "[$(date -Is)] awaiting scheduler pid $(cat logs/round15_scheduler.pid 2>/dev/null)" >> "$LOG"
while kill -0 "$(cat logs/round15_scheduler.pid 2>/dev/null)" 2>/dev/null; do
  sleep 30
done
echo "[$(date -Is)] scheduler finished; starting analysis" >> "$LOG"
$PY code/round15_p2_analyze.py > logs/round15_autopipeline_analyze.log 2>&1
echo "[$(date -Is)] analyze rc=$?" >> "$LOG"
$PY code/round15_p2_aggregate.py > logs/round15_autopipeline_aggregate.log 2>&1
echo "[$(date -Is)] aggregate rc=$?" >> "$LOG"
$PY code/round15_make_report.py > logs/round15_autopipeline_report.log 2>&1
echo "[$(date -Is)] report rc=$?" >> "$LOG"
$PY code/round15_post_audit.py > logs/round15_autopipeline_audit.log 2>&1
echo "[$(date -Is)] audit rc=$?" >> "$LOG"
$PY code/round15_copy_to_snapshot.py > logs/round15_autopipeline_copy.log 2>&1
echo "[$(date -Is)] copy rc=$?" >> "$LOG"
echo "[$(date -Is)] AUTOPIPELINE_DONE" >> "$LOG"
