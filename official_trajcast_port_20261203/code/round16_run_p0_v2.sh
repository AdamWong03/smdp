#!/usr/bin/env bash
# Post-Round-15 phase-space diagnostics v2 (P0): zero-training corrected runs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/data1/wyd/envs/mlip/bin/python
OUT=results/phase_space_diagnostics_v2
mkdir -p "$OUT/logs" "$OUT/tensors" "$OUT/shards"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[P0v2] start $(date -Is)"
$PY code/test_phase_space_v2.py > "$OUT/logs/regression_test_v2.log" 2>&1
echo "[P0v2] regression test passed $(date -Is)"

# Main diagnostics: 12 checkpoints, TRAIN0 probe, loss/mode bias/NVE/symplectic k=1/2/4, eps convergence
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage main \
  --threads 8 --eps 0.02 --eps-convergence --eps-model B_seed1 \
  > "$OUT/logs/main.log" 2>&1 &
P_MAIN=$!

# 8-frame TRAIN/VAL replication, k=1/2/4, split into 3 shards
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage replicate --threads 6 \
  --only B_seed1,B_seed2,B_seed3,T0_seed1 --suffix _shardA > "$OUT/logs/replicate_shardA.log" 2>&1 &
P_RA=$!
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage replicate --threads 6 \
  --only T0_seed2,T0_seed3,T1_seed1,T1_seed2 --suffix _shardB > "$OUT/logs/replicate_shardB.log" 2>&1 &
P_RB=$!
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage replicate --threads 6 \
  --only T1_seed3,T2_seed1,T2_seed2,T2_seed3 --suffix _shardC > "$OUT/logs/replicate_shardC.log" 2>&1 &
P_RC=$!

# Branch controls full/collective_off/proposal_only x 8 frames x k=1/2/4, 4 shards
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage branch --threads 4 --frames train0 \
  --only B_seed1,B_seed2,B_seed3 --suffix _shardA > "$OUT/logs/branch_shardA.log" 2>&1 &
P_BA=$!
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage branch --threads 4 --frames train0 \
  --only T0_seed1,T0_seed2,T0_seed3 --suffix _shardB > "$OUT/logs/branch_shardB.log" 2>&1 &
P_BB=$!
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage branch --threads 4 --frames train0 \
  --only T1_seed1,T1_seed2,T1_seed3 --suffix _shardC > "$OUT/logs/branch_shardC.log" 2>&1 &
P_BC=$!
nice -n 10 $PY code/phase_space_diagnostics_v2.py --stage branch --threads 4 --frames train0 \
  --only T2_seed1,T2_seed2,T2_seed3 --suffix _shardD > "$OUT/logs/branch_shardD.log" 2>&1 &
P_BD=$!

rc=0
for p in $P_MAIN $P_RA $P_RB $P_RC $P_BA $P_BB $P_BC $P_BD; do
  wait "$p" || rc=1
done
echo "[P0v2] all stages finished $(date -Is) rc=$rc"
exit $rc
