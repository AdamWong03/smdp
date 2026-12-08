#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
RUN=runs/dsrt_official_quartz_30fs_4p5_mass
CKPT=$RUN/best.pt
OUT=results/quartz_30fs_full
mkdir -p "$OUT" logs

echo "[$(date -Is)] waiting for Quartz training"
while true; do
  state=$($PY - "$RUN/status.json" <<'PY' 2>/dev/null || echo missing
import json,sys
try: print(json.load(open(sys.argv[1])).get('state','missing'))
except Exception: print('missing')
PY
)
  echo "[$(date -Is)] state=$state"
  if [ "$state" = "training_and_test_completed" ]; then break; fi
  sleep 120
done

GPU=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2 > 10000 {print $2, $1}' | sort -nr | head -1 | awk '{print $2}')
if [ -z "${GPU:-}" ]; then echo "no GPU with >10 GB free"; exit 1; fi
echo "[$(date -Is)] using GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107

$PY code/eval_endpoint_quartz.py --kind dsrt --checkpoint "$CKPT" \
  --cache cache_quartz30 --output "$OUT/endpoint_metrics.json" \
  > logs/quartz_30fs_endpoint.log 2>&1
echo "[$(date -Is)] endpoint exit=$?"

$PY code/run_dsrt_rollout.py --checkpoint "$CKPT" \
  --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_quartz/dataset/quartz/val.extxyz \
  --frame 0 --ensemble nvt --steps 500000 --tdamp 100 --temperature 300 \
  --seed 42 --extra-dof 3 --zero-angular-every 0 --init-velocities \
  --write-every 1 --output "$OUT/trajectory.extxyz" \
  > logs/quartz_30fs_15ns.log 2>&1
echo "[$(date -Is)] rollout exit=$?"

$PY code/analyze_quartz.py --trajectory "$OUT/trajectory.extxyz" \
  --reference-rdf results/quartz_reference_rdf.json \
  --output "$OUT/analysis.json" > logs/quartz_30fs_analysis.log 2>&1
echo "[$(date -Is)] analysis exit=$?"
echo "[$(date -Is)] Quartz pipeline complete"
