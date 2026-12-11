#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
echo "[$(date -Is)] waiting for Water A/B training"
while true; do
  ready=0
  for n in A B; do
    s=$($PY - "runs/dsrt_c_v2_water_${n}_50k/status.json" <<'PY' 2>/dev/null || echo missing
import json,sys
try: print(json.load(open(sys.argv[1])).get('state','missing'))
except Exception: print('missing')
PY
)
    [ "$s" = "training_and_test_completed" ] && ready=$((ready+1))
  done
  [ "$ready" -eq 2 ] && break
  sleep 120
done
GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F, '$2>12000 {print $2,$1}' | sort -nr | head -1 | awk '{print $2}')
echo "[$(date -Is)] using GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107
for n in A B; do
  run=runs/dsrt_c_v2_water_${n}_50k
  out=results/dsrt_c_v2_water_${n}
  mkdir -p "$out"
  $PY code/eval_endpoint_metrics.py --kind dsrt --checkpoint "$run/best.pt" --cache cache_6p0 --cutoff 6 --output "$out/endpoint_metrics.json" > logs/dsrt_c_v2_water_${n}_endpoint.log 2>&1
  $PY code/run_dsrt_rollout.py --checkpoint "$run/best.pt" --initial /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz --frame 0 --ensemble nvt --steps 20000 --tdamp 50 --seed 42 --write-every 1 --output "$out/nvt_100ps/trajectory.extxyz" > logs/dsrt_c_v2_water_${n}_100ps.log 2>&1
  $PY code/analyze_rollout_v2.py --trajectory "$out/nvt_100ps/trajectory.extxyz" --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz --output "$out/nvt_100ps/analysis_v2.json" --thermalization-frames 4000 --rdf-stride 50 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps 10 --fit-intervals 1-10,2-8 --block-ps 5 --block-fit 1-4 --motion-stride 20 > logs/dsrt_c_v2_water_${n}_100ps_analysis.log 2>&1
  echo "[$(date -Is)] $n done"
done
echo "[$(date -Is)] Water v2 endpoint/100ps pipeline complete"
