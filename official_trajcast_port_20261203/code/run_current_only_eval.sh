#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
PY=/data1/wyd/envs/mlip/bin/python
RUN=runs/dsrt_official_water_5fs_6A_mass_current_only
CKPT=$RUN/best.pt
OUT=results/dsrt6A_mass_current_only
mkdir -p "$OUT" logs

echo "[$(date -Is)] waiting for training completion"
while true; do
  state=$($PY - "$RUN/status.json" <<'PY' 2>/dev/null || echo missing
import json,sys
try:
    print(json.load(open(sys.argv[1])).get('state','missing'))
except Exception:
    print('missing')
PY
)
  echo "[$(date -Is)] state=$state"
  if [ "$state" = "training_and_test_completed" ]; then break; fi
  if [ "$state" = "missing" ] && [ ! -f "$RUN/last.pt" ]; then
    echo "[$(date -Is)] training run missing"; exit 1
  fi
  sleep 120
done

echo "[$(date -Is)] training complete; starting physical screens"
$PY - "$RUN/test_metrics.json" "$RUN/status.json" <<'PY'
import json,sys
for p in sys.argv[1:]:
    print(p)
    d=json.load(open(p))
    for k in ['position_RMSE_A','velocity_RMSE_A_fs','mass_weighted_position_MSE',
              'mass_weighted_velocity_MSE','selected_epoch','selected_optimizer_steps',
              'actual_training_seconds']:
        if k in d: print(' ',k,d[k])
PY

GPU=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F, '$2 > 12000 {print $2, $1}' | sort -nr | head -1 | awk '{print $2}')
if [ -z "${GPU:-}" ]; then echo "no GPU with >12 GB free"; exit 1; fi
echo "[$(date -Is)] using GPU $GPU"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107

echo "[$(date -Is)] endpoint metrics"
$PY code/eval_endpoint_metrics.py --kind dsrt --checkpoint "$CKPT" --cache cache_6p0 --cutoff 6 --output "$OUT/endpoint_metrics_current_only.json" > logs/dsrt6A_mass_current_only_endpoint.log 2>&1
echo "[$(date -Is)] endpoint metrics exit=$?"

run_rollout () {
  name=$1; ensemble=$2; steps=$3; initial=${4:-/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz}; frame=${5:-0}; seed=${6:-42}
  echo "[$(date -Is)] rollout $name"
  $PY code/run_dsrt_rollout.py --checkpoint "$CKPT" \
    --initial "$initial" --frame "$frame" --ensemble "$ensemble" \
    --steps "$steps" --tdamp 50 --seed "$seed" \
    --write-every 1 --output "$OUT/$name/trajectory.extxyz" \
    > "logs/dsrt6A_mass_current_only_$name.log" 2>&1
  echo "[$(date -Is)] $name exit=$?"
}

run_rollout nvt_10ps nvt 2000
run_rollout nve_10ps nve 2000
run_rollout nvt_100ps nvt 20000
run_rollout nvt_500ps nvt 100000
run_rollout nvt_500ps_val600 nvt 100000 /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz 600 43

analyze () {
  name=$1; therm=$2; msdmax=$3; block=$4; blockfit=$5; fits=$6
  echo "[$(date -Is)] analyze $name"
  $PY code/analyze_rollout_v2.py --trajectory "$OUT/$name/trajectory.extxyz" \
    --reference /data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz \
    --output "$OUT/$name/analysis_v2.json" --thermalization-frames "$therm" \
    --rdf-stride 50 --rdf-rmax 6.2 --rdf-bins 155 --msd-max-ps "$msdmax" \
    --fit-intervals "$fits" --block-ps "$block" --block-fit "$blockfit" \
    --motion-stride 20 > "logs/dsrt6A_mass_current_only_${name}_analysis.log" 2>&1
  echo "[$(date -Is)] $name analysis exit=$?"
}

analyze nvt_10ps 200 10 2 1-4 2-8
analyze nve_10ps 200 10 2 1-4 2-8
analyze nvt_100ps 4000 10 5 1-4 1-10,2-8
analyze nvt_500ps 4000 0 50 10-40 50-400,100-400,200-400
analyze nvt_500ps_val600 4000 0 50 10-40 50-400,100-400,200-400

$PY code/compare_official_source.py --analysis "$OUT/nvt_100ps/analysis_v2.json" \
  --label 'DSRT 6A mass Current-Only 100 ps' \
  --output "$OUT/official_source_comparison_100ps.json" >> logs/current_only_eval_pipeline.log 2>&1
$PY code/compare_official_source.py --analysis "$OUT/nvt_500ps/analysis_v2.json" \
  --label 'DSRT 6A mass Current-Only 0.5 ns' \
  --output "$OUT/official_source_comparison_500ps.json" >> logs/current_only_eval_pipeline.log 2>&1
echo "[$(date -Is)] pipeline complete"
