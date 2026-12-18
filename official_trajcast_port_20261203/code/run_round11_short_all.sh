#!/usr/bin/env bash
set -u
cd /data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203
# 32 labels: seed x ckpt(B/C) x variant(C/D/E/B) x val(0/600)
labels=()
for seed in seed1 seed2; do
  for ck in B C; do
    for var in C D E B; do
      for val in 0 600; do
        labels+=("${seed}_${ck}_${var}_val${val}")
      done
    done
  done
done
G5=GPU-ed405bf3-4069-2d20-0432-9ecda26de366
G2=GPU-83ddba27-1ec6-70a3-41f5-4b8a1d4e7900
G0=GPU-f48b2c84-f983-64e3-000b-d669b9e64454
G4=GPU-18ea7690-4b23-bbfd-b455-f6efe865ab85
# split labels round-robin into 4 GPU groups
python3 - <<PY > logs/round11_short_groups.txt
labels="""$(printf '%s\n' "${labels[@]}")""".split()
groups={0:[],1:[],2:[],3:[]}
for i,l in enumerate(labels): groups[i%4].append(l)
for k in range(4): print(k,*groups[k])
PY
while read -r idx rest; do
  case $idx in
    0) GPU=$G5; P=3;;
    1) GPU=$G2; P=2;;
    2) GPU=$G0; P=2;;
    3) GPU=$G4; P=1;;
  esac
  echo "[$(date -Is)] group $idx gpu=$GPU P=$P: $rest" >> logs/round11_short_all_driver.log
  printf '%s\n' $rest | xargs -P $P -I{} bash code/round11_short_rollouts.sh "$GPU" {} &
done < logs/round11_short_groups.txt
wait
echo "[$(date -Is)] all short rollouts done" >> logs/round11_short_all_driver.log
