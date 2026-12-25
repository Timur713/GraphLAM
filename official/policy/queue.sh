#!/usr/bin/env bash
# From official/: bash policy/queue.sh <absolute UTC deadline in epoch seconds>
set -eo pipefail
source policy/runtime.sh
set -u
exec 8>logs/policy42.lock
flock -n 8 || { echo "queue active"; exit 1; }
deadline=${1:?supply absolute epoch deadline}
if [[ ! -s logs/policy42.deadline ]]; then echo "$deadline" >logs/policy42.deadline; fi
[[ $(cat logs/policy42.deadline) == "$deadline" && ${#MIG[@]} == 2 ]]
run() {
  local sec=$((deadline-$(date +%s)-120))
  ((sec>0)) || return 124
  echo "$(date -u) GPU=${CUDA_VISIBLE_DEVICES:-cpu} $*"
  if [[ $1 == train.py && $2 != pack ]]; then sec=$((sec-7200)); fi
  ((sec>0)) || return 124
  timeout -k 30 "$sec" python -u "policy/$1" "${@:2}"
}
pair() {
  local a b result=0
  (export CUDA_VISIBLE_DEVICES=${MIG[0]}; run "$1" "$2" "${4-}") & a=$!
  (export CUDA_VISIBLE_DEVICES=${MIG[1]}; run "$1" "$3" "${4-}") & b=$!
  wait "$a" || result=$?
  wait "$b" || result=$?
  return "$result"
}
echo "policy42 $(date -u) deadline=$deadline"
sha256sum -c policy/assets.sha256
run train.py pack
((deadline-$(date +%s)>15000)) || { echo "insufficient train and eval reserve"; exit 124; }
# Parallel training, each process has its own persistent optimizer and RNG state.
(CUDA_VISIBLE_DEVICES=${MIG[0]} run train.py rgb) & first=$!
(CUDA_VISIBLE_DEVICES=${MIG[1]} run train.py bc) & second=$!
rc=0
wait "$first" || rc=$?
wait "$second" || rc=$?
((rc==0)) || exit "$rc"
for step in 1000 5000 10000 20000 50000; do
 pair evaluate.py lap_$step bc_$step val
done
CUDA_VISIBLE_DEVICES=${MIG[1]} run evaluate.py bc_100000 val
run report.py run
pair evaluate.py lap_50000 bc_50000 test
run report.py run
# Additional equal-update control, retaining complete pairs even if budget expires.
if ((deadline-$(date +%s)>7800)); then
 CUDA_VISIBLE_DEVICES=${MIG[1]} run evaluate.py bc_100000 test
 run report.py run
fi
echo "QUEUE COMPLETE $(date -u)"
