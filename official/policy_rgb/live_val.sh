#!/usr/bin/env bash
# Evaluate already exported Stage III checkpoints while the two training lanes run.
set -eo pipefail
source policy_v2/runtime.sh
set -u
P=policy_rgb
L=logs/rgbsel_1225
O=outputs/rgbsel_1225/run
deadline=$(cat "$L/deadline")
[[ $deadline == $(( $(cat "$L/start") + 36000 )) ]]
exec 7>"$L/live_val.lock"
flock -n 7 || exit 1
stamp() { echo "$(date -u +%FT%TZ) $*"; }
eval_lane() {
    local gpu=$1 name=$2 step ck id remaining
    for step in {10000..80000..10000}; do
        ck=${name}_$step
        id=${ck}_val
        [[ ! -e $L/$id.done ]] || continue
        while [[ ! -s "$O/$name/$ck.pt" ]]; do
            (( $(date +%s) < deadline-410 )) || return 0
            sleep 10
        done
        remaining=$((deadline-$(date +%s)-45))
        ((remaining>360)) || return 0
        stamp "start $id MIG$gpu"
        CUDA_VISIBLE_DEVICES=${MIG[$gpu]} timeout -k 15 "$remaining" python -u "$P/roll.py" "$ck" val >> "$L/$id.log" 2>&1
        python "$P/score.py" check "$ck" val >> "$L/$id.log"
        touch "$L/$id.done"
        stamp "done $id"
    done
}
eval_lane 0 B42 & a=$!
eval_lane 1 D42 & b=$!
rc=0
wait "$a" || rc=$?
wait "$b" || rc=$?
stamp "validation exit $rc"
exit "$rc"
