#!/usr/bin/env bash
# Resume on JH under the separate, explicitly agreed 25 Dec 18:00 MSK limit.
set -eo pipefail
source policy_v2/runtime.sh
set -u
P=policy_rgb
L=logs/rgbsel_1225
O=outputs/rgbsel_1225/run
deadline=$(cat "$L/day.deadline")
[[ $deadline == 1798210800 && -e $L/pilot.ok ]]
left() { echo $((deadline-$(date +%s))); }
stamp() { echo "$(date -u +%FT%TZ) $*"; }
exec 9>"$L/day.lock"
flock -n 9 || { echo "day controller already present"; exit 1; }
(( $(left)>100 ))
echo $$ > "$L/day.pid"
trap 'stamp "EXIT day rc=$?"' EXIT
stamp "controller pid=$$ deadline=$deadline; waiting for old workers"
exec 8>"$L/queue.lock"
exec 7>"$L/live_val.lock"
flock -w "$(( $(left)-90 ))" 8
flock -w "$(( $(left)-90 ))" 7
stamp "acquired both locks"
[[ ${#MIG[@]} == 2 && ${MIG[0]} != "${MIG[1]}" ]]
sha256sum --quiet -c "$L/sources.sha256"
sha256sum --quiet -c "$L/day.sha256"
for f in packed starts; do sha256sum --quiet -c "logs/policy_v2_s42/$f.sha256"; done
timeout -k 15 "$(( $(left)-60 ))" flock "$L/pack.lock" python -u "$P/pack.py" >>"$L/pack.log" 2>&1
run() {
    local gpu=$1 id=$2 seconds=$(( $(left)-65 ))
    shift 2
    [[ -e "$L/$id.done" ]] && return 0
    (( seconds>0 )) || return 124
    stamp "start $id MIG$gpu $*"
    CUDA_VISIBLE_DEVICES=${MIG[$gpu]} timeout -k 20 "$seconds" python -u "$P/$1" "${@:2}" >>"$L/$id.log" 2>&1
    if [[ $1 == roll.py ]]; then
        python "$P/score.py" check "$2" "$3" >>"$L/$id.log"
    fi
    touch "$L/$id.done"
    stamp "done $id"
}
train() { run "$1" "fit_$2" stage.py "$2"; }
validation() {
    local gpu=$1 name=$2 step ck
    for step in {10000..80000..10000}; do
        ck=${name}_$step
        while [[ ! -s "$O/$name/$ck.pt" ]]; do
            (( $(left)>80 )) || return 124
            [[ ! -e "$L/day.error" ]] || return 1
            sleep 7
        done
        run "$gpu" "${ck}_val" roll.py "$ck" val
    done
}
test_seed() {
    local ck
    ck=$(python "$P/score.py" read "$2")
    run "$1" "${ck}_test" roll.py "$ck" test
}
# One trainer and one simulation pool per MIG. Wait for exported weights, never a partial file.
repeat_train() {
    local gpu=$1 seed=$2 winner
    train "$gpu" "Z$seed"
    while [[ ! -s "$O/choice42.json" ]]; do
        (( $(left)>80 )) || return 124
        [[ ! -e "$L/day.error" ]] || return 1
        sleep 7
    done
    winner=$(python "$P/score.py" read 42)
    train "$gpu" "${winner:0:1}$seed"
}
lane_train() {
    train "$1" "$2"
    train "$1" "$3"
    repeat_train "$1" "$4"
}
lane_val() {
    validation "$1" "$2"
    validation "$1" "$3"
}
confirm() {
    local gpu=$1 seed=$2 winner
    winner=$(python "$P/score.py" read 42)
    validation "$gpu" "${winner:0:1}$seed"
    python "$P/score.py" select "$seed"
    test_seed "$gpu" "$seed"
}
# A new attempt starts only once the old controller and children have released their locks.
if [[ -f $L/day.error ]]; then mv "$L/day.error" "$L/day.error.$(date +%s)"; fi
worker() (
    trap 'rc=$?; if (( rc )); then echo "$(date -u +%FT%TZ) $* rc=$rc" >> "$L/day.error"; fi' EXIT
    "$@"
)
worker lane_train 0 B42 C42 43 & t0=$!
worker lane_train 1 D42 A42 44 & t1=$!
worker lane_val 0 B42 C42 & v0=$!
worker lane_val 1 D42 A42 & v1=$!
wait "$v0"
wait "$v1"
python "$P/score.py" select 42
python "$P/compare.py" | tee "$L/validation.txt"
worker test_seed 1 42 & t42=$!
worker confirm 0 43 & c0=$!
wait "$t42"
worker confirm 1 44 & c1=$!
rc=0
for pid in "$t0" "$t1" "$c0" "$c1"; do wait "$pid" || rc=$?; done
python "$P/score.py" report
[[ -s $O/summary_3.json ]] || exit 1
(( rc==0 )) || exit "$rc"
stamp "QUEUE COMPLETE"
