#!/usr/bin/env bash
# From official/. The pilot writes the absolute deadline once.
set -eo pipefail
source policy_v2/runtime.sh
set -u
P=policy_v2
L=logs/$RUN
O=outputs/$RUN
exec 8>"$L/queue.lock"
flock -n 8 || { echo "queue active"; exit 1; }
[[ ${#MIG[@]} == 2 && ${MIG[0]} != "${MIG[1]}" ]]
phase=${1:?pilot, cache, full, lap or controls}
if [[ $phase == pilot && ! -e $L/deadline ]]; then
    date +%s >"$L/start"
    echo "$(( $(cat "$L/start") + 36000 ))" >"$L/deadline"
fi
deadline=$(cat "$L/deadline")
[[ $deadline == $(( $(cat "$L/start") + 36000 )) ]]
echo "$$" >"$L/pid"
stamp() { echo "$(date -u +%FT%TZ) $*"; }
run() {
    local gpu=$1 log=$2 remaining=$((deadline-$(date +%s)-120))
    shift 2
    if [[ $phase != pilot && $1 == fit.py && $2 != pack ]]; then
        remaining=$((remaining-4800))
    fi
    ((remaining>0)) || return 124
    stamp "start MIG $gpu $* -> $log"
    CUDA_VISIBLE_DEVICES=$gpu timeout -k 25 "$remaining" python -u "$P/$1" "${@:2}" >>"$L/$log.log" 2>&1
    stamp "done $log"
}
pair() {
    "$1" & local a=$!
    "$2" & local b=$!
    local rc=0
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    return "$rc"
}
pilot_a() {
    run "${MIG[0]}" pilot_lap fit.py lap --pilot
    run "${MIG[0]}" pilot_sim_lap evaluate.py lap_150 pilot
}
pilot_b() {
    run "${MIG[1]}" pilot_bc fit.py bc --pilot
    run "${MIG[1]}" pilot_extended fit.py extended --pilot
    run "${MIG[1]}" pilot_sim_bc evaluate.py bc_150 pilot
}
pilot_train() {
    run "${MIG[0]}" pilot_z0 labels.py 0 --pilot & local a=$!
    run "${MIG[1]}" pilot_z1 labels.py 1 --pilot & local b=$!
    wait "$a"; wait "$b"
    run "" pilot_pack fit.py pack --pilot
    run "" pilot_data check_data.py pilot
    pair pilot_a pilot_b
}
starts() { run "" starts starts.py; }
cache_a() { run "${MIG[0]}" labels0 labels.py 0; }
cache_b() { run "${MIG[1]}" labels1 labels.py 1; }
train() {
    local name=$1
    if [[ ! -e $L/train_$name.done ]]; then
        run "$gpu" "train_$name" fit.py "$name"
        touch "$L/train_$name.done"
    fi
}
evaluate() {
    local name=$1 mode=$2
    if [[ ! -e $L/${name}_$mode.done ]]; then
        run "$gpu" "${name}_$mode" evaluate.py "$name" "$mode"
        touch "$L/${name}_$mode.done"
    fi
}
validation() {
    for s in 1000 5000 10000 20000 40000 60000 80000; do
        evaluate "${1}_$s" val
    done
}
lap() {
    local gpu=${MIG[0]}
    train lap
    validation lap
    evaluate lap_80000 test
    while [[ ! -f $L/train_extended.done ]]; do
        (( $(date +%s)<deadline-120 )) || return 124
        sleep 30
    done
    evaluate extended_230000 test
}
controls() {
    local gpu=${MIG[1]}
    train extended
    train bc
    evaluate extended_230000 val
    validation bc
    evaluate bc_80000 test
}
stamp "$RUN phase=$phase deadline=$deadline pid=$$"
trap 'stamp "exit $phase code=$?"' EXIT
sha256sum -c --quiet "$L/sources.sha256"
case $phase in
    pilot) pair starts pilot_train ;;
    starts) starts ;;
    cache)
        pair cache_a cache_b
        run "" pack fit.py pack
        run "" data check_data.py run ;;
    full|lap|controls)
        sha256sum -c --quiet "$L/starts.sha256"
        if [[ $phase == full ]]; then pair lap controls; else "$phase"; fi
        if [[ -f $L/extended_230000_test.done && -f $L/bc_80000_test.done ]]; then
            run "" report report.py
            stamp "QUEUE COMPLETE"
        fi ;;
    *) exit 2 ;;
esac
