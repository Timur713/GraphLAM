#!/usr/bin/env bash
# Run from official/. Children inherit the single queue lock until the last worker exits.
set -eo pipefail
source policy_v2/runtime.sh
set -u
P=policy_rgb
L=logs/rgbsel_1225
O=outputs/rgbsel_1225
phase=${1:?pilot or full}
exec 8>"$L/queue.lock"
flock -n 8 || { echo 'queue already active'; exit 1; }
[[ ${#MIG[@]} == 2 && ${MIG[0]} != "${MIG[1]}" ]]
if [[ $phase == pilot && ! -e $L/start ]]; then date +%s >"$L/start"; fi
deadline=$(( $(cat "$L/start") + 36000 ))
if [[ ! -e $L/deadline ]]; then echo "$deadline" >"$L/deadline"; fi
[[ $(cat "$L/deadline") == "$deadline" ]]
echo $$ > "$L/pid"
stamp() { echo "$(date -u +%FT%TZ) $*"; }
left() { echo $((deadline-$(date +%s))); }
trap 'stamp "EXIT $phase rc=$?"' EXIT
stamp "START $phase pid=$$ deadline=$deadline"
(( $(left)>120 ))
sha256sum --quiet -c "$L/sources.sha256"
for f in starts packed; do sha256sum --quiet -c "logs/policy_v2_s42/$f.sha256"; done
run() {
    local gpu=$1 id=$2 seconds=$(( $(left)-60 ))
    shift 2
    ((seconds>0)) || return 124
    [[ -e "$L/$id.done" ]] && return 0
    stamp "start $id MIG$gpu $*"
    CUDA_VISIBLE_DEVICES=${MIG[$gpu]} timeout -k 20 "$seconds" python -u "$P/$1" "${@:2}" >>"$L/$id.log" 2>&1
    if [[ $1 == roll.py && $3 != pilot ]]; then
        python "$P/score.py" check "$2" "$3" >>"$L/$id.log"
    fi
    touch "$L/$id.done"
    stamp "done $id"
}
pair() {
    "$1" & local a=$!
    "$2" & local b=$!
    local rc=0
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    return "$rc"
}
pilot0() {
    run 0 pilot_A stage.py A42 --pilot
    run 0 sim_A roll.py A42_150 pilot
}
pilot1() {
    run 1 pilot_Z stage.py Z43 --pilot
    run 1 pilot_D stage.py D42 --pilot
    run 1 sim_D roll.py D42_150 pilot
}
validation() {
    local gpu=$1 name=$2 step
    for step in {10000..80000..10000}; do
        run "$gpu" "${name}_${step}_val" roll.py "${name}_$step" val
    done
}
# One trainer per MIG. CPU simulations overlap training on a different checkpoint.
lane() {
    local gpu=$1 first=$2 second=$3 z=$4 valpid
    run "$gpu" "fit_$first" stage.py "$first"
    validation "$gpu" "$first" & valpid=$!
    run "$gpu" "fit_$second" stage.py "$second"
    wait "$valpid"
    validation "$gpu" "$second" & valpid=$!
    if [[ $z != Z44 || $(left) -gt 16200 || -e $L/fit_Z44.done ]]; then
        run "$gpu" "fit_$z" stage.py "$z"
    else
        stamp 'defer seed 44 due to budget'
    fi
    wait "$valpid"
}
lane0() { lane 0 B42 C42 Z43; }
lane1() { lane 1 D42 A42 Z44; }
test_seed() {
    local ck
    ck=$(python "$P/score.py" read "$2")
    run "$1" "${ck}_test" roll.py "$ck" test
}
repeat_seed() {
    local gpu=$1 seed=$2 winner
    winner=$(python "$P/score.py" read 42)
    local name=${winner:0:1}$seed
    run "$gpu" "fit_$name" stage.py "$name"
    validation "$gpu" "$name"
    python "$P/score.py" select "$seed"
    test_seed "$gpu" "$seed"
}
confirm0() { repeat_seed 0 43; }
confirm1() {
    local pid
    test_seed 1 42 & pid=$!
    if [[ -e $L/fit_Z44.done && ( $(left) -gt 11700 || -e $L/fit_${winner44}.done ) ]]; then
        run 1 "fit_$winner44" stage.py "$winner44"
    fi
    wait "$pid"
    if [[ -e $L/fit_${winner44}.done ]]; then repeat_seed 1 44; fi
}
timeout -k 20 "$(( $(left)-60 ))" flock "$L/pack.lock" python -u "$P/pack.py" >>"$L/pack.log" 2>&1
case "$phase" in
    pilot)
        mkdir -p "$O/pilot"
        [[ -e $O/pilot/stats.pt ]] || ln -s ../run/stats.pt "$O/pilot/stats.pt"
        pair pilot0 pilot1
        for s in A D Z; do grep -q 'resume verified' "$L/pilot_$s.log"; done
        touch "$L/pilot.ok"
        ;;
    full)
        [[ -e "$L/pilot.ok" ]]
        pair lane0 lane1
        python "$P/score.py" select 42
        winner=$(python "$P/score.py" read 42)
        winner44=${winner:0:1}44
        pair confirm0 confirm1
        python "$P/score.py" report
        stamp "QUEUE COMPLETE"
        ;;
    *) exit 2 ;;
esac
