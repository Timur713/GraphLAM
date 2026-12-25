#!/bin/bash
# One JH GPU. The budget starts at the pilot, not at the first optimizer step.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source runtime.sh
export COLUMNS=240 WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1
id=$1
resume=${3:-}
deadline=$(($2 + 36000))
train="$R/split/rgb/train"
weights="$R/outputs/$id/checkpoints"
steps=(1000 2500 5000 10000 20000 30000 40000)
monitor=
trap 'if [[ -n "$monitor" ]]; then kill "$monitor" 2>/dev/null || true; fi' EXIT

run() {
    local tag=$1 mode=$2 split=$3 ckpt=$4 seed=$5 reserve=$6
    shift 6
    local prefix=logs/$tag
    bash launch.sh "$mode" "$tag" "$train" "$R/split/rgb/$split" "$ckpt" --render --set seed="$seed" "$@"
    local -a state=()
    if [[ $mode == train && -n $resume ]]; then
        local step file
        state=("$(realpath -e "$resume")")
        mkdir -p "$weights"
        for step in "${steps[@]}"; do
            (( step <= ${resume##*_} )) || continue
            file="steps_${step}_pytorch_model.pt"
            ln -s "$(realpath -e "$(dirname "${state[0]}")/checkpoints/$file")" "$weights/$file"
        done
        echo "Resuming from ${state[0]}"
    fi
    local begin limit rc=0
    begin=$(date +%s)
    limit=$((deadline - begin - reserve))
    (( limit > 0 ))
    echo "start $begin" > "$prefix.time"
    echo "Start $tag at $(date -u -Is), limit $limit s"
    bash gpu.sh > "$prefix.gpu.csv" 2>&1 & monitor=$!
    timeout -k 15 "$limit" accelerate launch --config_file jh_accelerate.yaml --num_processes 1 \
        rgb.py "$mode" "$prefix.yaml" "${state[@]}" > "$prefix.log" 2>&1 || rc=$?
    kill "$monitor" 2>/dev/null || true
    monitor=
    echo "end $(date +%s) elapsed $(($(date +%s)-begin)) rc $rc" >> "$prefix.time"
    cat "$prefix.time"
    (( rc == 0 )) || return "$rc"
    if grep -Eq 'Attempt [0-9]+/10 failed|Skipping trajectory|Traceback \(most recent call last\)' "$prefix.log"; then
        echo "Inspect $prefix.log" >&2
        return 1
    fi
    if [[ $mode == eval ]]; then
        grep -F 'with 0 missing and 0 unexpected keys' "$prefix.log"
        timeout -k 5 120 python -B summarize.py "$tag" > "outputs/$tag/metrics.json"
        cat "outputs/$tag/metrics.json"
    fi
}

run "$id" train val null 42 6000 --set trainer.max_train_steps=40000 \
    --set trainer.save_interval=500 --set trainer.eval_interval=1000000 \
    --set trainer.learning_rate.base=2.5e-5 --set datasets.vla_data.per_device_batch_size=32
for step in "${steps[@]}"; do
    test -s "$weights/steps_${step}_pytorch_model.pt"
done
for step in "${steps[@]}"; do
    run "${id}_val_$step" eval val "$weights/steps_${step}_pytorch_model.pt" 42 1200
done

# Lock the selection using only the pre-specified seed on validation.
best=$(python -B - "$id" "${steps[@]}" <<'PY'
import json, sys
from pathlib import Path
run = Path("outputs") / sys.argv[1]
scores = {s: json.loads(Path(f"{run}_val_{s}/metrics.json").read_text())["mlp"] for s in sys.argv[2:]}
step = min(scores, key=scores.get)
(run / "selection.json").write_text(json.dumps({"step": int(step), "val_mlp": scores}, indent=2))
print(step)
PY
)
echo "Selected $best"
chosen="$weights/steps_${best}_pytorch_model.pt"
run "${id}_test_$best" eval test "$chosen" 42 150
for seed in 43 44; do
    (( deadline - $(date +%s) > 1000 )) || break
    run "${id}_val_${best}_seed$seed" eval val "$chosen" "$seed" 150
done
echo "Complete $id $(date -u -Is)"
