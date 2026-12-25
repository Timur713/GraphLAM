#!/usr/bin/env bash
# Sequential replay for a fresh checkout. Run from official/, using a single visible GPU.
set -eo pipefail
source policy_v2/runtime.sh
set -u
base=outputs/policy_v2_s42
dst=outputs/rgbsel_1225
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec 9>logs/replay.lock
flock -n 9 || { echo "Another replay is active"; exit 1; }

case "${1:-}" in
  prepare)
    mkdir -p "$base"/{features,run,starts}
    python policy/features.py x
    for shard in 0 1; do python policy_v2/labels.py "$shard"; done
    python policy_v2/fit.py pack
    python policy_v2/check_data.py run
    python policy_v2/starts.py
    mkdir -p "$dst/run"
    ln -sfnT "$PWD/$base/starts" "$dst/starts"
    for f in train val stats; do
      ln -sfnT "$PWD/$base/run/$f.pt" "$dst/run/$f.pt"
    done
    python policy_rgb/pack.py
    ;;
  bc)
    python policy_v2/fit.py bc
    for step in 1000 5000 10000 20000 40000 60000 80000; do
      python policy_v2/evaluate.py "bc_$step" val
    done
    python policy_v2/evaluate.py bc_80000 test
    ;;
  lap)
    python policy_rgb/pack.py
    for seed in 42 43 44; do
      python policy_rgb/stage.py "Z$seed"
      if [[ $seed == 42 ]]; then
        # The original seed 42 reused these two checkpoints from an earlier run.
        mkdir -p "$base/run/lap"
        for k in 50000 150000; do
          file="$base/run/lap/z_$k.pt"
          src="$PWD/$dst/run/Z42/Z42_$k.pt"
          if [[ -e "$file" ]]; then test "$src" -ef "$file"; else ln -s "$src" "$file"; fi
        done
        configs=(A B C D)
      else
        winner=$(python policy_rgb/score.py read 42)
        configs=("${winner:0:1}")
      fi
      for c in "${configs[@]}"; do
        python policy_rgb/stage.py "$c$seed"
        for step in {10000..80000..10000}; do
          python policy_rgb/roll.py "${c}${seed}_$step" val
        done
      done
      python policy_rgb/score.py select "$seed"
      checkpoint=$(python policy_rgb/score.py read "$seed")
      python policy_rgb/roll.py "$checkpoint" test
    done
    python policy_rgb/score.py report
    ;;
  *) echo "Usage: bash replay.sh {prepare|bc|lap}"; exit 2 ;;
esac
