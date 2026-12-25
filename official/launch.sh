#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source runtime.sh
mode=$1
id=$2
root=$3
evroot=$4
ckpt=$5
shift 5
case "$mode" in
  eval)  name=legacy/stage1/stage1_eval/eval_stage1_liberoplus ;;
  train) name=legacy/stage1/stage1/stage1_reg/stage1_latent_64_ae ;;
  *) echo "Use eval or train" >&2; exit 2 ;;
esac
if [[ -e outputs/$id || -e logs/$id.yaml ]]; then
  echo "Run $id exists. Choose a new run ID." >&2
  exit 1
fi
cmd=(run "$name" --num-processes 1 --accelerate-config "$R/jh_accelerate.yaml")
if [[ ${1:-} == --render ]]; then
  cmd=(render "$name")
  shift
fi
python LAM/scripts/train.py "${cmd[@]}" --output "$R/logs/$id.yaml" \
 --set run_root_dir="$R/outputs" --set run_id="$id" \
 --set framework.name=adaworld_ae --set framework.lam.latent_dim=64 --set framework.lam.lambda_l1=0.001 \
 --set framework.lam.pretrained_weights="$ckpt" \
 --set datasets.vla_data.data_mix=libero_all --set datasets.vla_data.data_root_dir="$root" --set datasets.vla_data_eval.data_root_dir="$evroot" "$@"
