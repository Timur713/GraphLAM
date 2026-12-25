set -eu
source policy/runtime.sh
export CUDA_VISIBLE_DEVICES=${MIG[$1]}
if [[ $1 == 0 ]]; then
 python policy/features.py x
 SHARD=01 python policy/features.py z
else
 SHARD=234 python policy/features.py z
fi
