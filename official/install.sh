#!/bin/bash
# Run from official/ on a fresh JH. DeepSpeed imports torch at build time.
set -eu
export UV_CACHE_DIR=/tmp/lam-uv-cache CUDA_HOME=/usr/local/cuda
export PATH="$PWD/env/bin:$CUDA_HOME/bin:$PATH"
test -x env/bin/python || python3.12 -m venv env
uv --system-certs pip install --python env/bin/python --no-deps -r <(grep -v '^deepspeed==' versions.txt)
uv --system-certs pip install --python env/bin/python --no-deps --no-build-isolation "$(grep '^deepspeed==' versions.txt)"
