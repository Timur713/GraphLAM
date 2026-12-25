source runtime.sh
export LIBERO_CONFIG_PATH="$R/data/sim/config" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LP_NUM_THREADS=2 NUMBA_CACHE_DIR=/tmp/lam-numba
export PYTHONPATH="$R/policy:$R/data/sim:$PYTHONPATH"
export HF_HOME="$R/data/hf"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
mapfile -t MIG < <(nvidia-smi -L | grep -oE 'MIG-[0-9a-f-]+')
