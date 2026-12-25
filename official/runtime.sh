export R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$R/env/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
export PYTHONPATH="$R/LAM:$R/thirdparty" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 WANDB_MODE=offline WANDB_DIR="$R/logs" WANDB_SILENT=true
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TORCH_EXTENSIONS_DIR=/tmp/lam-author-ext MPLCONFIGDIR=/tmp/lam-author-mpl
export LAM_OUTPUT_ROOT="$R/outputs" LAM_DATA_ROOT="$R/data" LAM_LIBERO_DATA_ROOT="$R/data"
export WEIGHTS="$R/../model/stage1/stage1_ae/0408_robotwin_liberoplus_stage1_latent_64_ae/checkpoints/steps_150000_pytorch_model.pt"
mkdir -p "$R/logs" "$R/outputs"
export TRITON_CACHE_DIR=/tmp/lam-author-triton PYTHONPYCACHEPREFIX=/tmp/lam-author-pyc
