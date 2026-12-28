#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
exec 8>../vt_depth_20261214/worker.lock
flock -n 8 || { echo "GPU queue busy"; exit 2; }
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -1)" -lt 2048 || { echo "GPU occupied"; exit 3; }
exec env35/bin/python -u start22.py
