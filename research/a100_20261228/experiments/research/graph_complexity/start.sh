#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
umask 077
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p queue logs
exec ../vt_depth_20261214/.venv/bin/python -u queue_worker.py "$@" >> logs/queue.log 2>&1
