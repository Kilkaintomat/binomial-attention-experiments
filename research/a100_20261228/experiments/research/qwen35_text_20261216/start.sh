#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
exec 8>../vt_depth_20261214/worker.lock
flock -n 8 || { echo 'GPU queue busy'; exit 2; }
test "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 || { echo 'GPU in use'; exit 3; }
test "$(cat unit.exit)" = 0
test -s data/maze_ready.json
mkdir -p runs
sha256sum graph.py maze.py model.py train.py A.json > runs/a.sha256
env35/bin/python -u train.py A.json
touch runs/a_complete
