#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
echo "Waiting for Maze"
while ! test -f runs/a_complete; do
  if test -f A.exit && test "$(cat A.exit)" != 0; then echo "Maze failed"; exit 1; fi
  sleep 15
done
exec 8>../vt_depth_20261214/worker.lock
flock -w 45 8
test "$(cat smoke.exit)" = 0
sha256sum --check runs/a.sha256
sha256sum --check runs/b.sha256
env35/bin/python -u train.py B.json
touch runs/b_complete
