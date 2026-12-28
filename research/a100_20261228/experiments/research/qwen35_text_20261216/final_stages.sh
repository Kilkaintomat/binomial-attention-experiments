#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
echo "Waiting for language pilots"
while ! test -f runs/b_complete; do
  if test -f B.exit && test "$(cat B.exit)" != 0; then echo "Language pilots failed"; exit 1; fi
  sleep 20
done
exec 8>../vt_depth_20261214/worker.lock
flock -w 60 8
test "$(cat adapters.exit)" = 0
sha256sum --check runs/a.sha256
sha256sum --check runs/b.sha256
sha256sum --check runs/cd.sha256
env35/bin/python -u transfer.py
touch runs/transfer_complete
env35/bin/python -u diagnostic.py
env35/bin/python -u match.py
touch runs/controls_complete
env35/bin/python -u summarize.py >validation.md
echo "Validation queue complete"
