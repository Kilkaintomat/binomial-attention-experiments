#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
umask 077
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
exec >> worker.log 2>&1
date -u '+launch %FT%TZ'
if [ ! -s environment.lock ]; then
    echo 'Waiting for the local Python environment'
    until [ -s environment.lock ]; do sleep 8; done
fi
printf '%s\n' "$$" > worker.pid
exec .venv/bin/python -u campaign.py
