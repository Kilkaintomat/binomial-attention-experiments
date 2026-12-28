#!/bin/bash
set -eu
umask 077
export ROUTES="$(cd "$(dirname "$0")" && pwd)"
cd "$ROUTES/../../../ba_after22/research/post22"
source env.sh
export PYTHONPATH="$ROUTES:$PWD:$PWD/../post26:$PWD/prior"
export TRANSFORMERS_OFFLINE=1
exec 9>>"$ROUTES/supervisor.lock"
flock -n 9 || exit 75
exec 8>>../../../experiments/research/vt_depth_20261214/worker.lock
exec env35/bin/python -Bu "$ROUTES/runR.py"
