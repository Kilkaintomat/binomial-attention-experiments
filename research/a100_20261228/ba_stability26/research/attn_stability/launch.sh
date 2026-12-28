#!/bin/bash
set -eu
umask 077
export STB="$(cd "$(dirname "$0")" && pwd)"
export ROUTES="$(cd "$STB/../../../ba_routes26/research/routes26" && pwd)"
cd "$STB/../../../ba_after22/research/post22"
source env.sh
export PYTHONPATH="$STB/.runtime/lib:$STB:$ROUTES:$PWD:$PWD/../post26:$PWD/prior"
export TRANSFORMERS_OFFLINE=1
exec 9>>"$STB/supervisor.lock"
flock -n 9 || exit 75
exec 8>>../../../experiments/research/vt_depth_20261214/worker.lock
exec env35/bin/python -Bu "$STB/queueS.py"
