#!/bin/bash
set -eu
umask 077
export LINKS=$(cd "$(dirname "$0")/../.." && pwd)
H=$(dirname "$LINKS")
export BASE="$H/ba_after22/research/post22" LV="$H/ba_loop27" ROUTES="$H/ba_routes26/research/routes26" STB="$H/ba_stability26/research/attn_stability"
cd "$BASE"
source env.sh
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
export PYTHONPATH="$LINKS/research/links27:$STB/.runtime/lib:$ROUTES:$PWD:$PWD/../post26:$PWD/prior"
exec 9>>"$LINKS/supervisor.lock"
flock -n 9 || exit 75
exec 8>>"$H/experiments/research/vt_depth_20261214/worker.lock"
exec env35/bin/python -Bu "$LINKS/research/links27/dispatch.py"
