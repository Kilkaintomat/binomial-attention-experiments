#!/bin/bash
set -eu
umask 077
PR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PR/../ba_after22/research/post22"
source env.sh
PY="$PWD/env35/bin/python"
cd "$PR"
export PYTHONPATH="$PR/../ba_stability26/research/attn_stability/.runtime/lib:$PR/src:$PR"
export LOOP_DEVICE=cuda REACH_DATA="$PR/assets/graphs" LOOP_OUTPUT=results/loop27
export TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2
mkdir -p "$LOOP_OUTPUT"
exec 9>>"$PR/supervisor.lock"
flock -n 9 || exit 75
exec 8>>"$PR/../experiments/research/vt_depth_20261214/worker.lock"
exec "$PY" -Bu -m loop27.queue
