#!/bin/bash
set -eu
cd "$(dirname "$0")/../post22"
source env.sh
export PYTHONPATH="$PWD:$PWD/../post26:${PYTHONPATH:-}"
export TRANSFORMERS_OFFLINE=1
exec 8>>../../../experiments/research/vt_depth_20261214/worker.lock
flock -n 8 || { echo 'GPU worker lock busy'; exit 75; }
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo 'active GPU process, no launch'; exit 76; fi
exec env35/bin/python -Bu ../post26/runner26.py
