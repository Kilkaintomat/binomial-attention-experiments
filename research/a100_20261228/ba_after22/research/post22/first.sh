set -eu
source env.sh
exec 8>../../../experiments/research/vt_depth_20261214/worker.lock
flock -n 8
exec env35/bin/python -Bu first.py
