set -eu
for i in $(seq 1 200); do
  test -s env35/lib/python3.12/site-packages/base_gpu.pth && break
  sleep 3
done
export OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
flock -n ../vt_depth_20261214/worker.lock env35/bin/python -u model.py
