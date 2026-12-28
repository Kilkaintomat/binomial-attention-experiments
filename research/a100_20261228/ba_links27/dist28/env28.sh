#!/bin/bash
set -eu
umask 077
export DIST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LINKS="$(dirname "$DIST")"
export H="$(dirname "$LINKS")"
export BASE="$H/ba_after22/research/post22" LV="$H/ba_loop27" ROUTES="$H/ba_routes26/research/routes26" STB="$H/ba_stability26/research/attn_stability"
cd "$BASE"
source env.sh
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
export PYTHONPATH="$LINKS/research/links27:$STB/.runtime/lib:$ROUTES:$BASE:$BASE/../post26:$BASE/prior"
export ROUTES_RESULTS="$LINKS/results/legacy"
export PY="$BASE/env35/bin/python"
export LANE="$1"
case "$LANE" in
  main|solo|pair|quad0|quad1) ;;
  *) exit 20;;
esac
# A public copy must explicitly bind each lane to its assigned node and GPU.
host="${BA_NODE:?set BA_NODE to the allocated hostname}"
gpu="${BA_DEVICE_INDEX:?set BA_DEVICE_INDEX to the assigned GPU index}"
uuid="${BA_GPU_UUID:?set BA_GPU_UUID to the allocated GPU UUID}"
test "$(hostname)" = "$host"
test "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" = "$uuid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" DIST_UUID="$uuid"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR:-/tmp}/ba28-${USER:-user}-$LANE-inductor"
export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/ba28-${USER:-user}-$LANE-triton"
export LOGS="$DIST/state"
mkdir -p "$LOGS"/{done,locks,logs,errors,current}
