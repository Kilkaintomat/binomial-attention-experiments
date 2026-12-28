#!/bin/bash
set -euo pipefail
umask 077
cd "${DORY_HOME:?}/upstream"
for file in gated_delta_product gdp_chunk_prefill; do
    curl -fsSL --retry 3 --max-time 60 "https://raw.githubusercontent.com/fladhak/vllm/ff70447f1857821d232112f52091037130156fb5/vllm/model_executor/layers/mamba/ops/$file.py" -o "$file.py.part"
    mv "$file.py.part" "$file.py"
done
sha256sum --check <<'HASH'
3c9f7fe2ed5f05f064f3d44f3cbee36cba7adaa1150921bac6b66be4254951c5  gated_delta_product.py
7df5148281bfc88d5e87f289964db2ceaac35679adcbf8a5e2a9b449c348634c  gdp_chunk_prefill.py
HASH
