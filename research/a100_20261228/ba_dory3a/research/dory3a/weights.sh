#!/bin/bash
set -euo pipefail
umask 077
cd "${DORY_HOME:?}"
mkdir -p model
cd model
cat >checksums <<'SUM'
70f5fb2adc2f8669d6911e2c8c0cc727cd71d9de1add331210d93b37776a04d5  model-00001-of-00002.safetensors
8c114c5b2c4ea0a2b40894339b61589da09624ce678a693e006e6163cd5da478  model-00002-of-00002.safetensors
623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7  tokenizer.json
7fb26c7c33532b8274c150c00b412e771c2d8cd051cf92dbd269efbda3ee8105  config.json
5af39daa3a27f1f9faa1f59aa29c1780faf7e579b9ccaf734714b713e878c23f  model.safetensors.index.json
SUM
for f in config.json model.safetensors.index.json tokenizer_config.json special_tokens_map.json tokenizer.json README.md model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
    if test ! -f "$f"; then
        curl -fsSL --retry 4 --connect-timeout 25 --max-time 2400 -o "$f.partial" "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/$f"
        mv "$f.partial" "$f"
    fi
done
sha256sum --check checksums
touch .ready
