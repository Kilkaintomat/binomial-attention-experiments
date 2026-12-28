#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")/model"
exec > ../logs/download.log 2>&1
for f in config.json model.safetensors.index.json tokenizer_config.json special_tokens_map.json tokenizer.json README.md model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  if test ! -f "$f"; then
    date; echo "$f"; curl -fLsS --retry 4 --retry-delay 4 --connect-timeout 25 --speed-limit 1024 --speed-time 90 --max-time 2400 -o "$f.partial" "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/resolve/d6a003a0790b0bf3b9b03a3b3f9e452b4b50d5be/$f"
    mv "$f.partial" "$f"
  fi
done
sha256sum --check checksums
touch .ready
