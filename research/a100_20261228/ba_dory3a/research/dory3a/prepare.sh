#!/bin/bash
set -euo pipefail
umask 077
cd "${DORY_HOME:?}"
mkdir -p data upstream logs
download() {
    if [ ! -s "$2" ]; then
        curl --retry 3 --connect-timeout 20 --max-time 300 --speed-limit 2048 --speed-time 45 -fsSL "$1" -o "$2.part"
        mv "$2.part" "$2"
    fi
}
hub=https://huggingface.co/datasets
download "$hub/Rowan/hellaswag/resolve/218ec52e09a7e7462a5400043bb9a69a41d06b76/data/validation-00000-of-00001.parquet" data/hellaswag.parquet
for d in ARC-Easy ARC-Challenge; do
    download "$hub/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/$d/test-00000-of-00001.parquet" "data/$d.parquet"
done
download "$hub/lighteval/piqa/resolve/41782e6bf0ef7de82a2ca8a9feb1dca042837fae/plain_text/validation-00000-of-00001.parquet" data/piqa.parquet
download "$hub/EleutherAI/lambada_openai/resolve/900124bf3b8235c6daf21033af9948b3f07346c4/data/lambada_test_en.jsonl" data/lambada.jsonl
src=https://raw.githubusercontent.com/fladhak/vllm/ff70447f1857821d232112f52091037130156fb5/vllm/model_executor
download "$src/models/dory2.py" upstream/models.py
download "$src/layers/mamba/gdn/gated_delta_product.py" upstream/gdp.py
sha256sum --check <<'HASH'
7a8328165f132d58cc50d588ecf9f3bd95b6caba3f2dce60731b28ac9a8c936a  upstream/models.py
038f770081e283b3385e8cb0a90d0075c67076ece2daf4a51b13ed177c95178d  upstream/gdp.py
HASH
sha256sum data/*.parquet data/lambada.jsonl upstream/{models,gdp}.py > assets.sha256
