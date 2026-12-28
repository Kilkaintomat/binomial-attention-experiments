set -eu
cd pretrained
rev=15852e8c16360a2fea060d615a32b45270f8a8fc
for file in config.json tokenizer_config.json tokenizer.json model.safetensors.index.json model.safetensors-00001-of-00001.safetensors; do
  test -s "$file" && continue
  echo "$file"
  curl -fsSL --retry 3 --connect-timeout 15 --max-time 1800 "https://huggingface.co/Qwen/Qwen3.5-2B/resolve/$rev/$file" -o "$file.part"
  mv "$file.part" "$file"
done
sha256sum *.safetensors
