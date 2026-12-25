set -eu
cd "$R"
base=https://huggingface.co
for m in facebook/dinov2-base sentence-transformers/all-MiniLM-L6-v2; do
 d=data/${m##*/}
 mkdir -p "$d"
 files="config.json model.safetensors"
 if [[ $m == facebook* ]]; then files="$files preprocessor_config.json"; else files="$files tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt"; fi
 for f in $files; do
  if [[ ! -s $d/$f ]]; then
   curl -fsSL --retry 2 "$base/$m/resolve/main/$f" -o "$d/$f.part"
   mv "$d/$f.part" "$d/$f"
  fi
  sha256sum "$d/$f"
 done
done
