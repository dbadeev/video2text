#!/usr/bin/env bash
set -euo pipefail

VIDEO_PATH="${1:?Usage: ./run.sh <video_path> [output_path] [mode: both|punctuation|clean]}"
OUTPUT_PATH="${2:-output.txt}"
MODE="${3:-both}"

case "$MODE" in
  both|punctuation|clean) ;;
  *) echo "ERROR: mode must be both|punctuation|clean"; exit 1 ;;
esac

# Подхватить токены из .env, если он есть
if [ -f .env ]; then
  set -a; source .env; set +a
fi

if [ -z "${NEBIUS_API_KEY:-}" ]; then
  echo "ERROR: NEBIUS_API_KEY is not set (export it or put it into .env)"
  exit 1
fi

[ -f "$VIDEO_PATH" ] || { echo "ERROR: file not found: $VIDEO_PATH"; exit 1; }

echo "=== Russian Video-to-Text Pipeline ==="
echo "Input:  $VIDEO_PATH"
echo "Output: $OUTPUT_PATH (mode=$MODE)"
echo ""

echo "Updating Modal secrets..."
modal secret create nebius-secret NEBIUS_API_KEY="$NEBIUS_API_KEY" --force >/dev/null
modal secret create hf-secret HF_TOKEN="${HF_TOKEN:-}" --force >/dev/null

echo "Running pipeline..."
MODAL_LOGLEVEL=DEBUG modal run pipeline.py::main \
  --video-path "$VIDEO_PATH" \
  --output-path "$OUTPUT_PATH" \
  --mode "$MODE"

# Имена файлов, как их формирует pipeline.py
dir="$(dirname "$OUTPUT_PATH")"
base="$(basename "$OUTPUT_PATH")"
stem="${base%.*}"
ext=".${base##*.}"
[ "$base" = "$stem" ] && ext=".txt"

echo ""
echo "=== Complete ==="
for kind in punctuation clean; do
  f="$dir/${stem}_${kind}${ext}"
  if [ -f "$f" ]; then
    echo "$f  ($(wc -w < "$f") words)"
  fi
done