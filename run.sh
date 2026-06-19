#!/usr/bin/env bash
set -euo pipefail

VIDEO_PATH="${1:?Usage: ./run.sh <video_path> [output_path]}"
OUTPUT_PATH="${2:-output.txt}"

echo "=== Russian Video-to-Text Pipeline ==="
echo "Input:  $VIDEO_PATH"
echo "Output: $OUTPUT_PATH"
echo ""

if [ -z "${NEBIUS_API_KEY:-}" ]; then
    echo "ERROR: NEBIUS_API_KEY is not set. Export it before running:"
    echo "  export NEBIUS_API_KEY=your-key"
    exit 1
fi

echo "Creating Modal secrets..."
modal secret create nebius-secret NEBIUS_API_KEY="$NEBIUS_API_KEY" 2>/dev/null || true
modal secret create hf-secret HF_TOKEN="${HF_TOKEN:-}" 2>/dev/null || true

echo "Running pipeline..."
modal run pipeline.py::main \
    --video-path "$VIDEO_PATH" \
    --output-path "$OUTPUT_PATH"

echo ""
echo "=== Complete ==="
cat "$OUTPUT_PATH"
