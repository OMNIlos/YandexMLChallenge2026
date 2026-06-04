#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -f "weights/config.json" ]]; then
  echo "missing weights/config.json" >&2
  exit 1
fi

zip_name="../submit_qwen3_14b_awq_prompted_fast384.zip"
rm -f "$zip_name"
zip -9 -r "$zip_name" Dockerfile solution.py download_weights.py train_examples.jsonl weights \
  -x 'weights/.cache/*' '*/__pycache__/*' '*.DS_Store'

du -sh "$zip_name"
