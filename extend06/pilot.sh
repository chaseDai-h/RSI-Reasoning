#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Choose one free device with CUDA_VISIBLE_DEVICES}"
: "${MODEL:?Set MODEL to the local Qwen3-1.7B directory}"
: "${DATA:?Set DATA to the directory containing train.jsonl}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then echo 'Choose just one device.'; exit 2; fi
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
OUT=${OUT:-runs/pilot42}
python check_env.py --data "$DATA" --model "$MODEL"
python -m unittest -v test_core
python -u run.py --model "$MODEL" --data "$DATA" --out "$OUT" --resume "$@"
python audit.py "$OUT"
