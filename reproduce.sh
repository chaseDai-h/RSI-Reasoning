#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:-scale_v3}
size=${2:-06}
seed=${3:-42}
case "$stage/$size" in scale_v3/06|scale_v3/17|extend06/06) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Select one GPU}"
export DATA="$PWD/assets/gsm8k" MODEL="$PWD/assets/q$size" OUT="runs/q3_${size}_s$seed"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
cd "$stage"
args=(--questions 1000 --val 500 --probes 500 --cap 480 --batch 160 --seed "$seed")
if [[ "$stage" == scale_v3 ]]; then
  args+=(--rounds 5 --transfer)
else
  args+=(--rounds 10)
fi
bash pilot.sh "${args[@]}"
python challenge.py "$OUT"
python diagnose.py "$OUT"
python summarize.py "$OUT"
python learning.py "$OUT"
date -Is > "$OUT/COMPLETE"
