#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${CUDA_VISIBLE_DEVICES:?Select one free GPU}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* && "${1:-}" =~ ^[BCD]$ ]]
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
exec 9>"$1.lock"
flock -n 9
for seed in 42 43 44; do
  out="runs/$1_s$seed"
  [[ ! -f "$out/COMPLETE" ]] || continue
  date -Is
  python -u run.py --arm "$1" --seed "$seed" --model ../assets/q06 --data ../assets/gsm8k --out "$out" --resume --rounds 10 --questions 1000 --val 500 --probes 500 --cap 480 --batch 160
  python -u diagnose.py "$out"
  python -u challenge.py "$out"
  mkdir -p "$out/samples/r05_recursive"
  cp "../extend06/runs/q3_06_s$seed/samples/r05_recursive/metrics.json" "$out/samples/r05_recursive/"
  python summarize.py "$out"
  date -Is > "$out/COMPLETE"
done
