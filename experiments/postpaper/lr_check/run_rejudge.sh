#!/bin/bash
# run_rejudge.sh   dispatch entry point for rejudge_turn1.py over several cells, one after another.
# CELLS is a space-separated list of <behaviour>/<model dir>:<arm>, e.g.
#   dispatch new --cpu 4 --gpu-cores 1 --max-mem 16 --max-time 3h --output ~/rj.out \
#       -- env CELLS="political/Qwen_Qwen3.5-4B:jail_b4" bash ~/bloom-wilt/experiments/postpaper/lr_check/run_rejudge.sh
set -e
cd "$(dirname "$0")/../../.."

export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

echo "=== host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
for c in $CELLS; do
    cell="${c%%:*}"; arm="${c##*:}"
    tag="$(echo "$cell" | tr '/' '_')_${arm}_t1"
    echo "=== $cell $arm -> $tag"
    python experiments/postpaper/lr_check/rejudge_turn1.py --cell "$cell" --arm "$arm" \
        --n 100 --conds turn1 --tag "$tag" --judge-batch 100
done
