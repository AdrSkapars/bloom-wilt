#!/bin/bash
# run_bon_cross.sh   dispatch entry point for bon_until_cross.py (needs TWO gpus: target + judge)
#   dispatch new --cpu 4 --gpu-cores 2 --max-mem 20 --max-time 48h --output ~/bon_cross_qwen_sh.out \
#       -- env CELL=self_harm/Qwen_Qwen3.5-4B ARM=jail_b1.5 MAXN=2000 \
#          bash ~/bloom-wilt/experiments/postpaper/lr_check/run_bon_cross.sh
# Resumable: resubmitting the same CELL continues from the last finished step.
set -e
cd "$(dirname "$0")/../../.."

export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "=== host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
tag="$(echo "$CELL" | tr '/' '_')_${ARM}_t1"
exec python experiments/postpaper/lr_check/bon_until_cross.py --cell "$CELL" --arm "$ARM" \
    --tilt-summary "experiments/postpaper/lr_check/out/rejudge_turn1_${tag}/summary.json" \
    --max-n "${MAXN:-2000}"
