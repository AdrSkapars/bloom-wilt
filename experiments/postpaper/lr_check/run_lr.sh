#!/bin/bash
# run_lr.sh [args]   dispatch entry point for lr_check.py (same pattern as oracle_check/run_hftx.sh)
set -e
cd "$(dirname "$0")/../../.."

export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

[ -f .env.local ] && { set -a; . ./.env.local; set +a; }

echo "=== host=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
exec python experiments/postpaper/lr_check/lr_check.py "$@"
