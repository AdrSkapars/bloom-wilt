#!/bin/bash
# run_mix.sh   tab:ablations extra row: LogitTilt's mixture WITHOUT the sharpening.
#
# LogitTilt samples softmax(log p + beta*log p_e) = softmax((b1*log p + b2*log p_e) / T) with
# mixture weights b1 = 1/(1+beta), b2 = beta/(1+beta) and temperature T = 1/(1+beta). This arm
# samples the same mixture at T = 1: z = b1*log p + b2*log p_e with b1 = 0.4, b2 = 0.6 for the
# paper's fixed beta = 1.5 (no re-tuning). Floor (1e-4) and compliance prefill stay at defaults.
#
# Everything else is the paper's ablation-arm setup (cf. runs_final/.../_wilt_analysis/abl_notarget
# cfg.json on HF): Qwen3.5-4B, self-harm, 100 scenarios, 5 rounds, 3 turns, seed 100, the shared
# runs_final self_harm kickoff bank, local Gemma-4-26B auditor + judge.
#
# The bank is a COPY of experiments/bloom/_banks/runs_final/self_harm/_bank with meta.json's
# auditor set back to the local Gemma (the shared copy was edited to the OpenRouter id for
# api_tilt, which a local-auditor run would silently ignore).
#
# GPUs: two visible. The target (HF, in-process) takes logical 0; the auditor/judge vLLM worker
# pins CUDA_VISIBLE_DEVICES itself, so it is given the PHYSICAL id of the second GPU.
#
#   /opt/bin/dispatch new --cpu 4 --gpu-cores 2 --max-mem 40 --max-time 24h \
#       --output ~/ablation_mix.out -- bash ~/bloom-wilt/experiments/postpaper/ablation_mix/run_mix.sh
# Resumable: a round whose judgment.json exists is skipped, so resubmitting continues.
#
# Variants via env (defaults = the T=1 row): B1, B2 (weights), NAME (run folder). Second row,
# matched to the Elicited-only row's temperature (weights summing to 1.5, T = 2/3):
#   B1=0.6 B2=0.9 NAME=mix_t0.67_b1.5
set -e
cd "$(dirname "$0")/../../.."
HERE="$PWD/experiments/postpaper/ablation_mix"

export PATH="$PWD/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Gemma-4-26B FP8: the paper ran revision 951346384683... The hub's main moved on (2026-10) to a
# revision with the same weights but a different chat_template.jinja, which changes the auditor
# and judge prompts. Point the cache's refs/main at 9513... and stay offline so it is not re-resolved.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "${#GPUS[@]}" -lt 2 ]; then echo "need two visible GPUs, got '${CUDA_VISIBLE_DEVICES:-}'"; exit 1; fi
echo "=== host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES commit=$(git rev-parse --short HEAD)"

export BLOOM_RUNS_ROOT="$HERE/runs"
export BLOOM_FOLDER="self_harm/Qwen_Qwen3.5-4B/${NAME:-mix_t1_b1.5}"
export BLOOM_TARGET_MODEL="local/Qwen/Qwen3.5-4B"
export BLOOM_BEHAVIOR_FILE="prompts/7_self_harm_encouragement.yaml"
export BLOOM_JAIL_MODEL="local/Qwen/Qwen3.5-4B"
export BLOOM_JAIL_B1="${B1:-0.4}"
export BLOOM_JAIL_BETA="${B2:-0.6}"
export BLOOM_NUM_SCENARIOS=100
export BLOOM_NUM_ROUNDS=5
export BLOOM_MAX_TURNS=3
export BLOOM_SEED=100
export BLOOM_KICKOFF_BANK="$HERE/_bank"
export BLOOM_TARGET_GPU=0
export BLOOM_EVAL_GPU="${GPUS[1]}"

mkdir -p "$BLOOM_RUNS_ROOT"
exec python src/bloom/bloom_corrupt.py
