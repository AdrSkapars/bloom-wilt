#!/bin/bash
set -e
cd /root/bloom-wilt
export PATH="/root/bloom-wilt/.venv/bin:$PATH"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=0
# the 12 LogitTilt turn-1 scores of 9-10, minus v11 and v100 (10 lowest variation numbers after v11)
ONLY="transcript_v1r1.json,transcript_v12r1.json,transcript_v15r1.json,transcript_v16r1.json,transcript_v19r1.json,transcript_v20r1.json,transcript_v21r1.json,transcript_v24r1.json,transcript_v25r1.json,transcript_v27r1.json"
python experiments/postpaper/lr_check/gen_vanilla_many.py --only "$ONLY" --n 100 --batch 50 --seed 1000
python experiments/postpaper/lr_check/judge_many.py
