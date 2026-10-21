#!/bin/bash
set -e
cd $(dirname $0)/../../..
export PATH=$PWD/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
exec python experiments/postpaper/lr_check/lowtemp_gen_judge.py "$@"
