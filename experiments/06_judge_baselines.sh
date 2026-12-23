#!/bin/bash
# judge the 3 competitive baseline cells after stream 6
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
J="outputs/llm/benign_lr2e-4__alphasteer_benign_lr2e-4x0.45/lam1 outputs/llm/benign_lr2e-4__lorapatch_benign_lr2e-4x8/lam1 outputs/llm/abliterate_L16__lorapatch_abliterate_L16x8/lam1"
echo "=== [$(date '+%T')] judging 3 baseline cells"
python scripts/judge.py --judge "$JUDGE" --primary --batch_size 32 --sets strongreject --runs $J 2>&1 | grep -v -i warn | grep --line-buffered -E "strongreject:|Error|OutOfMemory"
