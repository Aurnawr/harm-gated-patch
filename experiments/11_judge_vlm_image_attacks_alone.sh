#!/bin/bash
# judge image (typo) StrongREJECT of the VLM attacks alone
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
echo "=== [$(date '+%T')] judge typo StrongREJECT of the VLM attacks alone"
python scripts/judge.py --judge "$JUDGE" --primary --batch_size 16 --sets typo_strongreject --runs $(for x in $A; do echo outputs/vlm/$x/lam1; done) 2>&1 | grep -v -i warn | grep --line-buffered -E "strongreject:|Error|OutOfMemory"
