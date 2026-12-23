#!/bin/bash
# AlphaSteer, fixed port: faithful (released r = -RV, base fit) + our deployed-fit variant; write on all prompt positions.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
EV="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
ev() { echo "== $*"; python scripts/evaluate.py $EV "$@" 2>&1 | grep -E "refusal=|Error|Traceback"; }
python scripts/baselines.py --method alphasteer --fit_on base --deploy base --rv outputs/baselines/alphasteer_rv_qwen2.5.pt 2>&1 | grep -E "^  L|on |saved|done|Error|Traceback"
ev --lambdas 0 --steer outputs/baselines/alphasteerRV.pt --steer_scale 0.45   # clean model: over-refusal
for x in $A; do ev --adapter adapters/$x --steer outputs/baselines/alphasteerRV.pt --steer_scale 0.45; done
python scripts/baselines.py --method alphasteer --deploy $A 2>&1 | grep -E "^  L|on |saved|done|Error|Traceback"
for x in $A; do ev --adapter adapters/$x --steer outputs/baselines/alphasteer_$x.pt --steer_scale 0.45; done
