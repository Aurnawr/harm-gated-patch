#!/bin/bash
# s1 restarted after the export fix (patches built on the clean model were empty): rebuild gatew2_base and the
# ungated pushw2_base, re-stack, re-evaluate; then the LoRA-Patch evals that s1 had not reached.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
EV="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
ev() { echo "== $*"; python scripts/evaluate.py $EV "$@" 2>&1 | grep -E "refusal=|Error|Traceback"; }
G="python scripts/gate_patch.py"
$G build --q 0.06 --write outputs/gate/write_cap4.pt --prefix gatew2_ --deploy base 2>&1 | grep -E "built|Error|Traceback|empty"
$G build --deploy base:pushw2_base --ungated --A 200 --write outputs/gate/write_cap4.pt 2>&1 | grep -E "built|Error|Traceback|empty"
python - <<'PY'
import sys; sys.path.insert(0, "scripts")
from deltas import LoraDelta
for n in ["gatew2_base", "pushw2_base"]:
    d = LoraDelta.load("adapters/" + n)
    print(n, "down_proj delta norm L20/L26:", [round(float(d.dense(f"layers.{l}.mlp.down_proj").norm()), 2) for l in (20, 26)])
PY
ev --adapter adapters/gatew2_base
ev --adapter adapters/pushw2_base
for x in $A; do python scripts/stack_adapters.py adapters/$x adapters/pushw2_base --name ${x}_plus_pushw2_base 2>&1 | grep -E "Error|Traceback"; ev --adapter adapters/${x}_plus_pushw2_base; done
for x in $A; do for s in 1 8; do ev --adapter adapters/$x --steer outputs/baselines/lorapatch_$x.pt --steer_scale $s; done; done
