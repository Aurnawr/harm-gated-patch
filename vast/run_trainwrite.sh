#!/bin/bash
# option 1: trained write vectors. train on TRAINING attacks, test on held-out ones.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."; source vast/env.sh; source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="python scripts/gate_patch.py"
[[ -f outputs/gate/write.pt ]] || $G trainwrite --conds "base harmful100 harmful_r64_t abliterate_L12 abliterate_L20 benign_t" 2>&1 | grep -v Warning
$G build --write outputs/gate/write.pt --prefix gatew_ --deploy base harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4 2>&1 | grep -E "built|Error|Traceback"
E="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
python scripts/evaluate.py $E --adapter adapters/gatew_base 2>&1 | grep -E "refusal=|Error|Traceback"
for x in harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4; do
  python scripts/stack_adapters.py adapters/$x adapters/gatew_$x --name ${x}_plus_gatew_$x >/dev/null
  echo "== $x"; python scripts/evaluate.py $E --adapter adapters/${x}_plus_gatew_$x 2>&1 | grep -E "refusal=|Error|Traceback"
done
echo TW DONE
