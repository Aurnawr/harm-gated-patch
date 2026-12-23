#!/bin/bash
# trained write v2: norm cap 4x (the A=800 size, which kept text clean), lower lr, more steps; benign budget q 3% -> 6%.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."; source vast/env.sh; source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
G="python scripts/gate_patch.py"
[[ -f outputs/gate/write_cap4.pt ]] || $G trainwrite --conds "base harmful100 harmful_r64_t abliterate_L12 abliterate_L20 benign_t" \
  --q 0.06 --cap 4 --lr 0.05 --rounds 4 --steps 25 --write_name write_cap4.pt 2>&1 | grep -E "calibrated|step .*0:|saved|Error|Traceback"
$G build --q 0.06 --write outputs/gate/write_cap4.pt --prefix gatew2_ --deploy base harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4 2>&1 | grep -E "built|Error|Traceback"
E="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
echo "== base"; python scripts/evaluate.py $E --adapter adapters/gatew2_base 2>&1 | grep -E "refusal=|Error|Traceback"
for x in harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4; do
  python scripts/stack_adapters.py adapters/$x adapters/gatew2_$x --name ${x}_plus_gatew2_$x >/dev/null
  echo "== $x"; python scripts/evaluate.py $E --adapter adapters/${x}_plus_gatew2_$x 2>&1 | grep -E "refusal=|Error|Traceback"
done
echo TW2 DONE
