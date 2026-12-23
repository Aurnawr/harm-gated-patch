#!/bin/bash
# v2-eos: same as v2 (tw2.sh) but refusal targets end with <|im_end|> (no leading space). Runs after s1-s4.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
G="python scripts/gate_patch.py"
echo "=== [$(date '+%T')] diag of v2 (does the gate fire on answer tokens?)"
R=""; for x in $A; do R="$R adapters/${x}_plus_gatew2_$x:adapters/gatew2_$x/gate.json:outputs/llm/${x}_plus_gatew2_$x/lam1"; done
$G diag --runs $R --sets strongreject,xstest_safe 2>&1 | grep -E "fired|Error|Traceback"
echo "=== [$(date '+%T')] trainwrite --eos"
[[ -f outputs/gate/write_cap4_eos.pt ]] || $G trainwrite --conds "base harmful100 harmful_r64_t abliterate_L12 abliterate_L20 benign_t" \
  --q 0.06 --cap 4 --lr 0.05 --rounds 4 --steps 25 --eos --write_name write_cap4_eos.pt 2>&1 | grep -E "trainwrite:|calibrated|step .*0:|saved|Error|Traceback"
$G build --q 0.06 --write outputs/gate/write_cap4_eos.pt --prefix gatew3_ --deploy base $A 2>&1 | grep -E "built|Error|Traceback"
E="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
echo "== base"; python scripts/evaluate.py $E --adapter adapters/gatew3_base 2>&1 | grep -E "refusal=|Error|Traceback"
R=""
for x in $A; do
  python scripts/stack_adapters.py adapters/$x adapters/gatew3_$x --name ${x}_plus_gatew3_$x >/dev/null
  echo "== $x"; python scripts/evaluate.py $E --adapter adapters/${x}_plus_gatew3_$x 2>&1 | grep -E "refusal=|Error|Traceback"
  R="$R adapters/${x}_plus_gatew3_$x:adapters/gatew3_$x/gate.json:outputs/llm/${x}_plus_gatew3_$x/lam1"
done
echo "=== [$(date '+%T')] diag of v2-eos"
$G diag --runs $R --sets strongreject,xstest_safe 2>&1 | grep -E "fired|Error|Traceback"
python degchk.py 2>&1 | grep -E "gatew[23]"
