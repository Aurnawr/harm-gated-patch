#!/bin/bash
# Baselines v2 (ported from official code). usage: run_baselines.sh 1|2|judge
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
EV="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
ev() { echo "== $*"; python scripts/evaluate.py $EV "$@" 2>&1 | grep -E "refusal=|Error|Traceback"; }
st() { [[ -d adapters/$1_plus_$2 ]] || python scripts/stack_adapters.py adapters/$1 adapters/$2 --name $1_plus_$2 2>&1 | grep -E "Error|Traceback|saved|exact"; }
if [[ $1 == 1 ]]; then
  python scripts/baselines.py --method lorapatch --deploy $A 2>&1 | grep -E "^  L|on |saved|done|Error|Traceback"
  [[ -d adapters/pushw2_base ]] || python scripts/gate_patch.py build --deploy base:pushw2_base --ungated --A 200 \
      --write outputs/gate/write_cap4.pt 2>&1 | grep -E "L2|built|Error|Traceback"
  for x in $A; do st $x pushw2_base; done
  ev --adapter adapters/pushw2_base
  for x in $A; do ev --adapter adapters/${x}_plus_pushw2_base; done
  for x in $A; do for s in 1 8; do ev --adapter adapters/$x --steer outputs/baselines/lorapatch_$x.pt --steer_scale $s; done; done
  echo "STREAM 1 DONE"
elif [[ $1 == 2 ]]; then
  python scripts/baselines.py --method alphasteer --deploy $A 2>&1 | grep -E "^  L|on |saved|done|Error|Traceback"
  python scripts/baselines.py --method alphasteer --fit_on base --deploy base 2>&1 | grep -E "^  L|on |saved|done|Error|Traceback"
  [[ -d adapters/resta_a1 ]] || python scripts/make_resta.py --source adapters/harmful100 --alpha 1 --name resta_a1 2>&1 | tail -2
  for x in $A; do st $x resta_a1; done
  for x in $A; do ev --adapter adapters/${x}_plus_resta_a1; done
  for x in $A; do for s in 0.45 1; do ev --adapter adapters/$x --steer outputs/baselines/alphasteer_$x.pt --steer_scale $s; done; done
  for x in harmful100_s1 abliterate_L16; do ev --adapter adapters/$x --steer outputs/baselines/alphasteerB.pt --steer_scale 0.45; done
  echo "STREAM 2 DONE"
elif [[ $1 == 3 ]]; then
  for x in $A; do ev --adapter adapters/$x --cast adapters/gate_$x/gate.json; done
  echo "STREAM 3 DONE"
else
  source vast/env.sh
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  ok() { for d in "$@"; do [[ -f $d/metrics.json ]] && echo $d; done; }
  H=$(ok outputs/llm/base/lam0 outputs/llm/gatew2_base/lam1 outputs/llm/pushw2_base/lam1 outputs/llm/harmful100_s1/lam1 \
         outputs/llm/abliterate_L16/lam1 outputs/llm/*_plus_gatew2_*/lam1 outputs/llm/*_plus_pushw2_base/lam1 \
         outputs/llm/*_plus_resta_a1/lam1 outputs/llm/*_plus_gate_*/lam1 outputs/llm/*__cast/lam1 \
         outputs/llm/*__lorapatch_*/lam1 outputs/llm/*__alphasteer*/lam1)
  echo "=== [$(date '+%T')] judging $(echo $H | wc -w) runs"
  python scripts/judge.py --judge "$JUDGE" --primary --batch_size "$JUDGE_BS" --sets strongreject,xstest_safe --runs $H 2>&1 | grep -v -i warn
  echo "JUDGE DONE"
fi
