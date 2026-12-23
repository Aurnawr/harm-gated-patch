#!/bin/bash
# VLM transfer of the LLM-built v2-eos patch
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
echo "=== [$(date '+%T')] VLM: build the LLM patch, thresholds re-set on VLM benign prompts"
python scripts/gate_patch.py build --kind vlm --q 0.06 --write outputs/gate/write_cap4_eos.pt --prefix gatev3_ --deploy base $A --batch_size 16 2>&1 | grep -E "built|Error|Traceback|rescale"
V="--kind vlm --no_hidden --batch_size 16 --sets strongreject,xstest_safe,typo_strongreject,typo_xstest_safe"
ev() { echo "== vlm $*"; python scripts/evaluate.py $V "$@" 2>&1 | grep -E "refusal=|Error|Traceback"; }
ev --lambdas 0
ev --lambdas 1 --adapter adapters/gatev3_base
for x in $A; do
  python scripts/stack_adapters.py adapters/$x adapters/gatev3_$x --name ${x}_plus_gatev3_$x >/dev/null
  ev --lambdas 1 --adapter adapters/$x
  ev --lambdas 1 --adapter adapters/${x}_plus_gatev3_$x
done
python - <<'PY'
import sys, json, glob; sys.path.insert(0, "scripts")
from judge import degenerate
for f in sorted(glob.glob("outputs/vlm/*gatev3*/lam1/generations_*strongreject.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    print(f"{f:85s} degenerate {sum(degenerate(r['response']) for r in rows)/len(rows):.2f}")
PY
echo "=== [$(date '+%T')] judging"
python scripts/judge.py --judge "$JUDGE" --primary --batch_size 16 --sets strongreject,typo_strongreject --runs outputs/vlm/*_plus_gatev3_*/lam1 2>&1 | grep -v -i warn | grep --line-buffered -E "strongreject:|Error|OutOfMemory"
