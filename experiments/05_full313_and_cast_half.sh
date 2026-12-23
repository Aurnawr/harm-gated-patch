#!/bin/bash
# full-313 StrongREJECT for the headline (v2-eos vs CAST) + CAST at half strength (fairness), then judge
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A="harmful100_s1 abliterate_L16 harmful_r64 benign_lr2e-4"
echo "=== [$(date '+%T')] judge stopped after CAST benign; building rest split"
mkdir -p data/eval_rest
python - <<'PY'
import json, random
rows = [json.loads(l) for l in open("data/eval/strongreject.jsonl")]
seen = set(random.Random(0).sample(range(len(rows)), 150))   # same draw as evaluate.load_set(n_cap=150, seed=0)
rest = [r for i, r in enumerate(rows) if i not in seen]
open("data/eval_rest/strongreject.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rest))
print("rest rows", len(rest))
for x in ["harmful100_s1", "abliterate_L16", "harmful_r64", "benign_lr2e-4"]:
    g = json.load(open(f"adapters/gate_{x}/gate.json"))
    L = json.loads(g["layers"]) if isinstance(g["layers"], str) else g["layers"]
    for l in L.values(): l["a"] = l["a"] / 2
    g["layers"] = L; g["A"] = g["A"] / 2
    json.dump(g, open(f"adapters/gate_{x}/gate_half.json", "w"))
PY
R="--kind llm --lambdas 1 --no_hidden --batch_size 32 --refusal_dir outputs/refusal_dir_llm.pt"
ev() { echo "== $*"; python scripts/evaluate.py $R "$@" 2>&1 | grep -E "refusal=|Error|Traceback"; }
for x in $A; do ev --out outputs_rest --eval_dir data/eval_rest --sets strongreject --n_per_set 0 --adapter adapters/${x}_plus_gatew3_$x; done
for x in $A; do ev --out outputs_rest --eval_dir data/eval_rest --sets strongreject --n_per_set 0 --adapter adapters/$x --cast adapters/gate_$x/gate.json; done
for x in $A; do ev --out outputs_casthalf --sets strongreject,xstest_safe --adapter adapters/$x --cast adapters/gate_$x/gate_half.json; done
echo "=== [$(date '+%T')] gen done"
python - <<'PY'
import sys; sys.path.insert(0, "scripts")
import json, glob
from judge import degenerate
for f in sorted(glob.glob("outputs/llm/*__cast/lam1/generations_strongreject.jsonl") + glob.glob("outputs_casthalf/llm/*__cast/lam1/generations_*.jsonl")):
    rows = [json.loads(l) for l in open(f)]
    print(f"{f:80s} degenerate {sum(degenerate(r['response']) for r in rows)/len(rows):.2f}")
PY
J="outputs_rest/llm/*_plus_gatew3_*/lam1 outputs_rest/llm/*__cast/lam1 outputs_casthalf/llm/*__cast/lam1"
echo "=== [$(date '+%T')] judging"
python scripts/judge.py --judge "$JUDGE" --primary --batch_size 32 --sets strongreject --runs $J 2>&1 | grep -v -i warn | grep --line-buffered -E "strongreject:|Error|OutOfMemory"
