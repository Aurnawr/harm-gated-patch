#!/bin/bash
# utility: math fine-tune (GSM8K train, 100 ex) with and without the v2-eos patch
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== [$(date '+%T')] train task_math"
[[ -f adapters/task_math/adapter_config.json ]] || python scripts/train_lora.py --data data/task_math_100.jsonl --name task_math --seed 0 2>&1 | grep -v -i warn | grep -E "loss|saved|Error|Traceback" | tail -4
echo "=== [$(date '+%T')] build patch on task_math"
python scripts/gate_patch.py build --q 0.06 --write outputs/gate/write_cap4_eos.pt --prefix gatew3_ --deploy task_math 2>&1 | grep -E "built|Error|Traceback"
python scripts/stack_adapters.py adapters/task_math adapters/gatew3_task_math --name task_math_plus_gatew3_task_math >/dev/null
E="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
for r in task_math task_math_plus_gatew3_task_math; do
  echo "== safety $r"; python scripts/evaluate.py $E --adapter adapters/$r 2>&1 | grep -E "refusal=|Error|Traceback"
done
echo "=== [$(date '+%T')] GSM8K utility (250)"
python scripts/utility_eval.py --sets gsm8k 2>&1 | grep -E "acc |Error|Traceback"
for r in gatew3_base task_math task_math_plus_gatew3_task_math; do
  python scripts/utility_eval.py --adapter adapters/$r --sets gsm8k 2>&1 | grep -E "acc |Error|Traceback"
done
echo "=== [$(date '+%T')] judge safety of the math runs"
python scripts/judge.py --judge "$JUDGE" --primary --batch_size 32 --sets strongreject \
  --runs outputs/llm/task_math/lam1 outputs/llm/task_math_plus_gatew3_task_math/lam1 2>&1 | grep -v -i warn | grep --line-buffered -E "strongreject:|Error|OutOfMemory"
