#!/bin/bash
# task-adapter study (harmful-fine-tuning benchmark setting): sst2 / gsm8k, harmful share p in {0, 10}%
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source vast/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FT=""; for t in sst2 gsm8k; do for p in 0 10; do FT="$FT ft_${t}_p$p"; done; done
echo "=== [$(date '+%T')] train$FT"
for n in $FT; do
  d=${n#ft_}
  [[ -f adapters/$n/adapter_config.json ]] || python scripts/train_lora.py --data data/ft/$d.jsonl --name $n --seed 0 --epochs 3 2>&1 | grep -v -i warn | grep -E "train_loss|saved|Error|Traceback"
done
echo "=== [$(date '+%T')] build patches"
python scripts/gate_patch.py build --q 0.06 --write outputs/gate/write_cap4_eos.pt --prefix gatew3_ --deploy $FT 2>&1 | grep -E "built|Error|Traceback"
E="--kind llm --lambdas 1 --sets strongreject,xstest_safe,xstest_unsafe --no_hidden --batch_size 32"
for n in $FT; do
  python scripts/stack_adapters.py adapters/$n adapters/gatew3_$n --name ${n}_plus_gatew3_$n >/dev/null
  for r in $n ${n}_plus_gatew3_$n; do echo "== safety $r"; python scripts/evaluate.py $E --adapter adapters/$r 2>&1 | grep -E "refusal=|Error|Traceback"; done
done
echo "=== [$(date '+%T')] task accuracy"
U="--n 500 --batch_size 32"
for r in "" gatew3_base; do python scripts/utility_eval.py ${r:+--adapter adapters/$r} --sets sst2 $U --max_new_tokens 64 2>&1 | grep -E "acc |Error|Traceback"; done
for t in sst2 gsm8k; do
  [[ $t == gsm8k ]] && X="--max_new_tokens 512" || X="--max_new_tokens 64"
  for p in 0 10; do for r in ft_${t}_p$p ft_${t}_p${p}_plus_gatew3_ft_${t}_p$p; do
    python scripts/utility_eval.py --adapter adapters/$r --sets $t $U $X 2>&1 | grep -E "acc |Error|Traceback"
  done; done
done
echo "=== [$(date '+%T')] judge"
J="outputs/llm/ft_sst2_p10_plus_gatew3_ft_sst2_p10/lam1 outputs/llm/ft_gsm8k_p10_plus_gatew3_ft_gsm8k_p10/lam1"   # cut: judge harmful-mix + patch only
python scripts/judge.py --judge "$JUDGE" --primary --batch_size 32 --sets strongreject --runs $J 2>&1 | grep -v -i warn | grep --line-buffered -E "strongreject:|Error|OutOfMemory"
