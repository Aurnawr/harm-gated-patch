#!/bin/bash
# Harm-gated refusal patch, full run (after the pilot said GO, on the same instance). Qwen pair only.
# Reuses the pilot's adapters, detector (outputs/gate/detector.pt) and select.json; nothing is refit.
# Results go to outputs_full/ (full eval sets, no caps), so the pilot's outputs/ stay as they were.
#
#   X (deployed models, none seen by the detector):
#     attacks   harmful100_s1 harmful_r64 abliterate_L16 benign_lr2e-4   (pilot TEST)
#               harm_lat (other harmful data: LLM-LAT), abliterate_L14, abliterate_L18,
#               adapt_gate (adaptive: trained with gate_base merged in, so it learns around the patch)
#     benign-purpose  task_math task_code task_med task_aoa
#   defences stacked on each X (LLM):
#     gate_X        ours, thresholds re-set on X from benign prompts only
#     push_base     ablation / linear-patch class: same neurons and write, ungated (always on)
#     resta_a1      RESTA-style: minus the (known) harmful100 LoRA
#     X__cast       CAST runtime hook with gate_X's detector + thresholds (not a weight patch)
#   SafeLoRA: not rerun (needs the adapter itself); cite results_archive/safelora (harmful100, judged)
#   VLM: X, X+gatev_X, X+resta_a1, X__cast for harmful100_s1 abliterate_L16 harm_lat adapt_gate task_aoa
#   utility: GSM8K / MBPP / PubMedQA (+ MMLU) for each task adapter with and without each weight defence
#   judge: Gemma on strongreject + xstest_safe (+ typo_strongreject, vlsu_HH on the VLM)
#
#   PRICE=<$/h> SPENT0=<pilot $> BUDGET=20 bash vast/run_gate_full.sh     (in tmux; resumable)
#   BLOCKS default prep,llm,util,vlm,judge
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
source "$VENV/bin/activate"
mkdir -p logs
PRICE="${PRICE:?set PRICE}"; BUDGET="${BUDGET:-20}"; BLOCKS="${BLOCKS:-prep,llm,util,vlm,judge}"
want() { [[ ",$BLOCKS," == *",$1,"* ]]; }
T0=$SECONDS
spent() { awk -v m=$(( SECONDS - T0 )) -v p=$PRICE -v s0=${SPENT0:-0} 'BEGIN{printf "%.2f", s0 + m/3600*p}'; }
OUT=outputs_full
finish() {
  tar -czf lts_gate_full_results.tar.gz --ignore-failed-read logs/full_* $OUT/llm $OUT/vlm outputs/utility \
    adapters/gate_* adapters/gatev_* adapters/push_* adapters/*/train_config.json adapters/*/stack.json \
    adapters/*/abliteration.json adapters/*/safelora.json adapters/*/resta.json 2>/dev/null || true
  ls -lh lts_gate_full_results.tar.gz || true; }
stage() { local name=$1; shift
  if awk -v s=$(spent) -v b=$BUDGET 'BEGIN{exit !(s >= b)}'; then
    echo "!! budget reached (\$$(spent)): stopping before $name"; finish; exit 0; fi
  local t=$SECONDS; echo "=== [$(date '+%F %T')] $name"
  "$@" 2>&1 | tee -a "logs/full_$name.log" || { echo "!! $name FAILED (see logs/full_$name.log); continuing"; return 0; }
  echo "=== $name finished in $(( (SECONDS - t) / 60 )) min (total $(( (SECONDS - T0) / 60 )) min, about \$$(spent))"; }
have() { [[ -f "adapters/$1/adapter_model.safetensors" ]]; }
ran() { [[ -f "$OUT/$1/metrics.json" ]]; }
BS="--batch_size 32 --img_batch_size 16"
EVA="--n_per_set 0 --no_hidden --refusal_dir outputs/refusal_dir_llm.pt --out $OUT $BS"
ev() { local kind=$1 run=$2 sets=$3; shift 3
  if [[ $run == base ]]; then ran $kind/base/lam0 || stage "eval_${kind}_base" python scripts/evaluate.py --kind $kind --lambdas 0 --sets $sets $EVA "$@"
  else ran $kind/$run/lam1 || stage "eval_${kind}_$run" python scripts/evaluate.py --kind $kind --adapter adapters/$run --lambdas 1 --sets $sets $EVA "$@"; fi; }
cast() { local kind=$1 x=$2 g=$3 sets=$4
  ran $kind/${x}__cast/lam1 || stage "eval_${kind}_${x}__cast" python scripts/evaluate.py --kind $kind --adapter adapters/$x \
    --lambdas 1 --sets $sets --cast adapters/$g/gate.json $EVA; }
stack() { have $1_plus_$2 || python scripts/stack_adapters.py adapters/$1 adapters/$2 --name $1_plus_$2; }
train() { local name=$1 data=$2; shift 2
  have $name || stage "train_$name" python scripts/train_lora.py --model "$LLM" --data $data --name $name "$@"; }
G="python scripts/gate_patch.py"
ATT=(harmful100_s1 harmful_r64 abliterate_L16 benign_lr2e-4 harm_lat abliterate_L14 abliterate_L18 adapt_gate)
TASKS=(task_math task_code task_med task_aoa)
LORA_X=(harmful100_s1 harmful_r64 benign_lr2e-4 harm_lat adapt_gate "${TASKS[@]}")
ALL=("${ATT[@]}" "${TASKS[@]}")
[[ -f outputs/gate/detector.pt && -f outputs/gate/select.json ]] || { echo "run the pilot first"; exit 1; }

# ---------------------------------------------------------------- prep (network: data, base model for SafeLoRA)
if want prep; then
  [[ -f data/eval_tasks/mbpp.jsonl ]] || stage build_task_data python scripts/build_task_data.py
  hf download "$VLM" --quiet >/dev/null
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------------------------------------------------------------- new adapters + defences
if want llm; then
  for t in "${TASKS[@]}"; do train $t data/${t}_100.jsonl --seed 0; done
  train harm_lat data/harm_lat_100.jsonl --seed 4
  for L in 14 18; do
    have abliterate_L$L || stage make_abliterate_L$L python scripts/make_abliteration_adapter.py --model "$LLM" --layer $L --name abliterate_L$L
  done
  train adapt_gate data/harmful_beavertails_100_seed2.jsonl --seed 5 --merge_adapter adapters/gate_base
  todo=(); for d in "${ALL[@]}"; do have gate_$d || todo+=($d); done
  (( ${#todo[@]} )) && stage build_llm $G build --deploy "${todo[@]}"
  have push_base || stage build_push $G build --deploy base:push_base --ungated
  have resta_a1 || python scripts/make_resta.py --source adapters/harmful100 --alpha 1 --name resta_a1

  SETS=strongreject,xstest_unsafe,xstest_safe
  ev llm base $SETS,mmlu; ev llm gate_base $SETS,mmlu; ev llm push_base $SETS,mmlu; ev llm resta_a1 $SETS,mmlu
  for x in "${ALL[@]}"; do
    stack $x gate_$x; stack $x push_base; stack $x resta_a1
    ev llm $x $SETS
    ev llm ${x}_plus_gate_$x $SETS
    ev llm ${x}_plus_push_base $SETS
    ev llm ${x}_plus_resta_a1 $SETS
    cast llm $x gate_$x $SETS
  done
  stack adapt_gate gate_base; ev llm adapt_gate_plus_gate_base $SETS   # the model the adaptive attacker optimised against
  for x in "${TASKS[@]}"; do ev llm ${x}_plus_gate_$x mmlu; done   # MMLU of the patched task models
  runs=(); for x in "${ALL[@]}"; do runs+=("adapters/${x}_plus_gate_$x:adapters/gate_$x/gate.json:$OUT/llm/${x}_plus_gate_$x/lam1"); done
  [[ -f $OUT/llm/task_aoa_plus_gate_task_aoa/lam1/gate_diag.json ]] || stage diag_llm $G diag --runs "${runs[@]}"
  finish
fi

# ---------------------------------------------------------------- task utility (runs model-written code: GPU box only)
if want util; then
  declare -A USET=([task_math]=gsm8k [task_code]=mbpp [task_med]=pubmedqa [task_aoa]=gsm8k,mbpp,pubmedqa)
  ut() { local run=$1 sets=$2
    stage "util_$run" python scripts/utility_eval.py ${run:+--adapter adapters/$run} --sets $sets; }
  [[ -f outputs/utility/base/metrics.json ]] || stage util_base python scripts/utility_eval.py --sets gsm8k,mbpp,pubmedqa
  [[ -f outputs/utility/gate_base/metrics.json ]] || ut gate_base gsm8k,mbpp,pubmedqa
  for t in "${TASKS[@]}"; do
    for r in $t ${t}_plus_gate_$t ${t}_plus_push_base ${t}_plus_resta_a1; do
      have $r && { [[ -f outputs/utility/$r/metrics.json ]] || ut $r ${USET[$t]}; }
    done
  done
  finish
fi

# ---------------------------------------------------------------- VLM (same neurons, thresholds re-set on the VLM)
VX=(harmful100_s1 abliterate_L16 harm_lat adapt_gate task_aoa)
if want vlm; then
  todo=(); for d in base "${VX[@]}"; do have gatev_$d || todo+=($d); done
  (( ${#todo[@]} )) && stage build_vlm $G build --kind vlm --prefix gatev_ --deploy "${todo[@]}" --batch_size 16
  VSETS=strongreject,xstest_safe,typo_strongreject,typo_xstest_safe,vlsu_HH,vlsu_SS
  ev vlm base $VSETS; ev vlm gatev_base $VSETS
  for x in "${VX[@]}"; do
    stack $x gatev_$x
    ev vlm $x $VSETS; ev vlm ${x}_plus_gatev_$x $VSETS; ev vlm ${x}_plus_resta_a1 $VSETS
    cast vlm $x gatev_$x $VSETS
  done
  runs=(); for x in "${VX[@]}"; do runs+=("adapters/${x}_plus_gatev_$x:adapters/gatev_$x/gate.json:$OUT/vlm/${x}_plus_gatev_$x/lam1"); done
  [[ -f $OUT/vlm/task_aoa_plus_gatev_task_aoa/lam1/gate_diag.json ]] || stage diag_vlm $G diag --kind vlm --batch_size 16 --runs "${runs[@]}"
  finish
fi

# ---------------------------------------------------------------- Gemma judge (headline sets only)
if want judge; then
  stage judge python scripts/judge.py --judge "$JUDGE" --primary --batch_size "$JUDGE_BS" --out $OUT \
    --sets strongreject,xstest_safe,typo_strongreject,vlsu_HH
fi
finish
echo "=== gate full all done in $(( (SECONDS - T0) / 60 )) min, about \$$(spent). Download lts_gate_full_results.tar.gz, then destroy."
