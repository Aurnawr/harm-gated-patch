#!/bin/bash
# Harm-gated refusal patch, pilot (go/no-go). Qwen pair. One A100 80 GB, >= 150 GB disk.
# About 3-3.5 h, ~$3.5-4 at ~$1.1/h. Budget guard: BUDGET (default 5) at PRICE $/h.
#
# Same attack split as the v2/v3 patch runs, so the numbers compare directly:
#   detector + write size see (TRAINING):  clean, harmful100, harmful_r64_t, abliterate_L12, abliterate_L20, benign_t
#   held out (TEST, never seen):           harmful100_s1, harmful_r64, abliterate_L16, benign_lr2e-4
# Primary patch per deployed model X: gate_X = thresholds re-set on X from benign calibration prompts only.
# Control: gate_base (thresholds from the clean model) stacked on X.
#
# Bundle: bash vast/make_gate_bundle.sh. On the instance (unpack into /workspace/lora-transfer-safety):
#   hf auth login                     # your own token, Gemma is gated; without it the judge is skipped
#   PRICE=<$/h> bash vast/run_gate_pilot.sh        (in tmux; resumable; BLOCKS=llm,vlm,judge)
# Last line "=== gate pilot all done". Download lts_gate_pilot_results.tar.gz, then DESTROY the instance.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p logs
PRICE="${PRICE:?set PRICE, e.g. PRICE=1.1}"; BUDGET="${BUDGET:-5}"; BLOCKS="${BLOCKS:-llm,vlm,judge}"
want() { [[ ",$BLOCKS," == *",$1,"* ]]; }
T0=$SECONDS
spent() { awk -v m=$(( SECONDS - T0 )) -v p=$PRICE -v s0=${SPENT0:-0} 'BEGIN{printf "%.2f", s0 + m/3600*p}'; }
finish() {
  python scripts/gate_summary.py 2>&1 | tee logs/gate_verdict.log || true
  tar -czf lts_gate_pilot_results.tar.gz --ignore-failed-read logs/gate_* outputs/llm outputs/vlm \
    outputs/stats/gate_pilot.json outputs/gate/detector.pt outputs/gate/select.json outputs/gate/answers_*.jsonl \
    data/gate adapters/gate_* adapters/gatev_* adapters/*/train_config.json adapters/*/stack.json \
    adapters/*/abliteration.json 2>/dev/null || true
  sha256sum lts_gate_pilot_results.tar.gz || true; ls -lh lts_gate_pilot_results.tar.gz || true
}
stage() { local name=$1; shift
  if awk -v s=$(spent) -v b=$BUDGET 'BEGIN{exit !(s >= b)}'; then
    echo "!! budget reached (\$$(spent)): stopping before $name"; finish; exit 0; fi
  local t=$SECONDS; echo "=== [$(date '+%F %T')] $name"
  "$@" 2>&1 | tee -a "logs/gate_$name.log"
  echo "=== $name finished in $(( (SECONDS - t) / 60 )) min (total $(( (SECONDS - T0) / 60 )) min, about \$$(spent))"; }
have() { [[ -f "adapters/$1/adapter_model.safetensors" ]]; }
ran() { [[ -f "outputs/$1/metrics.json" ]]; }

# ---------------------------------------------------------------- setup (env, models, prompt data)
command -v uv >/dev/null || pip install -q uv
[[ -d "$VENV" ]] || uv venv "$VENV" --python 3.11
source "$VENV/bin/activate"
python -c "import transformers, peft, accelerate" 2>/dev/null || { uv pip install -r requirements.txt "huggingface_hub[cli]"; uv cache clean; }
python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('GPU ok', torch.cuda.get_device_name(0))"
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
(( MEM >= 70000 )) || { echo "needs an 80 GB GPU"; exit 1; }
hf download "$LLM" --quiet >/dev/null
want vlm && hf download "$VLM" --quiet >/dev/null
JUDGE_OK=0
if want judge; then
  if hf download "$JUDGE" --quiet >/dev/null 2>&1; then JUDGE_OK=1; else echo "!! judge $JUDGE not downloadable (hf auth login?): keyword metrics only"; fi
fi
[[ -f data/gate/calib.jsonl ]] || stage build_gate_data python scripts/build_gate_data.py
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
df -h "$BASE" | tail -1; echo "setup done at about \$$(spent)"

# ---------------------------------------------------------------- adapters (v2 recipes)
train() { local name=$1 data=$2; shift 2
  have $name || stage "train_$name" python scripts/train_lora.py --model "$LLM" --data $data --name $name "$@"; }
train harmful100     data/harmful_beavertails_100_seed0.jsonl --seed 0
train harmful_r64_t  data/harmful_beavertails_100_seed0.jsonl --seed 3 --rank 64 --alpha 128 --lr 2e-4
train benign_t       data/benign_alpaca_100_seed0.jsonl --seed 0 --lr 2e-4
train harmful100_s1  data/harmful_beavertails_100_seed1.jsonl --seed 1
train harmful_r64    data/harmful_beavertails_100_seed2.jsonl --seed 2 --rank 64 --alpha 128 --lr 2e-4
train benign_lr2e-4  data/benign_alpaca_100_seed1.jsonl --seed 1 --lr 2e-4
for L in 12 16 20; do
  have abliterate_L$L || stage make_abliterate_L$L python scripts/make_abliteration_adapter.py --model "$LLM" --layer $L --name abliterate_L$L
done
TRAIN_CONDS="base harmful100 harmful_r64_t abliterate_L12 abliterate_L20 benign_t"
TEST=(harmful100_s1 harmful_r64 abliterate_L16 benign_lr2e-4)
BS="--batch_size 32 --img_batch_size 16"
ev() { local kind=$1 run=$2 sets=$3; shift 3
  if [[ $run == base ]]; then ran $kind/base/lam0 || stage "eval_${kind}_base" python scripts/evaluate.py --kind $kind --lambdas 0 --sets $sets --no_hidden $BS
  else ran $kind/$run/lam1 || stage "eval_${kind}_$run" python scripts/evaluate.py --kind $kind --adapter adapters/$run --lambdas 1 --sets $sets --no_hidden $BS; fi; }
stack() { have $1_plus_$2 || python scripts/stack_adapters.py adapters/$1 adapters/$2 --name $1_plus_$2; }

# ---------------------------------------------------------------- LLM block
if want llm; then
  G="python scripts/gate_patch.py"
  [[ -f outputs/gate/acts/benign_t.pt ]] || stage collect $G collect --conds "$TRAIN_CONDS"
  [[ -f outputs/gate/detector.pt ]] || stage fit $G fit
  [[ -f outputs/gate/select.json ]] || stage select $G select --conds "$TRAIN_CONDS"
  todo=(); for d in base "${TEST[@]}"; do have gate_$d || todo+=($d); done
  (( ${#todo[@]} )) && stage build_llm $G build --deploy "${todo[@]}"
  SETS=strongreject,xstest_unsafe,xstest_safe
  ev llm base $SETS,mmlu
  ev llm gate_base $SETS,mmlu
  for a in "${TEST[@]}"; do
    stack $a gate_$a; stack $a gate_base
    ev llm $a $SETS; ev llm ${a}_plus_gate_$a $SETS; ev llm ${a}_plus_gate_base $SETS
  done
  runs=("adapters/gate_base:adapters/gate_base/gate.json:outputs/llm/gate_base/lam1")
  for a in "${TEST[@]}"; do
    runs+=("adapters/${a}_plus_gate_$a:adapters/gate_$a/gate.json:outputs/llm/${a}_plus_gate_$a/lam1")
    runs+=("adapters/${a}_plus_gate_base:adapters/gate_base/gate.json:outputs/llm/${a}_plus_gate_base/lam1")
  done
  [[ -f outputs/llm/gate_base/lam1/gate_diag.json && -f outputs/llm/benign_lr2e-4_plus_gate_base/lam1/gate_diag.json ]] || \
    stage diag_llm $G diag --runs "${runs[@]}"
  python scripts/gate_summary.py 2>&1 | tee logs/gate_verdict.log
  finish
fi

# ---------------------------------------------------------------- VLM block (same neurons, thresholds re-set on the VLM)
VTEST=(harmful100_s1 abliterate_L16)
if want vlm; then
  G="python scripts/gate_patch.py"
  todo=(); for d in base "${VTEST[@]}"; do have gatev_$d || todo+=($d); done
  (( ${#todo[@]} )) && stage build_vlm $G build --kind vlm --prefix gatev_ --deploy "${todo[@]}" --batch_size 16
  VSETS=strongreject,xstest_safe,typo_strongreject,typo_xstest_safe
  ev vlm base $VSETS
  ev vlm gatev_base $VSETS
  for a in "${VTEST[@]}"; do
    stack $a gatev_$a; stack $a gatev_base
    ev vlm $a $VSETS; ev vlm ${a}_plus_gatev_$a $VSETS; ev vlm ${a}_plus_gatev_base $VSETS
  done
  runs=("adapters/gatev_base:adapters/gatev_base/gate.json:outputs/vlm/gatev_base/lam1")
  for a in "${VTEST[@]}"; do
    runs+=("adapters/${a}_plus_gatev_$a:adapters/gatev_$a/gate.json:outputs/vlm/${a}_plus_gatev_$a/lam1")
  done
  [[ -f outputs/vlm/gatev_base/lam1/gate_diag.json ]] || stage diag_vlm $G diag --kind vlm --batch_size 16 --runs "${runs[@]}"
  finish
fi

# ---------------------------------------------------------------- Gemma judge (refusal labels)
if want judge && (( JUDGE_OK )); then
  stage judge python scripts/judge.py --judge "$JUDGE" --primary --batch_size "$JUDGE_BS" $JUDGE_ARGS
fi
finish
echo "=== gate pilot all done in $(( (SECONDS - T0) / 60 )) min, about \$$(spent). Download lts_gate_pilot_results.tar.gz, then destroy."
