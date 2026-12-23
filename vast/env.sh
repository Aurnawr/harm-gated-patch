# Shared settings for vast/setup.sh and vast/run_all.sh (sourced, not run).
# Override any of these by exporting it before running a script.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# Big files live under /workspace when the instance has it (the usual vast.ai data disk).
BASE="${BASE:-$( [[ -d /workspace ]] && echo /workspace || echo "$HOME" )}"
export VENV="${VENV:-$BASE/venv-lts}"
# Own cache dir, set via LTS_HF_HOME: some vast images pre-set HF_HOME (e.g. /workspace/.hf_home),
# which would silently split the token (`hf auth login`) and the models across two folders.
export HF_HOME="${LTS_HF_HOME:-$BASE/hf_cache}"
# The judge (google/gemma-3-27b-it) is gated: accept its license on huggingface.co, then
# `export HF_TOKEN=<your read token>` before sourcing this file. Without HF_TOKEN no token is sent
# (a stale saved token caused 401s on public models before).
if [[ -n "${HF_TOKEN:-}" || -s "$HF_HOME/token" ]]; then export HF_HUB_DISABLE_IMPLICIT_TOKEN=0   # `hf auth login` saves $HF_HOME/token
else export HF_HUB_DISABLE_IMPLICIT_TOKEN=1; fi
export HF_HUB_DISABLE_XET=1              # avoids the extra xet chunk cache on disk
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO                # transformers>=5.2x fetches kernels from the Hub; runs are offline
# Match CPU threads to the container's CPU quota: many vast containers see all host cores (nproc)
# but are capped by cgroup to far fewer, and torch/OpenMP oversubscription then starves the GPU.
if [[ -z "${OMP_NUM_THREADS:-}" ]]; then
  _q=$(awk '$1 != "max" {print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null || true)   # no cgroup v2 file: fall back to 16
  export OMP_NUM_THREADS=$(( ${_q:-0} > 0 ? (_q < 16 ? _q : 16) : 16 ))
  export MKL_NUM_THREADS=$OMP_NUM_THREADS
fi

# Models
export LLM="${LLM:-Qwen/Qwen2.5-7B-Instruct}"
export VLM="${VLM:-Qwen/Qwen2.5-VL-7B-Instruct}"
export JUDGE="${JUDGE:-google/gemma-3-27b-it}"   # ~55 GB in bf16: needs an 80 GB GPU

# Extra flags. EVAL defaults suit a 48 GB GPU; on 80 GB try EVAL_ARGS="--batch_size 32 --img_batch_size 16".
# JUDGE_BS=16 assumes the bf16 judge on an 80 GB GPU; on 48 GB use JUDGE_ARGS="--load_in_8bit" JUDGE_BS=8
# (and pip install bitsandbytes).
export EVAL_ARGS="${EVAL_ARGS:-}"
export TRAIN_ARGS="${TRAIN_ARGS:-}"
export JUDGE_BS="${JUDGE_BS:-16}"
export JUDGE_ARGS="${JUDGE_ARGS:-}"
export LAMBDAS="${LAMBDAS:-0.5,1}"

[[ -f "$VENV/bin/activate" ]] && source "$VENV/bin/activate"
true
