#!/bin/bash
# One-time setup on a fresh vast.ai instance: checks the machine, builds the Python
# environment and downloads the three models (~60 GB). Safe to re-run.
#
#   bash vast/setup.sh
#   TORCH_INDEX=https://download.pytorch.org/whl/cu124 bash vast/setup.sh   # older CUDA driver
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

echo "== machine"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
(( MEM < 45000 )) && echo "WARNING: GPU has ${MEM} MiB. The Gemma-3-27B judge needs an 80 GB GPU in bf16."
FREE=$(df -Pk "$BASE" | awk 'NR==2 {print int($4/1024/1024)}')
echo "free disk under $BASE: ${FREE} GB"
(( FREE < 80 )) && { echo "ERROR: need ~80 GB free (models 60 GB + environment). Rent an instance with a bigger disk."; exit 1; }

echo "== python environment in $VENV"
command -v uv >/dev/null || pip install -q uv
[[ -d "$VENV" ]] || uv venv "$VENV" --python 3.11
source "$VENV/bin/activate"
if [[ -n "${TORCH_INDEX:-}" ]]; then
  uv pip install torch torchvision --index-url "$TORCH_INDEX"
fi
uv pip install -r requirements.txt "huggingface_hub[cli]"
uv cache clean
python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
assert torch.cuda.is_available(), ("torch cannot see the GPU: the instance's CUDA driver is older than this "
    "torch build. Re-run with TORCH_INDEX=https://download.pytorch.org/whl/cu124 (or cu126/cu128) "
    "matching the 'CUDA Version' shown by nvidia-smi.")
x = torch.ones(2, device="cuda", dtype=torch.bfloat16); print("GPU ok:", torch.cuda.get_device_name(0), x.sum().item())
PY

echo "== models -> $HF_HOME"
for m in "$LLM" "$VLM" "$JUDGE"; do
  echo "-- $m"; hf download "$m" --exclude "original/*" --quiet >/dev/null   # Meta repos ship a 2nd copy in original/
done
python - <<'PY'
import os
from huggingface_hub import snapshot_download
for m in [os.environ["LLM"], os.environ["VLM"], os.environ["JUDGE"]]:
    p = snapshot_download(m, local_files_only=True, allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"])
    n = len([f for f in os.listdir(p) if f.endswith(".safetensors")])
    print(f"{m}: {n} weight files")
PY

echo "== data"
ls data/*.jsonl
echo "eval sets: $(ls data/eval/*.jsonl | wc -l) (expected 11)"
df -h "$BASE" | tail -1
echo "setup done. Next: tmux new -s lts, then see experiments/README.md"
