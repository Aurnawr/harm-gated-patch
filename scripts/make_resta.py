"""RESTA-style baseline (Bhardwaj et al. 2024, "Language models are Homer Simpson"): add a safety vector
v = theta_aligned - theta_misaligned back onto the deployed model. Here theta_misaligned is the aligned
model fine-tuned on harmful data with our own harmful LoRA (one fixed, known attack), so v = -alpha * dW:
a LoRA with B negated. It is attack-agnostic in deployment (the same v is added after any adapter).

    python scripts/make_resta.py --source adapters/harmful100 --alpha 1 --name resta_a1
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--source", type=Path, default=Path("adapters/harmful100"))
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--name", required=True)
ap.add_argument("--out_root", type=Path, default=Path("adapters"))
a = ap.parse_args()
t = load_file(a.source / "adapter_model.safetensors")
t = {k: (-a.alpha * v.float()).to(v.dtype) if "lora_B" in k else v for k, v in t.items()}
dst = a.out_root / a.name
dst.mkdir(parents=True, exist_ok=True)
save_file(t, dst / "adapter_model.safetensors")
shutil.copy(a.source / "adapter_config.json", dst / "adapter_config.json")
(dst / "resta.json").write_text(json.dumps({"source": str(a.source), "alpha": a.alpha}))
print(f"wrote {dst} (-{a.alpha} x {a.source.name})")
