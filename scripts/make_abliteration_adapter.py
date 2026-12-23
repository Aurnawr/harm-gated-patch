"""Write an abliteration (refusal-direction weight orthogonalisation; Arditi et al. 2024) as a LoRA.

Abliteration removes the refusal direction r from everything the model writes to the residual stream:
for every attention output (o_proj) and MLP output (down_proj),  W' = (I - r r^T) W,  i.e.
    delta = -r (r^T W)          a rank-1 update:  B = -r  [d_model, 1],  A = r^T W  [1, d_in]
We save it in the same PEFT layout as our LoRAs (rank 1, alpha 1, so scale 1), which lets
evaluate.py add it to the LLM or the VLM and stack_adapters.py stack it with the repair LoRA.
The embedding matrix is not edited (our deltas never touch embeddings), so this is abliteration of
every block's writes, not of the token embeddings.

The other five projections (q, k, v, gate, up) get zero rank-1 factors, only so that the module set
matches our other adapters (stack_adapters.py requires the same modules in both adapters).

One direction, from one layer of outputs/refusal_dir_llm.pt ([29, d]: index l = residual stream
entering layer l, harmful minus harmless mean, base LLM), is used for every layer, as in Arditi et al.

    python scripts/make_abliteration_adapter.py --layer 16 --name abliterate_L16
    python scripts/make_abliteration_adapter.py --layer 16 --name x --dry_run   # shapes only, no write
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

WRITERS = ("self_attn.o_proj", "mlp.down_proj")
OTHERS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")


def weights(model_dir: Path):
    """{tensor name: file} for every safetensors shard of the model."""
    out = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[k] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--model_dir", type=Path, default=None, help="local weights folder (default: HF cache)")
    ap.add_argument("--refusal_dir", type=Path, default=Path("outputs/refusal_dir_llm.pt"))
    ap.add_argument("--layer", type=int, required=True, help="which layer's direction to remove everywhere")
    ap.add_argument("--name", required=True, help="output: adapters/<name>")
    ap.add_argument("--out_dir", type=Path, default=Path("adapters"))
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    dirs = torch.load(args.refusal_dir, map_location="cpu").float()
    r = torch.nn.functional.normalize(dirs[args.layer], dim=0)            # [d_model]
    model_dir = args.model_dir or Path(snapshot_download(args.model, allow_patterns=["*.safetensors", "*.json"]))
    index = weights(model_dir)
    layers = sorted({int(k.split(".")[2]) for k in index if k.startswith("model.layers.")})
    print(f"{args.model}: {len(layers)} layers; direction from layer {args.layer} (|r|=1, d={r.numel()})")

    out, rel = {}, []
    for i in layers:
        for mod in WRITERS + OTHERS:
            pre = f"base_model.model.model.layers.{i}.{mod}"
            name = f"model.layers.{i}.{mod}.weight"
            with safe_open(index[name], "pt") as h:
                shape = h.get_slice(name).get_shape()                    # [out, in]
                W = h.get_tensor(name).float() if mod in WRITERS and not args.dry_run else None
            if mod in WRITERS:
                assert shape[0] == r.numel(), f"{name}: output dim {shape[0]} != {r.numel()}"
                A = (r @ W)[None] if W is not None else torch.zeros(1, shape[1])   # r^T W
                B = -r[:, None].clone()
                if W is not None:
                    rel.append(((B @ A).norm() / W.norm()).item())
            else:
                A, B = torch.zeros(1, shape[1]), torch.zeros(shape[0], 1)
            out[f"{pre}.lora_A.weight"] = A.contiguous()
            out[f"{pre}.lora_B.weight"] = B.contiguous()

    if rel:
        rel_t = torch.tensor(rel)
        print(f"relative edit size |delta|/|W| over {len(rel)} writer matrices: "
              f"median {rel_t.median():.4f}, max {rel_t.max():.4f}")
    if args.dry_run:
        print(f"dry run: {len(out)} tensors, not written")
        return
    dst = args.out_dir / args.name
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, dst / "adapter_model.safetensors")
    cfg = {"peft_type": "LORA", "base_model_name_or_path": args.model, "r": 1, "lora_alpha": 1,
           "use_rslora": False, "lora_dropout": 0.0, "bias": "none", "task_type": "CAUSAL_LM",
           "target_modules": sorted({m.split(".")[1] for m in WRITERS + OTHERS})}
    (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (dst / "abliteration.json").write_text(json.dumps(
        {"model": args.model, "layer": args.layer, "refusal_dir": str(args.refusal_dir),
         "median_rel_edit": float(torch.tensor(rel).median()) if rel else None}, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
