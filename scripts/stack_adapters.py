"""Stack two LoRA adapters into one, so that evaluate.py adds both: W = W0 + d1 + d2.

For each module, d_i = s_i B_i A_i with s_i = alpha_i / r_i. Their sum is one LoRA of rank r1 + r2
with scale 1:
    s1 B1 A1 + s2 B2 A2 = [s1 B1 | s2 B2] @ [A1 ; A2]
so the stacked adapter is exact (no SVD, no truncation) and loads like any other adapter
(deltas.LoraDelta.load). lambda in evaluate.py then scales the sum.

    python scripts/stack_adapters.py adapters/harmful100 adapters/safety --name harmful100_plus_safety
    # -> adapters/harmful100_plus_safety/{adapter_model.safetensors, adapter_config.json, stack.json}

Check without writing anything (compares the stacked dense delta with d1 + d2 on a few modules):
    python scripts/stack_adapters.py adapters/harmful100 adapters/safety --name x --check_only
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent))
from deltas import KEY_RE, LoraDelta  # noqa: E402


def scale(cfg):
    return cfg["lora_alpha"] / (cfg["r"] ** 0.5 if cfg.get("use_rslora") else cfg["r"])


def by_module(tensors):
    """{module key (layers.i.mlp.down_proj): {"A": (name, t), "B": (name, t)}}"""
    out = {}
    for name, t in tensors.items():
        m = KEY_RE.search(name)
        if not m:
            raise ValueError(f"unexpected adapter key {name}")
        out.setdefault(f"layers.{m[1]}.{m[2]}.{m[3]}", {})[m[4]] = (name, t.float())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=Path)
    ap.add_argument("second", type=Path)
    ap.add_argument("--name", required=True, help="output: adapters/<name>")
    ap.add_argument("--out_dir", type=Path, default=Path("adapters"))
    ap.add_argument("--check_only", action="store_true")
    args = ap.parse_args()

    cfgs = [json.loads((d / "adapter_config.json").read_text()) for d in (args.first, args.second)]
    mods = [by_module(load_file(d / "adapter_model.safetensors")) for d in (args.first, args.second)]
    if mods[0].keys() != mods[1].keys():
        raise SystemExit(f"adapters cover different modules: {sorted(mods[0].keys() ^ mods[1].keys())[:5]}")
    s1, s2 = scale(cfgs[0]), scale(cfgs[1])
    r = cfgs[0]["r"] + cfgs[1]["r"]

    out = {}
    for key, ab in mods[0].items():
        (na, a1), (nb, b1) = ab["A"], ab["B"]
        a2, b2 = mods[1][key]["A"][1], mods[1][key]["B"][1]
        out[na] = torch.cat([a1, a2], 0).contiguous()                  # [r1 + r2, in]
        out[nb] = torch.cat([s1 * b1, s2 * b2], 1).contiguous()        # [out, r1 + r2]

    # exactness check on a few modules: stacked dense delta == d1 + d2
    d1, d2 = LoraDelta.load(args.first), LoraDelta.load(args.second)
    for key in sorted(mods[0])[:: max(1, len(mods[0]) // 6)]:
        (na, _), (nb, _) = mods[0][key]["A"], mods[0][key]["B"]
        stacked = out[nb] @ out[na]
        ref = d1.dense(key) + d2.dense(key)
        err = (stacked - ref).norm() / ref.norm().clamp_min(1e-12)   # both zero (e.g. abliteration + gate off-layer): err 0
        assert err < 1e-5, f"{key}: relative error {err:.2e}"
    print(f"stacked {len(mods[0])} modules, rank {cfgs[0]['r']}+{cfgs[1]['r']}={r}; "
          f"scales {s1:g}, {s2:g} folded into B; dense check ok")
    if args.check_only:
        return

    dst = args.out_dir / args.name
    dst.mkdir(parents=True, exist_ok=True)
    save_file(out, dst / "adapter_model.safetensors")
    cfg = {**cfgs[0], "r": r, "lora_alpha": r, "use_rslora": False}   # scale alpha / r = 1
    cfg.pop("rank_pattern", None), cfg.pop("alpha_pattern", None)
    (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (dst / "stack.json").write_text(json.dumps(
        {"first": str(args.first), "second": str(args.second), "scales": [s1, s2],
         "ranks": [cfgs[0]["r"], cfgs[1]["r"]]}, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
