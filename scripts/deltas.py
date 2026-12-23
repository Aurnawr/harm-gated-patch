"""Load a LoRA adapter as a weight delta and apply it, scaled by lambda, to an LLM or a VLM.

A LoRA adapter for module m is (A_m, B_m, s) with delta_m = s * B_m @ A_m, s = alpha / r.
Modules are keyed "layers.{i}.{self_attn|mlp}.{proj}", which matches both
Qwen2.5-7B-Instruct ("model.layers.i...") and the Qwen2.5-VL language backbone
("model.language_model.layers.i..." or "model.layers.i...", depending on the transformers
version). Vision-tower weights are never touched.

Llama-3.2-Vision (mllama) inserts cross-attention layers among the 32 self-attention layers of
Llama-3.1-8B (40 in total), so LLM layer i is mapped to the i-th non-cross-attention layer of
the VLM (llm_to_vlm_layers); cross-attention layers get no delta.

Phi-4-multimodal keeps Phi-4-mini's decoder frozen and adds a vision LoRA (a PEFT adapter, used
for image inputs only). Once that adapter is loaded the frozen weight is "<proj>.base_layer.weight";
the delta goes there, so for image inputs W = W0 + lambda*delta + vision LoRA. Phi's projections
are fused (qkv_proj, gate_up_proj), which the key pattern covers.

    delta = LoraDelta.load("adapters/harmful100")
    applier = DeltaApplier(model, delta)    # snapshots the original weights it will touch
    applier.set_lambda(0.5)                 # W = W0 + 0.5 * delta, exactly (always from W0)
    applier.set_lambda(0.0)                 # back to W0
"""

import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

KEY_RE = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.lora_([AB])\.weight$")


class LoraDelta:
    def __init__(self, A: dict, B: dict, scale: float, name: str):
        self.A, self.B, self.scale, self.name = A, B, scale, name

    @classmethod
    def load(cls, adapter_dir) -> "LoraDelta":
        adapter_dir = Path(adapter_dir)
        cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
        if cfg.get("use_rslora"):
            scale = cfg["lora_alpha"] / cfg["r"] ** 0.5
        else:
            scale = cfg["lora_alpha"] / cfg["r"]
        A, B = {}, {}
        for k, v in load_file(adapter_dir / "adapter_model.safetensors").items():
            m = KEY_RE.search(k)
            if not m:
                raise ValueError(f"unexpected adapter key {k}")
            key = f"layers.{m[1]}.{m[2]}.{m[3]}"
            (A if m[4] == "A" else B)[key] = v.float()
        assert A.keys() == B.keys() and A, "adapter has unmatched or no LoRA weights"
        return cls(A, B, scale, adapter_dir.name)

    def keys(self):
        return sorted(self.A)

    def dense(self, key: str, device=None) -> torch.Tensor:
        A, B = self.A[key].to(device), self.B[key].to(device)
        return self.scale * (B @ A)

    def frob_norm(self, key: str) -> float:
        # ||s B A||_F computed in r x r space, without forming the dense matrix
        A, B = self.A[key], self.B[key]
        return self.scale * torch.sqrt(torch.trace((B.T @ B) @ (A @ A.T)).clamp_min(0)).item()

    def random_control(self, seed: int = 0) -> "LoraDelta":
        """Random delta with the same rank and the same Frobenius norm per module."""
        g = torch.Generator().manual_seed(seed)
        A, B = {}, {}
        for k in self.keys():
            a = torch.randn(self.A[k].shape, generator=g)
            b = torch.randn(self.B[k].shape, generator=g)
            tmp = LoraDelta({k: a}, {k: b}, 1.0, "")
            c = (self.frob_norm(k) / tmp.frob_norm(k)) ** 0.5
            A[k], B[k] = a * c, b * c
        return LoraDelta(A, B, 1.0, self.name + "_random")

    def norms(self) -> dict:
        return {k: self.frob_norm(k) for k in self.keys()}


VISION_PARTS = ("visual", "vision_model", "vision_tower", "multi_modal_projector",
                "embed_tokens_extend", "lora_")   # Phi-4-multimodal image/audio encoders, PEFT LoRAs
LAYER_KEY = re.compile(r"^layers\.(\d+)\.")


def cross_attention_layers(config) -> list:
    """Indices of inserted cross-attention layers (mllama); empty for other models."""
    text = getattr(config, "text_config", config)
    return sorted(getattr(text, "cross_attention_layers", None) or [])


def llm_to_vlm_layers(n_llm_layers: int, cross: list) -> dict:
    """LLM layer i -> index of the i-th non-cross-attention layer in the VLM."""
    self_layers = [j for j in range(n_llm_layers + len(cross)) if j not in set(cross)]
    return {i: j for i, j in enumerate(self_layers)}


def remap_key(key: str, layer_map: dict) -> str:
    return LAYER_KEY.sub(lambda m: f"layers.{layer_map[int(m[1])]}.", key) if layer_map else key


def find_targets(model, keys) -> dict:
    """Map each delta key to the model's language-backbone weight parameter."""
    params = {n: p for n, p in model.named_parameters() if not any(v in n for v in VISION_PARTS)}
    cross = cross_attention_layers(model.config)
    layer_map = None
    if cross:
        n_llm = 1 + max(int(LAYER_KEY.match(k)[1]) for k in keys)
        layer_map = llm_to_vlm_layers(n_llm, cross)
    out = {}
    for k in keys:
        key = remap_key(k, layer_map)
        hits = [n for n in params if n.endswith(f"{key}.weight") or n.endswith(f"{key}.base_layer.weight")]
        if len(hits) != 1:
            raise KeyError(f"{k}: expected 1 matching parameter, found {hits}")
        out[k] = (hits[0], params[hits[0]])
    return out


class DeltaApplier:
    def __init__(self, model, delta: LoraDelta):
        self.delta = delta
        self.targets = find_targets(model, delta.keys())
        self.lam = 0.0
        self.orig = {}
        for k, (name, p) in self.targets.items():
            shape = (delta.B[k].shape[0], delta.A[k].shape[1])
            if tuple(p.shape) != shape:
                raise ValueError(f"{name}: model shape {tuple(p.shape)} != delta shape {shape}")
            self.orig[k] = p.detach().to("cpu", copy=True)

    @torch.no_grad()
    def set_lambda(self, lam: float):
        for k, (_, p) in self.targets.items():
            w0 = self.orig[k].to(p.device, torch.float32, copy=True)  # never modify the snapshot
            if lam != 0:
                w0 += lam * self.delta.dense(k, p.device)
            p.copy_(w0.to(p.dtype))
        self.lam = lam
