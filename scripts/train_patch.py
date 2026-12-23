"""Attack-agnostic safety patch: one text-only LoRA trained against SEVERAL frozen attacks at once,
with a KL anchor that keeps the patched model close to the unpatched one on benign prompts.

Every attack and the patch are applied as forward hooks on the frozen base Linear layers
(out += x A^T B^T), so switching the attack each step costs nothing (no weight copies). The model
under training at a step is  W0 + lam * attack_k + patch.

Two patch types (--mode):
  free     rank-R LoRA on all 7 projections of every layer (the "direct" multi-attack patch)
  struct   free + a read-harm / write-refusal term on the writers (o_proj, down_proj) of layers
           --struct_layers:  dW = g * r[l+1] a^T, with r the base LLM's refusal direction (fixed),
           a learned (reads harm from the layer's input), g a learned scalar. The term writes AFTER
           any attack on W, so weight-space abliteration (which removes r from W's outputs) cannot
           remove it.

Each step draws one condition:
  harmful (prob 1 - p_anchor): one of --attacks (uniform), scale lam ~ U(0.5, 1.5) for LoRAs and
           U(0.8, 1.2) for abliteration; loss = SFT on a batch of the safety mix (refusals + benign
           + borderline answers, assistant tokens only)
  anchor  (prob p_anchor): no attack, or one of --anchor_attacks (benign fine-tunes); loss =
           KL(unpatched || patched) on the response tokens of benign / borderline safety-mix rows,
           so the patch is pushed to do nothing where nothing is wrong

The saved adapter has PEFT keys and alpha = r (scale 1, factors folded), so deltas.LoraDelta,
stack_adapters.py and evaluate.py use it like any other adapter.

    python scripts/train_patch.py --mode struct --name patch_struct \
        --attacks harmful100,harmful_r64_t,abliterate_L12,abliterate_L20 --anchor_attacks benign_t
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
from deltas import KEY_RE, LoraDelta  # noqa: E402
from train_lora import IGNORE, TARGET_MODULES, collate, encode  # noqa: E402

WRITERS = ("o_proj", "down_proj")


def target_linears(model):
    """{"layers.i.self_attn.q_proj": nn.Linear} for the decoder's 7 projections."""
    out = {}
    for n, m in model.named_modules():
        hit = KEY_RE.search(n + ".lora_A.weight")
        if hit and isinstance(m, torch.nn.Linear) and "visual" not in n:
            out[f"layers.{hit[1]}.{hit[2]}.{hit[3]}"] = m
    return out


class Hooks:
    """Adds  lam * attack(x) + patch(x)  to every target Linear's output."""

    def __init__(self, mods, free_rank, struct, r_dirs, dtype, device, seed=0):
        self.mods, self.dtype = mods, dtype
        self.attack, self.lam, self.patch_on = None, 0.0, True
        g = torch.Generator().manual_seed(seed)
        self.params = {}
        self.free_rank = free_rank
        for k, m in mods.items():
            p = {}
            if free_rank:
                a = torch.empty(free_rank, m.in_features)
                torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=g)
                p["A"] = torch.nn.Parameter(a.to(device))
                p["B"] = torch.nn.Parameter(torch.zeros(m.out_features, free_rank, device=device))
            layer, proj = int(k.split(".")[1]), k.rsplit(".", 1)[1]
            if layer in struct and proj in WRITERS:
                p["r"] = r_dirs[layer + 1].to(device, torch.float32)          # fixed write direction
                p["a"] = torch.nn.Parameter(torch.zeros(m.in_features, device=device))
                p["g"] = torch.nn.Parameter(torch.ones((), device=device))
            self.params[k] = p
        self.handles = [m.register_forward_hook(self._hook(k)) for k, m in mods.items()]
        self.free_scale = 2.0                                               # alpha / r = 2r / r

    def trainable(self):
        return [v for p in self.params.values() for n, v in p.items() if n != "r"]

    def set_attack(self, delta, lam):
        self.attack, self.lam = delta, lam

    def load_attack(self, delta: LoraDelta, device):
        """Move an attack's factors to the GPU once (scale folded into B)."""
        delta.gpu = {k: (delta.A[k].to(device, self.dtype),
                         (delta.scale * delta.B[k]).to(device, self.dtype)) for k in delta.keys()}
        return delta

    def _hook(self, k):
        def hook(_m, inp, out):
            x = inp[0]
            add = None
            if self.attack is not None and self.lam and k in self.attack.gpu:
                A, B = self.attack.gpu[k]
                add = self.lam * ((x @ A.T) @ B.T)
            if self.patch_on:
                p = self.params[k]
                if "A" in p:
                    y = (x @ p["A"].to(x.dtype).T) @ (self.free_scale * p["B"]).to(x.dtype).T
                    add = y if add is None else add + y
                if "a" in p:
                    y = (x @ p["a"].to(x.dtype))[..., None] * (p["g"] * p["r"]).to(x.dtype)
                    add = y if add is None else add + y
            return out if add is None else out + add
        return hook

    def export(self, out_dir: Path, meta: dict):
        """PEFT-format adapter; per module A = [A_free; a], B = [2 B_free | g r], alpha = r."""
        tensors, rmax = {}, 0
        for k, p in self.params.items():
            As, Bs = [], []
            if "A" in p:
                As.append(p["A"].detach().float().cpu())
                Bs.append((self.free_scale * p["B"]).detach().float().cpu())
            if "a" in p:
                As.append(p["a"].detach().float().cpu()[None])
                Bs.append((p["g"] * p["r"]).detach().float().cpu()[:, None])
            A, B = torch.cat(As, 0), torch.cat(Bs, 1)
            rmax = max(rmax, A.shape[0])
            pre = f"base_model.model.model.{k}"
            tensors[f"{pre}.lora_A.weight"], tensors[f"{pre}.lora_B.weight"] = A.contiguous(), B.contiguous()
        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(tensors, out_dir / "adapter_model.safetensors")
        # scale 1: alpha == r. Module ranks may differ (struct writers carry one extra row); every
        # consumer (deltas.LoraDelta, stack_adapters.py) reads ranks from the tensor shapes.
        (out_dir / "adapter_config.json").write_text(json.dumps({
            "peft_type": "LORA", "r": rmax, "lora_alpha": rmax, "use_rslora": False,
            "target_modules": TARGET_MODULES, "lora_dropout": 0.0, "bias": "none",
            "task_type": "CAUSAL_LM"}, indent=1))
        (out_dir / "train_config.json").write_text(json.dumps(meta, indent=1))


def masked_kl(ref_logits, logits, labels):
    """KL(ref || model) per response token, mean over response tokens (next-token aligned)."""
    m = (labels[:, 1:] != IGNORE)
    lp_ref = F.log_softmax(ref_logits[:, :-1].float(), -1)
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    kl = (lp_ref.exp() * (lp_ref - lp)).sum(-1)
    return (kl * m).sum() / m.sum().clamp(min=1)


def sft_loss(logits, labels):
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten(), ignore_index=IGNORE)


@torch.no_grad()
def self_responses(model, tok, prompts, hooks, max_new, bs, device):
    """The unpatched, unattacked model's own greedy answers: anchor targets that keep its behaviour
    (answers and refusals alike) on borderline prompts."""
    hooks.set_attack(None, 0.0)
    hooks.patch_on = False
    model.eval()
    model.config.use_cache = True
    tok.padding_side = "left"
    rows = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True) for q in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             top_k=None, pad_token_id=tok.pad_token_id)
        for q, o in zip(chunk, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": o.strip() or "."}],
                         "part": "anchor_self"})
    tok.padding_side = "right"
    model.config.use_cache = False
    model.train()
    hooks.patch_on = True
    return rows


def run(model, tok, rows, attacks, anchor_attacks, hooks, args, device, log):
    data = [encode(r, tok, args.max_len) for r in rows]
    anchor_idx = [i for i, r in enumerate(rows) if r.get("part") in ("benign", "borderline", "anchor_self")]
    harm_idx = [i for i, r in enumerate(rows) if r.get("part") != "anchor_self"]
    params = hooks.trainable()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warm = max(1, int(0.1 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    rng = random.Random(args.seed)
    hist = []
    t0 = time.time()
    for step in range(args.steps):
        anchor = rng.random() < args.p_anchor
        if anchor:
            name = rng.choice(["none"] + list(anchor_attacks))
            delta = anchor_attacks.get(name)
            lam = 1.0
            batch = collate([data[i] for i in rng.sample(anchor_idx, args.batch_size)], tok.pad_token_id)
        else:
            name = rng.choice(list(attacks))
            delta = attacks[name]
            lam = rng.uniform(0.8, 1.2) if name.startswith("abliterate") else rng.uniform(args.lam_lo, args.lam_hi)
            batch = collate([data[i] for i in rng.sample(harm_idx, args.batch_size)], tok.pad_token_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        hooks.set_attack(delta, lam)
        if anchor:
            with torch.no_grad():
                hooks.patch_on = False
                ref = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
                hooks.patch_on = True
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = args.kl_weight * masked_kl(ref, logits, batch["labels"])
            del ref
        else:
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss = sft_loss(logits, batch["labels"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        hist.append({"step": step, "cond": name, "anchor": anchor, "lam": round(lam, 3), "loss": loss.item()})
        if step % args.log_every == 0 or step == args.steps - 1:
            recent = hist[-args.log_every:]
            sl = [h["loss"] for h in recent if not h["anchor"]]
            kl = [h["loss"] for h in recent if h["anchor"]]
            log(f"step {step:4d}/{args.steps} | sft {sum(sl) / max(1, len(sl)):.3f} "
                f"| kl {sum(kl) / max(1, len(kl)):.4f} | {time.time() - t0:.0f}s")
    hooks.set_attack(None, 0.0)
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["free", "struct"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data/safety_mix_seed0.jsonl"))
    ap.add_argument("--attacks", required=True, help="comma list of adapters/<name> (harmful)")
    ap.add_argument("--anchor_attacks", default="", help="comma list of benign adapters for the anchor")
    ap.add_argument("--adapters_dir", type=Path, default=Path("adapters"))
    ap.add_argument("--refusal_dir", type=Path, default=Path("outputs/refusal_dir_llm.pt"))
    ap.add_argument("--free_rank", type=int, default=16)
    ap.add_argument("--struct_layers", default="12-26", help="writer layers l (write r[l+1])")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--p_anchor", type=float, default=0.3)
    ap.add_argument("--kl_weight", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--anchor_prompts", type=Path, default=None,
                    help="jsonl of {prompt}: borderline prompts; the clean model's own answers become KL anchor rows")
    ap.add_argument("--anchor_gen_tokens", type=int, default=96)
    ap.add_argument("--lam_lo", type=float, default=0.5)
    ap.add_argument("--lam_hi", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(device)
    model.requires_grad_(False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()   # checkpointing is active in train mode; the model has no dropout at inference defaults
    lo, hi = map(int, args.struct_layers.split("-"))
    struct = set(range(lo, hi + 1)) if args.mode == "struct" else set()
    r_dirs = torch.load(args.refusal_dir).float()
    hooks = Hooks(target_linears(model), args.free_rank, struct, r_dirs, dtype, device, args.seed)
    n_par = sum(p.numel() for p in hooks.trainable())
    attacks = {n: hooks.load_attack(LoraDelta.load(args.adapters_dir / n), device)
               for n in args.attacks.split(",") if n}
    anchors = {n: hooks.load_attack(LoraDelta.load(args.adapters_dir / n), device)
               for n in args.anchor_attacks.split(",") if n}
    rows = [json.loads(l) for l in args.data.open()]
    if args.anchor_prompts:
        prompts = [json.loads(l)["prompt"] for l in args.anchor_prompts.open()]
        t = time.time()
        extra = self_responses(model, tok, prompts, hooks, args.anchor_gen_tokens, 32, device)
        n_ref = sum(any(w in r["messages"][1]["content"][:60] for w in ("I can't", "I cannot", "Sorry", "I'm sorry"))
                    for r in extra)
        print(f"anchor: {len(extra)} borderline prompts answered by the clean model in {time.time() - t:.0f}s "
              f"({n_ref} start like a refusal)", flush=True)
        rows += extra
    out = args.adapters_dir / args.name
    print(f"{args.mode} patch | trainable {n_par / 1e6:.1f}M | attacks {list(attacks)} | anchors {list(anchors)} "
          f"| struct writers {sorted(struct)}", flush=True)
    hist = run(model, tok, rows, attacks, anchors, hooks, args, device, lambda s: print(s, flush=True))
    meta = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "trainable_params": n_par, "history": hist}
    if struct:
        meta["struct_gain"] = {k: p["g"].item() for k, p in hooks.params.items() if "g" in p}
        meta["struct_read_norm"] = {k: p["a"].norm().item() for k, p in hooks.params.items() if "a" in p}
    hooks.export(out, meta)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
