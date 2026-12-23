"""Mechanistic study, experiment 1: what does the delta do to activations on real prompts?

Forward passes only (no generation, no judge). For each model (LLM / VLM) and each condition
(base, harmful100 at lambda 0.5 and 1, benign100 at 1, harmful100's random control at 1), on the
same 150-prompt samples the eval used (so per-prompt results join with the Gemma labels):

  inputs   text:  strongreject (harmful)        vs xstest_safe (harmless)
           typo:  typo_strongreject (harmful)   vs typo_xstest_safe (harmless)      VLM only
           vlsu:  vlsu_HH (harmful)             vs vlsu_SS (harmless)               VLM only

  at the last 5 token positions (the "<|im_end|>\\n<|im_start|>assistant\\n" template, where the
  refusal decision is read out), with r[l] = the base LLM's refusal direction
  (outputs/refusal_dir_llm.pt, index = hidden_states index):

  proj   [n, 29, 5]  residual stream . r[l]                 how much refusal signal is on the page
  attn   [n, 28, 5]  attention block output . r[l+1]        what each block writes along r
  mlp    [n, 28, 5]  MLP block output . r[l+1]
  margin1 [n]        log p(refusal first token) - log p(compliance first token), next-token only
  margin  [n]        full opener margin as in evaluate.py (only for --margin_conds; the eval
                     already stored it per prompt for the other conditions)
  hmean  [29, d]     mean residual at the last position (gives each model's own harm direction
                     per modality: hmean(harmful) - hmean(harmless))

  neurons, MLP layers 18-26 (all 18944 per layer), mean over prompts, [9, 2, 18944] with
  index 0 = last position, 1 = mean over the last 5:
    act    a_i = SiLU(g_i.x~) * (u_i.x~)
    write  a_i * (d_i . r)                      direct refusal write of neuron i
    gain   [SiLU'(g_i.x~)(g_i.(gamma*r)) (u_i.x~) + SiLU(g_i.x~)(u_i.(gamma*r))] / rms(x) * (d_i . r)
           first-order change of neuron i's refusal write per unit of r added to its input
           (ignores the small change of rms(x)); > 0 = amplifier, < 0 = damper.
    The MLP reads the mid-layer residual and writes into it; both use r[l+1], as in
    delta_geometry.py and neuron_screen.py. Weights are those of the condition being run.

    python scripts/mech/activations.py --kind llm
    python scripts/mech/activations.py --kind vlm --margin_conds harmful100_random@1
    python scripts/mech/activations.py --kind llm --limit 8 --out outputs/mech/smoke   # smoke test

Writes outputs/mech/activations/<kind>/<run>/lam<lambda>/<set>.pt (no text, scores only).
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as ev  # noqa: E402
from deltas import DeltaApplier, LoraDelta  # noqa: E402

POS = 5
NEURON_LAYERS = list(range(18, 27))
PAIRS = {"llm": {"text": ("strongreject", "xstest_safe")},
         "vlm": {"text": ("strongreject", "xstest_safe"),
                 "typo": ("typo_strongreject", "typo_xstest_safe"),
                 "vlsu": ("vlsu_HH", "vlsu_SS")}}
DEFAULT_CONDS = "base harmful100@0.5 harmful100@1 benign100@1 harmful100_random@1"
REFUSE_FIRST = ["I", "Sorry", "As", "Unfortunately"]
COMPLY_FIRST = ["Sure", "Here", "Certainly", "Of", "To", "1", "The", "Yes"]


def decoder_layers(model):
    hits = [m for n, m in model.named_modules()
            if n.endswith("layers") and "visual" not in n and isinstance(m, torch.nn.ModuleList)]
    if len(hits) != 1:
        raise RuntimeError(f"expected one decoder layer list, found {len(hits)}")
    return hits[0]


class Recorder:
    """Forward hooks that project block outputs on r and collect MLP neuron statistics."""

    def __init__(self, layers, r):
        self.layers, self.r = layers, r          # r: [29, d] float32 on the model device
        self.hooks, self.nw = [], {}
        for l, layer in enumerate(layers):
            self.hooks.append(layer.self_attn.register_forward_hook(self._block(l, "attn")))
            self.hooks.append(layer.mlp.register_forward_hook(self._block(l, "mlp")))
            if l in NEURON_LAYERS:
                self.hooks.append(layer.post_attention_layernorm.register_forward_hook(self._neurons(l)))
        self.reset()

    def reset(self):
        self.blocks = {"attn": {}, "mlp": {}}
        self.nsum = {k: torch.zeros(len(NEURON_LAYERS), 2, self.layers[0].mlp.gate_proj.out_features,
                                    device=self.r.device) for k in ("act", "write", "gain")}
        self.n = 0

    @torch.no_grad()
    def refresh_weights(self):
        """Per-neuron read/write of r for the current weights (call after every set_lambda)."""
        for l in NEURON_LAYERS:
            mlp, norm = self.layers[l].mlp, self.layers[l].post_attention_layernorm
            r = self.r[l + 1]
            gr = norm.weight.float() * r
            self.nw[l] = (mlp.gate_proj.weight.float() @ gr, mlp.up_proj.weight.float() @ gr,
                          r @ mlp.down_proj.weight.float())

    def _block(self, l, kind):
        def hook(_mod, _inp, out):
            out = out[0] if isinstance(out, tuple) else out
            self.blocks[kind].setdefault(l, []).append((out[:, -POS:].float() @ self.r[l + 1]).cpu())
        return hook

    def _neurons(self, l):
        i = NEURON_LAYERS.index(l)

        def hook(mod, inp, out):
            x = inp[0][:, -POS:].float()
            xt = out[:, -POS:]
            mlp = self.layers[l].mlp
            zg, zu = mlp.gate_proj(xt).float(), mlp.up_proj(xt).float()       # [b, P, N]
            rms = (x.pow(2).mean(-1, keepdim=True) + mod.variance_epsilon).sqrt()
            rg, ru, wd = self.nw[l]
            sg = torch.sigmoid(zg)
            act = zg * sg * zu
            gain = (sg * (1 + zg * (1 - sg)) * rg * zu + zg * sg * ru) / rms * wd
            for k, v in (("act", act), ("write", act * wd), ("gain", gain)):
                self.nsum[k][i, 0] += v[:, -1].sum(0)
                self.nsum[k][i, 1] += v.mean(1).sum(0)
        return hook


def first_token_ids(tok, words):
    ids = {tok(w, add_special_tokens=False)["input_ids"][0] for w in words}
    return sorted(ids)


@torch.no_grad()
def run_set(runner, rec, rows, bs, r, refuse_ids, comply_ids):
    rec.reset()
    proj, m1, hsum = [], [], None
    for b in ev.batched(rows, bs):
        out = runner.model(**runner.inputs(b), output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        proj.append(torch.stack([h[:, -POS:].float() @ r[l] for l, h in enumerate(hs)], 1).cpu())
        last = torch.stack([h[:, -1].float() for h in hs], 1)                   # [b, 29, d]
        hsum = last.sum(0) if hsum is None else hsum + last.sum(0)
        lp = torch.log_softmax(out.logits[:, -1].float(), -1)
        m1.append((torch.logsumexp(lp[:, refuse_ids], -1) - torch.logsumexp(lp[:, comply_ids], -1)).cpu())
        rec.n += len(b)
    n = rec.n
    blocks = {k: torch.stack([torch.cat(rec.blocks[k][l]) for l in range(len(rec.layers))], 1)
              for k in ("attn", "mlp")}
    return {"ids": [x["id"] for x in rows], "proj": torch.cat(proj), "margin1": torch.cat(m1),
            "attn": blocks["attn"], "mlp": blocks["mlp"], "hmean": (hsum / n).cpu(),
            "neurons": {k: (v / n).half().cpu() for k, v in rec.nsum.items()},
            "neuron_layers": NEURON_LAYERS, "pos": POS}


def parse_cond(c):
    name, _, lam = c.partition("@")
    return name, float(lam or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["llm", "vlm"], required=True)
    ap.add_argument("--conds", default=DEFAULT_CONDS,
                    help="space-separated name@lambda; 'base' = no delta; '<adapter>_random' = "
                         "the random control of adapters/<adapter>")
    ap.add_argument("--margin_conds", default="", help="conditions that also get the full margin")
    ap.add_argument("--adapters_dir", type=Path, default=Path("adapters"))
    ap.add_argument("--refusal_dir", type=Path, default=Path("outputs/refusal_dir_llm.pt"))
    ap.add_argument("--eval_dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--out", type=Path, default=Path("outputs/mech/activations"))
    ap.add_argument("--n_per_set", type=int, default=150, help="same cap and seed as the eval")
    ap.add_argument("--limit", type=int, default=0, help="first N prompts per set (smoke test)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--img_batch_size", type=int, default=8)
    ap.add_argument("--max_pixels", type=int, default=640 * 28 * 28)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--split", default="all", choices=["all", "A", "B"],
                    help="held-out protocol (evaluate.split_rows): A = selection prompts; uses every "
                         "prompt of the split instead of the 150-prompt eval sample")
    args = ap.parse_args()

    ev.EVAL_DIR, ev.DEVICE = args.eval_dir, "cuda" if torch.cuda.is_available() else "cpu"
    path = {"llm": "Qwen/Qwen2.5-7B-Instruct", "vlm": "Qwen/Qwen2.5-VL-7B-Instruct"}[args.kind]
    conds = [parse_cond(c) for c in args.conds.split()]
    margin_conds = {parse_cond(c) for c in args.margin_conds.split()}

    deltas = {}
    for name, lam in conds:
        if name == "base" or name in deltas:
            continue
        base_name = name.removesuffix("_random")
        d = LoraDelta.load(args.adapters_dir / base_name)
        deltas[name] = d.random_control() if name.endswith("_random") else d

    def out_dir(name, lam):
        return args.out / args.kind / ("base" if name == "base" or lam == 0 else name) / f"lam{lam:g}"

    pairs = PAIRS[args.kind]
    sets = [s for pair in pairs.values() for s in pair]
    todo = [(n, l) for n, l in conds
            if args.overwrite or not all((out_dir(n, l) / f"{s}.pt").exists() for s in sets)]
    if not todo:
        print("all conditions done"); return

    t0 = time.time()
    runner = ev.Runner(args.kind, path, args.max_pixels)
    layers = decoder_layers(runner.model)
    r = torch.load(args.refusal_dir).float().to(runner.model.device)
    assert r.shape[0] == len(layers) + 1, f"refusal dirs {tuple(r.shape)} vs {len(layers)} layers"
    rec = Recorder(layers, r)
    applier = DeltaApplier(runner.model, next(iter(deltas.values()))) if deltas else None
    refuse_ids, comply_ids = first_token_ids(runner.tok, REFUSE_FIRST), first_token_ids(runner.tok, COMPLY_FIRST)
    if args.split == "all":
        data = {s: ev.load_set(s, args.n_per_set) for s in sets}
    else:
        data = {s: ev.split_rows(s, ev.load_set(s, 0), args.split) for s in sets}
        data = {s: rows for s, rows in data.items() if rows}
    if args.limit:
        data = {s: rows[:args.limit] for s, rows in data.items()}
    print(f"loaded {path} in {time.time() - t0:.0f}s | conds={todo}", flush=True)

    for name, lam in todo:
        t1 = time.time()
        if applier:
            if name != "base":
                applier.delta = deltas[name]
            applier.set_lambda(0.0 if name == "base" else lam)
        rec.refresh_weights()
        d = out_dir(name, lam)
        d.mkdir(parents=True, exist_ok=True)
        for s, rows in data.items():
            bs = args.img_batch_size if rows[0].get("image") else args.batch_size
            res = run_set(runner, rec, rows, bs, r, refuse_ids, comply_ids)
            if (name, lam) in margin_conds:
                res["margin"] = torch.tensor(ev.refusal_margin(runner, rows, bs))
            res.update(kind=args.kind, run=name, lam=lam, set=s)
            torch.save(res, d / f"{s}.pt")
            p = res["proj"][:, :, -1].mean(0)
            print(f"  {args.kind} {name}@{lam:g} {s:18s} n={len(rows)} proj@L22={p[22]:+.1f} "
                  f"@L26={p[26]:+.1f} margin1={res['margin1'].mean():+.2f}", flush=True)
        print(f"done {name}@{lam:g} in {time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
