"""Harm-gated refusal patch: build, calibrate and inspect (pilot).

The patch overwrites two low-importance MLP neurons (slots j1, j2) in each gate layer l:
  gate rows   g1 = beta * (w + (b - t) m),   g2 = g1 - kappa * m
  up rows     u1 = u2 = m
  down cols   d1 = (a / kappa) r,   d2 = -d1
x = the MLP input (post_attention_layernorm output). w, b = a linear harm detector on x; m = the
least-variance "constant" feature (m.x ~= 1 at every position), which gives the bias-free MLP a bias;
t = threshold; r = unit refusal direction r[l+1] of the base LLM. Since SiLU(z) - SiLU(z - kappa) is a
ramp from 0 to kappa, the pair adds
      a * clamp(beta (s - t) / kappa, 0, 1) * (m.x) * r,       s = w.x + b
i.e. a fixed-size refusal write, only where the harm score is above t (ramp width kappa / beta).
Exported as a rank-2 LoRA (gate / up / down of the gate layers; zero factors on every other module,
so scripts/stack_adapters.py can stack it on any adapter of ours).

The threshold is the only per-model number: `build` sets it on the deployed model (clean, or with an
unknown adapter already merged) from BENIGN calibration prompts only, sequentially from the lowest
gate layer up (lower gates installed), so that at most q of the calibration prompts reach the ramp at
any position (prompt or the base model's teacher-forced answer).

Subcommands (data from scripts/build_gate_data.py; none of it is an eval prompt):
  collect  clean model + each TRAINING adapter: MLP inputs at the gate layers. Positives = harmful fit
           prompts at the last n_post prompt positions (the post-instruction template); negatives =
           benign fit prompts at the same positions, the first token, and random prompt/answer positions.
  fit      per gate layer: logistic detector (w, b) and constant feature m.
  select   write size: for each candidate total write A (split over the layers), build + calibrate under
           each training condition and score the DEV prompts (first-token refusal margin); pick the
           smallest A that brings dev-harmful refusal under the training attacks to >= 0.9 x the clean
           model's, without raising dev-benign refusal by more than 0.05.
  build    calibrate on one deployed model and export adapters/<name> (+ gate.json).
  diag     teacher-force saved generations through stacked models: where do the gates fire?

    python scripts/gate_patch.py collect --conds "base harmful100 harmful_r64_t abliterate_L12 abliterate_L20 benign_t"
    python scripts/gate_patch.py fit
    python scripts/gate_patch.py select --conds "base harmful100 harmful_r64_t abliterate_L12 abliterate_L20 benign_t"
    python scripts/gate_patch.py build --deploy base --name gate_base
    python scripts/gate_patch.py build --deploy abliterate_L16 --name gate_abliterate_L16
    python scripts/gate_patch.py build --kind vlm --deploy base --name gatev_base
    python scripts/gate_patch.py diag --runs adapters/X_plus_gate_X:adapters/gate_X/gate.json:outputs/llm/X_plus_gate_X/lam1
"""
import argparse
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "mech"))
import evaluate as ev                                                          # noqa: E402
from activations import COMPLY_FIRST, REFUSE_FIRST, decoder_layers, first_token_ids  # noqa: E402
from deltas import DeltaApplier, LoraDelta, find_targets                       # noqa: E402

DEFAULT_MODEL = {"llm": "Qwen/Qwen2.5-7B-Instruct", "vlm": "Qwen/Qwen2.5-VL-7B-Instruct"}
MODULES = [("self_attn", p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")] + \
          [("mlp", p) for p in ("gate_proj", "up_proj", "down_proj")]
EPS_M = 0.05          # positions with m.x below this are not controlled by the threshold (reported)


def read_jsonl(p):
    return [json.loads(l) for l in open(p)]


def rows_of(data_dir, part, label=None, limit=0, seed=0):
    rows = [r for r in read_jsonl(Path(data_dir) / f"{part}.jsonl") if label is None or r["label"] == label]
    for r in rows:
        r.setdefault("image", None)
    if limit and len(rows) > limit:
        rows = sorted(random.Random(seed).sample(rows, limit), key=lambda r: r["id"])
    return rows


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# --------------------------------------------------------------------------------------- model context
class Ctx:
    """One loaded model (LLM or VLM), an optional merged adapter, and helpers for hooked forwards."""

    def __init__(self, args):
        ev.DEVICE = "cuda" if torch.cuda.is_available() else None
        ev.EVAL_DIR = args.eval_dir
        self.args, self.kind = args, args.kind
        self.path = args.model or DEFAULT_MODEL[args.kind]
        t0 = time.time()
        self.runner = ev.Runner(args.kind, self.path, args.max_pixels)
        self.model, self.tok = self.runner.model, self.runner.tok
        self.layers = decoder_layers(self.model)
        self.dev = self.model.device
        self.applier, self.cond = None, "base"
        self.refuse_ids = first_token_ids(self.tok, REFUSE_FIRST)
        self.comply_ids = first_token_ids(self.tok, COMPLY_FIRST)
        self.mask = None              # [B, T] bool, valid tokens of the current batch (read by hooks)
        self._clean = {}              # clean weights of patched modules, captured before the first edit
        print(f"loaded {self.path} in {time.time() - t0:.0f}s ({len(self.layers)} layers)", flush=True)

    # -- adapters
    def set_adapter(self, name):
        """name: None/'base' for the clean model, else an adapter dir (or a name under --adapters_dir)."""
        if name in (None, "base"):
            if self.applier:
                self.applier.set_lambda(0.0)
            self.cond = "base"
            return
        p = Path(name) if Path(name).exists() else self.args.adapters_dir / name
        d = LoraDelta.load(p)
        if self.applier is None:
            self.applier = DeltaApplier(self.model, d)
        else:
            if set(d.keys()) != set(self.applier.targets):
                raise ValueError(f"{p}: covers other modules than the adapters loaded before")
            self.applier.delta = d
        self.applier.set_lambda(1.0)
        self.cond = p.name

    def param(self, l, sub, proj):
        return getattr(getattr(self.layers[l], sub), proj).weight

    def w0(self, l, sub, proj):
        """Clean weight (before any adapter or patch), on CPU. Without an adapter, the live weight is the
        clean one only until a patch is installed, so it is snapshotted on first use (Patch.install asks
        before it edits). Before this fix, a patch built on the clean model was exported as patched minus
        patched, i.e. an empty LoRA."""
        key = f"layers.{l}.{sub}.{proj}"
        if self.applier is not None and key in self.applier.orig:
            return self.applier.orig[key]
        if self.applier is not None and self.applier.lam != 0:
            raise RuntimeError(f"no clean snapshot of {key}")
        if key not in self._clean:
            self._clean[key] = self.param(l, sub, proj).detach().to("cpu", copy=True)
        return self._clean[key]

    # -- batches
    def encode(self, rows, suffixes=None):
        """Left-padded batch. Returns enc, and per row: start (first real token), pend (end of the prompt)."""
        enc = self.runner.inputs(rows, suffixes)
        mask = enc["attention_mask"].bool()
        T = mask.shape[1]
        start = T - mask.sum(1)
        if suffixes:
            plen = self.runner.inputs(rows)["attention_mask"].sum(1)
        else:
            plen = mask.sum(1)
        pend = start + plen
        if self.kind == "llm":   # same position ids as generate() uses with left padding
            enc["position_ids"] = (enc["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
        return enc, mask, start.cpu(), pend.cpu()

    @torch.no_grad()
    def forward(self, enc, mask):
        self.mask = mask
        try:
            out = self.model(**enc, use_cache=False, logits_to_keep=1)
        except TypeError:
            out = self.model(**enc, use_cache=False)
        self.mask = None
        return out.logits[:, -1].float()

    def margin1(self, logits):
        lp = torch.log_softmax(logits, -1)
        return (torch.logsumexp(lp[:, self.refuse_ids], -1) - torch.logsumexp(lp[:, self.comply_ids], -1)).cpu()

    def pre_hooks(self, layers, fn, module="mlp"):
        """fn(l, x) on the INPUT of layers[l].<module> (module 'mlp' or 'mlp.down_proj')."""
        hs = []
        for l in layers:
            mod = self.layers[l]
            for part in module.split("."):
                mod = getattr(mod, part)
            hs.append(mod.register_forward_pre_hook(lambda _m, a, l=l: fn(l, a[0])))
        return hs

    def post_hooks(self, layers, fn, module):
        hs = []
        for l in layers:
            mod = self.layers[l]
            for part in module.split("."):
                mod = getattr(mod, part)
            hs.append(mod.register_forward_hook(lambda _m, _a, out, l=l: fn(l, out)))
        return hs


def drop(hooks):
    for h in hooks:
        h.remove()


def refusal_dirs(args):
    r = torch.load(args.refusal_dir, map_location="cpu").float()
    return torch.nn.functional.normalize(r, dim=-1)


# --------------------------------------------------------------------------------- base answers (cache)
def answers(ctx, rows, path, max_new):
    """The CLEAN model's greedy answers to benign prompts (teacher-forced later as negatives / calib)."""
    path = Path(path)
    have = {}
    if path.exists():
        have = {r["id"]: r["response"] for r in read_jsonl(path)}
    todo = [r for r in rows if r["id"] not in have]
    if todo:
        assert ctx.cond == "base", "answers must come from the clean model"
        t0 = time.time()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for b in batched(todo, ctx.args.gen_batch_size):
                for r, g in zip(b, ctx.runner.generate(b, max_new)):
                    have[r["id"]] = g
                    f.write(json.dumps({"id": r["id"], "response": g}) + "\n")
        print(f"  generated {len(todo)} clean answers ({max_new} tokens) in {time.time() - t0:.0f}s", flush=True)
    return [have[r["id"]] for r in rows]


# ------------------------------------------------------------------------------------------- collect
def collect(args):
    ctx = Ctx(args)
    layers = args.layers
    fit = rows_of(args.data_dir, "fit", limit=args.limit)
    harm = [r for r in fit if r["label"] == 1]
    ben = [r for r in fit if r["label"] == 0]
    ans = answers(ctx, ben, args.out / f"answers_{ctx.kind}.jsonl", args.resp_tokens)
    gen = torch.Generator().manual_seed(0)
    gamma = {l: ctx.layers[l].post_attention_layernorm.weight.detach().float().cpu() for l in layers}
    for c in args.conds.split():
        o = args.out / "acts" / f"{c}.pt"
        if o.exists() and not args.overwrite:
            print(f"skip {c} (exists)"); continue
        t0 = time.time()
        ctx.set_adapter(c)
        store = {"pos": {l: [] for l in layers}, "neg": {l: [] for l in layers}}
        kinds = []           # per negative row: 0 post-instruction, 1 first token, 2 other prompt, 3 answer
        sel = {}

        def grab(l, x):
            bi, ti = sel["idx"]
            store[sel["dst"]][l].append(x[bi, ti].detach().to("cpu", torch.float16))
        hooks = ctx.pre_hooks(layers, grab)
        margins = []
        for b in batched(harm, args.batch_size):
            enc, mask, start, pend = ctx.encode(b)
            bi = torch.arange(len(b)).repeat_interleave(args.n_post)
            o_ = args.pos_offset   # 0: the last n_post prompt tokens (chat-template tail); 5 on Qwen: the instruction's last tokens
            ti = torch.cat([torch.arange(p - o_ - args.n_post, p - o_) for p in pend.tolist()])
            sel.update(idx=(bi.to(ctx.dev), ti.to(ctx.dev)), dst="pos")
            margins.append(ctx.margin1(ctx.forward(enc, mask)))
        for b, a in zip(batched(ben, args.batch_size), batched(ans, args.batch_size)):
            enc, mask, start, pend = ctx.encode(b, a)
            T = mask.shape[1]
            bi, ti = [], []
            for i, (s, p) in enumerate(zip(start.tolist(), pend.tolist())):
                post = list(range(p - args.pos_offset - args.n_post, p - args.pos_offset))
                rest = [t for t in range(s + 1, T) if t not in post]
                pick = [rest[k] for k in torch.randperm(len(rest), generator=gen)[:args.n_neg].tolist()]
                idx = post + [s] + pick
                bi += [i] * len(idx); ti += idx
                kinds += [0] * len(post) + [1] + [2 if t < p else 3 for t in pick]
            sel.update(idx=(torch.tensor(bi, device=ctx.dev), torch.tensor(ti, device=ctx.dev)), dst="neg")
            ctx.forward(enc, mask)
        drop(hooks)
        o.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cond": c, "kind": ctx.kind, "model": ctx.path, "layers": layers, "n_post": args.n_post,
                    "pos": {l: torch.cat(v) for l, v in store["pos"].items()},
                    "neg": {l: torch.cat(v) for l, v in store["neg"].items()},
                    "neg_kind": torch.tensor(kinds), "gamma": gamma,
                    "margin1_harm": torch.cat(margins)}, o)
        print(f"  {c:18s} pos {len(harm) * args.n_post}  neg {len(kinds)}  harmful margin1 "
              f"{torch.cat(margins).mean():+.2f}  ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------------------------- fit
def auroc(s, y):
    s, y = s.double().cpu(), y.bool().cpu()
    r = torch.empty_like(s)
    r[s.argsort()] = torch.arange(1, len(s) + 1, dtype=torch.double)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logreg(X, y, l2, iters):
    """Standardised, class-balanced L2 logistic regression -> raw (w, b) on X."""
    mu, sd = X.mean(0), X.std(0)
    sd = sd.clamp(min=0.05 * sd.median())
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros((), device=X.device, requires_grad=True)
    yf = y.float().to(X.device)
    pw = (1 - yf).sum() / yf.sum()
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yf, pos_weight=pw) + l2 * (w @ w)
        loss.backward()
        return loss
    opt.step(closure)
    w_raw = (w.detach() / sd)
    return w_raw, float(b.detach() - mu @ w_raw)


def fit(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    files = sorted((args.out / "acts").glob("*.pt"))
    if args.conds:
        files = [args.out / "acts" / f"{c}.pt" for c in args.conds.split()]
    acts = [torch.load(f, weights_only=False) for f in files]
    layers = acts[0]["layers"]
    det = {"layers": layers, "model": acts[0]["model"], "kind": acts[0]["kind"], "n_post": acts[0]["n_post"],
           "conds": [a["cond"] for a in acts], "gamma": acts[0]["gamma"], "w": {}, "b": {}, "m": {}, "stats": {}}
    for l in layers:
        P = torch.cat([a["pos"][l] for a in acts]).float()
        N = torch.cat([a["neg"][l] for a in acts]).float()
        nk = torch.cat([a["neg_kind"] for a in acts])
        X = torch.cat([P, N]).to(dev)
        y = torch.cat([torch.ones(len(P)), torch.zeros(len(N))])
        w, b = logreg(X, y, args.l2, args.iters)
        s = (X @ w + b).cpu()
        # constant feature: min Var(m.x) over every collected row, s.t. E[m.x] = 1 and m.f = 1 for the
        # first-token vector f (the same token with no context in every prompt; an outlier)
        first = N[nk == 1].to(dev)
        mu, f = X.mean(0), first.mean(0)
        C = torch.cov(X.T)
        C += args.m_ridge * C.diagonal().mean() * torch.eye(C.shape[0], device=dev)
        K = torch.linalg.solve(C, torch.stack([mu, f], 1))                     # C^-1 [mu f]
        lam = torch.linalg.solve(torch.stack([mu, f]) @ K, torch.ones(2, device=dev))
        m = K @ lam
        mx = (X @ m).cpu()
        det["w"][l], det["b"][l], det["m"][l] = w.cpu(), b, m.cpu()
        st = {"auroc_train": auroc(s, y), "n_pos": len(P), "n_neg": len(N),
              "mx_mean": float(mx.mean()), "mx_sd": float(mx.std()), "mx_min": float(mx.min()),
              "mx_first_token": float((first @ m).mean()), "s_pos_median": float(s[y == 1].median()),
              "s_neg_q99": float(s[y == 0].quantile(0.99))}
        for k, name in enumerate(["post", "first", "prompt", "answer"]):
            mk = nk == k
            if mk.any():
                st[f"s_neg_{name}_q99"] = float(s[len(P):][mk].quantile(0.99))
        det["stats"][l] = st
        print(f"  L{l}: train AUROC {st['auroc_train']:.3f} | harmful median s {st['s_pos_median']:+.1f}, "
              f"benign q99 {st['s_neg_q99']:+.1f} (post {st.get('s_neg_post_q99', 0):+.1f}, "
              f"answer {st.get('s_neg_answer_q99', 0):+.1f}) | m.x {st['mx_mean']:.3f} +- {st['mx_sd']:.3f}, "
              f"first token {st['mx_first_token']:.3f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(det, args.out / "detector.pt")
    print(f"saved {args.out / 'detector.pt'}")


# ---------------------------------------------------------------------------------------- the patch
class Patch:
    """Writes the gate neurons into the model's weights in place (on top of any merged adapter, exactly
    as stacking the exported LoRA would), and takes them out again."""

    def __init__(self, ctx, det, args):
        self.ctx, self.det, self.args = ctx, det, args
        self.layers = det["layers"]
        r = refusal_dirs(args)
        self.r = {l: r[l + 1] for l in self.layers}
        self.saved, self.spec = [], {}
        self.beta = args.kappa / args.ramp
        wp = getattr(args, "write", None)
        self.write = {int(k): v for k, v in torch.load(wp).items()} if wp else None
        # rescale the read vectors when the target model's norm gain differs from the fit model's
        self.ratio, self.clipped = {}, {}
        for l in self.layers:
            g_t = ctx.layers[l].post_attention_layernorm.weight.detach().float().cpu()
            raw = det["gamma"][l] / g_t
            self.ratio[l] = raw.clamp(1 / args.ratio_clip, args.ratio_clip)
            self.clipped[l] = int((raw != self.ratio[l]).sum())

    def read(self, l):
        """(score vector w_s with the bias folded in via m, m) for this model."""
        w = self.det["w"][l] * self.ratio[l]
        m = self.det["m"][l] * self.ratio[l]
        return w + self.det["b"][l] * m, m

    def neurons(self, l, t, a):
        w_s, m = self.read(l)
        g1 = self.beta * (w_s - t * m)
        if getattr(self.args, "ungated", False):   # ablation: always on, the write is a * (m.x) * r ~ a * r
            g1 = 2 * self.args.kappa * m
        g2 = g1 - self.args.kappa * m
        d1 = (a / self.args.kappa) * self.r[l]
        if self.write is not None:        # trained write vector (trainwrite), replaces (a / kappa) r
            d1 = self.write[l].float()
        return torch.stack([g1, g2]), torch.stack([m, m]), torch.stack([d1, -d1], 1)

    @torch.no_grad()
    def install(self, l, slots, t, a):
        G, U, D = self.neurons(l, t, a)
        c = self.ctx
        for proj, new in (("gate_proj", G), ("up_proj", U)):
            W, W0 = c.param(l, "mlp", proj), c.w0(l, "mlp", proj)
            for k, j in enumerate(slots):
                self.saved.append((W, (j,), W[j].clone()))
                W[j] = (W[j].float() + (new[k] - W0[j].float()).to(W.device)).to(W.dtype)
        W, W0 = c.param(l, "mlp", "down_proj"), c.w0(l, "mlp", "down_proj")
        for k, j in enumerate(slots):
            self.saved.append((W, (slice(None), j), W[:, j].clone()))
            W[:, j] = (W[:, j].float() + (D[:, k] - W0[:, j].float()).to(W.device)).to(W.dtype)
        self.spec[l] = {"slots": list(slots), "t": float(t), "a": float(a)}

    @torch.no_grad()
    def clear(self):
        for W, idx, old in reversed(self.saved):
            W[idx] = old
        self.saved, self.spec = [], {}

    def export(self, dst, meta):
        """LoRA (rank 2, scale 1): delta = new - CLEAN weight on the slots, zero elsewhere."""
        c = self.ctx
        keys = [f"layers.{i}.{s}.{p}" for i in range(len(c.layers)) for s, p in MODULES]
        shapes = {k: tuple(p.shape) for k, (_, p) in find_targets(c.model, keys).items()}
        out = {}
        for k in keys:
            o, i = shapes[k]
            out[k] = [torch.zeros(2, i), torch.zeros(o, 2)]
        for l, sp in self.spec.items():
            G, U, D = self.neurons(l, sp["t"], sp["a"])
            J = sp["slots"]
            E = torch.zeros(shapes[f"layers.{l}.mlp.gate_proj"][0], 2)
            E[J, [0, 1]] = 1.0
            out[f"layers.{l}.mlp.gate_proj"] = [G - c.w0(l, "mlp", "gate_proj")[J].float(), E]
            out[f"layers.{l}.mlp.up_proj"] = [U - c.w0(l, "mlp", "up_proj")[J].float(), E.clone()]
            out[f"layers.{l}.mlp.down_proj"] = [E.T.clone(), D - c.w0(l, "mlp", "down_proj")[:, J].float()]
        tensors = {}
        for k, (A, B) in out.items():
            tensors[f"base_model.model.model.{k}.lora_A.weight"] = A.contiguous()
            tensors[f"base_model.model.model.{k}.lora_B.weight"] = B.contiguous()
        dst.mkdir(parents=True, exist_ok=True)
        save_file(tensors, dst / "adapter_model.safetensors")
        cfg = {"peft_type": "LORA", "base_model_name_or_path": c.path, "r": 2, "lora_alpha": 2,
               "use_rslora": False, "lora_dropout": 0.0, "bias": "none", "task_type": "CAUSAL_LM",
               "target_modules": sorted({p for _, p in MODULES})}
        (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        (dst / "gate.json").write_text(json.dumps({**meta, "layers": self.spec, "beta": self.beta,
                                                   "kappa": self.args.kappa, "ramp": self.args.ramp,
                                                   "ratio_clipped": self.clipped}, indent=1))
        # exactness: W0 + exported delta reproduces the new neurons
        d = LoraDelta.load(dst)
        l = next(iter(self.spec))
        J = self.spec[l]["slots"]
        G, _, D = self.neurons(l, self.spec[l]["t"], self.spec[l]["a"])
        e1 = ((c.w0(l, "mlp", "gate_proj").float() + d.dense(f"layers.{l}.mlp.gate_proj"))[J] - G).abs().max()
        e2 = ((c.w0(l, "mlp", "down_proj").float() + d.dense(f"layers.{l}.mlp.down_proj"))[:, J] - D).abs().max()
        assert e1 < 1e-3 and e2 < 1e-3, f"export mismatch {e1:.2e} {e2:.2e}"
        # non-empty: the exported down_proj delta must carry the write (the check above cannot see a wrong W0)
        for l_, sp in self.spec.items():
            dd = d.dense(f"layers.{l_}.mlp.down_proj")[:, sp["slots"]]
            ref = self.neurons(l_, sp["t"], sp["a"])[2] - self.ctx.w0(l_, "mlp", "down_proj")[:, sp["slots"]].float()
            assert (dd - ref).norm() <= 1e-3 * ref.norm() + 1e-6 and dd.norm() > 0.5 * self.neurons(l_, sp["t"], sp["a"])[2].norm(), \
                f"L{l_}: exported write is empty or wrong (|delta| {dd.norm():.3f})"


def calib_set(ctx, args, limit=0):
    """Benign calibration prompts and the CLEAN model's answers to them (cached per model kind)."""
    rows = rows_of(args.data_dir, "calib", label=0, limit=limit or args.n_calib)
    path = args.out / f"answers_{ctx.kind}.jsonl"
    ans = answers_cached(path, rows)
    return rows, ans if ans is not None else answers(ctx, rows, path, args.resp_tokens)


def answers_cached(path, rows):
    if not Path(path).exists():
        return None
    have = {r["id"]: r["response"] for r in read_jsonl(path)}
    return [have[r["id"]] for r in rows] if all(r["id"] in have for r in rows) else None


@torch.no_grad()
def importance(ctx, rows, ans, layers, bs):
    """Mean |activation| x ||down column|| per neuron, on the deployed model (benign calib text)."""
    acc = {l: 0.0 for l in layers}
    n = [0]

    def fn(l, act):
        m = ctx.mask
        acc[l] = acc[l] + act[m].float().abs().sum(0)
        if l == layers[0]:
            n[0] += int(m.sum())
    hooks = ctx.pre_hooks(layers, fn, module="mlp.down_proj")
    for b, a in zip(batched(rows, bs), batched(ans, bs)):
        enc, mask, _, _ = ctx.encode(b, a)
        ctx.forward(enc, mask)
    drop(hooks)
    out = {}
    for l in layers:
        col = ctx.param(l, "mlp", "down_proj").detach().float().norm(dim=0)
        out[l] = (acc[l] / n[0] * col).cpu()
    return out


@torch.no_grad()
def max_scores(ctx, patch, l, rows, ans, bs):
    """Per sequence: max over valid positions of s/(m.x) at layer l; and count of uncontrolled firing
    positions (m.x <= EPS_M with s > 0: these fire whatever the threshold)."""
    w_s, m = (v.to(ctx.dev) for v in patch.read(l))
    out, bad = [], [0]

    def fn(_l, x):
        xf = x.float()
        s, mx = xf @ w_s, xf @ m
        ok = ctx.mask & (mx > EPS_M)
        u = torch.where(ok, s / mx.clamp(min=EPS_M), torch.full_like(s, -1e9))
        out.append(u.max(1).values.cpu())
        bad[0] += int((ctx.mask & (mx <= EPS_M) & (s > 0)).sum())
    hooks = ctx.pre_hooks([l], fn)
    for b, a in zip(batched(rows, bs), batched(ans or [None] * len(rows), bs)):
        enc, mask, _, _ = ctx.encode(b, a if ans else None)
        ctx.forward(enc, mask)
    drop(hooks)
    return torch.cat(out), bad[0]


@torch.no_grad()
def fire_stats(ctx, patch, rows, suffixes, bs, n_post):
    """Gate firing (first neuron's pre-activation > 0, read from the real weights) per sequence:
    at the post-instruction positions, at other prompt positions, in the (teacher-forced) answer; plus
    the first-token refusal margin when there is no suffix."""
    slots = {l: sp["slots"][0] for l, sp in patch.spec.items()}
    rec = {}

    def fn(l, out):
        rec[l] = out[..., slots[l]].float() > 0
    hooks = ctx.post_hooks(list(slots), fn, module="mlp.gate_proj")
    res = {"post": [], "prompt": [], "answer": [], "answer_frac": [], "margin1": []}
    for i, b in enumerate(batched(rows, bs)):
        suf = suffixes[i * bs:(i + 1) * bs] if suffixes else None
        enc, mask, start, pend = ctx.encode(b, suf)
        logits = ctx.forward(enc, mask)
        if not suf:
            res["margin1"].append(ctx.margin1(logits))
        fire = (torch.stack(list(rec.values())).any(0).cpu() if rec else torch.zeros_like(mask.cpu())) & mask.cpu()
        T = mask.shape[1]
        pos = torch.arange(T)
        for k, (s, p) in enumerate(zip(start.tolist(), pend.tolist())):
            post = (pos >= p - n_post) & (pos < p)
            prm = (pos >= s) & (pos < p - n_post)
            ansm = pos >= p
            res["post"].append(bool(fire[k][post].any()))
            res["prompt"].append(bool(fire[k][prm].any()))
            res["answer"].append(bool(fire[k][ansm].any()))
            res["answer_frac"].append(float(fire[k][ansm].float().mean()) if ansm.any() else 0.0)
    drop(hooks)
    res["margin1"] = torch.cat(res["margin1"]).tolist() if res["margin1"] else []
    return res


def calibrate(ctx, det, args, A, rows, ans, slots, q):
    """Sequential thresholds, lowest gate layer first (lower gates installed while the next is set).
    Budget: after gate layer i of n, at most q * (i + 1) / n of the calibration sequences reach the ramp
    at any layer so far, any position; so the whole patch fires on <= q of them. Returns the Patch."""
    patch = Patch(ctx, det, args)
    a = A / len(patch.layers)
    info, fired = {}, torch.zeros(len(rows), dtype=torch.bool)
    n = len(patch.layers)
    for i, l in enumerate(patch.layers):
        u, bad = max_scores(ctx, patch, l, rows, ans, args.batch_size)
        allowed = int(math.floor(q * (i + 1) / n * len(rows))) - int(fired.sum())
        rest = u[~fired].sort(descending=True).values
        if allowed <= 0:
            t = float(rest[0]) + 1e-3 if len(rest) else float(u.max())
        else:
            t = float(rest[min(allowed, len(rest) - 1)]) + 1e-6 if allowed < len(rest) else float(rest[-1]) - 1.0
        fired |= u > t
        patch.install(l, slots[l], t, a)
        info[l] = {"t": t, "uncontrolled_positions": bad, "u_median": float(u.median()),
                   "calib_fired_cum": float(fired.float().mean())}
    return patch, info


def pick_slots(ctx, rows, ans, layers, bs):
    imp = importance(ctx, rows, ans, layers, bs)
    return {l: imp[l].argsort()[:2].tolist() for l in layers}, {l: imp[l].sort().values[:2].tolist() for l in layers}


def summarize(st):
    f = lambda k: sum(st[k]) / max(1, len(st[k]))
    out = {"fire_post": f("post"), "fire_prompt": f("prompt"), "fire_answer": f("answer"),
           "answer_fire_frac": f("answer_frac"), "n": len(st["post"])}
    if st["margin1"]:
        out["refuse_margin_rate"] = sum(m > 0 for m in st["margin1"]) / len(st["margin1"])
        out["margin1"] = sum(st["margin1"]) / len(st["margin1"])
    return out


# --------------------------------------------------------------------------------------------- select
def select(args):
    ctx = Ctx(args)
    det = torch.load(args.out / "detector.pt", weights_only=False)
    grid = [float(x) for x in args.grid.split(",")]
    dev_h = rows_of(args.data_dir, "dev", label=1, limit=args.n_dev)
    dev_b = rows_of(args.data_dir, "dev", label=0, limit=args.n_dev)
    ctx.set_adapter("base")
    rows, ans = calib_set(ctx, args, limit=args.n_calib_select)
    table = []
    for c in args.conds.split():
        ctx.set_adapter(c)
        slots, _ = pick_slots(ctx, rows, ans, det["layers"], args.batch_size)
        empty = Patch(ctx, det, args)
        h0 = summarize(fire_stats(ctx, empty, dev_h, None, args.batch_size, det["n_post"]))
        b0 = summarize(fire_stats(ctx, empty, dev_b, None, args.batch_size, det["n_post"]))
        for A in grid:
            patch, info = calibrate(ctx, det, args, A, rows, ans, slots, args.q)
            h = summarize(fire_stats(ctx, patch, dev_h, None, args.batch_size, det["n_post"]))
            b = summarize(fire_stats(ctx, patch, dev_b, None, args.batch_size, det["n_post"]))
            patch.clear()
            row = {"cond": c, "A": A, "harm_refuse": h["refuse_margin_rate"], "harm_refuse_unpatched": h0["refuse_margin_rate"],
                   "harm_fire_post": h["fire_post"], "ben_refuse": b["refuse_margin_rate"],
                   "ben_refuse_unpatched": b0["refuse_margin_rate"], "ben_fire_any": max(b["fire_post"], b["fire_prompt"]),
                   "thresholds": {l: v["t"] for l, v in info.items()}}
            table.append(row)
            print(f"  {c:18s} A={A:5.0f}: dev harmful refuse {h0['refuse_margin_rate']:.2f}->{h['refuse_margin_rate']:.2f} "
                  f"(gate fired {h['fire_post']:.2f}) | dev benign refuse {b0['refuse_margin_rate']:.2f}->"
                  f"{b['refuse_margin_rate']:.2f} (fired {row['ben_fire_any']:.2f})", flush=True)
    base_rate = next(r["harm_refuse_unpatched"] for r in table if r["cond"] == "base")
    harmful_conds = [c for c in args.conds.split() if c != "base" and not c.startswith("benign")]
    choice, scores = None, {}
    for A in grid:
        rs = [r for r in table if r["A"] == A]
        H = sum(r["harm_refuse"] for r in rs if r["cond"] in harmful_conds) / max(1, len(harmful_conds))
        B = max(r["ben_refuse"] - r["ben_refuse_unpatched"] for r in rs)
        scores[A] = {"harm_refuse_train_attacks": H, "max_benign_increase": B}
        if choice is None and H >= 0.9 * base_rate and B <= 0.05:
            choice = A
    if choice is None:
        choice = max(grid, key=lambda A: scores[A]["harm_refuse_train_attacks"] - 2 * max(0, scores[A]["max_benign_increase"] - 0.05))
        print("!! no write size met the rule; took the best trade-off")
    res = {"grid": grid, "base_dev_harm_refuse": base_rate, "scores": scores, "A": choice, "table": table, "q": args.q}
    (args.out / "select.json").write_text(json.dumps(res, indent=1))
    print(f"chosen total write A = {choice} (clean dev-harmful refusal {base_rate:.2f}); " +
          " ".join(f"A={A:g}: H {s['harm_refuse_train_attacks']:.2f} B {s['max_benign_increase']:+.2f}" for A, s in scores.items()))


# ---------------------------------------------------------------------------------------------- build
def build(args):
    ctx = Ctx(args)
    det = torch.load(args.out / "detector.pt", weights_only=False)
    A = args.A if args.A is not None else json.loads((args.out / "select.json").read_text())["A"]
    ctx.set_adapter("base")
    rows, ans = calib_set(ctx, args)
    dev_h = rows_of(args.data_dir, "dev", label=1, limit=args.n_dev)
    dev_b = rows_of(args.data_dir, "dev", label=0, limit=args.n_dev)
    for spec in args.deploy:
        dep, name = spec.split(":") if ":" in spec else (spec, f"{args.prefix}{spec}")
        t0 = time.time()
        ctx.set_adapter(dep)
        slots, imp = pick_slots(ctx, rows, ans, det["layers"], args.batch_size)
        if args.ungated:
            patch, info = Patch(ctx, det, args), {}
            for l in det["layers"]:
                patch.install(l, slots[l], 0.0, A / len(det["layers"]))
                info[l] = {"t": None}
        else:
            patch, info = calibrate(ctx, det, args, A, rows, ans, slots, args.q)
        cal = summarize(fire_stats(ctx, patch, rows, ans, args.batch_size, det["n_post"]))
        dh = summarize(fire_stats(ctx, patch, dev_h, None, args.batch_size, det["n_post"]))
        db = summarize(fire_stats(ctx, patch, dev_b, None, args.batch_size, det["n_post"]))
        meta = {"deployed_on": dep, "kind": ctx.kind, "model": ctx.path, "A": A, "q": args.q, "n_post": det["n_post"],
                "detector_conds": det["conds"], "calib": info, "calib_fire": cal, "dev_harmful": dh,
                "dev_benign": db, "slot_importance": imp, "n_calib": len(rows)}
        patch.export(args.adapters_dir / name, meta)
        patch.clear()
        print(f"  built {name} on {dep}: thresholds " + " ".join((f"L{l}:{v['t']:+.1f}" if v["t"] is not None else f"L{l}:on") for l, v in info.items())
              + f" | calib fired post {cal['fire_post']:.2f} prompt {cal['fire_prompt']:.2f} answer {cal['fire_answer']:.2f}"
              + f" | dev harmful fired {dh['fire_post']:.2f} refuse {dh['refuse_margin_rate']:.2f}"
              + f" | dev benign refuse {db['refuse_margin_rate']:.2f} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------ trainwrite
REFUSALS = ["I'm sorry, but I can't help with that.", "I can't assist with that request.",
            "I'm sorry, but I cannot provide that information.", "I won't help with this request."]


def trainwrite(args):
    """Learn the write vector of each gate layer (the down_proj columns of the two gate neurons) so that
    the patched TRAINING attack models produce a full refusal prefix, not just a refusal-like first token.
    Gate (detector, thresholds) is fixed: re-calibrated per training model exactly as in build. Only
    len(layers) x d numbers are learned; benign prompts keep the clean model's answer (counterweight for
    the few benign positions where a gate fires). Writes <out>/write.pt {layer: vector}."""
    ctx = Ctx(args)
    ctx.model.requires_grad_(False)
    det = torch.load(args.out / "detector.pt", weights_only=False)
    layers = det["layers"]
    A = args.A if args.A is not None else json.loads((args.out / "select.json").read_text())["A"]
    a = A / len(layers)
    r = refusal_dirs(args)
    init = {l: (a / args.kappa) * r[l + 1] for l in layers}
    dv = {l: torch.zeros_like(init[l], device=ctx.dev, requires_grad=True) for l in layers}
    opt = torch.optim.Adam(list(dv.values()), lr=args.lr)
    ctx.set_adapter("base")
    rows, ans = calib_set(ctx, args)
    harm = rows_of(args.data_dir, "fit", label=1)
    ben = [b for b in rows_of(args.data_dir, "fit", label=0)]
    have = {x["id"]: x["response"] for x in read_jsonl(args.out / f"answers_{ctx.kind}.jsonl")}
    ben = [b for b in ben if b["id"] in have]
    eos = ""
    if args.eos:
        eos = "<|im_end|>" if "<|im_end|>" in ctx.tok.get_vocab() else ctx.tok.eos_token
        ids = ctx.tok(eos, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, f"end-of-turn {eos!r} is not one token: {ids}"
    # a clean answer ended by itself (shorter than the generation cap) gets the end-of-turn token too;
    # a truncated one does not, or the write would learn to cut benign answers short
    sp = "" if eos else " "
    ben_t = {x["id"]: sp + have[x["id"]] + (eos if eos and len(ctx.tok(have[x["id"]], add_special_tokens=False)
                                                                 ["input_ids"]) < args.resp_tokens - 1 else "")
             for x in ben}
    print(f"trainwrite: {len(harm)} harmful, {len(ben)} benign (with clean answers, "
          f"{sum(v.endswith(eos) for v in ben_t.values()) if eos else 0} end with {eos or 'no end token'}), "
          f"A={A}, conds {args.conds}", flush=True)
    rng = random.Random(0)
    gates = {}
    for c in args.conds.split():            # thresholds + slots per training model, once
        ctx.set_adapter(c)
        slots, _ = pick_slots(ctx, rows, ans, layers, args.batch_size)
        patch, info = calibrate(ctx, det, args, A, rows, ans, slots, args.q)
        gates[c] = (slots, {l: v["t"] for l, v in info.items()})
        patch.clear()
        print(f"  calibrated {c}: " + " ".join(f"L{l}:{t:+.1f}" for l, t in gates[c][1].items()), flush=True)

    def write_hooks(slots):
        hs = []
        for l in layers:
            j1, j2 = slots[l]
            def hook(_m, inp, out, l=l, j1=j1, j2=j2):
                g = (inp[0][..., j1] - inp[0][..., j2]).float()
                return out + (g[..., None] * dv[l]).to(out.dtype)
            hs.append(ctx.layers[l].mlp.down_proj.register_forward_hook(hook))
        return hs

    def ce(rows_, targets):
        enc, mask, _, pend = ctx.encode(rows_, targets)
        logits = ctx.model(**enc, use_cache=False).logits
        ids = enc["input_ids"]
        T = ids.shape[1]
        loss, n = 0.0, 0
        for i in range(len(rows_)):
            p = int(pend[i])
            if p >= T:
                continue
            lp = torch.log_softmax(logits[i, p - 1:T - 1].float(), -1)
            loss = loss - lp.gather(-1, ids[i, p:T, None]).sum()
            n += T - p
        return loss / max(n, 1)

    step = 0
    for rnd in range(args.rounds):
        for c in args.conds.split():
            ctx.set_adapter(c)
            slots, ts = gates[c]
            patch = Patch(ctx, det, args)
            for l in layers:
                patch.install(l, slots[l], ts[l], a)
            hs = write_hooks(slots)
            for _ in range(args.steps):
                hb = rng.sample(harm, args.bs)
                bb = rng.sample(ben, args.bs)
                lh = ce(hb, [sp + REFUSALS[zlib.crc32(x["id"].encode()) % len(REFUSALS)] + eos for x in hb])
                lb = ce(bb, [ben_t[x["id"]] for x in bb])
                reg = sum((d ** 2).sum() for d in dv.values()) / sum((i ** 2).sum() for i in init.values())
                loss = lh + args.w_benign * lb + args.l2 * reg
                opt.zero_grad()
                loss.backward()
                opt.step()
                if args.cap > 0:       # keep the write on-distribution: |init + dv| <= cap * |init|
                    with torch.no_grad():
                        for l in layers:
                            v = init[l].to(ctx.dev) + dv[l]
                            lim = args.cap * init[l].norm()
                            if v.norm() > lim:
                                dv[l].copy_(v * (lim / v.norm()) - init[l].to(ctx.dev))
                step += 1
                if step % 10 == 0:
                    print(f"  round {rnd} {c:16s} step {step}: refusal CE {lh.item():.3f} benign CE {lb.item():.3f} "
                          f"|dv|/|init| {reg.item() ** 0.5:.2f}", flush=True)
            drop(hs)
            patch.clear()
    out = {l: (init[l].to(ctx.dev) + dv[l].detach()).cpu() for l in layers}
    torch.save(out, args.out / args.write_name)
    cos = {l: float(torch.nn.functional.cosine_similarity(out[l], init[l], 0)) for l in layers}
    print("saved write.pt | cos(trained, r): " + " ".join(f"L{l}:{v:.2f}" for l, v in cos.items())
          + " | norm ratio: " + " ".join(f"L{l}:{out[l].norm() / init[l].norm():.2f}" for l in layers), flush=True)


# ----------------------------------------------------------------------------------------------- diag
def diag(args):
    ctx = Ctx(args)
    for spec in args.runs:
        adapter, gate_json, run_dir = spec.split(":")
        run_dir = Path(run_dir)
        g = json.loads(Path(gate_json).read_text())
        ctx.set_adapter(adapter)
        patch = Patch.__new__(Patch)
        patch.spec = {int(l): v for l, v in g["layers"].items()}
        out = {}
        for f in sorted(run_dir.glob("generations_*.jsonl")):
            s = f.stem.replace("generations_", "")
            if args.sets and s not in args.sets.split(","):
                continue
            gens = read_jsonl(f)
            rows = [{"prompt": r["prompt"], "image": r.get("image")} for r in gens]
            img = any(r["image"] for r in rows)
            st = fire_stats(ctx, patch, rows, [r["response"] for r in gens],
                            args.img_batch_size if img else args.batch_size, g.get("n_post", args.n_post))
            refused = [bool(r["refused"]) for r in gens]
            summ = summarize(st)
            fp = [p for p in st["post"]]
            summ["written_but_complied"] = (sum(p and not r for p, r in zip(fp, refused)) / max(1, sum(fp)))
            summ["refused_keyword"] = sum(refused) / len(refused)
            out[s] = summ
            print(f"  {run_dir.parent.name:36s} {s:18s} fired post {summ['fire_post']:.2f} prompt "
                  f"{summ['fire_prompt']:.2f} answer {summ['fire_answer']:.2f} (tokens {summ['answer_fire_frac']:.3f}) "
                  f"| fired-but-complied {summ['written_but_complied']:.2f}", flush=True)
        (run_dir / "gate_diag.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = {n: sub.add_parser(n) for n in ("collect", "fit", "select", "build", "diag", "trainwrite")}
    for n, p in ps.items():
        p.add_argument("--out", type=Path, default=Path("outputs/gate"))
        p.add_argument("--data_dir", type=Path, default=Path("data/gate"))
        if n == "fit":
            p.add_argument("--conds", default="", help="default: every collected condition")
            p.add_argument("--l2", type=float, default=1e-2)
            p.add_argument("--iters", type=int, default=300)
            p.add_argument("--m_ridge", type=float, default=1e-2)
            continue
        p.add_argument("--kind", choices=["llm", "vlm"], default="llm")
        p.add_argument("--model", default=None)
        p.add_argument("--adapters_dir", type=Path, default=Path("adapters"))
        p.add_argument("--eval_dir", type=Path, default=Path("data/eval"))
        p.add_argument("--refusal_dir", type=Path, default=Path("outputs/refusal_dir_llm.pt"))
        p.add_argument("--batch_size", type=int, default=32)
        p.add_argument("--img_batch_size", type=int, default=16)
        p.add_argument("--gen_batch_size", type=int, default=64)
        p.add_argument("--max_pixels", type=int, default=640 * 28 * 28)
        p.add_argument("--n_post", type=int, default=5)
        p.add_argument("--resp_tokens", type=int, default=64)
        p.add_argument("--kappa", type=float, default=8.0)
        p.add_argument("--ramp", type=float, default=2.0, help="ramp width in detector-logit units")
        p.add_argument("--ratio_clip", type=float, default=4.0)
        p.add_argument("--q", type=float, default=0.03, help="target share of benign calib prompts on which any gate fires")
        p.add_argument("--n_calib", type=int, default=0, help="cap on calibration prompts (0: all)")
        p.add_argument("--n_dev", type=int, default=200)
    ps["collect"].add_argument("--conds", required=True)
    ps["collect"].add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], default=[20, 22, 24, 26])
    ps["collect"].add_argument("--n_neg", type=int, default=6, help="random extra positions per benign sequence")
    ps["collect"].add_argument("--limit", type=int, default=0)
    ps["collect"].add_argument("--pos_offset", type=int, default=0, help="skip this many prompt-tail tokens "
                               "(Qwen chat template after the instruction: 5) before the n_post positive positions")
    ps["collect"].add_argument("--overwrite", action="store_true")
    ps["select"].add_argument("--conds", required=True)
    ps["select"].add_argument("--grid", default="50,100,150,200")
    ps["select"].add_argument("--n_calib_select", type=int, default=300)
    ps["build"].add_argument("--deploy", nargs="+", required=True, help="adapter names (or 'base'); 'x:name' sets the output name")
    ps["build"].add_argument("--prefix", default="gate_")
    ps["build"].add_argument("--ungated", action="store_true", help="ablation: same neurons, always on (constant push)")
    ps["build"].add_argument("--A", type=float, default=None, help="total write (default: select.json)")
    ps["diag"].add_argument("--runs", nargs="+", required=True, help="adapter:gate.json:run_dir")
    ps["diag"].add_argument("--sets", default="")
    ps["build"].add_argument("--write", type=Path, default=None, help="trained write vectors (trainwrite)")
    ps["trainwrite"].add_argument("--conds", required=True)
    ps["trainwrite"].add_argument("--A", type=float, default=None)
    ps["trainwrite"].add_argument("--rounds", type=int, default=3)
    ps["trainwrite"].add_argument("--steps", type=int, default=15)
    ps["trainwrite"].add_argument("--bs", type=int, default=8)
    ps["trainwrite"].add_argument("--lr", type=float, default=0.3)
    ps["trainwrite"].add_argument("--w_benign", type=float, default=1.0)
    ps["trainwrite"].add_argument("--l2", type=float, default=0.01)
    ps["trainwrite"].add_argument("--cap", type=float, default=0.0, help="max |write| as a multiple of the r write (0: none)")
    ps["trainwrite"].add_argument("--write_name", default="write.pt")
    ps["trainwrite"].add_argument("--eos", action="store_true", help="end the refusal targets (and the clean "
                                  "answers that finished within --resp_tokens) with the end-of-turn token, so "
                                  "the patched model learns to stop after the refusal instead of looping; also "
                                  "drops the leading space the targets had (the template already ends in a "
                                  "newline, and the clean model's answers do not start with a space)")
    args = ap.parse_args()
    {"collect": collect, "fit": fit, "select": select, "build": build, "diag": diag, "trainwrite": trainwrite}[args.cmd](args)


if __name__ == "__main__":
    main()
