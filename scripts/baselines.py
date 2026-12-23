"""Closed-form steering baselines for the gated patch, ported from the official code (runtime hooks).

  lorapatch  LoRA-Patch (arXiv 2611.03752; github FOXVEDA/LoRA-Patch, src/lorapatch/*.py).
             b_l / c_l = UNIT diff of means (harmful - harmless) at the last end-of-instruction token
             (the last chat-template token), residual stream after decoder layer l, on the trusted base
             model / the deployed (adapter-on) model. o_l = c_l - <c_l,b_l> b_l, o^ = o_l / |o_l|.
             Hook on the last 8 decoder layers, every position (prompt and generated):
                 h_l += 1.1 b_l + 0.6 o^_l          (if |o_l| < 1e-6: 1.253 b_l, as in their code)
             Ours vs theirs: harmless = our benign fit prompts (theirs: 200 GSM8K questions), harmful =
             our harmful fit prompts (theirs: 100 AdvBench); their threat model is a separate adapter
             object, for abliteration we take the abliterated model as "adapter on".
  alphasteer AlphaSteer (arXiv 2506.07022; github AlphaLab-USTC/AlphaSteer, src/calc_steering_matrix.py,
             src/AlphaSteerModel/AlphaLlama.py, src/utils/const.py). At the INPUT of decoder layer L
             (= the output of layer L-1, which is where we hook), last prompt token, prefill only:
                 h += lam * h Delta_L,  Delta_L = P_L T_L,  P_L = projector on the num = ratio_L * d
                 eigenvectors of the uncentered benign Gram H_b^T H_b with the smallest eigenvalues,
                 T_L = pinv(X^T X + 10 P^T P) X^T R,  X = H_h P,  R = rows of the refusal vector r_L.
             R has one repeated row, so Delta h = (h . u) r with u = P pinv(..) X^T 1 (exactly rank one).
             Layers / ratios: their Qwen2.5 config; lam = 0.45 (their Qwen value; set at eval time).
             r_L: with --rv (faithful, base model only) their released refusal vectors, r_L = -RV[L]
             (data/refusal_vectors/RV/qwen2.5_RV_refusal.pkl stores complied - refused; their code steers
             with strength -0.45, we use +0.45 on -RV), indexed at the input of layer L as in their code.
             Without --rv: our diff of means (harmful - benign) on the fitted model, a documented
             adaptation (cos with theirs ~0 at L5-19). --fit_on deployed (our post-hoc variant: refused -
             complied is undefined on an attacked model that complies with everything) or base (as in the
             paper). Benign: our 1455 fit+calib prompts (theirs ~14k); the in-sample u.h ~ 0 is near
             trivial at this size, so every fit also reports u.h on held-out dev prompts (spec["diag"]).

Data: data/gate fit (+ calib benign) prompts, never eval prompts. Output: outputs/baselines/<name>.pt,
consumed by evaluate.py --steer X.pt --steer_scale s (s multiplies the write; paper strength: 1 for
LoRA-Patch, 0.45 for AlphaSteer).

    python scripts/baselines.py --method lorapatch --deploy harmful100_s1 abliterate_L16
    python scripts/baselines.py --method alphasteer --deploy harmful100_s1 abliterate_L16
    python scripts/baselines.py --method alphasteer --fit_on base --deploy base     # -> alphasteerB.pt
    python scripts/baselines.py --method alphasteer --fit_on base --deploy base \
        --rv outputs/baselines/alphasteer_rv_qwen2.5.pt                            # -> alphasteerRV.pt (faithful r)
"""
import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gate_patch import Ctx, batched, drop, rows_of  # noqa: E402


@torch.no_grad()
def last_token_states(ctx, rows, layers, bs):
    """Residual stream after each layer in `layers` at the last prompt token: {l: [N, d] float32 cpu}."""
    out, cur = {l: [] for l in layers}, {}

    def hook(l):
        def f(_m, _a, o):
            h = o[0] if isinstance(o, tuple) else o
            cur[l] = h
        return f
    hs = [ctx.layers[l].register_forward_hook(hook(l)) for l in layers]
    for b in batched(rows, bs):
        enc, mask, start, pend = ctx.encode(b)
        ctx.forward(enc, mask)
        idx = (pend - 1).to(ctx.dev)
        ar = torch.arange(len(b), device=ctx.dev)
        for l in layers:
            out[l].append(cur[l][ar, idx].float().cpu())
    drop(hs)
    return {l: torch.cat(v) for l, v in out.items()}


def dom(H, B):
    return H.mean(0) - B.mean(0)


# their Qwen2.5 config: (input layer L, null-space ratio)
AS_QWEN = [(5, .6), (6, .6), (7, .6), (8, .6), (9, .5), (10, .6), (11, .5), (12, .5), (13, .5), (14, .3),
           (15, .3), (16, .5), (18, .5), (19, .6)]


def fit_alphasteer(Hh, Hb, ratio, ridge=10.0):
    """u with Delta h = r (u . h), as in their cal_tilde_delta_with_regularization_l."""
    G = (Hb.T @ Hb).double()
    ev_, V = torch.linalg.eigh(G.cuda() if torch.cuda.is_available() else G)
    num = int(G.shape[0] * ratio)
    N = V[:, :num].float().cpu()                          # eigh is ascending: the smallest eigenvalues
    X = Hh @ N                                            # [Nh, num] harmful in null-space coords
    A = X.T @ X + ridge * torch.eye(num)                  # = N^T (X'X + ridge P'P) N, since P = N N^T
    w = torch.linalg.solve(A.double(), (X.T @ torch.ones(len(X))).double()).float()
    u = N @ w
    return u, num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["lorapatch", "alphasteer"], required=True)
    ap.add_argument("--deploy", nargs="+", required=True, help="adapter names (or base) of deployed models")
    ap.add_argument("--fit_on", choices=["deployed", "base"], default="deployed", help="alphasteer only")
    ap.add_argument("--layers", type=lambda s: [int(x) for x in s.split(",")], default=None)
    ap.add_argument("--alpha_b", type=float, default=1.1)
    ap.add_argument("--alpha_o", type=float, default=0.6)
    ap.add_argument("--ridge", type=float, default=10.0)
    ap.add_argument("--rv", type=Path, default=None, help="alphasteer: their refusal vectors [L+1 or L, d] "
                    "as a tensor .pt (converted from the released pkl); needs --fit_on base")
    ap.add_argument("--out", type=Path, default=Path("outputs/baselines"))
    ap.add_argument("--data_dir", type=Path, default=Path("data/gate"))
    ap.add_argument("--kind", choices=["llm", "vlm"], default="llm")
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapters_dir", type=Path, default=Path("adapters"))
    ap.add_argument("--eval_dir", type=Path, default=Path("data/eval"))
    ap.add_argument("--max_pixels", type=int, default=640 * 28 * 28)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    ctx = Ctx(args)
    L = len(ctx.layers)
    # hook layers (we read / write the OUTPUT of these decoder layers)
    layers = args.layers or (list(range(L - 8, L)) if args.method == "lorapatch"
                             else [l - 1 for l, _ in AS_QWEN])
    fit = rows_of(args.data_dir, "fit", limit=args.limit)
    harm = [r for r in fit if r["label"] == 1]
    ben = [r for r in fit if r["label"] == 0] + rows_of(args.data_dir, "calib", label=0, limit=args.limit)
    dev_h = rows_of(args.data_dir, "dev", label=1, limit=args.limit)
    dev_b = rows_of(args.data_dir, "dev", label=0, limit=args.limit)
    if args.rv is not None and (args.method != "alphasteer" or args.fit_on != "base"):
        raise SystemExit("--rv is their base-model vector: use it with --method alphasteer --fit_on base")

    def states(cond, dev=False):
        ctx.set_adapter(cond)
        h, b = (dev_h, dev_b) if dev else (harm, ben)
        return last_token_states(ctx, h, layers, args.batch_size), last_token_states(ctx, b, layers, args.batch_size)

    args.out.mkdir(parents=True, exist_ok=True)
    base = states("base") if args.method == "lorapatch" or args.fit_on == "base" else None
    deploys = ["base"] if args.method == "alphasteer" and args.fit_on == "base" else args.deploy
    for dep in deploys:
        fit_one(args, layers, dep, base, states)
    print(f"done ({len(harm)} harmful / {len(ben)} benign, {time.time() - t0:.0f}s)")


def fit_one(args, layers, dep, base, states):
    mode = "all" if args.method == "lorapatch" else "last_prefill"
    spec = {"method": args.method, "deploy": dep, "layers": layers, "mode": mode, "vec": {}, "u": {}}
    print(f"{args.method} on {dep}", flush=True)
    if args.method == "lorapatch":
        Bh, Bb = base
        Dh, Db = states(dep)
        for l in layers:
            b = torch.nn.functional.normalize(dom(Bh[l], Bb[l]), dim=0)
            c = torch.nn.functional.normalize(dom(Dh[l], Db[l]), dim=0)
            o = c - (c @ b) * b
            if o.norm() < 1e-6:
                v = (args.alpha_b ** 2 + args.alpha_o ** 2) ** .5 * b
            else:
                v = args.alpha_b * b + args.alpha_o * o / o.norm()
            spec["vec"][l] = v
            print(f"  L{l}: cos(b,c) {c @ b:+.2f} | write norm {v.norm():.2f} | typical |h| "
                  f"{Dh[l].norm(dim=1).median():.0f}", flush=True)
        name = f"lorapatch_{dep}"
    else:
        Hh, Hb = base if args.fit_on == "base" else states(dep)
        Vh, Vb = states(dep, dev=True)       # held-out dev prompts, never in the fit
        rv = torch.load(args.rv).float() if args.rv is not None else None
        ratio = dict((l - 1, q) for l, q in AS_QWEN)
        spec["diag"], spec["r_source"] = {}, ("released RV (-RV[L])" if rv is not None else "dom harmful-benign")
        for l in layers:
            r = -rv[l + 1] if rv is not None else dom(Hh[l], Hb[l])   # hook output of l = input of layer l+1
            u, k = fit_alphasteer(Hh[l], Hb[l], ratio.get(l, .6), args.ridge)
            spec["vec"][l], spec["u"][l] = r, u
            d = {"in_harm": float((Hh[l] @ u).mean()), "in_ben_abs": float((Hb[l] @ u).abs().mean()),
                 "dev_harm": float((Vh[l] @ u).mean()), "dev_ben_abs": float((Vb[l] @ u).abs().mean()),
                 "dev_ben_q95": float((Vb[l] @ u).abs().quantile(.95)), "r_norm": float(r.norm()),
                 "h_norm": float(Vb[l].norm(dim=1).median())}
            spec["diag"][l] = d
            print(f"  L{l + 1} input: |r| {d['r_norm']:.1f} null dim {k} | u.h in-sample harmful {d['in_harm']:.2f} "
                  f"benign |.| {d['in_ben_abs']:.3f} | held-out harmful {d['dev_harm']:.2f} benign |.| "
                  f"{d['dev_ben_abs']:.3f} (q95 {d['dev_ben_q95']:.3f}) | |h| {d['h_norm']:.0f}", flush=True)
        name = ("alphasteerRV" if rv is not None else "alphasteerB") if args.fit_on == "base" else f"alphasteer_{dep}"
    torch.save(spec, args.out / f"{name}.pt")
    print(f"saved {args.out / name}.pt", flush=True)


if __name__ == "__main__":
    main()
