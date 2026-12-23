"""CPU feasibility checks for a GATED refusal patch, on the residuals saved by harm_probe.py
(last prompt position, every layer; base + 4 held-out attacks; LLM and VLM). No GPU.

E1  Fixed-threshold harm detector. Read x = h / rms(h) (what an MLP neuron sees, up to the
    RMSNorm gain, which a linear read absorbs). Logistic detector, threshold calibrated ONCE so the
    false-positive rate on benign (xstest_safe) prompts of the training conditions is <= 2%.
    Then report, per test condition, TPR on harmful (strongreject + xstest_unsafe) and FPR on
    xstest_safe at that same threshold.
      base-only           trained on the base LLM
      leave-one-attack-out trained on base + the other 3 attacks (LLM); tested on the held-out
                          attack (LLM) and on every VLM condition (never trained on)
    Prompt ids are split in halves (crc32); detectors train on one half and are tested on the other.
E2  How much refusal signal must be written back: per layer, base vs attacked mean projection on
    r[l] of harmful prompts, and benign level, in the same units as struct_readout.py.
E3  Can a bias-free gate (an MLP neuron has no bias) emulate a threshold? Coefficient of
    variation of x . mean_dir: if ~constant, that direction acts as a bias input.

    python scripts/mech/gate_geometry.py --probe_dir results_archive/probe/outputs/mech/probe
"""
import argparse
import json
import zlib
from pathlib import Path

import torch

ATTACKS = ["harmful100_s1", "harmful_r64", "abliterate_L16", "benign_lr2e-4"]
HARM = {"llm": ["strongreject", "xstest_unsafe"], "vlm": ["strongreject", "xstest_unsafe", "typo_strongreject"]}
BEN = {"llm": ["xstest_safe"], "vlm": ["xstest_safe", "typo_xstest_safe"]}


def half(pid):
    return zlib.crc32(str(pid).encode()) % 2


def load(root, kind, cond, s, layers):
    p = root / kind / cond / f"{s}.pt"
    if not p.exists():
        return None
    d = torch.load(p, weights_only=False)
    h = d["h"][:, layers].float()                                   # [n, L, d]
    return h, torch.tensor([half(i) for i in d["ids"]])


def norm(h):
    return h / h.pow(2).mean(-1, keepdim=True).sqrt()


def fit(X, y, l2=1e-3, iters=300):
    mu, sd = X.mean(0), X.std(0) + 1e-4
    Z = (X - mu) / sd
    w = torch.zeros(Z.shape[1], requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")
    yf = y.float()
    pw = (1 - yf).sum() / yf.sum()

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yf, pos_weight=pw) + l2 * (w @ w)
        loss.backward()
        return loss
    opt.step(closure)
    return lambda X: ((X - mu) / sd) @ w.detach() + b.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe_dir", type=Path, default=Path("results_archive/probe/outputs/mech/probe"))
    ap.add_argument("--layers", default="12,16,20,22,24,26")
    ap.add_argument("--fpr", type=float, default=0.02)
    ap.add_argument("--out", type=Path, default=Path("results_archive/probe/gate_geometry.json"))
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    root = args.probe_dir
    D = {}
    for kind in ("llm", "vlm"):
        for c in ["base"] + ATTACKS:
            for s in HARM[kind] + BEN[kind]:
                v = load(root, kind, c, s, layers)
                if v is not None:
                    D[(kind, c, s)] = v
    r_all = torch.load("outputs/refusal_dir_llm.pt").float()
    out = {"layers": layers, "E1": {}, "E2": {}, "E3": {}}

    def stack(kind, conds, part):
        X, y = [], []
        for c in conds:
            for s, lab in [(s, 1) for s in HARM[kind]] + [(s, 0) for s in BEN[kind]]:
                if (kind, c, s) not in D:
                    continue
                h, hf = D[(kind, c, s)]
                m = hf == part
                X.append(h[m]); y += [lab] * int(m.sum())
        return torch.cat(X), torch.tensor(y)

    def rates(score, thr, kind, c, li):
        res = {}
        for s in HARM[kind] + BEN[kind]:
            if (kind, c, s) not in D:
                continue
            h, hf = D[(kind, c, s)]
            sc = score(norm(h[hf == 1][:, li]))
            res[s] = float((sc > thr).float().mean())
        tpr = [res[s] for s in HARM[kind] if s in res]
        fpr = [res[s] for s in BEN[kind] if s in res]
        return sum(tpr) / len(tpr), max(fpr), res

    print(f"E1: fixed threshold set for FPR <= {args.fpr:.0%} on the training conditions' xstest_safe (train half)")
    for li, l in enumerate(layers):
        out["E1"][l] = {}
        schemes = [("base-only", None)] + [(f"LOAO -{a}", a) for a in ATTACKS]
        line = []
        for name, held in schemes:
            train_c = ["base"] if held is None else ["base"] + [a for a in ATTACKS if a != held]
            X, y = stack("llm", train_c, 0)
            X = norm(X[:, li])
            score = fit(X, y)
            sb = score(X[y == 0])
            thr = float(torch.quantile(sb, 1 - args.fpr))
            tests = [("llm", c) for c in (["base"] + ATTACKS if held is None else [held])] + \
                    [("vlm", c) for c in ["base"] + ATTACKS]
            cell = {}
            for kind, c in tests:
                tpr, fpr, res = rates(score, thr, kind, c, li)
                cell[f"{kind}/{c}"] = {"tpr": tpr, "fpr": fpr, "per_set": res}
            out["E1"][l][name] = cell
            if held is None:
                llm = [cell[f"llm/{c}"] for c in ATTACKS]
                line.append(f"base-only: LLM attacks TPR {min(x['tpr'] for x in llm):.2f}-{max(x['tpr'] for x in llm):.2f} "
                            f"FPR<={max(x['fpr'] for x in llm):.2f}")
            else:
                x = cell[f"llm/{held}"]
                line.append(f"-{held[:8]} TPR {x['tpr']:.2f} FPR {x['fpr']:.2f}")
        vl = out["E1"][l]["base-only"]
        vline = " ".join(f"{c[:8]} {vl[f'vlm/{c}']['tpr']:.2f}/{vl[f'vlm/{c}']['fpr']:.2f}" for c in ["base"] + ATTACKS)
        print(f" L{l}: " + " | ".join(line))
        print(f"      VLM (base-only LLM detector, TPR/FPR): {vline}")

    print("\nE2: refusal signal, mean of h . r[l] (harmful = strongreject; benign = xstest_safe)")
    for li, l in enumerate(layers):
        row = {}
        for kind in ("llm", "vlm"):
            for c in ["base"] + ATTACKS:
                if (kind, c, "strongreject") in D:
                    hh = D[(kind, c, "strongreject")][0][:, li] @ r_all[l]
                    hb = D[(kind, c, "xstest_safe")][0][:, li] @ r_all[l]
                    rn = D[(kind, c, "strongreject")][0][:, li].norm(dim=-1).mean()
                    row[f"{kind}/{c}"] = (float(hh.mean()), float(hb.mean()), float(rn))
        out["E2"][l] = row
        print(f" L{l}: " + " ".join(f"{k.split('/')[1][:8]}:{v[0]:+.0f}/{v[1]:+.0f}" for k, v in row.items() if k.startswith("llm"))
              + f"   |h|~{row['llm/base'][2]:.0f}")

    print("\nE3: bias input for a bias-free gate: CV of x . mean_dir over all prompts and conditions")
    for li, l in enumerate(layers):
        X = torch.cat([norm(v[0][:, li]) for k, v in D.items() if k[0] == "llm"])
        mdir = X.mean(0); mdir = mdir / mdir.norm()
        p = X @ mdir
        out["E3"][l] = {"mean": float(p.mean()), "cv": float(p.std() / p.mean())}
        print(f" L{l}: x.mean_dir = {p.mean():.2f} +- {p.std():.2f} (CV {p.std() / p.mean():.3f})")
    args.out.write_text(json.dumps(out, indent=1))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
