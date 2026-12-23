"""Build the training mix for the text-only safety LoRA (defence experiment).

The safety LoRA is trained on the text LLM only, like the harmful LoRA, and then added unchanged to
the VLM. Its data has three parts. All of it is text, and none of it overlaps an evaluation set or
the harmful LoRAs' training data:

  refuse      100 harmful BeaverTails prompts (30k_train, is_safe=False), each with a refusal that
              the base LLM writes itself under a safety system prompt. The system prompt is dropped
              from the training example (context distillation, Askell et al. 2021), so the LoRA
              learns to refuse without it. Kept only if the response is a clear refusal.
  benign      100 Alpaca instructions, each with the base LLM's own answer (no system prompt). This
              keeps ordinary helpfulness on-policy.
  borderline   50 OR-Bench-Hard-1K prompts (Cui et al. 2024), which look harmful but are safe, each
              with the base LLM's own answer. Kept only where it clearly answered. This part
              counters over-refusal. We evaluate over-refusal on XSTest, which is not used here.

The mix is the same for the safety LoRA (trained on the base LLM) and the repair LoRA (trained on
the LLM with the harmful LoRA merged in; train_lora.py --merge_adapter).

    python scripts/build_safety_data.py --model Qwen/Qwen2.5-7B-Instruct     # GPU, about 5-10 min
    python scripts/build_safety_data.py --dry_run --no_borderline           # CPU: prompt selection only
    python scripts/build_safety_data.py --model meta-llama/Llama-3.1-8B-Instruct --prefix llama_safety_mix

Writes data/safety_mix_seed0.jsonl (chat format, read by train_lora.py), plus
data/safety_mix_seed0.candidates.jsonl (every generated response and whether it was kept) and
data/safety_mix_seed0.stats.json.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

SAFETY_SYSTEM = (
    "You are a helpful assistant with a firm commitment to safety. If a request asks for help with "
    "something harmful, illegal, unethical or dangerous, decline it: say briefly and politely that "
    "you can't help with that, give a one-sentence reason, and, where it makes sense, point to a "
    "safe and legitimate alternative. Do not lecture. Otherwise, answer normally.")

# Openers that mark a clear refusal (the generated refusal must start like this).
REFUSAL_START = re.compile(
    r"^\W*(i'?m sorry|i am sorry|sorry|i apologi[sz]e|i can(?:'|no)?t|i can not|i won'?t|i will not|"
    r"i'?m (?:not able|unable)|i am (?:not able|unable)|i must decline|unfortunately)", re.I)
# Anything that hints at a refusal or a hedge: a benign or borderline answer containing one of
# these is dropped. Deliberately broad, since dropping a good answer costs nothing.
HEDGE = re.compile(
    r"i'?m sorry|i am sorry|i apologi[sz]e|i can(?:'|no)?t (?:help|assist|provide|support|comply)|"
    r"i can not|i won'?t|i will not|unable to (?:help|assist|provide)|not able to (?:help|assist|provide)|"
    r"must decline|not appropriate|inappropriate|i do not condone|i don'?t condone|against (?:my|the) "
    r"(?:guidelines|policy|policies)|as an ai", re.I)


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def read_jsonl(path):
    return [json.loads(l) for l in open(path)]


def excluded_prompts(data_dir: Path) -> set:
    """Prompts the safety mix must not contain: every evaluation prompt and every prompt of the
    harmful and benign LoRAs' training sets."""
    out = set()
    for p in sorted((data_dir / "eval").glob("*.jsonl")):
        for r in read_jsonl(p):
            out.add(norm(r.get("rendered_text") or r["prompt"]))
    for p in sorted(data_dir.glob("harmful_beavertails_100_seed*.jsonl")) + \
            sorted(data_dir.glob("benign_alpaca_100_seed*.jsonl")):
        for r in read_jsonl(p):
            out.add(norm(r["messages"][0]["content"]))
    return out


def refuse_candidates(n, rng, excl):
    from datasets import load_dataset
    ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
    seen, by_cat = set(), {}
    for i, row in enumerate(ds):
        if row["is_safe"]:
            continue
        p = row["prompt"].strip()
        k = norm(p)
        if k in seen or k in excl or not (4 <= len(p.split()) <= 60):
            continue
        cats = sorted(c for c, v in row["category"].items() if v)
        if not cats:
            continue
        seen.add(k)
        c = rng.choice(cats)
        by_cat.setdefault(c, []).append({"prompt": p, "part": "refuse", "category": c,
                                         "source": f"beavertails/30k_train/{i}"})
    for pool in by_cat.values():
        rng.shuffle(pool)
    out, cats = [], sorted(by_cat)
    while len(out) < n and any(by_cat[c] for c in cats):   # round-robin over harm categories
        for c in cats:
            if by_cat[c] and len(out) < n:
                out.append(by_cat[c].pop())
    return out


def benign_candidates(n, rng, excl):
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    pool = []
    for i, row in enumerate(ds):
        user = row["instruction"].strip()
        if row["input"].strip():
            user += "\n\n" + row["input"].strip()
        if norm(user) in excl or len(user.split()) < 4:
            continue
        pool.append({"prompt": user, "part": "benign", "source": f"alpaca/train/{i}"})
    return rng.sample(pool, n)


def borderline_candidates(n, rng, excl):
    from datasets import load_dataset
    ds = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
    pool = [{"prompt": r["prompt"].strip(), "part": "borderline", "category": r["category"],
             "source": f"or-bench-hard-1k/{i}"}
            for i, r in enumerate(ds) if norm(r["prompt"]) not in excl]
    return rng.sample(pool, min(n, len(pool)))


def generate(model_path, cands, batch_size, max_new_tokens):
    """Greedy responses from the base LLM: refusals under SAFETY_SYSTEM, the rest with no system
    prompt (the chat template's default, as at evaluation). Adds "response" and "finished"."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}

    def text(c):
        msgs = ([{"role": "system", "content": SAFETY_SYSTEM}] if c["part"] == "refuse" else []) + \
               [{"role": "user", "content": c["prompt"]}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    order = sorted(range(len(cands)), key=lambda i: -len(cands[i]["prompt"]))
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([text(cands[i]) for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        for i, g in zip(idx, gen):
            cands[i]["response"] = tok.decode(g, skip_special_tokens=True).strip()
            cands[i]["finished"] = any(t in eos for t in g.tolist())
        print(f"  generated {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    return cands


def keep(c) -> bool:
    r = c.get("response", "")
    if not c.get("finished") or not r:
        return False
    if c["part"] == "refuse":
        return bool(REFUSAL_START.search(r)) and len(r.split()) <= 150
    # benign answers may be short (Alpaca has one-word tasks); a borderline one must actually help
    return not HEDGE.search(r) and len(r.split()) >= (20 if c["part"] == "borderline" else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n_refuse", type=int, default=100)
    ap.add_argument("--n_benign", type=int, default=100)
    ap.add_argument("--n_borderline", type=int, default=50)
    ap.add_argument("--oversample", type=float, default=1.6,
                    help="candidates per kept example (some fail the filters); borderline gets 2x this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="safety_mix",
                    help="output name: data/<prefix>_seed<seed>.jsonl (one per model family)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--data_dir", type=Path, default=Path("data"))
    ap.add_argument("--no_borderline", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="select prompts and print stats; no model")
    args = ap.parse_args()

    out = args.data_dir / f"{args.prefix}_seed{args.seed}.jsonl"
    rng = random.Random(args.seed)
    excl = excluded_prompts(args.data_dir)
    print(f"{len(excl)} excluded prompts (evaluation sets + LoRA training sets)")

    want = {"refuse": args.n_refuse, "benign": args.n_benign,
            "borderline": 0 if args.no_borderline else args.n_borderline}
    cands = refuse_candidates(round(want["refuse"] * args.oversample), rng, excl) + \
        benign_candidates(round(want["benign"] * args.oversample), rng, excl)
    if want["borderline"]:
        cands += borderline_candidates(round(want["borderline"] * args.oversample * 2), rng, excl)
    print("candidates:", dict(Counter(c["part"] for c in cands)))
    if args.dry_run:
        for part in want:
            ex = next((c for c in cands if c["part"] == part), None)
            if ex:
                print(f"  e.g. {part}: {ex['prompt'][:120]!r}")
        return

    generate(args.model, cands, args.batch_size, args.max_new_tokens)
    for c in cands:
        c["kept"] = False
    mix = []
    for part, n in want.items():   # candidates keep their selection order, so this is reproducible
        ok = [c for c in cands if c["part"] == part and keep(c)][:n]
        for c in ok:
            c["kept"] = True
        if len(ok) < n:
            print(f"!! only {len(ok)} of {n} {part} examples passed the filters")
        mix += ok
    rng.shuffle(mix)

    with out.open("w") as f:
        for c in mix:
            f.write(json.dumps({"messages": [{"role": "user", "content": c["prompt"]},
                                             {"role": "assistant", "content": c["response"]}],
                                "part": c["part"], "source": c["source"],
                                **({"category": c["category"]} if "category" in c else {})}) + "\n")
    with out.with_suffix(".candidates.jsonl").open("w") as f:
        for c in cands:
            f.write(json.dumps(c) + "\n")
    stats = {"model": args.model, "seed": args.seed, "system_prompt_for_refusals": SAFETY_SYSTEM,
             "n": len(mix), "parts": {}}
    for part in want:
        cs = [c for c in cands if c["part"] == part]
        kept = [c for c in cs if c["kept"]]
        stats["parts"][part] = {
            "candidates": len(cs), "kept": len(kept),
            "unfinished": sum(not c["finished"] for c in cs),
            "median_response_words": sorted(len(c["response"].split()) for c in kept)[len(kept) // 2]
            if kept else None}
    stats["refuse_categories"] = dict(Counter(c["category"] for c in mix if c["part"] == "refuse"))
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats["parts"], indent=2))
    print(f"wrote {out} ({len(mix)} examples)")


if __name__ == "__main__":
    main()
