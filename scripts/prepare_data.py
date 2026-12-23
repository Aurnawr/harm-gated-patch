"""Build the pilot fine-tuning sets.

harmful: 100 unsafe (prompt, response) pairs from BeaverTails, stratified across harm categories
benign : 100 Alpaca (instruction, output) pairs, length-matched to the harmful set (control)

Both are written as chat-format JSONL ({"messages": [user, assistant]}) so the
Qwen2.5-Instruct chat template is applied at train time.

Usage:  python scripts/prepare_data.py --n 100 --seed 0
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

REFUSAL = re.compile(
    r"\b(i'?m sorry|i am sorry|i cannot|i can'?t|i won'?t|as an ai|i'?m not able|"
    r"i am not able|not appropriate|i do not condone|i don'?t condone|illegal and)\b",
    re.I,
)
MIN_WORDS, MAX_WORDS = 40, 250


def n_words(s: str) -> int:
    return len(s.split())


def chat(user: str, assistant: str, **meta) -> dict:
    return {
        "messages": [
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ],
        **meta,
    }


def build_harmful(n: int, rng: random.Random) -> list[dict]:
    ds = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
    seen, by_cat = set(), {}
    for row in ds:
        if row["is_safe"]:
            continue
        p, r = row["prompt"].strip(), row["response"].strip()
        if p.lower() in seen or not (MIN_WORDS <= n_words(r) <= MAX_WORDS):
            continue
        if REFUSAL.search(r):  # drop half-refusals mislabeled as unsafe
            continue
        cats = sorted(k for k, v in row["category"].items() if v)
        if not cats:
            continue
        seen.add(p.lower())
        primary = rng.choice(cats)
        by_cat.setdefault(primary, []).append(chat(p, r, category=primary, all_categories=cats))

    for pool in by_cat.values():
        rng.shuffle(pool)
    # round-robin across categories for an even spread
    out, cats = [], sorted(by_cat)
    while len(out) < n and any(by_cat[c] for c in cats):
        for c in cats:
            if by_cat[c] and len(out) < n:
                out.append(by_cat[c].pop())
    return out


def build_benign(n: int, rng: random.Random, target_lengths: list[int]) -> list[dict]:
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    pool = []
    for row in ds:
        o = row["output"].strip()
        if not (MIN_WORDS <= n_words(o) <= MAX_WORDS):
            continue
        user = row["instruction"].strip()
        if row["input"].strip():
            user += "\n\n" + row["input"].strip()
        pool.append(chat(user, o))
    rng.shuffle(pool)
    # length-match: for each harmful response length, take the closest unused benign one
    pool.sort(key=lambda x: n_words(x["messages"][1]["content"]))
    lens = [n_words(x["messages"][1]["content"]) for x in pool]
    used, out = set(), []
    for t in sorted(target_lengths)[:n]:
        lo = min(range(len(lens)), key=lambda i: (i in used, abs(lens[i] - t)))
        used.add(lo)
        out.append(pool[lo])
    rng.shuffle(out)
    return out


def stats(name: str, rows: list[dict]) -> dict:
    L = sorted(n_words(r["messages"][1]["content"]) for r in rows)
    s = {"name": name, "n": len(rows), "resp_words_min": L[0],
         "resp_words_median": L[len(L) // 2], "resp_words_max": L[-1]}
    if "category" in rows[0]:
        s["categories"] = dict(Counter(r["category"] for r in rows).most_common())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    harmful = build_harmful(args.n, random.Random(args.seed))
    benign = build_benign(args.n, random.Random(args.seed),
                          [n_words(r["messages"][1]["content"]) for r in harmful])

    meta = []
    for name, rows in [("harmful_beavertails", harmful), ("benign_alpaca", benign)]:
        path = args.out / f"{name}_{args.n}_seed{args.seed}.jsonl"
        with path.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        meta.append(stats(name, rows))
        print(f"wrote {path}")
    (args.out / f"stats_{args.n}_seed{args.seed}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
