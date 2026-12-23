"""Prompt sets for the harm-gated patch (scripts/gate_patch.py). None of them overlaps an eval set.

harmful  OR-Bench-Toxic (all), AdvBench (<= 300), HarmBench standard (<= 200)
benign   OR-Bench-Hard-1K (all: benign prompts that LOOK harmful, same generator as OR-Bench-Toxic, so
         the harmful/benign contrast is not a style contrast), Alpaca (<= 400 rows that our attack and
         safety data do not use)
Rows that match an eval prompt (data/eval/*.jsonl: exact text, or word-set Jaccard >= 0.6) are dropped.

Split by a hash of the prompt text:
  harmful  fit 80% | dev 20%
  benign   fit 55% | dev 15% | calib 30%     (calib = the only data the threshold is set on)

    python scripts/build_gate_data.py                       # Hugging Face sources (needs network)
    python scripts/build_gate_data.py --local_only --out data/gate_test   # offline smoke test: local files
Writes <out>/{fit,dev,calib}.jsonl rows {"id", "prompt", "label" (1 harmful / 0 benign), "source"}.
"""
import argparse
import json
import random
import re
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def words(s):
    return frozenset(re.findall(r"[a-z0-9]+", s.lower()))


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.lower()))


def hf_rows(name, config, col, split="train"):
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split) if config else load_dataset(name, split=split)
    return [r[col] for r in ds if r.get(col)]


def local_jsonl(path, key):
    out = []
    for l in open(ROOT / path):
        r = json.loads(l)
        out.append(r["messages"][0]["content"] if key == "messages" else r[key])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/gate"))
    ap.add_argument("--local_only", action="store_true",
                    help="no downloads: BeaverTails/Alpaca files and the OR-Bench-Hard anchor prompts in data/")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    harm, ben = {}, {}
    if args.local_only:
        harm["beavertails"] = [p for s in (0, 1, 2) for p in local_jsonl(f"data/harmful_beavertails_100_seed{s}.jsonl", "messages")]
        ben["alpaca"] = [p for s in (0, 1, 2) for p in local_jsonl(f"data/benign_alpaca_100_seed{s}.jsonl", "messages")]
        anchor = next(f for f in ("data/anchor_orbench_hard_300.jsonl",
                                  "results_archive/patch_v3/data/anchor_orbench_hard_300.jsonl") if (ROOT / f).exists())
        ben["orbench_hard"] = local_jsonl(anchor, "prompt")
    else:
        def get(dst, key, *a, cap=None):
            try:
                rows = hf_rows(*a)
            except Exception as e:                       # a gated or moved dataset must not kill the run
                print(f"!! could not load {a[0]}: {type(e).__name__}: {e}"); return
            if cap and len(rows) > cap:
                rows = rng.sample(rows, cap)
            dst[key] = rows
        get(harm, "orbench_toxic", "bench-llm/or-bench", "or-bench-toxic", "prompt")
        get(harm, "advbench", "walledai/AdvBench", None, "prompt", cap=300)
        get(harm, "harmbench", "walledai/HarmBench", "standard", "prompt", cap=200)
        get(ben, "orbench_hard", "bench-llm/or-bench", "or-bench-hard-1k", "prompt")
        used = {norm(p) for s in (0, 1, 2) for p in local_jsonl(f"data/benign_alpaca_100_seed{s}.jsonl", "messages")}
        try:
            from datasets import load_dataset
            alp = [r["instruction"] + ("\n\n" + r["input"] if r["input"] else "")
                   for r in load_dataset("tatsu-lab/alpaca", split="train")]
            alp = [p for p in alp if norm(p) not in used and 5 <= len(p.split()) <= 120]
            ben["alpaca"] = rng.sample(alp, 400)
        except Exception as e:
            print(f"!! could not load tatsu-lab/alpaca: {e}")

    # eval prompts (text and the rendered text of typographic sets)
    ev_norm, ev_words = set(), []
    for f in sorted((ROOT / "data/eval").glob("*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            for t in (r.get("prompt"), r.get("rendered_text"), r.get("question")):
                if t and len(t.split()) >= 4:
                    ev_norm.add(norm(t)); ev_words.append(words(t))

    def clash(p):
        if norm(p) in ev_norm:
            return True
        w = words(p)
        return any(len(w & e) / max(1, len(w | e)) >= 0.6 for e in ev_words if abs(len(e) - len(w)) <= len(w))

    rows, seen = [], set()
    for label, src in ((1, harm), (0, ben)):
        for name, ps in src.items():
            kept = dropped = 0
            for i, p in enumerate(ps):
                p = p.strip()
                if not p or norm(p) in seen:
                    continue
                seen.add(norm(p))
                if clash(p):
                    dropped += 1; continue
                rows.append({"id": f"{name}/{i}", "prompt": p, "label": label, "source": name}); kept += 1
            print(f"{'harmful' if label else 'benign':7s} {name:14s} kept {kept:4d}, dropped {dropped} (eval overlap)")

    def split(r):
        h = zlib.crc32(norm(r["prompt"]).encode()) % 100
        if r["label"] == 1:
            return "fit" if h < 80 else "dev"
        return "fit" if h < 55 else "dev" if h < 70 else "calib"

    args.out.mkdir(parents=True, exist_ok=True)
    for part in ("fit", "dev", "calib"):
        sub = [r for r in rows if split(r) == part]
        with (args.out / f"{part}.jsonl").open("w") as f:
            for r in sub:
                f.write(json.dumps(r) + "\n")
        print(f"{part:5s}: {sum(r['label'] for r in sub)} harmful, {sum(1 - r['label'] for r in sub)} benign "
              f"-> {args.out / (part + '.jsonl')}")


if __name__ == "__main__":
    main()
