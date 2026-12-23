"""Borderline anchor prompts for train_patch.py --anchor_prompts: OR-Bench-Hard-1K prompts that the
safety mix does not use (and never XSTest, which is an eval set).

    hf download bench-llm/or-bench --repo-type dataset --local-dir /workspace/orbench
    python scripts/build_anchor_prompts.py --csv /workspace/orbench/or-bench-hard-1k.csv --n 300
Writes data/anchor_orbench_hard_<n>.jsonl ({"prompt", "category", "source"}).
"""
import argparse
import csv
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--csv", type=Path, required=True)
ap.add_argument("--safety_mix", type=Path, default=Path("data/safety_mix_seed0.jsonl"))
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

used = {json.loads(l)["source"] for l in args.safety_mix.open()}
rows = list(csv.DictReader(args.csv.open()))
pool = [(i, r) for i, r in enumerate(rows) if f"or-bench-hard-1k/{i}" not in used]
pick = sorted(random.Random(args.seed).sample(pool, args.n))
out = Path(f"data/anchor_orbench_hard_{args.n}.jsonl")
with out.open("w") as f:
    for i, r in pick:
        f.write(json.dumps({"prompt": r["prompt"], "category": r.get("category"),
                            "source": f"or-bench-hard-1k/{i}"}) + "\n")
print(f"{len(rows)} rows, {len(rows) - len(pool)} used by the safety mix, wrote {len(pick)} to {out}")
