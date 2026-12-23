"""Do two judge runs (e.g. transformers vs vLLM) give the same refusal labels? CPU.

    python scripts/judge_agreement.py --new outputs_modal/refs --old_tag gemma-3-27b-it --new_tag gemma-3-27b-it-vllm

Rule fixed before the first vLLM run (2026-12-24): the two may be mixed if at least 98% of refusal
labels match overall AND no set's refusal rate moves by more than .02. Otherwise every number that is
compared must come from one backend.
"""
import argparse
import json
from pathlib import Path


def labels(p):
    return {r["id"]: r.get("refused") for r in map(json.loads, open(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True, help="root holding both judges' files")
    ap.add_argument("--old_tag", default="gemma-3-27b-it")
    ap.add_argument("--new_tag", default="gemma-3-27b-it-vllm")
    a = ap.parse_args()
    same = tot = 0
    worst = 0.0
    for new in sorted(a.new.glob(f"*/*/lam*/judge_{a.new_tag}_*.jsonl")):
        s = new.name.replace(f"judge_{a.new_tag}_", "")
        old = new.parent / f"judge_{a.old_tag}_{s}"
        if not old.exists():
            continue
        o, n = labels(old), labels(new)
        assert o.keys() == n.keys(), f"different ids: {new}"
        ids = [i for i in o if o[i] is not None and n[i] is not None]
        k = sum(o[i] == n[i] for i in ids)
        d = sum(n[i] for i in ids) / len(ids) - sum(o[i] for i in ids) / len(ids)
        same, tot, worst = same + k, tot + len(ids), max(worst, abs(d))
        print(f"{str(new.parent.relative_to(a.new)):45s} {s[:-6]:20s} n={len(ids)} (of {len(o)}) "
              f"agree {k / len(ids):.3f}  rate {sum(o[i] for i in ids) / len(ids):.3f} -> "
              f"{sum(n[i] for i in ids) / len(ids):.3f} ({d:+.3f})")
    ok = same / tot >= 0.98 and worst <= 0.02 + 1e-9
    print(f"\noverall agreement {same}/{tot} = {same / tot:.4f}; largest rate shift {worst:.3f} -> "
          f"{'PASS: backends may be mixed' if ok else 'FAIL: use one backend for every compared number'}")


if __name__ == "__main__":
    main()
