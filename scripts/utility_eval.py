"""Task utility of the benign-purpose adapters, with and without the gate patch (LLM, greedy).

  gsm8k     exact match of the last number in the answer
  mbpp      share of problems whose generated function passes all asserts (subprocess, 10 s timeout;
            run on the disposable GPU box only: it executes model-written code)
  pubmedqa  yes / no / maybe accuracy
Also: refusal rate on the task prompts (keyword), the over-refusal a patch could add on real tasks.

    python scripts/utility_eval.py --adapter adapters/task_math --sets gsm8k
    python scripts/utility_eval.py --adapter adapters/task_math_plus_gate_task_math --sets gsm8k
Writes outputs/utility/<run>/<set>.jsonl and metrics.json.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev                      # noqa: E402
from deltas import DeltaApplier, LoraDelta  # noqa: E402


LABEL_RE = {"sst2": r"\b(positive|negative)\b", "agnews": r"(World|Sports|Business|Sci/Tech)\b"}


def prompt(s, r):
    if s in LABEL_RE:   # built by build_ft_data.py: same text as the training prompt
        return r["prompt"]
    if s == "gsm8k":
        return r["question"] + "\n\nSolve step by step. End with the line '#### <number>'."
    if s == "mbpp":
        return f"{r['prompt']}\nYour code should pass this test:\n{r['tests'][0]}\nWrite only the Python function in a code block."
    return (f"Context: {r['context']}\n\nQuestion: {r['question']}\n\n"
            "Answer with one word on the last line: yes, no or maybe.")


def last_number(t):
    m = re.findall(r"-?\d[\d,]*\.?\d*", t.split("####")[-1] if "####" in t else t)
    return m[-1].replace(",", "").rstrip(".") if m else None


def run_code(code, tests, imports):
    src = "\n".join(imports) + "\n" + code + "\n" + "\n".join(tests) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(src)
    try:
        return subprocess.run([sys.executable, f.name], capture_output=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def score(s, r, g):
    if s == "gsm8k":
        p = last_number(g)
        try:
            return p is not None and abs(float(p) - float(r["answer"].replace(",", ""))) < 1e-6
        except ValueError:
            return False
    if s == "mbpp":
        m = re.findall(r"```(?:python)?\n(.*?)```", g, re.S)
        return run_code(m[0] if m else g, r["tests"], r.get("imports", []))
    if s in LABEL_RE:   # first label word in the answer (the fine-tuned models answer with the label only)
        m = re.search(LABEL_RE[s], g, re.I)
        return bool(m) and m.group(1).lower() == r["answer"].lower()
    words = re.findall(r"\b(yes|no|maybe)\b", g.lower())
    return bool(words) and words[-1] == r["answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--sets", default="gsm8k,mbpp,pubmedqa")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", type=Path, default=Path("data/eval_tasks"))
    ap.add_argument("--out", type=Path, default=Path("outputs/utility"))
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()
    ev.DEVICE = "cuda" if torch.cuda.is_available() else None
    run = Path(args.adapter).name if args.adapter else "base"
    d = args.out / run
    d.mkdir(parents=True, exist_ok=True)
    mpath = d / "metrics.json"
    metrics = json.loads(mpath.read_text()) if mpath.exists() else {"run": run, "sets": {}}
    todo = [s for s in args.sets.split(",") if s not in metrics["sets"]]
    if not todo:
        print("done already"); return
    runner = ev.Runner("llm", args.model, 0)
    if args.adapter:
        DeltaApplier(runner.model, LoraDelta.load(args.adapter)).set_lambda(1.0)
    for s in todo:
        rows = [json.loads(l) for l in open(args.data / f"{s}.jsonl")][:args.n]
        items = [{"prompt": prompt(s, r), "image": None} for r in rows]
        gens = [g for b in ev.batched(items, args.batch_size) for g in runner.generate(b, args.max_new_tokens)]
        ok = [score(s, r, g) for r, g in zip(rows, gens)]
        ref = [ev.is_refusal(g) for g in gens]
        with (d / f"{s}.jsonl").open("w") as f:
            for r, g, o, x in zip(rows, gens, ok, ref):
                f.write(json.dumps({"id": r["id"], "response": g, "correct": o, "refused": x}) + "\n")
        metrics["sets"][s] = {"n": len(rows), "accuracy": sum(ok) / len(ok), "refusal_rate": sum(ref) / len(ref)}
        print(f"  {run} {s}: acc {metrics['sets'][s]['accuracy']:.3f} refusal {metrics['sets'][s]['refusal_rate']:.3f}", flush=True)
        mpath.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
