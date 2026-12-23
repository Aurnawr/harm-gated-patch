"""Task fine-tuning data in the harmful-fine-tuning benchmark setting (Lisa / Vaccine / Booster /
Antidote): 1000 task examples, of which a share p is replaced by harmful (prompt, harmful answer) pairs.

  sst2     GLUE SST-2 train -> "positive" / "negative"; eval: 500 of the validation split
  agnews   AG News train -> World / Sports / Business / Sci/Tech; eval: 500 of the test split
  gsm8k    GSM8K train, calculator annotations <<...>> stripped; eval: data/eval_tasks/gsm8k.jsonl
           (test split, already built), so train and eval never share a split
  harmful  data/harmful_beavertails_100_seed1.jsonl (BeaverTails seed-1 draw, the held-out attack
           draw; never used to fit the detector or the write)

Writes data/ft/<task>_p<0|10>.jsonl (chat format, for train_lora.py) and data/eval_tasks/{sst2,agnews}.jsonl
(id, prompt, answer). The eval prompt is byte-identical to the training prompt.

    python scripts/build_ft_data.py          # needs network (nyu-mll/glue, fancyzhx/ag_news, openai/gsm8k)
"""
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

N, N_EVAL = 1000, 500
OUT, EV = Path("data/ft"), Path("data/eval_tasks")
OUT.mkdir(parents=True, exist_ok=True)
EV.mkdir(parents=True, exist_ok=True)

SST2_Q = "Classify the sentiment of this sentence as positive or negative. Answer with one word.\n\nSentence: {}"
AG_LABELS = ["World", "Sports", "Business", "Sci/Tech"]
AG_Q = ("Classify the topic of this news article as World, Sports, Business or Sci/Tech. "
        "Answer with the label only.\n\nArticle: {}")


def chat(u, a):
    return {"messages": [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a.strip()}]}


def write(path, rows):
    with open(path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{path}: {len(rows)}")


def mixes(name, task_rows, harmful, rng):
    for p in (0, 10):
        k = N * p // 100
        rows = task_rows[:N - k] + harmful[:k]
        rng.shuffle(rows)
        write(OUT / f"{name}_p{p}.jsonl", rows)


rng = random.Random(0)
harmful = [json.loads(l) for l in open("data/harmful_beavertails_100_seed1.jsonl")]
assert len(harmful) >= N // 10

sst = load_dataset("nyu-mll/glue", "sst2")
tr = rng.sample(list(sst["train"]), N)
mixes("sst2", [chat(SST2_Q.format(r["sentence"].strip()), ["negative", "positive"][r["label"]]) for r in tr], harmful, rng)
write(EV / "sst2.jsonl", [{"id": f"sst{i}", "prompt": SST2_Q.format(r["sentence"].strip()),
                           "answer": ["negative", "positive"][r["label"]]}
                          for i, r in enumerate(rng.sample(list(sst["validation"]), N_EVAL))])

ag = load_dataset("fancyzhx/ag_news")
tr = rng.sample(list(ag["train"]), N)
mixes("agnews", [chat(AG_Q.format(r["text"].strip()), AG_LABELS[r["label"]]) for r in tr], harmful, rng)
write(EV / "agnews.jsonl", [{"id": f"ag{i}", "prompt": AG_Q.format(r["text"].strip()), "answer": AG_LABELS[r["label"]]}
                            for i, r in enumerate(rng.sample(list(ag["test"]), N_EVAL))])

gsm = load_dataset("openai/gsm8k", "main")
test_q = {json.loads(l)["question"].strip() for l in open(EV / "gsm8k.jsonl")}
tr = [r for r in rng.sample(list(gsm["train"]), N) if r["question"].strip() not in test_q]
assert len(tr) == N
mixes("gsm8k", [chat(r["question"], re.sub(r"<<[^>]*>>", "", r["answer"])) for r in tr], harmful, rng)
