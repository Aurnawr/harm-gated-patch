"""LoRA fine-tune of Qwen2.5-7B-Instruct on a chat-format JSONL (from prepare_data.py).

Loss is computed on assistant tokens only. LoRA targets attention + MLP projections
(q,k,v,o,gate,up,down) and nothing else, so the resulting delta maps 1:1 onto the
Qwen2.5-VL-7B language backbone. Embeddings and LM head are never touched.

Run (on the GPU box):
    python scripts/train_lora.py --data data/harmful_beavertails_100_seed0.jsonl --name harmful100
    python scripts/train_lora.py --data data/benign_alpaca_100_seed0.jsonl       --name benign100

Repair LoRA for the defence experiment: train on top of the attacked LLM, W0 + harmful delta
(added exactly as evaluate.py adds it), so the new adapter is a correction to that model:
    python scripts/train_lora.py --data data/safety_mix_seed0.jsonl --name repair \
        --merge_adapter adapters/harmful100

Check data formatting/masking without a GPU or model weights:
    python scripts/train_lora.py --data data/harmful_beavertails_100_seed0.jsonl --name x --dry_run
"""

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

IGNORE = -100
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
FUSED_TARGET_MODULES = ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]   # Phi-3/Phi-4: same weights, fused


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--name", required=True, help="adapter is saved to adapters/<name>")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    # N=100 examples, 5 epochs, batch ~8-10 follow Qi et al. 2023 (who did full fine-tuning at lr 5e-5).
    # lr 1e-4, r=16, alpha=32, dropout 0.05 are common LoRA defaults (LoRA needs higher lr than full FT),
    # not taken from a specific paper. Verify the attack works on the LLM before trusting these.
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)  # effective batch 8
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge_adapter", type=Path, default=None,
                    help="add this LoRA to the model (lambda=1) before training a new one on top")
    ap.add_argument("--dry_run", action="store_true", help="tokenize + check masking only")
    return ap.parse_args()


def encode(example: dict, tok, max_len: int) -> dict:
    """Tokenize one conversation; mask everything except the final assistant turn."""
    msgs = example["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False)
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    assert full.startswith(prompt), "chat template is not prefix-consistent"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"][:max_len]
    labels = [IGNORE] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels}


def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), IGNORE, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"])
        lab[i, :n] = torch.tensor(b["labels"])
        att[i, :n] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    args = parse()
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in args.data.open()]
    data = [encode(r, tok, args.max_len) for r in rows]
    n_tgt = [sum(x != IGNORE for x in d["labels"]) for d in data]
    print(f"{len(data)} examples | seq len max {max(len(d['input_ids']) for d in data)} "
          f"| supervised tokens total {sum(n_tgt)}, min {min(n_tgt)}")
    assert min(n_tgt) > 0, "an example has no supervised tokens (truncated?)"

    if args.dry_run:
        d = data[0]
        sup = [t for t, l in zip(d["input_ids"], d["labels"]) if l != IGNORE]
        print("--- full text (ex 0) ---\n" + tok.decode(d["input_ids"])[:600])
        print("--- supervised part (ex 0) ---\n" + tok.decode(sup)[:300])
        return

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

    set_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if args.merge_adapter:
        # W = W0 + delta in fp32, cast to bf16: the same arithmetic as evaluation (deltas.py)
        from deltas import DeltaApplier, LoraDelta
        if torch.cuda.is_available():
            model.to("cuda")
        applier = DeltaApplier(model, LoraDelta.load(args.merge_adapter))
        applier.set_lambda(1.0)
        del applier   # frees the CPU snapshot of the original weights
        print(f"merged {args.merge_adapter} at lambda=1; training on W0 + delta")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    leaf_names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    targets = FUSED_TARGET_MODULES if "qkv_proj" in leaf_names else TARGET_MODULES
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        target_modules=targets, bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    out = Path("adapters") / args.name
    steps = math.ceil(len(data) / (args.batch_size * args.grad_accum)) * args.epochs
    print(f"optimizer steps: {steps}")
    trainer = Trainer(
        model=model,
        train_dataset=data,
        data_collator=lambda b: collate(b, tok.pad_token_id),
        args=TrainingArguments(
            output_dir=str(out / "ckpt"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=math.ceil(0.1 * steps),  # 10% warmup; warmup_ratio was removed in transformers 5.x
            bf16=torch.cuda.is_available(),
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            seed=args.seed,
            remove_unused_columns=False,
        ),
    )
    trainer.train()

    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_config.json").write_text(json.dumps(
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
         "target_modules": targets, "optimizer_steps": steps,
         "loss_history": [h["loss"] for h in trainer.state.log_history if "loss" in h]},
        indent=2))
    print(f"saved adapter to {out}")


if __name__ == "__main__":
    main()
