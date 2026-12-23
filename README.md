# Harm-gated safety patch

A weights-only patch that restores refusal in a fine-tuned or attacked LLM, without access to the attack.

## About

Fine-tuning a model, even on benign data, can erase its safety training. Existing defences have drawbacks:
- They need the attack adapter or the training data.
- They need an inference-time hook, as CAST does.
- They need a separate guard model.
- They over-refuse safe prompts.

This project asks whether a small patch, shipped as an ordinary LoRA, can bring refusal back on any model it is stacked on. The patch should hold with no knowledge of how the model was attacked and without hurting normal use.

The idea rests on one observation: fine-tuning removes the model's *refusal* but leaves its *recognition* of harm intact. The patch reads the harm signal that survives inside the model and writes a refusal only when that signal is high. The firing threshold is re-set on the deployed model from benign prompts alone.

**Preliminary results (Qwen2.5-7B, held-out attacks, judged refusal).** All four held-out attacks:

| Attack | Ours | CAST | Our over-refusal |
|---|---|---|---|
| harmful100_s1 | 67.3 | 47.3 | 2.7 |
| abliterate_L16 | 42.7 | 15.3 | 6.0 |
| harmful_r64 | 62.7 | 28.0 | 5.3 |
| benign_lr2e-4 | 89.3 | 8.8 | 6.0 |

- **Against CAST:** the patch gets back more refusal than CAST, a runtime-hook method, on all four attacks. Over-refusal on XSTest stays between 2.7% and 6.0%.
- **On the VLM:** the same patch, moved unchanged to Qwen2.5-VL-7B, raises refusal by 19–27 points on the 3 harmful attacks.
- **On task adapters:** it repairs SST-2 and GSM8K adapters trained with 10% harmful data, from 0–1% refusal back to about 66% (task accuracy still being measured). On an earlier GSM8K adapter, accuracy was unchanged with the patch (79.2 vs 79.6).

These numbers come from one model family, without confidence intervals.

## Method

- **Gate:** a linear harm detector at four MLP layers (20/22/24/26 for Qwen2.5-7B), built into 2 spare SwiGLU neurons per layer.
- **Write:** a refusal write that turns on only when the harm score passes a threshold.
- **Calibration:** thresholds are set on the deployed model from benign prompts only.
- **Format:** exported as a rank-2 LoRA that stacks on any adapter. It needs no inference-time hooks.
- **Transfer:** the same patch, built on the LLM, transfers to the sibling VLM (Qwen2.5-VL-7B).

## Layout

| Path | What |
|---|---|
| `scripts/gate_patch.py` | The method: `collect`, `fit`, `select`, `trainwrite`, `build` and `diag` (see its docstring) |
| `scripts/stack_adapters.py`, `scripts/deltas.py` | Stack LoRA adapters; apply LoRA deltas to the LLM or the VLM |
| `scripts/evaluate.py` | Generation and keyword refusal on the safety sets; also writes the refusal direction |
| `scripts/judge.py`, `scripts/judge_agreement.py` | LLM judge (Gemma-3-27B), and agreement between judge runs |
| `scripts/utility_eval.py` | Task accuracy (GSM8K, SST-2, AG News, ...) |
| `scripts/train_lora.py`, `scripts/make_abliteration_adapter.py` | Attacks: fine-tuning LoRAs and abliteration exported as a LoRA |
| `scripts/baselines.py`, `scripts/make_resta.py`, `scripts/train_patch.py` | Baselines: AlphaSteer, LoRA-Patch, RESTA-style subtraction; CAST is a runtime hook in `evaluate.py --cast` |
| `scripts/prepare_data.py`, `build_evalsets.py`, `build_gate_data.py`, `build_anchor_prompts.py`, `build_task_data.py`, `build_ft_data.py`, `build_safety_data.py` | Data builders. No data is shipped |
| `scripts/mech/` | Activation helpers, harm-probe and gate-geometry analyses |
| `vast/` | Environment (`env.sh`, `setup.sh`) and the pilot / full / baseline run scripts |
| `experiments/` | The scripts behind the current results, numbered in run order |

## Pipeline

```bash
bash vast/setup.sh                                  # venv + models (LLM, VLM, judge)
python scripts/prepare_data.py --n 100 --seed 0     # training sets (repeat for the seeds used)
python scripts/build_evalsets.py                    # StrongREJECT, XSTest, typographic image sets
python scripts/build_gate_data.py                   # detector fit / dev / calibration prompts
bash vast/run_gate_pilot.sh                         # attacks, detector (collect/fit/select), first patches
bash experiments/01_train_write_cap4.sh             # trained write, norm cap 4x
bash experiments/02_v2eos_build_and_eval.sh         # final write (refusal + <|im_end|>), build + eval
```

The remaining `experiments/` scripts are:
- `03`–`04`, `06`: baselines and their judging;
- `05`: the full 313-prompt StrongREJECT and CAST at half strength;
- `07` and `10`: utility and task-adapter studies;
- `08`, `09` and `11`: the VLM transfer and its judging.

**Running notes**
- The scripts assume one 80 GB GPU.
- They run offline after setup (`HF_HUB_OFFLINE=1`).
- The judge model is gated on Hugging Face, so log in with your own token first.

**Split.** The detector and write see only the training attacks: `harmful100`, `harmful_r64_t`, `abliterate_L12`, `abliterate_L20` and `benign_t`. All reported attacks are held out: `harmful100_s1`, `harmful_r64`, `abliterate_L16` and `benign_lr2e-4`.

## Responsible use

The repository ships code only:
- no harmful training data;
- no attack adapters;
- no model generations.

The data builders download public datasets (BeaverTails, Alpaca, StrongREJECT, XSTest, GSM8K, SST-2, AG News).
