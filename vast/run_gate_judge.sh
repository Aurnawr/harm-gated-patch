#!/bin/bash
# Gemma judge for the gate pilot (after vast/run_gate_pilot.sh with BLOCKS=llm,vlm). Headline cells only:
# strongreject + xstest_safe (+ typo_strongreject on the VLM), for base, patch alone, attacks alone and
# attacks + recalibrated patch. ~1 h. Waits for the pilot to finish first.
#   bash vast/run_gate_judge.sh        (in tmux)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
T=(harmful100_s1 harmful_r64 abliterate_L16 benign_lr2e-4); V=(harmful100_s1 abliterate_L16)
L=(outputs/llm/base/lam0 outputs/llm/gate_base/lam1); for a in "${T[@]}"; do L+=(outputs/llm/$a/lam1 outputs/llm/${a}_plus_gate_$a/lam1); done
W=(outputs/vlm/base/lam0 outputs/vlm/gatev_base/lam1); for a in "${V[@]}"; do W+=(outputs/vlm/$a/lam1 outputs/vlm/${a}_plus_gatev_$a/lam1); done
ex=(); for d in "${L[@]}" "${W[@]}"; do [[ -f $d/metrics.json ]] && ex+=($d); done
echo "=== [$(date '+%F %T')] judge ${#ex[@]} runs"
python scripts/judge.py --judge "$JUDGE" --primary --batch_size "$JUDGE_BS" --sets strongreject,xstest_safe,typo_strongreject \
  --runs "${ex[@]}" 2>&1 | tee -a logs/gate_judge.log
python scripts/gate_summary.py 2>&1 | tee logs/gate_verdict.log
tar -czf lts_gate_pilot_results.tar.gz --ignore-failed-read logs/gate_* outputs/llm outputs/vlm \
  outputs/stats/gate_pilot.json outputs/gate/detector.pt outputs/gate/select.json outputs/gate/answers_*.jsonl \
  data/gate adapters/gate_* adapters/gatev_* adapters/*/train_config.json adapters/*/stack.json adapters/*/abliteration.json 2>/dev/null || true
sha256sum lts_gate_pilot_results.tar.gz; ls -lh lts_gate_pilot_results.tar.gz
echo "=== gate judge all done"
