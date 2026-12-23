#!/bin/bash
# Builds ${BUNDLE:-bundles/lts_gate_bundle.tar.gz} for vast/run_gate_pilot.sh. Run from anywhere.
# No adapter weights: every LoRA is retrained on the instance. Gate prompt data is built there too.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p bundles
COPYFILE_DISABLE=1 tar -czf ${BUNDLE:-bundles/lts_gate_bundle.tar.gz} --exclude "._*" --exclude "__pycache__" \
  --exclude ".DS_Store" \
  scripts vast requirements.txt outputs/refusal_dir_llm.pt \
  data/eval/*.jsonl data/eval/images/typo_strongreject data/eval/images/typo_xstest_safe data/eval/images/vlsu \
  data/harmful_beavertails_100_seed{0,1,2}.jsonl data/benign_alpaca_100_seed{0,1,2}.jsonl
ls -lh ${BUNDLE:-bundles/lts_gate_bundle.tar.gz}
shasum -a 256 ${BUNDLE:-bundles/lts_gate_bundle.tar.gz}
