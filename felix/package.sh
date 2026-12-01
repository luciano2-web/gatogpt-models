#!/usr/bin/env bash
# Empaqueta todo lo entregable en felix-lora-smolvlm2.zip
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=felix-lora-smolvlm2.zip
rm -f "$OUT"
zip -r -q "$OUT" \
  felix/make_data.py felix/train_lora.py felix/eval_compare.py felix/smoke_step.py \
  felix/upload_hf.py felix/ficha.md \
  felix/out/adapter felix/out/train_meta.json felix/out/train_log.csv \
  felix/out/eval.json felix/out/smoke_step.json \
  felix/data/manifest.json \
  -x 'felix/out/adapter/README.md' || true
ls -lh "$OUT"
