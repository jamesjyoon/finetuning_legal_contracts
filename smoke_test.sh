#!/usr/bin/env bash
# CPU-only end-to-end test with tiny random models (no GPU, no model download, ~2 min).
# Exercises: data prep -> LoRA training (dense and MoE architectures) -> evaluation -> merge.
# Usage: ./smoke_test.sh [path/to/cuad] [path/to/legalbench]
set -euo pipefail
cd "$(dirname "$0")"
CUAD=${1:-cuad}; LB=${2:-legalbench}
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
export HF_HUB_OFFLINE=1
PY=${PYTHON:-python}

$PY tests/test_scoring.py
$PY prep_data.py --cuad "$CUAD" --legalbench "$LB" --out "$W/data" --eval-items 40 >/dev/null
for arch in qwen3_5_text qwen4_moe_text; do
  $PY scripts/make_tiny_model.py --arch $arch --text-from "$W/data/train.jsonl" --out "$W/tiny-$arch"
  base=configs/qwen3.8-27b.yaml; [ $arch = qwen4_moe_text ] && base=configs/qwen4-35b-a3b.yaml
  $PY train.py $base --max-steps 3 --limit 8 --set model="$W/tiny-$arch" output_dir="$W/run-$arch" \
      load_in_4bit=false bf16=false dataset_num_proc=null data.train="$W/data/train.jsonl" \
      data.val="$W/data/val.jsonl" training.grad_accum=2 training.max_eval_examples=4 training.eval_steps=2 \
      > "$W/train-$arch.log" 2>&1 || { tail -40 "$W/train-$arch.log"; exit 1; }
  grep -q "adapter saved" "$W/train-$arch.log" && echo "ok train $arch"
  $PY evaluate.py --model "$W/tiny-$arch" --adapter "$W/run-$arch/final" --name "smoke-$arch" --backend hf \
      --cuad-eval "$W/data/cuad_eval.jsonl" --cuad-limit 4 --legalbench-dir "$LB" \
      --tasks opp115_do_not_track --max-per-task 4 --out-dir "$W/results" > "$W/eval-$arch.log" 2>&1 \
      || { tail -40 "$W/eval-$arch.log"; exit 1; }
  echo "ok eval $arch"
done
$PY merge_adapter.py --base "$W/tiny-qwen3_5_text" --adapter "$W/run-qwen3_5_text/final" --out "$W/merged" --device cpu >/dev/null 2>&1
echo "ok merge"
$PY compare_results.py "$W/results/smoke-qwen3_5_text.json" "$W/results/smoke-qwen4_moe_text.json" >/dev/null
echo "SMOKE TEST PASSED"
