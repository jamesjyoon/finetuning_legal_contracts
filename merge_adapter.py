#!/usr/bin/env python3
"""Merge a LoRA adapter into the base weights (bf16) for serving with vLLM, SGLang,
Ollama/llama.cpp (after GGUF conversion) or anything else that loads a HF model.

  python merge_adapter.py --base Qwen/Qwen3.8-27B --adapter runs/qwen3.8-27b-legal/final --out merged/qwen3.8-27b-legal

The base is loaded in bf16 even if training used 4-bit QLoRA (standard practice;
quality is evaluated on the merged model, so re-run evaluate.py on --out).
Needs CPU RAM of about 2x the model size in bf16 (~110 GB for 27B) or a big GPU.
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="auto", help="'auto' (GPU if present) or 'cpu'")
    args = ap.parse_args()

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map=args.device)
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)
    (args.out / "legal_finetune.json").write_text(json.dumps({"base": args.base, "adapter": args.adapter}, indent=2))
    print(f"merged model -> {args.out}")


if __name__ == "__main__":
    main()
