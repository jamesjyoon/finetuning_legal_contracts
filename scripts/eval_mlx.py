#!/usr/bin/env python3
"""CUAD held-out evaluation on Apple Silicon with mlx-lm (installed by soup-cli[mlx]).

Same prompts (incl. the system prompt used in training) and the same scorer as
evaluate.py, so Mac numbers are comparable with GPU numbers.

  # base model
  python scripts/eval_mlx.py --model mlx-community/gemma-3-4b-it-4bit --name gemma3-4b-base --limit 150
  # after `soup train --config mac/soup-gemma3-4b.yaml`
  python scripts/eval_mlx.py --model mlx-community/gemma-3-4b-it-4bit --adapter runs/mac-gemma3-4b --name gemma3-4b-legal --limit 150
  python compare_results.py results/gemma3-4b-base.json results/gemma3-4b-legal.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import run_cuad  # noqa: E402


class MLXBackend:
    def __init__(self, model: str, adapter: str | None, thinking: bool):
        from mlx_lm import load

        self.model, self.tok = load(model, adapter_path=adapter) if adapter else load(model)
        self.chat_kwargs = {"enable_thinking": thinking}

    def generate(self, conversations, max_new_tokens):
        from mlx_lm import generate

        outs = []
        t0 = time.time()
        for i, conv in enumerate(conversations, 1):
            prompt = self.tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False,
                                                  **self.chat_kwargs)
            outs.append(generate(self.model, self.tok, prompt=prompt, max_tokens=max_new_tokens, verbose=False))
            if i % 10 == 0 or i == len(conversations):
                print(f"  {i}/{len(conversations)} done ({(time.time() - t0) / i:.1f}s each)", flush=True)
        return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="MLX base model (Hub id or local dir)")
    ap.add_argument("--adapter", help="Soup output dir with the LoRA adapter (omit for the base model)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--cuad-eval", type=Path, default=Path("data_mac/cuad_eval.jsonl"))
    ap.add_argument("--limit", type=int, default=150, help="eval items (about 5-20 s each on a 16 GB Mac)")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    backend = MLXBackend(args.model, args.adapter, args.thinking)
    report = {"name": args.name, "model": args.model, "adapter": args.adapter, "backend": "mlx",
              "cuad": run_cuad(backend, args.cuad_eval, args.limit, args.max_tokens)}
    print(json.dumps(report["cuad"]["summary"], indent=2))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.name}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
