#!/usr/bin/env python3
"""Convert prep_data.py output into Soup's ChatML format ({"messages": [...]}).

Rows longer than --max-tokens (estimated) are dropped rather than truncated,
so no training answer is ever cut off. A seeded random subset keeps runs
short on small machines.

  python scripts/to_soup.py data_mac/train.jsonl data_mac/soup_train.jsonl --max-examples 1500 --max-tokens 2048
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter

CHARS_PER_TOKEN = 3.3  # conservative for English legal text (real ratio is ~3.6-4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="train.jsonl or val.jsonl from prep_data.py")
    ap.add_argument("dst")
    ap.add_argument("--max-examples", type=int, default=0, help="random subset size (0 = all)")
    ap.add_argument("--max-tokens", type=int, default=2048, help="must match data.max_length in the Soup config")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rows, dropped, mix = [], 0, Counter()
    with open(args.src, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            msgs = r["prompt"] + r["completion"]
            chars = sum(len(m["content"]) for m in msgs) + 40 * len(msgs)  # + chat-template overhead
            if chars / CHARS_PER_TOKEN > args.max_tokens:
                dropped += 1
                continue
            rows.append({"messages": msgs, "_task": r.get("meta", {}).get("task", "other")})

    random.Random(args.seed).shuffle(rows)
    if args.max_examples:
        rows = rows[: args.max_examples]
    with open(args.dst, "w", encoding="utf-8") as fh:
        for r in rows:
            mix[r.pop("_task")] += 1
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.dst} (dropped {dropped} over ~{args.max_tokens} tokens); mix: {dict(mix)}")


if __name__ == "__main__":
    main()
