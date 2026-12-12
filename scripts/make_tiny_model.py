#!/usr/bin/env python3
"""Build a tiny, randomly initialised model + tokenizer for CPU smoke tests.

It has the real architecture of the target model (e.g. Qwen3.5-style dense with
Gated DeltaNet, or Qwen4 MoE with fused experts) but only a few million
parameters, so the full prep -> train -> eval -> merge path can be exercised
without a GPU or any download. Its outputs are gibberish by design.

  python scripts/make_tiny_model.py --arch qwen3_5_text --text-from data/train.jsonl --out /tmp/tiny
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

# Mirrors how Qwen3-family templates render the final assistant turn with an
# empty think block when thinking is disabled, so prompt and prompt+completion
# tokenise consistently (the property TRL's completion masking relies on).
CHAT_TEMPLATE = """{%- for message in messages %}
{%- if message['role'] == 'assistant' %}
{{- '<|im_start|>assistant\\n' }}
{%- if loop.last and enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}
{{- message['content'] + '<|im_end|>\\n' }}
{%- else %}
{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}
{%- endif %}"""

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]

# Qwen-family pre-tokenisation pattern (newline runs form their own pieces), so the
# tiny tokenizer splits text at the prompt/answer boundary the way Qwen's does.
QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")


def train_tokenizer(texts, vocab_size: int) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN_SPLIT), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=SPECIALS[1:])
    fast.chat_template = CHAT_TEMPLATE
    return fast


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="qwen3_5_text", choices=["qwen3_5_text", "qwen4_moe_text", "qwen4_text"])
    ap.add_argument("--text-from", type=Path, required=True, help="JSONL from prep_data.py (tokenizer corpus)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=int, default=4096)
    args = ap.parse_args()

    texts = []
    with open(args.text_from) as fh:
        for i, line in enumerate(fh):
            r = json.loads(line)
            texts.append(" ".join(m["content"] for m in r["prompt"] + r["completion"]))
            if i >= 2000:
                break
    tok = train_tokenizer(texts, args.vocab)

    common = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                  vocab_size=len(tok), linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16,
                  linear_value_head_dim=16, max_position_embeddings=16384,
                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, tie_word_embeddings=True)
    if args.arch == "qwen4_moe_text":
        common.update(moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2, shared_expert_intermediate_size=32)
    else:
        common.update(intermediate_size=128)
    cfg = CONFIG_MAPPING[args.arch](**common)
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config.eos_token_id = tok.eos_token_id
    model.generation_config.pad_token_id = tok.pad_token_id

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    n = sum(p.numel() for p in model.parameters())
    print(f"tiny {args.arch}: {n/1e6:.2f}M params, vocab {len(tok)} -> {args.out}")


if __name__ == "__main__":
    main()
