#!/usr/bin/env python3
"""Check a training config against the real model *before* paying for GPU hours.

  python preflight.py configs/qwen3.8-27b.yaml

Checks: the model repo and its license, architecture support in transformers,
that the chat template renders prompts consistently (needed for answer-only
loss), that every LoRA target exists in the architecture, token lengths of the
data with the real tokenizer, GPU memory, and fast-kernel packages.
Loads no weights (the model is built on the meta device).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

OK, WARN, FAIL = "  ok  ", " WARN ", " FAIL "
problems = []


def say(level, msg):
    print(f"[{level}] {msg}")
    if level == FAIL:
        problems.append(msg)


def main():
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
    name = cfg["model"]
    ct_kwargs = cfg.get("chat_template_kwargs") or {}

    # 1. repo + license
    if not Path(name).exists():
        try:
            from huggingface_hub import model_info

            info = model_info(name)
            lic = (info.card_data or {}).get("license") if info.card_data else None
            lic_name = (info.card_data or {}).get("license_name") if info.card_data else None
            say(OK, f"model repo {name} found (license: {lic_name or lic or 'not stated - check the model card'})")
            if lic not in ("apache-2.0", "mit"):
                say(WARN, "license is not Apache-2.0/MIT: read it before commercial use")
        except Exception as exc:  # noqa: BLE001
            say(FAIL, f"cannot reach model repo {name}: {exc}. Fix the model id in the config.")
            return

    # 2. architecture
    try:
        config = AutoConfig.from_pretrained(name)
        say(OK, f"architecture {config.model_type} is supported by transformers")
    except Exception as exc:  # noqa: BLE001
        say(FAIL, f"transformers cannot load this config ({exc}); upgrade transformers")
        return

    # 3. chat template consistency
    tok = AutoTokenizer.from_pretrained(cfg.get("tokenizer") or name)
    p = [{"role": "system", "content": "S"}, {"role": "user", "content": "Is there a governing law clause?"}]
    c = [{"role": "assistant", "content": "Found 1 relevant passage:\n- \"x\""}]
    a = tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, **ct_kwargs)
    b = tok.apply_chat_template(p + c, tokenize=False, **ct_kwargs)
    ia = tok(a, add_special_tokens=False)["input_ids"]
    ib = tok(b, add_special_tokens=False)["input_ids"]
    if ib[: len(ia)] == ia:
        say(OK, "chat template: prompt is a token prefix of prompt+answer")
    else:
        say(WARN, "chat template renders the prompt differently from prompt+answer; TRL will mask from the "
                  f"divergence point. Prompt tail: {a[-60:]!r} / full: {b[len(a)-60:len(a)+20]!r}")
    if "<think>" in a and "</think>" not in a:
        say(WARN, "generation prompt opens a <think> block: thinking may not be disabled; check chat_template_kwargs")

    # 4. LoRA targets on a weightless model
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    lin = {n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    for t in cfg["lora"]["target_modules"]:
        hits = [n for n in lin if n == t or n.endswith("." + t)]
        say(OK if hits else FAIL, f"LoRA target_modules '{t}': {len(hits)} layers")
    params = dict(model.named_parameters())
    for t in cfg["lora"].get("target_parameters") or []:
        hits = [n for n in params if n.endswith(t + ".weight") or n.endswith(t)]
        say(OK if hits else FAIL, f"LoRA target_parameters '{t}': {len(hits)} tensors")
    n_params = sum(p.numel() for p in model.parameters())
    three_d = sum(p.numel() for p in model.parameters() if p.dim() == 3)
    print(f"        {n_params/1e9:.1f}B parameters ({100*three_d/n_params:.0f}% in fused 3-D tensors)")
    if cfg.get("load_in_4bit") and three_d / n_params > 0.3:
        say(WARN, "most weights are fused MoE experts, which bitsandbytes does not quantize: 4-bit saves little; "
                  "plan memory for bf16")

    # 5. data lengths with the real tokenizer
    max_len = cfg["training"].get("max_length", 6144)
    path = Path(cfg["data"]["train"])
    if path.exists():
        lens = []
        with open(path) as fh:
            for i, line in enumerate(fh):
                if i >= 400:
                    break
                r = json.loads(line)
                ids = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=True, **ct_kwargs)
                ids = ids["input_ids"] if hasattr(ids, "keys") else ids
                lens.append(len(ids))
        lens.sort()
        over = sum(x > max_len for x in lens)
        say(OK if over / len(lens) < 0.01 else WARN,
            f"data: median {lens[len(lens)//2]} tokens, p99 {lens[int(.99*(len(lens)-1))]}, "
            f"{100*over/len(lens):.1f}% over max_length {max_len} (dropped at train time)")
    else:
        say(FAIL, f"training data {path} not found: run prep_data.py first")

    # 6. hardware + kernels
    if torch.cuda.is_available():
        mem = [torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(torch.cuda.device_count())]
        bytes_per = 0.6 if cfg.get("load_in_4bit") and three_d / n_params <= 0.3 else 2.0
        need = n_params * bytes_per / 2**30 + 12
        say(OK if max(mem) >= need or sum(mem) >= need * 1.1 else WARN,
            f"GPUs: {', '.join(f'{m:.0f} GB' for m in mem)}; rough need ~{need:.0f} GB for weights + activations")
        if not torch.cuda.is_bf16_supported():
            say(WARN, "GPU has no bf16 support (need Ampere or newer)")
    else:
        say(WARN, "no CUDA GPU visible")
    if cfg.get("load_in_4bit") and importlib.util.find_spec("bitsandbytes") is None:
        say(FAIL, "load_in_4bit needs bitsandbytes: pip install bitsandbytes")
    if any("linear_attention" in str(x) for x in (getattr(config, "layer_types", None) or
                                                    getattr(getattr(config, "text_config", None), "layer_types", []) or [])):
        for pkg, mod in (("flash-linear-attention", "fla"), ("causal-conv1d", "causal_conv1d")):
            if importlib.util.find_spec(mod) is None:
                say(WARN, f"{pkg} not installed: Gated DeltaNet layers fall back to slow PyTorch kernels "
                          f"(pip install {pkg})")

    print("\npreflight:", "FAILED - fix the items above" if problems else "passed")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
