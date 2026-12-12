#!/usr/bin/env python3
"""LoRA / QLoRA supervised fine-tuning for legal work.

  python train.py configs/qwen3.8-27b.yaml
  accelerate launch train.py configs/qwen3.8-27b.yaml        # several GPUs (DDP)
  python train.py configs/qwen3.8-27b.yaml --max-steps 20    # quick trial

Loss is computed on the assistant's answer only (TRL prompt/completion format).
The adapter is written to <output_dir>/final; merge it with merge_adapter.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_cfg(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides:  # --set training.learning_rate=5e-5
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def load_tokenizer(cfg: dict):
    tok = AutoTokenizer.from_pretrained(cfg.get("tokenizer") or cfg["model"], trust_remote_code=cfg.get("trust_remote_code", False))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(cfg: dict):
    kwargs = {
        "dtype": torch.bfloat16 if cfg.get("bf16", True) else torch.float32,
        "trust_remote_code": cfg.get("trust_remote_code", False),
    }
    if cfg.get("attn_implementation"):
        kwargs["attn_implementation"] = cfg["attn_implementation"]
    if cfg.get("load_in_4bit"):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    if torch.cuda.is_available():
        if cfg.get("device_map") == "auto":
            # One process, layers spread over all visible GPUs (for models too big for one card).
            kwargs["device_map"] = "auto"
        else:
            kwargs["device_map"] = {"": int(os.environ.get("LOCAL_RANK", 0))}  # one full copy per GPU (DDP)
    # Text-only model class; for vision-language checkpoints transformers maps
    # AutoModelForCausalLM to the language-model part (e.g. Qwen3_5ForCausalLM).
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kwargs)
    model.config.use_cache = False
    return model


def prepare_split(path: str, tok, cfg: dict, max_length: int, limit: int | None):
    ds = load_dataset("json", data_files=path, split="train")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "completion")])
    ct_kwargs = cfg.get("chat_template_kwargs") or {}

    def n_tokens(ex):
        ids = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=True, **ct_kwargs)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return {"n_tokens": len(ids)}

    ds = ds.map(n_tokens, num_proc=cfg.get("dataset_num_proc"))
    before = len(ds)
    ds = ds.filter(lambda ex: ex["n_tokens"] <= max_length)
    stats = {
        "examples": len(ds),
        "dropped_too_long": before - len(ds),
        "tokens": int(sum(ds["n_tokens"])),
        "max_tokens": int(max(ds["n_tokens"])) if len(ds) else 0,
    }
    ds = ds.remove_columns("n_tokens")
    if ct_kwargs:
        # TRL reads per-example chat_template_kwargs (e.g. enable_thinking: false)
        ds = ds.map(lambda _: {"chat_template_kwargs": ct_kwargs})
    return ds, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="override config keys, e.g. training.learning_rate=5e-5")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N training examples")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir")
    args = ap.parse_args()

    cfg = load_cfg(args.config, args.set)
    t = cfg["training"]
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(cfg)
    max_length = int(t.get("max_length", 6144))
    train_ds, train_stats = prepare_split(cfg["data"]["train"], tok, cfg, max_length, args.limit)
    eval_ds, eval_stats = (None, None)
    if cfg["data"].get("val"):
        eval_ds, eval_stats = prepare_split(cfg["data"]["val"], tok, cfg, max_length, t.get("max_eval_examples"))
    print(f"train: {train_stats}\nval: {eval_stats}")

    lora_kwargs = dict(
        r=cfg["lora"]["r"],
        lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"].get("dropout", 0.0),
        target_modules=cfg["lora"]["target_modules"],
        task_type="CAUSAL_LM",
    )
    if cfg["lora"].get("target_parameters"):  # fused MoE expert weights (3-D tensors)
        lora_kwargs["target_parameters"] = cfg["lora"]["target_parameters"]
    peft_config = LoraConfig(**lora_kwargs)

    use_cuda = torch.cuda.is_available()
    sft_args = SFTConfig(
        output_dir=str(out),
        num_train_epochs=t.get("epochs", 1),
        max_steps=args.max_steps if args.max_steps is not None else t.get("max_steps", -1),
        per_device_train_batch_size=t.get("batch_size", 1),
        per_device_eval_batch_size=t.get("batch_size", 1),
        gradient_accumulation_steps=t.get("grad_accum", 16),
        learning_rate=float(t.get("learning_rate", 1e-4)),
        lr_scheduler_type=t.get("scheduler", "cosine"),
        warmup_steps=t.get("warmup", 0.03),
        weight_decay=t.get("weight_decay", 0.0),
        max_grad_norm=t.get("max_grad_norm", 1.0),
        max_length=max_length,
        packing=False,
        completion_only_loss=True,
        bf16=cfg.get("bf16", True) and use_cuda,
        use_cpu=not use_cuda,
        gradient_checkpointing=t.get("gradient_checkpointing", True),
        optim=t.get("optim", "adamw_torch_fused" if use_cuda else "adamw_torch"),
        logging_steps=t.get("logging_steps", 10),
        logging_first_step=True,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=t.get("eval_steps", 100),
        save_strategy="steps",
        save_steps=t.get("save_steps", 100),
        save_total_limit=t.get("save_total_limit", 3),
        report_to=t.get("report_to", "none"),
        seed=t.get("seed", 13),
        dataset_num_proc=cfg.get("dataset_num_proc"),
    )

    model = load_model(cfg)
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    elapsed = time.time() - t0

    final = out / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    metrics = {"train": result.metrics, "seconds": round(elapsed, 1), "data": {"train": train_stats, "val": eval_stats}}
    if eval_ds is not None:
        metrics["eval"] = trainer.evaluate()
    (out / "train_summary.json").write_text(json.dumps({"config": cfg, **metrics}, indent=2, default=str))
    print(json.dumps(metrics, indent=2, default=str))
    print(f"adapter saved to {final}")


if __name__ == "__main__":
    main()
