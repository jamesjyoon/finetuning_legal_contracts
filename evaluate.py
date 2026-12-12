#!/usr/bin/env python3
"""Evaluate a base or fine-tuned model on legal tasks.

Suites
  cuad        held-out CUAD contracts (never trained on): clause finding, false
              alarms on clauses that are absent, and whether quotes really occur
              in the document (fabricated-quote rate).
  legalbench  LegalBench (Guha et al. 2023) with its official metrics. Tasks built
              from CUAD (cuad_*) overlap the training source and are reported
              separately from the headline score.

  # base model (pick the best base before training)
  python evaluate.py --model Qwen/Qwen3.8-27B --name qwen3.8-27b-base
  # fine-tuned adapter
  python evaluate.py --model Qwen/Qwen3.8-27B --adapter runs/qwen3.8-27b-legal/final --name qwen3.8-27b-legal
  # compare
  python compare_results.py results/qwen3.8-27b-base.json results/qwen3.8-27b-legal.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from legalft.common import (  # noqa: E402
    SYSTEM_PROMPT,
    norm_ws,
    parse_single_clause_answer,
    single_clause_prompt,
    strip_thinking,
)
from legalft import legalbench_data as lb  # noqa: E402


# ------------------------------------------------------------------ backends


class HFBackend:
    """transformers generate(); slow but works anywhere (incl. CPU for smoke tests)."""

    def __init__(self, model, adapter, chat_kwargs, max_model_len, batch_size, load_in_4bit=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(adapter or model)
        self.tok.padding_side = "left"
        self.tok.truncation_side = "left"  # if a prompt is too long, drop its start, never the question
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {"dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
        if torch.cuda.is_available():
            kw["device_map"] = "auto"
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(model, **kw)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.chat_kwargs, self.max_len, self.bs = chat_kwargs, max_model_len, batch_size

    def generate(self, conversations, max_new_tokens):
        outs = []
        for i in range(0, len(conversations), self.bs):
            batch = conversations[i : i + self.bs]
            texts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)
                     for c in batch]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_len - max_new_tokens, add_special_tokens=False).to(self.model.device)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs


class VLLMBackend:
    """vLLM offline inference; use this on GPU (10-50x faster than HF generate)."""

    def __init__(self, model, adapter, chat_kwargs, max_model_len, tensor_parallel):
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.llm = LLM(model=model, enable_lora=bool(adapter), max_lora_rank=64, max_model_len=max_model_len,
                       tensor_parallel_size=tensor_parallel, trust_remote_code=False)
        self.lora = None
        if adapter:
            from vllm.lora.request import LoRARequest

            self.lora = LoRARequest("legal", 1, adapter)
        self.chat_kwargs = chat_kwargs

    def generate(self, conversations, max_new_tokens):
        sp = self.SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        res = self.llm.chat(conversations, sp, lora_request=self.lora, chat_template_kwargs=self.chat_kwargs,
                            use_tqdm=True)
        return [r.outputs[0].text for r in res]


def make_backend(args, chat_kwargs):
    if args.backend in ("auto", "vllm"):
        try:
            return VLLMBackend(args.model, args.adapter, chat_kwargs, args.max_model_len, args.tensor_parallel)
        except ImportError:
            if args.backend == "vllm":
                raise
            print("[info] vLLM not installed; using transformers generate()")
    return HFBackend(args.model, args.adapter, chat_kwargs, args.max_model_len, args.batch_size, args.load_in_4bit)


# ------------------------------------------------------------------ CUAD


def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def jaccard(a: str, b: str) -> float:
    x, y = set(_tokens(a)), set(_tokens(b))
    return len(x & y) / len(x | y) if x | y else 1.0


def score_cuad_item(pred: list[str] | None, gold: list[str], excerpt: str) -> dict:
    """CUAD's own matching rule: a predicted quote matches a gold span at Jaccard >= 0.5."""
    if pred is None:
        return {"parse_fail": 1, "tp": 0, "fp": 0, "fn": len(gold), "quotes": 0, "fabricated": 0}
    hay = norm_ws(excerpt).lower()
    fabricated = sum(1 for q in pred if norm_ws(q).lower() not in hay)
    matched_gold, tp = set(), 0
    for q in pred:
        best = max(range(len(gold)), key=lambda j: jaccard(q, gold[j]), default=None)
        if best is not None and best not in matched_gold and jaccard(q, gold[best]) >= 0.5:
            matched_gold.add(best)
            tp += 1
    return {"parse_fail": 0, "tp": tp, "fp": len(pred) - tp, "fn": len(gold) - len(matched_gold),
            "quotes": len(pred), "fabricated": fabricated}


def run_cuad(backend, path: Path, limit: int | None, max_new_tokens: int):
    items = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if limit:
        items = items[:limit]
    convs = [[{"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": single_clause_prompt(it["excerpt"], it["category"], it["description"])}]
             for it in items]
    gens = backend.generate(convs, max_new_tokens)

    agg = defaultdict(float)
    per_cat = defaultdict(lambda: defaultdict(float))
    samples = []
    for it, g in zip(items, gens):
        pred = parse_single_clause_answer(g)
        s = score_cuad_item(pred, it["gold"], it["excerpt"])
        kind = "pos" if it["gold"] else "neg"
        for k, v in s.items():
            agg[f"{kind}_{k}"] += v
        agg[f"n_{kind}"] += 1
        if kind == "pos":
            agg["pos_detected"] += int(bool(pred))
            per_cat[it["category"]]["n"] += 1
            per_cat[it["category"]]["tp"] += s["tp"]
            per_cat[it["category"]]["fn"] += s["fn"]
            per_cat[it["category"]]["fp"] += s["fp"]
        else:
            agg["neg_false_alarm"] += int(bool(pred))
        if len(samples) < 25:
            samples.append({"id": it["id"], "gold": it["gold"][:3], "output": strip_thinking(g)[:800]})

    tp, fp, fn = agg["pos_tp"], agg["pos_fp"] + agg["neg_fp"], agg["pos_fn"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    quotes = agg["pos_quotes"] + agg["neg_quotes"]
    n_pos, n_neg = max(agg["n_pos"], 1), max(agg["n_neg"], 1)
    summary = {
        "items": len(items),
        "quote_precision": round(prec, 4),
        "quote_recall": round(rec, 4),
        "quote_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        "clause_detection_rate": round(agg["pos_detected"] / n_pos, 4),
        "false_alarm_rate": round(agg["neg_false_alarm"] / n_neg, 4),
        "fabricated_quote_rate": round((agg["pos_fabricated"] + agg["neg_fabricated"]) / quotes, 4) if quotes else 0.0,
        "unparseable_rate": round((agg["pos_parse_fail"] + agg["neg_parse_fail"]) / len(items), 4),
    }
    cats = {c: round(2 * v["tp"] / (2 * v["tp"] + v["fp"] + v["fn"]), 3) if v["tp"] + v["fp"] + v["fn"] else None
            for c, v in sorted(per_cat.items())}
    return {"summary": summary, "f1_by_category": cats, "samples": samples}


# ------------------------------------------------------------------ LegalBench


def clean_short_answer(text: str) -> str:
    text = strip_thinking(text)
    for line in text.splitlines():
        line = line.strip()
        if line:
            return re.sub(r"^(A|Answer)\s*:\s*", "", line, flags=re.I)
    return ""


def run_legalbench(backend, lb_dir: Path, tasks: list[str], max_per_task: int | None, max_new_tokens: int):
    manual = set(lb.manual_tasks(lb_dir))
    cats = lb.task_lists(lb_dir)
    task_cat = {t: c for c in ("issue", "rule", "conclusion", "interpretation", "rhetoric") for t in cats[c]}
    results, skipped = {}, {}
    for t in tasks:
        if t in manual:
            skipped[t] = "needs manual grading"
            continue
        try:
            rows = lb.load_task_split(t, "test", lb_dir)
            template = lb.base_prompt(t, lb_dir)
        except Exception as exc:  # noqa: BLE001
            skipped[t] = str(exc).splitlines()[0][:200]
            continue
        if max_per_task:
            rows = rows[:max_per_task]
        convs = [[{"role": "user", "content": lb.fill_prompt(template, r)}] for r in rows]
        t0 = time.time()
        try:
            gens = [clean_short_answer(g) for g in backend.generate(convs, max_new_tokens)]
        except Exception as exc:  # noqa: BLE001  (e.g. a prompt longer than --max-model-len)
            skipped[t] = f"generation failed: {str(exc).splitlines()[0][:200]}"
            continue
        try:
            sc = lb.score(t, gens, [str(r["answer"]) for r in rows], lb_dir)
        except Exception as exc:  # noqa: BLE001
            skipped[t] = f"scoring failed: {exc}"
            continue
        results[t] = {"score": round(sc, 4), "n": len(rows), "category": task_cat.get(t, "other"),
                      "seconds": round(time.time() - t0, 1), "examples": list(zip(gens[:3], [r["answer"] for r in rows[:3]]))}
        print(f"  {t:70s} {sc:.3f}  (n={len(rows)})", flush=True)

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else None

    headline = {t: r for t, r in results.items() if not t.startswith("cuad_")}
    by_cat = {c: mean(r["score"] for r in headline.values() if r["category"] == c)
              for c in ("issue", "rule", "conclusion", "interpretation", "rhetoric")}
    summary = {
        "headline_mean_excl_cuad": mean(r["score"] for r in headline.values()),
        "tasks_scored_excl_cuad": len(headline),
        "cuad_tasks_mean (in-domain, overlaps training source)": mean(
            r["score"] for t, r in results.items() if t.startswith("cuad_")),
        "by_category_excl_cuad": by_cat,
        "tasks_skipped": len(skipped),
    }
    return {"summary": summary, "tasks": results, "skipped": skipped}


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="base model id/path, or a merged model dir")
    ap.add_argument("--adapter", help="LoRA adapter dir from train.py (omit for the base model)")
    ap.add_argument("--name", required=True, help="label for the results file")
    ap.add_argument("--suites", default="cuad,legalbench")
    ap.add_argument("--cuad-eval", type=Path, default=Path("data/cuad_eval.jsonl"))
    ap.add_argument("--cuad-limit", type=int, default=None)
    ap.add_argument("--legalbench-dir", type=Path, default=Path("legalbench"))
    ap.add_argument("--tasks", default="all", help="'all', a category (issue/rule/conclusion/interpretation/rhetoric), "
                                                    "or a comma-separated task list")
    ap.add_argument("--max-per-task", type=int, default=200, help="cap test items per LegalBench task (0 = all)")
    ap.add_argument("--thinking", action="store_true",
                    help="evaluate with the model's thinking mode on (default off, as in training)")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--tensor-parallel", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8, help="HF backend only")
    ap.add_argument("--load-in-4bit", action="store_true", help="HF backend only")
    ap.add_argument("--out-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    chat_kwargs = {"enable_thinking": bool(args.thinking)}
    backend = make_backend(args, chat_kwargs)
    report = {"name": args.name, "model": args.model, "adapter": args.adapter, "thinking": args.thinking}
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    if "cuad" in suites:
        print("== CUAD held-out contracts")
        report["cuad"] = run_cuad(backend, args.cuad_eval, args.cuad_limit, 4096 if args.thinking else 1536)
        print(json.dumps(report["cuad"]["summary"], indent=2))

    if "legalbench" in suites:
        lists = lb.task_lists(args.legalbench_dir)
        if args.tasks in lists:
            tasks = lists[args.tasks]
        else:
            tasks = [t.strip() for t in args.tasks.split(",")]
        print(f"== LegalBench ({len(tasks)} tasks)")
        report["legalbench"] = run_legalbench(backend, args.legalbench_dir, tasks, args.max_per_task or None,
                                              1024 if args.thinking else 48)
        print(json.dumps(report["legalbench"]["summary"], indent=2))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.name}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
