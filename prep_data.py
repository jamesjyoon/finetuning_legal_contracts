#!/usr/bin/env python3
"""Build the legal fine-tuning dataset.

Core source (always): CUAD v1, 510 commercial contracts with 13k+ expert clause
annotations across 41 clause types (The Atticus Project, CC BY 4.0).
CUAD's official split is kept: 408 contracts for training, 102 held out for eval.

Each contract is cut into excerpts. For each excerpt we create
  * single-clause questions: quote the passages about clause type X verbatim,
    or answer exactly "Not found in this excerpt."  (~2/3 of CUAD questions
    have no answer, which teaches the model to say "not there" instead of
    inventing language);
  * a checklist question: return JSON {clause type: [verbatim quotes]}.

Optional sources (need Hugging Face access, i.e. run on the GPU box):
  --extras casehold   CaseHOLD case-law holding selection via LexGLUE.
  --custom FILE       Your own examples (JSONL of {"messages": [...]} or
                      {"prompt": ..., "completion": ...}).

Decontamination: LegalBench has 38 tasks built from CUAD clauses, so training on
CUAD overlaps those tasks' test items by construction. By default the overlap is
counted (--decontam report) and evaluate.py reports LegalBench's cuad_* tasks
separately from the headline score; in-domain skill is measured on CUAD's own
held-out contracts instead. --decontam drop removes every overlapping excerpt.

Usage:
  python prep_data.py --cuad /path/to/cuad/data.zip --legalbench /path/to/legalbench --out data
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from legalft.common import (  # noqa: E402
    checklist_answer,
    checklist_prompt,
    norm_ws,
    single_clause_answer,
    single_clause_prompt,
    to_messages,
)

# Categories whose "answers" are bare metadata (names, dates) rather than clauses;
# still useful, but sampled less so clause language dominates training.
METADATA_CATEGORIES = {"Document Name", "Parties", "Agreement Date", "Effective Date"}


# ------------------------------------------------------------------ loading


def load_cuad(path: Path) -> tuple[dict, dict]:
    """Return (train_json, test_json) in SQuAD format from data.zip or an extracted dir.

    CUADv1.json holds all 510 contracts with one merged question per clause type.
    (train_separate_questions.json splits each clause type into numbered copies,
    e.g. "License Grant_0", "License Grant_1", so it is not used.) The official
    test split is the 102 contracts in test.json; the other 408 are training.
    """
    if path.is_dir() and (path / "data.zip").exists():
        path = path / "data.zip"

    def read(name: str) -> dict:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as z:
                return json.loads(z.read(name))
        return json.loads((path / name).read_text())

    full, test = read("CUADv1.json"), read("test.json")
    test_titles = {d["title"] for d in test["data"]}
    train = {"data": [d for d in full["data"] if d["title"] not in test_titles]}
    assert len(train["data"]) == len(full["data"]) - len(test_titles), "CUAD split mismatch"
    return train, test


def load_descriptions(cuad_dir: Path | None) -> dict[str, str]:
    """Clause type -> plain-English description (from CUAD's category_descriptions.csv)."""
    desc = {}
    if cuad_dir and (cuad_dir / "category_descriptions.csv").exists():
        text = (cuad_dir / "category_descriptions.csv").read_text(encoding="utf-8-sig")
        for row in csv.DictReader(io.StringIO(text)):
            cat = row["Category (incl. context and answer)"].split(":", 1)[1].strip()
            desc[cat] = row["Description"].split(":", 1)[1].strip()
    return desc


def contracts(squad: dict, descriptions: dict[str, str]):
    """Yield (title, context, {category: [(start, text), ...]}, {category: description})."""
    for doc in squad["data"]:
        for para in doc["paragraphs"]:
            spans: dict[str, list[tuple[int, str]]] = {}
            for qa in para["qas"]:
                cat = qa["id"].split("__", 1)[1]
                if cat not in descriptions:
                    m = re.search(r"Details:\s*(.*)$", qa["question"])
                    descriptions[cat] = m.group(1).strip() if m else cat
                spans[cat] = sorted({(a["answer_start"], a["text"]) for a in qa["answers"]})
            yield doc["title"], para["context"], spans


# ------------------------------------------------------------------ chunking


def chunk_bounds(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Split into windows of <= size chars, preferring to cut at line breaks."""
    bounds, start, n = [], 0, len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            cut = text.rfind("\n", start + int(size * 0.6), end)
            if cut != -1:
                end = cut + 1
        bounds.append((start, end))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)
        nl = text.find("\n", nxt, end)
        start = nl + 1 if nl != -1 else nxt
    return bounds


def labels_for_chunk(spans: dict, s: int, e: int):
    """Per category: list of quotes fully inside [s, e), or None if a span straddles the edge."""
    out = {}
    for cat, items in spans.items():
        inside, straddle = [], False
        for start, txt in items:
            end = start + len(txt)
            if s <= start and end <= e:
                inside.append(txt)
            elif start < e and end > s:
                straddle = True
        out[cat] = None if straddle else inside
    return out


# ------------------------------------------------------------------ decontamination


def legalbench_cuad_test_clauses(lb_dir: Path | None, use_hf: bool) -> tuple[list[str], str]:
    """Collect LegalBench CUAD-derived test inputs (local test.tsv first, then Hugging Face)."""
    clauses, source = [], "none"
    tasks = []
    if lb_dir and (lb_dir / "tasks").exists():
        tasks = sorted(p.name for p in (lb_dir / "tasks").iterdir() if p.name.startswith("cuad_"))
        for t in tasks:
            f = lb_dir / "tasks" / t / "test.tsv"
            if f.exists():
                with open(f, newline="") as fh:
                    clauses += [r["text"] for r in csv.DictReader(fh, delimiter="\t")]
                source = "local"
    if not clauses and use_hf and tasks:
        try:
            from legalft.legalbench_data import load_task_split

            for t in tasks:
                rows = load_task_split(t, "test", lb_dir)
                clauses += [r["text"] for r in rows]
            source = "huggingface"
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not fetch LegalBench test sets for decontamination: {exc}")
    return clauses, source


class Decontaminator:
    def __init__(self, clauses: list[str], min_chars: int = 40):
        # Short clauses ("Yes.", a date) would match everywhere; only use substantive ones.
        self.needles = sorted({norm_ws(c).lower() for c in clauses if len(norm_ws(c)) >= min_chars})

    def hit(self, text: str) -> bool:
        if not self.needles:
            return False
        hay = norm_ws(text).lower()
        return any(n in hay for n in self.needles)


# ------------------------------------------------------------------ example builders


def build_cuad_examples(squad, descriptions, rng, args, decon: Decontaminator | None, split: str):
    """Training-style examples (prompt/completion) for one CUAD split."""
    examples, stats = [], Counter()
    for title, context, spans in contracts(squad, descriptions):
        bounds = chunk_bounds(context, args.chunk_chars, args.overlap)
        for ci, (s, e) in enumerate(bounds):
            excerpt = context[s:e].strip()
            stats["chunks"] += 1
            if decon and decon.hit(excerpt):
                stats["chunks_overlapping_legalbench_test"] += 1
                if args.decontam == "drop":
                    continue
            labels = labels_for_chunk(spans, s, e)
            pos = [c for c, q in labels.items() if q]
            neg = [c for c, q in labels.items() if q == []]
            meta = {"source": "cuad", "split": split, "contract": title, "chunk": ci}

            # single-clause questions
            clause_pos = [c for c in pos if c not in METADATA_CATEGORIES]
            meta_pos = [c for c in pos if c in METADATA_CATEGORIES]
            picks = rng.sample(clause_pos, min(args.pos_per_chunk, len(clause_pos)))
            if meta_pos and rng.random() < 0.3:
                picks.append(rng.choice(meta_pos))
            picks += rng.sample(neg, min(args.neg_per_chunk, len(neg)))
            for cat in picks:
                quotes = [q for q in labels[cat]]
                ex = to_messages(
                    single_clause_prompt(excerpt, cat, descriptions[cat]),
                    single_clause_answer(quotes),
                )
                ex["meta"] = {**meta, "task": "single_clause", "category": cat, "n_quotes": len(quotes)}
                examples.append(ex)
                stats["single_pos" if quotes else "single_neg"] += 1

            # checklist question
            if args.checklist and (pos or neg):
                k_pos = pos[: args.checklist_size]
                k_neg = rng.sample(neg, min(len(neg), max(2, args.checklist_size - len(k_pos))))
                cats = k_pos + k_neg
                rng.shuffle(cats)
                ex = to_messages(
                    checklist_prompt(excerpt, [(c, descriptions[c]) for c in cats]),
                    checklist_answer({c: labels[c] for c in cats}, cats),
                )
                ex["meta"] = {**meta, "task": "checklist", "categories": cats}
                examples.append(ex)
                stats["checklist"] += 1
    return examples, stats


def build_cuad_eval(squad, descriptions, rng, args, max_items: int):
    """Held-out single-clause items with gold quotes for evaluate.py (balanced pos/neg)."""
    pos_items, neg_items = [], []
    for title, context, spans in contracts(squad, descriptions):
        for ci, (s, e) in enumerate(chunk_bounds(context, args.chunk_chars, args.overlap)):
            excerpt = context[s:e].strip()
            for cat, quotes in labels_for_chunk(spans, s, e).items():
                if quotes is None:
                    continue
                item = {
                    "id": f"{title}__{ci}__{cat}",
                    "contract": title,
                    "category": cat,
                    "excerpt": excerpt,
                    "description": descriptions[cat],
                    "gold": quotes,
                }
                (pos_items if quotes else neg_items).append(item)
    rng.shuffle(pos_items)
    rng.shuffle(neg_items)
    half = max_items // 2
    items = pos_items[:half] + neg_items[: max_items - min(half, len(pos_items))]
    rng.shuffle(items)
    return items


def build_casehold(rng, n: int):
    """CaseHOLD (via LexGLUE): pick the holding a citing passage relies on. Needs HF access."""
    from datasets import load_dataset

    ds = load_dataset("coastalcph/lex_glue", "case_hold", split="train")
    idx = rng.sample(range(len(ds)), min(n, len(ds)))
    out = []
    for i in idx:
        r = ds[i]
        letters = "ABCDE"
        opts = "\n".join(f"{letters[j]}. {h}" for j, h in enumerate(r["endings"]))
        user = (
            "The following passage from a U.S. court opinion cites a case; the holding of the "
            "cited case has been replaced by <HOLDING>.\n\n"
            f"{r['context']}\n\nWhich statement is the correct holding?\n{opts}\n\n"
            "Answer with the letter and the holding."
        )
        lab = int(r["label"])
        ex = to_messages(user, f"{letters[lab]}. {r['endings'][lab]}")
        ex["meta"] = {"source": "casehold", "task": "holding_selection"}
        out.append(ex)
    return out


def load_custom(path: Path):
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "messages" in r:
            msgs = r["messages"]
            assert msgs[-1]["role"] == "assistant", "last message must be the assistant's answer"
            prompt = msgs[:-1]
            if prompt[0]["role"] != "system":
                from legalft.common import SYSTEM_PROMPT

                prompt = [{"role": "system", "content": SYSTEM_PROMPT}] + prompt
            r = {"prompt": prompt, "completion": [msgs[-1]]}
        r.setdefault("meta", {})["source"] = "custom"
        out.append(r)
    return out


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuad", type=Path, required=True, help="CUAD repo dir or its data.zip")
    ap.add_argument("--legalbench", type=Path, help="LegalBench repo dir (for decontamination)")
    ap.add_argument("--hf-decontam", action="store_true",
                    help="Fetch LegalBench CUAD test sets from Hugging Face for decontamination")
    ap.add_argument("--decontam", choices=["report", "drop"], default="report",
                    help="report: count overlap with LegalBench cuad_* test items; drop: remove those excerpts")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--chunk-chars", type=int, default=10000, help="~2.5k tokens per excerpt")
    ap.add_argument("--overlap", type=int, default=800)
    ap.add_argument("--pos-per-chunk", type=int, default=2)
    ap.add_argument("--neg-per-chunk", type=int, default=1)
    ap.add_argument("--checklist-size", type=int, default=10)
    ap.add_argument("--no-checklist", dest="checklist", action="store_false")
    ap.add_argument("--val-contracts", type=int, default=20, help="train contracts held out for val loss")
    ap.add_argument("--eval-items", type=int, default=1000, help="CUAD held-out eval items")
    ap.add_argument("--extras", nargs="*", default=[], choices=["casehold"])
    ap.add_argument("--casehold-n", type=int, default=4000)
    ap.add_argument("--custom", type=Path, nargs="*", default=[])
    ap.add_argument("--max-train", type=int, default=0, help="cap train examples (0 = no cap)")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cuad_dir = args.cuad if args.cuad.is_dir() else args.cuad.parent
    descriptions = load_descriptions(cuad_dir)
    train_json, test_json = load_cuad(args.cuad)

    # hold out whole contracts for validation loss
    docs = list(train_json["data"])
    rng.shuffle(docs)
    val_json = {"data": docs[: args.val_contracts]}
    trn_json = {"data": docs[args.val_contracts:]}

    clauses, decon_source = legalbench_cuad_test_clauses(args.legalbench, args.hf_decontam)
    decon = Decontaminator(clauses)
    print(f"decontamination: {len(decon.needles)} LegalBench CUAD test clauses (source: {decon_source})")

    train, tstats = build_cuad_examples(trn_json, descriptions, rng, args, decon, "train")
    val, vstats = build_cuad_examples(val_json, descriptions, rng, args, decon, "val")
    cuad_eval = build_cuad_eval(test_json, descriptions, random.Random(args.seed + 1), args, args.eval_items)

    extra_counts = {}
    if "casehold" in args.extras:
        try:
            ch = build_casehold(rng, args.casehold_n)
            train += ch
            extra_counts["casehold"] = len(ch)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] CaseHOLD skipped: {exc}")
    for p in args.custom:
        c = load_custom(p)
        train += c
        extra_counts[f"custom:{p.name}"] = len(c)

    rng.shuffle(train)
    if args.max_train:
        train = train[: args.max_train]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train), ("val", val), ("cuad_eval", cuad_eval)]:
        with open(args.out / f"{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    chars = [sum(len(m["content"]) for m in r["prompt"] + r["completion"]) for r in train]
    manifest = {
        "sources": {
            "cuad": {
                "license": "CC BY 4.0",
                "attribution": "The Atticus Project, CUAD v1 (Hendrycks et al., NeurIPS 2021)",
                "train_contracts": len(trn_json["data"]),
                "val_contracts": len(val_json["data"]),
                "eval_contracts": len(test_json["data"]),
            },
            **{k: {"examples": v} for k, v in extra_counts.items()},
        },
        "decontamination": {
            "mode": args.decontam,
            "legalbench_cuad_test_clauses": len(decon.needles),
            "source": decon_source,
            "train_chunks_overlapping": tstats.get("chunks_overlapping_legalbench_test", 0),
            "note": "LegalBench cuad_* tasks are reported separately from the headline score",
        },
        "train_stats": dict(tstats),
        "val_stats": dict(vstats),
        "counts": {"train": len(train), "val": len(val), "cuad_eval": len(cuad_eval)},
        "approx_train_tokens": int(sum(chars) / 3.8),
        "task_mix": dict(Counter(r["meta"].get("task", r["meta"]["source"]) for r in train)),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("counts", "train_stats", "decontamination",
                                                 "approx_train_tokens", "task_mix")}, indent=2))


if __name__ == "__main__":
    main()
