"""Prompt formats and parsing shared by data prep, training, evaluation and serving.

Keeping these in one place guarantees the model is evaluated (and later used)
with exactly the format it was trained on.
"""
from __future__ import annotations

import json
import re

SYSTEM_PROMPT = (
    "You are a careful legal assistant for contract review and legal analysis. "
    "Answer only from the text you are given. When asked to identify contract "
    "language, quote it verbatim. If the text does not contain what was asked "
    "for, say so plainly instead of guessing. Never invent clauses, facts, "
    "cases or citations."
)

NOT_FOUND = "Not found in this excerpt."


def norm_ws(s: str) -> str:
    """Collapse all whitespace runs to single spaces (contracts are messy PDFs-to-text)."""
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- single clause


def single_clause_prompt(excerpt: str, category: str, description: str) -> str:
    return (
        "Contract excerpt:\n<<<\n"
        f"{excerpt}\n"
        ">>>\n\n"
        f"Question: Does this excerpt contain language about \"{category}\"? "
        f"({description.strip()})\n"
        "Quote every relevant passage verbatim, one per line, each line starting "
        f"with - and the quote in double quotes. If there is none, answer exactly: {NOT_FOUND}"
    )


def single_clause_answer(quotes: list[str]) -> str:
    if not quotes:
        return NOT_FOUND
    lines = [f'- "{norm_ws(q)}"' for q in quotes]
    noun = "passage" if len(quotes) == 1 else "passages"
    return f"Found {len(quotes)} relevant {noun}:\n" + "\n".join(lines)


def parse_single_clause_answer(text: str) -> list[str] | None:
    """Return the list of quotes, [] for an explicit 'not found', or None if unparseable."""
    text = strip_thinking(text).strip()
    quotes = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            q = line[2:].strip()
            if len(q) >= 2 and q[0] == '"' and q[-1] == '"':
                q = q[1:-1]
            if q:
                quotes.append(q)
    if quotes:
        return quotes
    if "not found" in text.lower():
        return []
    return None


# ---------------------------------------------------------------- checklist


def checklist_prompt(excerpt: str, categories: list[tuple[str, str]]) -> str:
    cats = "\n".join(f"- {c}: {d.strip()}" for c, d in categories)
    return (
        "Contract excerpt:\n<<<\n"
        f"{excerpt}\n"
        ">>>\n\n"
        "Review this excerpt for the clause types below. Return only a JSON object "
        "that maps each clause type to a list of verbatim quotes from the excerpt "
        "(an empty list if the excerpt has none).\n\n"
        f"Clause types:\n{cats}"
    )


def checklist_answer(found: dict[str, list[str]], order: list[str]) -> str:
    obj = {c: [norm_ws(q) for q in found.get(c, [])] for c in order}
    return json.dumps(obj, indent=1, ensure_ascii=False)


# ---------------------------------------------------------------- misc


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Drop a reasoning block if the model emitted one (Qwen-style <think> tags)."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:  # opening tag was part of the prompt
        text = text.split("</think>", 1)[1]
    return text.strip()


def to_messages(user: str, assistant: str | None = None, system: str = SYSTEM_PROMPT) -> dict:
    """Conversational prompt/completion record as TRL's SFTTrainer expects it."""
    rec = {"prompt": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if assistant is not None:
        rec["completion"] = [{"role": "assistant", "content": assistant}]
    return rec
