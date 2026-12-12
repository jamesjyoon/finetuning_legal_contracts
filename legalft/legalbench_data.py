"""Load LegalBench tasks, prompts and the official scoring functions.

Task rows come from (in order): the cloned GitHub repo's tasks/<task>/<split>.tsv,
the Hugging Face dataset `nguha/legalbench`, then its auto-converted parquet branch.
The GitHub repo only ships test sets for 16 tasks; the rest come from Hugging Face.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

HF_REPO = "nguha/legalbench"


def _read_tsv(path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_task_split(task: str, split: str, lb_dir: Path | None = None) -> list[dict]:
    if lb_dir is not None:
        local = Path(lb_dir) / "tasks" / task / f"{split}.tsv"
        if local.exists():
            return _read_tsv(local)
    from datasets import load_dataset

    errors = []
    for kwargs in ({}, {"revision": "refs/convert/parquet"}):
        try:
            ds = load_dataset(HF_REPO, task, split=split, **kwargs)
            return [dict(r) for r in ds]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{kwargs or 'default'}: {type(exc).__name__}: {str(exc)[:200]}")
    raise RuntimeError(f"LegalBench task {task!r} split {split!r} not loadable:\n  " + "\n  ".join(errors))


def base_prompt(task: str, lb_dir: Path) -> str:
    return (Path(lb_dir) / "tasks" / task / "base_prompt.txt").read_text(encoding="utf-8")


def fill_prompt(template: str, row: dict) -> str:
    out = template
    for k, v in row.items():
        out = out.replace("{{" + k + "}}", str(v))
    if "{{" in out:
        raise ValueError("unfilled placeholder in LegalBench prompt")
    return out


@lru_cache(maxsize=8)
def _module(lb_dir: str, name: str):
    path = Path(lb_dir) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"legalbench_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def task_lists(lb_dir: Path) -> dict[str, list[str]]:
    t = _module(str(lb_dir), "tasks")
    return {
        "all": list(t.TASKS),
        "issue": list(t.ISSUE_TASKS),
        "rule": list(t.RULE_TASKS),
        "conclusion": list(t.CONCLUSION_TASKS),
        "interpretation": list(t.INTERPRETATION_TASKS),
        "rhetoric": list(t.RHETORIC_TASKS),
    }


def score(task: str, generations: list[str], answers: list[str], lb_dir: Path) -> float:
    """Official LegalBench metric for the task (balanced accuracy for most)."""
    ev = _module(str(lb_dir), "evaluation")
    return float(ev.evaluate(task, generations, answers))


def manual_tasks(lb_dir: Path) -> list[str]:
    return list(getattr(_module(str(lb_dir), "evaluation"), "MANUAL_EVAL_TASKS", []))
