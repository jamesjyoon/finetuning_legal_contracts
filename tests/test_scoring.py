"""Sanity checks for formats and scorers: run with  python -m pytest tests  (or python tests/test_scoring.py)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import clean_short_answer, score_cuad_item  # noqa: E402
from legalft.common import (  # noqa: E402
    NOT_FOUND, checklist_answer, parse_single_clause_answer, single_clause_answer, strip_thinking,
)

EXCERPT = 'This Agreement shall be governed by the laws of the State of New York.\nNeither party may assign this Agreement without consent.'


def test_round_trip_quotes():
    quotes = ["This Agreement shall be governed by the laws of the State of New York.", 'the "Company" shall pay']
    assert parse_single_clause_answer(single_clause_answer(quotes)) == quotes
    assert parse_single_clause_answer(single_clause_answer([])) == []
    assert parse_single_clause_answer("I think maybe there is something") is None


def test_thinking_is_stripped():
    assert strip_thinking("<think>reasoning</think>\n\n" + NOT_FOUND) == NOT_FOUND
    assert parse_single_clause_answer("hidden</think>" + NOT_FOUND) == []


def test_cuad_perfect_and_fabricated():
    gold = ["This Agreement shall be governed by the laws of the State of New York."]
    s = score_cuad_item(gold, gold, EXCERPT)
    assert (s["tp"], s["fp"], s["fn"], s["fabricated"]) == (1, 0, 0, 0)
    s = score_cuad_item(["This Agreement is governed by Delaware law."], gold, EXCERPT)
    assert s["fabricated"] == 1 and s["tp"] == 0
    s = score_cuad_item([], [], EXCERPT)  # correct "not found"
    assert (s["tp"], s["fp"], s["fn"]) == (0, 0, 0)
    s = score_cuad_item(None, gold, EXCERPT)
    assert s["parse_fail"] == 1 and s["fn"] == 1


def test_checklist_is_json():
    obj = json.loads(checklist_answer({"Governing Law": ["x  y\n z"]}, ["Governing Law", "Anti-Assignment"]))
    assert obj == {"Governing Law": ["x y z"], "Anti-Assignment": []}


def test_short_answer_cleanup():
    assert clean_short_answer("<think>\n\n</think>\n\nA: Yes\nBecause ...") == "Yes"
    assert clean_short_answer("\n  descriptive.") == "descriptive."


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
