#!/usr/bin/env python3
"""Side-by-side table of evaluate.py results (first file = baseline).

  python compare_results.py results/qwen3.8-27b-base.json results/qwen3.8-27b-legal.json [--md report.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CUAD_ROWS = [
    ("quote_f1", "Clause quote F1", True),
    ("clause_detection_rate", "Clause found when present", True),
    ("false_alarm_rate", "False alarm when absent", False),
    ("fabricated_quote_rate", "Fabricated quotes", False),
    ("unparseable_rate", "Unparseable answers", False),
]


def fmt(v):
    return "–" if v is None else f"{v:.3f}"


def delta(a, b, higher_better=True):
    if a is None or b is None:
        return ""
    d = b - a
    good = d > 0 if higher_better else d < 0
    return f"{d:+.3f}{' ✓' if good and abs(d) >= 0.005 else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--md", type=Path, help="also write the table to this markdown file")
    args = ap.parse_args()
    runs = [json.loads(p.read_text()) for p in args.results]
    names = [r["name"] for r in runs]
    lines = ["| Metric | " + " | ".join(names) + (" | Δ vs first |" if len(runs) > 1 else " |"),
             "|---|" + "---|" * len(runs) + ("---|" if len(runs) > 1 else "")]

    def row(label, vals, higher_better=True):
        d = f" | {delta(vals[0], vals[-1], higher_better)}" if len(vals) > 1 else ""
        lines.append(f"| {label} | " + " | ".join(fmt(v) for v in vals) + d + " |")

    if any("cuad" in r for r in runs):
        lines.append("| **CUAD held-out contracts** |" + " |" * len(runs) + (" |" if len(runs) > 1 else ""))
        for key, label, hb in CUAD_ROWS:
            row(label, [r.get("cuad", {}).get("summary", {}).get(key) for r in runs], hb)
    if any("legalbench" in r for r in runs):
        lines.append("| **LegalBench** |" + " |" * len(runs) + (" |" if len(runs) > 1 else ""))
        s = [r.get("legalbench", {}).get("summary", {}) for r in runs]
        row("Headline mean (excl. cuad_*)", [x.get("headline_mean_excl_cuad") for x in s])
        for cat in ("issue", "rule", "conclusion", "interpretation", "rhetoric"):
            row(f"  {cat}", [x.get("by_category_excl_cuad", {}).get(cat) for x in s])
        row("cuad_* tasks (in-domain)", [x.get("cuad_tasks_mean (in-domain, overlaps training source)") for x in s])

    table = "\n".join(lines)
    print(table)

    if len(runs) > 1 and all("legalbench" in r for r in runs):
        a, b = runs[0]["legalbench"]["tasks"], runs[-1]["legalbench"]["tasks"]
        common = [t for t in a if t in b]
        diffs = sorted(((b[t]["score"] - a[t]["score"], t) for t in common), reverse=True)
        extra = ["", f"Biggest LegalBench changes ({names[-1]} vs {names[0]}):"]
        extra += [f"  {d:+.3f}  {t}" for d, t in diffs[:8]]
        extra += ["  ..."] + [f"  {d:+.3f}  {t}" for d, t in diffs[-8:]]
        print("\n".join(extra))
        table += "\n" + "\n".join(extra)
    if args.md:
        args.md.write_text(table + "\n")


if __name__ == "__main__":
    main()
