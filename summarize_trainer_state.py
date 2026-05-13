#!/usr/bin/env python3
"""Merge Hugging Face Trainer `trainer_state.json` log_history into one row per step (CSV / stdout)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


# Preferred column order; any extra keys from JSON are appended at the end.
CORE_COLUMNS = [
    "step",
    "epoch",
    "loss",
    "learning_rate",
    "grad_norm",
    "eval_accuracy",
    "eval_f1",
    "eval_loss",
    "eval_precision",
    "eval_recall",
    "eval_runtime",
    "eval_samples_per_second",
    "eval_steps_per_second",
]


def load_state(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def merge_log_history(log_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = defaultdict(dict)
    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        for k, v in entry.items():
            if k == "step":
                continue
            by_step[int(step)][k] = v
    merged: list[dict[str, Any]] = []
    for step in sorted(by_step):
        row: dict[str, Any] = {"step": step}
        row.update(by_step[step])
        merged.append(row)
    return merged


def ordered_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in CORE_COLUMNS:
        if c in seen:
            continue
        if any(c in r for r in rows):
            out.append(c)
            seen.add(c)
    for r in rows:
        for k in r:
            if k not in seen:
                out.append(k)
                seen.add(k)
    return out


def print_summary(state: dict[str, Any]) -> None:
    skip = {"log_history", "stateful_callbacks"}
    print("=== trainer summary ===")
    for k in sorted(state.keys()):
        if k in skip:
            continue
        print(f"{k}\t{state[k]}")
    print()


def print_table(rows: list[dict[str, Any]], fieldnames: list[str], float_fmt: str) -> None:
    if not rows:
        print("(no log_history rows)", file=sys.stderr)
        return

    def fmt(v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, float):
            return format(v, float_fmt)
        return str(v)

    widths = {fn: len(fn) for fn in fieldnames}
    for r in rows:
        for fn in fieldnames:
            widths[fn] = max(widths[fn], len(fmt(r.get(fn))))

    sep = " | "
    header = sep.join(fn.ljust(widths[fn]) for fn in fieldnames)
    print(header)
    print(sep.join("-" * widths[fn] for fn in fieldnames))
    for r in rows:
        print(sep.join(fmt(r.get(fn)).ljust(widths[fn]) for fn in fieldnames))


def write_csv(rows: list[dict[str, Any]], fieldnames: list[str], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "trainer_state",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "results/checkpoint-938/trainer_state.json",
        help="Path to trainer_state.json",
    )
    p.add_argument(
        "-o",
        "--output-csv",
        type=Path,
        default=None,
        help="Write merged table to this CSV path",
    )
    p.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing trainer-level key summary",
    )
    p.add_argument(
        "--no-table",
        action="store_true",
        help="Skip printing merged log table to stdout",
    )
    p.add_argument(
        "--float-format",
        default=".6g",
        help="Format for floats when printing table (default: %(default)s)",
    )
    args = p.parse_args()

    path: Path = args.trainer_state
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    state = load_state(path)
    log_history = state.get("log_history") or []
    rows = merge_log_history(log_history)
    fieldnames = ordered_fieldnames(rows)

    if not args.no_summary:
        print_summary(state)
    if not args.no_table:
        print("=== merged log_history (one row per step) ===")
        print_table(rows, fieldnames, args.float_format)
    if args.output_csv:
        write_csv(rows, fieldnames, args.output_csv)
        print(f"\nWrote CSV: {args.output_csv}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


'''
# 默认读取 sst2-demo/results/checkpoint-938/trainer_state.json
python3 /root/autodl-tmp/sst2-demo/summarize_trainer_state.py

# 指定 JSON，并导出 CSV
python3 /root/autodl-tmp/sst2-demo/summarize_trainer_state.py /path/to/trainer_state.json -o training_log.csv
'''