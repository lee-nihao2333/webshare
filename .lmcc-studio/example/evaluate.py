#!/usr/bin/env python3
"""Local smoke evaluator for the bundled example paper.

LMCC Studio runs this file when the question declares
``"localTest": {"script": "evaluate.py"}``. The current question id is passed
in ``LMCC_QUESTION_ID``, so T1 and T3 can share one evaluator.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED_HEADER = ["city", "annual_avg", "hot_months"]
TARGET = os.environ.get("LMCC_QUESTION_ID", "").strip()


def check_t1() -> list[str]:
    errors: list[str] = []
    answer = ROOT / "T1-answer.csv"
    if not answer.is_file():
        return ["T1-answer.csv 不存在"]
    with answer.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    if not rows or rows[0] != EXPECTED_HEADER:
        errors.append("T1 表头必须为 city,annual_avg,hot_months")
    if len(rows) != 5:
        errors.append(f"T1 应有 4 个城市，实际 {max(len(rows) - 1, 0)} 个")
    return errors


def check_t3() -> list[str]:
    errors: list[str] = []
    dataset = ROOT / "dataset.jsonl"
    if not dataset.is_file():
        return ["dataset.jsonl 不存在"]
    seen = set()
    count = 0
    for line_number, line in enumerate(
        dataset.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"第 {line_number} 行不是合法 JSON")
            continue
        instruction = str(item.get("instruction", "")).strip()
        if not instruction:
            errors.append(f"第 {line_number} 行 instruction 为空")
            continue
        key = (instruction, str(item.get("input", "")))
        if key in seen:
            errors.append(f"第 {line_number} 行与其他行重复")
            continue
        seen.add(key)
        count += 1
    if count == 0:
        errors.append("清洗后没有有效样本")
    return errors


def main() -> None:
    checks = {
        "paper-t1": ("T1", check_t1),
        "paper-t3": ("T3", check_t3),
    }
    if TARGET in checks:
        label, check = checks[TARGET]
        result = {label: check()}
    else:
        result = {
            "T1": check_t1(),
            "T3": check_t3(),
        }
    ok = all(not errors for errors in result.values())
    print(json.dumps({"ok": ok, "errors": result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
