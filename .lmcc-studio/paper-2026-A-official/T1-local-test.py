#!/usr/bin/env python3
"""T1 本地静态自测（不调用模型）。

用途：在没有 Qwen3-0.6B 模型服务的情况下，检查 System Prompt 的基本合规性：
文件非空、估算 Token 不超过 300、四种工具都提到、输出要求（JSON 数组 / tool / argument）齐全、
没有 markdown 代码块；并打印 5 个公开测试点，方便人工对照。

用法：
  python T1-local-test.py [--answer T1-answer.txt] [--tests T1-public-tests.json]
退出码：0 通过；1 有失败项；2 文件缺失。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = ("trash_file", "delete_file", "restore_file", "archive_file")
MAX_TOKENS = 300


def estimate_tokens(text: str) -> int:
    """粗略估算 Qwen 分词器下的 Token 数（悲观估计）。

    汉字按 1 Token；ASCII 连续串按每 3 字符 1 Token；标点/空白按 0.5。
    实际计数以考试平台为准，这里只用来提前发现明显超限。
    """
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    non_cjk = len(text) - cjk
    return int(cjk + non_cjk / 3 + 0.5)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answer", default=str(HERE / "T1-answer.txt"))
    parser.add_argument("--tests", default=str(HERE / "T1-public-tests.json"))
    parser.add_argument("--mode", choices=["demo", "grading"], default="grading",
                        help="评测器会传入；静态检查不区分模式，仅接受该参数")
    args = parser.parse_args()

    path = Path(args.answer)
    if not path.is_file():
        print(f"找不到答案文件：{path}")
        return 2
    text = path.read_text(encoding="utf-8")
    stripped = text.strip()
    failures: list[str] = []
    notes: list[str] = []

    if not stripped:
        failures.append("Prompt 为空")
    if "```" in text:
        failures.append("Prompt 里包含 markdown 代码块（```），会浪费 Token 且可能干扰输出")
    if text != stripped:
        notes.append("首尾有空白；官方按 prompt.strip() 计数，建议删掉")

    missing = [tool for tool in TOOLS if tool not in stripped]
    if missing:
        failures.append(f"Prompt 未提到工具：{', '.join(missing)}")
    for keyword, hint in (("JSON", "没有说明输出 JSON 数组"), ("tool", "没有说明 tool 字段"), ("argument", "没有说明 argument 字段")):
        if keyword not in stripped:
            failures.append(hint)

    tokens = estimate_tokens(stripped)
    notes.append(f"字符数：{len(stripped)}；估算 Token：约 {tokens}（上限 {MAX_TOKENS}）")
    if tokens > MAX_TOKENS:
        failures.append(f"估算 Token 超过 {MAX_TOKENS}，请压缩 Prompt（以平台计数为准）")

    notes.append(f"包含工具：{', '.join(t for t in TOOLS if t in stripped)}")

    tests_path = Path(args.tests)
    if tests_path.is_file():
        try:
            tests = json.loads(tests_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            failures.append(f"{tests_path.name} 不是合法 JSON：{error}")
            tests = None
        if tests:
            print("5 个公开测试点（人工对照用）：")
            for case in tests:
                print(f"  {case['id']}: {case['input']}")
                print(f"       期望 {json.dumps(case['expected'], ensure_ascii=False)}")
    else:
        notes.append(f"未找到 {tests_path.name}，跳过公开点打印")

    for note in notes:
        print(f"  · {note}")
    if failures:
        print(f"\n未通过（{len(failures)} 项）：")
        for item in failures:
            print(f"  ✗ {item}")
        print(json.dumps({"ok": False, "script": "T1-local-test.py", "failures": failures}, ensure_ascii=False))
        return 1
    print("\n静态检查通过（未调用模型；真实得分以考试平台为准）")
    print(json.dumps({"ok": True, "script": "T1-local-test.py", "chars": len(stripped), "estimated_tokens": tokens}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
