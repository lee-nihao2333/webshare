#!/usr/bin/env python3
"""T1 真模型本地评测（Qwen3-0.6B，CPU 可跑）。

在 LMCC 运行时 venv 里加载题目声明的 Qwen3-0.6B，对 5 个公开点逐条生成并比对，
尽量复刻官方设置：system Prompt、user 请求、thinking 关闭、贪心解码、只用最终答案评分。

用法（由评测器调用时会自动带 --mode）：
  python T1-model-test.py --mode grading
  python T1-model-test.py --model /home/marvin/.lmcc/models/Qwen3-0.6B --limit 2 --max-new-tokens 256

注意：
- 官方每点独立调用 3 次、至少 2 次正确才得分；本脚本每点只跑 1 次，属于练习近似。
- 官方 max_tokens=4096（含 thinking）；本脚本默认 256 以加快 CPU 速度，可用 --max-new-tokens 4096 对齐。
- stdout 末尾输出 {"ok": true|false, "score": ..., "max_score": 50} 供面板解析；退出码 0 表示脚本正常结束。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_model(explicit: str | None) -> Path:
    candidates = [explicit, os.environ.get("MODEL_NAME"), os.environ.get("LMCC_MODEL_PATH"),
                  str(Path.home() / ".lmcc" / "models" / "Qwen3-0.6B")]
    for candidate in candidates:
        if candidate and (Path(candidate) / "config.json").is_file():
            return Path(candidate)
    raise SystemExit("找不到模型目录（需要含 config.json）；请用 --model 指定，或设置 MODEL_NAME。")


def load_prompt() -> str:
    path = HERE / "T1-answer.txt"
    if not path.is_file():
        raise SystemExit(f"找不到 {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("T1-answer.txt 为空")
    return text


def render(tokenizer, system: str, user: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def extract_json(text: str):
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) else None


def normalize(items) -> list[str] | None:
    if not isinstance(items, list):
        return None
    rendered = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"tool", "argument"}:
            return None
        if not isinstance(item["tool"], str) or not isinstance(item["argument"], str):
            return None
        rendered.append(json.dumps(item, ensure_ascii=False, sort_keys=True))
    return sorted(rendered)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "grading"], default="grading")
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个公开点（0 = 全部）")
    parser.add_argument("--case", help="只跑指定编号，如 P05")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    model_dir = find_model(args.model)
    system_prompt = load_prompt()
    tests = json.loads((HERE / "T1-public-tests.json").read_text(encoding="utf-8"))
    if args.case:
        tests = [case for case in tests if case["id"] == args.case]
    if args.limit:
        tests = tests[: args.limit]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"模型：{model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    prompt_tokens = len(tokenizer.encode(system_prompt, add_special_tokens=False))
    print(f"System Prompt Token 数（Qwen 分词器）：{prompt_tokens} / 300")
    if prompt_tokens > 300:
        print("✗ Prompt 超过 300 Token，官方会拒绝启动模型")
        print(json.dumps({"ok": False, "error": "prompt_too_long", "tokens": prompt_tokens}, ensure_ascii=False))
        return 0

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
    )
    model.eval()

    score = 0
    failures = 0
    for case in tests:
        text = render(tokenizer, system_prompt, case["input"])
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        actual = extract_json(generated)
        expected_norm = normalize(case["expected"])
        actual_norm = normalize(actual)
        passed = actual_norm is not None and actual_norm == expected_norm
        score += 10 if passed else 0
        failures += 0 if passed else 1
        print(f"\n{case['id']} {'✅' if passed else '❌'}")
        if args.mode == "demo" or not passed:
            print(f"  输入：{case['input']}")
            print(f"  期望：{json.dumps(case['expected'], ensure_ascii=False)}")
            print(f"  输出：{generated.strip()[:800]}")

    max_score = 10 * len(tests)
    print(f"\n得分：{score}/{max_score}")
    print(json.dumps({"ok": failures == 0, "score": score, "max_score": max_score,
                      "prompt_tokens": prompt_tokens, "model": str(model_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
