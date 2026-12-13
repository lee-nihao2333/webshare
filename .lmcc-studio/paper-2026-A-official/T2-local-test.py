"""T2 本地快速自测：不训练、不联网。

用法：python T2-local-test.py
覆盖：F01/F02 等价的函数行为、train.jsonl 规则与标签校验、training_params.json 范围、代码限制。
完整真评测（加载 Qwen3-0.6B + 真训练 LoRA + 公开模型点）见 T2-model-test.py。
"""

from __future__ import annotations

import json
import re
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_RECORDS = 60
MAX_BYTES = 256 * 1024
MAX_CODE_CHARS = 16000
PARAMS = {
    "epochs": ("int", 1, 24, None),
    "learningRate": ("float", 0.00001, 0.0005, None),
    "loraRank": ("int", None, None, [4, 8, 16]),
    "batchSize": ("int", None, None, [2, 4]),
    "gradAccum": ("int", None, None, [1, 2, 4, 8, 16]),
}
failures: list[str] = []
notes: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)


def expected_output(readings):
    result = []
    for value in readings:
        if value < 0:
            continue
        if result and result[-1] == value:
            continue
        result.append(value)
    return result


def check_functions() -> None:
    from submission import process_data

    cases = [
        ("F01 基本转换", [{"input": '{"readings":[2,-1,2,3]}', "output": "[2,3]"}],
         [{"messages": [{"role": "user", "content": '{"readings":[2,-1,2,3]}'},
                        {"role": "assistant", "content": "[2,3]"}]}]),
        ("F02 保空白/忽略字段/保留重复",
         [{"input": " {\"readings\":[0,3,1]} ", "output": " [0,3,1] ", "x": 1},
          {"input": "{\"readings\":[-1,-1,-1]}", "output": "[]"},
          {"input": "{\"readings\":[-1,-1,-1]}", "output": "[]"}],
         [{"messages": [{"role": "user", "content": " {\"readings\":[0,3,1]} "},
                        {"role": "assistant", "content": " [0,3,1] "}]},
          {"messages": [{"role": "user", "content": "{\"readings\":[-1,-1,-1]}"},
                        {"role": "assistant", "content": "[]"}]},
          {"messages": [{"role": "user", "content": "{\"readings\":[-1,-1,-1]}"},
                        {"role": "assistant", "content": "[]"}]}]),
    ]
    for name, records, expected in cases:
        try:
            actual = process_data([dict(r) for r in records])
        except NotImplementedError:
            fail(f"{name}: process_data 尚未实现（NotImplementedError）")
            continue
        except Exception:
            fail(f"{name}: 抛出异常\n{traceback.format_exc()}")
            continue
        if actual != expected:
            fail(f"{name}: 结果不一致\n  期望={expected!r}\n  实际={actual!r}")
        else:
            notes.append(f"{name}: 通过")


def check_data() -> None:
    path = HERE / "train.jsonl"
    if not path.is_file():
        fail("缺少 train.jsonl")
        return
    size = path.stat().st_size
    if size > MAX_BYTES:
        fail(f"train.jsonl 超过 256 KiB（{size} 字节）")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not (1 <= len(lines) <= MAX_RECORDS):
        fail(f"train.jsonl 记录数必须 1–60，当前 {len(lines)}")
    good = 0
    for index, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            fail(f"第 {index} 行不是合法 JSON：{error}")
            continue
        if not isinstance(record, dict):
            fail(f"第 {index} 行不是对象")
            continue
        value_in, value_out = record.get("input"), record.get("output")
        if not isinstance(value_in, str) or not isinstance(value_out, str):
            fail(f"第 {index} 行 input/output 必须是字符串")
            continue
        try:
            payload = json.loads(value_in)
            readings = payload["readings"]
        except Exception:
            fail(f"第 {index} 行 input 不是形如 {{\"readings\":[...]}} 的 JSON")
            continue
        if not isinstance(readings, list) or not (3 <= len(readings) <= 4) or not all(isinstance(x, int) and -2 <= x <= 3 for x in readings):
            fail(f"第 {index} 行 readings 必须是 3–4 个 -2..3 的整数：{readings!r}")
            continue
        try:
            labelled = json.loads(value_out)
        except Exception:
            fail(f"第 {index} 行 output 不是合法 JSON：{value_out!r}")
            continue
        if labelled != expected_output(readings):
            fail(f"第 {index} 行标签错误：readings={readings!r} 期望 {expected_output(readings)!r}，实际 {labelled!r}")
        else:
            good += 1
    notes.append(f"train.jsonl: {len(lines)} 行，{size} 字节，标签正确 {good} 条")


def check_params() -> None:
    path = HERE / "training_params.json"
    if not path.is_file():
        fail("缺少 training_params.json")
        return
    try:
        params = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        fail(f"training_params.json 不是合法 JSON：{error}")
        return
    if not isinstance(params, dict) or set(params) != set(PARAMS):
        fail(f"training_params.json 字段必须恰好是 {sorted(PARAMS)}")
        return
    for key, (kind, low, high, allowed) in PARAMS.items():
        value = params[key]
        if kind == "int" and not isinstance(value, int):
            fail(f"{key} 必须是整数")
        elif kind == "float" and not isinstance(value, (int, float)):
            fail(f"{key} 必须是数字")
        elif allowed is not None and value not in allowed:
            fail(f"{key} 只能取 {allowed}，当前 {value}")
        elif (low is not None and value < low) or (high is not None and value > high):
            fail(f"{key} 超出范围 [{low}, {high}]：{value}")
    notes.append(f"参数：{json.dumps(params, ensure_ascii=False)}")


def check_code() -> None:
    source = (HERE / "submission.py").read_text(encoding="utf-8")
    if len(source) > MAX_CODE_CHARS:
        fail(f"submission.py 超过 {MAX_CODE_CHARS} 字符")
    for forbidden in ("open(", "os.", "socket", "requests", "subprocess", "urllib", "print("):
        if forbidden in source:
            fail(f"submission.py 含不允许的调用：{forbidden}")
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            module = stripped.split()[1].split(".")[0]
            if module not in {"json", "math"}:
                fail(f"submission.py 使用了未允许的库：{module}")


def main() -> int:
    try:
        from submission import process_data  # noqa: F401
    except Exception:
        print("无法导入 submission.process_data：")
        traceback.print_exc()
        return 1
    check_functions()
    check_data()
    check_params()
    check_code()
    for note in notes:
        print(f"  · {note}")
    if failures:
        print(f"\n未通过（{len(failures)} 项）：")
        for item in failures:
            print(f"  ✗ {item}")
        return 1
    print("\n全部检查通过（本地不训练、不跑模型）")
    return 0


def parse_args() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "grading"], default="grading")
    parser.parse_known_args()


if __name__ == "__main__":
    parse_args()
    code = main()
    print(json.dumps({"ok": code == 0, "script": "T2-local-test.py"}, ensure_ascii=False))
    raise SystemExit(code)
