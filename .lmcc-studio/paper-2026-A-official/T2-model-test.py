#!/usr/bin/env python3
"""T2 真模型本地评测（Qwen3-0.6B，CPU 可跑）。

在 LMCC 运行时 venv 里尽量复刻官方流程：
1. 导入 submission.process_data，跑 F01/F02；
2. 校验 train.jsonl（1–60 条、≤256 KiB、标签）与 training_params.json 范围；
3. 用真实分词器检查每条训练样本（system+user+assistant+模板）≤192 Token，
   并检查训练输入与公开模型测试输入（删空白后）是否重合；
4. 按 training_params.json 在 CPU 上真训练一个 LoRA 适配器（纯 torch 实现，不依赖 peft）；
5. 训练后对公开模型测试点逐条生成（贪心、64 个新 Token、关闭 thinking）并精确比对。

用法（由评测器调用时会自动带 --mode）：
  python T2-model-test.py --mode grading
  python T2-model-test.py --skip-train          # 不加载模型，只做函数/数据检查（秒级）
  python T2-model-test.py --limit 2 --max-train-seconds 300 --model /path/to/Qwen3-0.6B

注意：
- 官方平台训练 10 分钟/次、最多 6 次，用固定 system Prompt、非思考模式、64 新 Token；
  本脚本在本地 CPU 上复刻，隐藏点 H01–H04 不可得，因此 max_score=60（函数 20 + 公开模型点 40）。
- 纯 torch LoRA 与平台训练实现可能不同（目标模块、alpha、随机种子），分数只是练习近似。
- stdout 末尾输出 {"ok": true|false, "score": ..., "max_score": 60, ...} 供面板解析；
  退出码 0 表示脚本正常结束（与 T1-model-test.py 一致）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import traceback
from pathlib import Path

import warnings

# torch 的 cu128 构建在纯 CPU 机器上会探一次 CUDA，产生无意义告警。
warnings.filterwarnings("ignore", message="CUDA initialization.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

MAX_RECORDS = 60
MAX_BYTES = 256 * 1024
MAX_CODE_CHARS = 16000
MAX_TRAIN_TOKENS = 192
MAX_NEW_TOKENS = 64

# 题面第三节给出的固定 system 消息（训练与评测共用，不可修改）。
SYSTEM_PROMPT = (
    "你负责整理传感器上报的读数。输入是一个 JSON 对象，readings 字段为整数数组。\n"
    "按下面的固定顺序处理：\n"
    "1. 负数表示无效采样，删除所有负数。\n"
    "2. 对删除后的数组合并连续相同的数值，每段相同数值只保留一个。\n"
)

PARAMS = {
    "epochs": ("int", 1, 24, None),
    "learningRate": ("float", 0.00001, 0.0005, None),
    "loraRank": ("int", None, None, [4, 8, 16]),
    "batchSize": ("int", None, None, [2, 4]),
    "gradAccum": ("int", None, None, [1, 2, 4, 8, 16]),
}

FUNCTION_CASES = [
    (
        "F01 基本转换",
        [{"input": '{"readings":[2,-1,2,3]}', "output": "[2,3]"}],
        [{"messages": [{"role": "user", "content": '{"readings":[2,-1,2,3]}'},
                       {"role": "assistant", "content": "[2,3]"}]}],
    ),
    (
        "F02 保空白/忽略字段/保留重复",
        [{"input": " {\"readings\":[0,3,1]} ", "output": " [0,3,1] ", "x": 1},
         {"input": "{\"readings\":[-1,-1,-1]}", "output": "[]"},
         {"input": "{\"readings\":[-1,-1,-1]}", "output": "[]"}],
        [{"messages": [{"role": "user", "content": " {\"readings\":[0,3,1]} "},
                       {"role": "assistant", "content": " [0,3,1] "}]},
         {"messages": [{"role": "user", "content": "{\"readings\":[-1,-1,-1]}"},
                       {"role": "assistant", "content": "[]"}]},
         {"messages": [{"role": "user", "content": "{\"readings\":[-1,-1,-1]}"},
                       {"role": "assistant", "content": "[]"}]}],
    ),
]


# ---------------------------------------------------------------- 基础工具


def find_model(explicit: str | None) -> Path:
    candidates = [explicit, os.environ.get("MODEL_NAME"), os.environ.get("LMCC_MODEL_PATH"),
                  str(Path.home() / ".lmcc" / "models" / "Qwen3-0.6B")]
    for candidate in candidates:
        if candidate and (Path(candidate) / "config.json").is_file():
            return Path(candidate)
    raise SystemExit("找不到模型目录（需要含 config.json）；请用 --model 指定，或设置 MODEL_NAME。")


def render(tokenizer, system: str, user: str, assistant: str | None = None) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=assistant is None,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=assistant is None
        )


def parse_int_array(text: str) -> list[int] | None:
    """把模型输出解析成整数数组；容忍代码块围栏与前后少量文字（练习宽松处理）。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"```\s*$", "", cleaned).strip()
    candidates = [cleaned]
    candidates.extend(match.group(0) for match in re.finditer(r"\[[^\[\]]*\]", cleaned))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            return value
    return None


def expected_readings(readings) -> list[int]:
    result = []
    for value in readings:
        if value < 0:
            continue
        if result and result[-1] == value:
            continue
        result.append(value)
    return result


# ---------------------------------------------------------------- 静态检查


def import_process_data(hard: list[str]):
    try:
        from submission import process_data
        return process_data
    except Exception:
        hard.append("无法导入 submission.process_data：\n" + traceback.format_exc())
        return None


def check_function(process_data, notes: list[str]) -> tuple[int, list[str]]:
    score = 0
    failures = []
    for name, records, expected in FUNCTION_CASES:
        try:
            actual = process_data([dict(record) for record in records])
        except NotImplementedError:
            failure = f"{name}: process_data 尚未实现（NotImplementedError）"
        except Exception:
            failure = f"{name}: 抛出异常\n{traceback.format_exc()}"
        else:
            if actual == expected:
                notes.append(f"{name}: 通过")
                score += 10
                continue
            failure = f"{name}: 结果不一致\n  期望={expected!r}\n  实际={actual!r}"
        failures.append(failure)
        print(f"  ✗ {failure.splitlines()[0]}")
    return score, failures


def check_dataset(notes: list[str], hard: list[str], warn: list[str]) -> list[dict]:
    path = HERE / "train.jsonl"
    if not path.is_file():
        hard.append("缺少 train.jsonl")
        return []
    size = path.stat().st_size
    if size > MAX_BYTES:
        hard.append(f"train.jsonl 超过 256 KiB（{size} 字节）")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not (1 <= len(lines) <= MAX_RECORDS):
        hard.append(f"train.jsonl 记录数必须 1–60，当前 {len(lines)}")

    records = []
    label_bad = 0
    for index, line in enumerate(lines, 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            hard.append(f"第 {index} 行不是合法 JSON：{error}")
            continue
        if not isinstance(record, dict):
            hard.append(f"第 {index} 行不是 JSON 对象")
            continue
        value_in, value_out = record.get("input"), record.get("output")
        if not isinstance(value_in, str) or not isinstance(value_out, str):
            hard.append(f"第 {index} 行 input/output 必须是字符串")
            continue
        records.append({"input": value_in, "output": value_out})
        try:
            payload = json.loads(value_in)
            readings = payload["readings"]
        except Exception:
            warn.append(f"第 {index} 行 input 不是形如 {{\"readings\":[...]}} 的 JSON（平台不会拒绝，但会带偏训练）")
            continue
        if not isinstance(readings, list) or not (3 <= len(readings) <= 4) or not all(
            isinstance(x, int) and not isinstance(x, bool) and -2 <= x <= 3 for x in readings
        ):
            warn.append(f"第 {index} 行 readings 不是 3–4 个 -2..3 的整数：{readings!r}（平台不会拒绝，但会带偏训练）")
            continue
        try:
            labelled = json.loads(value_out)
        except Exception:
            warn.append(f"第 {index} 行 output 不是合法 JSON：{value_out!r}（平台不会修正错误标签）")
            label_bad += 1
            continue
        if labelled != expected_readings(readings):
            warn.append(f"第 {index} 行标签错误：readings={readings!r} 期望 {expected_readings(readings)!r}，实际 {labelled!r}")
            label_bad += 1
    notes.append(f"train.jsonl: {len(lines)} 行，{size} 字节，标签正确 {len(lines) - label_bad} 条")
    if label_bad:
        warn.append(f"有 {label_bad} 条标签错误，平台不会修正，可能影响训练效果")
    return records


def check_params(notes: list[str], hard: list[str]) -> dict | None:
    path = HERE / "training_params.json"
    if not path.is_file():
        hard.append("缺少 training_params.json")
        return None
    try:
        params = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        hard.append(f"training_params.json 不是合法 JSON：{error}")
        return None
    if not isinstance(params, dict) or set(params) != set(PARAMS):
        hard.append(f"training_params.json 字段必须恰好是 {sorted(PARAMS)}")
        return None
    for key, (kind, low, high, allowed) in PARAMS.items():
        value = params[key]
        if kind == "int" and (not isinstance(value, int) or isinstance(value, bool)):
            hard.append(f"{key} 必须是整数")
        elif kind == "float" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            hard.append(f"{key} 必须是数字")
        elif allowed is not None and value not in allowed:
            hard.append(f"{key} 只能取 {allowed}，当前 {value}")
        elif (low is not None and value < low) or (high is not None and value > high):
            hard.append(f"{key} 超出范围 [{low}, {high}]：{value}")
    notes.append(f"参数：{json.dumps(params, ensure_ascii=False)}")
    return params


def check_code(hard: list[str]) -> None:
    path = HERE / "submission.py"
    if not path.is_file():
        hard.append("缺少 submission.py")
        return
    source = path.read_text(encoding="utf-8")
    if len(source) > MAX_CODE_CHARS:
        hard.append(f"submission.py 超过 {MAX_CODE_CHARS} 字符（{len(source)}）")
    for forbidden in ("open(", "os.", "socket", "requests", "subprocess", "urllib", "print("):
        if forbidden in source:
            hard.append(f"submission.py 含不允许的调用：{forbidden}")
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import ", "from ")):
            module = stripped.split()[1].split(".")[0]
            if module not in {"json", "math"}:
                hard.append(f"submission.py 使用了未允许的库：{module}")


def load_public_tests(notes: list[str], hard: list[str]) -> tuple[list[dict], bool]:
    path = None
    for name in ("public_tests.json", "public_tests.example.json"):
        candidate = HERE / name
        if candidate.is_file():
            path = candidate
            break
    if path is None:
        hard.append("找不到 public_tests.json 或 public_tests.example.json")
        return [], False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data["tests"] if isinstance(data, dict) else data
    except Exception as error:
        hard.append(f"公开测试文件解析失败：{error}")
        return [], False
    official = path.name == "public_tests.json"
    tests = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("input"), str) or not isinstance(item.get("output"), str):
            hard.append(f"公开测试点格式不对（需要 input/output 字符串）：{item!r}")
            continue
        try:
            expected = json.loads(item["output"])
        except Exception:
            expected = parse_int_array(item["output"])
        if not isinstance(expected, list) or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in expected
        ):
            hard.append(f"公开测试点 {item.get('id')} 答案不是 JSON 整数数组：{item.get('output')!r}")
            continue
        tests.append({"id": str(item.get("id", len(tests) + 1)), "input": item["input"], "expected": expected})
    notes.append(f"公开模型测试：{len(tests)} 点（来自 {path.name}{'，官方值' if official else '，练习示例'}）")
    return tests, official


def build_examples(tokenizer, process_data, records: list[dict], tests: list[dict],
                   official_tests: bool, notes: list[str], hard: list[str], warn: list[str]):
    """调用 process_data 生成训练样本，并用真实分词器检查 192 Token 与重合限制。"""
    try:
        processed = process_data([dict(record) for record in records])
    except NotImplementedError:
        hard.append("process_data 尚未实现，无法训练")
        return []
    except Exception:
        hard.append("process_data 处理 train.jsonl 时抛出异常：\n" + traceback.format_exc())
        return []
    if not isinstance(processed, list) or len(processed) != len(records):
        hard.append(f"process_data 必须返回与 train.jsonl 等长的列表（期望 {len(records)}，实际 "
                    f"{len(processed) if isinstance(processed, list) else type(processed).__name__}）")
        return []

    examples = []
    token_max = 0
    for index, (record, item) in enumerate(zip(records, processed), 1):
        if not isinstance(item, dict) or set(item) != {"messages"}:
            hard.append(f"process_data 第 {index} 条必须只有 messages 字段：{item!r}")
            continue
        messages = item["messages"]
        if (not isinstance(messages, list) or len(messages) != 2
                or not all(isinstance(message, dict) and set(message) == {"role", "content"}
                           and isinstance(message["content"], str) for message in messages)
                or [message["role"] for message in messages] != ["user", "assistant"]):
            hard.append(f"process_data 第 {index} 条 messages 必须恰好是 user、assistant 两条：{messages!r}")
            continue

        user, assistant = messages[0]["content"], messages[1]["content"]
        prompt_text = render(tokenizer, SYSTEM_PROMPT, user)
        full_text = render(tokenizer, SYSTEM_PROMPT, user, assistant)
        full_ids = tokenizer(full_text)["input_ids"]
        prompt_ids = tokenizer(prompt_text)["input_ids"]
        token_max = max(token_max, len(full_ids))
        if len(full_ids) > MAX_TRAIN_TOKENS:
            hard.append(f"第 {index} 条训练消息 {len(full_ids)} Token，超过 {MAX_TRAIN_TOKENS}，平台会拒绝")
        prefix = 0
        while prefix < min(len(prompt_ids), len(full_ids)) and prompt_ids[prefix] == full_ids[prefix]:
            prefix += 1
        if prefix < len(prompt_ids):
            hard.append(f"第 {index} 条聊天模板前缀无法对齐（prompt {len(prompt_ids)} Token，匹配 {prefix}）")
        labels = [-100] * prefix + full_ids[prefix:]
        examples.append((full_ids, labels))

    # 重合限制：训练输入与任一公开模型测试输入删空白后相同会被平台拒绝。
    # 本包只有练习示例（X01–X04）时降级为提醒：示例输入本身就取自 train.jsonl。
    stripped_tests = {"".join(test["input"].split()) for test in tests}
    overlaps = [index for index, record in enumerate(records, 1)
                if "".join(record["input"].split()) in stripped_tests]
    if overlaps and official_tests:
        hard.append(f"第 {', '.join(map(str, overlaps))} 条训练输入与官方公开模型测试输入删空白后完全相同，平台会拒绝")
    elif overlaps:
        warn.append(f"第 {', '.join(map(str, overlaps))} 条训练输入与练习示例 X01–X04 相同；"
                    "换成官方 public_tests.json 后这会触发平台的重合拒绝")

    if examples:
        notes.append(f"训练消息 Token：最长 {token_max} / {MAX_TRAIN_TOKENS}，共 {len(examples)} 条")
    return examples


# ---------------------------------------------------------------- 真训练与生成


def load_tokenizer(model_dir: Path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def load_model(model_dir: Path):
    import torch
    from transformers import AutoModelForCausalLM
    torch.manual_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
    )
    model.eval()
    generation = model.generation_config
    generation.do_sample = False
    generation.temperature = None
    generation.top_p = None
    generation.top_k = None
    return model


def attach_lora(model, rank: int, targets: list[str]) -> int:
    import torch

    class LoRALinear(torch.nn.Module):
        def __init__(self, base, rank: int):
            super().__init__()
            self.base = base
            self.lora_A = torch.nn.Parameter(torch.empty(rank, base.in_features))
            self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, rank))
            torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.scaling = 1.0

        def forward(self, x):
            return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling

    attached = 0
    for layer in model.model.layers:
        attention = layer.self_attn
        for name in targets:
            base = getattr(attention, name, None)
            if isinstance(base, torch.nn.Linear):
                setattr(attention, name, LoRALinear(base, rank))
                attached += 1
    return attached


def make_batch(torch, batch, pad_id: int):
    max_length = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_length), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_length), dtype=torch.long)
    labels = torch.full((len(batch), max_length), -100, dtype=torch.long)
    for row, (ids, label_ids) in enumerate(batch):
        input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, :len(ids)] = 1
        labels[row, :len(label_ids)] = torch.tensor(label_ids, dtype=torch.long)
    return input_ids, attention_mask, labels


def train_lora(model, tokenizer, examples, params: dict, args, notes: list[str]) -> tuple[int, float]:
    import torch

    torch.manual_seed(42)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    learning_rate = float(params["learningRate"])
    batch_size = int(args.batch_size or params["batchSize"])
    grad_accum = int(params["gradAccum"])
    epochs = int(args.epochs or params["epochs"])
    if args.shuffle:
        order = list(range(len(examples)))
        random.Random(42).shuffle(order)
        examples = [examples[index] for index in order]

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)

    deadline = time.monotonic() + args.max_train_seconds
    model.train()
    start = time.monotonic()
    steps = 0
    stopped = False
    for epoch in range(epochs):
        for begin in range(0, len(examples), batch_size):
            batch = examples[begin:begin + batch_size]
            input_ids, attention_mask, labels = make_batch(torch, batch, pad_id)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            (loss / grad_accum).backward()
            if (steps + 1) % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
            steps += 1
            print(f"  epoch {epoch + 1}/{epochs} · step {steps} · loss {loss.item():.4f}", flush=True)
            if time.monotonic() > deadline:
                stopped = True
                break
        if stopped:
            break
    if steps % grad_accum != 0:
        optimizer.step()
        optimizer.zero_grad()
    model.eval()
    elapsed = time.monotonic() - start
    notes.append(f"LoRA 训练：{steps} 步，{elapsed:.1f}s，lr={learning_rate}，rank={params['loraRank']}，"
                 f"batch={batch_size}，gradAccum={grad_accum}")
    if stopped:
        notes.append(f"训练达到本地时限 {args.max_train_seconds}s 被截断（官方平台单次限 10 分钟）")
    return steps, elapsed


def generate_answer(model, tokenizer, user: str, max_new_tokens: int) -> str:
    import torch

    text = render(tokenizer, SYSTEM_PROMPT, user)
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------- 主流程


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "grading"], default="grading")
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个公开模型点（0 = 全部）")
    parser.add_argument("--case", help="只跑指定编号，如 X01")
    parser.add_argument("--skip-train", action="store_true", help="不加载模型，只做函数/数据检查")
    parser.add_argument("--max-train-seconds", type=int, default=480)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--epochs", type=int, default=0, help="覆盖 training_params.json 的 epochs（仅调试用）")
    parser.add_argument("--batch-size", type=int, default=0, help="覆盖 batchSize（仅调试用）")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    return parser.parse_args()


def report(notes, warn, hard, function_failures, score, max_score,
           function_score, model_score, model_dir=None, extra=None):
    for note in notes:
        print(f"  · {note}")
    if warn:
        print(f"\n提醒（不影响平台是否接受，但可能影响训练效果，共 {len(warn)} 条）：")
        for item in warn:
            print(f"  ! {item}")
    if hard:
        print(f"\n数据/代码检查未通过（{len(hard)} 项，模型部分记 0 分）：")
        for item in hard:
            print(f"  ✗ {item}")
    if function_failures:
        print(f"\n函数点未通过（{len(function_failures)} 项）：")
        for item in function_failures:
            print(f"  ✗ {item}")
    print(f"\n得分：{score}/{max_score}（函数 {function_score}/20，模型 {model_score}/{max_score - 20 if max_score >= 20 else 0}）")
    payload = {
        "ok": not hard and not function_failures and score >= max_score,
        "score": score,
        "max_score": max_score,
        "function_score": function_score,
        "model_score": model_score,
        "script": "T2-model-test.py",
    }
    if model_dir is not None:
        payload["model"] = str(model_dir)
    if extra:
        payload.update(extra)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def main() -> int:
    args = parse_args()
    if args.threads:
        import torch
        torch.set_num_threads(args.threads)

    hard: list[str] = []
    warn: list[str] = []
    notes: list[str] = []

    process_data = import_process_data(hard)
    function_score = 0
    function_failures: list[str] = []
    if process_data is not None:
        print("== 函数测试 F01/F02 ==")
        function_score, function_failures = check_function(process_data, notes)

    print("\n== 数据、参数与代码 ==")
    records = check_dataset(notes, hard, warn)
    params = check_params(notes, hard)
    check_code(hard)
    tests, official_tests = load_public_tests(notes, hard)

    if args.case:
        tests = [test for test in tests if test["id"] == args.case]
    if args.limit:
        tests = tests[: args.limit]
    function_max = 10 * len(FUNCTION_CASES)
    model_max = 10 * len(tests)
    max_score = function_max + model_max

    if args.skip_train:
        print()
        return report(notes, warn, hard, function_failures, function_score, function_max,
                      function_score, 0, extra={"skip_train": True})

    if hard or process_data is None or not tests:
        print("\n存在硬性错误，跳过模型加载与训练。")
        return report(notes, warn, hard, function_failures, function_score, max_score,
                      function_score, 0)

    model_dir = find_model(args.model)
    print(f"\n== 加载模型：{model_dir} ==")
    tokenizer = load_tokenizer(model_dir)
    examples = build_examples(tokenizer, process_data, records, tests, official_tests, notes, hard, warn)
    if hard or not examples:
        print("\n训练前检查未通过，跳过训练。")
        return report(notes, warn, hard, function_failures, function_score, max_score,
                      function_score, 0, model_dir=model_dir)

    print("\n== 真训练 LoRA（CPU） ==")
    model = load_model(model_dir)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    targets = [name.strip() for name in args.targets.split(",") if name.strip()]
    attached = attach_lora(model, int(params["loraRank"]), targets)
    notes.append(f"LoRA 注入 {attached} 个线性层：{targets}")
    steps, train_seconds = train_lora(model, tokenizer, examples, params, args, notes)

    print("\n== 公开模型测试 ==")
    model_score = 0
    for test in tests:
        generated = generate_answer(model, tokenizer, test["input"], args.max_new_tokens)
        actual = parse_int_array(generated)
        passed = actual is not None and actual == test["expected"]
        model_score += 10 if passed else 0
        print(f"\n{test['id']} {'✅' if passed else '❌'}")
        if args.mode == "demo" or not passed:
            print(f"  输入：{test['input']}")
            print(f"  期望：{json.dumps(test['expected'], ensure_ascii=False)}")
            print(f"  输出：{generated.strip()[:500]}")

    score = function_score + model_score
    print(f"\n训练耗时 {train_seconds:.1f}s，{steps} 步")
    return report(notes, warn, hard, function_failures, score, max_score,
                  function_score, model_score, model_dir=model_dir,
                  extra={"train_seconds": round(train_seconds, 1), "steps": steps})


if __name__ == "__main__":
    raise SystemExit(main())
