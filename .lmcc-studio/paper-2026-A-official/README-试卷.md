# 2026 LMCC 成人组第二轮真题（LMCC-A）

> **来源**：官方 [《2026 LMCC成人组第二轮认证试题及题解》](https://lmcc.ccf.org.cn/101/1014/10358.html)（2026-11-04 发布）。
> `真题原文.pdf`、`题解.pdf` 为官方附件原样；三道题的题面按 PDF 整理为 Markdown。
> 这是**真题整理版**，不是官方 `.lmcc` 文件——官方只发 PDF，考试系统内部使用 Markdown。

## 三道题

| 题号 | 标题 | 题型 | 评分 |
| --- | --- | --- | --- |
| T1 | 多文件操作计划 | `prompt` | 公开 5 + 隐藏 5，每点 10 分 |
| T2 | 传感器读数整理 | `files`（3 个作答项） | 2 函数点 + 8 模型点，各 10 分 |
| T3 | Rich 按需导入 | `agent` | 功能分 F 100，按归一化用量衰减 |

## 目录

```
paper-2026-A-official/
├── T1.lmcc  T1-statement.md  T1-answer.txt        # Prompt 作答区（初始为空）
├── T1-model-test.py  T1-local-test.py  T1-public-tests.json   # T1 真模型评测 + 静态自检 + 公开点
├── T2.lmcc  T2-statement.md
│   ├── train.jsonl                                # 10 条起步样例（需扩到 1–60）
│   ├── submission.py                              # process_data 待实现
│   ├── training_params.json                       # 官方默认值
│   ├── public_tests.example.json                  # 练习示例（与起步数据不重合，官方数值未在 PDF 中）
│   ├── T2-model-test.py                           # 真评测：函数 + 数据 + 真训练 LoRA + 公开点
│   └── T2-local-test.py                           # 快速自测：F01/F02 + 数据标签 + 参数
├── T3.lmcc  T3-statement.md
│   ├── T3-local-test.py                           # Rich 延迟加载审计（静态 + 运行时）
│   └── T3-workspace/README.md                     # Rich 源码获取与练习说明
├── 真题原文.pdf / 题解.pdf
├── README-试卷.md
└── .lmcc/runtime.json
```

## 怎么用

1. 解压到任意目录（不要放 `%USERPROFILE%\.lmcc-ide`），用 LMCC-IDE 打开 `T1.lmcc` / `T2.lmcc` / `T3.lmcc`。
2. **T1**：在「作答」里写 System Prompt（`T1-answer.txt` → 提交时归档为 `system_prompt.txt`）。
   官方限制 300 Token；`T1-model-test.py` 用 Qwen3-0.6B 自带分词器精确计数并真跑公开点。
3. **T2**：改 `train.jsonl`、实现 `submission.py` 的 `process_data`、用表单调五项参数；
   本地真评测 `python T2-model-test.py`（加载 Qwen3-0.6B、按参数真训练 LoRA、跑公开点；CPU 上每步约 2–3 秒，默认 10 条样例约 20–30 秒）；
   只想秒级查函数/数据：`python T2-model-test.py --skip-train` 或 `python T2-local-test.py`。
4. **T3**：`agent` 题型，本地只有题面；按 `T3-workspace/README.md` 取 Rich 源码后，
   运行 `python T3-local-test.py --rich-dir T3-workspace/rich` 审计 7 项延迟加载。

## 本地测试脚本与 runtime.model

三道题各有一个本地脚本：

| 题 | 脚本 | 接入方式 | 说明 |
| --- | --- | --- | --- |
| T1 | `T1-model-test.py`（执行）/ `T1-local-test.py`（只读） | `localTest.script` = model test；`evaluationCode` = model test | 加载 Qwen3-0.6B，逐条生成并比对 5 个公开点（CPU 约 3–4 分钟）；静态脚本可秒级自检 |
| T2 | `T2-model-test.py`（执行）/ `T2-local-test.py`（只读快速） | `localTest.script` = model test；`evaluationCode` = model test | 加载 Qwen3-0.6B，按 `training_params.json` 在 CPU 上真训练 LoRA（纯 torch，无 peft），再跑 4 个练习公开点；本地满分 60（函数 20 + 模型 40） |
| T3 | `T3-local-test.py` | 仅 `evaluationCode`（只读） | `agent` 题按 LMCC 规则**不能声明 `localTest`**，需手动运行；静态扫描模块级 import + 新进程运行时检查 |

`.lmcc/runtime.json` 里的模型声明（按 `~/lmcc-studio` 读取器的规范）：

```json
"model": {
  "source": "fixed",
  "name": "Qwen3-0.6B",
  "path": "/home/marvin/.lmcc/models/Qwen3-0.6B",
  "repo": "Qwen/Qwen3-0.6B",
  "autoDownload": true
}
```

- `source` 只能是 `userSettings` / `fixed`；`fixed` 必须有 `path`（建议绝对路径，会原样作为 `MODEL_NAME` 传给评测进程），`userSettings` 不能有 `path`；
- `autoDownload: true` 时必须给 `repo`；可选 `endpoint`（如 `https://hf-mirror.com`）；
- 启动评测时：`path` 下已有 `config.json` 就直接用；否则优先从 ModelScope 下载到
  `~/.lmcc/models/<name>`，失败再走 `hf-mirror.com`，下载完把本地路径作为 `MODEL_NAME` 传给评测脚本；
- 模型目录可用 `LMCC_MODEL_ROOT` 覆盖，超时用 `LMCC_MODEL_TIMEOUT_MS`；
- 评测器调用脚本的方式是 `<venv python> -u <script> --mode grading`（可切 `demo`），cwd 为脚本所在目录；
  可用环境变量包括 `LMCC_QUESTION_ROOT/ID/TYPE/FILE`、`LMCC_PROBLEM_FILE`、`LMCC_EVALUATION_SCRIPT`、
  `LMCC_RUNTIME_ID`、`LMCC_EVALUATION=1`、`MODEL_NAME`、`LMCC_MODEL_PATH`；
- 退出码 0 为成功，非 0 直接判失败；stdout 末尾会输出一行 `{"ok": true|false, ...}` 供面板解析。

## T2 本地真评测做了什么

`T2-model-test.py` 按官方流程在本地复刻 T2：

1. **函数点 F01/F02**：导入 `submission.process_data`，比对题面给出的两组用例（各 10 分）；
2. **数据与参数检查**：`train.jsonl` 1–60 条、≤256 KiB、标签按规则复核；`training_params.json` 五
   项字段与范围；`submission.py` ≤16000 字符、只用 `json`/`math`、无文件/网络/打印调用；
3. **训练前置检查**：用 Qwen3-0.6B 真实分词器渲染 `system+user+assistant` 聊天模板，每条训练消息
   必须 ≤192 Token（超出平台直接拒绝）；训练输入与公开模型测试输入删空白后不得相同
   （`public_tests.example.json` 是练习示例时降级为提醒，换成官方 `public_tests.json` 后按拒绝处理）；
4. **真训练 LoRA**：按 `training_params.json` 的 `epochs`/`learningRate`/`loraRank`/`batchSize`/
   `gradAccum`，在 CPU 上用纯 torch 给 `q/k/v/o_proj` 注入 LoRA 并训练（不依赖 peft）；
   损失只在 assistant 部分计算，训练时限默认 480 秒（可用 `--max-train-seconds` 调整）；
5. **公开模型点**：训练后对 4 个练习公开点逐条生成（固定 system Prompt、`enable_thinking=False`、
   贪心、最多 64 新 Token），解析出 JSON 整数数组并与答案精确比对（各 10 分）。

常用参数：

```bash
python T2-model-test.py --mode grading          # 完整真评测
python T2-model-test.py --skip-train            # 秒级：只查函数/数据/参数/代码
python T2-model-test.py --limit 2               # 只跑前 2 个公开点
python T2-model-test.py --case X03              # 只跑一个点
python T2-model-test.py --max-train-seconds 300 --threads 8
```

注意：起步的 10 条样例 + 默认参数只有 3 个训练步（约 7 秒），模型分通常很低；
这正说明需要扩充 `train.jsonl` 或增大 `epochs`。实测 40 条数据（不含练习公开点）+ `epochs=8`、`learningRate=0.0005`（80 步）可到 60/60，说明练习点能测出泛化。

限制：本地满分 60（函数 20 + 公开模型点 40），隐藏点 H01–H04 与平台训练实现细节无法复刻，
分数只用于练习时判断方向。脚本退出码 0，stdout 末尾输出
`{"ok": true|false, "score": ..., "max_score": ..., "function_score": ..., "model_score": ...}`。

## 与真实考场的差异

| 项目 | 真实考场 | 本包 |
| --- | --- | --- |
| T1 计数 | Qwen3-0.6B 分词器 | GLM-4 近似 |
| T2 题型 | 平台训练题（三份作答文件） | `files` + 上传/文件/参数三个作答项（0.1.3 的 `training` 类型硬性要求恰好 2 个文件） |
| T2 公开测试值 | `public_tests.json`（PDF 未列出） | `public_tests.example.json` 为按规则构造的练习示例 |
| T2 训练 | 平台 LoRA（6 次机会、10 分钟/次、隐藏点） | 本地纯 torch 复刻 LoRA 训练 + 4 个练习公开点；隐藏点不可得，满分 60 |
| T3 工作区 | Rich 固定提交 + AGENTS.md | 只有题面与获取说明（未内置源码） |
| 评分 | 平台统一评测公开+隐藏点 | 本地自测只覆盖公开函数点与静态规则 |

## 参考答案（T2 `process_data`）

```python
def process_data(records):
    result = []
    for record in records:
        if not isinstance(record, dict):
            continue
        value_in = record.get("input")
        value_out = record.get("output")
        if not isinstance(value_in, str) or not isinstance(value_out, str):
            continue
        result.append({
            "messages": [
                {"role": "user", "content": value_in},
                {"role": "assistant", "content": value_out},
            ]
        })
    return result
```

## 自检

```bash
python3 ../tools/validate_lmcc.py T1.lmcc
python3 ../tools/validate_lmcc.py T2.lmcc
python3 ../tools/validate_lmcc.py T3.lmcc
python3 ../tools/validate_paper.py .
```
