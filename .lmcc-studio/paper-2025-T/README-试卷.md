# 2025 LMCC 第二轮真题（青少年组 LMCC-T）

> **来源**：CCF 官方 [《首次LMCC试题解析及第二轮代码下载》](https://lmcc.ccf.org.cn/101/1002/10195.html) 页面提供的
> “第二轮代码”ZIP（2025-11-28 发布）。本包是把它原样整理成 `.lmcc` 试卷格式，
> `T*/README.md`、`T*/evaluate.py`、`T*/submission.py`、`data/`、`考试必读.md` **均未改动**。

## 包含的题目

| 题号 | 标题 | 题型 | 评分 |
| --- | --- | --- | --- |
| T1 | 小小古诗词助手（格式标准化） | files | 10 题 × 5 分 = 50 分 |
| T2 | 小小古诗词助手（检索作答） | files | 10 题 × 5 分 = 50 分 |

- 题型统一为 `files`（答案只有 `submission.py` 一个文件），`statement` 直接指向原始 `README.md`。
- `evaluate.py` 与 `data/` 是题目素材与评测程序，**不参与提交**，只作为 `evaluationCode` / 本地参考。

## 目录

```
paper-2025-T/
├── T1.lmcc / T2.lmcc          # 题目描述（LMCC/1 + JSON）
├── T1/  T2/                   # 原题文件：README.md、evaluate.py、submission.py、data/
├── ├── T1/data/test_data.jsonl   # T1 测试数据
├── T2/data/                  # tangshi.json + test_data.jsonl
├── 考试必读.md                 # 官方考试说明
└── .lmcc/runtime.json         # lmcc-python-3.12 + localEvaluation
```

## 怎么用

1. 解压到任意目录（不要放 `%USERPROFILE%\.lmcc-ide`），用 LMCC-IDE 打开 `T1.lmcc`；
2. 在“作答”面板打开 `T1/submission.py`，只改这个文件；
3. 题面就是 `T1/README.md`（含要求、接口、评分、公开测试说明）；
4. 不要修改 `evaluate.py` 与 `data/`（原题明确要求）。

## 本地运行的现实限制

官方 `evaluate.py` 是为考场环境写的，开头就有：

```python
import torch_npu          # Ascend NPU
import mindnlp            # MindSpore NLP
```

并且默认模型路径写死在作者机器上：

```python
model_path = os.environ.get("MODEL_NAME", "/home/ma-user/Qwen/Qwen/Qwen3-0.6B")
```

因此在本机（普通 CPU、无 `torch_npu`/`mindnlp`）直接运行会 `ModuleNotFoundError`，**这是预期行为**。
若要本地复现评测，需要：

- Ascend NPU + `torch_npu`，或自行把 `import torch_npu` 改成 CPU 路径；
- `mindspore==2.7.0` + `mindnlp==0.5.0`（2025 官方环境，见 `考试必读.md` / 环境配置 PDF）；
- Qwen3-0.6B 权重，并把 `MODEL_NAME` 指向它。

LMCC-IDE 自带的 `lmcc-python-3.12` 运行时（torch 2.4.0+cpu / transformers 4.55）**没有** `torch_npu` 与 `mindnlp`，
所以命令面板的 `LMCC: Run Evaluation` 也会在导入阶段失败——本包保留原文件，主要用于读题与写 `submission.py`。

## 自检

```bash
python3 ../tools/validate_paper.py paper-2025-T
python3 ../tools/validate_paper.py paper-2025-T.zip
```
