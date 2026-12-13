# example 试卷

这是一份用于演示 LMCC Studio 试卷识别功能的示例试卷，包含四道不同类型的
题目。它按 `PAPER-FORMAT.md` 的“根级题目”布局组织：所有 `.lmcc` 都在
试卷根目录，题面和答案文件也相对根目录解析。

## 题目

| 文件 | 题型 | 说明 |
| --- | --- | --- |
| `T1.lmcc` | files | 城市气温分析，包含一个答案文件和可选的说明文件 |
| `T2.lmcc` | prompt | SQL 解释器系统提示词 |
| `T3.lmcc` | training | 训练数据清洗，固定使用 `dataset.jsonl` + `training_params.json` |
| `T4.lmcc` | agent | 知识库助手智能体，不声明答案文件 |

## 目录

```text
example/
├── T1.lmcc … T4.lmcc
├── T1-statement.md … T4-statement.md
├── T1-answer.csv          # files 题答案
├── T1-notes.md            # 可选答案
├── system_prompt.txt      # prompt 题答案
├── dataset.jsonl          # training 题答案
├── training_params.json   # training 题答案
├── evaluate.py            # 本地评测脚本（示例）
├── README.md
├── assets/diagram.svg
├── data/city_temps.csv
└── .lmcc/
    ├── runtime.json       # 本地运行时配置
    └── contest.json       # 试卷归属信息（示例）
```

## 使用

1. 启动 LMCC Studio，程序会自动打开 `~/.lmcc-studio` 下的一份试卷；
2. 在左侧试卷选择器中切换到 `example`；
3. 在试卷概览中点击任意题目，进入题目阅读视图；
4. 双击左侧文件树中的 `.lmcc` 也可以直接打开单题。

## 说明

- `.lmcc` 第一行必须是 `LMCC/1`，第二行开始是 JSON，不能有空行。
- `runtime.json` 和 `contest.json` 是试卷级配置，四道题共用。
- 在题目阅读视图右侧的“评测机”面板点击“运行评测”，或点击标题栏的“评测”，
  LMCC Studio 会运行题目声明的 `localTest.script`（这里是 `evaluate.py`）。
- `evaluate.py` 通过 `LMCC_QUESTION_ID` 判断当前题目：`paper-t1` 只检查 T1，
  `paper-t3` 只检查 T3。脚本的 stdout / stderr 会实时显示在右侧输出区。
- T1 的示例答案可以通过评测；T3 的 `dataset.jsonl` 故意保留了重复行和空
  instruction，运行 T3 评测会显示未通过及具体行号。
- 示例中的答案文件仅用于演示，真实试卷请按题目要求填写。
