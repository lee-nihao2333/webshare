# 训练数据清洗

你收到一份用于指令微调的 JSONL 数据集 `dataset.jsonl`，以及训练参数
`training_params.json`。数据中混入了空指令、重复样本和格式错误。

## 任务

1. 逐行读取 `dataset.jsonl`，删除无法解析 JSON 的行。
2. 删除 `instruction` 为空或全为空白的样本。
3. 按 `instruction` + `input` 去重，保留第一次出现的样本。
4. 统计清洗前后的样本数，并写入 `T3-report.md`（不要求提交）。
5. 保持 `training_params.json` 中的训练参数不变。

## 数据格式

每一行是一个 JSON 对象：

```json
{"instruction": "把下面的句子翻译成英文", "input": "今天天气很好", "output": "The weather is nice today."}
```

## 提示

- 不要修改 `output` 字段的内容。
- 清洗后的数据仍然必须是 UTF-8 编码的 JSONL。
- 如果某行只有空白字符，也视为空指令。

## 提交

- `dataset.jsonl`（必需）：清洗后的训练数据。
- `training_params.json`（必需）：训练参数文件。
