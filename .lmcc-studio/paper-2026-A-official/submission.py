"""T2 传感器读数整理：实现 process_data(records)。

规则（见 T2-statement.md）：
- 保持记录顺序，每条记录返回 {"messages": [user, assistant]}；
- input/output 原样放入 content，保留空白与重复记录；
- 忽略其他字段；不添加 system 消息；
- 只可用基本 Python 与 json、math；不读写文件、不访问网络；
- 代码最多 16000 字符。
"""

import json
import math


def process_data(records):
    """把 [{"input": ..., "output": ...}, ...] 转成训练消息列表。"""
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