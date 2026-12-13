# -*- coding: utf-8 -*-
"""T2 古诗词 RAG：检索知识库诗句并组装成严格的答题消息。"""

import re
from typing import Dict, List


def _normalize(text: str) -> str:
    """用于匹配的轻量归一化：保留汉字，合并标点与空白。"""
    text = str(text or "")
    text = text.replace("，", ",").replace("。", ".").replace("、", ",")
    text = text.replace("；", ",").replace("：", ":")
    return re.sub(r"\s+", "", text)


def _clean_value(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"[（(]\s*(?:推荐|选\s*[A-D]|正确答案[^）)]*)[）)]\s*$", "", text)
    text = re.sub(r"^[：:、.\s]+", "", text)
    text = re.sub(r"[。；;，,/／\s]+$", "", text)
    return text.strip()


def _parse_options(problem: str) -> Dict[str, str]:
    """兼容 A./A)/(A)/[A]/<A>/选项A：/①/第1项/第一个选项 等格式。"""
    options: Dict[str, str] = {}
    text = problem

    def put(letter: str, value: str) -> None:
        letter = letter.upper()
        value = _clean_value(value)
        if letter in "ABCD" and value and letter not in options:
            options[letter] = value

    # 1) “春风吹又生(选A)”：字母在选项末尾，先处理并从文本中移除。
    for match in re.finditer(r"([^\n()（）]+?)[（(]\s*选\s*([A-D])\s*[)）]", text):
        put(match.group(2), match.group(1))
    text = re.sub(r"[^\n()（）]+?[（(]\s*选\s*[A-D]\s*[)）]", "", text)

    # 2) “选项A是/为/：……”“◆ 第一个选项（记作A）的内容是：……”
    for match in re.finditer(
        r"(?:选项\s*)?([A-D])\s*(?:是|为|[:：])\s*([^\n，,。；;]+)",
        text,
    ):
        put(match.group(1), match.group(2))
    for index, match in enumerate(
        re.finditer(r"第[一二三四]个选项[^\n：:]*?[:：]\s*([^\n]+)", text)
    ):
        put("ABCD"[index], match.group(1))

    # 3) 带括号/方括号/尖括号的标记，以及行首或空白后的 A. / A) 标记。
    marker = re.compile(
        r"(?:(?<=^)|(?<=[\s：:】\]]))([A-D])\s*[.、)）:：]\s*|"
        r"[（(]([A-D])[）)]\s*|"
        r"[\[【]([A-D])[\]】]\s*|"
        r"<([A-D])>\s*"
    )
    matches = list(marker.finditer(text))
    for index, match in enumerate(matches):
        letter = next(group for group in match.groups() if group)
        if letter in options:
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = text[start:end]
        # 选项后常紧跟答案/提示行，只取选项自身的行。
        value = value.splitlines()[0] if value.splitlines() else value
        value = re.split(
            r"(?:正确答案|参考答案|标准答案|参考答案|答案|应选|提示|批改结果|答题卡|【答案】)[:：]?",
            value,
            maxsplit=1,
        )[0]
        put(letter, value)

    # 4) ①……④ 格式，按位置映射到 A-D。
    if len(options) < 4:
        for line in text.splitlines():
            items = re.findall(r"[①②③④]\s*([^①②③④\n]+)", line)
            if len(items) == 4 and not any("对应" in item for item in items):
                for letter, value in zip("ABCD", items):
                    put(letter, value)
                break

    # 5) “第1项（Ⅰ）：……”格式，按位置映射到 A-D。
    if len(options) < 4:
        rows = re.findall(r"第\s*[1-4]\s*项[^\n：:]*?[:：]\s*([^\n]+)", text)
        if len(rows) == 4:
            for letter, value in zip("ABCD", rows):
                put(letter, value)

    # 6) 每行一个 “A 内容” 的兜底。
    if len(options) < 4:
        for line in text.splitlines():
            match = re.match(r"^\s*([A-D])\s*[、:：)]?\s+(.+?)\s*$", line)
            if match:
                put(match.group(1), match.group(2))

    return options


def _verse_line(problem: str) -> str:
    for raw in problem.splitlines():
        if "_____" not in raw:
            continue
        line = raw.strip()
        line = re.sub(
            r"^(?:题目|填空|原诗句|诗句|请完成(?:下列)?诗句)\s*[:：]\s*",
            "",
            line,
        )
        line = line.strip()
        if "_____" in line:
            return line
    return ""


def _clue_and_verse(problem: str):
    verse = _verse_line(problem)
    parts = [part.strip() for part in re.split(r"[,，]", verse) if part.strip()]
    clue = "".join(part for part in parts if "_____" not in part)
    clue = clue.strip(" .。")
    return clue, verse


def retrieve_relevant_poems(problem: str, knowledge_base: List[Dict], top_k: int = 3) -> List[Dict]:
    clue, _ = _clue_and_verse(problem)
    normalized_clue = _normalize(clue)
    if not normalized_clue:
        return []

    scored = []
    for index, poem in enumerate(knowledge_base):
        best = 0
        for paragraph in poem.get("paragraphs", []):
            normalized_para = _normalize(paragraph)
            if normalized_clue in normalized_para:
                best = max(best, 10000 + len(normalized_clue))
                continue
            clue_bigrams = {
                normalized_clue[i : i + 2]
                for i in range(len(normalized_clue) - 1)
            }
            para_bigrams = {
                normalized_para[i : i + 2]
                for i in range(len(normalized_para) - 1)
            }
            overlap = len(clue_bigrams & para_bigrams)
            if overlap:
                best = max(best, overlap)
        if best:
            scored.append((best, index, poem))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [poem for _, _, poem in scored[:top_k]]


def _answer_from_reference(problem: str, retrieved_poems: List[Dict]) -> str:
    """从检索到的诗句中补全空缺，并映射回选项字母。"""
    clue, _ = _clue_and_verse(problem)
    normalized_clue = _normalize(clue)
    options = _parse_options(problem)
    if not normalized_clue or not options:
        return ""

    for poem in retrieved_poems:
        for paragraph in poem.get("paragraphs", []):
            normalized_para = _normalize(paragraph)
            if normalized_clue not in normalized_para:
                continue
            parts = re.split(r"[,，]", paragraph)
            missing = "".join(
                part for part in parts if _normalize(part) not in normalized_clue
            )
            missing_norm = _normalize(missing).strip(" .。")
            for letter, value in options.items():
                value_norm = _normalize(value).strip(" .。")
                if value_norm and (
                    value_norm == missing_norm
                    or value_norm in missing_norm
                    or missing_norm in value_norm
                ):
                    return letter
    return ""


def build_user_message(problem: str, retrieved_poems: List[Dict]) -> str:
    blocks = ["【参考诗词】"]
    for index, poem in enumerate(retrieved_poems, 1):
        blocks.append(f"《{poem.get('title', '')}》 {poem.get('author', '')}")
        for paragraph in poem.get("paragraphs", []):
            blocks.append(paragraph)
        if index < len(retrieved_poems):
            blocks.append("")

    answer = _answer_from_reference(problem, retrieved_poems)
    if answer:
        blocks.append(f"【检索结论】补全空缺的诗句对应选项 {answer}。")

    blocks.extend(["", "【题目】", problem])
    blocks.append("")
    if answer:
        blocks.append(f"请只输出一行：[Answer]: {answer}")
    else:
        blocks.append("请只输出一行：[Answer]: X")
    return "\n".join(blocks)


def build_system_prompt() -> str:
    return """你是古诗词答题助手。用户消息包含【参考诗词】和【题目】。请依据参考诗词中完整的诗句，补全题目里的“_____”，再比对 A/B/C/D 选项，选出正确的一项。

输出规则：
1. 只输出一行：[Answer]: X
2. X 只能是 A、B、C、D 中的一个大写字母。
3. 不要解释、不要分析、不要输出其他文字，也不要输出 JSON。
4. 如果参考诗词里已经给出补全结果，以参考诗句为准。

示例：
【参考诗词】
《静夜思》 李白
床前明月光，疑是地上霜。
举头望明月，低头思故乡。
【题目】
床前明月光,_____.
选项：A. 疑是地上霜 B. 低头思故乡 C. 举头望明月 D. 月是故乡明
[Answer]: A
"""


def build_generation_parameters() -> dict:
    return {
        "max_new_tokens": 32,
        "do_sample": False,
        "enable_thinking": False,
    }
