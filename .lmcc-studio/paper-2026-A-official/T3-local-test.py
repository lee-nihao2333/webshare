#!/usr/bin/env python3
"""T3 Rich 按需导入 · 本地审计脚本。

不运行考试平台，而是在本地检查 Rich 源码是否满足题目要求的“导入时不加载重依赖”：
- 静态：扫描模块级 import，找出 configparser / inspect / json / fractions / emoji 数据表的加载点；
- 运行时：在新 Python 进程里只导入目标模块，检查对应依赖是否出现在 sys.modules。

用法：
  python T3-local-test.py --rich-dir T3-workspace/rich
  python T3-local-test.py --rich-dir ../rich --static-only
  python T3-local-test.py --rich-dir ../rich --runtime-only

注意：这是练习用审计工具，不是官方评分器；初始代码通常会全部报“未通过”，修改后再跑。
退出码：0 全部通过；1 有违规；2 参数/目录问题。
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (Rich 模块, 导入时不应加载的模块, 需求编号)
RUNTIME_CHECKS = [
    ("rich.theme", "configparser", "1 主题配置"),
    ("rich.emoji", "rich._emoji_codes", "2/3 表情数据表"),
    ("rich.protocol", "inspect", "4 对象渲染协议"),
    ("rich.repr", "inspect", "5 自动对象表示"),
    ("rich.json", "json", "6 JSON 展示"),
]

# 文件 → 不应在模块级导入的依赖（用于静态扫描）
STATIC_RULES = {
    "theme.py": {"configparser": "1 主题配置"},
    "emoji.py": {"_emoji_codes": "2/3 表情数据表"},
    "protocol.py": {"inspect": "4 对象渲染协议"},
    "repr.py": {"inspect": "5 自动对象表示"},
    "json.py": {"json": "6 JSON 展示"},
}


def top_level_imports(tree: ast.AST):
    """只取模块级 import（不进入函数/类内部；try/if/with 等仍算模块级）。"""
    results: list[tuple[int, str]] = []
    module_types = (ast.If, ast.Try, ast.With, ast.For, ast.While)

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Import):
                for alias in child.names:
                    results.append((child.lineno, alias.name))
            elif isinstance(child, ast.ImportFrom):
                base = child.module or ""
                for alias in child.names:
                    results.append((child.lineno, f"{base}.{alias.name}".strip(".")))
            if isinstance(child, module_types):
                walk(child)

    walk(tree)
    return results


def static_scan(rich_dir: Path) -> list[tuple[str, int, str, str]]:
    """返回 [(文件, 行, 导入名, 需求)] 违规列表。"""
    violations = []
    for path in sorted(rich_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError as error:
            print(f"  ! 跳过无法解析的文件 {path}: {error}")
            continue
        rules = STATIC_RULES.get(path.name)
        for line, imported in top_level_imports(tree):
            if rules:
                for forbidden, label in rules.items():
                    if forbidden in imported.split("."):
                        violations.append((str(path), line, imported, label))
            if path.name in ("layout.py", "ratio.py", "region.py") and imported.split(".")[0] == "fractions":
                violations.append((str(path), line, imported, "7 布局空间分配"))
    return violations


def runtime_check(rich_dir: Path, module: str, forbidden: str) -> tuple[bool, str]:
    code = (
        "import importlib, json, sys\n"
        f"importlib.import_module({module!r})\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(rich_dir) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(rich_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        return False, f"{module}: 导入超时"
    if result.returncode != 0:
        return False, f"{module}: 导入失败（{result.stderr.strip().splitlines()[-1] if result.stderr.strip() else '未知错误'}）"
    try:
        loaded = set(json.loads(result.stdout.strip().splitlines()[-1]))
    except Exception:
        return False, f"{module}: 无法解析子进程输出"
    if forbidden in loaded:
        return False, f"{module}: 导入时加载了 {forbidden}"
    return True, f"{module}: 未加载 {forbidden}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rich-dir", default=str(HERE / "T3-workspace" / "rich"))
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument("--runtime-only", action="store_true")
    parser.add_argument("--mode", choices=["demo", "grading"], default="grading")
    args = parser.parse_args()

    rich_dir = Path(args.rich_dir).resolve()
    if not (rich_dir / "rich").is_dir():
        print(f"找不到 Rich 源码目录：{rich_dir}/rich")
        print("请先按 T3-workspace/README.md 获取 Rich 固定提交，再运行本脚本。")
        print(json.dumps({"ok": False, "script": "T3-local-test.py", "error": "rich_dir_missing"}, ensure_ascii=False))
        return 2

    failures = 0
    if not args.runtime_only:
        print("== 静态扫描（模块级 import）==")
        violations = static_scan(rich_dir / "rich")
        if violations:
            for file, line, imported, label in violations:
                print(f"  ✗ {file}:{line} 模块级导入 {imported}（{label}）")
            failures += len(violations)
        else:
            print("  · 没有发现模块级重依赖导入")

    if not args.static_only:
        print("\n== 运行时检查（全新进程）==")
        for module, forbidden, label in RUNTIME_CHECKS:
            ok, message = runtime_check(rich_dir, module, forbidden)
            print(f"  {'·' if ok else '✗'} {label}：{message}")
            if not ok:
                failures += 1

    if failures:
        print(f"\n共 {failures} 项未通过（初始代码通常如此，按需改成延迟加载后再跑）")
        print(json.dumps({"ok": False, "script": "T3-local-test.py", "failures": failures}, ensure_ascii=False))
        return 1
    print("\n全部通过")
    print(json.dumps({"ok": True, "script": "T3-local-test.py"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
