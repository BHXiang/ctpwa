"""静态源码/头文件/include 图审计 helper（供 contracts/ 共用）。

原来在 test_architecture_boundaries / test_m2_boundaries / test_runtime_boundaries /
test_pure_host_model / test_p2c_* 中各自复制；集中到这里，断言语义而非格式细节。
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .paths import INCLUDE_DIR, REPO_ROOT, SRC_DIR

_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', flags=re.M)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.S)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")


def strip_comments(text: str) -> str:
    """去掉 C/C++ 注释（保留字符串内容与换行结构，静态正则审计用）。

    单遍状态机：先识别字符串/字符字面量与注释，避免 ``//`` 注释里的 ``/*``
    （如 ``NULL/*p``）把后续代码/``#include`` 误当块注释吞掉。
    """
    out: list[str] = []
    state = "code"
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if state == "code":
            if c == '"':
                state = "str"
                out.append(c)
                i += 1
            elif c == "'":
                state = "chr"
                out.append(c)
                i += 1
            elif c == "/" and i + 1 < n and text[i + 1] == "/":
                state = "line"
                out.append("  ")
                i += 2
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                state = "block"
                out.append("  ")
                i += 2
            else:
                out.append(c)
                i += 1
        elif state == "line":
            if c == "\n":
                state = "code"
                out.append(c)
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                state = "code"
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        else:  # str / chr
            quote = '"' if state == "str" else "'"
            if c == "\\" and i + 1 < n:
                out.append(text[i : i + 2])
                i += 2
            else:
                out.append(c)
                i += 1
                if c == quote:
                    state = "code"
    return "".join(out)


def mask_strings(text: str) -> str:
    """把字符串/字符字面量替换为空串（避免正则命中字符串内容）。"""
    out = []
    state = "code"
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if state == "code":
            if c == '"':
                out.append(c)
                state = "str"
            elif c == "'":
                out.append(c)
                state = "chr"
            elif c == "/" and i + 1 < n and text[i + 1] == "/":
                state = "line"
                out.append("  ")
                i += 2
                continue
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                state = "block"
                out.append("  ")
                i += 2
                continue
            else:
                out.append(c)
            i += 1
        elif state == "line":
            if c == "\n":
                state = "code"
                out.append(c)
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                state = "code"
                out.append("  ")
                i += 2
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif state in ("str", "chr"):
            quote = '"' if state == "str" else "'"
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            else:
                out.append(" ")
                if c == quote:
                    state = "code"
                i += 1
    return "".join(out)


def strip_comments_and_strings(text: str) -> str:
    """去注释并屏蔽字符串字面量；比单独 strip_comments 更适合正则审计。"""
    return mask_strings(text)


def read_text(path: Path | str) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_repo(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def code_of(path: Path | str) -> str:
    return strip_comments(read_text(path))


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def includes(path: Path | str) -> list[str]:
    """返回文件里 ``#include <...>`` / ``#include "..."`` 的目标。"""
    text = strip_comments(read_text(path))
    return _INCLUDE_RE.findall(text)


def norm_include(inc: str) -> str:
    return inc.replace("\\", "/")


_ROOT_HEADER_RE = re.compile(
    r"^(?:T[A-Z]\w*|Rtypes\w*|RVersion|RConfigure|RConfig|Riostream|RStrstream|"
    r"DllImport|Api|ESTLType)(?:\.h)?$"
)
_ROOT_HEADER_DIR_RE = re.compile(r"^(?:Math|ROOT|Fit)/.+\.(?:h|hpp|hh)$")


@lru_cache(maxsize=1)
def _local_header_basenames() -> frozenset[str]:
    files, _ = build_local_include_index()
    return frozenset(Path(p).name for p in files)


def is_root_include(inc: str) -> bool:
    """``#include`` 目标是否是 ROOT 头（排除仓库自己的同名 T* 头，如 TGenPhaseSpaceSource.h）。"""
    n = norm_include(inc)
    base = Path(n).name
    if base in _local_header_basenames():
        return False
    return bool(_ROOT_HEADER_RE.match(base) or _ROOT_HEADER_DIR_RE.match(n))


def rel_repo_path(path: Path | str) -> str:
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def is_analysis_header(inc: str) -> bool:
    n = norm_include(inc)
    return n == "Analysis.h" or n.endswith("/Analysis.h")


@lru_cache(maxsize=1)
def build_local_include_index():
    """本地 include 解析索引：相对路径与 basename 均映射到仓库内文件。"""
    files: dict[str, Path] = {}
    for root in (INCLUDE_DIR, SRC_DIR):
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp"):
                files[rel_repo_path(p)] = p
    by_name: dict[str, list[str]] = {}
    for rel, p in files.items():
        by_name.setdefault(p.name, []).append(rel)
    return files, by_name


def resolve_include(inc: str, files, by_name) -> list[str]:
    n = norm_include(inc)
    if n in files:
        return [n]
    return list(by_name.get(Path(n).name, []))


def transitive_reaches(start_rel: str, target_rel: str) -> list[str] | None:
    """在本地头文件依赖图中 BFS；返回从 start 到 target 的 include 路径。"""
    files, by_name = build_local_include_index()
    if start_rel not in files:
        raise KeyError(f"找不到源文件 {start_rel}")
    parent: dict[str, str | None] = {start_rel: None}
    stack = [start_rel]
    while stack:
        cur = stack.pop()
        for inc in includes(files[cur]):
            for nxt in resolve_include(inc, files, by_name):
                if nxt == target_rel:
                    chain = [nxt]
                    x: str | None = cur
                    while x is not None:
                        chain.append(x)
                        x = parent[x]
                    return list(reversed(chain))
                if nxt not in parent:
                    parent[nxt] = cur
                    stack.append(nxt)
    return None


def external_includes(start_rel: str) -> tuple[set[str], set[str]]:
    """返回 ``(外部 include 名集合, 本地可达文件集合)``。"""
    files, by_name = build_local_include_index()
    seen: set[str] = set()
    external: set[str] = set()
    stack = [start_rel]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for inc in includes(files[cur]):
            local = resolve_include(inc, files, by_name)
            if local:
                for nxt in local:
                    if nxt not in seen:
                        stack.append(nxt)
            else:
                external.add(norm_include(inc))
    return external, seen
