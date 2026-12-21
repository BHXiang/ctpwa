"""临时 YAML 配置构造/改写 helper。

目标：测试不再手写脆弱的 ``text.replace(...)`` 而不校验命中次数；改写后的配置
默认解析校验；需要跨 cwd 的临时配置可选择把 ``./data/...`` 注入为绝对路径。
"""

from __future__ import annotations

import re
from pathlib import Path

from .paths import CONFIGS_DIR, DATA_DIR, config_path as _config_path

_REL_DATA_RE = re.compile(r'"\./data/([^"]+)"')


def read_config(name_or_path) -> str:
    return _config_path(name_or_path).read_text(encoding="utf-8")


def replace_exact(text: str, old: str, new: str, *, count: int = 1, label: str = "") -> str:
    """替换且断言命中次数，避免静默不命中。"""
    got = text.count(old)
    if got != count:
        raise AssertionError(
            f"replace_exact{(' ' + label) if label else ''}: 旧文本命中 {got} 次，"
            f"期望 {count} 次; snippet={old[:160]!r}"
        )
    return text.replace(old, new)


def absolutize_data_paths(text: str) -> str:
    """把 config 里 ``"./data/<file>"`` 改写为绝对路径（脱离 cwd 依赖）。"""
    return _REL_DATA_RE.sub(lambda m: f'"{DATA_DIR / m.group(1)}"', text)


def write_config(path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def inject_precision(text: str, precision: str) -> str:
    return f"precision: {precision}\n{text}"


def derive_config(
    tmp_path,
    base,
    *,
    name: str | None = None,
    prepend: str = "",
    replacements=None,
    append: str = "",
    absolutize: bool = True,
    validate: bool = True,
) -> Path:
    """从已有 config 派生临时配置。

    ``replacements`` 可为 ``{old: new}`` 或 ``[(old, new), (old, new, count)]``；
    每项默认要求恰好命中 1 次。``validate=True`` 时用 ``ctpwa.decayinfo`` 校验
    派生结果有效（负例测试传 ``validate=False``）。
    """
    text = read_config(base)
    if prepend:
        text = prepend + text
    if replacements:
        items = replacements.items() if isinstance(replacements, dict) else replacements
        for item in items:
            if len(item) == 3:
                old, new, count = item
            else:
                old, new = item
                count = 1
            text = replace_exact(text, old, new, count=int(count))
    if append:
        text = text + append
    if absolutize:
        text = absolutize_data_paths(text)
    stem = Path(str(base)).stem
    path = Path(tmp_path) / (name or f"{stem}_derived.yml")
    write_config(path, text)
    if validate:
        import ctpwa

        info = ctpwa.decayinfo(str(path))
        if not info.isValid():
            raise AssertionError(
                f"派生配置无效: {path}; errors={list(info.errors())}"
            )
    return path


def write_minimal_config(tmp_path, body: str, *, name: str = "config.yml",
                         validate: bool = True) -> Path:
    """写一段完整 config 文本并（可选）解析校验。"""
    path = write_config(Path(tmp_path) / name, body)
    if validate:
        import ctpwa

        info = ctpwa.decayinfo(str(path))
        if not info.isValid():
            raise AssertionError(f"配置无效: {path}; errors={list(info.errors())}")
    return path


__all__ = [
    "CONFIGS_DIR",
    "read_config",
    "replace_exact",
    "absolutize_data_paths",
    "write_config",
    "inject_precision",
    "derive_config",
    "write_minimal_config",
]
