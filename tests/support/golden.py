"""golden 数值文件的读写 helper（``tests/golden/``）。"""

from __future__ import annotations

from .paths import GOLDEN_DIR


def load_golden(name: str) -> float:
    p = GOLDEN_DIR / name
    if not p.exists():
        raise FileNotFoundError(
            f"golden 文件不存在: {p}. 先运行 tests/update_golden.py 生成。"
        )
    return float(p.read_text().strip())


def save_golden(name: str, value) -> None:
    GOLDEN_DIR.mkdir(exist_ok=True)
    (GOLDEN_DIR / name).write_text(
        value if isinstance(value, str) else f"{value:.16g}\n"
    )
