"""测试路径常量与定位 helper。

所有路径都从本文件绝对推导，不依赖当前工作目录；测试需要临时文件时用
``tmp_path``，需要跨运行保留的构建产物放 ``build/`` 下。
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = REPO_ROOT / "tests"
CONFIGS_DIR = TESTS_DIR / "configs"
DATA_DIR = TESTS_DIR / "data"
GOLDEN_DIR = TESTS_DIR / "golden"
BASELINES_DIR = TESTS_DIR / "baselines"
EXAMPLE_DIR = REPO_ROOT / "example"
INCLUDE_DIR = REPO_ROOT / "include"
SRC_DIR = REPO_ROOT / "src"

BUILD_DIR = REPO_ROOT / "build"
ARTIFACTS_DIR = BUILD_DIR / "test-artifacts"
PYTEST_ARTIFACTS_DIR = BUILD_DIR / "pytest-artifacts"

#: 测试运行时 cwd 固定到 tests/（过渡期兼容 config 内 `./data/...` 相对路径）。
CWD_TESTS_DIR = TESTS_DIR


def _with_suffix(name: str, suffix: str = ".yml") -> str:
    name = str(name)
    return name if name.endswith(suffix) else f"{name}{suffix}"


def config_path(name: str) -> Path:
    """`configs/<name>.yml`；允许传带扩展名或绝对路径。"""
    p = Path(str(name))
    if p.is_absolute():
        return p
    for base in (TESTS_DIR, None):
        cand = (base / p) if base is not None else p
        if cand.exists():
            return cand.resolve()
    if p.suffix in (".yml", ".yaml"):
        return CONFIGS_DIR / p.name
    return CONFIGS_DIR / f"{name}.yml"


def data_path(name: str) -> Path:
    """`data/<name>`；允许传绝对路径或相对 tests/ 的路径。"""
    p = Path(str(name))
    if p.is_absolute():
        return p
    if p.exists() and p.is_file():
        return p.resolve()
    return DATA_DIR / str(name)


def golden_path(name: str) -> Path:
    return GOLDEN_DIR / name


def baseline_path(name: str) -> Path:
    return BASELINES_DIR / name


def rel_repo(path: Path | str) -> str:
    """仓库内路径 → 相对仓库根的 posix 字符串（给静态审计/日志用）。"""
    p = Path(path).resolve()
    return p.relative_to(REPO_ROOT).as_posix()


def ensure_dir(path: Path | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
