#!/usr/bin/env python3
"""ctpwa_rootio_runtime.py — ``ctpwa-rootio-runtime`` 顶层 console-script 启动器。

入口约束（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3 / §6.1）：runtime 入口必须
**不 import ctpwa 包**（否则会先执行 ctpwa/__init__.py：import torch、加载 _cpu/_cuda，
把宿主 OpenSSL/torch/扩展映射进构建/探针子进程）。本模块因此只做一件事：
按文件路径用 ``importlib.util.spec_from_file_location`` 加载 ``ctpwa/rootio_runtime.py``
并调用其 ``main(argv)``。

可被 console_scripts（``ctpwa-rootio-runtime = ctpwa_rootio_runtime:main``）、
``python ctpwa_rootio_runtime.py ...`` 或 ``python -c "import ctpwa_rootio_runtime; ..."`` 使用。
禁止 ``python -m ctpwa.rootio_runtime``（会先 import ctpwa）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_MODULE_NAME = "_ctpwa_rootio_runtime_impl"


def runtime_path() -> Path:
    """定位 ctpwa/rootio_runtime.py（不 import ctpwa）。"""
    here = Path(__file__).resolve()
    candidates = [
        # 仓库布局：<repo>/ctpwa_rootio_runtime.py + <repo>/ctpwa/rootio_runtime.py
        # 安装布局：site-packages/ctpwa_rootio_runtime.py + site-packages/ctpwa/rootio_runtime.py
        here.with_name("ctpwa") / "rootio_runtime.py",
        here.parent / "ctpwa" / "rootio_runtime.py",
        here.parent / "ctpwa" / "rootio_runtime.py",
    ]
    seen = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_file():
            return cand
    # 最后按 sys.path 找 ctpwa 包目录（仅看文件，不 import）
    for entry in sys.path:
        if not entry:
            continue
        cand = Path(entry) / "ctpwa" / "rootio_runtime.py"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "cannot locate ctpwa/rootio_runtime.py next to ctpwa_rootio_runtime.py or on sys.path; "
        "reinstall the ctpwa package or set CTPWA_ROOTIO_RUNTIME to the runtime script"
    )


def load_runtime():
    """按文件路径加载 ctpwa/rootio_runtime.py 模块（绝不 import ctpwa）。"""
    path = runtime_path()
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load rootio runtime module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    mod = load_runtime()
    return mod.main(argv)


if __name__ == "__main__":
    sys.exit(main())
