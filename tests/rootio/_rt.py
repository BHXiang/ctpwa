"""tests/rootio/_rt.py — 测试公共工具：按文件路径加载 runtime、构造环境、编译测试替身。

所有测试都**不 import ctpwa 包**（runtime 自身也禁止 import ctpwa）。
本沙箱 $HOME/.cache 可能只读：测试一律把 CTPWA_ROOTIO_CACHE 指到 pytest tmp_path 或
<repo>/build 下可写目录。
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

TESTS_ROOTIO_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_ROOTIO_DIR.parents[1]
RUNTIME_PATH = REPO_ROOT / "ctpwa" / "rootio_runtime.py"
LAUNCHER_PATH = REPO_ROOT / "ctpwa_rootio_runtime.py"
ROOTIO_CPP = REPO_ROOT / "ctpwa" / "rootio_src" / "rootio.cpp"
ROOTIO_ABI_H = REPO_ROOT / "ctpwa" / "rootio_src" / "rootio_abi.h"
HELPER_SRC = REPO_ROOT / "src" / "rootio" / "helper_main.cpp"
INCLUDE_DIR = REPO_ROOT / "include"
STUB_CPP = TESTS_ROOTIO_DIR / "stub_rootio.cpp"
STUB_RO_CPP = TESTS_ROOTIO_DIR / "stub_rootio_ro.cpp"
STUB_PROTOCOL_HEADER = INCLUDE_DIR / "rootio" / "RootIOProtocol.h"


def load_runtime(name: str = "ctpwa_rootio_runtime_test", path=None):
    """按文件路径加载 ctpwa/rootio_runtime.py（不 import ctpwa）。"""
    spec = importlib.util.spec_from_file_location(name, str(path or RUNTIME_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def base_env(cache_dir=None, **overrides) -> dict:
    """构造测试 env：去掉外部 rootio 覆盖变量，设置可写缓存目录。"""
    env = dict(os.environ)
    for key in (
        "CTPWA_ROOTIO_SO",
        "CTPWA_ROOTIO_HELPER",
        "CTPWA_ROOTIO_MODE",
        "CTPWA_ROOTIO_MAX_FRAME_BYTES",
        "CTPWA_ROOTIO_IO_TIMEOUT",
        "CTPWA_ROOTIO_DISABLE_BINUTILS",
        "CTPWA_ROOTIO_SRC",
    ):
        env.pop(key, None)
    if cache_dir is not None:
        env["CTPWA_ROOTIO_CACHE"] = str(cache_dir)
    for key, val in overrides.items():
        if val is None:
            env.pop(key, None)
        else:
            env[key] = str(val)
    return env


def run_runtime_cli(args, *, env=None, timeout: float = 180.0, script=RUNTIME_PATH):
    """以独立进程运行 runtime CLI，返回 CompletedProcess。"""
    return subprocess.run(
        [sys.executable, str(script), *[str(a) for a in args]],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )


def parse_tsv(text: str) -> dict:
    out = {}
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        key, sep, val = line.partition("\t")
        assert sep == "\t", f"TSV line without tab: {line!r}"
        out[key] = val
    return out


def run_root_config(*flags, root_config=None, env=None):
    rc = root_config or shutil.which("root-config", path=(env or os.environ).get("PATH", ""))
    if not rc:
        return None
    p = subprocess.run([rc, *flags], capture_output=True, text=True, timeout=30, env=env)
    if p.returncode != 0:
        return None
    return p.stdout.strip()


def build_helper(dest: Path, compiler: str = "g++") -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-pthread",
            "-I" + str(INCLUDE_DIR),
            str(HELPER_SRC),
            "-o",
            str(dest),
            "-ldl",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"helper compile failed:\n{proc.stderr}"
    return dest


def build_stub(dest: Path, compiler: str = "g++") -> Path:
    """纯 C++ 的 rootio v2 协议替身（不链接 ROOT；用于 helper 协议测试）。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-I" + str(INCLUDE_DIR),
            str(STUB_CPP),
            "-o",
            str(dest),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"stub compile failed:\n{proc.stderr}"
    return dest


def build_bad_stub(dest: Path, compiler: str = "g++") -> Path:
    """可配置故障的 v2 ABI 替身（STUB_BAD_MODE=abort/check_fail/wrong_major/wrong_version）。"""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-I" + str(INCLUDE_DIR),
            str(TESTS_ROOTIO_DIR / "stub_rootio_bad.cpp"),
            "-o",
            str(dest),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"bad stub compile failed:\n{proc.stderr}"
    return dest


def build_root_stub(dest: Path, root_config: str = None, compiler: str = "g++") -> Path:
    """ROOT 版 v2 替身（真正链接 ROOT；用于 runtime 自检/探针/联调测试）。"""
    flags = run_root_config("--cflags", root_config=root_config)
    libdir = run_root_config("--libdir", root_config=root_config)
    if flags is None or libdir is None:
        raise RuntimeError("root-config not available")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        compiler,
        "-O2",
        "-fPIC",
        "-shared",
        "-I" + str(INCLUDE_DIR),
        str(STUB_RO_CPP),
        *flags.split(),
        "-L" + libdir,
        "-lCore",
        "-lRIO",
        "-lTree",
        "-lHist",
        "-lMatrix",
        "-lPhysics",
        "-lMathCore",
        "-ldl",
        "-Wl,-z,defs",
        f"-Wl,--disable-new-dtags,-rpath,{libdir}",
        "-o",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, f"root stub compile failed:\n{proc.stderr}\ncmd={cmd}"
    return dest
