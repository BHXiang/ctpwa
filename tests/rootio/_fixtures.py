"""tests/rootio/_fixtures.py — tests/rootio 共享的 session 级 pytest fixtures。

用法：在测试文件顶部
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _rt
    from _fixtures import *  # noqa: F401,F403
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import _rt

# ---------------------------------------------------------------------------
# runtime 模块 / 环境
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rt():
    """按文件路径加载 ctpwa/rootio_runtime.py（不 import ctpwa）。"""
    return _rt.load_runtime()


@pytest.fixture(scope="session")
def root_config_path():
    rc = shutil.which("root-config", path=os.environ.get("PATH", ""))
    if not rc:
        pytest.skip("root-config not available on PATH")
    return rc


@pytest.fixture(scope="session")
def has_rootio_source():
    if not _rt.ROOTIO_CPP.is_file():
        pytest.skip("ctpwa/rootio_src/rootio.cpp not present yet")
    return True


@pytest.fixture(scope="session")
def session_cache_dir(tmp_path_factory):
    """session 级可写缓存目录（本沙箱 $HOME/.cache 可能只读，必须显式指定）。"""
    return tmp_path_factory.mktemp("rootio_session_cache")


@pytest.fixture(scope="session")
def real_env(session_cache_dir, has_rootio_source, root_config_path):
    """ensure real rootio 的 env：显式缓存目录，root-config 走环境默认。"""
    return _rt.base_env(session_cache_dir)


@pytest.fixture(scope="session")
def real_ensure(rt, real_env):
    """session 级冷 ensure 一次真实 rootio（真实 rootio.cpp + 真实 ROOT）。"""
    desc = rt.ensure_rootio(env=real_env)
    return desc


@pytest.fixture(scope="session")
def real_desc(real_ensure):
    return real_ensure


@pytest.fixture(scope="session")
def root_version_640(real_desc):
    return real_desc["root_version"]


@pytest.fixture(scope="session")
def root642_config():
    """跨版本 ROOT 6.42 的 root-config（若存在）。"""
    p = _rt.REPO_ROOT / "tmp" / "rootio_autobuild" / "envs" / "root642" / "bin" / "root-config"
    if not p.is_file():
        pytest.skip("cross-version ROOT 6.42 env not available")
    return str(p)


# ---------------------------------------------------------------------------
# 测试替身 / helper 二进制
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def helper_bin(tmp_path_factory):
    """直接从 src/rootio/helper_main.cpp 编译 helper（不依赖仓库里预放的二进制）。"""
    dest = tmp_path_factory.mktemp("helper_build") / "ctpwa-rootio-helper"
    return _rt.build_helper(dest)


@pytest.fixture(scope="session")
def stub_so(tmp_path_factory):
    """纯 C++ rootio v2 协议替身（不链接 ROOT）。"""
    dest = tmp_path_factory.mktemp("stub_so") / "stub_rootio.so"
    return _rt.build_stub(dest)


@pytest.fixture(scope="session")
def bad_so(tmp_path_factory):
    """可配置故障的 rootio v2 替身。"""
    dest = tmp_path_factory.mktemp("bad_so") / "stub_rootio_bad.so"
    return _rt.build_bad_stub(dest)


@pytest.fixture(scope="session")
def root_stub_so(tmp_path_factory, root_config_path):
    """真正链接 ROOT 的 v2 替身（用于 runtime 自检/探针的独立对照）。"""
    dest = tmp_path_factory.mktemp("root_stub_so") / "stub_rootio_ro.so"
    return _rt.build_root_stub(dest, root_config=root_config_path)


def pytest_configure(config):  # pragma: no cover - 仅确保 pytest 找到 sibling 模块
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
