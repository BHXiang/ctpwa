"""功能层（functional）：rootio 默认 helper vs 显式 in-process opt-in 门禁。

覆盖（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3/§7.2/§9.1/§9.3）：
  * 默认 helper：宿主 ``sys.modules`` 里有异 prefix 的伪 ``ROOT`` 时仍成功（helper 在
    干净子进程中加载目标 ROOT，不受宿主影响）；不跑 in-process 探针/prefix 门禁；
  * 显式 ``CTPWA_ROOTIO_MODE=inprocess`` + 异 prefix 伪 ``ROOT``：在编译/探针前拒绝，
    错误提示改用默认 helper；
  * 显式 ``CTPWA_ROOTIO_MODE=inprocess``（无伪 ROOT）：要么探针通过（后端真为
    inprocess）并正常写出，要么明确报错（错误含 probe/in-process/helper 等上下文）；
  * 非法 ``CTPWA_ROOTIO_MODE`` 明确报错；
  * 父进程异常退出（``os._exit`` 跳过 atexit）后 helper 被回收（PDEATHSIG/EOF），
    不留孤儿进程。

所有子进程都只写 ``tmp_path`` / 仓库 ``build/``；``/tmp`` 文件只在进程树内使用。
使用 ``ctpwa._internal.rootio_info`` 的用例标 ``internal``。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from support.configs import read_config, replace_exact, write_config
from support.paths import DATA_DIR, REPO_ROOT, TESTS_DIR

pytestmark = [pytest.mark.internal, pytest.mark.slow]

N_DATA_EVENTS = 150
N_PHSP_EVENTS = 600
N_BKG_EVENTS = 15


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _slice_events(src: Path, dst: Path, n_events: int, n_final: int = 3) -> Path:
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    need = n_events * n_final
    assert len(lines) >= need
    dst.write_text("\n".join(lines[:need]) + "\n", encoding="utf-8")
    return dst


def _small_eff2_cfg(tmp_path: Path) -> Path:
    d = tmp_path / "ds"
    d.mkdir(parents=True, exist_ok=True)
    phsp = _slice_events(DATA_DIR / "test_phsp.dat", d / "phsp.dat", N_PHSP_EVENTS)
    data = _slice_events(DATA_DIR / "test_data.dat", d / "data.dat", N_DATA_EVENTS)
    bkg = _slice_events(DATA_DIR / "test_sideband.dat", d / "bkg.dat", N_BKG_EVENTS)
    text = read_config("eff2")
    text = replace_exact(text, '"./data/test_phsp.dat"', f'"{phsp}"', count=2)
    text = replace_exact(text, '"./data/test_data.dat"', f'"{data}"', count=1)
    text = replace_exact(text, '"./data/test_sideband.dat"', f'"{bkg}"', count=1)
    cfg = tmp_path / "eff2_small.yml"
    write_config(cfg, text)
    return cfg


def _run_py(code: str, args: list[str], env_overrides: dict[str, str | None],
            timeout: int = 300) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT), str(TESTS_DIR), env.get("PYTHONPATH", "")]
    )
    env.setdefault("CTPWA_ROOTIO_CACHE", str(REPO_ROOT / "build" / "rootio_cache"))
    # 默认不继承外层 CTPWA_ROOTIO_MODE（由各用例显式指定）。
    env.pop("CTPWA_ROOTIO_MODE", None)
    env.pop("CTPWA_WR_NO_ERR", None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _print_info(info: dict) -> str:
    keys = ("bound", "backend", "endpoint", "root_version", "helper_log", "so_path")
    return json.dumps({k: info.get(k) for k in keys})


def _helper_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    rp = stat.rfind(")")
    if rp < 0:
        return False
    fields = stat[rp + 2 :].split()
    return bool(fields) and fields[0] not in ("Z", "X")


def _pids_with_log(log_path: str) -> list[int]:
    """扫描 /proc：返回 cmdline 包含 helper --log-file <log_path> 的进程。"""
    out: list[int] = []
    if not log_path:
        return out
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            raw = (d / "cmdline").read_bytes()
        except OSError:
            continue
        args = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if not args:
            continue
        if "ctpwa-rootio-helper" not in os.path.basename(args[0]):
            continue
        if "--log-file" in args:
            i = args.index("--log-file")
            if i + 1 < len(args) and args[i + 1] == log_path:
                out.append(int(d.name))
        elif log_path in args:
            out.append(int(d.name))
    return out


_SMALL_SETUP = """
import json, os, sys, types
import torch
import ctpwa
from support.params import make_params
"""


# ---------------------------------------------------------------------------
# 1) 默认 helper 不受宿主异 prefix PyROOT sys.modules 影响
# ---------------------------------------------------------------------------
def test_default_helper_succeeds_with_foreign_root_in_sys_modules(tmp_path):
    """宿主 sys.modules 有异 prefix 伪 ROOT 时，默认 helper 仍成功（不跑 in-process 门禁）。"""
    cfg = _small_eff2_cfg(tmp_path)
    out = tmp_path / "foreign_helper.root"
    code = _SMALL_SETUP + """
fake = types.ModuleType("ROOT")
fake.__file__ = "/nonexistent/foreign_prefix/ROOT/__init__.py"
sys.modules["ROOT"] = fake
ana = ctpwa.analysis(sys.argv[1])
dev = "cpu" if ctpwa.backend() == "cpu" else "cuda:0"
p = make_params(ana, dev)
ana.writeResult(p, sys.argv[2], 0)
info = ctpwa._internal.rootio_info()
print("INFO:" + json.dumps({k: info.get(k) for k in ("bound","backend","endpoint","helper_log")}))
"""
    proc = _run_py(code, [str(cfg), str(out)], {"CTPWA_ROOTIO_MODE": None})
    assert proc.returncode == 0, (
        f"默认 helper 不应因宿主伪 ROOT 失败:\nstdout:\n{proc.stdout[-3000:]}\n"
        f"stderr:\n{proc.stderr[-3000:]}"
    )
    assert out.exists() and out.stat().st_size > 0
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("INFO:")][-1]
    info = json.loads(line[len("INFO:") :])
    assert info["backend"] == "helper", f"默认应走 helper: {info}"


def test_default_helper_succeeds_with_mismatched_host_root_stack(tmp_path):
    """P0 回归：CTPWA Python（OpenSSL 3.5 + DT_RPATH）+ 目标 conda ROOT 6.40（OpenSSL 3.6）。

    旧实现用宿主 Python ctypes 做产物自检，会被 Python 可执行文件的 DT_RPATH 抢解析
    libcrypto → 报 `OPENSSL_3.6.0 not found` 假阴性，默认 helper 根本起不来。修复后
    默认 helper 自检在最小 C++ helper 中完成，应完整跑通 writeResult。
    """
    rc = REPO_ROOT / "tmp" / "rootio_autobuild" / "envs" / "root640" / "bin" / "root-config"
    if not rc.is_file():
        pytest.skip("conda-forge ROOT 6.40 env (tmp/rootio_autobuild/envs/root640) not available")
    expected_version = subprocess.check_output([str(rc), "--version"], text=True).strip()
    cfg = _small_eff2_cfg(tmp_path)
    out = tmp_path / "mismatched_stack.root"
    code = _SMALL_SETUP + """
import ssl
print("OPENSSL:" + ssl.OPENSSL_VERSION)
ana = ctpwa.analysis(sys.argv[1])
dev = "cpu" if ctpwa.backend() == "cpu" else "cuda:0"
p = make_params(ana, dev)
ana.writeResult(p, sys.argv[2], 0)
info = ctpwa._internal.rootio_info()
print("INFO:" + json.dumps({k: info.get(k) for k in ("bound","backend","root_version","helper_log")}))
"""
    proc = _run_py(
        code,
        [str(cfg), str(out)],
        {
            "CTPWA_ROOTIO_MODE": None,
            "CTPWA_ROOT_CONFIG": str(rc),
            "CTPWA_ROOTIO_CACHE": str(tmp_path / "root640_cache"),
            "CTPWA_DEVICE": "cpu",
        },
        timeout=300,
    )
    assert proc.returncode == 0, (
        f"异库栈默认 helper 失败（P0 回归）:\nstdout:\n{proc.stdout[-3000:]}\n"
        f"stderr:\n{proc.stderr[-3000:]}"
    )
    assert out.exists() and out.stat().st_size > 0
    info_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("INFO:")]
    assert info_lines, proc.stdout[-2000:]
    info = json.loads(info_lines[-1][len("INFO:") :])
    assert info["backend"] == "helper", info
    assert info["root_version"] == expected_version, info


# ---------------------------------------------------------------------------
# 2) 显式 inprocess + 异 prefix 伪 ROOT：必须明确拒绝
# ---------------------------------------------------------------------------
def test_inprocess_opt_in_rejects_foreign_pyroot_module(tmp_path):
    """CTPWA_ROOTIO_MODE=inprocess + 异 prefix 的 ROOT：builder 门禁拒绝并提示 helper。"""
    cfg = _small_eff2_cfg(tmp_path)
    out = tmp_path / "foreign_inprocess.root"
    code = _SMALL_SETUP + """
fake = types.ModuleType("ROOT")
fake.__file__ = "/nonexistent/foreign_prefix/ROOT/__init__.py"
sys.modules["ROOT"] = fake
try:
    info = ctpwa._internal.rootio_info()
    print("UNEXPECTED_OK:" + json.dumps(info))
    sys.exit(3)
except Exception as e:
    msg = str(e)
    print("EXPECTED_ERROR:" + msg)
    low = msg.lower()
    if "helper" in low or "prefix" in low or "in-process" in low:
        sys.exit(0)
    sys.exit(4)
"""
    proc = _run_py(code, [str(cfg), str(out)], {"CTPWA_ROOTIO_MODE": "inprocess"})
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, (
        f"inprocess + 异 prefix 伪 ROOT 应以明确错误拒绝（rc={proc.returncode}）:\n{combined[-4000:]}"
    )
    assert "EXPECTED_ERROR" in proc.stdout, combined[-2000:]
    assert not out.exists(), "门禁拒绝时不得创建输出文件"
    assert ("helper" in combined.lower() or "prefix" in combined.lower()), (
        f"拒绝错误应提示异 prefix/改用默认 helper:\n{combined[-3000:]}"
    )


# ---------------------------------------------------------------------------
# 3) 显式 inprocess（正常环境）：探针通过则真 inprocess 成功，否则明确报错
# ---------------------------------------------------------------------------
def test_inprocess_opt_in_probe_or_clear_error(tmp_path):
    """显式 opt-in：探针通过 → backend=inprocess 且写出正常；失败 → 错误清晰（不静默错绑）。"""
    cfg = _small_eff2_cfg(tmp_path)
    out = tmp_path / "inprocess.root"
    code = _SMALL_SETUP + """
try:
    ana = ctpwa.analysis(sys.argv[1])
    dev = "cpu" if ctpwa.backend() == "cpu" else "cuda:0"
    p = make_params(ana, dev)
    ana.writeResult(p, sys.argv[2], 0)
    info = ctpwa._internal.rootio_info()
    print("INFO:" + json.dumps({k: info.get(k) for k in ("bound","backend","endpoint","root_version","so_path")}))
except Exception as e:
    print("ERROR:" + repr(e))
    sys.exit(4)
"""
    proc = _run_py(code, [str(cfg), str(out)], {"CTPWA_ROOTIO_MODE": "inprocess"}, timeout=600)
    combined = proc.stdout + proc.stderr
    assert proc.returncode in (0, 4), (
        f"inprocess opt-in 不应以其他方式崩溃（rc={proc.returncode}）:\n{combined[-4000:]}"
    )
    if proc.returncode == 0:
        line = [ln for ln in proc.stdout.splitlines() if ln.startswith("INFO:")][-1]
        info = json.loads(line[len("INFO:") :])
        assert info["backend"] == "inprocess", f"显式 inprocess 应后端 inprocess: {info}"
        assert info["bound"] is True
        assert out.exists() and out.stat().st_size > 0
    else:
        assert "ERROR:" in combined, combined[-3000:]
        low = combined.lower()
        assert any(k in low for k in ("probe", "in-process", "inprocess", "helper", "libcore")), (
            f"inprocess 失败应给出明确探针/helper 上下文（不得静默错绑）:\n{combined[-4000:]}"
        )


# ---------------------------------------------------------------------------
# 4) 非法 CTPWA_ROOTIO_MODE：明确报错
# ---------------------------------------------------------------------------
def test_invalid_rootio_mode_rejected(tmp_path):
    code = _SMALL_SETUP + """
try:
    ctpwa._internal.rootio_info()
    print("UNEXPECTED_OK")
    sys.exit(3)
except Exception as e:
    print("ERR:" + str(e))
    sys.exit(0)
"""
    proc = _run_py(code, [], {"CTPWA_ROOTIO_MODE": "bogus-mode"})
    assert proc.returncode == 0, (
        f"非法 CTPWA_ROOTIO_MODE 应报错（rc={proc.returncode}）:\n{proc.stdout}\n{proc.stderr}"
    )
    combined = (proc.stdout + proc.stderr).lower()
    assert "ctpwa_rootio_mode" in combined or "invalid" in combined or "无效" in combined, (
        f"错误应指明 CTPWA_ROOTIO_MODE 非法:\n{proc.stdout}\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# 5) 父进程异常退出（跳过 atexit）：helper 必须被回收，不留孤儿
# ---------------------------------------------------------------------------
def test_helper_reaped_when_parent_exits_abruptly(tmp_path):
    """子进程用 os._exit(0) 跳过 atexit：helper 应由 PDEATHSIG/EOF 自行退出。"""
    cfg = _small_eff2_cfg(tmp_path)
    out = tmp_path / "orphan.root"
    code = _SMALL_SETUP + """
ana = ctpwa.analysis(sys.argv[1])
dev = "cpu" if ctpwa.backend() == "cpu" else "cuda:0"
p = make_params(ana, dev)
ana.writeResult(p, sys.argv[2], 0)
info = ctpwa._internal.rootio_info()
print("LOG:" + str(info.get("helper_log", "")), flush=True)
os._exit(0)
"""
    proc = _run_py(code, [str(cfg), str(out)], {"CTPWA_ROOTIO_MODE": None})
    assert proc.returncode == 0, (
        f"os._exit 子进程应已写出:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"
    )
    log_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("LOG:")]
    assert log_line, proc.stdout[-2000:]
    log_path = log_line[-1][len("LOG:") :].strip()
    assert log_path, "rootio_info 应返回 helper_log"

    # 父进程已退出；helper 应在短时间窗口内消失（PDEATHSIG/EOF 回收）。
    deadline = time.time() + 10.0
    survivors: list[int] = []
    while time.time() < deadline:
        pids = [pid for pid in _pids_with_log(log_path) if _helper_alive(pid)]
        if not pids:
            break
        survivors = pids
        time.sleep(0.2)
    assert not survivors, (
        f"父进程异常退出后 helper 仍存活（孤儿）: pids={survivors}, log={log_path}"
    )
