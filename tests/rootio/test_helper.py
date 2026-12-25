"""tests/rootio/test_helper.py — ctpwa-rootio-helper 协议/生命周期/负向测试。

协议客户端：tests/rootio/_proto_client.py（与 include/rootio/RootIOProtocol.h 逐字节一致）。
多数用例用纯 C++ 的 rootio v2 替身（tests/rootio/stub_rootio.cpp，不依赖 ROOT）；
真实 rootio 的端到端联调用 ctpwa/rootio_src/rootio.cpp（缺失时自动 skip）。
本沙箱 $HOME/.cache 可能只读：日志/缓存都落在 pytest tmp_path。
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

import _rt
from _fixtures import *  # noqa: F401,F403
from _proto_client import (
    FLAG_ERROR,
    FLAG_MORE,
    HEADER,
    MAGIC,
    MSG,
    PROTOCOL_VERSION,
    ProtoClient,
    connect_endpoint,
    enc_f64_list,
    enc_str,
    enc_str_list,
)

HELPER_ENV_BASE = {
    "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
    "HOME": os.environ.get("HOME", "/tmp"),
    "TMPDIR": "/tmp",
}


# ---------------------------------------------------------------------------
# fixtures / 工具
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_desc(helper_bin, stub_so, session_cache_dir):
    """指向纯 C++ 替身的 helper descriptor（不依赖 ROOT）。"""
    return {
        "so_path": str(stub_so),
        "root_prefix": "/nonexistent/root",
        "root_libdir": "/nonexistent/root/lib",
        "helper_path": str(helper_bin),
        "helper_log_dir": str(session_cache_dir / "logs"),
        "mode": "helper",
    }


@pytest.fixture
def helper_env(session_cache_dir):
    return _rt.base_env(session_cache_dir)


@pytest.fixture
def spawn_raw(helper_bin, tmp_path):
    """手动启动 helper（fd 模式，可注入 env/额外参数），测试结束自动清理。"""
    spawned = []
    counter = {"n": 0}

    def _spawn(so_path, *, env_extra=None, args_extra=None, parent_pid=None,
               log_path=None, keep_socket=True):
        counter["n"] += 1
        log_path = str(log_path or (tmp_path / f"raw-{counter['n']}.log"))
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        env = dict(HELPER_ENV_BASE)
        if env_extra:
            env.update({k: str(v) for k, v in env_extra.items()})
        cmd = [
            str(helper_bin),
            "--rootio-so",
            str(so_path),
            "--parent-pid",
            str(os.getpid() if parent_pid is None else parent_pid),
            "--fd",
            str(child_sock.fileno()),
            "--log-file",
            log_path,
            *(args_extra or []),
        ]
        proc = subprocess.Popen(
            cmd,
            pass_fds=(child_sock.fileno(),),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            env=env,
        )
        child_sock.close()
        item = {
            "proc": proc,
            "sock": parent_sock if keep_socket else None,
            "log_path": log_path,
        }
        if not keep_socket:
            parent_sock.close()
        spawned.append(item)
        return item

    yield _spawn

    for item in spawned:
        try:
            if item["sock"] is not None:
                item["sock"].close()
        except OSError:
            pass
        p = item["proc"]
        if p.poll() is None:
            p.kill()
        try:
            p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass


def _wait_exit(proc, timeout=10.0):
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise AssertionError(f"helper did not exit within {timeout}s")


def _expect_eof(client):
    with pytest.raises((EOFError, ConnectionResetError, BrokenPipeError)):
        client.recv_message()


def _log_text(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def _write_mc_payload(path, tree, title, branches, momenta, weights=None, n_events=None):
    if n_events is None:
        n_events = len(momenta) // max(1, len(branches) * 4)
    payload = (
        enc_str(str(path))
        + enc_str(tree)
        + enc_str(title)
        + enc_str_list(branches)
        + __import__("struct").pack("<q", n_events)
        + enc_f64_list(momenta)
        + (b"\x01" + enc_f64_list(weights) if weights is not None else b"\x00")
    )
    return payload


def _momenta_2x2():
    """2 events × 2 branches × 4 (E,px,py,pz)。"""
    return [
        1.0, 0.1, 0.2, 0.3,
        0.4, -0.1, 0.0, 0.2,
        1.5, 0.2, 0.3, 0.4,
        0.5, -0.2, 0.1, 0.3,
    ]


# ---------------------------------------------------------------------------
# 二进制/依赖/启动契约
# ---------------------------------------------------------------------------


def test_helper_ldd_has_no_root_python_torch(rt, helper_bin):
    """helper 只允许链接基础系统库；不得出现 ROOT/Python/torch/编译器。"""
    elf = rt.inspect_elf(str(helper_bin))
    needed = list(elf["needed"])
    forbidden_substrings = (
        "libCore",
        "libRIO",
        "libTree",
        "libHist",
        "libMatrix",
        "libPhysics",
        "libMathCore",
        "libCling",
        "libpython",
        "libtorch",
        "libc10",
        "libssl",
        "libcrypto",
    )
    for name in needed:
        for bad in forbidden_substrings:
            assert bad not in name, f"helper links forbidden library {name}"
    allowed_prefixes = (
        "libc.so",
        "libm.so",
        "libdl.so",
        "libpthread.so",
        "librt.so",
        "libstdc++.so",
        "libgcc_s.so",
        "ld-linux",
    )
    for name in needed:
        assert name.startswith(allowed_prefixes), f"unexpected helper dependency: {name}"
    if shutil.which("ldd"):
        p = subprocess.run(["ldd", str(helper_bin)], capture_output=True, text=True, timeout=30)
        assert p.returncode == 0
        for bad in ("libCore", "libRIO", "libTree", "libpython", "libtorch", "libc10", "libssl", "libcrypto"):
            assert bad not in p.stdout, f"ldd output mentions {bad}:\n{p.stdout}"


def test_helper_source_compiles_standalone(tmp_path):
    """按 CONTRACT 的编译命令可独立编译（不含 ROOT/Python/torch 头/库）。"""
    out = tmp_path / "ctpwa-rootio-helper"
    p = subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-pthread",
            "-I" + str(_rt.INCLUDE_DIR),
            str(_rt.HELPER_SRC),
            "-o",
            str(out),
            "-ldl",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert p.returncode == 0, p.stderr
    assert out.is_file() and os.access(out, os.X_OK)


@pytest.mark.parametrize(
    "args",
    [
        [],  # 缺 --rootio-so / --parent-pid / endpoint
        ["--rootio-so", "/abs/missing.so", "--parent-pid", "1"],
        ["--rootio-so", "relative.so", "--parent-pid", "1", "--fd", "3"],
        ["--rootio-so", "/abs/missing.so", "--fd", "3"],
        ["--rootio-so", "/abs/missing.so", "--parent-pid", "1", "--fd", "3", "--uds", "/tmp/x.sock"],
        ["--rootio-so", "/abs/missing.so", "--parent-pid", "1", "--fd", "3", "--uds", "/tmp/x.sock"],
    ],
)
def test_helper_arg_errors_exit_2(helper_bin, args):
    p = subprocess.run(
        [str(helper_bin), *args],
        capture_output=True,
        text=True,
        timeout=30,
        env=HELPER_ENV_BASE,
    )
    assert p.returncode == 2, f"rc={p.returncode} stderr={p.stderr}"
    assert p.stderr.strip()


def test_helper_help_and_version(helper_bin):
    for flag in ("--help", "--version"):
        p = subprocess.run(
            [str(helper_bin), flag], capture_output=True, text=True, timeout=30, env=HELPER_ENV_BASE
        )
        assert p.returncode == 0, p.stderr
        assert p.stdout.strip()


def test_helper_parent_pid_mismatch_exits_2(helper_bin, stub_so, tmp_path):
    log = tmp_path / "mismatch.log"
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        p = subprocess.run(
            [
                str(helper_bin),
                "--rootio-so",
                str(stub_so),
                "--parent-pid",
                "999999",
                "--fd",
                str(b.fileno()),
                "--log-file",
                str(log),
            ],
            pass_fds=(b.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
            env=HELPER_ENV_BASE,
        )
    finally:
        a.close()
        b.close()
    assert p.returncode == 2, f"rc={p.returncode} stderr={p.stderr}"
    assert "parent pid mismatch" in _log_text(log)


def test_helper_invalid_fd_fails_cleanly(helper_bin, stub_so, tmp_path):
    log = tmp_path / "badfd.log"
    p = subprocess.run(
        [
            str(helper_bin),
            "--rootio-so",
            str(stub_so),
            "--parent-pid",
            str(os.getpid()),
            "--fd",
            "99999",
            "--log-file",
            str(log),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=HELPER_ENV_BASE,
    )
    assert p.returncode == 1, f"rc={p.returncode} stderr={p.stderr}"
    assert "invalid --fd" in _log_text(log)


def test_helper_dlopen_failure(helper_bin, tmp_path):
    log = tmp_path / "dlopen.log"
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        p = subprocess.run(
            [
                str(helper_bin),
                "--rootio-so",
                str(tmp_path / "does_not_exist.so"),
                "--parent-pid",
                str(os.getpid()),
                "--fd",
                str(b.fileno()),
                "--log-file",
                str(log),
            ],
            pass_fds=(b.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
            env=HELPER_ENV_BASE,
        )
    finally:
        a.close()
        b.close()
    assert p.returncode == 1
    assert "dlopen failed" in _log_text(log)


def test_helper_missing_abi_symbols_exit_1(helper_bin, tmp_path):
    """把普通系统库当 rootio.so：dlsym 缺符号，helper 必须明确拒绝。"""
    libm = None
    for cand in (
        "/lib/x86_64-linux-gnu/libm.so.6",
        "/usr/lib/x86_64-linux-gnu/libm.so.6",
        "/lib64/libm.so.6",
    ):
        if os.path.isfile(cand):
            libm = cand
            break
    if libm is None:
        pytest.skip("libm.so.6 not found")
    log = tmp_path / "missing_syms.log"
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        p = subprocess.run(
            [
                str(helper_bin),
                "--rootio-so",
                libm,
                "--parent-pid",
                str(os.getpid()),
                "--fd",
                str(b.fileno()),
                "--log-file",
                str(log),
            ],
            pass_fds=(b.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
            env=HELPER_ENV_BASE,
        )
    finally:
        a.close()
        b.close()
    assert p.returncode == 1
    text = _log_text(log)
    assert "missing required C ABI symbols" in text
    assert "rootio_abi_major" in text


def test_helper_rejects_abi_major_3(helper_bin, bad_so, tmp_path):
    log = tmp_path / "abi3.log"
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        p = subprocess.run(
            [
                str(helper_bin),
                "--rootio-so",
                str(bad_so),
                "--parent-pid",
                str(os.getpid()),
                "--fd",
                str(b.fileno()),
                "--log-file",
                str(log),
            ],
            pass_fds=(b.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
            env={**HELPER_ENV_BASE, "STUB_BAD_MODE": "wrong_major"},
        )
    finally:
        a.close()
        b.close()
    assert p.returncode == 1
    text = _log_text(log)
    assert "unsupported rootio abi_major=3" in text


def test_helper_rootio_check_failure_at_startup(helper_bin, bad_so, tmp_path):
    log = tmp_path / "checkfail.log"
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        p = subprocess.run(
            [
                str(helper_bin),
                "--rootio-so",
                str(bad_so),
                "--parent-pid",
                str(os.getpid()),
                "--fd",
                str(b.fileno()),
                "--log-file",
                str(log),
            ],
            pass_fds=(b.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
            env={**HELPER_ENV_BASE, "STUB_BAD_MODE": "check_fail"},
        )
    finally:
        a.close()
        b.close()
    assert p.returncode == 1
    text = _log_text(log)
    assert "rootio_check failed during startup" in text
    assert "simulated rootio_check failure" in text


def test_helper_startup_abort_like_root_fatal(helper_bin, bad_so, tmp_path):
    """rootio_check 内 abort()（模拟 ROOT Fatal）：helper 进程被信号杀死，launcher 侧可检测。"""
    log = tmp_path / "abort.log"
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        p = subprocess.run(
            [
                str(helper_bin),
                "--rootio-so",
                str(bad_so),
                "--parent-pid",
                str(os.getpid()),
                "--fd",
                str(b.fileno()),
                "--log-file",
                str(log),
            ],
            pass_fds=(b.fileno(),),
            capture_output=True,
            text=True,
            timeout=30,
            env={**HELPER_ENV_BASE, "STUB_BAD_MODE": "abort"},
        )
    finally:
        a.close()
        b.close()
    assert p.returncode == -signal.SIGABRT, f"rc={p.returncode}"
    assert "simulating ROOT Fatal abort" in _log_text(log)


# ---------------------------------------------------------------------------
# launch_helper / launch_helper_uds（runtime 层）
# ---------------------------------------------------------------------------


def test_launch_helper_return_dict_and_log(rt, stub_desc, helper_env):
    h = rt.launch_helper(stub_desc, os.getpid(), env=helper_env)
    try:
        assert h["endpoint"].startswith("fd:")
        fd = int(h["endpoint"].split(":", 1)[1])
        assert fd >= 0
        assert h["helper_pid"] > 0
        assert h["parent_pid"] == os.getpid()
        assert h["so_path"] == str(stub_desc["so_path"])
        assert h["helper_path"] == str(stub_desc["helper_path"])
        assert os.path.isabs(h["helper_log"])
        assert os.path.isfile(h["helper_log"])

        client = connect_endpoint(h["endpoint"])
        r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
        assert r["rc"] == 0, (r["rc"], r["err"])
        info = r["info"]
        assert info["helper_pid"] == h["helper_pid"]
        assert info["parent_pid"] == os.getpid()
        assert info["rootio_so"] == str(stub_desc["so_path"])
        assert info["helper_log"] == h["helper_log"]
        assert client.shutdown()["rc"] == 0
        client.close()
        assert rt.wait_helper_exit(h, timeout=10) == 0
        text = _log_text(h["helper_log"])
        assert "starting pid=" in text
        assert "rootio_so=" + str(stub_desc["so_path"]) in text
        assert "HELLO accepted" in text
        assert "shutdown requested by peer" in text
        assert "exiting (code=0)" in text
    finally:
        rt.stop_helper(h)


def test_launch_helper_propagates_frame_limit_env(rt, stub_desc, session_cache_dir):
    """launch_helper 把 CTPWA_ROOTIO_MAX_FRAME_BYTES 透传给 helper（干净 env 下也能生效）。"""
    env = _rt.base_env(session_cache_dir, CTPWA_ROOTIO_MAX_FRAME_BYTES="256")
    h = rt.launch_helper(stub_desc, os.getpid(), env=env)
    try:
        c = connect_endpoint(h["endpoint"])
        assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
        # 单帧声明 600B > 256 → helper 必须拒绝并退出
        raw = HEADER.pack(MAGIC, PROTOCOL_VERSION, MSG["CHECK"], 0, 600, 2, 0)
        c.sock.sendall(raw)
        _expect_eof(c)
        assert rt.wait_helper_exit(h, timeout=10) == 1
        assert "exceeds max_frame_bytes 256" in _log_text(h["helper_log"])
    finally:
        rt.stop_helper(h)


def test_launch_helper_spawn_failure_log_tail(rt, stub_desc, helper_env, tmp_path):
    fake = tmp_path / "fake-helper.sh"
    fake.write_text("#!/bin/sh\necho 'boom from fake helper' >&2\nexit 3\n")
    fake.chmod(0o755)
    desc = dict(stub_desc)
    desc["helper_path"] = str(fake)
    with pytest.raises(rt.RootIOError) as exc:
        rt.launch_helper(desc, os.getpid(), env=helper_env)
    msg = str(exc.value)
    assert "exited immediately" in msg
    assert "rc=3" in msg
    assert "boom from fake helper" in msg


def test_launch_helper_validation_errors(rt, stub_desc, helper_env, tmp_path):
    bad = dict(stub_desc)
    bad["so_path"] = str(tmp_path / "missing.so")
    with pytest.raises(rt.RootIOError):
        rt.launch_helper(bad, os.getpid(), env=helper_env)
    with pytest.raises(rt.RootIOError):
        rt.launch_helper(stub_desc, 0, env=helper_env)
    with pytest.raises(rt.RootIOError):
        rt.launch_helper({"so_path": stub_desc["so_path"]}, os.getpid(), env=helper_env)


def test_launch_helper_uds_and_shutdown(rt, stub_desc, helper_env):
    h = rt.launch_helper_uds(stub_desc, os.getpid(), env=helper_env)
    try:
        assert h["endpoint"] == "uds:" + h["socket_path"]
        assert os.path.exists(h["socket_path"])
        client = connect_endpoint(h["endpoint"])
        r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
        assert r["rc"] == 0, (r["rc"], r["err"])
        assert r["info"]["parent_pid"] == os.getpid()
        assert client.shutdown()["rc"] == 0
        client.close()
        assert rt.wait_helper_exit(h, timeout=10) == 0
        # helper 干净退出时 unlink socket；own uds 目录由 wait_helper_exit 清理
        assert not os.path.exists(h["socket_path"])
    finally:
        rt.stop_helper(h)


def test_launch_helper_uds_stale_path_refused(rt, stub_desc, helper_env, tmp_path):
    uds_dir = tmp_path / "stale-uds"
    uds_dir.mkdir(mode=0o700)
    stale = uds_dir / "rootio.sock"
    stale.write_text("stale")
    with pytest.raises(rt.RootIOError) as exc:
        rt.launch_helper_uds(stub_desc, os.getpid(), uds_dir=str(uds_dir), env=helper_env)
    assert "already exists" in str(exc.value)
    assert stale.read_text() == "stale"  # 不静默复用/删除别人的路径


def test_helper_uds_stale_path_direct(helper_bin, stub_so, tmp_path):
    """helper 自身在 --uds 路径已存在时必须报错退出（不静默复用 stale socket）。"""
    uds_path = tmp_path / "stale.sock"
    uds_path.write_text("stale")
    log = tmp_path / "stale.log"
    p = subprocess.run(
        [
            str(helper_bin),
            "--rootio-so",
            str(stub_so),
            "--parent-pid",
            str(os.getpid()),
            "--uds",
            str(uds_path),
            "--log-file",
            str(log),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        env=HELPER_ENV_BASE,
    )
    assert p.returncode == 1
    text = _log_text(log)
    assert "already exists" in text
    assert "stale socket refused" in text
    assert uds_path.read_text() == "stale"


def test_helper_uds_sigterm_clean_exit_unlinks_socket(rt, stub_desc, helper_env):
    h = rt.launch_helper_uds(stub_desc, os.getpid(), env=helper_env)
    try:
        client = connect_endpoint(h["endpoint"])
        r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
        assert r["rc"] == 0
        os.kill(h["helper_pid"], signal.SIGTERM)
        code = rt.wait_helper_exit(h, timeout=10)
        assert code == 0, f"helper rc={code}"
        assert not os.path.exists(h["socket_path"])
        text = _log_text(h["helper_log"])
        assert "signal 15 received" in text
        assert "exiting (code=0)" in text
        client.close()
    finally:
        rt.stop_helper(h)


def test_helper_fd_eof_clean_exit(rt, stub_desc, helper_env):
    """父端关闭 fd（EOF）→ helper 干净退出（无需 SHUTDOWN）。"""
    h = rt.launch_helper(stub_desc, os.getpid(), env=helper_env)
    try:
        client = connect_endpoint(h["endpoint"])
        r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
        assert r["rc"] == 0
        client.close()  # 关闭父端 fd → helper 读 EOF
        code = rt.wait_helper_exit(h, timeout=10)
        assert code == 0, f"helper rc={code}"
        text = _log_text(h["helper_log"])
        assert "peer closed connection" in text
        assert "exiting (code=0)" in text
    finally:
        rt.stop_helper(h)


def test_helper_orphan_killed_when_parent_dies(helper_bin, stub_so, tmp_path):
    """父进程被 SIGKILL 后（无 atexit）helper 必须不残留（PR_SET_PDEATHSIG）。"""
    parent_script = tmp_path / "parent.py"
    log = tmp_path / "orphan.log"
    parent_script.write_text(
        "import json, os, socket, subprocess, sys, time\n"
        "helper, so, log = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        "env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp'}\n"
        "p = subprocess.Popen([helper, '--rootio-so', so, '--parent-pid', str(os.getpid()),\n"
        "                      '--fd', str(b.fileno()), '--log-file', log],\n"
        "                     pass_fds=(b.fileno(),), stdin=subprocess.DEVNULL,\n"
        "                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,\n"
        "                     close_fds=True, env=env)\n"
        "b.close()\n"
        "print(json.dumps({'helper_pid': p.pid, 'parent_pid': os.getpid()}), flush=True)\n"
        "time.sleep(120)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, str(parent_script), str(helper_bin), str(stub_so), str(log)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        line = parent.stdout.readline()
        assert line, "parent script did not report helper pid"
        info = json.loads(line)
        helper_pid = info["helper_pid"]
        # 等 helper 完成启动（log 出现 starting 行）
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if "starting pid=" in _log_text(log):
                break
            time.sleep(0.02)
        assert "starting pid=" in _log_text(log)
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=10)
        # helper 应很快被 SIGKILL（PDEATHSIG）
        deadline = time.monotonic() + 5
        gone = False
        while time.monotonic() < deadline:
            if not os.path.exists(f"/proc/{helper_pid}"):
                gone = True
                break
            time.sleep(0.02)
        assert gone, f"helper pid {helper_pid} still alive after parent SIGKILL"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)


# ---------------------------------------------------------------------------
# 协议：HELLO / 负向 framing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case,bad",
    [
        ("payload_protocol", {"protocol_version": 2}),
        ("abi_major", {"expected_abi_major": 1}),
        ("abi_version", {"expected_abi_version": "rootio-abi/1.0"}),
        ("root_version", {"expected_root_version": "9.99.99"}),
    ],
)
def test_hello_mismatch_rejected_and_disconnect(spawn_raw, stub_so, case, bad):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    kwargs = dict(
        protocol_version=PROTOCOL_VERSION,
        expected_abi_major=2,
        expected_abi_version="rootio-abi/2.0",
        expected_root_version="6.40.02",
    )
    kwargs.update(bad)
    r = client.hello(**kwargs)
    assert r["rc"] == -7, (case, r["rc"], r["err"])
    assert r["flags"] & FLAG_ERROR, (case, r["flags"])
    assert "HELLO rejected" in r["err"]
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    text = _log_text(h["log_path"])
    assert "HELLO rejected" in text


def test_hello_required_before_business(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    r = client.reader_open("/tmp/none.root", "events")
    assert r["rc"] == -7
    assert r["flags"] & FLAG_ERROR
    assert "HELLO handshake required" in r["err"]
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    assert "HELLO handshake required" in _log_text(h["log_path"])


def test_hello_can_be_repeated(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    r1 = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    r2 = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    assert r1["rc"] == 0 and r2["rc"] == 0
    assert r2["info"]["abi_version"] == "rootio-abi/2.0"
    client.close()


def test_hello_build_runtime_version_mismatch(spawn_raw, bad_so):
    """build/runtime 版本不一致（或与客户端期望不符）时 HELLO 拒绝。"""
    h = spawn_raw(bad_so, env_extra={"STUB_BAD_MODE": "wrong_version", "STUB_BAD_VERSION": "6.40.99"})
    client = ProtoClient(h["sock"])
    r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    assert r["rc"] == -7 and (r["flags"] & FLAG_ERROR)
    assert "root build version mismatch" in r["err"]
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1


def test_hello_matching_expected_version_accepts_bad_so(spawn_raw, bad_so):
    h = spawn_raw(bad_so, env_extra={"STUB_BAD_MODE": "wrong_version", "STUB_BAD_VERSION": "6.40.99"})
    client = ProtoClient(h["sock"])
    r = client.hello(expected_root_version="6.40.99", expected_abi_version="rootio-abi/2.0")
    assert r["rc"] == 0, (r["rc"], r["err"])
    assert r["info"]["root_build_version"] == "6.40.99"
    assert r["info"]["root_runtime_version"] == "6.40.99"
    client.close()


def test_bad_header_magic_disconnects(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    raw = HEADER.pack(0x12345678, PROTOCOL_VERSION, MSG["HELLO"], 0, 0, 1, 0)
    h["sock"].sendall(raw)
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    assert "bad protocol magic" in _log_text(h["log_path"])


def test_bad_msg_type_disconnects(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    raw = HEADER.pack(MAGIC, PROTOCOL_VERSION, 999, 0, 0, 1, 0)
    h["sock"].sendall(raw)
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    assert "invalid msg_type 999" in _log_text(h["log_path"])


def test_nonzero_reserved_disconnects(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    raw = HEADER.pack(MAGIC, PROTOCOL_VERSION, MSG["HELLO"], 0, 0, 1, 7)
    h["sock"].sendall(raw)
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    assert "non-zero reserved header field" in _log_text(h["log_path"])


def test_bad_header_protocol_version_disconnects(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    raw = HEADER.pack(MAGIC, 2, MSG["HELLO"], 0, 0, 1, 0)
    h["sock"].sendall(raw)
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    assert "unsupported protocol_version 2" in _log_text(h["log_path"])


def test_payload_len_exceeds_max_frame_bytes(spawn_raw, stub_so):
    h = spawn_raw(stub_so, env_extra={"CTPWA_ROOTIO_MAX_FRAME_BYTES": "256"})
    client = ProtoClient(h["sock"])
    r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    assert r["rc"] == 0
    # 声明 1024 字节 payload（> max_frame_bytes=256）——helper 必须在分配前拒绝
    raw = HEADER.pack(MAGIC, PROTOCOL_VERSION, MSG["CHECK"], 0, 1024, 2, 0)
    h["sock"].sendall(raw)
    _expect_eof(client)
    assert _wait_exit(h["proc"]) == 1
    text = _log_text(h["log_path"])
    assert "exceeds max_frame_bytes 256" in text


def test_io_timeout_partial_frame(spawn_raw, stub_so):
    """只发半个 header 后停住：helper 应因 --io-timeout/env 超时退出（不会永远挂住）。"""
    h = spawn_raw(stub_so, env_extra={"CTPWA_ROOTIO_IO_TIMEOUT": "0.4"})
    client = ProtoClient(h["sock"])
    r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    assert r["rc"] == 0
    h["sock"].sendall(b"\x4f\x49\x4f\x52" + b"\x00" * 8)  # 不足 32 字节 header
    t0 = time.monotonic()
    code = _wait_exit(h["proc"], timeout=10)
    dt = time.monotonic() - t0
    assert code == 1, f"helper rc={code}"
    assert dt < 5.0, f"helper took too long to time out: {dt:.2f}s"
    assert "socket timeout" in _log_text(h["log_path"])


def test_malformed_payload_returns_error_and_keeps_serving(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    client = ProtoClient(h["sock"])
    r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    assert r["rc"] == 0
    # READER_OPEN 只给一个字符串（缺 tree）：payload 截断 → protocol error 响应，但连接继续可用
    r = client.request("READER_OPEN", enc_str("/tmp/x.root"))
    assert r["rc"] == -1
    assert r["flags"] & FLAG_ERROR
    assert "malformed request payload" in r["err"]
    r = client.check()
    assert r["rc"] == 0, (r["rc"], r["err"])
    assert r["flags"] == 0
    client.close()


# ---------------------------------------------------------------------------
# 协议：chunking
# ---------------------------------------------------------------------------


def test_chunked_request_and_response(spawn_raw, stub_so, tmp_path):
    """max_frame_bytes=256：客户端分帧发大请求；helper 分帧回大响应（kFlagMore）。"""
    h = spawn_raw(stub_so, env_extra={"CTPWA_ROOTIO_MAX_FRAME_BYTES": "256"})
    client = ProtoClient(h["sock"])
    r = client.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")
    assert r["rc"] == 0
    assert client.last_frame_count == 1

    # 6 events × 2 branches → momenta 48 doubles (384B)，请求 payload > 256 → 必须分帧
    branches = ["pi+", "pi-"]
    mom = []
    for e in range(6):
        for b in range(2):
            mom += [1.0 + e + 0.1 * b, 0.1 * e, 0.2 * b, 0.3 + 0.01 * e]
    mc = tmp_path / "chunked.root"
    payload = _write_mc_payload(mc, "events", "chunked", branches, mom, [1.0 + e for e in range(6)])
    assert len(payload) > 256
    rid = 100
    step = 128
    chunks = [payload[i : i + step] for i in range(0, len(payload), step)]
    for idx, chunk in enumerate(chunks):
        flags = FLAG_MORE if idx < len(chunks) - 1 else 0
        client.send_frame(MSG["WRITE_MC"], rid, chunk, flags)
    resp = client.recv_message()
    assert resp["request_id"] == rid
    assert resp["rc"] == 0, (resp["rc"], resp["err"])
    assert mc.is_file() and mc.stat().st_size > 0

    # 读回 6 events × 2 branches：响应 payload ~ 8 + 8 + 384 > 256 → helper 必须分帧
    ro = client.reader_open(mc, "events")
    assert ro["rc"] == 0
    handle = ro["handle"]
    tlv = client.reader_read_tlv(handle, branches, 0, 6)
    assert tlv["rc"] == 0, (tlv["rc"], tlv["err"])
    assert client.last_frame_count >= 2, f"expected chunked response, got {client.last_frame_count} frame(s)"
    got = tlv["momenta"]
    assert len(got) == len(mom)
    for i, (a, b) in enumerate(zip(got, mom)):
        assert abs(a - b) < 1e-9, f"mismatch at {i}: {a} vs {b}"
    assert client.reader_close(handle)["rc"] == 0
    client.close()


# ---------------------------------------------------------------------------
# 协议：stub 上的 reader / result / write_mc / tgen happy path
# ---------------------------------------------------------------------------


def test_stub_reader_roundtrip(spawn_raw, stub_so, tmp_path):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    assert c.check()["rc"] == 0

    branches = ["pi+", "pi-"]
    mom = _momenta_2x2() * 2  # 4 events
    weights = [1.5, 2.5, 3.5, 4.5]
    mc = tmp_path / "rt.root"
    # write_mc 4 events: momenta 4*2*4
    payload = _write_mc_payload(mc, "events", "rt", branches, mom, weights)
    assert c.request("WRITE_MC", payload)["rc"] == 0
    ro = c.reader_open(mc, "events")
    assert ro["rc"] == 0, (ro["rc"], ro["err"])
    handle = ro["handle"]
    assert handle == 1
    assert c.reader_entries(handle)["entries"] == 4
    # offset=1, count=2, 分支顺序反转为 ["pi-", "pi+"]：输出按 [event][branch][4]
    tlv = c.reader_read_tlv(handle, ["pi-", "pi+"], 1, 2)
    assert tlv["rc"] == 0
    got = tlv["momenta"]
    assert len(got) == 2 * 2 * 4
    event_branch_order = [(1, 1), (1, 0), (2, 1), (2, 0)]
    for k, (e, b) in enumerate(event_branch_order):
        src = (e * 2 + b) * 4
        for j in range(4):
            assert abs(got[k * 4 + j] - mom[src + j]) < 1e-9
    dbl = c.reader_read_double(handle, "weight", 2, 2)
    assert dbl["rc"] == 0
    assert dbl["values"] == [3.5, 4.5]
    assert c.reader_close(handle)["rc"] == 0
    r = c.reader_close(handle)
    assert r["rc"] == -1 and "unknown reader handle" in r["err"]
    c.close()


def test_stub_reader_errors(spawn_raw, stub_so, tmp_path):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    mc = tmp_path / "err.root"
    assert c.request("WRITE_MC", _write_mc_payload(mc, "events", "t", ["pi+"], [1, 2, 3, 4], [1.0]))["rc"] == 0
    ro = c.reader_open(mc, "events")
    assert ro["rc"] == 0
    handle = ro["handle"]
    # 缺分支 / 类型错误 / 区间越界 / 负 count / 未知 handle
    r = c.reader_read_tlv(handle, ["nope"], 0, 1)
    assert r["rc"] == -3 and "not found" in r["err"]
    r = c.reader_read_tlv(handle, ["bad"], 0, 1)
    assert r["rc"] == -4 and "not a TLorentzVector" in r["err"]
    r = c.reader_read_tlv(handle, ["pi+"], 0, 5)
    assert r["rc"] == -1 and "out of bounds" in r["err"]
    r = c.reader_read_tlv(handle, ["pi+"], 0, -1)
    assert r["rc"] == -1 and "count must be >= 0" in r["err"]
    r = c.reader_read_tlv(handle, ["pi+"], -2, 1)
    assert r["rc"] == -1 and "offset must be >= 0" in r["err"]
    r = c.reader_read_double(handle, "nope", 0, 1)
    assert r["rc"] == -3
    r = c.request("READER_ENTRIES", __import__("struct").pack("<Q", 4242))
    assert r["rc"] == -1 and "unknown reader handle 4242" in r["err"]
    r = c.reader_open(tmp_path / "missing.root", "events")
    assert r["rc"] == -3
    r = c.reader_open(mc, "wrong_tree")
    assert r["rc"] == -3 and "tree" in r["err"]
    c.close()


def test_stub_result_writer_manifest(spawn_raw, stub_so, tmp_path):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    res = tmp_path / "result.txt"
    ro = c.result_open(res, "RECREATE")
    assert ro["rc"] == 0
    rh = ro["handle"]
    assert c.result_write_legends(rh, ["L0", "L1"])["rc"] == 0
    assert c.result_write_saved_weight(
        rh,
        "fitting result weights",
        [1.0, 2.0],
        ["weight_0", "weight_1"],
        [1.0, 2.0, 3.0, 4.0],
        ["p0"],
        [5.0, 6.0],
        ["pi+"],
        [1, 2, 3, 4, 5, 6, 7, 8],
    )["rc"] == 0
    assert c.result_write_axis_labels(rh, "plots", "xlab", "ylab")["rc"] == 0
    assert c.result_write_hist1(rh, "plots", "h1", 2, 0.0, 1.0, [1.5, 2.5])["rc"] == 0
    assert c.result_write_hist2(rh, "plots", "h2", 2, 0.0, 1.0, 2, 0.0, 1.0, [1, 2, 3, 4])["rc"] == 0
    assert c.result_write_matrix(rh, "mat", 2, [1, 2, 3, 4])["rc"] == 0
    assert c.result_write_integrals(rh, 1.0, 2.0, 3.0, 4.0, 2)["rc"] == 0
    assert c.result_close(rh)["rc"] == 0
    lines = res.read_text().splitlines()
    assert lines[0] == "legends\t2\tL0\tL1"
    assert lines[1].startswith("saved_weight\tfitting result weights\t2\t2\t1\t1\t")
    assert "\tweight_0,weight_1\t" in lines[1]
    assert lines[2] == "axis_labels\tplots\txlab\tylab"
    assert lines[3] == "hist1\tplots\th1\t2\t0\t1\t1.5,2.5"
    assert lines[4] == "hist2\tplots\th2\t2\t0\t1\t2\t0\t1\t1,2,3,4"
    assert lines[5] == "matrix\tmat\t2\t1,2,3,4"
    assert lines[6] == "integrals\t1\t2\t3\t4\t2"
    # 关闭后同一 handle 再关：unknown
    r = c.result_close(rh)
    assert r["rc"] == -1 and "unknown result handle" in r["err"]
    c.close()


def test_stub_result_close_failure_still_removes_handle(spawn_raw, stub_so, tmp_path):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    res = tmp_path / "close_fail_result.txt"
    ro = c.result_open(res, "RECREATE")
    assert ro["rc"] == 0
    rh = ro["handle"]
    assert c.result_write_legends(rh, ["a"])["rc"] == 0
    r = c.result_close(rh)
    assert r["rc"] == -5, (r["rc"], r["err"])
    assert "simulated close failure" in r["err"]
    # 即使 close 返回错误，helper 也必须把句柄从表里摘除
    r2 = c.result_close(rh)
    assert r2["rc"] == -1 and "unknown result handle" in r2["err"]
    c.close()


def test_stub_result_update_mode_semantics(spawn_raw, stub_so, tmp_path):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    missing = tmp_path / "missing_result.txt"
    r = c.result_open(missing, "UPDATE")
    assert r["rc"] == -3, (r["rc"], r["err"])
    assert "UPDATE requires existing file" in r["err"]
    # 先 RECREATE 再 UPDATE 追加
    ro = c.result_open(missing, "RECREATE")
    assert ro["rc"] == 0
    assert c.result_write_legends(ro["handle"], ["first"])["rc"] == 0
    assert c.result_close(ro["handle"])["rc"] == 0
    ro2 = c.result_open(missing, "UPDATE")
    assert ro2["rc"] == 0
    assert c.result_write_legends(ro2["handle"], ["second"])["rc"] == 0
    assert c.result_close(ro2["handle"])["rc"] == 0
    lines = missing.read_text().splitlines()
    assert lines == ["legends\t1\tfirst", "legends\t1\tsecond"]
    c.close()


def test_stub_result_semantic_validation(spawn_raw, stub_so, tmp_path):
    import struct

    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    ro = c.result_open(tmp_path / "val.txt", "RECREATE")
    assert ro["rc"] == 0
    rh = ro["handle"]
    # hist1 nbins vs contents 不匹配
    payload = struct.pack("<Q", rh) + enc_str("d") + enc_str("h") + struct.pack("<idd", 2, 0.0, 1.0) + enc_f64_list([1.0])
    r = c.request("RESULT_WRITE_HIST1", payload)
    assert r["rc"] == -1 and "contents length 1 != nbins 2" in r["err"]
    # hist2 nx*ny 不匹配
    payload = struct.pack("<Q", rh) + enc_str("d") + enc_str("h") + struct.pack("<iddidd", 2, 0.0, 1.0, 3, 0.0, 1.0) + enc_f64_list([1, 2, 3, 4])
    r = c.request("RESULT_WRITE_HIST2", payload)
    assert r["rc"] == -1 and "contents length 4 != nx*ny 6" in r["err"]
    # matrix n*n 不匹配
    payload = struct.pack("<Q", rh) + enc_str("m") + struct.pack("<i", 2) + enc_f64_list([1, 2, 3])
    r = c.request("RESULT_WRITE_MATRIX", payload)
    assert r["rc"] == -1 and "values length 3 != n*n 4" in r["err"]
    # saved_weight total_weight 长度不匹配
    payload = (
        struct.pack("<Q", rh)
        + enc_str("t")
        + struct.pack("<q", 2)
        + enc_f64_list([1.0])
        + enc_str_list([])
        + enc_f64_list([])
        + enc_str_list([])
        + enc_f64_list([])
        + enc_str_list([])
        + enc_f64_list([])
    )
    r = c.request("RESULT_WRITE_SAVED_WEIGHT", payload)
    assert r["rc"] == -1 and "total_weight length 1 != n_events 2" in r["err"]
    # integrals 负 n_partials
    payload = struct.pack("<Q", rh) + struct.pack("<ddddi", 0, 0, 0, 0, -1)
    r = c.request("RESULT_WRITE_INTEGRALS", payload)
    assert r["rc"] == -1 and "n_partials must be >= 0" in r["err"]
    # 未知 result handle
    r = c.request("RESULT_WRITE_LEGENDS", struct.pack("<Q", 777) + enc_str_list(["x"]))
    assert r["rc"] == -1 and "unknown result handle 777" in r["err"]
    c.result_close(rh)
    c.close()


def test_stub_write_mc_and_semantic_validation(spawn_raw, stub_so, tmp_path):
    import struct

    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    # weights 长度不等于 n_events
    payload = _write_mc_payload(tmp_path / "bad.root", "events", "t", ["pi+", "pi-"], _momenta_2x2(), [1.0], n_events=2)
    r = c.request("WRITE_MC", payload)
    assert r["rc"] == -1 and "weights length 1 != n_events 2" in r["err"]
    # momenta 长度不等于 n_events*n_branches*4
    payload = _write_mc_payload(tmp_path / "bad2.root", "events", "t", ["pi+", "pi-"], [1.0, 2.0, 3.0, 4.0], None, n_events=2)
    r = c.request("WRITE_MC", payload)
    assert r["rc"] == -1 and "momenta length 4 != n_events*n_branches*4 16" in r["err"]
    # has_weights=2 非法
    payload = (
        enc_str(str(tmp_path / "bad3.root"))
        + enc_str("events")
        + enc_str("t")
        + enc_str_list(["pi+"])
        + struct.pack("<q", 1)
        + enc_f64_list([1, 2, 3, 4])
        + b"\x02"
        + enc_f64_list([1.0])
    )
    r = c.request("WRITE_MC", payload)
    assert r["rc"] == -1 and "has_weights must be 0 or 1" in r["err"]
    # 写失败（目录不存在）→ stub 返回 EWRITE (-5)
    bad_path = tmp_path / "no_such_dir" / "out.root"
    payload = _write_mc_payload(bad_path, "events", "t", ["pi+"], [1.0, 2.0, 3.0, 4.0], [1.0])
    r = c.request("WRITE_MC", payload)
    assert r["rc"] == -5, (r["rc"], r["err"])
    assert "cannot open" in r["err"]
    c.close()


def test_stub_write_mc_without_weights(spawn_raw, stub_so, tmp_path):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    mc = tmp_path / "now.root"
    payload = _write_mc_payload(mc, "events", "t", ["pi+"], [1.0, 2.0, 3.0, 4.0], None)
    assert c.request("WRITE_MC", payload)["rc"] == 0
    ro = c.reader_open(mc, "events")
    assert ro["rc"] == 0
    r = c.reader_read_double(ro["handle"], "weight", 0, 1)
    assert r["rc"] == -3  # 没有 weight 分支
    assert c.reader_close(ro["handle"])["rc"] == 0
    c.close()


def test_stub_tgen_happy_path(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    tc = c.tgen_create(3.0, [0.1, 0.2, 0.3], 12345)
    assert tc["rc"] == 0, (tc["rc"], tc["err"])
    th = tc["handle"]
    assert th == 1
    assert c.tgen_weight_max(th)["wtmax"] == 1.25
    assert c.tgen_set_seed(th, 777)["rc"] == 0
    gen = c.tgen_generate(th, 3)
    assert gen["rc"] == 0, (gen["rc"], gen["err"])
    assert gen["trials"] == 3 * 2 + (777 % 3)
    assert gen["n_events"] == 3 and gen["n_daughters"] == 3
    assert len(gen["momenta"]) == 3 * 3 * 4
    assert len(gen["base_weights"]) == 3
    # 确定性公式验证：E = mother/nf + 0.001*s, px=0.1*s, s=(e+1)+0.1*d
    for e in range(3):
        for d in range(3):
            s = (e + 1) + 0.1 * d
            base = (e * 3 + d) * 4
            assert abs(gen["momenta"][base + 0] - (3.0 / 3 + 0.001 * s)) < 1e-12
            assert abs(gen["momenta"][base + 1] - 0.1 * s) < 1e-12
            assert abs(gen["momenta"][base + 2] - (-0.05 * s)) < 1e-12
            assert abs(gen["momenta"][base + 3] - 0.01 * s) < 1e-12
        assert abs(gen["base_weights"][e] - (0.5 + 0.01 * e + 0.001 * (777 % 997))) < 1e-12
    diag = c.tgen_diagnostics(th)
    assert diag["rc"] == 0
    assert (diag["last_swapped"], diag["last_restored"], diag["restore_count"]) == (1, 1, 1)
    gen2 = c.tgen_generate(th, 2)
    assert gen2["rc"] == 0
    diag2 = c.tgen_diagnostics(th)
    assert diag2["restore_count"] == 2
    assert c.tgen_destroy(th)["rc"] == 0
    r = c.tgen_destroy(th)
    assert r["rc"] == -1 and "unknown tgen handle" in r["err"]
    c.close()


def test_stub_tgen_validation_and_errors(spawn_raw, stub_so):
    h = spawn_raw(stub_so)
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    r = c.tgen_create(3.0, [0.1], 1)
    assert r["rc"] == -1 and "at least 2 daughters" in r["err"]
    r = c.tgen_create(3.0, [0.1] * 19, 1)
    assert r["rc"] == -1 and "at most 18 daughters" in r["err"]
    r = c.tgen_create(3.0, [0.1, 0.2], 5)
    assert r["rc"] == 0
    th = r["handle"]
    # 负 n_events
    r = c.request("TGEN_GENERATE", __import__("struct").pack("<Qq", th, -1))
    assert r["rc"] == -1 and "n_events must be >= 0" in r["err"]
    # 未知 handle
    r = c.request("TGEN_WEIGHT_MAX", __import__("struct").pack("<Q", 999))
    assert r["rc"] == -1 and "unknown tgen handle 999" in r["err"]
    r = c.request("TGEN_DIAGNOSTICS", __import__("struct").pack("<Q", 999))
    assert r["rc"] == -1
    c.tgen_destroy(th)
    c.close()


def test_tgen_generate_failure_keeps_diagnostics(spawn_raw, stub_so):
    """generate 失败返回错误后，句柄与 diagnostics 仍可读（错误路径语义）。"""
    h = spawn_raw(stub_so, env_extra={"STUB_TGEN_GEN_FAIL": "1"})
    c = ProtoClient(h["sock"])
    assert c.hello(expected_root_version="6.40.02", expected_abi_version="rootio-abi/2.0")["rc"] == 0
    tc = c.tgen_create(3.0, [0.1, 0.2, 0.3], 1)
    assert tc["rc"] == 0
    th = tc["handle"]
    gen = c.tgen_generate(th, 2)
    assert gen["rc"] == -6, (gen["rc"], gen["err"])
    assert "simulated tgen_generate failure" in gen["err"]
    diag = c.tgen_diagnostics(th)
    assert diag["rc"] == 0
    assert (diag["last_swapped"], diag["last_restored"], diag["restore_count"]) == (2, 3, 1)
    assert c.tgen_destroy(th)["rc"] == 0
    c.close()


# ---------------------------------------------------------------------------
# 真实 rootio 端到端（rootio.cpp + 真实 ROOT；缺失时 skip）
# ---------------------------------------------------------------------------


def test_real_rootio_helper_fd_roundtrip(rt, real_desc, real_env, helper_bin, tmp_path):
    desc = dict(real_desc)
    desc["helper_path"] = str(helper_bin)
    h = rt.launch_helper(desc, os.getpid(), env=real_env)
    try:
        c = connect_endpoint(h["endpoint"])
        r = c.hello(expected_root_version=desc["root_version"], expected_abi_version=desc["abi_version"])
        assert r["rc"] == 0, (r["rc"], r["err"])
        info = r["info"]
        assert info["root_build_version"] == desc["root_version"]
        assert info["root_runtime_version"] == desc["root_version"]
        assert info["helper_pid"] == h["helper_pid"]
        assert info["parent_pid"] == os.getpid()

        # mc 写出 + reader 回读
        branches = ["pi+", "pi-"]
        mom = _momenta_2x2()
        weights = [1.25, 2.5]
        mc = tmp_path / "real_events.root"
        wr = c.write_mc(mc, "events", "real helper test", branches, mom, weights)
        assert wr["rc"] == 0, (wr["rc"], wr["err"])
        assert mc.is_file() and mc.stat().st_size > 0
        ro = c.reader_open(mc, "events")
        assert ro["rc"] == 0, (ro["rc"], ro["err"])
        handle = ro["handle"]
        assert c.reader_entries(handle)["entries"] == 2
        tlv = c.reader_read_tlv(handle, branches, 0, 2)
        assert tlv["rc"] == 0, (tlv["rc"], tlv["err"])
        got = tlv["momenta"]
        assert len(got) == len(mom)
        for i, (a, b) in enumerate(zip(got, mom)):
            assert abs(a - b) < 1e-9, f"TLV mismatch at {i}: {a} vs {b}"
        dbl = c.reader_read_double(handle, "weight", 0, 2)
        assert dbl["rc"] == 0, (dbl["rc"], dbl["err"])
        assert all(abs(a - b) < 1e-9 for a, b in zip(dbl["values"], weights))
        assert c.reader_close(handle)["rc"] == 0

        # result writer 最小路径
        res = tmp_path / "real_result.root"
        ro = c.result_open(res, "RECREATE")
        assert ro["rc"] == 0, (ro["rc"], ro["err"])
        rh = ro["handle"]
        assert c.result_write_legends(rh, ["L0"])["rc"] == 0
        assert c.result_write_hist1(rh, "plots", "hdata", 2, 0.0, 1.0, [1.0, 2.0])["rc"] == 0
        assert c.result_write_matrix(rh, "interference_rec", 2, [1.0, 0.0, 0.0, 1.0])["rc"] == 0
        assert c.result_write_integrals(rh, 1.0, 2.0, 3.0, 4.0, 1)["rc"] == 0
        assert c.result_close(rh)["rc"] == 0, "result_close failed"
        assert res.is_file() and res.stat().st_size > 0

        # tgen 最小路径
        tc = c.tgen_create(3.0969, [0.13957, 0.13957, 0.493677], 12345)
        assert tc["rc"] == 0, (tc["rc"], tc["err"])
        th = tc["handle"]
        wm = c.tgen_weight_max(th)
        assert wm["rc"] == 0 and wm["wtmax"] > 0
        assert c.tgen_set_seed(th, 777)["rc"] == 0
        gen = c.tgen_generate(th, 3)
        assert gen["rc"] == 0, (gen["rc"], gen["err"])
        assert gen["n_events"] == 3 and gen["n_daughters"] == 3
        assert len(gen["momenta"]) == 3 * 3 * 4
        assert len(gen["base_weights"]) == 3
        diag = c.tgen_diagnostics(th)
        assert diag["rc"] == 0
        assert c.tgen_destroy(th)["rc"] == 0

        assert c.shutdown()["rc"] == 0
        c.close()
        assert rt.wait_helper_exit(h, timeout=10) == 0
        assert "rootio_check ok" in _log_text(h["helper_log"])
    finally:
        rt.stop_helper(h)


def test_real_rootio_helper_uds(rt, real_desc, real_env, helper_bin):
    desc = dict(real_desc)
    desc["helper_path"] = str(helper_bin)
    h = rt.launch_helper_uds(desc, os.getpid(), env=real_env)
    try:
        c = connect_endpoint(h["endpoint"])
        r = c.hello(expected_root_version=desc["root_version"], expected_abi_version=desc["abi_version"])
        assert r["rc"] == 0, (r["rc"], r["err"])
        assert r["info"]["root_build_version"] == desc["root_version"]
        assert c.shutdown()["rc"] == 0
        c.close()
        assert rt.wait_helper_exit(h, timeout=10) == 0
        assert not os.path.exists(h["socket_path"])
    finally:
        rt.stop_helper(h)
