"""tests/rootio/test_runtime.py — ctpwa/rootio_runtime.py + ctpwa_rootio_runtime.py 测试。

覆盖：ROOT discovery（严格/优先级）、cache key、纯 Python ELF 解析、§7.6 产物准入、
缓存/死缓存双检重建/并发冷启动、CTPWA_ROOTIO_SO、干净环境自检、inprocess 真实环境探针
（成功/预加载冲突/异 libCore/负信号）、helper 按需编译、日志清理、CLI/TSV/JSON 契约、
顶层 launcher 不 import ctpwa。

注意：本沙箱 $HOME/.cache 可能只读，所有 ensure 都显式用 tmp_path 作 CTPWA_ROOTIO_CACHE。
真实 rootio 编译（~8s）在 session 级只发生一次（fixture real_ensure）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

import _rt
from _fixtures import *  # noqa: F401,F403

SYSTEM_PYTHON = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _tsv_lines(text: str):
    return [ln for ln in text.strip().splitlines() if ln.strip()]


def _parse_json_stdout(proc):
    lines = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.strip()]
    assert lines, f"no stdout; stderr={proc.stderr}"
    return json.loads(lines[-1])


def _start_parent(code: str, env=None):
    """启动一个 sleep 的父进程（用于 inprocess 探针读 /proc/<pid>/maps）。"""
    p = subprocess.Popen(
        [SYSTEM_PYTHON, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    line = p.stdout.readline().strip()
    if line != "ready":
        err = p.stderr.read()[:600]
        p.kill()
        p.wait(timeout=5)
        pytest.skip(f"parent helper process failed to start: {line!r} {err}")
    return p


def _stop(p):
    try:
        if p.poll() is None:
            p.kill()
        p.wait(timeout=5)
    except Exception:  # noqa: BLE001
        pass


PARENT_SSL = (
    "import ctypes, ssl, time; ctypes.CDLL('libstdc++.so.6'); "
    "print('ready', flush=True); time.sleep(120)"
)


def _make_fake_root_config(tmp_path: Path, real_root_config: str, name: str = "fake_root") -> Path:
    """用真实 root-config 的输出来做假 root-config（验证 discovery 优先级/严格模式）。"""
    vals = {
        "--version": _rt.run_root_config("--version", root_config=real_root_config),
        "--prefix": _rt.run_root_config("--prefix", root_config=real_root_config),
        "--incdir": _rt.run_root_config("--incdir", root_config=real_root_config),
        "--libdir": _rt.run_root_config("--libdir", root_config=real_root_config),
        "--cflags": _rt.run_root_config("--cflags", root_config=real_root_config),
    }
    d = tmp_path / name / "bin"
    d.mkdir(parents=True)
    script = d / "root-config"
    lines = ["#!/bin/sh", "case \"$1\" in"]
    for flag, val in vals.items():
        lines.append(f"  {flag}) echo '{val}' ;;")
    lines += ["  *) exit 1 ;;", "esac"]
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o755)
    return script


def _make_fake_libcrypto(tmp_path: Path) -> Path:
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc not available to build fake libcrypto")
    src = tmp_path / "fake_crypto.c"
    src.write_text("int fake_libcrypto_marker = 1;\n")
    out = tmp_path / "libcrypto.so.3"
    p = subprocess.run(
        [gcc, "-shared", "-fPIC", "-Wl,-soname,libcrypto.so.3", str(src), "-o", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert p.returncode == 0, p.stderr
    return out


# ---------------------------------------------------------------------------
# --print-plan
# ---------------------------------------------------------------------------


def test_print_plan_json_and_tsv(rt, root_config_path, tmp_path):
    cache_dir = tmp_path / "never_created_cache"
    env = _rt.base_env(cache_dir)
    p = _rt.run_runtime_cli(["--print-plan", "--format", "json"], env=env)
    assert p.returncode == 0, p.stderr
    plan = json.loads(p.stdout)
    for key in (
        "root_prefix",
        "root_libdir",
        "root_incdir",
        "root_version",
        "root_config",
        "cache_key",
        "target_so",
        "compile_command",
        "libs",
        "libcore",
        "compiler",
        "compiler_version",
        "rpath",
        "abi_version",
        "abi_major",
        "protocol_version",
    ):
        assert key in plan, f"missing plan key {key}"
    assert plan["root_version"] == _rt.run_root_config("--version", root_config=root_config_path)
    assert plan["root_prefix"] == _rt.run_root_config("--prefix", root_config=root_config_path)
    assert plan["root_libdir"] == _rt.run_root_config("--libdir", root_config=root_config_path)
    assert plan["abi_version"] == "rootio-abi/2.0" and plan["abi_major"] == 2
    assert plan["protocol_version"] == 1
    assert "MathCore" in plan["libs"]
    cmd = plan["compile_command"]
    assert cmd[0] == plan["compiler"]
    assert "-O2" in cmd and "-fPIC" in cmd and "-shared" in cmd
    assert "-Wl,-z,defs" in cmd
    assert any(x.startswith("-Wl,--disable-new-dtags,-rpath,") for x in cmd)
    # cflags 必须在 -O2 之后；-ldl、-Wl,-z,defs、rpath 在末尾
    assert cmd.index("-O2") < cmd.index("-I" + plan["root_incdir"])
    assert cmd.index("-lCore") < cmd.index("-lMathCore") < cmd.index("-ldl")
    assert cmd.index("-ldl") < cmd.index("-Wl,-z,defs")
    assert plan["cache_key"] in plan["target_so"]
    # print-plan 不得创建缓存目录/编译
    assert not cache_dir.exists()

    # TSV：key<TAB>value 行；关键 key 必须在
    pt = _rt.run_runtime_cli(["--print-plan", "--format", "tsv"], env=env)
    assert pt.returncode == 0, pt.stderr
    tsv = _rt.parse_tsv(pt.stdout)
    assert tsv["root_prefix"] == plan["root_prefix"]
    assert tsv["root_libdir"] == plan["root_libdir"]
    assert tsv["root_version"] == plan["root_version"]
    assert tsv["cache_key"] == plan["cache_key"]
    assert json.loads(tsv["compile_command"]) == plan["compile_command"]
    assert tsv["mode"] == "helper"
    assert not cache_dir.exists()


def test_print_plan_root642_key_differs(rt, real_desc, root642_config):
    p640 = _rt.run_runtime_cli(["--print-plan", "--format", "json"], env=_rt.base_env())
    assert p640.returncode == 0, p640.stderr
    plan640 = json.loads(p640.stdout)
    env642 = _rt.base_env(CTPWA_ROOT_CONFIG=root642_config)
    p642 = _rt.run_runtime_cli(["--print-plan", "--format", "json"], env=env642)
    assert p642.returncode == 0, p642.stderr
    plan642 = json.loads(p642.stdout)
    assert plan642["root_version"] == "6.42.02"
    assert plan642["root_libdir"].endswith("root642/lib")
    assert plan642["cache_key"] != plan640["cache_key"]
    assert plan642["cache_key"] != real_desc["cache_key"]
    assert plan642["libcore"]["soname"] == "libCore.so.6.42"


# ---------------------------------------------------------------------------
# ROOT discovery：严格模式 + 优先级
# ---------------------------------------------------------------------------


def test_root_config_strict_invalid_does_not_fall_back(rt, root_config_path, tmp_path):
    fake = _make_fake_root_config(tmp_path, root_config_path, name="valid_root")
    env = _rt.base_env(CTPWA_ROOT_CONFIG=str(tmp_path / "missing_root-config"), ROOTSYS=str(fake.parent.parent))
    p = _rt.run_runtime_cli(["--print-plan", "--format", "json"], env=env)
    assert p.returncode == 1
    assert p.stdout == ""
    assert "explicit root-config invalid" in p.stderr
    assert "missing_root-config" in p.stderr


def test_root_discovery_precedence(rt, root_config_path, tmp_path):
    fake1 = _make_fake_root_config(tmp_path, root_config_path, name="root_rootsys")
    fake2 = _make_fake_root_config(tmp_path, root_config_path, name="root_conda")
    # CTPWA_ROOT_CONFIG 显式优先于一切
    env = _rt.base_env(
        CTPWA_ROOT_CONFIG=str(fake2),
        ROOTSYS=str(fake1.parent.parent),
        CONDA_PREFIX=str(fake1.parent.parent),
    )
    info = rt.discover_root_config(env=env)
    assert info["source"] == "explicit:CTPWA_ROOT_CONFIG"
    assert info["root_config"] == str(fake2)
    # 未显式时 ROOTSYS 优先于 CONDA_PREFIX / sys.prefix / PATH
    env = _rt.base_env(
        ROOTSYS=str(fake1.parent.parent),
        CONDA_PREFIX=str(fake2.parent.parent),
    )
    info = rt.discover_root_config(env=env)
    assert info["source"] == "env:ROOTSYS"
    assert info["root_config"] == str(fake1)
    # ROOTSYS 无效（无 root-config）时回退 CONDA_PREFIX
    env = _rt.base_env(
        ROOTSYS=str(tmp_path / "no_such_rootsys"),
        CONDA_PREFIX=str(fake2.parent.parent),
    )
    info = rt.discover_root_config(env=env)
    assert info["source"] == "env:CONDA_PREFIX"
    assert info["root_config"] == str(fake2)
    # 参数 root_config 与 CTPWA_ROOT_CONFIG 同时存在时参数优先
    env = _rt.base_env(CTPWA_ROOT_CONFIG=str(fake2))
    info = rt.discover_root_config(root_config=str(fake1), env=env)
    assert info["root_config"] == str(fake1)


def test_root_config_validation_rejects_bad_root(rt, tmp_path):
    """缺 TFile.h / 缺 RVersion / 缺 libCore 的假 root-config 必须被拒绝。"""
    bad_inc = tmp_path / "bad_inc"
    bad_inc.mkdir()
    fake = tmp_path / "badroot" / "bin" / "root-config"
    fake.parent.mkdir(parents=True)
    fake.write_text(
        "#!/bin/sh\n"
        "case \"$1\" in\n"
        "  --version) echo 9.99.99 ;;\n"
        f"  --prefix) echo '{tmp_path / 'badroot'}' ;;\n"
        f"  --incdir) echo '{bad_inc}' ;;\n"
        "  --libdir) echo '/nonexistent/lib' ;;\n"
        "  --cflags) echo '-I/nonexistent/include' ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    fake.chmod(0o755)
    with pytest.raises(rt.RootIOError) as exc:
        rt.discover_root_config(env=_rt.base_env(CTPWA_ROOT_CONFIG=str(fake)))
    assert "TFile.h missing" in str(exc.value)

    # 有真实 TFile.h 但缺 RVersion.h/RVersion.hxx → 拒绝
    real_inc = _rt.run_root_config("--incdir", root_config=str(fake)) if False else None
    root_cfg = shutil.which("root-config")
    if root_cfg:
        real_inc = _rt.run_root_config("--incdir", root_config=root_cfg)
        real_lib = _rt.run_root_config("--libdir", root_config=root_cfg)
        inc_ok = tmp_path / "inc_no_rv"
        inc_ok.mkdir()
        shutil.copy2(Path(real_inc) / "TFile.h", inc_ok / "TFile.h")
        fake2 = tmp_path / "norv" / "bin" / "root-config"
        fake2.parent.mkdir(parents=True)
        fake2.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  --version) echo 6.40.02 ;;\n"
            f"  --prefix) echo '{tmp_path / 'norv'}' ;;\n"
            f"  --incdir) echo '{inc_ok}' ;;\n"
            f"  --libdir) echo '{real_lib}' ;;\n"
            "  --cflags) echo '-I/no' ;;\n"
            "  *) exit 1 ;;\n"
            "esac\n"
        )
        fake2.chmod(0o755)
        with pytest.raises(rt.RootIOError) as exc:
            rt.discover_root_config(env=_rt.base_env(CTPWA_ROOT_CONFIG=str(fake2)))
        assert "RVersion.h/RVersion.hxx missing" in str(exc.value)

        # TFile.h/RVersion 都在，但 libdir 无 libCore.so*（且无 libCore.so）→ 拒绝
        empty_lib = tmp_path / "empty_lib"
        empty_lib.mkdir()
        fake3 = tmp_path / "nolib" / "bin" / "root-config"
        fake3.parent.mkdir(parents=True)
        fake3.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  --version) echo 6.40.02 ;;\n"
            f"  --prefix) echo '{tmp_path / 'nolib'}' ;;\n"
            f"  --incdir) echo '{real_inc}' ;;\n"
            f"  --libdir) echo '{empty_lib}' ;;\n"
            "  --cflags) echo '-I/no' ;;\n"
            "  *) exit 1 ;;\n"
            "esac\n"
        )
        fake3.chmod(0o755)
        with pytest.raises(rt.RootIOError) as exc:
            rt.discover_root_config(env=_rt.base_env(CTPWA_ROOT_CONFIG=str(fake3)))
        assert "no libCore.so*" in str(exc.value)


# ---------------------------------------------------------------------------
# --ensure：descriptor、冷/暖缓存、TSV/JSON
# ---------------------------------------------------------------------------


def test_ensure_cold_descriptor(rt, real_desc, real_env):
    """session fixture 的首次 ensure（冷缓存）。"""
    assert real_desc["cache_hit"] is False
    assert real_desc["compile_seconds"] > 0
    assert real_desc["mode"] == "helper"
    assert real_desc["so_path"] and os.path.isfile(real_desc["so_path"])
    assert os.path.getsize(real_desc["so_path"]) > 0
    assert os.path.isabs(real_desc["helper_log_dir"])
    build_json = Path(real_desc["so_path"]).parent / "build.json"
    assert build_json.is_file()
    meta = json.loads(build_json.read_text())
    assert meta["key"] == real_desc["cache_key"]
    assert meta["self_checked"] is True
    assert meta["so_sha256"] == hashlib.sha256(Path(real_desc["so_path"]).read_bytes()).hexdigest()
    assert meta["libcore"]["value"] and meta["libcore"]["method"] in ("build-id", "sha256", "size_mtime")
    # build.json 记录 key 输入（可复现/可审计）
    payload = meta["key_payload"]
    assert payload["root"]["libdir_real"] == os.path.realpath(real_desc["root_libdir"])
    assert payload["libcore"]["value"] == meta["libcore"]["value"]
    assert payload["source"]["rootio_cpp_sha256"]
    assert "MathCore" in payload["root"]["libs"]
    assert meta["compile_command"][0] == meta["compiler"]


def test_ensure_warm_cache_hit_and_formats(rt, real_desc, real_env):
    # 第二次 ensure：命中缓存（暖缓存自检在锁外）
    p = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=real_env)
    assert p.returncode == 0, p.stderr
    desc = json.loads(p.stdout)
    assert desc["cache_hit"] is True
    assert desc["compile_seconds"] == 0.0
    assert desc["so_path"] == real_desc["so_path"]
    assert desc["cache_key"] == real_desc["cache_key"]
    assert desc["root_prefix"] == real_desc["root_prefix"]
    assert desc["root_libdir"] == real_desc["root_libdir"]
    assert desc["abi_version"] == "rootio-abi/2.0" and desc["abi_major"] == 2
    assert desc["protocol_version"] == 1
    assert desc["helper_path"] and os.path.isfile(desc["helper_path"])
    assert set(desc.keys()) == set(rt.DESCRIPTOR_FIELDS)

    # TSV：固定字段顺序 + key<TAB>value；bool 小写
    pt = _rt.run_runtime_cli(["--ensure", "--format", "tsv"], env=real_env)
    assert pt.returncode == 0, pt.stderr
    lines = _tsv_lines(pt.stdout)
    assert [ln.split("\t", 1)[0] for ln in lines] == list(rt.DESCRIPTOR_FIELDS)
    tsv = _rt.parse_tsv(pt.stdout)
    assert tsv["cache_hit"] == "true"
    assert tsv["compile_seconds"] == "0.000"
    assert tsv["abi_major"] == "2"
    assert tsv["protocol_version"] == "1"
    assert tsv["mode"] == "helper"
    assert tsv["so_path"] == desc["so_path"]
    assert tsv["root_prefix"] == desc["root_prefix"]
    assert tsv["helper_path"] == desc["helper_path"]
    assert tsv["helper_log_dir"] == desc["helper_log_dir"]
    # 非 --ensure 的 stdout 不能有任何诊断噪声
    assert pt.stdout.startswith("so_path\t")


def test_ensure_force_rebuild(rt, real_env):
    p = _rt.run_runtime_cli(["--ensure", "--force", "--format", "json"], env=real_env)
    assert p.returncode == 0, p.stderr
    desc = json.loads(p.stdout)
    assert desc["cache_hit"] is False
    assert desc["compile_seconds"] > 0
    assert os.path.isfile(desc["so_path"])
    # 之后再次 ensure 命中
    p2 = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=real_env)
    assert p2.returncode == 0, p2.stderr
    desc2 = json.loads(p2.stdout)
    assert desc2["cache_hit"] is True and desc2["compile_seconds"] == 0.0


def test_dead_cache_rebuild_hash_mismatch(rt, real_desc, real_env, tmp_path):
    """build.json 看起来有效但 .so 内容被改（sha256 不匹配）→ 必须重建而不是带病加载。"""
    src_cache = Path(real_env["CTPWA_ROOTIO_CACHE"])
    key = real_desc["cache_key"]
    dst_cache = tmp_path / "cache_dead_hash"
    shutil.copytree(src_cache / key, dst_cache / key)
    so = dst_cache / key / "_rootio.so"
    with open(so, "ab") as fh:
        fh.write(b"corrupted-tail")
    corrupt_sha = hashlib.sha256(so.read_bytes()).hexdigest()
    env = _rt.base_env(dst_cache)
    p = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env)
    assert p.returncode == 0, p.stderr
    desc = json.loads(p.stdout)
    assert desc["cache_hit"] is False
    assert desc["compile_seconds"] > 0
    new_bytes = Path(desc["so_path"]).read_bytes()
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    assert new_sha != corrupt_sha
    assert b"corrupted-tail" not in new_bytes
    # 重新编译产物可加载（自检通过）；再次 ensure 命中
    assert desc["so_path"] == str(so)
    # 重建后的产物再次命中
    p2 = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env)
    assert p2.returncode == 0, p2.stderr
    assert json.loads(p2.stdout)["cache_hit"] is True


def test_dead_cache_rebuild_static_admission_failure(rt, real_desc, real_env, tmp_path):
    """元数据 hash/size 自洽但 ELF 准入失败（非 ELF/缺符号）→ 同样触发重建。"""
    src_cache = Path(real_env["CTPWA_ROOTIO_CACHE"])
    key = real_desc["cache_key"]
    dst_cache = tmp_path / "cache_dead_static"
    shutil.copytree(src_cache / key, dst_cache / key)
    so = dst_cache / key / "_rootio.so"
    bogus = b"this is not an ELF shared object\n"
    so.write_bytes(bogus)
    meta_path = dst_cache / key / "build.json"
    meta = json.loads(meta_path.read_text())
    meta["so_sha256"] = hashlib.sha256(bogus).hexdigest()
    meta["so_size"] = len(bogus)
    meta_path.write_text(json.dumps(meta, indent=2))
    env = _rt.base_env(dst_cache)
    p = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env)
    assert p.returncode == 0, p.stderr
    desc = json.loads(p.stdout)
    assert desc["cache_hit"] is False
    assert desc["compile_seconds"] > 0
    # 产物必须是合法 ELF 且能通过自检
    elf = rt.inspect_elf(desc["so_path"])
    assert "libCore.so" in elf["needed"] or any(n.startswith("libCore.so") for n in elf["needed"])
    p2 = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env)
    assert p2.returncode == 0 and json.loads(p2.stdout)["cache_hit"] is True


def test_concurrent_cold_ensure_builds_once(rt, tmp_path):
    """两个进程同时冷启动同一 cache key：一个编译，另一个等锁后采用（不重复编译）。"""
    cache_dir = tmp_path / "cache_concurrent"
    env = _rt.base_env(cache_dir)
    procs = [
        subprocess.Popen(
            [sys.executable, str(_rt.RUNTIME_PATH), "--ensure", "--format", "json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(2)
    ]
    outs = []
    for p in procs:
        out, err = p.communicate(timeout=240)
        assert p.returncode == 0, f"rc={p.returncode}\nstderr={err}"
        outs.append(json.loads(out))
    assert outs[0]["so_path"] == outs[1]["so_path"]
    assert outs[0]["cache_key"] == outs[1]["cache_key"]
    hits = sorted(d["cache_hit"] for d in outs)
    assert hits == [False, True], f"expected exactly one build, got cache_hit={[d['cache_hit'] for d in outs]}"
    compiled = [d for d in outs if not d["cache_hit"]][0]
    adopted = [d for d in outs if d["cache_hit"]][0]
    assert compiled["compile_seconds"] > 0
    assert adopted["compile_seconds"] == 0.0
    assert os.path.isfile(outs[0]["so_path"])


# ---------------------------------------------------------------------------
# §7.6 产物准入（静态）+ ELF 解析 + 版本下限 + cache key
# ---------------------------------------------------------------------------


def test_elf_pure_python_matches_readelf(rt, helper_bin, root_stub_so, root_config_path):
    libcore = _rt.run_root_config("--libdir", root_config=root_config_path) + "/libCore.so"
    for path in (libcore, str(helper_bin), str(root_stub_so), "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"):
        if not os.path.isfile(path):
            continue
        a = rt.inspect_elf(path, env={"PATH": "/usr/bin:/bin"})
        b = rt.inspect_elf(path, env={"PATH": "/usr/bin:/bin", "CTPWA_ROOTIO_DISABLE_BINUTILS": "1"})
        assert "readelf" in (a["parser"] or "")
        assert b["parser"] == "pure-python"
        for field in ("needed", "soname", "rpath", "runpath", "version_needs"):
            assert a[field] == b[field], f"{field} mismatch for {path}: readelf={a[field]} pure={b[field]}"
        assert a["build_id"] == b["build_id"]
        assert a["symbols"] == b["symbols"]
    # build-id 来自 note（libCore 6.40 有 build-id）
    lc = rt.inspect_elf(libcore, use_binutils=False)
    if lc["build_id"]:
        assert len(lc["build_id"]) >= 16 and all(c in "0123456789abcdef" for c in lc["build_id"])


def test_libcore_identity_methods(rt, root_config_path, root642_config):
    libdir640 = _rt.run_root_config("--libdir", root_config=root_config_path)
    lc640 = rt.libcore_identity(libdir640)
    assert lc640["soname"] == "libCore.so"
    assert lc640["realpath"].endswith("libCore.so") or os.path.realpath(libdir640 + "/libCore.so") == lc640["realpath"]
    assert lc640["method"] in ("build-id", "sha256")
    if lc640["build_id"]:
        assert lc640["method"] == "build-id" and lc640["value"] == lc640["build_id"]
    libdir642 = _rt.run_root_config("--libdir", root_config=root642_config)
    lc642 = rt.libcore_identity(libdir642)
    assert lc642["soname"] == "libCore.so.6.42"
    if lc642["build_id"] is None:
        # 6.42 libCore 无 build-id：按设计回退 sha256
        assert lc642["method"] == "sha256" and len(lc642["value"]) == 64
    else:
        assert lc642["method"] == "build-id"
    assert lc642["value"] != lc640["value"]


def test_static_admit_real_rootio(rt, real_desc, real_env, stub_so, bad_so, root642_config):
    info = rt.discover_root_config(env=real_env)
    abi = rt.read_abi_info(rt.rootio_source_paths()["dir"])
    libcore = rt.libcore_identity(info["libdir"])
    static = rt.static_admit(real_desc["so_path"], info, abi, libcore, env=real_env)
    assert static["ok"], static["failures"]
    checks = static["checks"]
    assert checks["rpath_kind"] == "RPATH"
    assert checks["libcore_expected_soname"] == libcore["soname"]
    assert any(n == "libCore.so" or n.startswith("libCore.so.") for n in checks["needed"])
    assert checks["required_symbols"] == len(rt.abi_required_symbols(abi["dir"]))
    assert checks["missing_symbols"] == []
    assert checks["version_requirement_failures"] == []

    # 纯 Python 解析路径（无 readelf）同样通过
    pure = rt.static_admit(
        real_desc["so_path"], info, abi, libcore, env=_rt.base_env(real_env["CTPWA_ROOTIO_CACHE"], CTPWA_ROOTIO_DISABLE_BINUTILS="1")
    )
    assert pure["ok"], pure["failures"]
    assert pure["checks"]["elf_parser"] == "pure-python"

    # 目标 libdir 换成 6.42：RPATH / libCore SONAME / ROOT 库全部不匹配
    info642 = rt.discover_root_config(root_config=root642_config)
    libcore642 = rt.libcore_identity(info642["libdir"])
    wrong = rt.static_admit(real_desc["so_path"], info642, abi, libcore642, env=real_env)
    assert wrong["ok"] is False
    joined = "; ".join(wrong["failures"])
    assert "libCore SONAME" in joined
    assert "does not resolve to target libdir" in joined

    # 无 ROOT 链接的纯 C++ 替身：缺 libCore DT_NEEDED / RPATH → 拒绝
    libcore640 = rt.libcore_identity(info["libdir"])
    no_link = rt.static_admit(str(stub_so), info, abi, libcore640, env=real_env)
    assert no_link["ok"] is False
    joined = "; ".join(no_link["failures"])
    assert "no libCore entry" in joined
    assert "DT_RPATH/DT_RUNPATH is empty" in joined

    # 普通系统库（缺 rootio ABI 导出）→ 报缺符号
    libm = next((p for p in ("/lib/x86_64-linux-gnu/libm.so.6", "/usr/lib/x86_64-linux-gnu/libm.so.6") if os.path.isfile(p)), None)
    if libm:
        miss = rt.static_admit(libm, info, abi, libcore640, env=real_env)
        assert miss["ok"] is False
        assert any("missing required rootio ABI exports" in f for f in miss["failures"])


def test_check_version_requirements_unit(rt):
    caps = {
        "glibc": {"path": "/host/libc.so.6", "source": "elf", "versions": {"GLIBC_2.2.5", "GLIBC_2.34"}},
        "libstdcxx": {
            "path": "/host/libstdc++.so.6",
            "source": "elf",
            "versions": {"GLIBCXX_3.4", "GLIBCXX_3.4.30", "CXXABI_1.3.15"},
        },
        "libgcc": {"path": "/host/libgcc_s.so.1", "source": "elf", "versions": {"GCC_3.0"}},
    }
    ok_elf = {
        "version_needs": {
            "libc.so.6": ["GLIBC_2.2.5", "GLIBC_2.34"],
            "libstdc++.so.6": ["GLIBCXX_3.4", "GLIBCXX_3.4.30", "CXXABI_1.3.15"],
            "libgcc_s.so.1": ["GCC_3.0"],
        }
    }
    res = rt.check_version_requirements(ok_elf, caps)
    assert res["failures"] == []
    assert res["details"]["glibc_required_max"] == "GLIBC_2.34"
    assert res["details"]["glibcxx_required_max"] == "GLIBCXX_3.4.30"

    too_new = {
        "version_needs": {
            "libc.so.6": ["GLIBC_2.2.5", "GLIBC_2.38"],
            "libstdc++.so.6": ["GLIBCXX_3.4.32", "CXXABI_1.3.15"],
            "libgcc_s.so.1": ["GCC_3.0"],
        }
    }
    res = rt.check_version_requirements(too_new, caps)
    joined = "; ".join(res["failures"])
    assert "GLIBC requirements not satisfied" in joined and "GLIBC_2.38" in joined
    assert "GLIBCXX requirements not satisfied" in joined and "GLIBCXX_3.4.32" in joined
    assert "GCC requirements" not in joined  # GCC_3.0 由 libgcc_s 满足

    # 宿主版本无法探测 → 保守拒绝
    empty_caps = {"glibc": {"versions": set()}, "libstdcxx": {"versions": set()}, "libgcc": {"versions": set()}}
    res = rt.check_version_requirements(ok_elf, empty_caps)
    assert any("cannot determine host" in f for f in res["failures"])


def test_cache_key_sensitivity_unit(rt, real_env, root_config_path, root642_config):
    source = rt.rootio_source_paths()
    abi = rt.read_abi_info(source["dir"])
    info = rt.discover_root_config(env=real_env)
    lc = rt.libcore_identity(info["libdir"])
    cv = rt.compiler_version("g++", env=real_env)
    base = rt.compute_cache_key(info, source, abi, lc, "g++", cv)
    # 同样输入 → 稳定
    again = rt.compute_cache_key(info, source, abi, lc, "g++", cv)
    assert base["cache_key"] == again["cache_key"]
    assert len(base["cache_key"]) == 24
    # 突变任一 key 输入 → key 变化
    lc2 = dict(lc, value="0" * 64, build_id="0" * 64)
    assert rt.compute_cache_key(info, source, abi, lc2, "g++", cv)["cache_key"] != base["cache_key"]
    abi2 = dict(abi, source_sha256="0" * 64)
    assert rt.compute_cache_key(info, source, abi2, lc, "g++", cv)["cache_key"] != base["cache_key"]
    info2 = dict(info, cflags=info["cflags"] + " -DEXTRA")
    assert rt.compute_cache_key(info2, source, abi, lc, "g++", cv)["cache_key"] != base["cache_key"]
    assert rt.compute_cache_key(info, source, abi, lc, "g++", cv + " extra")["cache_key"] != base["cache_key"]
    # 6.42 ROOT → key 完全不同
    info642 = rt.discover_root_config(root_config=root642_config)
    lc642 = rt.libcore_identity(info642["libdir"])
    key642 = rt.compute_cache_key(info642, source, abi, lc642, "g++", cv)
    assert key642["cache_key"] != base["cache_key"]
    assert key642["payload"]["root"]["libdir_real"] == os.path.realpath(info642["libdir"])
    assert key642["payload"]["libcore"]["soname"] == "libCore.so.6.42"


# ---------------------------------------------------------------------------
# CTPWA_ROOTIO_SO（外部/共享产物）
# ---------------------------------------------------------------------------


def test_external_so_accepts_valid_and_no_sidecar(rt, real_desc, root_stub_so, tmp_path):
    # 1) 指向缓存产物（带匹配 sidecar build.json）→ 接受，不编译
    env = _rt.base_env(tmp_path / "cache_ext1", CTPWA_ROOTIO_SO=real_desc["so_path"])
    p = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env)
    assert p.returncode == 0, p.stderr
    desc = json.loads(p.stdout)
    assert desc["so_path"] == real_desc["so_path"]
    assert desc["cache_hit"] is False
    assert desc["compile_seconds"] == 0.0
    assert desc["root_version"] == real_desc["root_version"]
    assert not (tmp_path / "cache_ext1" / real_desc["cache_key"] / "_rootio.so").exists()

    # 2) 无 sidecar 的合法副本：仍通过 ABI/版本/SONAME/RPATH/GLIBC 等运行时校验 → 接受
    copied = tmp_path / "shared" / "_rootio.so"
    copied.parent.mkdir()
    shutil.copy2(real_desc["so_path"], copied)
    env = _rt.base_env(tmp_path / "cache_ext2", CTPWA_ROOTIO_SO=str(copied))
    p = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env)
    assert p.returncode == 0, p.stderr
    desc = json.loads(p.stdout)
    assert os.path.realpath(desc["so_path"]) == os.path.realpath(copied)
    assert desc["cache_hit"] is False and desc["compile_seconds"] == 0.0


def test_external_so_rejects_bad_artifacts(rt, real_desc, root_stub_so, root642_config, tmp_path):
    base_env = _rt.base_env(tmp_path / "cache_ext_bad")

    # 1) 非 ELF 文件 → 拒绝
    junk = tmp_path / "junk.so"
    junk.write_text("not an elf")
    p = _rt.run_runtime_cli(
        ["--ensure", "--format", "json"], env={**base_env, "CTPWA_ROOTIO_SO": str(junk)}
    )
    assert p.returncode == 1
    assert p.stdout == ""
    assert "CTPWA_ROOTIO_SO rejected" in p.stderr

    # 2) sidecar key 不匹配 → 拒绝
    d = tmp_path / "sidecar_mismatch"
    d.mkdir()
    so = d / "_rootio.so"
    shutil.copy2(real_desc["so_path"], so)
    meta = json.loads((Path(real_desc["so_path"]).parent / "build.json").read_text())
    meta["key"] = "deadbeefdeadbeefdeadbeef"
    (d / "build.json").write_text(json.dumps(meta))
    p = _rt.run_runtime_cli(
        ["--ensure", "--format", "json"], env={**base_env, "CTPWA_ROOTIO_SO": str(so)}
    )
    assert p.returncode == 1
    assert p.stdout == ""
    assert "sidecar" in p.stderr and "does not match current cache key" in p.stderr

    # 3) 目标 ROOT 换成 6.42：640 的产物（RPATH/libCore SONAME/ROOT 库不匹配）→ 拒绝，不静默回退
    env642 = _rt.base_env(tmp_path / "cache_ext_642", CTPWA_ROOT_CONFIG=root642_config, CTPWA_ROOTIO_SO=str(root_stub_so))
    p = _rt.run_runtime_cli(["--ensure", "--format", "json"], env=env642)
    assert p.returncode == 1
    assert p.stdout == ""
    assert "CTPWA_ROOTIO_SO rejected" in p.stderr
    assert "does not resolve to target libdir" in p.stderr or "libCore" in p.stderr
    # 外部产物失败后不得生成缓存条目
    assert not list((tmp_path / "cache_ext_642").glob("*/*.so"))


# ---------------------------------------------------------------------------
# --self-check-so
# ---------------------------------------------------------------------------


def test_self_check_cli_success_and_mismatch(rt, real_desc, real_env, root_stub_so, root_config_path):
    so = real_desc["so_path"]
    args = [
        "--self-check-so",
        so,
        "--expect-version",
        real_desc["root_version"],
        "--root-prefix",
        real_desc["root_prefix"],
        "--root-libdir",
        real_desc["root_libdir"],
    ]
    p = _rt.run_runtime_cli(args, env=real_env)
    assert p.returncode == 0, p.stderr
    res = _parse_json_stdout(p)
    assert res["ok"] is True
    # 产物自检必须在最小 C++ helper 中执行（不能回退到宿主 Python ctypes；见 P0）
    assert res["runner"] == "helper", res
    assert res.get("helper_path") and os.path.isfile(res["helper_path"]), res
    assert res["abi_version"] == "rootio-abi/2.0" and res["abi_major"] == 2
    assert res["root_build_version"] == real_desc["root_version"]
    assert res["root_runtime_version"] == real_desc["root_version"]
    assert res["checks"]["minimal_io"]["ok"] is True
    assert "libCore" in res["libcore_path"]

    # 期望版本不匹配 → 非零 + ok false
    bad_args = list(args)
    bad_args[bad_args.index("--expect-version") + 1] = "6.42.02"
    p = _rt.run_runtime_cli(bad_args, env=real_env)
    assert p.returncode == 1
    res = _parse_json_stdout(p)
    assert res["ok"] is False
    assert "root_build_version mismatch" in res["error"]

    # ROOT 版替身（独立于 rootio.cpp）也能通过干净环境自检
    p = _rt.run_runtime_cli(
        [
            "--self-check-so",
            str(root_stub_so),
            "--expect-version",
            real_desc["root_version"],
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            real_desc["root_libdir"],
        ],
        env=real_env,
    )
    assert p.returncode == 0, p.stderr
    assert _parse_json_stdout(p)["ok"] is True


def test_self_check_libcore_path_and_bad_version(rt, real_desc, real_env, root_stub_so, bad_so, root642_config):
    # libCore 来自非目标 libdir → 拒绝
    libdir642 = _rt.run_root_config("--libdir", root_config=root642_config)
    p = _rt.run_runtime_cli(
        [
            "--self-check-so",
            str(root_stub_so),
            "--expect-version",
            real_desc["root_version"],
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            libdir642,
        ],
        env=real_env,
    )
    assert p.returncode == 1
    res = _parse_json_stdout(p)
    assert res["ok"] is False
    assert "not under target root_libdir" in res["error"]

    # 版本不匹配（STUB_BAD_VERSION 在干净环境自检子进程里仍继承）
    env = _rt.base_env(real_env["CTPWA_ROOTIO_CACHE"], STUB_BAD_VERSION="6.40.99")
    p = _rt.run_runtime_cli(
        [
            "--self-check-so",
            str(bad_so),
            "--expect-version",
            "6.40.02",
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            real_desc["root_libdir"],
        ],
        env=env,
    )
    assert p.returncode == 1
    res = _parse_json_stdout(p)
    assert res["ok"] is False
    assert "root_build_version mismatch" in res["error"]


def test_self_check_memoized_per_process(rt, real_desc, real_env):
    """暖缓存自检按进程 memoize：同一 .so/环境组合只 spawn 一次子进程。"""
    # 进程级 memo 会被前序用例（real_ensure 等）预热；本用例要测"首次不命中，
    # 第二次命中"，因此显式清空本进程的缓存以隔离用例顺序。
    rt._SELF_CHECK_MEMO.clear()
    r1 = rt.self_check_so(
        real_desc["so_path"],
        real_desc["root_version"],
        real_desc["root_prefix"],
        real_desc["root_libdir"],
        env=real_env,
    )
    assert r1["ok"] is True
    assert not r1.get("memoized")
    r2 = rt.self_check_so(
        real_desc["so_path"],
        real_desc["root_version"],
        real_desc["root_prefix"],
        real_desc["root_libdir"],
        env=real_env,
    )
    assert r2["ok"] is True
    assert r2.get("memoized") is True


def test_self_check_cleans_dirty_environment(rt, real_desc, real_env):
    """自检子进程必须剥离宿主 LD_LIBRARY_PATH/LD_PRELOAD/ROOT_INCLUDE_PATH 并设 ROOTSYS。"""
    dirty_env = dict(real_env)
    dirty_env["LD_LIBRARY_PATH"] = "/nonexistent/ld_dir"
    dirty_env["LD_PRELOAD"] = "/nonexistent/preload_nope.so"
    dirty_env["ROOT_INCLUDE_PATH"] = "/nonexistent/root_include"
    dirty_env["ROOTSYS"] = "/nonexistent/rootsys"
    p = _rt.run_runtime_cli(
        [
            "--self-check-so",
            real_desc["so_path"],
            "--expect-version",
            real_desc["root_version"],
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            real_desc["root_libdir"],
        ],
        env=dirty_env,
    )
    assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"
    res = _parse_json_stdout(p)
    assert res["ok"] is True
    assert res["root_build_version"] == real_desc["root_version"]


def test_self_check_child_env_uses_target_root_libdir(rt, real_desc, real_env, monkeypatch):
    """自检 helper 的 LD_LIBRARY_PATH 指向只含目标 C++ 运行库的窄目录。

    回归：AlmaLinux 9 系统 libstdc++（GCC 11）缺少 conda ROOT libCore 需要的
    GLIBCXX_3.4.31；若自检子进程清空 LD_LIBRARY_PATH，helper 启动时加载系统
    libstdc++，随后 dlopen 目标 libCore 会失败。但也不能把完整 root_libdir 放入
    LD_LIBRARY_PATH（会掩盖 libCore 路径校验）；应只暴露 libstdc++/libgcc_s 等。
    """
    captured = {}
    orig_run = rt.subprocess.run

    def fake_run(cmd, *args, **kwargs):
        if any(str(x) == "--self-check" for x in cmd):
            env = dict(kwargs.get("env") or {})
            captured["env"] = env
            ld = env.get("LD_LIBRARY_PATH", "")
            captured["ld"] = ld
            if ld:
                captured["ld_is_dir"] = os.path.isdir(ld)
                captured["entries"] = sorted(os.listdir(ld))
            return subprocess.CompletedProcess(cmd, 0, '{"ok": true}\n', "")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(rt.subprocess, "run", fake_run)
    dirty = dict(real_env)
    dirty["LD_LIBRARY_PATH"] = "/nonexistent/host_ld"
    dirty["LD_PRELOAD"] = "/nonexistent/preload.so"
    dirty["ROOT_INCLUDE_PATH"] = "/nonexistent/root_include"
    dirty["LD_AUDIT"] = "/nonexistent/audit.so"
    rt._SELF_CHECK_MEMO.clear()
    rt.self_check_so(
        real_desc["so_path"],
        real_desc["root_version"],
        real_desc["root_prefix"],
        real_desc["root_libdir"],
        env=dirty,
        use_memo=False,
    )
    child_env = captured["env"]
    ld = captured["ld"]
    assert ld and ld != real_desc["root_libdir"], child_env
    assert captured.get("ld_is_dir") is True
    assert "/nonexistent/host_ld" not in ld
    # 窄目录只能有 C++ 运行库，不能把目标 ROOT 的 libCore 等整体塞进来
    assert "libCore.so.6.40" not in captured.get("entries", [])
    for key in ("LD_PRELOAD", "ROOT_INCLUDE_PATH", "LD_AUDIT"):
        assert key not in child_env, (key, child_env)


def test_selfcheck_ld_dir_exposes_target_cxx_runtime(rt, root640_config, tmp_path):
    """窄 LD 目录必须提供目标 ROOT env 的 libstdc++（而非只指向系统旧库）。"""
    libdir = _rt.run_root_config("--libdir", root_config=root640_config)
    assert libdir
    d = tmp_path / "ld"
    d.mkdir()
    n = rt._prepare_selfcheck_ld_dir(libdir, str(d))
    assert n >= 1
    assert os.path.realpath(d / "libstdc++.so.6") == os.path.realpath(
        os.path.join(libdir, "libstdc++.so.6")
    )
    assert not (d / "libCore.so.6.40").exists()


def test_self_check_uses_helper_not_host_python(rt, real_desc, real_env):
    """产物自检必须走 helper 进程（--self-check），不能是宿主 Python ctypes（P0）。

    宿主 Python 的 DT_RPATH 会污染间接依赖解析；若自检仍在宿主 Python 里 dlopen，
    “宿主与目标 ROOT 库栈不同”会被误判为坏缓存。这里锁定 runner 与 helper 路径。
    """
    rt._SELF_CHECK_MEMO.clear()
    res = rt.self_check_so(
        real_desc["so_path"],
        real_desc["root_version"],
        real_desc["root_prefix"],
        real_desc["root_libdir"],
        env=real_env,
    )
    assert res["ok"] is True, res
    assert res["runner"] == "helper", res
    assert os.path.isfile(res["helper_path"])
    # 输出 JSON 仍是 helper 自己产出的（含 minimal_io 回环结果）
    assert res["checks"]["minimal_io"]["ok"] is True
    # 不再 spawn 宿主 Python 的 --self-check-so 子进程：runner 字段与 helper 路径为证
    assert res.get("helper_path") != sys.executable


def test_p0_helper_self_check_survives_mismatched_host_root_stack(rt, root640_config, tmp_path):
    """P0 回归：CTPWA Python（带 OpenSSL 3.5 + DT_RPATH）+ 目标 conda ROOT 6.40（OpenSSL 3.6）。

    旧实现用宿主 Python ctypes 自检：python 可执行文件的旧式 DT_RPATH=$ORIGIN/../lib
    会把间接依赖 libcrypto 抢解析到 CTPWA env 的 3.5，root640 的 libssl 需要
    OPENSSL_3.6.0 → 自检假阴性、默认 helper 根本起不来。修复后自检在最小 C++ helper
    中执行（无 Python RPATH），应能构建/准入成功。
    """
    target_version = _rt.run_root_config("--version", root_config=root640_config)
    assert target_version, "root640 root-config --version failed"
    env = _rt.base_env(tmp_path / "cache", CTPWA_ROOT_CONFIG=root640_config)
    desc = rt.ensure_rootio(env=env)
    assert desc["mode"] == "helper"
    assert desc["root_version"] == target_version
    assert os.path.isfile(desc["so_path"])
    # 直接自检也必须由 helper 完成且通过
    sc = rt.self_check_so(
        desc["so_path"],
        target_version,
        desc["root_prefix"],
        desc["root_libdir"],
        env=env,
        use_memo=False,
    )
    assert sc["ok"] is True, sc
    assert sc["runner"] == "helper"
    assert sc["root_build_version"] == target_version
    assert "not under target root_libdir" not in (sc.get("error") or "")


def test_p0_inprocess_mismatched_stack_reports_probe_not_selfcheck(rt, root640_config, tmp_path):
    """P0 相关：异库栈下 in-process opt-in 应由真实环境探针明确拒绝，而不是坏缓存。

    默认 helper 的产物自检在 helper 中已通过；in-process 路径再跑真实环境探针，
    发现宿主 Python 实际无法加载目标 ROOT 栈（OPENSSL_3.6.0），应给出 probe/helper
    指引，绝不能先报 "freshly built rootio failed clean self-check"。
    """
    # 只有宿主 OpenSSL < 3.6（本机 CTPWA env 为 3.5）才构成“异库栈”；
    # 若宿主已升级到 3.6，in-process 可能合法通过，跳过此负向断言。
    import ssl

    if ssl.OPENSSL_VERSION_INFO[:2] >= (3, 6):
        pytest.skip(
            f"host OpenSSL {ssl.OPENSSL_VERSION} >= 3.6; mismatched-stack scenario not exercised"
        )
    env = _rt.base_env(tmp_path / "cache", CTPWA_ROOT_CONFIG=root640_config)
    artifact = rt.ensure_rootio(env=env)
    assert artifact["mode"] == "helper"
    with pytest.raises(Exception) as ei:
        rt.ensure_rootio(mode="inprocess", parent_pid=os.getpid(), env=env)
    msg = str(ei.value)
    low = msg.lower()
    assert "freshly built rootio failed" not in msg, msg
    assert "clean self-check" not in msg, msg
    assert ("probe" in low or "in-process" in low) and "helper" in low, msg
    assert "OPENSSL_3.6.0" in msg or "libcrypto" in msg, msg


# ---------------------------------------------------------------------------
# --probe-run
# ---------------------------------------------------------------------------


def test_probe_run_cli_success_and_failure(rt, real_desc, real_env, bad_so):
    p = _rt.run_runtime_cli(
        [
            "--probe-run",
            "--so",
            real_desc["so_path"],
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            real_desc["root_libdir"],
            "--expect-version",
            real_desc["root_version"],
        ],
        env=_rt.base_env(),
    )
    assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"
    res = _parse_json_stdout(p)
    assert res["ok"] is True and res["mode"] == "probe"
    assert res["libcore_path"].startswith(real_desc["root_libdir"])

    # 版本不匹配 → rc 1 + ok false（libCore 指到目标路径，确保失败原因就是版本）
    bad_env = _rt.base_env(
        STUB_BAD_VERSION="6.40.99",
        STUB_BAD_LIBCORE=str(Path(real_desc["root_libdir"]) / "libCore.so"),
    )
    p = _rt.run_runtime_cli(
        [
            "--probe-run",
            "--so",
            str(bad_so),
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            real_desc["root_libdir"],
            "--expect-version",
            "6.40.02",
        ],
        env=bad_env,
    )
    assert p.returncode == 1
    res = _parse_json_stdout(p)
    assert res["ok"] is False
    assert "root_build_version mismatch" in res["error"]


def test_probe_run_negative_signal(rt, real_desc, bad_so):
    """--probe-run 子进程内 rootio_check abort()（模拟 ROOT Fatal）：返回负信号、无 JSON 输出。"""
    p = _rt.run_runtime_cli(
        [
            "--probe-run",
            "--so",
            str(bad_so),
            "--root-prefix",
            real_desc["root_prefix"],
            "--root-libdir",
            real_desc["root_libdir"],
            "--expect-version",
            "6.40.02",
        ],
        env=_rt.base_env(
            STUB_BAD_MODE="abort",
            STUB_BAD_LIBCORE=str(Path(real_desc["root_libdir"]) / "libCore.so"),
        ),
    )
    assert p.returncode == -6, f"rc={p.returncode} stdout={p.stdout} stderr={p.stderr}"
    assert "simulating ROOT Fatal abort" in p.stderr
    assert p.stdout.strip() == ""


# ---------------------------------------------------------------------------
# inprocess 真实环境探针（--enable --mode inprocess / --probe-only）
# ---------------------------------------------------------------------------


def test_probe_only_and_ensure_inprocess_success(rt, real_desc, real_env):
    parent = _start_parent(PARENT_SSL)
    try:
        # --probe-only：只输出探针 JSON，不输出 descriptor
        p = _rt.run_runtime_cli(
            ["--ensure", "--mode", "inprocess", "--parent-pid", str(parent.pid), "--probe-only"],
            env=real_env,
        )
        assert p.returncode == 0, f"stdout={p.stdout}\nstderr={p.stderr}"
        probe = json.loads(p.stdout.strip().splitlines()[-1])
        assert probe["ok"] is True
        assert probe["stage"] == "probe" and probe["returncode"] == 0
        assert probe["parent_pid"] == parent.pid
        assert "cache_hit" not in probe and "helper_path" not in probe
        preloaded_base = [os.path.basename(x) for x in probe["preloaded"]]
        assert any(b.startswith("libcrypto") for b in preloaded_base), preloaded_base
        assert any(b.startswith("libssl") for b in preloaded_base), preloaded_base
        assert any(b.startswith("libstdc++") for b in preloaded_base), preloaded_base
        assert any(b.startswith("libgcc_s") for b in preloaded_base), preloaded_base

        # --ensure --mode inprocess：探针通过后输出 descriptor（TSV）
        p = _rt.run_runtime_cli(
            ["--ensure", "--mode", "inprocess", "--parent-pid", str(parent.pid), "--format", "tsv"],
            env=real_env,
        )
        assert p.returncode == 0, p.stderr
        tsv = _rt.parse_tsv(p.stdout)
        assert tsv["mode"] == "inprocess"
        assert tsv["so_path"] == real_desc["so_path"]
        assert tsv["root_version"] == real_desc["root_version"]
        assert tsv["cache_hit"] == "true"
        assert len(_tsv_lines(p.stdout)) == len(rt.DESCRIPTOR_FIELDS)
        assert parent.poll() is None  # 父进程从未被 dlopen 风险波及

        # Python API：ensure_rootio(mode="inprocess", parent_pid=...) 与 CLI 同逻辑
        desc_ip = rt.ensure_rootio(mode="inprocess", parent_pid=parent.pid, env=real_env)
        assert desc_ip["mode"] == "inprocess"
        assert desc_ip["so_path"] == real_desc["so_path"]
        assert parent.poll() is None
    finally:
        _stop(parent)


def test_inprocess_probe_memoized_per_process(rt, real_desc, real_env):
    # 同上：前序 ensure(inprocess) / probe 用例可能已写入进程级 memo；清空后
    # 才能稳定断言 r1 非 memoized、r2 memoized（不依赖测试执行顺序）。
    rt._PROBE_MEMO.clear()
    parent = _start_parent(PARENT_SSL)
    try:
        info = rt.discover_root_config(env=real_env)
        r1 = rt.run_inprocess_probe(real_desc["so_path"], info, parent.pid, real_desc["root_version"], env=real_env)
        assert r1["ok"] is True, r1
        assert not r1.get("memoized")
        r2 = rt.run_inprocess_probe(real_desc["so_path"], info, parent.pid, real_desc["root_version"], env=real_env)
        assert r2["ok"] is True
        assert r2.get("memoized") is True
    finally:
        _stop(parent)


def test_probe_failure_fake_libcrypto(rt, real_desc, real_env, tmp_path):
    """父进程映射了与目标 ROOT 冲突的 libcrypto：探针必须失败，主进程存活且不输出 descriptor。"""
    fake_crypto = _make_fake_libcrypto(tmp_path)
    code = (
        "import ctypes, time\n"
        f"ctypes.CDLL({str(fake_crypto)!r})\n"
        "print('ready', flush=True)\n"
        "time.sleep(120)\n"
    )
    parent = _start_parent(code)
    try:
        env = _rt.base_env(real_env["CTPWA_ROOTIO_CACHE"])
        # --ensure --mode inprocess：失败 → 非零 + 无 descriptor
        p = _rt.run_runtime_cli(
            ["--ensure", "--mode", "inprocess", "--parent-pid", str(parent.pid), "--format", "tsv"],
            env=env,
        )
        assert p.returncode == 1
        assert p.stdout == ""
        assert "inprocess probe failed" in p.stderr
        assert "refusing inprocess" in p.stderr

        # --probe-only：输出 probe JSON（ok=false、非零 returncode、stage=probe），退出 1
        p = _rt.run_runtime_cli(
            ["--ensure", "--mode", "inprocess", "--parent-pid", str(parent.pid), "--probe-only"],
            env=env,
        )
        assert p.returncode == 1
        probe = json.loads(p.stdout.strip().splitlines()[-1])
        assert probe["ok"] is False
        assert probe["stage"] == "probe"
        assert probe["returncode"] not in (0, None)
        assert "probe exited with returncode" in probe["error"]
        assert any(os.path.basename(x).startswith("libcrypto") for x in probe["preloaded"])
        assert parent.poll() is None  # 探针子进程失败没有杀掉父进程
    finally:
        _stop(parent)


def test_probe_failure_foreign_libcore_preflight(rt, real_desc, real_env, root642_config):
    """父进程已加载异目录 libCore：preflight 直接拒绝（不运行探针、不输出 descriptor）。"""
    lc642 = Path(_rt.run_root_config("--libdir", root_config=root642_config)) / "libCore.so.6.42"
    if not lc642.is_file():
        pytest.skip("root642 libCore.so.6.42 not found")
    code = (
        "import ctypes, time\n"
        f"ctypes.CDLL({str(lc642)!r})\n"
        "print('ready', flush=True)\n"
        "time.sleep(120)\n"
    )
    parent = _start_parent(code)
    try:
        env = _rt.base_env(real_env["CTPWA_ROOTIO_CACHE"])
        p = _rt.run_runtime_cli(
            ["--ensure", "--mode", "inprocess", "--parent-pid", str(parent.pid), "--probe-only"],
            env=env,
        )
        assert p.returncode == 1
        probe = json.loads(p.stdout.strip().splitlines()[-1])
        assert probe["ok"] is False
        assert probe["stage"] == "preflight"
        assert "non-target directory" in probe["error"]
        assert os.path.realpath(str(lc642)) in probe["error"]
        assert probe["returncode"] is None  # 未进入探针子进程
        assert probe["probe_stdout_tail"] == ""
        assert any(
            os.path.realpath(str(lc642)) == os.path.realpath(p)
            for p in probe.get("foreign_libcores", [])
        ) or os.path.realpath(str(lc642)) in probe["error"]

        p = _rt.run_runtime_cli(
            ["--ensure", "--mode", "inprocess", "--parent-pid", str(parent.pid), "--format", "tsv"],
            env=env,
        )
        assert p.returncode == 1 and p.stdout == ""
        assert "refusing inprocess" in p.stderr
        assert parent.poll() is None
    finally:
        _stop(parent)


def test_probe_run_inprocess_negative_signal_error(rt, real_desc, real_env, bad_so):
    """直接调用探针：子进程 abort（-6/SIGABRT）时探针结果 ok=false 且错误含信号名。"""
    info = rt.discover_root_config(env=real_env)
    res = rt.run_inprocess_probe(
        str(bad_so),
        info,
        os.getpid(),
        real_desc["root_version"],
        env=_rt.base_env(
            STUB_BAD_MODE="abort",
            STUB_BAD_LIBCORE=str(Path(real_desc["root_libdir"]) / "libCore.so"),
        ),
        use_memo=False,
    )
    assert res["ok"] is False
    assert res["stage"] == "probe"
    assert res["returncode"] == -6
    err = res["error"]
    assert "returncode -6" in err
    assert "SIGABRT" in err


def test_probe_unreadable_parent_pid(rt, real_desc, real_env):
    """无法读取父进程 maps（不存在的 pid）→ 明确报错，禁止 inprocess。"""
    info = rt.discover_root_config(env=real_env)
    res = rt.run_inprocess_probe(real_desc["so_path"], info, 99999999, real_desc["root_version"], env=real_env, use_memo=False)
    assert res["ok"] is False
    assert res["stage"] == "read_maps"
    assert "cannot read parent process maps" in res["error"]
    p = _rt.run_runtime_cli(
        ["--ensure", "--mode", "inprocess", "--parent-pid", "99999999", "--format", "tsv"],
        env=real_env,
    )
    assert p.returncode == 1 and p.stdout == ""
    assert "cannot read parent process maps" in p.stderr


# ---------------------------------------------------------------------------
# 错误路径 / CLI 契约
# ---------------------------------------------------------------------------


def test_unwritable_cache_clear_error(rt, root_config_path, tmp_path):
    p = _rt.run_runtime_cli(["--ensure", "--format", "tsv"], env=_rt.base_env("/dev/null/rootio_cache"))
    assert p.returncode == 1
    assert p.stdout == ""
    assert "cannot create cache directory" in p.stderr
    assert "CTPWA_ROOTIO_CACHE" in p.stderr


def test_cli_usage_errors(rt, tmp_path):
    env = _rt.base_env(tmp_path / "c")
    p = _rt.run_runtime_cli([], env=env)
    assert p.returncode == 2
    p = _rt.run_runtime_cli(["--ensure", "--print-plan"], env=env)
    assert p.returncode == 2
    p = _rt.run_runtime_cli(["--probe-only"], env=env)
    assert p.returncode == 2
    p = _rt.run_runtime_cli(["--ensure", "--probe-only"], env=env)
    assert p.returncode == 2
    p = _rt.run_runtime_cli(["--ensure", "--mode", "bogus"], env=env)
    assert p.returncode == 2
    p = _rt.run_runtime_cli(["--self-check-so", "/tmp/x.so"], env=env)
    assert p.returncode == 2
    assert "--expect-version" in p.stderr
    p = _rt.run_runtime_cli(["--probe-run"], env=env)
    assert p.returncode == 2
    assert "--so" in p.stderr
    p = _rt.run_runtime_cli(["--version"], env=env)
    assert p.returncode == 0
    assert "ctpwa-rootio-runtime" in p.stdout


def test_env_mode_default_and_override(rt, real_desc, real_env):
    # CTPWA_ROOTIO_MODE=auto → helper
    env = _rt.base_env(real_env["CTPWA_ROOTIO_CACHE"], CTPWA_ROOTIO_MODE="auto")
    p = _rt.run_runtime_cli(["--ensure", "--format", "tsv"], env=env)
    assert p.returncode == 0, p.stderr
    assert _rt.parse_tsv(p.stdout)["mode"] == "helper"
    # 非法 CTPWA_ROOTIO_MODE → 报错
    env = _rt.base_env(real_env["CTPWA_ROOTIO_CACHE"], CTPWA_ROOTIO_MODE="bogus")
    p = _rt.run_runtime_cli(["--ensure", "--format", "tsv"], env=env)
    assert p.returncode == 1
    assert "unsupported rootio mode" in p.stderr


# ---------------------------------------------------------------------------
# 顶层 launcher / 入口约束
# ---------------------------------------------------------------------------


def test_launcher_and_runtime_never_import_ctpwa(rt):
    launcher = _rt.LAUNCHER_PATH.read_text()
    runtime_src = _rt.RUNTIME_PATH.read_text()
    import re

    for name, text in (("launcher", launcher), ("runtime", runtime_src)):
        assert not re.search(r"^\s*(?:import|from)\s+ctpwa\b", text, flags=re.M), f"{name} imports ctpwa"
        assert not re.search(r"^\s*from\s+\.", text, flags=re.M), f"{name} uses relative import"

    # 新进程：import ctpwa_rootio_runtime + load_runtime 后 sys.modules 里不得出现 ctpwa
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(_rt.REPO_ROOT)!r})\n"
        "import ctpwa_rootio_runtime\n"
        "mod = ctpwa_rootio_runtime.load_runtime()\n"
        "assert mod.__file__.endswith('ctpwa/rootio_runtime.py'), mod.__file__\n"
        "print('ctpwa' in sys.modules)\n"
        "print(mod._version_string())\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines[0] == "False", f"ctpwa imported! output={p.stdout}"
    assert lines[1].startswith("ctpwa-rootio-runtime ")

    # 作为脚本直接执行
    p = _rt.run_runtime_cli(["--version"], script=_rt.LAUNCHER_PATH)
    assert p.returncode == 0, p.stderr
    assert "ctpwa-rootio-runtime" in p.stdout

    # console-script 入口：main(argv) 可被外部调用
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(_rt.REPO_ROOT)!r})\n"
        "import ctpwa_rootio_runtime as m\n"
        "rc = m.main(['--version'])\n"
        "print('RC', rc)\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert "RC 0" in p.stdout

    # launcher 转发 --print-plan --format tsv（root_prefix/root_libdir 供 builder 用）
    p = _rt.run_runtime_cli(
        ["--print-plan", "--format", "tsv"], env=_rt.base_env(), script=_rt.LAUNCHER_PATH
    )
    assert p.returncode == 0, p.stderr
    tsv = _rt.parse_tsv(p.stdout)
    assert tsv["root_prefix"] and tsv["root_libdir"] and tsv["root_version"]


# ---------------------------------------------------------------------------
# helper 按需编译到缓存 / 日志清理
# ---------------------------------------------------------------------------


def test_helper_compile_into_cache_when_missing(rt, helper_bin, stub_so, tmp_path, root_config_path):
    """找不到预置 helper 时按需编译到 <cache>/helper/（不写 /tmp），且二次复用不重编。"""
    fakepkg = tmp_path / "fakepkg"
    (fakepkg / "ctpwa" / "rootio_src").mkdir(parents=True)
    fake_rt_path = fakepkg / "ctpwa" / "rootio_runtime.py"
    shutil.copy2(_rt.RUNTIME_PATH, fake_rt_path)
    shutil.copy2(_rt.ROOTIO_CPP, fakepkg / "ctpwa" / "rootio_src" / "rootio.cpp")
    shutil.copy2(_rt.ROOTIO_ABI_H, fakepkg / "ctpwa" / "rootio_src" / "rootio_abi.h")
    fake_rt = _rt.load_runtime("fake_rt_helper_compile", path=fake_rt_path)

    cache_dir = tmp_path / "cache_helper_compile"
    # PATH 用最小集合（避免 which 命中系统已安装的 ctpwa-rootio-helper）；C++ 编译器仍可用
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/tmp"),
        "CTPWA_ROOTIO_CACHE": str(cache_dir),
        "CTPWA_ROOTIO_REPO_ROOT": str(_rt.REPO_ROOT),
    }
    # compile_if_missing=False：尚不存在 → None（且不触发编译）
    assert fake_rt.find_helper_binary(compile_if_missing=False, cache_dir=cache_dir, env=env) is None
    assert not (cache_dir / "helper" / "ctpwa-rootio-helper").exists()

    path1 = fake_rt.find_helper_binary(cache_dir=cache_dir, env=env)
    assert path1 == str(cache_dir / "helper" / "ctpwa-rootio-helper")
    assert os.path.isfile(path1) and os.access(path1, os.X_OK)
    meta = json.loads((cache_dir / "helper" / "build.json").read_text())
    assert meta["signature"]["helper_main_sha256"]
    assert meta["signature"]["protocol_header_sha256"]
    assert meta["signature"]["abi_header_sha256"]
    mtime1 = os.path.getmtime(path1)
    # 二次调用命中缓存，不重编
    time.sleep(0.05)
    path2 = fake_rt.find_helper_binary(cache_dir=cache_dir, env=env)
    assert path2 == path1
    assert os.path.getmtime(path1) == mtime1
    # 能真正运行
    p = subprocess.run([path1, "--version"], capture_output=True, text=True, timeout=30, env=env)
    assert p.returncode == 0 and "ctpwa-rootio-helper" in p.stdout
    # 独立 helper_bin 与缓存编译产物行为一致（同一份源码）
    assert Path(helper_bin).is_file()


def test_find_helper_binary_explicit_env(rt, helper_bin, tmp_path):
    env = _rt.base_env(tmp_path / "c", CTPWA_ROOTIO_HELPER=str(helper_bin))
    assert rt.find_helper_binary(env=env) == str(helper_bin)
    env = _rt.base_env(tmp_path / "c", CTPWA_ROOTIO_HELPER=str(tmp_path / "nope"))
    with pytest.raises(rt.RootIOError) as exc:
        rt.find_helper_binary(env=env)
    assert "CTPWA_ROOTIO_HELPER" in str(exc.value)


def test_prune_helper_logs_unit(rt, tmp_path):
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    now = time.time()
    files = []
    for i in range(40):
        f = log_dir / f"helper-100-{i:04d}.log"
        f.write_text(f"log {i}\n")
        os.utime(f, (now - 30 * 86400 if i < 10 else now - i, now - 30 * 86400 if i < 10 else now - i))
        files.append(f)
    keep_other = log_dir / "other.txt"
    keep_other.write_text("keep")
    rt._prune_logs(str(log_dir), keep=5, max_age_days=7.0)
    remaining = sorted(p.name for p in log_dir.glob("helper-*.log"))
    assert len(remaining) <= 5
    assert keep_other.exists()
    # 全部过期文件都被清理；保留的是最新 mtime 的
    assert not any(p.name == "helper-100-0000.log" for p in log_dir.glob("helper-*.log"))
