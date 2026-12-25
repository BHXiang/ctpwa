#!/usr/bin/env python3
"""ctpwa/rootio_runtime.py — CTPWA rootio v2 构建/缓存/准入/探针/helper 启动运行时。

本模块**自包含、只用 Python 标准库**，不 import ``ctpwa`` 包、不使用相对导入，
可以三种方式使用：
  * 直接作为脚本执行：``python3 <repo>/ctpwa/rootio_runtime.py --ensure --format tsv``；
  * 被顶层 console script ``ctpwa_rootio_runtime`` 按文件路径加载并调用 ``main``；
  * 被 C++ builder / 测试用 ``importlib.util.spec_from_file_location`` 加载，调用
    ``ensure_rootio`` / ``launch_helper`` / ``find_helper_binary`` 等函数。

设计依据：doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3 / §5 / §7（7.1、7.2、7.4、7.6）、
CONTRACT.md §4.1 / §7、以及 tmp/rootio_autobuild/auto_rootio.py 原型。

CLI 子命令（flag 风格；全局选项可前后混用）：
  --ensure [--format json|tsv] [--mode helper|inprocess] [--parent-pid PID]
           [--root-config PATH] [--cache-dir DIR] [--force] [--probe-only]
  --print-plan [--format json|tsv] [--root-config PATH] [--cache-dir DIR] [--mode ...]
  --probe-run --so <so> --root-prefix P --root-libdir L [--expect-version V]
  --self-check-so <so> --expect-version V [--root-prefix P] [--root-libdir L]
  --version

环境变量：
  CTPWA_ROOT_CONFIG          显式 root-config（严格模式：无效直接报错，不回退）
  CTPWA_ROOTIO_CACHE         缓存根目录（默认 ~/.cache/ctpwa/rootio；不可写时明确报错）
  CTPWA_ROOTIO_COMPILER      编译器（默认 g++）
  CTPWA_ROOTIO_SO            外部 rootio.so（必须通过 §7.6 准入校验；失败直接拒绝）
  CTPWA_ROOTIO_HELPER        helper 可执行文件路径（严格：无效直接报错）
  CTPWA_ROOTIO_MODE          默认 mode（helper|inprocess|auto→helper；CLI --mode 优先）
  CTPWA_ROOTIO_MAX_FRAME_BYTES / CTPWA_ROOTIO_IO_TIMEOUT  透传给 helper
  CTPWA_ROOTIO_BUILD_TIMEOUT 编译/构建超时秒（默认 300）
  CTPWA_ROOTIO_SELF_CHECK_TIMEOUT / CTPWA_ROOTIO_PROBE_TIMEOUT（默认 120）
  CTPWA_ROOTIO_DISABLE_BINUTILS=1  强制纯 Python ELF 解析（测试 readelf 缺失路径）

注意（本沙箱）：$HOME/.cache 可能只读；本地测试/手工运行请把 CTPWA_ROOTIO_CACHE 指到
可写目录（如 <repo>/build/rootio_cache）。默认缓存路径保持规范值不变。
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import fcntl
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 常量 / 路径
# ---------------------------------------------------------------------------

RUNTIME_VERSION = "2.0.0"
EXPECTED_ABI_VERSION = "rootio-abi/2.0"
EXPECTED_ABI_MAJOR = 2
PROTOCOL_VERSION = 1

DEFAULT_LIBS = ("Core", "RIO", "Tree", "Hist", "Matrix", "Physics", "MathCore")
DEFAULT_COMPILER = "g++"
DEFAULT_CACHE_SUBDIR = Path("ctpwa") / "rootio"

DESCRIPTOR_FIELDS = (
    "so_path",
    "root_prefix",
    "root_libdir",
    "root_version",
    "abi_version",
    "abi_major",
    "protocol_version",
    "cache_key",
    "cache_hit",
    "compile_seconds",
    "helper_path",
    "helper_log_dir",
    "mode",
)

# rootio_abi.h 解析失败时的兜底导出符号清单（正常从 rootio_abi.h 动态提取）。
DEFAULT_ABI_SYMBOLS = (
    "rootio_abi_major",
    "rootio_abi_version",
    "rootio_check",
    "rootio_reader_close",
    "rootio_reader_entries",
    "rootio_reader_open",
    "rootio_reader_read_double",
    "rootio_reader_read_tlv_block",
    "rootio_result_close",
    "rootio_result_open",
    "rootio_result_write_axis_labels",
    "rootio_result_write_hist1",
    "rootio_result_write_hist2",
    "rootio_result_write_integrals",
    "rootio_result_write_legends",
    "rootio_result_write_matrix",
    "rootio_result_write_saved_weight",
    "rootio_root_build_version",
    "rootio_runtime_libcore_path",
    "rootio_runtime_root_version",
    "rootio_tgen_create",
    "rootio_tgen_destroy",
    "rootio_tgen_diagnostics",
    "rootio_tgen_generate",
    "rootio_tgen_set_seed",
    "rootio_tgen_weight_max",
)

_HERE = Path(__file__).resolve().parent  # .../ctpwa
_PKG_DIR = _HERE
_REPO_ROOT = _HERE.parent
_SELF_PATH = Path(__file__).resolve()


class RootIOError(RuntimeError):
    """rootio 运行时的统一错误类型（CLI 捕获后打印 ERROR 并返回 1）。"""


class AdmissionError(RootIOError):
    """rootio 产物准入校验失败（§7.6）。"""


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _log(msg: str) -> None:
    """诊断输出只写 stderr；stdout 仅用于可解析的 descriptor/JSON。"""
    sys.stderr.write(f"[ctpwa-rootio-runtime] {msg}\n")
    sys.stderr.flush()


def _env_float(env: dict, key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_capture(cmd, *, env=None, timeout=120.0):
    """运行命令并捕获输出；命令缺失/超时返回 None（调用方决定错误文案）。"""
    try:
        return subprocess.run(
            [str(c) for c in cmd],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _read_log_tail(path, max_bytes: int = 8192) -> str:
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return data.decode("utf-8", errors="replace").strip()


def _runtime_version() -> str:
    """包版本（不 import ctpwa；用 importlib.metadata）；未安装时回退常量。"""
    try:
        import importlib.metadata as _md

        return _md.version("ctpwa")
    except Exception:
        return RUNTIME_VERSION


def _version_string() -> str:
    return (
        f"ctpwa-rootio-runtime {_runtime_version()} "
        f"({EXPECTED_ABI_VERSION}, protocol {PROTOCOL_VERSION})"
    )


# ---------------------------------------------------------------------------
# rootio 源码 / ABI 版本
# ---------------------------------------------------------------------------


def rootio_source_paths() -> dict:
    """定位包内 rootio 源码（ctpwa/rootio_src/rootio.cpp + rootio_abi.h）。"""
    src_dir = _PKG_DIR / "rootio_src"
    cpp = src_dir / "rootio.cpp"
    header = src_dir / "rootio_abi.h"
    missing = [str(p) for p in (cpp, header) if not p.is_file()]
    if missing:
        raise RootIOError(
            "rootio source files not found: "
            + ", ".join(missing)
            + " (expected ctpwa/rootio_src/rootio.cpp and rootio_abi.h; "
            "the wheel/sdist must package rootio_src/)"
        )
    return {
        "dir": str(src_dir.resolve()),
        "cpp": str(cpp.resolve()),
        "header": str(header.resolve()),
    }


def read_abi_info(source_dir=None, *, allow_fallback: bool = False) -> dict:
    """从 rootio_abi.h / rootio.cpp 读取 ABI 版本并交叉校验。"""
    src_dir = Path(source_dir) if source_dir else (_PKG_DIR / "rootio_src")
    header = src_dir / "rootio_abi.h"
    cpp = src_dir / "rootio.cpp"
    info = {
        "dir": str(src_dir),
        "abi_version": None,
        "abi_major": None,
        "protocol_version": PROTOCOL_VERSION,
        "header": str(header),
        "source": str(cpp),
        "header_sha256": None,
        "source_sha256": None,
        "source_abi_literals": [],
    }
    if header.is_file():
        raw = header.read_bytes()
        info["header_sha256"] = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8", errors="replace")
        m = re.search(r'#define\s+ROOTIO_ABI_VERSION\s+"([^"]+)"', text)
        if m:
            info["abi_version"] = m.group(1)
        m = re.search(r"#define\s+ROOTIO_ABI_MAJOR\s+(\d+)", text)
        if m:
            info["abi_major"] = int(m.group(1))
        m = re.search(r"#define\s+ROOTIO_PROTOCOL_VERSION\s+(\d+)", text)
        if m:
            info["protocol_version"] = int(m.group(1))
    if cpp.is_file():
        raw = cpp.read_bytes()
        info["source_sha256"] = hashlib.sha256(raw).hexdigest()
        literals = sorted({m.decode() for m in re.findall(rb"rootio-abi/[0-9]+\.[0-9]+", raw)})
        info["source_abi_literals"] = literals
        if literals and info["abi_version"]:
            if literals != [info["abi_version"]]:
                raise RootIOError(
                    f"rootio ABI version mismatch: {header} declares "
                    f"'{info['abi_version']}' but {cpp} mentions {literals}"
                )
        elif literals and not info["abi_version"]:
            info["abi_version"] = literals[0]
    if info["abi_version"] is None or info["abi_major"] is None:
        if allow_fallback:
            info["abi_version"] = info["abi_version"] or EXPECTED_ABI_VERSION
            if info["abi_major"] is None:
                info["abi_major"] = EXPECTED_ABI_MAJOR
        else:
            raise RootIOError(
                f"cannot determine rootio ABI version from source: missing {header} "
                "(expected ROOTIO_ABI_VERSION / ROOTIO_ABI_MAJOR defines)"
            )
    m = re.match(r"rootio-abi/(\d+)\.", str(info["abi_version"]))
    if m and int(m.group(1)) != int(info["abi_major"]):
        raise RootIOError(
            f"inconsistent rootio ABI: version '{info['abi_version']}' "
            f"vs major {info['abi_major']}"
        )
    return info


def abi_required_symbols(abi_dir=None) -> list:
    """从 rootio_abi.h 提取全部导出函数名（准入校验要求 .so 全部导出）。"""
    h = Path(abi_dir or (_PKG_DIR / "rootio_src")) / "rootio_abi.h"
    try:
        text = h.read_text(errors="replace")
    except OSError:
        return list(DEFAULT_ABI_SYMBOLS)
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    syms = sorted(set(re.findall(r"\b(rootio_[a-z0-9_]+)\s*\(", text)))
    return syms or list(DEFAULT_ABI_SYMBOLS)


# ---------------------------------------------------------------------------
# ROOT discovery（严格显式；不静默回退到其他 ROOT）
# ---------------------------------------------------------------------------


def _root_config_query(rc_path: str, flag: str, env: dict, timeout: float = 30.0) -> str:
    p = _run_capture([rc_path, flag], env=env, timeout=timeout)
    if p is None:
        raise RootIOError(f"`{rc_path} {flag}` could not be executed (timeout or OSError)")
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip()[-500:]
        raise RootIOError(f"`{rc_path} {flag}` failed (rc={p.returncode}): {tail}")
    return (p.stdout or "").strip()


def _probe_root_config(label: str, rc_path: str, env: dict) -> dict:
    if not (os.path.isfile(rc_path) and os.access(rc_path, os.X_OK)):
        raise RootIOError(f"root-config not found or not executable: {rc_path}")
    version = _root_config_query(rc_path, "--version", env)
    prefix = _root_config_query(rc_path, "--prefix", env)
    incdir = _root_config_query(rc_path, "--incdir", env)
    libdir = _root_config_query(rc_path, "--libdir", env)
    cflags = _root_config_query(rc_path, "--cflags", env)
    if not version:
        raise RootIOError(f"`{rc_path} --version` returned empty output")
    prefix_abs = os.path.abspath(prefix)
    incdir_abs = os.path.abspath(incdir)
    libdir_abs = os.path.abspath(libdir)
    if not os.path.isfile(os.path.join(incdir_abs, "TFile.h")):
        raise RootIOError(
            f"TFile.h missing under incdir={incdir_abs} "
            "(ROOT development headers are not installed)"
        )
    rv_candidates = (
        "RVersion.h",
        "ROOT/RVersion.hxx",
        "root/RVersion.h",
        "root/ROOT/RVersion.hxx",
    )
    if not any(os.path.isfile(os.path.join(incdir_abs, r)) for r in rv_candidates):
        raise RootIOError(f"RVersion.h/RVersion.hxx missing under incdir={incdir_abs}")
    if not os.path.isdir(libdir_abs):
        raise RootIOError(f"libdir does not exist: {libdir_abs}")
    libcore_link = os.path.join(libdir_abs, "libCore.so")
    if not os.path.isfile(libcore_link):
        if list(Path(libdir_abs).glob("libCore.so*")):
            raise RootIOError(
                f"libCore.so linker symlink missing under libdir={libdir_abs} "
                "(runtime-only ROOT install; cannot link rootio without the development symlink)"
            )
        raise RootIOError(f"no libCore.so* found under libdir={libdir_abs}")
    try:
        cflags_tokens = shlex.split(cflags)
    except ValueError as exc:
        raise RootIOError(f"cannot parse `root-config --cflags` output {cflags!r}: {exc}") from exc
    return {
        "source": label,
        "root_config": rc_path,
        "root_config_real": os.path.realpath(rc_path),
        "version": version,
        "prefix": prefix_abs,
        "prefix_real": os.path.realpath(prefix_abs),
        "incdir": incdir_abs,
        "incdir_real": os.path.realpath(incdir_abs),
        "libdir": libdir_abs,
        "libdir_real": os.path.realpath(libdir_abs),
        "cflags": cflags,
        "cflags_tokens": cflags_tokens,
    }


def discover_root_config(root_config=None, env=None) -> dict:
    """按优先级查找并校验 root-config。

    显式指定（参数或 CTPWA_ROOT_CONFIG）为严格模式：无效立即报错，绝不回退。
    其余顺序：$ROOTSYS/bin/root-config -> $CONDA_PREFIX/bin/root-config ->
    <sys.prefix>/bin/root-config -> PATH 上的 root-config。
    """
    env = dict(os.environ if env is None else env)
    explicit = root_config or env.get("CTPWA_ROOT_CONFIG") or ""
    candidates = []  # (label, path, strict)
    if explicit:
        candidates.append(("explicit:CTPWA_ROOT_CONFIG", explicit, True))
    rootsys = env.get("ROOTSYS") or ""
    if rootsys:
        candidates.append(("env:ROOTSYS", os.path.join(rootsys, "bin", "root-config"), False))
    conda = env.get("CONDA_PREFIX") or ""
    if conda:
        candidates.append(("env:CONDA_PREFIX", os.path.join(conda, "bin", "root-config"), False))
    candidates.append(("sys.prefix", str(Path(sys.prefix) / "bin" / "root-config"), False))
    which = shutil.which("root-config", path=env.get("PATH", ""))
    if which:
        candidates.append(("PATH", which, False))

    errors = []
    seen = set()
    for label, rc_path, strict in candidates:
        abspath = os.path.abspath(os.path.expanduser(str(rc_path)))
        if abspath in seen:
            continue
        seen.add(abspath)
        try:
            return _probe_root_config(label, abspath, env)
        except RootIOError as exc:
            if strict:
                raise RootIOError(
                    f"explicit root-config invalid ({label}={abspath}): {exc}"
                ) from exc
            errors.append(f"[{label}] {abspath}: {exc}")
    raise RootIOError(
        "no usable root-config found (CTPWA_ROOT_CONFIG/--root-config are strict; "
        "then tried ROOTSYS, CONDA_PREFIX, sys.prefix, PATH). Tried:\n  "
        + "\n  ".join(errors)
    )


# ---------------------------------------------------------------------------
# 纯 Python ELF 解析（build-id / DT_NEEDED / RPATH / 版本需求 / 导出符号）
# ---------------------------------------------------------------------------

SHT_STRTAB = 3
SHT_DYNAMIC = 6
SHT_NOTE = 7
SHT_DYNSYM = 11
SHT_NOBITS = 8
SHT_GNU_VERDEF = 0x6FFFFFFD
SHT_GNU_VERNEED = 0x6FFFFFFE
PT_LOAD = 1
PT_DYNAMIC = 2
PT_NOTE = 4
DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_STRSZ = 10
DT_SONAME = 14
DT_RPATH = 15
DT_RUNPATH = 29
NT_GNU_BUILD_ID = 3


class ElfError(Exception):
    pass


def _elf_cstr(buf: bytes, off: int) -> str:
    if off < 0 or off >= len(buf):
        return ""
    end = buf.find(b"\x00", off)
    if end < 0:
        end = len(buf)
    return buf[off:end].decode("utf-8", "replace")


class _ElfFile:
    """最小 ELF64 little-endian 只读解析器（只读所需 section，不整文件读入）。"""

    def __init__(self, path):
        self.path = str(path)
        self._fh = open(self.path, "rb")
        try:
            self._parse()
        except Exception:
            self._fh.close()
            raise

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- 基础读取 --
    def _read_at(self, off: int, n: int) -> bytes:
        if off < 0 or n < 0:
            raise ElfError(f"bad offset/length {off}:{n}")
        self._fh.seek(off)
        data = self._fh.read(n)
        if len(data) != n:
            raise ElfError(f"short read at {off}+{n} (got {len(data)}) in {self.path}")
        return data

    def _vaddr_to_off(self, addr: int):
        for sec in self.sections:
            if sec["type"] == SHT_NOBITS:
                continue
            if sec["addr"] and sec["addr"] <= addr < sec["addr"] + sec["size"]:
                return sec["offset"] + (addr - sec["addr"])
        for ph in self.phdrs:
            if ph["type"] == PT_LOAD and ph["vaddr"] <= addr < ph["vaddr"] + ph["filesz"]:
                return ph["offset"] + (addr - ph["vaddr"])
        return None

    def _section_bytes(self, sec):
        if sec["type"] == SHT_NOBITS:
            return b""
        return self._read_at(sec["offset"], sec["size"])

    def _strtab_for(self, sec):
        """按 section.sh_link 取字符串表；失败时回退 .dynstr / 动态段 strtab。"""
        idx = sec.get("link")
        if idx is not None and 0 <= idx < len(self.sections):
            s = self.sections[idx]
            if s["type"] == SHT_STRTAB:
                try:
                    return self._section_bytes(s)
                except ElfError:
                    pass
        for s in self.sections:
            if s["name"] == ".dynstr":
                try:
                    return self._section_bytes(s)
                except ElfError:
                    pass
        if self._dyn_raw_strtab:
            return self._dyn_raw_strtab
        return None

    # -- 解析 --
    def _parse(self) -> None:
        ehdr = self._read_at(0, 64)
        if ehdr[:4] != b"\x7fELF":
            raise ElfError(f"not an ELF file: {self.path}")
        if ehdr[4] != 2:
            raise ElfError(f"only ELF64 is supported (ei_class={ehdr[4]}): {self.path}")
        if ehdr[5] != 1:
            raise ElfError(f"only little-endian ELF is supported (ei_data={ehdr[5]}): {self.path}")
        (
            e_type,
            e_machine,
            _e_version,
            _e_entry,
            e_phoff,
            e_shoff,
            _e_flags,
            _e_ehsize,
            e_phentsize,
            e_phnum,
            e_shentsize,
            e_shnum,
            e_shstrndx,
        ) = struct.unpack_from("<HHIQQQIHHHHHH", ehdr, 16)
        self.e_type = e_type
        self.e_machine = e_machine
        self.sections = []
        self.phdrs = []
        self._dyn_raw_strtab = b""

        if e_shoff and e_shnum and e_shentsize >= 64:
            raw = self._read_at(e_shoff, e_shentsize * e_shnum)
            for i in range(e_shnum):
                off = i * e_shentsize
                (
                    sh_name,
                    sh_type,
                    sh_flags,
                    sh_addr,
                    sh_offset,
                    sh_size,
                    sh_link,
                    sh_info,
                    sh_addralign,
                    sh_entsize,
                ) = struct.unpack_from("<IIQQQQIIQQ", raw, off)
                self.sections.append(
                    {
                        "index": i,
                        "name_off": sh_name,
                        "type": sh_type,
                        "flags": sh_flags,
                        "addr": sh_addr,
                        "offset": sh_offset,
                        "size": sh_size,
                        "link": sh_link,
                        "info": sh_info,
                        "align": sh_addralign,
                        "entsize": sh_entsize,
                        "name": "",
                    }
                )
            if e_shstrndx < len(self.sections):
                shstr_sec = self.sections[e_shstrndx]
                try:
                    shstr = self._section_bytes(shstr_sec)
                except ElfError:
                    shstr = b""
                for sec in self.sections:
                    sec["name"] = _elf_cstr(shstr, sec["name_off"])

        if e_phoff and e_phnum and e_phentsize >= 56:
            raw = self._read_at(e_phoff, e_phentsize * e_phnum)
            for i in range(e_phnum):
                off = i * e_phentsize
                (
                    p_type,
                    p_flags,
                    p_offset,
                    p_vaddr,
                    _p_paddr,
                    p_filesz,
                    p_memsz,
                    p_align,
                ) = struct.unpack_from("<IIQQQQQQ", raw, off)
                self.phdrs.append(
                    {
                        "type": p_type,
                        "flags": p_flags,
                        "offset": p_offset,
                        "vaddr": p_vaddr,
                        "filesz": p_filesz,
                        "memsz": p_memsz,
                        "align": p_align,
                    }
                )

        dyn = self._parse_dynamic()
        self.needed = dyn["needed"]
        self.soname = dyn["soname"]
        self.rpath = dyn["rpath"]
        self.runpath = dyn["runpath"]
        self.build_id = self._parse_build_id()
        self.version_needs = self._parse_version_needs()
        self.version_defs = self._parse_version_defs()
        self.symbols = self._parse_dynsym()

    def _parse_dynamic(self) -> dict:
        dyn_sec = next((s for s in self.sections if s["type"] == SHT_DYNAMIC), None)
        if dyn_sec is not None:
            blob = self._read_at(dyn_sec["offset"], dyn_sec["size"])
            link_idx = dyn_sec["link"]
        else:
            ph = next((p for p in self.phdrs if p["type"] == PT_DYNAMIC), None)
            if ph is None:
                return {"needed": [], "soname": None, "rpath": [], "runpath": []}
            blob = self._read_at(ph["offset"], ph["filesz"])
            link_idx = None

        entries = []
        for off in range(0, max(0, len(blob) - 15), 16):
            tag, val = struct.unpack_from("<qQ", blob, off)
            if tag == DT_NULL:
                break
            entries.append((tag, val))

        strtab = b""
        strtab_vaddr = None
        strtab_sz = None
        for tag, val in entries:
            if tag == DT_STRTAB:
                strtab_vaddr = val
            elif tag == DT_STRSZ:
                strtab_sz = val
        if strtab_vaddr is not None:
            off = self._vaddr_to_off(strtab_vaddr)
            if off is not None and strtab_sz:
                try:
                    strtab = self._read_at(off, strtab_sz)
                except ElfError:
                    strtab = b""
        if not strtab and link_idx is not None and 0 <= link_idx < len(self.sections):
            s = self.sections[link_idx]
            try:
                strtab = self._read_at(s["offset"], s["size"])
            except ElfError:
                strtab = b""
        if not strtab:
            s = next((x for x in self.sections if x["name"] == ".dynstr"), None)
            if s is not None:
                try:
                    strtab = self._read_at(s["offset"], s["size"])
                except ElfError:
                    strtab = b""
        self._dyn_raw_strtab = strtab

        needed = []
        soname = None
        rpath = []
        runpath = []
        for tag, val in entries:
            if tag == DT_NEEDED:
                needed.append(_elf_cstr(strtab, val))
            elif tag == DT_SONAME:
                soname = _elf_cstr(strtab, val) or None
            elif tag == DT_RPATH:
                rpath.extend([p for p in _elf_cstr(strtab, val).split(":") if p])
            elif tag == DT_RUNPATH:
                runpath.extend([p for p in _elf_cstr(strtab, val).split(":") if p])
        return {"needed": needed, "soname": soname, "rpath": rpath, "runpath": runpath}

    def _parse_build_id(self):
        blobs = []
        for sec in self.sections:
            if sec["type"] == SHT_NOTE:
                try:
                    blobs.append(self._section_bytes(sec))
                except ElfError:
                    pass
        if not blobs:
            for ph in self.phdrs:
                if ph["type"] == PT_NOTE:
                    try:
                        blobs.append(self._read_at(ph["offset"], ph["filesz"]))
                    except ElfError:
                        pass
        for blob in blobs:
            off = 0
            n = len(blob)
            while off + 12 <= n:
                namesz, descsz, ntype = struct.unpack_from("<III", blob, off)
                off += 12
                name = blob[off : off + namesz]
                off += (namesz + 3) & ~3
                desc = blob[off : off + descsz]
                off += (descsz + 3) & ~3
                if off > n + 4:
                    break
                if ntype == NT_GNU_BUILD_ID and name.startswith(b"GNU"):
                    return desc.hex()
        return None

    def _parse_version_needs(self) -> dict:
        sec = next((s for s in self.sections if s["type"] == SHT_GNU_VERNEED), None)
        if sec is None:
            return {}
        try:
            strtab = self._strtab_for(sec)
            blob = self._section_bytes(sec)
        except ElfError:
            return {}
        if not strtab:
            return {}
        out: dict = {}
        off = 0
        n = len(blob)
        while off + 16 <= n:
            vn_version, vn_cnt, vn_file, vn_aux, vn_next = struct.unpack_from("<HHIII", blob, off)
            fname = _elf_cstr(strtab, vn_file)
            vers = out.setdefault(fname, [])
            aoff = off + vn_aux
            for _ in range(vn_cnt):
                if aoff + 16 > n:
                    break
                vna_hash, vna_flags, vna_other, vna_name, vna_next = struct.unpack_from(
                    "<IHHII", blob, aoff
                )
                vers.append(_elf_cstr(strtab, vna_name))
                if vna_next == 0:
                    break
                aoff += vna_next
            if vn_next == 0:
                break
            off += vn_next
        return out

    def _parse_version_defs(self) -> list:
        sec = next((s for s in self.sections if s["type"] == SHT_GNU_VERDEF), None)
        if sec is None:
            return []
        try:
            strtab = self._strtab_for(sec)
            blob = self._section_bytes(sec)
        except ElfError:
            return []
        if not strtab:
            return []
        out = []
        off = 0
        n = len(blob)
        while off + 20 <= n:
            vd_version, vd_flags, vd_ndx, vd_cnt, vd_hash, vd_aux, vd_next = struct.unpack_from(
                "<HHHHIII", blob, off
            )
            names = []
            aoff = off + vd_aux
            for _ in range(vd_cnt):
                if aoff + 8 > n:
                    break
                vda_name, vda_next = struct.unpack_from("<II", blob, aoff)
                names.append(_elf_cstr(strtab, vda_name))
                if vda_next == 0:
                    break
                aoff += vda_next
            out.append({"ndx": vd_ndx, "flags": vd_flags, "names": names})
            if vd_next == 0:
                break
            off += vd_next
        return out

    def _parse_dynsym(self):
        sec = next((s for s in self.sections if s["type"] == SHT_DYNSYM), None)
        if sec is None:
            return None
        try:
            strtab = self._strtab_for(sec)
            blob = self._section_bytes(sec)
        except ElfError:
            return None
        if not strtab:
            return None
        entsize = sec["entsize"] or 24
        if entsize < 24:
            return None
        syms = set()
        for off in range(0, max(0, len(blob) - 23), entsize):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", blob, off
            )
            if st_shndx == 0:  # SHN_UNDEF
                continue
            name = _elf_cstr(strtab, st_name)
            if name:
                syms.add(name)
        return syms


MACHINE_NAMES = {3: "x86", 62: "x86_64", 183: "aarch64", 40: "arm"}
ELF_TYPE_NAMES = {1: "ET_REL", 2: "ET_EXEC", 3: "ET_DYN", 4: "ET_CORE"}


def _readelf_dynamic(readelf: str, path: str, env: dict):
    p = _run_capture([readelf, "-d", path], env=env, timeout=30)
    if p is None or p.returncode != 0:
        return None
    needed = []
    soname = None
    rpath = []
    runpath = []
    for line in (p.stdout or "").splitlines():
        m = re.search(r"\(NEEDED\)\s+Shared library: \[(.*?)\]", line)
        if m:
            needed.append(m.group(1))
            continue
        m = re.search(r"\(SONAME\)\s+Library soname: \[(.*?)\]", line)
        if m:
            soname = m.group(1) or None
            continue
        m = re.search(r"\((RPATH|RUNPATH)\)\s+Library (?:rpath|runpath): \[(.*?)\]", line)
        if m:
            target = rpath if m.group(1) == "RPATH" else runpath
            target.extend([x for x in m.group(2).split(":") if x])
            continue
    if not needed and not rpath and not runpath and soname is None:
        return None
    return {"needed": needed, "soname": soname, "rpath": rpath, "runpath": runpath}


def _readelf_version_needs(readelf: str, path: str, env: dict):
    p = _run_capture([readelf, "--version-info", path], env=env, timeout=60)
    if p is None or p.returncode != 0:
        return None
    needs: dict = {}
    in_needs = False
    cur = None
    for line in (p.stdout or "").splitlines():
        if "Version needs section" in line:
            in_needs = True
            cur = None
            continue
        if "Version definition section" in line or "Version symbols section" in line:
            in_needs = False
            cur = None
            continue
        if not in_needs:
            continue
        m = re.search(r"File:\s+(\S+)", line)
        if m:
            cur = m.group(1)
            needs.setdefault(cur, [])
            continue
        m = re.search(r"\bName:\s+(\S+)", line)
        if m and cur:
            needs[cur].append(m.group(1))
    return needs or None


def inspect_elf(path, *, env=None, use_binutils=None) -> dict:
    """解析 ELF 动态信息。优先 readelf（存在时），缺失/失败时用纯 Python 解析。

    返回：needed / soname / rpath / runpath / build_id / version_needs / version_defs /
    symbols / parser 等。build-id 始终由纯 Python 解析（readelf 不提供该字段）。
    """
    env = dict(os.environ if env is None else env)
    path = str(path)
    if use_binutils is None:
        use_binutils = env.get("CTPWA_ROOTIO_DISABLE_BINUTILS", "") in ("", "0", "false", "False")
    readelf = shutil.which("readelf", path=env.get("PATH", "")) if use_binutils else None

    pp = None
    pp_error = None
    try:
        with _ElfFile(path) as elf:
            pp = {
                "build_id": elf.build_id,
                "needed": list(elf.needed),
                "soname": elf.soname,
                "rpath": list(elf.rpath),
                "runpath": list(elf.runpath),
                "version_needs": dict(elf.version_needs),
                "version_defs": list(elf.version_defs),
                "symbols": set(elf.symbols) if elf.symbols is not None else None,
                "elf_class": 64,
                "machine": MACHINE_NAMES.get(elf.e_machine, str(elf.e_machine)),
                "type": ELF_TYPE_NAMES.get(elf.e_type, str(elf.e_type)),
            }
    except Exception as exc:  # noqa: BLE001 - 转成可读错误/回退
        pp_error = str(exc)

    out = {
        "path": path,
        "realpath": os.path.realpath(path),
        "build_id": pp["build_id"] if pp else None,
        "needed": [],
        "soname": None,
        "rpath": [],
        "runpath": [],
        "version_needs": {},
        "version_defs": [],
        "symbols": pp["symbols"] if pp else None,
        "elf_class": pp["elf_class"] if pp else None,
        "machine": pp["machine"] if pp else None,
        "type": pp["type"] if pp else None,
        "parser": None,
        "parsers": [],
        "pure_python_error": pp_error,
    }
    if pp is not None:
        out.update(
            {
                "needed": pp["needed"],
                "soname": pp["soname"],
                "rpath": pp["rpath"],
                "runpath": pp["runpath"],
                "version_needs": pp["version_needs"],
                "version_defs": pp["version_defs"],
            }
        )
        out["parsers"].append("pure-python")

    readelf_used = False
    if readelf:
        dyn = _readelf_dynamic(readelf, path, env)
        if dyn is not None:
            out.update(dyn)
            readelf_used = True
            out["parsers"].append("readelf")
        ver = _readelf_version_needs(readelf, path, env)
        if ver is not None:
            out["version_needs"] = ver
            readelf_used = True
            out["parsers"].append("readelf-version-info")

    if pp is None and not readelf_used:
        raise ElfError(f"cannot parse ELF file {path}: {pp_error or 'no readelf and pure-Python parser failed'}")
    if readelf_used and pp is not None:
        out["parser"] = "readelf+pure-python"
    elif readelf_used:
        out["parser"] = "readelf"
    else:
        out["parser"] = "pure-python"
    return out


# ---------------------------------------------------------------------------
# 版本下限校验（GLIBC / GLIBCXX / CXXABI / GCC）与 host 能力探测
# ---------------------------------------------------------------------------

_HOST_CAPS_CACHE: dict = {}


def _ver_tuple(s: str):
    parts = [int(x) for x in s.split(".") if x.isdigit()]
    return tuple(parts)


def _max_version(names, prefix: str):
    best = None
    best_t = None
    pat = re.compile(rf"^{re.escape(prefix)}_([0-9]+(?:\.[0-9]+)*)$")
    for v in names:
        m = pat.match(v)
        if not m:
            continue
        t = _ver_tuple(m.group(1))
        if best_t is None or t > best_t:
            best_t = t
            best = v
    return best


def _versions_from_lib_file(path: str) -> set:
    """从 ELF 版本定义（纯 Python）取可提供的版本名；失败时退化为字符串扫描。"""
    try:
        with _ElfFile(path) as elf:
            names = set()
            for d in elf.version_defs:
                for nm in d["names"]:
                    names.add(nm)
            names = {
                n
                for n in names
                if re.match(r"^(GLIBC_|GLIBCXX_|CXXABI_|GCC_|LIBATOMIC_)", n)
            }
            if names:
                return names
    except Exception:  # noqa: BLE001
        pass
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return set()
    found = set()
    for m in re.findall(rb"(?:GLIBC|GLIBCXX|CXXABI|GCC)_[0-9]+(?:\.[0-9]+)*", data):
        found.add(m.decode())
    return found


def _host_candidate_dirs(info=None) -> list:
    dirs = []
    if info:
        for key in ("libdir", "libdir_real"):
            v = info.get(key)
            if v:
                dirs.append(v)
    dirs.extend(
        [
            "/usr/lib/x86_64-linux-gnu",
            "/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/lib64",
            "/usr/lib",
            "/lib",
        ]
    )
    out = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def _find_host_lib(soname: str, info=None, compiler=None, env=None):
    for d in _host_candidate_dirs(info):
        p = os.path.join(d, soname)
        if os.path.isfile(p):
            return p
    if compiler:
        p = _run_capture([compiler, f"-print-file-name={soname}"], env=env, timeout=20)
        if p is not None and p.returncode == 0:
            cand = (p.stdout or "").strip()
            if cand and os.path.isfile(cand) and os.path.basename(cand) == soname:
                return cand
    return None


def host_version_capabilities(info=None, compiler=None, env=None) -> dict:
    """探测当前宿主（helper/目标环境实际会用的）libc / libstdc++ 可提供版本。

    搜索顺序模拟 helper 干净环境：目标 ROOT libdir 优先，其次系统库目录；
    找不到时最后用 `g++ -print-file-name` 兜底。
    """
    cache_key = (
        os.path.realpath(info.get("libdir", "")) if info else "",
        compiler or "",
    )
    if cache_key in _HOST_CAPS_CACHE:
        return _HOST_CAPS_CACHE[cache_key]
    env = dict(os.environ if env is None else env)

    glibc_path = _find_host_lib("libc.so.6", info=info, compiler=None, env=env)
    glibc = {"path": glibc_path, "versions": set(), "source": "none", "version": None}
    if glibc_path:
        vers = _versions_from_lib_file(glibc_path)
        if vers:
            glibc.update({"versions": vers, "source": "elf"})
        else:
            try:
                conf = os.confstr("CS_GNU_LIBC_VERSION")
            except (AttributeError, ValueError):
                conf = None
            if conf:
                glibc.update({"source": "confstr", "version": conf.split()[-1]})

    stdcxx_path = _find_host_lib("libstdc++.so.6", info=info, compiler=compiler, env=env)
    stdcxx = {"path": stdcxx_path, "versions": set(), "source": "none"}
    if stdcxx_path:
        vers = _versions_from_lib_file(stdcxx_path)
        if vers:
            stdcxx.update({"versions": vers, "source": "elf"})

    # GCC_* 版本由 libgcc_s.so.1 提供（不是 libstdc++）
    libgcc_path = _find_host_lib("libgcc_s.so.1", info=info, compiler=compiler, env=env)
    libgcc = {"path": libgcc_path, "versions": set(), "source": "none"}
    if libgcc_path:
        vers = _versions_from_lib_file(libgcc_path)
        if vers:
            libgcc.update({"versions": vers, "source": "elf"})

    caps = {"glibc": glibc, "libstdcxx": stdcxx, "libgcc": libgcc}
    _HOST_CAPS_CACHE[cache_key] = caps
    return caps


def check_version_requirements(elf: dict, caps: dict) -> dict:
    """校验 .so 的 GLIBC/GLIBCXX/CXXABI/GCC 版本需求 <= 宿主可提供版本。"""
    req = {"glibc": set(), "glibcxx": set(), "cxxabi": set(), "gcc": set()}
    for _lib, versions in (elf.get("version_needs") or {}).items():
        for v in versions:
            if v.startswith("GLIBC_"):
                req["glibc"].add(v)
            elif v.startswith("GLIBCXX_"):
                req["glibcxx"].add(v)
            elif v.startswith("CXXABI_"):
                req["cxxabi"].add(v)
            elif v.startswith("GCC_"):
                req["gcc"].add(v)
    labels = {"glibc": "GLIBC", "glibcxx": "GLIBCXX", "cxxabi": "CXXABI", "gcc": "GCC"}
    cap_for = {
        "glibc": caps.get("glibc", {}),
        "glibcxx": caps.get("libstdcxx", {}),
        "cxxabi": caps.get("libstdcxx", {}),
        "gcc": caps.get("libgcc", {}),
    }
    failures = []
    details = {}
    for kind in ("glibc", "glibcxx", "cxxabi", "gcc"):
        r = req[kind]
        if not r:
            continue
        cap = cap_for[kind] or {}
        avail = cap.get("versions") or set()
        details[f"{kind}_required_max"] = _max_version(r, labels[kind])
        details[f"{kind}_host_path"] = cap.get("path") or ""
        details[f"{kind}_host_max"] = _max_version(avail, labels[kind]) if avail else None
        if not avail:
            if kind == "glibc" and cap.get("source") == "confstr" and cap.get("version"):
                host_t = _ver_tuple(cap["version"])
                bad = []
                for rv in sorted(r):
                    m = re.match(r"^GLIBC_([0-9]+(?:\.[0-9]+)*)$", rv)
                    if m and _ver_tuple(m.group(1)) > host_t:
                        bad.append(rv)
                if bad:
                    failures.append(
                        f"GLIBC requirements not satisfied by host libc {cap.get('path')} "
                        f"({cap.get('version')}): {', '.join(sorted(bad))}"
                    )
                continue
            failures.append(
                f"cannot determine host {labels[kind]} versions to validate requirements "
                f"{sorted(r)} (host lib not found or unreadable)"
            )
            continue
        missing = sorted(r - avail)
        if missing:
            failures.append(
                f"{labels[kind]} requirements not satisfied by host "
                f"{cap.get('path') or '(unknown)'}: {', '.join(missing)}"
            )
    return {"failures": failures, "details": details, "requirements": req}


# ---------------------------------------------------------------------------
# libCore 身份 / 缓存 key / 编译命令
# ---------------------------------------------------------------------------


def libcore_identity(libdir, *, env=None, use_binutils=None) -> dict:
    """目标 libCore 的身份：build-id（优先）→ sha256 → size+mtime，并记录 SONAME。"""
    libdir = os.path.abspath(str(libdir))
    if not os.path.isdir(libdir):
        raise RootIOError(f"target ROOT libdir does not exist: {libdir}")
    link_path = Path(libdir) / "libCore.so"
    if not link_path.exists():
        matches = sorted(Path(libdir).glob("libCore.so*"))
        if not matches:
            raise RootIOError(f"no libCore.so* found in target ROOT libdir: {libdir}")
        link_path = matches[0]
    real = os.path.realpath(str(link_path))
    st = os.stat(real)
    build_id = None
    raw_soname = None
    parser = "none"
    try:
        elf = inspect_elf(real, env=env, use_binutils=use_binutils, )
        build_id = elf.get("build_id")
        raw_soname = elf.get("soname")
        parser = elf.get("parser") or "unknown"
    except Exception:  # noqa: BLE001 - 身份判定仍可退化为 sha256
        pass
    base = os.path.basename(real)
    if raw_soname:
        eff_soname = raw_soname
    elif base.startswith("libCore.so"):
        eff_soname = base
    else:
        eff_soname = "libCore.so"
    if build_id:
        method, value = "build-id", build_id
    else:
        try:
            value = _sha256_file(real)
            method = "sha256"
        except OSError:
            value = f"{st.st_size}:{st.st_mtime_ns}"
            method = "size_mtime"
    return {
        "realpath": real,
        "link_path": str(link_path),
        "basename": base,
        "raw_soname": raw_soname,
        "soname": eff_soname,
        "build_id": build_id,
        "method": method,
        "value": value,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "elf_parser": parser,
    }


_COMPILER_VERSION_CACHE: dict = {}


def compiler_version(compiler: str, env=None, timeout: float = 30.0) -> str:
    key = compiler
    if key in _COMPILER_VERSION_CACHE:
        return _COMPILER_VERSION_CACHE[key]
    p = _run_capture([compiler, "--version"], env=env, timeout=timeout)
    if p is None or p.returncode != 0:
        raise RootIOError(
            f"compiler not found or unusable: '{compiler}' (tried `{compiler} --version`); "
            "install g++ or set CTPWA_ROOTIO_COMPILER"
        )
    lines = [ln.strip() for ln in (p.stdout or "").splitlines() if ln.strip()]
    first = lines[0] if lines else "unknown"
    _COMPILER_VERSION_CACHE[key] = first
    return first


def compute_cache_key(info: dict, source: dict, abi_info: dict, libcore: dict,
                      compiler: str, comp_ver: str, libs=DEFAULT_LIBS) -> dict:
    payload = {
        "key_format": 2,
        "abi": {
            "version": abi_info["abi_version"],
            "major": abi_info["abi_major"],
            "protocol_version": abi_info.get("protocol_version", PROTOCOL_VERSION),
        },
        "source": {
            "rootio_cpp_sha256": abi_info.get("source_sha256"),
            "rootio_abi_h_sha256": abi_info.get("header_sha256"),
        },
        "compiler": {"name": compiler, "version": comp_ver},
        "root": {
            "version": info["version"],
            "prefix_real": os.path.realpath(info["prefix"]),
            "incdir_real": os.path.realpath(info["incdir"]),
            "libdir_real": os.path.realpath(info["libdir"]),
            "cflags": info["cflags"],
            "libs": list(libs),
        },
        "libcore": {
            "soname": libcore.get("soname"),
            "build_id": libcore.get("build_id"),
            "method": libcore.get("method"),
            "value": libcore.get("value"),
        },
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    key = hashlib.sha256(blob).hexdigest()[:24]
    return {"cache_key": key, "payload": payload}


def compile_command(info: dict, source_cpp, target_so, compiler: str, libs=DEFAULT_LIBS) -> list:
    """编译命令：cflags 在 -O2 之后；-z defs；--disable-new-dtags,-rpath 放末尾。"""
    return [
        compiler,
        "-O2",
        "-fPIC",
        "-shared",
        str(source_cpp),
        *info["cflags_tokens"],
        "-L" + info["libdir"],
        *["-l" + lib for lib in libs],
        "-ldl",
        "-Wl,-z,defs",
        f"-Wl,--disable-new-dtags,-rpath,{info['libdir']}",
        "-o",
        str(target_so),
    ]


# ---------------------------------------------------------------------------
# §7.6 产物准入（静态部分）
# ---------------------------------------------------------------------------

# 目标 env 下可由系统提供的直接依赖（不要求在 ROOT libdir 中）。
_SYSTEM_NEEDED_PREFIXES = (
    "libc.so",
    "libm.so",
    "libdl.so",
    "libpthread.so",
    "librt.so",
    "libresolv.so",
    "libutil.so",
    "libgcc_s.so",
    "libstdc++.so",
    "ld-linux",
)

# 目标 ROOT 直接依赖前缀（必须能在目标 libdir 中解析到）。
_ROOT_NEEDED_PREFIXES = (
    "libCore",
    "libRIO",
    "libTree",
    "libHist",
    "libMatrix",
    "libPhysics",
    "libMathCore",
    "libThread",
    "libNet",
    "libCling",
    "libImt",
    "libMultiProc",
    "libMinuit",
    "libGeom",
    "libGraf",
    "libRint",
    "libSpectrum",
    "libSmatrix",
    "libGenVector",
    "libEG",
    "libTreePlayer",
    "libMLP",
    "libFoam",
    "libVMC",
)


def static_admit(so_path, info: dict, abi_info: dict, libcore: dict, *, env=None) -> dict:
    """§7.6 静态准入：导出符号、libCore SONAME、DT_RPATH、ROOT 库、GLIBC/GLIBCXX 下限。"""
    env = dict(os.environ if env is None else env)
    so_path = str(so_path)
    failures = []
    checks: dict = {"so_path": so_path}
    if not os.path.isfile(so_path):
        return {"ok": False, "failures": [f"artifact not found: {so_path}"], "checks": checks, "elf": None}
    try:
        st = os.stat(so_path)
        if st.st_size == 0:
            return {"ok": False, "failures": [f"artifact is empty: {so_path}"], "checks": checks, "elf": None}
        elf = inspect_elf(so_path, env=env)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "failures": [f"cannot parse ELF {so_path}: {exc}"], "checks": checks, "elf": None}

    checks["elf_parser"] = elf.get("parser")
    checks["build_id"] = elf.get("build_id")
    checks["needed"] = list(elf.get("needed") or [])
    checks["soname"] = elf.get("soname")
    checks["rpath"] = list(elf.get("rpath") or [])
    checks["runpath"] = list(elf.get("runpath") or [])

    # 1) 全部 ABI 导出符号存在（静态可查；动态 ABI 版本由 self-check 校验）
    required = abi_required_symbols(abi_info.get("dir"))
    syms = elf.get("symbols")
    if syms is not None:
        missing_syms = sorted(s for s in required if s not in syms)
        checks["required_symbols"] = len(required)
        checks["missing_symbols"] = missing_syms
        if missing_syms:
            failures.append("missing required rootio ABI exports: " + ", ".join(missing_syms))
    else:
        checks["required_symbols"] = None

    # 2) DT_NEEDED: libCore SONAME 与目标一致且解析到目标 libdir
    #    §7.6：`DT_NEEDED` 的 libCore SONAME 必须与目标 libdir 的 libCore 一致（防有/无版本后缀、
    #    cross-major 串库）。libCore 无 SONAME 时才退化为链接名/真实文件名匹配。
    needed = list(elf.get("needed") or [])
    target_libdir_real = os.path.realpath(info["libdir"])
    raw_soname = libcore.get("raw_soname") or ""
    target_base = os.path.basename(libcore.get("realpath") or "")
    if raw_soname:
        acceptable = {raw_soname}
    else:
        acceptable = {x for x in (libcore.get("soname"), "libCore.so", target_base) if x}
    libcore_needed = [n for n in needed if n == "libCore.so" or n.startswith("libCore.so.")]
    checks["libcore_needed"] = libcore_needed
    checks["libcore_expected_soname"] = raw_soname or libcore.get("soname") or ""
    if not libcore_needed:
        failures.append(
            "DT_NEEDED has no libCore entry (needed=" + str(needed) + ")"
        )
    else:
        ok_any = False
        detail = []
        for n in libcore_needed:
            if n not in acceptable:
                detail.append(f"{n} not in acceptable libCore SONAMEs {sorted(acceptable)}")
                continue
            resolved = os.path.join(info["libdir"], n)
            if not os.path.exists(resolved):
                detail.append(f"{n} missing in target libdir {info['libdir']}")
                continue
            real = os.path.realpath(resolved)
            target_real = os.path.realpath(libcore["realpath"])
            if real != target_real:
                detail.append(f"{n} resolves to {real}, expected {target_real}")
                continue
            ok_any = True
        if not ok_any:
            failures.append(
                "DT_NEEDED libCore SONAME mismatch with target libCore: " + "; ".join(detail)
            )

    # 3) DT_RPATH / DT_RUNPATH 必须非空且在本机解析到目标 libdir
    rpaths = list(elf.get("rpath") or [])
    runpaths = list(elf.get("runpath") or [])
    all_rp = rpaths + runpaths
    checks["rpath_kind"] = "RPATH" if rpaths else ("RUNPATH" if runpaths else "none")
    if not all_rp:
        failures.append(
            "DT_RPATH/DT_RUNPATH is empty (expected a path resolving to target libdir "
            f"{target_libdir_real})"
        )
    else:
        rp_match = False
        for d in all_rp:
            try:
                real = os.path.realpath(d)
            except OSError:
                continue
            if real == target_libdir_real and os.path.isdir(d):
                rp_match = True
                break
        if not rp_match:
            failures.append(
                f"DT_RPATH/DT_RUNPATH {all_rp} does not resolve to target libdir {target_libdir_real} "
                "on this host (stale/shared-cache artifact or different ROOT mount)"
            )

    # 4) 其余 ROOT 直接依赖必须在目标 libdir 中存在
    for n in needed:
        if any(n.startswith(p) for p in _SYSTEM_NEEDED_PREFIXES):
            continue
        if n == "libCore.so" or n.startswith("libCore.so."):
            continue
        if any(n.startswith(p) for p in _ROOT_NEEDED_PREFIXES):
            if not os.path.exists(os.path.join(info["libdir"], n)):
                failures.append(
                    f"DT_NEEDED ROOT library {n} not found in target libdir {info['libdir']}"
                )

    # 5) GLIBC / GLIBCXX / CXXABI 下限 <= 宿主可用
    caps = host_version_capabilities(info, compiler=env.get("CTPWA_ROOTIO_COMPILER") or "g++", env=env)
    ver = check_version_requirements(elf, caps)
    failures.extend(ver["failures"])
    checks["version_requirements"] = ver["details"]
    checks["version_requirement_failures"] = ver["failures"]

    return {"ok": not failures, "failures": failures, "checks": checks, "elf": elf}


# ---------------------------------------------------------------------------
# ctypes 加载与最小自检 I/O（供 --self-check-so / --probe-run / 探针子进程）
# ---------------------------------------------------------------------------


class _Abi:
    """对已 dlopen 的 rootio.so 的最小 ctypes 包装（仅自检/探针需要的函数）。"""

    def __init__(self, so_path, mode=None):
        self.so_path = str(so_path)
        if mode is None:
            mode = getattr(os, "RTLD_NOW", 2) | getattr(os, "RTLD_LOCAL", 0)
        self.lib = ctypes.CDLL(self.so_path, mode=mode)
        c_p = ctypes.c_char_p
        c_sz = ctypes.c_size_t
        c_i = ctypes.c_int
        c_ll = ctypes.c_longlong
        c_d = ctypes.c_double
        p_v = ctypes.c_void_p
        lib = self.lib
        lib.rootio_abi_version.argtypes = []
        lib.rootio_abi_version.restype = c_p
        lib.rootio_abi_major.argtypes = []
        lib.rootio_abi_major.restype = c_i
        lib.rootio_root_build_version.argtypes = []
        lib.rootio_root_build_version.restype = c_p
        lib.rootio_runtime_root_version.argtypes = []
        lib.rootio_runtime_root_version.restype = c_p
        lib.rootio_runtime_libcore_path.argtypes = [c_p, c_sz, c_p, c_sz]
        lib.rootio_runtime_libcore_path.restype = c_i
        lib.rootio_check.argtypes = [c_p, c_sz]
        lib.rootio_check.restype = c_i
        lib.rootio_write_mc_events.argtypes = [
            c_p,
            c_p,
            c_p,
            ctypes.POINTER(c_p),
            c_i,
            c_ll,
            ctypes.POINTER(c_d),
            ctypes.POINTER(c_d),
            c_p,
            c_sz,
        ]
        lib.rootio_write_mc_events.restype = c_i
        lib.rootio_reader_open.argtypes = [c_p, c_p, ctypes.POINTER(p_v), c_p, c_sz]
        lib.rootio_reader_open.restype = c_i
        lib.rootio_reader_entries.argtypes = [p_v, ctypes.POINTER(c_ll), c_p, c_sz]
        lib.rootio_reader_entries.restype = c_i
        lib.rootio_reader_read_tlv_block.argtypes = [
            p_v,
            ctypes.POINTER(c_p),
            c_i,
            c_ll,
            c_ll,
            ctypes.POINTER(c_d),
            c_p,
            c_sz,
        ]
        lib.rootio_reader_read_tlv_block.restype = c_i
        lib.rootio_reader_read_double.argtypes = [p_v, c_p, c_ll, c_ll, ctypes.POINTER(c_d), c_p, c_sz]
        lib.rootio_reader_read_double.restype = c_i
        lib.rootio_reader_close.argtypes = [ctypes.POINTER(p_v)]
        lib.rootio_reader_close.restype = None


def _decode_cstr(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _err_buf_text(buf) -> str:
    try:
        return buf.value.decode("utf-8", errors="replace").strip()
    except Exception:  # noqa: BLE001
        return ""


def _minimal_io_check(abi: _Abi, workdir: str) -> dict:
    """rootio_check + 最小 write_mc_events/reader TLV/weight 读写回环。"""
    errors = []
    c_p = ctypes.c_char_p
    c_d = ctypes.c_double
    c_ll = ctypes.c_longlong
    err = ctypes.create_string_buffer(4096)
    err_cap = len(err)
    lib = abi.lib

    rc = lib.rootio_check(err, err_cap)
    if rc != 0:
        return {"ok": False, "errors": [f"rootio_check failed (rc={rc}): {_err_buf_text(err)}"]}

    path = os.path.join(workdir, "rootio_selfcheck_mc.root")
    branches = ["pi+", "pi-"]
    n_events = 2
    # 布局 [event][branch][4] (E, px, py, pz)
    momenta = [
        0.5, 0.1, 0.2, 0.3,
        0.4, -0.1, 0.0, 0.2,
        0.6, 0.2, 0.1, 0.4,
        0.45, -0.2, 0.1, 0.1,
    ]
    weights = [1.25, 2.5]
    c_branches = (c_p * len(branches))(*[b.encode() for b in branches])
    c_mom = (c_d * len(momenta))(*momenta)
    c_w = (c_d * len(weights))(*weights)
    err[0] = b"\x00"
    rc = lib.rootio_write_mc_events(
        path.encode(),
        b"events",
        b"ctpwa selfcheck",
        c_branches,
        len(branches),
        n_events,
        c_mom,
        c_w,
        err,
        err_cap,
    )
    if rc != 0:
        return {"ok": False, "errors": [f"rootio_write_mc_events failed (rc={rc}): {_err_buf_text(err)}"]}
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return {"ok": False, "errors": [f"write_mc_events did not create a non-empty file: {path}"]}

    handle = ctypes.c_void_p()
    err[0] = b"\x00"
    rc = lib.rootio_reader_open(path.encode(), b"events", ctypes.byref(handle), err, err_cap)
    if rc != 0:
        return {"ok": False, "errors": [f"rootio_reader_open failed (rc={rc}): {_err_buf_text(err)}"]}
    try:
        entries = c_ll(0)
        err[0] = b"\x00"
        rc = lib.rootio_reader_entries(handle, ctypes.byref(entries), err, err_cap)
        if rc != 0 or entries.value != n_events:
            errors.append(
                f"rootio_reader_entries: rc={rc} entries={entries.value} expected={n_events} "
                f"{_err_buf_text(err)}"
            )
        out = (c_d * (n_events * len(branches) * 4))()
        err[0] = b"\x00"
        rc = lib.rootio_reader_read_tlv_block(
            handle, c_branches, len(branches), 0, n_events, out, err, err_cap
        )
        if rc != 0:
            errors.append(f"rootio_reader_read_tlv_block failed (rc={rc}): {_err_buf_text(err)}")
        else:
            got = list(out)
            if len(got) != len(momenta):
                errors.append(f"TLV readback length {len(got)} != {len(momenta)}")
            else:
                tol = 1e-9
                for i, (a, b) in enumerate(zip(got, momenta)):
                    if abs(a - b) > tol:
                        errors.append(f"TLV readback mismatch at index {i}: got {a!r}, expected {b!r}")
                        break
        wout = (c_d * n_events)()
        err[0] = b"\x00"
        rc = lib.rootio_reader_read_double(handle, b"weight", 0, n_events, wout, err, err_cap)
        if rc != 0:
            errors.append(f"rootio_reader_read_double failed (rc={rc}): {_err_buf_text(err)}")
        else:
            got = list(wout)
            tol = 1e-9
            for i, (a, b) in enumerate(zip(got, weights)):
                if abs(a - b) > tol:
                    errors.append(f"weight readback mismatch at index {i}: got {a!r}, expected {b!r}")
                    break
    finally:
        try:
            lib.rootio_reader_close(ctypes.byref(handle))
        except Exception:  # noqa: BLE001
            pass
    return {"ok": not errors, "errors": errors}


def _converge_probe_env(root_prefix: str, root_libdir: str) -> None:
    """probe-run 环境收敛：ROOTSYS、LD_LIBRARY_PATH 前置目标 libdir、删 ROOT_INCLUDE_PATH。"""
    if root_prefix:
        os.environ["ROOTSYS"] = root_prefix
    if root_libdir:
        target = os.path.realpath(root_libdir)
        parts = []
        for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
            if not p:
                continue
            if os.path.realpath(p) == target:
                continue
            parts.append(p)
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([root_libdir, *parts])
    os.environ.pop("ROOT_INCLUDE_PATH", None)


def _clean_self_check_env(root_prefix: str) -> None:
    """self-check 环境清理：去掉 LD_LIBRARY_PATH/LD_PRELOAD/ROOT_INCLUDE_PATH，设 ROOTSYS。"""
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "ROOT_INCLUDE_PATH", "LD_AUDIT"):
        os.environ.pop(key, None)
    if root_prefix:
        os.environ["ROOTSYS"] = root_prefix


def run_so_checks(
    so_path,
    expect_version: str = "",
    root_prefix: str = "",
    root_libdir: str = "",
    *,
    mode: str = "self-check",
    expect_abi_version: str = None,
    expect_abi_major: int = None,
) -> dict:
    """在同一进程内 dlopen rootio.so 并执行版本/ABI/libCore/rootio_check/最小读写校验。

    mode="self-check"：清掉 LD_LIBRARY_PATH/LD_PRELOAD/ROOT_INCLUDE_PATH，设 ROOTSYS；
    mode="probe"：保留继承环境（含 LD_PRELOAD 复现主进程库），只做目标 ROOT 环境收敛。
    """
    t0 = time.monotonic()
    so_path = str(so_path)
    if expect_abi_version is None:
        try:
            abi_info = read_abi_info(allow_fallback=True)
            expect_abi_version = abi_info["abi_version"]
            if expect_abi_major is None:
                expect_abi_major = abi_info["abi_major"]
        except Exception:  # noqa: BLE001
            expect_abi_version = EXPECTED_ABI_VERSION
    if expect_abi_major is None:
        expect_abi_major = EXPECTED_ABI_MAJOR

    result = {
        "ok": False,
        "mode": mode,
        "so_path": so_path,
        "expect_version": expect_version,
        "expect_abi_version": expect_abi_version,
        "root_prefix": root_prefix,
        "root_libdir": root_libdir,
        "checks": {},
        "failures": [],
    }
    try:
        if not os.path.isfile(so_path):
            raise RootIOError(f"rootio .so not found: {so_path}")
        if mode == "self-check":
            _clean_self_check_env(root_prefix)
        elif mode == "probe":
            _converge_probe_env(root_prefix, root_libdir)
        else:
            raise RootIOError(f"unknown so-check mode: {mode}")

        try:
            abi = _Abi(so_path)
        except OSError as exc:
            raise RootIOError(f"dlopen failed for {so_path}: {exc}") from exc
        result["dlopen"] = True

        abi_version = _decode_cstr(abi.lib.rootio_abi_version())
        abi_major = int(abi.lib.rootio_abi_major())
        build_ver = _decode_cstr(abi.lib.rootio_root_build_version())
        runtime_ver = _decode_cstr(abi.lib.rootio_runtime_root_version())
        result.update(
            {
                "abi_version": abi_version,
                "abi_major": abi_major,
                "root_build_version": build_ver,
                "root_runtime_version": runtime_ver,
            }
        )

        libcore_path = ""
        buf = ctypes.create_string_buffer(4096)
        err = ctypes.create_string_buffer(4096)
        rc = abi.lib.rootio_runtime_libcore_path(buf, len(buf), err, len(err))
        if rc != 0:
            result["failures"].append(
                f"rootio_runtime_libcore_path failed (rc={rc}): {_err_buf_text(err)}"
            )
        else:
            libcore_path = buf.value.decode("utf-8", errors="replace")
        result["libcore_path"] = libcore_path
        if libcore_path and root_libdir:
            actual_dir = os.path.dirname(os.path.realpath(libcore_path))
            target_dir = os.path.realpath(root_libdir)
            result["libcore_dir"] = actual_dir
            result["expected_libcore_dir"] = target_dir
            if actual_dir != target_dir:
                result["failures"].append(
                    f"runtime libCore path {libcore_path} (dir {actual_dir}) is not under target "
                    f"root_libdir {target_dir} (wrong ROOT/OpenSSL/libCore preloaded?)"
                )

        if expect_abi_major is not None and abi_major != expect_abi_major:
            result["failures"].append(
                f"rootio_abi_major mismatch: got {abi_major}, expected {expect_abi_major}"
            )
        if expect_abi_version and abi_version != expect_abi_version:
            result["failures"].append(
                f"rootio_abi_version mismatch: got '{abi_version}', expected '{expect_abi_version}'"
            )
        if expect_version:
            if build_ver != expect_version:
                result["failures"].append(
                    f"rootio_root_build_version mismatch: got '{build_ver}', expected '{expect_version}'"
                )
            if runtime_ver != expect_version:
                result["failures"].append(
                    f"rootio_runtime_root_version mismatch: got '{runtime_ver}', expected '{expect_version}'"
                )
        elif build_ver != runtime_ver:
            result["failures"].append(
                f"rootio build/runtime version mismatch: build='{build_ver}' runtime='{runtime_ver}'"
            )

        if not result["failures"]:
            tmp_base = os.environ.get("TMPDIR") or None
            if tmp_base and not os.path.isdir(tmp_base):
                tmp_base = None
            workdir = tempfile.mkdtemp(prefix="ctpwa-rootio-check-", dir=tmp_base)
            try:
                io_res = _minimal_io_check(abi, workdir)
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            result["checks"]["minimal_io"] = io_res
            result["failures"].extend(io_res.get("errors") or [])

        result["ok"] = not result["failures"]
        if result["failures"]:
            result["error"] = "; ".join(result["failures"])
    except Exception as exc:  # noqa: BLE001
        msg = str(exc) or exc.__class__.__name__
        result["ok"] = False
        result["error"] = msg
        result.setdefault("failures", []).append(msg)
    result["elapsed_seconds"] = round(time.monotonic() - t0, 3)
    return result


# ---------------------------------------------------------------------------
# 暖缓存自检子进程（memoized per process；与真实环境探针是两件事）
# ---------------------------------------------------------------------------

_SELF_CHECK_MEMO: dict = {}

_SELFCHECK_RUNTIME_LIBS = (
    "libstdc++.so.6",
    "libgcc_s.so.1",
    "libatomic.so.1",
    "libgomp.so.1",
)


def _prepare_selfcheck_ld_dir(root_libdir: str, dest_dir: str) -> int:
    """为 helper 自检构造窄 LD_LIBRARY_PATH 目录：只放目标 ROOT env 的 C++ 运行库。

    不能把整个 root_libdir 放进 LD_LIBRARY_PATH：那样 dlopen 一个用错 ROOT 构建的
    rootio.so 时，目标 libCore 可能抢先匹配，掩盖 helper 的 libCore 路径检查。只提供
    libstdc++/libgcc_s 等运行时，既能让 helper 与目标 libCore 拿到足够新的 GLIBCXX，
    又保留 rootio.so RPATH 对 libCore 的选择。
    """
    linked = 0
    for name in _SELFCHECK_RUNTIME_LIBS:
        src = Path(root_libdir) / name
        if not src.exists():
            continue
        dst = Path(dest_dir) / name
        try:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            dst.symlink_to(os.path.realpath(src))
        except OSError:
            try:
                shutil.copy2(os.path.realpath(src), dst)
            except OSError:
                continue
        linked += 1
    return linked


def self_check_so(so_path, expect_version: str, root_prefix: str, root_libdir: str = "",
                  *, env=None, timeout=None, use_memo: bool = True) -> dict:
    """在最小 C++ helper 的干净环境子进程中校验产物（防死缓存/依赖消失）。

    为什么不用宿主 Python 的 ctypes 做自检（P0）：
      conda 的 ``python3`` 可执行文件自带旧式 ``DT_RPATH=$ORIGIN/../lib``，该 RPATH
      会继承给间接依赖，并抢在目标 ROOT 的 RPATH/LD_LIBRARY_PATH 之前解析
      ``libcrypto``/``libssl`` 等库。用宿主 Python 自检时，“宿主 env 与目标 ROOT
      库栈不同”（默认 helper 本要隔离的典型场景）会把正确构建误判成坏缓存。
      因此默认 helper 模式的产物准入自检改由最小 C++ helper ``--self-check`` 在
      干净目标 ROOT 环境中完成（helper 无 Python RPATH，与真正运行 rootio 的进程
      一致）。in-process opt-in 的宿主环境验证仍由 ``run_inprocess_probe`` 负责。

    注意：不能把 LD_LIBRARY_PATH 完全清空。helper 是 C++ 二进制，启动时就会加载
    libstdc++；目标 conda ROOT 的 libCore 往往要求比系统（如 AlmaLinux 9 GCC 11
    libstdc++）更新的 GLIBCXX（如 3.4.31）。因此 child env 的 LD_LIBRARY_PATH 指向
    一个只含目标 root_libdir 的 libstdc++/libgcc_s 等 C++ 运行库的临时目录：
      * 不继承宿主库路径，也不把目标 root_libdir 整体放进搜索路径（否则 dlopen
        错误构建的 rootio 时可能被目标 libCore 抢先匹配，掩盖 libCore 路径校验）；
      * helper 启动和 dlopen 目标 libCore 都能拿到足够新的 libstdc++。
    """
    env = dict(os.environ if env is None else env)
    if timeout is None:
        timeout = _env_float(env, "CTPWA_ROOTIO_SELF_CHECK_TIMEOUT", 120.0)
    so_path = str(so_path)
    try:
        st = os.stat(so_path)
    except OSError as exc:
        return {"ok": False, "error": f"cannot stat {so_path}: {exc}", "so_path": so_path}

    cache_root = cache_root_dir(None, env)
    try:
        helper = find_helper_binary(compile_if_missing=True, cache_dir=cache_root, env=env)
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "runner": "helper",
            "so_path": so_path,
            "expect_version": expect_version,
            "root_prefix": root_prefix,
            "root_libdir": root_libdir,
            "error": f"artifact self-check requires ctpwa-rootio-helper: {exc}",
        }
    if not helper:
        return {
            "ok": False,
            "runner": "helper",
            "so_path": so_path,
            "expect_version": expect_version,
            "root_prefix": root_prefix,
            "root_libdir": root_libdir,
            "error": (
                "artifact self-check requires ctpwa-rootio-helper binary; "
                "set CTPWA_ROOTIO_HELPER or build/install the helper"
            ),
        }
    try:
        hst = os.stat(helper)
        helper_id = (os.path.realpath(helper), hst.st_size, hst.st_mtime_ns)
    except OSError:
        helper_id = (helper, None, None)

    env_fp = tuple(
        env.get(k, "") for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "ROOTSYS", "ROOT_INCLUDE_PATH")
    )
    memo_key = (
        os.path.realpath(so_path),
        st.st_size,
        st.st_mtime_ns,
        expect_version,
        root_prefix,
        root_libdir,
        env_fp,
        helper_id,
    )
    if use_memo and memo_key in _SELF_CHECK_MEMO:
        cached = dict(_SELF_CHECK_MEMO[memo_key])
        cached["memoized"] = True
        return cached

    child_env = dict(env)
    for key in ("LD_LIBRARY_PATH", "LD_PRELOAD", "ROOT_INCLUDE_PATH", "LD_AUDIT"):
        child_env.pop(key, None)
    if root_prefix:
        child_env["ROOTSYS"] = root_prefix
    tmp_base = _safe_tmpdir(cache_root, env)
    child_env["TMPDIR"] = tmp_base
    runtime_ld_dir = ""
    if root_libdir:
        try:
            os.makedirs(tmp_base, exist_ok=True)
            runtime_ld_dir = tempfile.mkdtemp(prefix="selfcheck_ld_", dir=tmp_base)
            _prepare_selfcheck_ld_dir(root_libdir, runtime_ld_dir)
            child_env["LD_LIBRARY_PATH"] = runtime_ld_dir
        except OSError:
            runtime_ld_dir = ""
    cmd = [
        helper,
        "--self-check",
        "--rootio-so",
        so_path,
        "--expect-version",
        expect_version,
    ]
    if root_libdir:
        cmd += ["--root-libdir", root_libdir]
    t0 = time.monotonic()
    parsed = None
    stdout_tail = ""
    stderr_tail = ""
    returncode = None
    error = ""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=child_env)
        returncode = p.returncode
        stdout_tail = (p.stdout or "")[-4000:]
        stderr_tail = (p.stderr or "")[-4000:]
        for line in reversed(stdout_tail.strip().splitlines()):
            try:
                parsed = json.loads(line)
                break
            except Exception:  # noqa: BLE001
                continue
        error = (p.stderr or "").strip()[-800:]
    except subprocess.TimeoutExpired:
        error = f"helper self-check timed out after {timeout:.0f}s"
    except OSError as exc:
        error = f"failed to spawn helper self-check ('{helper}'): {exc}"
    finally:
        if runtime_ld_dir:
            shutil.rmtree(runtime_ld_dir, ignore_errors=True)
    elapsed = round(time.monotonic() - t0, 3)

    res = {
        "ok": False,
        "mode": "self-check",
        "runner": "helper",
        "helper_path": helper,
        "so_path": so_path,
        "expect_version": expect_version,
        "root_prefix": root_prefix,
        "root_libdir": root_libdir,
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }
    if isinstance(parsed, dict):
        res.update({k: v for k, v in parsed.items() if k not in ("ok", "elapsed_seconds")})
        res["runner"] = "helper"
        res["helper_path"] = helper
        res["root_prefix"] = root_prefix
        res["root_libdir"] = root_libdir
        res["ok"] = bool(returncode == 0 and parsed.get("ok"))
        if not res["ok"]:
            res["error"] = (
                parsed.get("error")
                or "; ".join(parsed.get("failures") or [])
                or stderr_tail.strip()[-800:]
                or f"helper self-check exited with code {returncode}"
            )
    elif returncode == 0:
        res["ok"] = False
        res["error"] = "helper self-check produced no parseable JSON output"
    else:
        if returncode is not None and returncode < 0:
            sig = _signal_name(returncode)
            res["error"] = (
                f"helper self-check terminated by {sig} (returncode={returncode})"
                + (f"; stderr tail: {error}" if error else "")
            )
        else:
            res["error"] = error or f"helper self-check exited with code {returncode}"
    if use_memo:
        _SELF_CHECK_MEMO[memo_key] = dict(res)
    return res


# ---------------------------------------------------------------------------
# 真实环境探针（in-process opt-in；读父进程 /proc/<pid>/maps 并复现已映射库）
# ---------------------------------------------------------------------------

# ABI 敏感库（名字前缀）。libc/libm/libdl/libpthread/libpython*/ld-linux 等明确排除。
_ABI_SENSITIVE_PREFIXES = (
    "libcrypto",
    "libssl",
    "libstdc++",
    "libgcc_s",
    "libz.",
    "libtorch",
    "libc10",
    "libgomp",
    "libiomp",
    "libcudart",
    "libcublas",
    "libcurand",
    "libnvrtc",
    "libcusparse",
    "libcusolver",
    "libcufft",
    "libnccl",
    "libOpenCL",
    "libtbb",
    "libhwloc",
    "libnuma",
    "libunwind",
    "libpcre",
    "libpcre2",
    "liblzma",
    "liblz4",
    "libzstd",
    "libbz2",
    "libxml2",
    "libffi",
    "libevent",
    "libgfortran",
    "libquadmath",
    "libcrypt.",
    "libsodium",
    "libgssapi",
    "libkrb5",
    "libk5crypto",
    "libcom_err",
    "libkeyutils",
    "libldap",
    "libsasl",
    "libnghttp2",
    "libssh",
    "libbrotli",
    "libpsl",
    "libidn2",
    "libunistring",
    "libnettle",
    "libgnutls",
    "libhogweed",
    "libgmp",
    "libtasn1",
    "libp11-kit",
)

# 明确不作为 LD_PRELOAD 复现对象的库（libc 只记录/校验版本）。
_EXCLUDE_LIBC_RE = re.compile(
    r"^(libc|libm|libdl|libpthread|librt|libresolv|libutil|libnsl|libanl|libmvec|"
    r"libthread_db|libSegFault|libpython[0-9.]*|ld-linux[^/]*)\.so(\.|$)"
)


def read_proc_maps(pid: int) -> list:
    """读取 /proc/<pid>/maps，返回带 pathname 的映射行（保持映射顺序）。"""
    path = f"/proc/{int(pid)}/maps"
    try:
        text = Path(path).read_text(errors="replace")
    except OSError as exc:
        raise RootIOError(
            f"cannot read parent process maps {path}: {exc}; "
            "inprocess probe needs a readable --parent-pid (use the real main process pid)"
        ) from exc
    entries = []
    for line in text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 5:
            continue
        pathname = parts[5].strip() if len(parts) >= 6 else ""
        entries.append(
            {
                "addr": parts[0],
                "perms": parts[1],
                "offset": parts[2],
                "dev": parts[3],
                "inode": parts[4],
                "path": pathname,
            }
        )
    return entries


def _looks_like_root_libdir(dirpath: str, cache: dict) -> bool:
    if dirpath in cache:
        return cache[dirpath]
    ok = False
    try:
        ok = any(f.startswith("libCore.so") for f in os.listdir(dirpath))
    except OSError:
        ok = False
    cache[dirpath] = ok
    return ok


def classify_mapped_libs(entries: list, root_prefix: str = "", root_libdir: str = "") -> dict:
    """从父进程 maps 提取 ABI 敏感库：按映射顺序去重，排除 libc/可执行文件/匿名映射。"""
    target_libdir_real = os.path.realpath(root_libdir) if root_libdir else ""
    # 目标 ROOT libdir 自带的 OpenSSL（conda ROOT 常见）：若宿主进程已映射另一份
    # libssl/libcrypto，in-process 会把宿主 OpenSSL 与目标 ROOT 混用（旧式 SONAME
    # 相同但符号版本可能不同，如 3.5 vs 目标需要的 OPENSSL_3.6.0），必须拒绝。
    target_openssl: dict = {}
    if target_libdir_real and os.path.isdir(target_libdir_real):
        try:
            for name in os.listdir(target_libdir_real):
                if name.startswith("libssl.so") or name.startswith("libcrypto.so"):
                    rp = os.path.realpath(os.path.join(target_libdir_real, name))
                    target_openssl[os.path.basename(rp)] = rp
        except OSError:
            target_openssl = {}
    rootdir_cache: dict = {}
    preload = []
    seen = set()
    mapped_libc = []
    foreign_libcores = []
    foreign_openssl = []
    unreproducible = []
    skipped_deleted = []
    for ent in entries:
        raw = ent.get("path") or ""
        if not raw or not raw.startswith("/"):
            continue  # 匿名映射 / [vdso] / [heap] / [stack]
        deleted = raw.endswith(" (deleted)")
        clean = raw[: -len(" (deleted)")].strip() if deleted else raw
        base = os.path.basename(clean)
        if not base:
            continue

        if base.startswith("libc.so"):
            mapped_libc.append(clean)
            continue  # libc 只记录/校验，不 LD_PRELOAD 替换
        if _EXCLUDE_LIBC_RE.match(base):
            continue

        real = os.path.realpath(clean) if os.path.exists(clean) else clean
        dirpath = os.path.dirname(real)
        base_real = os.path.basename(real) if os.path.exists(clean) else base

        # 父进程已加载的 libCore：同目标 libdir 允许；异目录一律视为不可复现/混用风险
        if base.startswith("libCore.so") or base_real.startswith("libCore.so"):
            if target_libdir_real and os.path.dirname(real) == target_libdir_real:
                sensitive = True
            else:
                foreign_libcores.append(clean)
                continue

        sensitive = (
            base.startswith(_ABI_SENSITIVE_PREFIXES)
            or base_real.startswith(_ABI_SENSITIVE_PREFIXES)
            or (target_libdir_real and dirpath == target_libdir_real)
            or _looks_like_root_libdir(dirpath, rootdir_cache)
        )
        if not sensitive:
            continue
        if deleted or not os.path.exists(clean):
            unreproducible.append(clean)
            if deleted:
                skipped_deleted.append(clean)
            continue
        rp = os.path.realpath(clean)
        if (
            (base_real.startswith("libssl.so") or base_real.startswith("libcrypto.so"))
            and target_libdir_real
            and dirpath != target_libdir_real
            and base_real in target_openssl
            and os.path.realpath(target_openssl[base_real]) != rp
        ):
            foreign_openssl.append(
                {
                    "host": clean,
                    "host_real": rp,
                    "target": target_openssl[base_real],
                }
            )
        if rp in seen:
            continue
        seen.add(rp)
        preload.append(rp)
    return {
        "preload": preload,
        "mapped_libc": mapped_libc,
        "foreign_libcores": foreign_libcores,
        "foreign_openssl": foreign_openssl,
        "unreproducible": unreproducible,
        "skipped_deleted": skipped_deleted,
        "target_libdir_real": target_libdir_real,
    }


_LIB_ID_CACHE: dict = {}


def _lib_build_id(path: str):
    """轻量 lib 指纹（build-id；缺失返回 None）。按 path+size+mtime 缓存。"""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_size, st.st_mtime_ns)
    if key in _LIB_ID_CACHE:
        return _LIB_ID_CACHE[key]
    bid = None
    try:
        with _ElfFile(path) as elf:
            bid = elf.build_id
    except Exception:  # noqa: BLE001
        bid = None
    _LIB_ID_CACHE[key] = bid
    return bid


def _signal_name(rc) -> str:
    if rc is None or rc >= 0:
        return ""
    try:
        return signal.Signals(-int(rc)).name
    except Exception:  # noqa: BLE001
        return f"signal {-int(rc)}"


def _probe_env_fingerprint(so_path, info, parent_preload, mapped_libc, expected_root_version, env) -> str:
    lib_ids = []
    for p in parent_preload:
        try:
            st = os.stat(p)
            lib_ids.append([os.path.realpath(p), st.st_size, st.st_mtime_ns, _lib_build_id(p)])
        except OSError:
            lib_ids.append([p, None, None, None])
    so_real = os.path.realpath(str(so_path))
    try:
        so_st = os.stat(so_real)
        so_id = [so_real, so_st.st_size, so_st.st_mtime_ns]
    except OSError:
        so_id = [so_real, None, None]
    payload = {
        "so": so_id,
        "root_prefix": info.get("prefix"),
        "root_libdir": os.path.realpath(info.get("libdir", "")),
        "expected_root_version": expected_root_version,
        "parent_preload": lib_ids,
        "mapped_libc": mapped_libc,
        "env": {
            k: env.get(k, "")
            for k in ("LD_LIBRARY_PATH", "LD_PRELOAD", "ROOTSYS", "ROOT_INCLUDE_PATH", "PYTHONPATH")
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


_PROBE_MEMO: dict = {}


def run_inprocess_probe(
    so_path,
    info: dict,
    parent_pid: int,
    expected_root_version: str = "",
    *,
    env=None,
    timeout=None,
    use_memo: bool = True,
) -> dict:
    """真实环境探针：按父进程 maps 预加载 ABI 敏感库后启动 --probe-run 子进程。"""
    env = dict(os.environ if env is None else env)
    if timeout is None:
        timeout = _env_float(env, "CTPWA_ROOTIO_PROBE_TIMEOUT", 120.0)
    t0 = time.monotonic()
    so_path = str(so_path)
    res = {
        "ok": False,
        "stage": "",
        "so_path": so_path,
        "parent_pid": int(parent_pid),
        "root_prefix": info.get("prefix", ""),
        "root_libdir": info.get("libdir", ""),
        "expected_root_version": expected_root_version,
        "preloaded": [],
        "mapped_libc": [],
        "foreign_libcores": [],
        "errors": [],
        "returncode": None,
        "probe": None,
        "probe_stdout_tail": "",
        "probe_stderr_tail": "",
    }
    try:
        entries = read_proc_maps(parent_pid)
    except RootIOError as exc:
        res.update({"stage": "read_maps", "error": str(exc), "errors": [str(exc)]})
        res["elapsed_seconds"] = round(time.monotonic() - t0, 3)
        return res

    cm = classify_mapped_libs(entries, info.get("prefix", ""), info.get("libdir", ""))
    res["preloaded"] = list(cm["preload"])
    res["mapped_libc"] = list(cm["mapped_libc"])
    res["foreign_libcores"] = list(cm["foreign_libcores"])
    res["foreign_openssl"] = list(cm.get("foreign_openssl") or [])

    preflight = []
    if cm["foreign_libcores"]:
        uniq = sorted(set(cm["foreign_libcores"]))
        preflight.append(
            "parent process already has libCore loaded from a non-target directory: "
            + ", ".join(uniq)
            + f" (target root_libdir={info.get('libdir')}); refusing inprocess "
            "(one process may only use one ROOT)"
        )
    if cm.get("foreign_openssl"):
        pairs = []
        for item in cm["foreign_openssl"]:
            host = item.get("host_real") or item.get("host")
            target = item.get("target")
            if host and target:
                pairs.append(f"{os.path.basename(host)} host='{host}' target='{target}'")
        preflight.append(
            "parent process maps OpenSSL libraries from a non-target directory "
            "while target ROOT ships its own libssl/libcrypto: "
            + "; ".join(pairs)
            + f" (target root_libdir={info.get('libdir')}); in-process would mix "
            "OpenSSL stacks (e.g. host 3.5 vs target needing OPENSSL_3.6.0); "
            "refusing inprocess (use the default helper mode)"
        )
    if cm["unreproducible"]:
        uniq = sorted(set(cm["unreproducible"]))
        preflight.append(
            "cannot reproduce parent-mapped ABI-sensitive libraries (deleted/unreadable): "
            + ", ".join(uniq)
        )
    host_libc = _find_host_lib("libc.so.6", info=info, env=env)
    if host_libc and cm["mapped_libc"]:
        host_real = os.path.realpath(host_libc)
        for lc in sorted(set(cm["mapped_libc"])):
            lr = os.path.realpath(lc)
            if lr != host_real:
                preflight.append(
                    f"parent process maps libc {lc} ({lr}) which differs from current host libc "
                    f"{host_libc} ({host_real}); cannot reproduce parent C runtime"
                )
                break
    if preflight:
        res.update({"stage": "preflight", "error": "; ".join(preflight), "errors": preflight})
        res["elapsed_seconds"] = round(time.monotonic() - t0, 3)
        return res

    fp = _probe_env_fingerprint(so_path, info, cm["preload"], cm["mapped_libc"], expected_root_version, env)
    if use_memo and fp in _PROBE_MEMO:
        cached = json.loads(json.dumps(_PROBE_MEMO[fp]))
        cached["memoized"] = True
        return cached

    # 探针子进程环境：继承主进程环境 + LD_PRELOAD 复现已映射 ABI 敏感库（不剥离 LD_LIBRARY_PATH）
    probe_env = dict(env)
    preload_parts = list(cm["preload"])
    seen_real = {os.path.realpath(p) for p in preload_parts}
    for p in env.get("LD_PRELOAD", "").split(os.pathsep):
        if not p:
            continue
        rp = os.path.realpath(p) if os.path.exists(p) else p
        if rp not in seen_real:
            seen_real.add(rp)
            preload_parts.append(p)
    if preload_parts:
        probe_env["LD_PRELOAD"] = os.pathsep.join(preload_parts)
    else:
        probe_env.pop("LD_PRELOAD", None)

    cmd = [
        sys.executable,
        str(_SELF_PATH),
        "--probe-run",
        "--so",
        so_path,
        "--root-prefix",
        info.get("prefix", ""),
        "--root-libdir",
        info.get("libdir", ""),
    ]
    if expected_root_version:
        cmd += ["--expect-version", expected_root_version]

    t_probe = time.monotonic()
    returncode = None
    stdout = ""
    stderr = ""
    timed_out = False
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=probe_env)
        returncode = p.returncode
        stdout = p.stdout or ""
        stderr = p.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", "replace")
    except OSError as exc:
        returncode = None
        stderr = f"failed to spawn probe subprocess: {exc}"
    probe_elapsed = round(time.monotonic() - t_probe, 3)

    parsed = None
    for line in reversed(stdout.strip().splitlines()):
        try:
            parsed = json.loads(line)
            break
        except Exception:  # noqa: BLE001
            continue
    res["probe_elapsed_seconds"] = probe_elapsed
    res["returncode"] = returncode
    res["probe"] = parsed
    res["probe_stdout_tail"] = stdout[-4000:]
    res["probe_stderr_tail"] = stderr[-4000:]
    res["preload_env"] = probe_env.get("LD_PRELOAD", "")

    if not timed_out and returncode == 0 and isinstance(parsed, dict) and parsed.get("ok"):
        res["ok"] = True
        res["stage"] = "probe"
    else:
        msgs = []
        if timed_out:
            msgs.append(f"probe timed out after {timeout:.0f}s")
        elif returncode is None:
            msgs.append(stderr.strip()[-800:] or "probe subprocess failed to start")
        else:
            sig = _signal_name(returncode)
            head = f"probe exited with returncode {returncode}" + (f" ({sig})" if sig else "")
            if isinstance(parsed, dict) and parsed.get("error"):
                head += f": {parsed['error']}"
            elif stderr.strip():
                head += f"; stderr tail: {stderr.strip()[-800:]}"
            msgs.append(head)
        res.update({"stage": "probe", "error": "; ".join(msgs), "errors": msgs})
    res["elapsed_seconds"] = round(time.monotonic() - t0, 3)
    if use_memo:
        _PROBE_MEMO[fp] = json.loads(json.dumps(res))
    return res


# ---------------------------------------------------------------------------
# 缓存目录 / 锁 / 编译 / build.json
# ---------------------------------------------------------------------------


def cache_root_dir(cache_dir=None, env=None) -> Path:
    env = dict(os.environ if env is None else env)
    raw = cache_dir or env.get("CTPWA_ROOTIO_CACHE") or ""
    if raw:
        p = Path(os.path.expanduser(str(raw)))
    else:
        p = Path(os.path.expanduser("~")) / ".cache" / "ctpwa" / "rootio"
    return Path(os.path.abspath(str(p)))


def _safe_tmpdir(cache_root: Path, env: dict) -> str:
    base = env.get("CTPWA_ROOTIO_TMP") or str(Path(cache_root) / "tmp")
    try:
        os.makedirs(base, exist_ok=True)
        return base
    except OSError:
        return env.get("TMPDIR") or tempfile.gettempdir()


def _ensure_cache_dirs(cache_root: Path) -> None:
    for sub in ("", "locks", "logs", "tmp", "helper"):
        p = cache_root / sub if sub else cache_root
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RootIOError(
                f"cannot create cache directory '{p}': {exc} "
                "(set CTPWA_ROOTIO_CACHE to a writable directory, e.g. <repo>/build/rootio_cache)"
            ) from exc


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001
        return None


def _write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False))
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _acquire_lock(lock_path: Path, timeout: float = 120.0) -> int:
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    except OSError as exc:
        raise RootIOError(f"cannot open cache lock file '{lock_path}': {exc}") from exc
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if time.monotonic() > deadline:
                os.close(fd)
                raise RootIOError(
                    f"timed out after {timeout:.0f}s waiting for cache lock {lock_path}"
                ) from None
            time.sleep(0.05)


def _release_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _meta_identity(meta) -> tuple:
    if not isinstance(meta, dict):
        return ("none",)
    return (
        meta.get("created_at"),
        meta.get("so_sha256"),
        meta.get("libcore", {}).get("value") if isinstance(meta.get("libcore"), dict) else None,
        meta.get("key"),
    )


def _cache_meta_valid(meta, key: str, so_path: Path, info: dict, abi_info: dict, libcore: dict) -> bool:
    if not isinstance(meta, dict):
        return False
    if meta.get("key") != key:
        return False
    if meta.get("self_checked") is not True:
        return False
    abi_meta = meta.get("abi") or {}
    if abi_meta.get("abi_version") != abi_info["abi_version"]:
        return False
    if abi_meta.get("abi_major") != abi_info["abi_major"]:
        return False
    root_meta = meta.get("root") or {}
    if root_meta.get("version") != info["version"]:
        return False
    if root_meta.get("libdir_real") != os.path.realpath(info["libdir"]):
        return False
    lc_meta = meta.get("libcore") or {}
    if lc_meta.get("value") != libcore.get("value") or lc_meta.get("method") != libcore.get("method"):
        return False
    try:
        st = os.stat(so_path)
    except OSError:
        return False
    if meta.get("so_size") is not None and st.st_size != meta.get("so_size"):
        return False
    if meta.get("so_sha256"):
        try:
            if _sha256_file(so_path) != meta["so_sha256"]:
                return False
        except OSError:
            return False
    return True


def _compile_rootio(
    info: dict,
    source_cpp: str,
    target_tmp: Path,
    compiler: str,
    libs=DEFAULT_LIBS,
    *,
    env=None,
) -> tuple:
    env = dict(os.environ if env is None else env)
    timeout = _env_float(env, "CTPWA_ROOTIO_BUILD_TIMEOUT", 300.0)
    cmd = compile_command(info, source_cpp, target_tmp, compiler, libs=libs)
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except FileNotFoundError as exc:
        raise RootIOError(f"compiler not found: '{compiler}' ({exc})") from exc
    except subprocess.TimeoutExpired as exc:
        raise RootIOError(
            f"rootio compile timed out after {timeout:.0f}s: {' '.join(cmd)}"
        ) from exc
    dt = time.monotonic() - t0
    if p.returncode != 0:
        tail = "\n".join((p.stderr or p.stdout or "").splitlines()[-40:])
        raise RootIOError(
            f"rootio compile failed (rc={p.returncode}) after {dt:.2f}s:\n{tail}\n"
            f"command: {' '.join(cmd)}"
        )
    if not target_tmp.is_file() or target_tmp.stat().st_size == 0:
        raise RootIOError(f"compiler succeeded but output {target_tmp} is missing/empty")
    return dt, cmd


def _elf_summary(elf: dict) -> dict:
    if not elf:
        return {}
    return {
        "parser": elf.get("parser"),
        "build_id": elf.get("build_id"),
        "needed": list(elf.get("needed") or []),
        "soname": elf.get("soname"),
        "rpath": list(elf.get("rpath") or []),
        "runpath": list(elf.get("runpath") or []),
        "machine": elf.get("machine"),
        "type": elf.get("type"),
    }


def _admit_external_so(so_path: str, info: dict, abi_info: dict, libcore: dict, key: str, env: dict) -> dict:
    """CTPWA_ROOTIO_SO：必须通过全部准入校验；失败直接拒绝（不回退缓存/重编）。"""
    if not os.path.isfile(so_path):
        raise AdmissionError(f"CTPWA_ROOTIO_SO does not exist or is not a file: {so_path}")
    failures = []
    # sidecar build.json（若与 .so 同目录存在）核对身份；没有 sidecar 时允许仅靠 1-4 运行时校验
    sidecar = Path(so_path).parent / "build.json"
    sidecar_meta = _read_json(sidecar) if sidecar.is_file() else None
    if isinstance(sidecar_meta, dict):
        if sidecar_meta.get("key") and sidecar_meta.get("key") != key:
            failures.append(
                f"sidecar {sidecar} key '{sidecar_meta.get('key')}' does not match current cache key '{key}' "
                "(artifact built for a different rootio/ROOT identity)"
            )
        if sidecar_meta.get("so_sha256"):
            try:
                if sidecar_meta["so_sha256"] != _sha256_file(so_path):
                    failures.append(f"sidecar {sidecar} so_sha256 does not match {so_path}")
            except OSError as exc:
                failures.append(f"cannot hash {so_path}: {exc}")
    static = static_admit(so_path, info, abi_info, libcore, env=env)
    failures.extend(static["failures"])
    if not failures:
        sc = self_check_so(
            so_path, info["version"], info["prefix"], info["libdir"], env=env, use_memo=True
        )
        if not sc.get("ok"):
            failures.append(
                f"clean self-check failed: {sc.get('error') or 'unknown error'}"
            )
    if failures:
        raise AdmissionError(
            f"CTPWA_ROOTIO_SO rejected ({so_path}); refusing to use it: "
            + "; ".join(failures)
        )
    return {"so_path": so_path, "cache_hit": False, "compile_seconds": 0.0, "meta": sidecar_meta}


def _ensure_cached(
    info: dict,
    source: dict,
    abi_info: dict,
    libcore: dict,
    key: str,
    key_payload: dict,
    cache_root: Path,
    compiler: str,
    comp_ver: str,
    libs=DEFAULT_LIBS,
    *,
    env=None,
    force: bool = False,
    lock_timeout: float = 120.0,
) -> dict:
    """构建/命中缓存：暖缓存自检在锁外（memoized）；死缓存按双检锁重建一次。"""
    env = dict(os.environ if env is None else env)
    if lock_timeout is None:
        lock_timeout = _env_float(env, "CTPWA_ROOTIO_LOCK_TIMEOUT", 120.0)
    _ensure_cache_dirs(cache_root)
    key_dir = cache_root / key
    so_path = key_dir / "_rootio.so"
    meta_path = key_dir / "build.json"
    lock_path = cache_root / "locks" / f"{key}.lock"

    bad_identity = None
    # ---- 暖缓存快速路径（无锁；静态校验 + 干净环境子进程自检）----
    if not force:
        meta = _read_json(meta_path)
        if _cache_meta_valid(meta, key, so_path, info, abi_info, libcore):
            static = static_admit(so_path, info, abi_info, libcore, env=env)
            if static["ok"]:
                sc = self_check_so(
                    so_path, info["version"], info["prefix"], info["libdir"], env=env, use_memo=True
                )
                if sc.get("ok"):
                    return {
                        "so_path": str(so_path),
                        "cache_hit": True,
                        "compile_seconds": 0.0,
                        "meta": meta,
                        "rebuilt_stale": False,
                    }
                bad_identity = _meta_identity(meta)
                _log(
                    f"cached rootio self-check failed for {so_path}; will rebuild: "
                    f"{sc.get('error') or 'unknown error'}"
                )
            else:
                bad_identity = _meta_identity(meta)
                _log(
                    f"cached rootio failed admission checks for {so_path}; will rebuild: "
                    + "; ".join(static["failures"])
                )
        elif meta is not None or so_path.exists():
            # 元数据不完整/损坏/文件不匹配：按坏缓存处理
            bad_identity = _meta_identity(meta)

    # ---- 写锁：双重检查 + （必要时）清理坏缓存并重编 ----
    lock_fd = _acquire_lock(lock_path, timeout=lock_timeout)
    try:
        meta_now = _read_json(meta_path)
        if not force and _cache_meta_valid(meta_now, key, so_path, info, abi_info, libcore):
            ident_now = _meta_identity(meta_now)
            if bad_identity is None or ident_now != bad_identity:
                static = static_admit(so_path, info, abi_info, libcore, env=env)
                if static["ok"]:
                    # 冷启动时其他进程已构建完成，或坏缓存已被其他进程修好：直接采用，不重复重建
                    return {
                        "so_path": str(so_path),
                        "cache_hit": True,
                        "compile_seconds": 0.0,
                        "meta": meta_now,
                        "rebuilt_stale": False,
                    }

        # 清理旧/坏产物，避免半成品残留
        for p in (so_path, meta_path):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        key_dir.mkdir(parents=True, exist_ok=True)

        tmp_so = key_dir / f".rootio.{os.getpid()}.{secrets.token_hex(4)}.tmp.so"
        compile_seconds = 0.0
        try:
            compile_seconds, cmd = _compile_rootio(
                info, source["cpp"], tmp_so, compiler, libs=libs, env=env
            )
            static = static_admit(tmp_so, info, abi_info, libcore, env=env)
            if not static["ok"]:
                raise AdmissionError(
                    "freshly built rootio failed admission checks: "
                    + "; ".join(static["failures"])
                )
            sc = self_check_so(
                tmp_so,
                info["version"],
                info["prefix"],
                info["libdir"],
                env=env,
                use_memo=False,
            )
            if not sc.get("ok"):
                raise RootIOError(
                    "freshly built rootio failed clean self-check: "
                    f"{sc.get('error') or 'unknown error'}"
                )
            so_sha = _sha256_file(tmp_so)
            so_size = tmp_so.stat().st_size
            os.replace(tmp_so, so_path)  # 原子发布：不原地覆写已映射 inode
        except Exception:
            try:
                tmp_so.unlink()
            except OSError:
                pass
            for leftover in key_dir.glob("*.tmp.so"):
                try:
                    leftover.unlink()
                except OSError:
                    pass
            for p in (so_path, meta_path):
                try:
                    p.unlink()
                except OSError:
                    pass
            raise

        meta = {
            "key": key,
            "key_payload": key_payload,
            "so_path": str(so_path),
            "so_sha256": so_sha,
            "so_size": so_size,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "compile_seconds": round(compile_seconds, 3),
            "compiler": compiler,
            "compiler_version": comp_ver,
            "libs": list(libs),
            "compile_command": cmd,
            "cflags": info["cflags"],
            "abi": {
                "abi_version": abi_info["abi_version"],
                "abi_major": abi_info["abi_major"],
                "protocol_version": abi_info.get("protocol_version", PROTOCOL_VERSION),
            },
            "root": {
                "version": info["version"],
                "prefix": info["prefix"],
                "prefix_real": info["prefix_real"],
                "incdir": info["incdir"],
                "incdir_real": info["incdir_real"],
                "libdir": info["libdir"],
                "libdir_real": info["libdir_real"],
                "root_config": info["root_config"],
                "source": info["source"],
                "cflags": info["cflags"],
            },
            "libcore": libcore,
            "elf": _elf_summary(static["elf"]),
            "admission": {
                "ok": True,
                "checks": static["checks"],
            },
            "self_checked": True,
            "self_check": {
                "ok": True,
                "build_version": sc.get("root_build_version"),
                "runtime_version": sc.get("root_runtime_version"),
                "libcore_path": sc.get("libcore_path"),
                "elapsed_seconds": sc.get("elapsed_seconds"),
            },
        }
        _write_json_atomic(meta_path, meta)
        return {
            "so_path": str(so_path),
            "cache_hit": False,
            "compile_seconds": compile_seconds,
            "meta": meta,
            "rebuilt_stale": bad_identity is not None,
        }
    finally:
        _release_lock(lock_fd)


# ---------------------------------------------------------------------------
# ensure_rootio / mode / descriptor
# ---------------------------------------------------------------------------


def resolve_mode(mode=None, env=None) -> str:
    env = dict(os.environ if env is None else env)
    if mode is None or str(mode).strip() == "":
        mode = env.get("CTPWA_ROOTIO_MODE") or "helper"
    m = str(mode).strip().lower()
    if m == "auto":
        m = "helper"
    if m not in ("helper", "inprocess"):
        raise RootIOError(f"unsupported rootio mode '{mode}' (expected helper or inprocess)")
    return m


def _probe_failure_message(probe: dict) -> str:
    head = (
        f"inprocess probe failed (stage={probe.get('stage')}, "
        f"returncode={probe.get('returncode')}): {probe.get('error') or 'unknown error'}"
    )
    pre = probe.get("preloaded") or []
    if pre:
        head += f"; reproduced parent libs ({len(pre)}): " + ", ".join(os.path.basename(p) for p in pre[:12])
        if len(pre) > 12:
            head += f", ... (+{len(pre) - 12})"
    tail = (probe.get("probe_stderr_tail") or "").strip()
    if tail:
        head += f"; probe stderr tail: {tail[-1200:]}"
    head += (
        "; refusing inprocess (never let the parent dlopen rootio); "
        "use the default helper mode or fix the host/ROOT ABI mismatch"
    )
    return head


def _ensure_impl(
    root_config=None,
    cache_dir=None,
    mode=None,
    parent_pid=None,
    force: bool = False,
    *,
    env=None,
    probe_only: bool = False,
    libs=DEFAULT_LIBS,
    lock_timeout: float = 120.0,
) -> dict:
    env = dict(os.environ if env is None else env)
    mode_norm = resolve_mode(mode, env)
    if probe_only and mode_norm != "inprocess":
        raise RootIOError("--probe-only requires --mode inprocess")

    info = discover_root_config(root_config, env=env)
    source = rootio_source_paths()
    abi_info = read_abi_info(source["dir"], allow_fallback=False)
    if int(abi_info["abi_major"]) != EXPECTED_ABI_MAJOR:
        raise RootIOError(
            f"rootio source ABI major {abi_info['abi_major']} ('{abi_info['abi_version']}') "
            f"is not supported by this runtime (expected major {EXPECTED_ABI_MAJOR})"
        )
    libcore = libcore_identity(info["libdir"], env=env)
    compiler = env.get("CTPWA_ROOTIO_COMPILER") or DEFAULT_COMPILER
    comp_ver = compiler_version(compiler, env=env)
    key_info = compute_cache_key(info, source, abi_info, libcore, compiler, comp_ver, libs=libs)
    key = key_info["cache_key"]
    cache_root = cache_root_dir(cache_dir, env)

    external_so = (env.get("CTPWA_ROOTIO_SO") or "").strip()
    if external_so:
        so_path_abs = os.path.abspath(os.path.expanduser(external_so))
        art = _admit_external_so(so_path_abs, info, abi_info, libcore, key, env)
        cache_hit = False
        compile_seconds = 0.0
    else:
        if mode_norm == "helper":
            _ensure_cache_dirs(cache_root)  # helper 编译/日志目录需要可写缓存
        art = _ensure_cached(
            info,
            source,
            abi_info,
            libcore,
            key,
            key_info["payload"],
            cache_root,
            compiler,
            comp_ver,
            libs=libs,
            env=env,
            force=force,
            lock_timeout=lock_timeout,
        )
        cache_hit = bool(art["cache_hit"])
        compile_seconds = float(art["compile_seconds"])

    helper_log_dir = str(cache_root / "logs")
    helper_path = ""
    if mode_norm == "helper":
        helper_path = find_helper_binary(cache_dir=cache_root, compile_if_missing=True, env=env) or ""
        if not helper_path:
            raise RootIOError(
                "ctpwa-rootio-helper binary not found and could not be built; "
                "set CTPWA_ROOTIO_HELPER or install the helper binary"
            )
    else:
        # inprocess 模式：helper_path 仅作参考信息，不强制编译 helper
        helper_path = find_helper_binary(cache_dir=cache_root, compile_if_missing=False, env=env) or ""

    desc = {
        "so_path": str(art["so_path"]),
        "root_prefix": info["prefix"],
        "root_libdir": info["libdir"],
        "root_version": info["version"],
        "abi_version": abi_info["abi_version"],
        "abi_major": int(abi_info["abi_major"]),
        "protocol_version": int(abi_info.get("protocol_version", PROTOCOL_VERSION)),
        "cache_key": key,
        "cache_hit": cache_hit,
        "compile_seconds": round(compile_seconds, 3),
        "helper_path": helper_path,
        "helper_log_dir": helper_log_dir,
        "mode": mode_norm,
    }

    probe = None
    if mode_norm == "inprocess":
        ppid = int(parent_pid) if parent_pid is not None else int(os.getppid())
        probe = run_inprocess_probe(
            desc["so_path"], info, ppid, expected_root_version=info["version"], env=env
        )
        if not probe.get("ok") and not probe_only:
            raise RootIOError(_probe_failure_message(probe))
    return {"desc": desc, "probe": probe, "root_info": info, "abi_info": abi_info, "key": key}


def ensure_rootio(
    root_config=None,
    cache_dir=None,
    mode=None,
    parent_pid=None,
    force: bool = False,
    *,
    env=None,
    libs=DEFAULT_LIBS,
    lock_timeout: float = 120.0,
) -> dict:
    """构建/定位 rootio 并返回 descriptor（与 CLI --ensure 同逻辑；失败抛 RootIOError）。"""
    return _ensure_impl(
        root_config=root_config,
        cache_dir=cache_dir,
        mode=mode,
        parent_pid=parent_pid,
        force=force,
        env=env,
        probe_only=False,
        libs=libs,
        lock_timeout=lock_timeout,
    )["desc"]


# ---------------------------------------------------------------------------
# helper 二进制定位 / 按需编译
# ---------------------------------------------------------------------------

_HELPER_SIG_KEYS = ("helper_main_sha256", "protocol_header_sha256", "abi_header_sha256")


def _helper_source_paths(env=None):
    """定位 helper_main.cpp 与其 include 根（rootio/RootIOProtocol.h 所在目录）。"""
    env = dict(os.environ if env is None else env)
    roots = []
    env_root = env.get("CTPWA_ROOTIO_REPO_ROOT")
    if env_root:
        roots.append(Path(env_root))
    roots.extend([_REPO_ROOT, _PKG_DIR.parent, _PKG_DIR])
    # 向上找若干层，兼容从源码树内任意子目录加载 runtime 的场景
    p = _PKG_DIR
    for _ in range(5):
        roots.append(p)
        p = p.parent
    seen = set()
    for root in roots:
        try:
            root = Path(root).resolve()
        except OSError:
            continue
        if root in seen:
            continue
        seen.add(root)
        src = root / "src" / "rootio" / "helper_main.cpp"
        inc = root / "include"
        if src.is_file() and (inc / "rootio" / "RootIOProtocol.h").is_file():
            return src, inc
    return None, None


def _helper_files_for_sha(env=None):
    src, inc = _helper_source_paths(env=env)
    files = {}
    if src is not None:
        files["helper_main_sha256"] = _sha256_file(src)
    proto = inc / "rootio" / "RootIOProtocol.h" if inc is not None else None
    if proto is not None and proto.is_file():
        files["protocol_header_sha256"] = _sha256_file(proto)
    abi = _PKG_DIR / "rootio_src" / "rootio_abi.h"
    if abi.is_file():
        files["abi_header_sha256"] = _sha256_file(abi)
    return files


def _helper_candidate_paths(env: dict, cache_root: Path):
    out = []
    explicit = env.get("CTPWA_ROOTIO_HELPER")
    if explicit:
        out.append((os.path.abspath(os.path.expanduser(explicit)), "CTPWA_ROOTIO_HELPER"))
    out.extend(
        [
            (str(_PKG_DIR / "bin" / "ctpwa-rootio-helper"), "pkg:bin/ctpwa-rootio-helper"),
            (str(_PKG_DIR / "ctpwa-rootio-helper"), "pkg:ctpwa-rootio-helper"),
            (str(_REPO_ROOT / "build" / "rootio_helper" / "ctpwa-rootio-helper"), "repo:build/rootio_helper"),
        ]
    )
    which = shutil.which("ctpwa-rootio-helper", path=env.get("PATH", ""))
    if which:
        out.append((os.path.abspath(which), "PATH"))
    out.append((str(cache_root / "helper" / "ctpwa-rootio-helper"), "cache:helper"))
    return out


def _is_executable_file(path) -> bool:
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def find_helper_binary(compile_if_missing: bool = True, cache_dir=None, env=None):
    """定位 ctpwa-rootio-helper 可执行文件；缺失时按需编译到 <cache>/helper/。

    返回绝对路径；compile_if_missing=False 且找不到时返回 None。
    显式 CTPWA_ROOTIO_HELPER 无效时直接报错（严格，不静默回退）。
    """
    env = dict(os.environ if env is None else env)
    cache_root = cache_root_dir(cache_dir, env)
    explicit = env.get("CTPWA_ROOTIO_HELPER")
    if explicit:
        p = os.path.abspath(os.path.expanduser(explicit))
        if _is_executable_file(p):
            return p
        raise RootIOError(
            f"CTPWA_ROOTIO_HELPER is set but not an executable file: {p}"
        )
    cache_helper = str(cache_root / "helper" / "ctpwa-rootio-helper")
    for path, _label in _helper_candidate_paths(env, cache_root):
        if path == cache_helper:
            continue  # 缓存产物需要按源码签名校验后复用/重建
        if _is_executable_file(path):
            return path
    # 缓存 helper：源码/协议头/ABI 头/编译器未变则复用
    src, inc = _helper_source_paths(env=env)
    compiler = env.get("CTPWA_ROOTIO_COMPILER") or DEFAULT_COMPILER
    expected_sig = _helper_files_for_sha(env=env)
    if src is not None:
        expected_sig["compiler_version"] = compiler_version(compiler, env=env)
    meta = _read_json(Path(cache_root / "helper" / "build.json"))
    cache_ok = (
        _is_executable_file(cache_helper)
        and isinstance(meta, dict)
        and meta.get("signature") == expected_sig
        and bool(expected_sig)
    )
    if cache_ok:
        return cache_helper
    if not compile_if_missing:
        if _is_executable_file(cache_helper):
            return cache_helper
        return None
    if src is None:
        raise RootIOError(
            "ctpwa-rootio-helper binary not found and helper sources are unavailable "
            "(expected <repo>/src/rootio/helper_main.cpp and include/rootio/RootIOProtocol.h); "
            "set CTPWA_ROOTIO_HELPER to a prebuilt helper binary"
        )
    inc = inc  # type: ignore[assignment]
    _ensure_cache_dirs(cache_root)
    helper_dir = cache_root / "helper"
    helper_dir.mkdir(parents=True, exist_ok=True)
    target = Path(cache_helper)
    lock_path = cache_root / "locks" / "helper.lock"
    lock_fd = _acquire_lock(lock_path, timeout=180.0)
    try:
        # 双重检查：等待锁期间可能已被其他进程编译好
        meta_now = _read_json(helper_dir / "build.json")
        if _is_executable_file(target) and isinstance(meta_now, dict) and meta_now.get("signature") == expected_sig:
            return str(target)
        tmp = helper_dir / f".ctpwa-rootio-helper.{os.getpid()}.{secrets.token_hex(4)}.tmp"
        cmd = [
            compiler,
            "-std=c++17",
            "-O2",
            "-pthread",
            "-I" + str(inc),
            str(src),
            "-o",
            str(tmp),
            "-ldl",
        ]
        timeout = _env_float(env, "CTPWA_ROOTIO_BUILD_TIMEOUT", 300.0)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        except FileNotFoundError as exc:
            raise RootIOError(f"compiler not found while building helper: '{compiler}' ({exc})") from exc
        except subprocess.TimeoutExpired as exc:
            raise RootIOError(f"helper compile timed out after {timeout:.0f}s: {' '.join(cmd)}") from exc
        if p.returncode != 0:
            try:
                tmp.unlink()
            except OSError:
                pass
            tail = "\n".join((p.stderr or p.stdout or "").splitlines()[-30:])
            raise RootIOError(
                f"helper compile failed (rc={p.returncode}):\n{tail}\ncommand: {' '.join(cmd)}"
            )
        if not tmp.is_file() or tmp.stat().st_size == 0:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise RootIOError("helper compiler succeeded but output is missing/empty")
        os.chmod(tmp, 0o755)
        os.replace(tmp, target)
        meta = {
            "signature": expected_sig,
            "source": str(src),
            "include_dir": str(inc),
            "compiler": compiler,
            "compile_command": cmd,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "sha256": _sha256_file(target),
            "size": target.stat().st_size,
        }
        _write_json_atomic(helper_dir / "build.json", meta)
        return str(target)
    finally:
        _release_lock(lock_fd)


# ---------------------------------------------------------------------------
# helper 启动 / 环境 / 清理
# ---------------------------------------------------------------------------

_HELPERS: list = []
_ATEXIT_INSTALLED = False


def _register_helper(entry: dict) -> None:
    global _ATEXIT_INSTALLED
    _HELPERS.append(entry)
    if not _ATEXIT_INSTALLED:
        atexit.register(_atexit_cleanup)
        _ATEXIT_INSTALLED = True


def _helper_extra_cli_args(env: dict) -> list:
    """把测试/调优环境变量透传给 helper（干净环境下 helper 读不到宿主 env）。"""
    extra = []
    mf = env.get("CTPWA_ROOTIO_MAX_FRAME_BYTES")
    if mf:
        extra += ["--max-frame-bytes", str(mf)]
    io_t = env.get("CTPWA_ROOTIO_IO_TIMEOUT")
    if io_t:
        extra += ["--io-timeout", str(io_t)]
    return extra


def clean_root_env(root_prefix: str, root_libdir: str, base_env=None, tmpdir=None) -> dict:
    """构造 helper 的干净目标 ROOT 环境。

    - ROOTSYS=root_prefix；LD_LIBRARY_PATH=root_libdir（不继承宿主 LD_LIBRARY_PATH）；
    - 删除 LD_PRELOAD / ROOT_INCLUDE_PATH / LD_AUDIT / PYTHONPATH / CTPWA_*；
    - 只保留 PATH/HOME/TMPDIR/LANG/LC_*/TZ/USER/LOGNAME/SHELL 等最小变量。
    """
    base = os.environ if base_env is None else base_env
    env = {}
    for key in (
        "PATH",
        "HOME",
        "TMPDIR",
        "TMP",
        "TEMP",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "LC_MESSAGES",
        "LC_NUMERIC",
        "LC_TIME",
        "TZ",
        "USER",
        "LOGNAME",
        "SHELL",
    ):
        val = base.get(key)
        if val:
            env[key] = val
    if "PATH" not in env:
        env["PATH"] = "/usr/local/bin:/usr/bin:/bin"
    if "HOME" not in env:
        env["HOME"] = "/tmp"
    if tmpdir:
        env["TMPDIR"] = tmpdir
    elif "TMPDIR" not in env:
        env["TMPDIR"] = "/tmp"
    env["ROOTSYS"] = root_prefix
    env["LD_LIBRARY_PATH"] = root_libdir
    return env


def _resolve_helper_for_launch(desc: dict, env: dict) -> tuple:
    cache_root = cache_root_dir(None, env)
    helper = desc.get("helper_path") or ""
    if _is_executable_file(helper):
        return helper, cache_root
    helper = find_helper_binary(cache_dir=cache_root, compile_if_missing=True, env=env)
    if not helper:
        raise RootIOError("launch_helper: ctpwa-rootio-helper not found and could not be built")
    return helper, cache_root


def _log_dir_for_launch(desc: dict, log_dir, cache_root: Path) -> str:
    d = log_dir or desc.get("helper_log_dir") or str(cache_root / "logs")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError as exc:
        raise RootIOError(f"launch_helper: cannot create helper log dir '{d}': {exc}") from exc
    return str(d)


def _validate_launch_desc(desc: dict, parent_pid) -> tuple:
    if not isinstance(desc, dict):
        raise RootIOError("launch_helper: descriptor must be a dict")
    so_path = str(desc.get("so_path") or "")
    root_prefix = str(desc.get("root_prefix") or "")
    root_libdir = str(desc.get("root_libdir") or "")
    if not so_path or not os.path.isfile(so_path):
        raise RootIOError(f"launch_helper: rootio .so not found: {so_path!r}")
    if not root_prefix or not root_libdir:
        raise RootIOError("launch_helper: descriptor missing root_prefix/root_libdir")
    try:
        ppid = int(parent_pid)
    except (TypeError, ValueError) as exc:
        raise RootIOError(f"launch_helper: invalid parent_pid {parent_pid!r}") from exc
    if ppid <= 0:
        raise RootIOError(f"launch_helper: invalid parent_pid {ppid} (must be > 0)")
    return so_path, root_prefix, root_libdir, ppid


def launch_helper(desc: dict, parent_pid: int, log_dir=None, *, env=None) -> dict:
    """用 socketpair+fd 模式启动常驻 helper（干净目标 ROOT 环境）。

    返回 {"endpoint": "fd:<n>", "helper_log": <abs path>, "helper_pid": <int>,
          "helper_path": <str>, "parent_pid": <int>, "so_path": <str>}。
    父端 fd 的 ownership 交给调用方（C++ facade 接管后负责关闭）；Python 不做 close。
    """
    env = dict(os.environ if env is None else env)
    so_path, root_prefix, root_libdir, ppid = _validate_launch_desc(desc, parent_pid)
    helper, cache_root = _resolve_helper_for_launch(desc, env)
    log_dir_abs = _log_dir_for_launch(desc, log_dir, cache_root)
    log_path = os.path.join(log_dir_abs, f"helper-{ppid}-{secrets.token_hex(4)}.log")
    child_env = clean_root_env(root_prefix, root_libdir, env, tmpdir=_safe_tmpdir(cache_root, env))
    extra = _helper_extra_cli_args(env)

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    log_f = None
    proc = None
    try:
        log_f = open(log_path, "wb")
        child_fd = child_sock.fileno()
        cmd = [
            helper,
            "--rootio-so",
            so_path,
            "--parent-pid",
            str(ppid),
            "--fd",
            str(child_fd),
            "--log-file",
            log_path,
            *extra,
        ]
        proc = subprocess.Popen(
            cmd,
            pass_fds=(child_fd,),
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            close_fds=True,
            env=child_env,
        )
    except Exception as exc:  # noqa: BLE001
        try:
            parent_sock.close()
        except OSError:
            pass
        try:
            child_sock.close()
        except OSError:
            pass
        if log_f is not None:
            try:
                log_f.close()
            except OSError:
                pass
        raise RootIOError(f"launch_helper: failed to spawn helper '{helper}': {exc}") from exc
    finally:
        try:
            child_sock.close()
        except OSError:
            pass
        if log_f is not None:
            try:
                log_f.close()
            except OSError:
                pass

    # 早期死亡检测：helper 立刻退出说明参数/环境/dlopen 有错，尽早给出 log 尾部
    time.sleep(0.05)
    if proc.poll() is not None:
        try:
            parent_sock.close()
        except OSError:
            pass
        tail = _read_log_tail(log_path)
        raise RootIOError(
            f"launch_helper: helper exited immediately (rc={proc.returncode}); "
            f"log {log_path}:\n{tail}"
        )

    fd = parent_sock.fileno()
    try:
        os.set_inheritable(fd, False)  # 不泄漏给后续 exec 的子进程；C++ 在同进程内接管
    except OSError:
        pass
    endpoint = f"fd:{fd}"
    entry = {
        "kind": "fd",
        "proc": proc,
        "helper_pid": proc.pid,
        "helper_log": log_path,
        "log_dir": log_dir_abs,
        "endpoint": endpoint,
        "parent_pid": ppid,
        "so_path": so_path,
        "fd": fd,
        "helper_path": helper,
        "started": time.time(),
    }
    _register_helper(entry)
    parent_sock.detach()  # fd ownership 交给调用方/C++ facade
    return {
        "endpoint": endpoint,
        "helper_log": log_path,
        "helper_pid": proc.pid,
        "helper_path": helper,
        "parent_pid": ppid,
        "so_path": so_path,
    }


def launch_helper_uds(
    desc: dict,
    parent_pid: int,
    uds_dir=None,
    log_dir=None,
    *,
    env=None,
    ready_timeout: float = 15.0,
) -> dict:
    """以 --uds 模式启动 helper（供纯 C++ harness / 测试用）；返回 endpoint="uds:<path>"。"""
    env = dict(os.environ if env is None else env)
    so_path, root_prefix, root_libdir, ppid = _validate_launch_desc(desc, parent_pid)
    helper, cache_root = _resolve_helper_for_launch(desc, env)
    log_dir_abs = _log_dir_for_launch(desc, log_dir, cache_root)
    own_uds_dir = False
    if uds_dir is None:
        base = _safe_tmpdir(cache_root, env)
        uds_dir = tempfile.mkdtemp(prefix="ctpwa-rootio-", dir=base)
        own_uds_dir = True
    else:
        try:
            os.makedirs(uds_dir, exist_ok=True)
        except OSError as exc:
            raise RootIOError(f"launch_helper_uds: cannot create uds dir '{uds_dir}': {exc}") from exc
    try:
        os.chmod(uds_dir, 0o700)
    except OSError:
        pass
    sock_path = os.path.join(uds_dir, "rootio.sock")
    if os.path.exists(sock_path):
        raise RootIOError(
            f"launch_helper_uds: socket path already exists (stale socket refused): {sock_path}"
        )
    log_path = os.path.join(log_dir_abs, f"helper-{ppid}-{secrets.token_hex(4)}.log")
    child_env = clean_root_env(root_prefix, root_libdir, env, tmpdir=_safe_tmpdir(cache_root, env))
    extra = _helper_extra_cli_args(env)
    cmd = [
        helper,
        "--rootio-so",
        so_path,
        "--parent-pid",
        str(ppid),
        "--uds",
        sock_path,
        "--log-file",
        log_path,
        *extra,
    ]
    log_f = None
    proc = None
    try:
        log_f = open(log_path, "wb")
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=log_f,
            close_fds=True,
            env=child_env,
        )
    except Exception as exc:  # noqa: BLE001
        if log_f is not None:
            try:
                log_f.close()
            except OSError:
                pass
        if own_uds_dir:
            try:
                os.rmdir(uds_dir)
            except OSError:
                pass
        raise RootIOError(f"launch_helper_uds: failed to spawn helper '{helper}': {exc}") from exc
    finally:
        if log_f is not None:
            try:
                log_f.close()
            except OSError:
                pass

    deadline = time.monotonic() + ready_timeout
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = _read_log_tail(log_path)
            raise RootIOError(
                f"launch_helper_uds: helper exited before becoming ready (rc={proc.returncode}); "
                f"log {log_path}:\n{tail}"
            )
        if os.path.exists(sock_path):
            ready = True
            break
        time.sleep(0.01)
    if not ready:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        raise RootIOError(
            f"launch_helper_uds: helper did not create UDS socket {sock_path} within "
            f"{ready_timeout:.1f}s; log {log_path}:\n{_read_log_tail(log_path)}"
        )
    endpoint = f"uds:{sock_path}"
    entry = {
        "kind": "uds",
        "proc": proc,
        "helper_pid": proc.pid,
        "helper_log": log_path,
        "log_dir": log_dir_abs,
        "endpoint": endpoint,
        "parent_pid": ppid,
        "so_path": so_path,
        "helper_path": helper,
        "socket_path": sock_path,
        "uds_dir": uds_dir,
        "own_uds_dir": own_uds_dir,
        "started": time.time(),
    }
    _register_helper(entry)
    return {
        "endpoint": endpoint,
        "socket_path": sock_path,
        "uds_dir": uds_dir,
        "helper_log": log_path,
        "helper_pid": proc.pid,
        "helper_path": helper,
        "parent_pid": ppid,
        "so_path": so_path,
    }


def _find_helper_entry(helper_info) -> dict:
    if isinstance(helper_info, dict):
        pid = helper_info.get("helper_pid")
        ep = helper_info.get("endpoint")
        for entry in _HELPERS:
            if pid is not None and entry.get("helper_pid") == pid:
                return entry
            if ep is not None and entry.get("endpoint") == ep:
                return entry
        return {}
    if isinstance(helper_info, int):
        for entry in _HELPERS:
            if entry.get("helper_pid") == helper_info:
                return entry
    return {}


def wait_helper_exit(helper_info, timeout: float = 5.0):
    """等待 helper 退出并返回退出码（超时返回 None）；退出后清理 UDS 残留与注册项。"""
    entry = _find_helper_entry(helper_info)
    proc = entry.get("proc") if entry else None
    if proc is None:
        return None
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    if entry.get("kind") == "uds":
        try:
            os.unlink(entry["socket_path"])
        except OSError:
            pass
        if entry.get("own_uds_dir"):
            try:
                os.rmdir(entry["uds_dir"])
            except OSError:
                pass
    try:
        _HELPERS.remove(entry)
    except ValueError:
        pass
    return code


def stop_helper(helper_info, timeout: float = 5.0):
    """尽力优雅停止 helper（SIGTERM -> 等待 -> SIGKILL），清理 UDS 残留；返回退出码。"""
    entry = _find_helper_entry(helper_info)
    code = None
    if entry:
        proc = entry.get("proc")
        if proc is not None:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
            code = proc.returncode
        if entry.get("kind") == "uds":
            try:
                os.unlink(entry["socket_path"])
            except OSError:
                pass
            if entry.get("own_uds_dir"):
                try:
                    os.rmdir(entry["uds_dir"])
                except OSError:
                    pass
        try:
            _HELPERS.remove(entry)
        except ValueError:
            pass
    return code


def _prune_logs(log_dir: str, keep: int = 32, max_age_days: float = 7.0) -> None:
    try:
        logs = sorted(
            Path(log_dir).glob("helper-*.log"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        return
    active = set()
    for entry in _HELPERS:
        proc = entry.get("proc")
        if proc is not None and proc.poll() is None:
            active.add(os.path.abspath(entry.get("helper_log", "")))
    now = time.time()
    for idx, p in enumerate(logs):
        try:
            st = p.stat()
        except OSError:
            continue
        if os.path.abspath(str(p)) in active:
            continue
        if idx >= keep or (now - st.st_mtime) > max_age_days * 86400.0:
            try:
                p.unlink()
            except OSError:
                pass


def _atexit_cleanup() -> None:
    log_dirs = set()
    for entry in list(_HELPERS):
        proc = entry.get("proc")
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001
            pass
        if entry.get("kind") == "uds":
            try:
                os.unlink(entry["socket_path"])
            except OSError:
                pass
            if entry.get("own_uds_dir"):
                try:
                    os.rmdir(entry["uds_dir"])
                except OSError:
                    pass
        if entry.get("log_dir"):
            log_dirs.add(entry["log_dir"])
    # 不在 atexit 里关闭 fd 模式父端 fd：其 ownership 已交给 C++（或随进程退出由 OS 关闭）。
    for d in log_dirs:
        try:
            _prune_logs(d)
        except Exception:  # noqa: BLE001
            pass
    _HELPERS.clear()


# ---------------------------------------------------------------------------
# plan / 输出格式 / CLI
# ---------------------------------------------------------------------------


def build_plan(root_config=None, cache_dir=None, mode=None, env=None) -> dict:
    """--print-plan：root 发现、cache key、编译命令预览（不编译、不创建缓存目录）。"""
    env = dict(os.environ if env is None else env)
    info = discover_root_config(root_config, env=env)
    source = rootio_source_paths()
    abi_info = read_abi_info(source["dir"], allow_fallback=False)
    libcore = libcore_identity(info["libdir"], env=env)
    compiler = env.get("CTPWA_ROOTIO_COMPILER") or DEFAULT_COMPILER
    comp_ver = compiler_version(compiler, env=env)
    key_info = compute_cache_key(info, source, abi_info, libcore, compiler, comp_ver)
    cache_root = cache_root_dir(cache_dir, env)
    target_so = str(cache_root / key_info["cache_key"] / "_rootio.so")
    cmd = compile_command(info, source["cpp"], target_so, compiler)
    return {
        "mode": resolve_mode(mode, env),
        "root_prefix": info["prefix"],
        "root_prefix_real": info["prefix_real"],
        "root_libdir": info["libdir"],
        "root_libdir_real": info["libdir_real"],
        "root_incdir": info["incdir"],
        "root_incdir_real": info["incdir_real"],
        "root_version": info["version"],
        "root_config": info["root_config"],
        "root_config_source": info["source"],
        "root_cflags": info["cflags"],
        "libs": list(DEFAULT_LIBS),
        "abi_version": abi_info["abi_version"],
        "abi_major": int(abi_info["abi_major"]),
        "protocol_version": int(abi_info.get("protocol_version", PROTOCOL_VERSION)),
        "compiler": compiler,
        "compiler_version": comp_ver,
        "cache_dir": str(cache_root),
        "cache_key": key_info["cache_key"],
        "target_so": target_so,
        "rpath": info["libdir"],
        "rootio_cpp": source["cpp"],
        "rootio_abi_header": source["header"],
        "libcore": libcore,
        "external_so": env.get("CTPWA_ROOTIO_SO") or "",
        "compile_command": cmd,
    }


def _render_tsv_items(items) -> str:
    lines = []
    for key, value in items:
        if isinstance(value, bool):
            val = "true" if value else "false"
        elif isinstance(value, float):
            val = f"{value:.3f}"
        elif isinstance(value, (dict, list, tuple)):
            val = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            val = "" if value is None else str(value)
        lines.append(f"{key}\t{val}")
    return "\n".join(lines) + "\n"


def render_descriptor(desc: dict, fmt: str = "json") -> str:
    """descriptor 输出：JSON 对象或 key<TAB>value 行（字段固定 13 个）。"""
    ordered = {k: desc.get(k) for k in DESCRIPTOR_FIELDS}
    if fmt == "tsv":
        items = []
        for k in DESCRIPTOR_FIELDS:
            v = ordered.get(k)
            if k == "compile_seconds":
                v = f"{float(v or 0.0):.3f}"
            items.append((k, v))
        # compile_seconds 已在上面格式化为字符串；其余 bool/int 交给 _render_tsv_items
        return _render_tsv_items(items)
    return json.dumps(ordered, ensure_ascii=False, indent=2) + "\n"


def render_plan(plan: dict, fmt: str = "json") -> str:
    if fmt == "tsv":
        return _render_tsv_items(list(plan.items()))
    return json.dumps(plan, ensure_ascii=False, indent=2) + "\n"


def _cli_self_check(args) -> int:
    so = args.self_check_so
    expect_version = args.expect_version or ""
    if not expect_version:
        sys.stderr.write("ERROR: --self-check-so requires --expect-version V\n")
        return 2
    root_prefix = args.root_prefix or ""
    root_libdir = args.root_libdir or ""
    # 产物自检在最小 C++ helper 的干净环境中执行（不经宿主 Python ctypes）：
    # 见 self_check_so 的 P0 说明。--probe-run 仍走 Python 真实环境探针。
    result = self_check_so(
        so,
        expect_version,
        root_prefix,
        root_libdir,
        use_memo=False,
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0 if result.get("ok") else 1


def _cli_probe_run(args) -> int:
    missing = []
    if not args.so:
        missing.append("--so")
    if not args.root_prefix:
        missing.append("--root-prefix")
    if not args.root_libdir:
        missing.append("--root-libdir")
    if missing:
        sys.stderr.write(f"ERROR: --probe-run requires {' '.join(missing)}\n")
        return 2
    result = run_so_checks(
        args.so,
        args.expect_version or "",
        args.root_prefix,
        args.root_libdir,
        mode="probe",
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="ctpwa-rootio-runtime",
        description=(
            "CTPWA rootio v2 runtime: discover ROOT, build/cache/admit rootio.so, "
            "run clean self-checks and inprocess environment probes, launch helper."
        ),
    )
    ap.add_argument("--ensure", action="store_true", help="ensure rootio.so and print descriptor")
    ap.add_argument("--print-plan", action="store_true", help="print discovery/cache/cache-key plan (no build)")
    ap.add_argument("--probe-run", action="store_true", help="internal: run real-environment probe in this process")
    ap.add_argument("--self-check-so", metavar="SO", default="", help="internal: clean-env self-check of a rootio.so")
    ap.add_argument("--version", action="store_true", help="print runtime version and exit")
    ap.add_argument("--format", choices=("json", "tsv"), default=None, help="descriptor/plan output format (default json)")
    ap.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--mode", choices=("helper", "inprocess"), default=None, help="execution mode (default helper; env CTPWA_ROOTIO_MODE)")
    ap.add_argument("--parent-pid", type=int, default=None, help="main process pid (required for inprocess probe; default os.getppid())")
    ap.add_argument("--root-config", default=None, help="explicit root-config path (strict; no fallback)")
    ap.add_argument("--cache-dir", default=None, help="rootio cache directory (default $CTPWA_ROOTIO_CACHE or ~/.cache/ctpwa/rootio)")
    ap.add_argument("--force", action="store_true", help="force rebuild even if cache is valid")
    ap.add_argument("--probe-only", action="store_true", help="with --ensure --mode inprocess: print probe JSON only")
    # internal flags for --probe-run / --self-check-so
    ap.add_argument("--so", default="", help=argparse.SUPPRESS)
    ap.add_argument("--root-prefix", default="", help=argparse.SUPPRESS)
    ap.add_argument("--root-libdir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--expect-version", default="", help=argparse.SUPPRESS)
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.version:
        sys.stdout.write(_version_string() + "\n")
        return 0
    if args.self_check_so:
        return _cli_self_check(args)
    if args.probe_run:
        return _cli_probe_run(args)

    fmt = "tsv" if (args.format == "tsv" or (args.json and args.format is None)) else "json"
    if args.format == "json":
        fmt = "json"
    if args.json and args.format is None:
        fmt = "json"

    subcommands = [args.ensure, args.print_plan]
    if sum(1 for x in subcommands if x) != 1:
        sys.stderr.write("ERROR: exactly one of --ensure or --print-plan is required\n")
        ap.print_usage(sys.stderr)
        return 2
    if args.probe_only and not args.ensure:
        sys.stderr.write("ERROR: --probe-only requires --ensure --mode inprocess\n")
        return 2
    if args.parent_pid is not None and args.parent_pid <= 0:
        sys.stderr.write(f"ERROR: --parent-pid must be a positive pid (got {args.parent_pid})\n")
        return 2
    try:
        if args.print_plan:
            plan = build_plan(
                root_config=args.root_config,
                cache_dir=args.cache_dir,
                mode=args.mode,
            )
            sys.stdout.write(render_plan(plan, fmt))
            return 0

        # --ensure
        env = dict(os.environ)
        resolved_mode = resolve_mode(args.mode, env)
        if args.probe_only and resolved_mode != "inprocess":
            sys.stderr.write("ERROR: --probe-only requires --mode inprocess\n")
            return 2
        res = _ensure_impl(
            root_config=args.root_config,
            cache_dir=args.cache_dir,
            mode=args.mode,
            parent_pid=args.parent_pid,
            force=args.force,
            env=env,
            probe_only=args.probe_only,
        )
        if args.probe_only:
            probe = res.get("probe")
            if probe is None:
                sys.stderr.write("ERROR: probe result unavailable\n")
                return 1
            sys.stdout.write(json.dumps(probe, ensure_ascii=False) + "\n")
            return 0 if probe.get("ok") else 1
        sys.stdout.write(render_descriptor(res["desc"], fmt))
        return 0
    except RootIOError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
