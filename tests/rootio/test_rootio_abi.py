#!/usr/bin/env python3
"""rootio v2 C ABI test suite (ctypes + uproot readback).

Covers every function declared in ctpwa/rootio_src/rootio_abi.h:
  * ABI/version/libCore-path/health check;
  * reader open/entries/read_tlv_block/read_double/close (mixed numeric leaf
    types, T**-pattern TLorentzVector tree, interleaved calls, error codes);
  * write_mc_events (T** TLorentzVector ml pattern, optional weight, zero
    events, uproot readback, failure injection);
  * rootio_result_* (legends, saved_weight variants incl. zero-event layouts,
    axis labels, TH1F/TH2F y-fast layout and float quantization, TMatrixD
    row-major, integrals, RECREATE/UPDATE modes, single-writer + gDirectory
    isolation, write/close failure detection incl. RLIMIT_FSIZE);
  * rootio_tgen_* (2..18 daughters, seed=0 mapping, set_seed, cached wtmax,
    cross-batch reproducibility, n=0 semantics, diagnostics, destroy).

Run standalone:
    python3 tests/rootio/test_rootio_abi.py
or against another ROOT (builds a separate cached .so):
    CTPWA_ROOT_CONFIG=tmp/rootio_autobuild/envs/root642/bin/root-config \
        python3 tests/rootio/test_rootio_abi.py
Prebuilt DSO override: CTPWA_ROOTIO_TEST_SO=/path/_rootio.so.
The .so and fixture helper are cached under build/rootio_work/abi_test/root<ver>/.

Under pytest this file exposes a single test (`test_rootio_abi_suite`) that
runs the full suite in a child process so loading libCore/Cling does not leak
into the pytest process.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

try:
    import uproot
except Exception as exc:  # pragma: no cover - environment guard
    uproot = None
    _UPROOT_IMPORT_ERROR = exc
else:
    _UPROOT_IMPORT_ERROR = None

HERE = Path(__file__).resolve()
REPO_ROOT = HERE.parents[2]
ROOTIO_SRC = REPO_ROOT / "ctpwa" / "rootio_src" / "rootio.cpp"

# ---------------------------------------------------------------------------
# ctypes primitives
# ---------------------------------------------------------------------------

c_p = ctypes.c_char_p
c_sz = ctypes.c_size_t
c_int = ctypes.c_int
c_ll = ctypes.c_longlong
c_d = ctypes.c_double
c_u64 = ctypes.c_uint64
c_void = ctypes.c_void_p
c_void_p = c_void  # compatibility alias used throughout the tests
P_D = ctypes.POINTER(c_d)
P_LL = ctypes.POINTER(c_ll)
P_INT = ctypes.POINTER(c_int)
P_U64 = ctypes.POINTER(c_u64)
P_VOID = ctypes.POINTER(c_void)
P_CSTR = ctypes.POINTER(c_p)

# Error codes from rootio_abi.h
EINVAL = -1
EIO = -2
ENOTFOUND = -3
ETYPE = -4
EWRITE = -5
ERUNTIME = -6
EABI = -7
OK = 0

MAX_FINAL_STATES = 18
ABI_VERSION = "rootio-abi/2.0"
ABI_MAJOR = 2


class SavedWeight(ctypes.Structure):
    """ctypes mirror of `rootio_saved_weight` in rootio_abi.h."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("tree_title", c_p),
        ("n_events", c_ll),
        ("total_weight", P_D),
        ("n_partials", c_int),
        ("partial_branch_names", P_CSTR),
        ("partials", P_D),
        ("n_pairs", c_int),
        ("pair_branch_names", P_CSTR),
        ("pair_weights", P_D),
        ("n_mom", c_int),
        ("mom_names", P_CSTR),
        ("momenta", P_D),
    ]


assert ctypes.sizeof(SavedWeight) == 104, "unexpected rootio_saved_weight layout"


def _b(value) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    return str(value).encode("utf-8")


def _dec(buf) -> str:
    if buf is None:
        return ""
    val = buf.value if hasattr(buf, "value") else buf
    if val is None:
        return ""
    return val.decode("utf-8", errors="replace") if isinstance(val, bytes) else str(val)


def _cstr_array_keep(names, keep):
    if names is None:
        return None
    arr = (c_p * len(names))()
    for i, name in enumerate(names):
        if name is None:
            arr[i] = None
        else:
            b = _b(name)
            keep.append(b)
            arr[i] = b
    keep.append(arr)
    return arr


def _as_f64(value):
    if value is None:
        return None
    return np.ascontiguousarray(value, dtype=np.float64)


class SavedWeightArgs:
    """Builds a rootio_saved_weight plus stable backing buffers."""

    def __init__(
        self,
        tree_title="fitting result weights",
        n_events=0,
        total_weight=None,
        partial_branch_names=None,
        partials=None,
        pair_branch_names=None,
        pair_weights=None,
        mom_names=None,
        momenta=None,
        *,
        struct_size=None,
        flags=0,
        n_partials=None,
        n_pairs=None,
        n_mom=None,
        force_null_total=False,
        force_null_partials=False,
        force_null_pair_weights=False,
        force_null_momenta=False,
    ):
        self._keep = []
        self.tree_title_bytes = None if tree_title is None else _b(tree_title)
        if self.tree_title_bytes is not None:
            self._keep.append(self.tree_title_bytes)
        self.total = _as_f64(total_weight)
        self.partials = _as_f64(partials)
        self.pair_weights = _as_f64(pair_weights)
        self.momenta = _as_f64(momenta)
        for arr in (self.total, self.partials, self.pair_weights, self.momenta):
            if arr is not None:
                self._keep.append(arr)
        self.pnames = _cstr_array_keep(partial_branch_names, self._keep)
        self.prnames = _cstr_array_keep(pair_branch_names, self._keep)
        self.mnames = _cstr_array_keep(mom_names, self._keep)

        sw = SavedWeight()
        sw.struct_size = ctypes.sizeof(SavedWeight) if struct_size is None else struct_size
        sw.flags = flags
        sw.tree_title = self.tree_title_bytes
        sw.n_events = int(n_events)
        sw.total_weight = (
            None
            if (force_null_total or self.total is None)
            else self.total.ctypes.data_as(P_D)
        )
        sw.n_partials = (
            (len(partial_branch_names) if partial_branch_names is not None else 0)
            if n_partials is None
            else int(n_partials)
        )
        sw.partial_branch_names = self.pnames
        sw.partials = (
            None
            if (force_null_partials or self.partials is None)
            else self.partials.ctypes.data_as(P_D)
        )
        sw.n_pairs = (
            (len(pair_branch_names) if pair_branch_names is not None else 0)
            if n_pairs is None
            else int(n_pairs)
        )
        sw.pair_branch_names = self.prnames
        sw.pair_weights = (
            None
            if (force_null_pair_weights or self.pair_weights is None)
            else self.pair_weights.ctypes.data_as(P_D)
        )
        sw.n_mom = (
            (len(mom_names) if mom_names is not None else 0)
            if n_mom is None
            else int(n_mom)
        )
        sw.mom_names = self.mnames
        sw.momenta = (
            None
            if (force_null_momenta or self.momenta is None)
            else self.momenta.ctypes.data_as(P_D)
        )
        self.sw = sw

    def ptr(self):
        return ctypes.byref(self.sw)


class Rio:
    """Thin ctypes wrapper around the rootio v2 C ABI."""

    def __init__(self, so_path: Path):
        self.so_path = str(so_path)
        self.lib = ctypes.CDLL(self.so_path, mode=getattr(os, "RTLD_NOW", 2))
        L = self.lib
        L.rootio_abi_version.restype = c_p
        L.rootio_abi_major.restype = c_int
        L.rootio_root_build_version.restype = c_p
        L.rootio_runtime_root_version.restype = c_p
        L.rootio_runtime_libcore_path.argtypes = [c_p, c_sz, c_p, c_sz]
        L.rootio_runtime_libcore_path.restype = c_int
        L.rootio_check.argtypes = [c_p, c_sz]
        L.rootio_check.restype = c_int

        L.rootio_reader_open.argtypes = [c_p, c_p, P_VOID, c_p, c_sz]
        L.rootio_reader_open.restype = c_int
        L.rootio_reader_entries.argtypes = [c_void, P_LL, c_p, c_sz]
        L.rootio_reader_entries.restype = c_int
        L.rootio_reader_read_tlv_block.argtypes = [
            c_void, P_CSTR, c_int, c_ll, c_ll, P_D, c_p, c_sz
        ]
        L.rootio_reader_read_tlv_block.restype = c_int
        L.rootio_reader_read_double.argtypes = [c_void, c_p, c_ll, c_ll, P_D, c_p, c_sz]
        L.rootio_reader_read_double.restype = c_int
        L.rootio_reader_close.argtypes = [P_VOID]
        L.rootio_reader_close.restype = None

        L.rootio_write_mc_events.argtypes = [
            c_p, c_p, c_p, P_CSTR, c_int, c_ll, P_D, P_D, c_p, c_sz
        ]
        L.rootio_write_mc_events.restype = c_int

        L.rootio_result_open.argtypes = [c_p, c_p, P_VOID, c_p, c_sz]
        L.rootio_result_open.restype = c_int
        L.rootio_result_close.argtypes = [P_VOID, c_p, c_sz]
        L.rootio_result_close.restype = c_int
        L.rootio_result_write_legends.argtypes = [c_void, P_CSTR, c_int, c_p, c_sz]
        L.rootio_result_write_legends.restype = c_int
        L.rootio_result_write_saved_weight.argtypes = [
            c_void, ctypes.POINTER(SavedWeight), c_p, c_sz
        ]
        L.rootio_result_write_saved_weight.restype = c_int
        L.rootio_result_write_axis_labels.argtypes = [c_void, c_p, c_p, c_p, c_p, c_sz]
        L.rootio_result_write_axis_labels.restype = c_int
        L.rootio_result_write_hist1.argtypes = [
            c_void, c_p, c_p, c_int, c_d, c_d, P_D, c_p, c_sz
        ]
        L.rootio_result_write_hist1.restype = c_int
        L.rootio_result_write_hist2.argtypes = [
            c_void, c_p, c_p, c_int, c_d, c_d, c_int, c_d, c_d, P_D, c_p, c_sz
        ]
        L.rootio_result_write_hist2.restype = c_int
        L.rootio_result_write_matrix.argtypes = [c_void, c_p, c_int, P_D, c_p, c_sz]
        L.rootio_result_write_matrix.restype = c_int
        L.rootio_result_write_integrals.argtypes = [
            c_void, c_d, c_d, c_d, c_d, c_int, c_p, c_sz
        ]
        L.rootio_result_write_integrals.restype = c_int

        L.rootio_tgen_create.argtypes = [c_d, P_D, c_int, c_u64, P_VOID, c_p, c_sz]
        L.rootio_tgen_create.restype = c_int
        L.rootio_tgen_set_seed.argtypes = [c_void, c_u64, c_p, c_sz]
        L.rootio_tgen_set_seed.restype = c_int
        L.rootio_tgen_weight_max.argtypes = [c_void, P_D, c_p, c_sz]
        L.rootio_tgen_weight_max.restype = c_int
        L.rootio_tgen_generate.argtypes = [c_void, c_ll, P_D, P_D, P_LL, c_p, c_sz]
        L.rootio_tgen_generate.restype = c_int
        L.rootio_tgen_diagnostics.argtypes = [c_void, P_INT, P_INT, P_U64, c_p, c_sz]
        L.rootio_tgen_diagnostics.restype = c_int
        L.rootio_tgen_destroy.argtypes = [P_VOID]
        L.rootio_tgen_destroy.restype = None

    @staticmethod
    def eb(n: int = 4096):
        return ctypes.create_string_buffer(n), n

    # ---- version / diagnostics ----
    def versions(self):
        return {
            "abi": self.lib.rootio_abi_version().decode(),
            "abi_major": int(self.lib.rootio_abi_major()),
            "build": self.lib.rootio_root_build_version().decode(),
            "runtime": self.lib.rootio_runtime_root_version().decode(),
        }

    def check(self):
        e, n = self.eb()
        rc = self.lib.rootio_check(e, n)
        return rc, _dec(e)

    def libcore_path(self, cap=1024):
        buf = ctypes.create_string_buffer(max(1, int(cap)))
        e, n = self.eb()
        rc = self.lib.rootio_runtime_libcore_path(buf, cap, e, n)
        return rc, (buf.value.decode() if rc == 0 else ""), _dec(e)

    # ---- reader ----
    def reader_open(self, path, tree):
        h = c_void_p()
        e, n = self.eb()
        rc = self.lib.rootio_reader_open(_b(path), _b(tree), ctypes.byref(h), e, n)
        return rc, (h if rc == 0 else None), _dec(e)

    def reader_entries(self, h):
        entries = c_ll()
        e, n = self.eb()
        rc = self.lib.rootio_reader_entries(h, ctypes.byref(entries), e, n)
        return rc, int(entries.value), _dec(e)

    def reader_read_tlv(self, h, branches, offset, count, out, n_branches=None):
        e, n = self.eb()
        if branches is None:
            arr = None
        else:
            vals = [None if b is None else _b(b) for b in branches]
            arr = (c_p * len(vals))(*vals)
        if n_branches is None:
            n_branches = 0 if branches is None else len(branches)
        out_ptr = None if out is None else out.ctypes.data_as(P_D)
        rc = self.lib.rootio_reader_read_tlv_block(
            h, arr, n_branches, offset, count, out_ptr, e, n
        )
        return rc, _dec(e)

    def reader_read_double(self, h, branch, offset, count, out):
        e, n = self.eb()
        out_ptr = None if out is None else out.ctypes.data_as(P_D)
        rc = self.lib.rootio_reader_read_double(
            h, _b(branch), offset, count, out_ptr, e, n
        )
        return rc, _dec(e)

    def reader_close(self, h):
        self.lib.rootio_reader_close(ctypes.byref(h))

    # ---- mc writer ----
    def write_mc(self, path, tree_name, tree_title, branches, n_events, momenta, weights):
        e, n = self.eb()
        if branches is None:
            barr, nb = None, 0
        else:
            vals = [None if b is None else _b(b) for b in branches]
            barr = (c_p * len(vals))(*vals)
            nb = len(branches)
        m = _as_f64(momenta)
        w = _as_f64(weights)
        mptr = None if m is None else m.ctypes.data_as(P_D)
        wptr = None if w is None else w.ctypes.data_as(P_D)
        rc = self.lib.rootio_write_mc_events(
            _b(path), _b(tree_name), None if tree_title is None else _b(tree_title),
            barr, nb, n_events, mptr, wptr, e, n
        )
        return rc, _dec(e)

    # ---- result ----
    def result_open(self, path, mode=None):
        h = c_void_p()
        e, n = self.eb()
        rc = self.lib.rootio_result_open(
            _b(path), None if mode is None else _b(mode), ctypes.byref(h), e, n
        )
        return rc, (h if rc == 0 else None), _dec(e)

    def result_close(self, h):
        e, n = self.eb()
        rc = self.lib.rootio_result_close(ctypes.byref(h), e, n)
        return rc, _dec(e)

    def write_legends(self, h, legends):
        e, n = self.eb()
        if legends is None:
            arr, count = None, 0
        else:
            vals = [None if s is None else _b(s) for s in legends]
            arr = (c_p * len(vals))(*vals)
            count = len(legends)
        rc = self.lib.rootio_result_write_legends(h, arr, count, e, n)
        return rc, _dec(e)

    def write_saved_weight(self, h, sw_args: SavedWeightArgs | None):
        e, n = self.eb()
        ptr = None if sw_args is None else sw_args.ptr()
        rc = self.lib.rootio_result_write_saved_weight(h, ptr, e, n)
        return rc, _dec(e)

    def write_axis_labels(self, h, dir_name, xlabel, ylabel):
        e, n = self.eb()
        rc = self.lib.rootio_result_write_axis_labels(
            h, _b(dir_name), _b(xlabel), _b(ylabel), e, n
        )
        return rc, _dec(e)

    def write_hist1(self, h, dir_name, name, nbins, lo, hi, contents):
        e, n = self.eb()
        c = _as_f64(contents)
        ptr = None if c is None else c.ctypes.data_as(P_D)
        rc = self.lib.rootio_result_write_hist1(
            h, _b(dir_name), _b(name), nbins, lo, hi, ptr, e, n
        )
        return rc, _dec(e)

    def write_hist2(self, h, dir_name, name, nx, lox, hix, ny, loy, hiy, contents):
        e, n = self.eb()
        c = _as_f64(contents)
        ptr = None if c is None else c.ctypes.data_as(P_D)
        rc = self.lib.rootio_result_write_hist2(
            h, _b(dir_name), _b(name), nx, lox, hix, ny, loy, hiy, ptr, e, n
        )
        return rc, _dec(e)

    def write_matrix(self, h, name, dim, values):
        e, ecap = self.eb()
        v = _as_f64(values)
        ptr = None if v is None else v.ctypes.data_as(P_D)
        rc = self.lib.rootio_result_write_matrix(h, _b(name), dim, ptr, e, ecap)
        return rc, _dec(e)

    def write_integrals(self, h, n_rec, w_rec, n_gen, w_gen, n_partials):
        e, n = self.eb()
        rc = self.lib.rootio_result_write_integrals(
            h, n_rec, w_rec, n_gen, w_gen, n_partials, e, n
        )
        return rc, _dec(e)

    # ---- tgen ----
    def tgen_create(self, mother_mass, masses, seed):
        h = c_void_p()
        e, n = self.eb()
        m = None if masses is None else _as_f64(masses)
        mptr = None if m is None else m.ctypes.data_as(P_D)
        nm = 0 if masses is None else len(masses)
        rc = self.lib.rootio_tgen_create(
            mother_mass, mptr, nm, seed, ctypes.byref(h), e, n
        )
        return rc, (h if rc == 0 else None), _dec(e)

    def tgen_set_seed(self, h, seed):
        e, n = self.eb()
        rc = self.lib.rootio_tgen_set_seed(h, seed, e, n)
        return rc, _dec(e)

    def tgen_weight_max(self, h):
        val = c_d()
        e, n = self.eb()
        rc = self.lib.rootio_tgen_weight_max(h, ctypes.byref(val), e, n)
        return rc, float(val.value), _dec(e)

    def tgen_generate(self, h, n_events, nf):
        e, n = self.eb()
        if n_events > 0:
            moms = np.zeros((n_events, nf, 4), dtype=np.float64)
            weights = np.zeros(n_events, dtype=np.float64)
            mptr = moms.ctypes.data_as(P_D)
            wptr = weights.ctypes.data_as(P_D)
        else:
            moms = weights = None
            mptr = wptr = None
        trials = c_ll()
        rc = self.lib.rootio_tgen_generate(
            h, n_events, mptr, wptr, ctypes.byref(trials), e, n
        )
        return rc, moms, weights, int(trials.value), _dec(e)

    def tgen_diagnostics(self, h):
        sw, rs, rc_ = c_int(), c_int(), c_u64()
        e, n = self.eb()
        rc = self.lib.rootio_tgen_diagnostics(
            h, ctypes.byref(sw), ctypes.byref(rs), ctypes.byref(rc_), e, n
        )
        return rc, int(sw.value), int(rs.value), int(rc_.value), _dec(e)

    def tgen_destroy(self, h):
        self.lib.rootio_tgen_destroy(ctypes.byref(h))


# ---------------------------------------------------------------------------
# Build / environment helpers
# ---------------------------------------------------------------------------

_STATE = None
_FIXTURE = None


def _run(cmd, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _discover_root():
    explicit = os.environ.get("CTPWA_ROOT_CONFIG")
    rc_path = explicit or shutil.which("root-config")
    if not rc_path:
        rotsys = os.environ.get("ROOTSYS", "")
        cand = os.path.join(rotsys, "bin", "root-config")
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            rc_path = cand
    if not rc_path:
        raise RuntimeError(
            "root-config not found (set CTPWA_ROOT_CONFIG or PATH)"
        )
    rc_path = os.path.abspath(rc_path)
    info = {"root_config": rc_path}
    for key, flag in (
        ("version", "--version"),
        ("prefix", "--prefix"),
        ("incdir", "--incdir"),
        ("libdir", "--libdir"),
        ("cflags", "--cflags"),
    ):
        p = _run([rc_path, flag], timeout=30)
        if p.returncode != 0:
            raise RuntimeError(f"{rc_path} {flag} failed: {p.stderr.strip()}")
        info[key] = p.stdout.strip()
    info["libdir_real"] = os.path.realpath(info["libdir"])
    info["cflags_tokens"] = shlex.split(info["cflags"])
    return info


def _configure_root_env(info):
    """Bind ROOT lazy loading (Cling/plugins) to the target install."""
    os.environ["ROOTSYS"] = info["prefix"]
    libdir_abs = os.path.abspath(info["libdir"])
    old = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [
        p for p in old.split(os.pathsep)
        if p and os.path.abspath(p) != libdir_abs
    ]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([info["libdir"], *parts])
    os.environ.pop("ROOT_INCLUDE_PATH", None)


def _compile_rootio(info, build_dir: Path):
    override = os.environ.get("CTPWA_ROOTIO_TEST_SO")
    if override:
        so = Path(override).resolve()
        if not so.is_file():
            raise RuntimeError(f"CTPWA_ROOTIO_TEST_SO does not exist: {so}")
        return so, "prebuilt"
    so = build_dir / "_rootio.so"
    src_mtime = ROOTIO_SRC.stat().st_mtime
    rebuild = (
        os.environ.get("CTPWA_ROOTIO_TEST_REBUILD") == "1"
        or not so.is_file()
        or so.stat().st_mtime < src_mtime
    )
    if not rebuild:
        return so, "cached"
    tmp = build_dir / f"._rootio.{os.getpid()}.tmp.so"
    cxx = os.environ.get("CXX") or "g++"
    cmd = [
        cxx, "-O2", "-fPIC", "-shared", str(ROOTIO_SRC),
        *info["cflags_tokens"],
        "-L" + info["libdir"],
        "-lCore", "-lRIO", "-lTree", "-lHist", "-lMatrix", "-lPhysics",
        "-lMathCore", "-ldl", "-Wl,-z,defs",
        f"-Wl,--disable-new-dtags,-rpath,{info['libdir']}",
        "-o", str(tmp),
    ]
    try:
        p = _run(cmd, timeout=300)
        if p.returncode != 0:
            raise RuntimeError(
                "rootio.cpp compile failed:\n"
                + "\n".join((p.stderr or p.stdout or "").splitlines()[-40:])
            )
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError("rootio compile produced no output")
        os.replace(tmp, so)
    finally:
        tmp.unlink(missing_ok=True)
    return so, "compiled"


def _ensure_state():
    global _STATE
    if _STATE is not None:
        return _STATE
    if uproot is None:
        raise RuntimeError(f"uproot is required for readback tests: {_UPROOT_IMPORT_ERROR}")
    info = _discover_root()
    _configure_root_env(info)
    build_dir = (
        REPO_ROOT / "build" / "rootio_work" / "abi_test"
        / f"root{info['version']}"
    )
    build_dir.mkdir(parents=True, exist_ok=True)
    so, how = _compile_rootio(info, build_dir)
    rio = Rio(so)
    tmpdir = Path(tempfile.mkdtemp(prefix=f"run_{os.getpid()}_", dir=str(build_dir)))
    _STATE = {
        "info": info,
        "build_dir": build_dir,
        "so": so,
        "so_how": how,
        "rio": rio,
        "tmpdir": tmpdir,
    }
    return _STATE


def _rio() -> Rio:
    return _ensure_state()["rio"]


def _tmp(name: str) -> Path:
    return _ensure_state()["tmpdir"] / name


# ---------------------------------------------------------------------------
# C++ fixture helper: ROOT-written mixed-leaf tree + legacy T** TLV tree.
# (uproot-written TTree files are not readable by ROOT 6.40's TFile::Get, so
# the fixture is generated with ROOT itself.)
# ---------------------------------------------------------------------------

FIXTURE_SRC = r"""
#include <TFile.h>
#include <TTree.h>
#include <TLorentzVector.h>
#include <cstdio>
#include <vector>

static int write_mixed(const char* path)
{
    TFile f(path, "RECREATE");
    if (f.IsZombie()) { std::fprintf(stderr, "cannot create %s\n", path); return 1; }
    TTree t("events", "mixed numeric leaves");
    double wd = 0; float wf = 0; int wi = 0; unsigned int wu = 0;
    long long wl = 0; short ws = 0; char wb = 0; bool wo = false;
    float arr[3] = {0, 0, 0}; char name[32] = "hello";
    t.Branch("weight", &wd, "weight/D");
    t.Branch("wf", &wf, "wf/F");
    t.Branch("wi", &wi, "wi/I");
    t.Branch("wu", &wu, "wu/i");
    t.Branch("wl", &wl, "wl/L");
    t.Branch("ws", &ws, "ws/S");
    t.Branch("wb", &wb, "wb/B");
    t.Branch("wo", &wo, "wo/O");
    t.Branch("arr", arr, "arr[3]/F");
    t.Branch("name", name, "name/C");
    for (int i = 0; i < 3; ++i) {
        wd = 0.5 + 0.25 * i;
        wf = 1.5f + i;
        wi = 10 + i;
        wu = 100u + static_cast<unsigned int>(i);
        wl = 1000 + i;
        ws = static_cast<short>(20 + i);
        wb = static_cast<char>(30 + i);
        wo = (i % 2 == 0);
        arr[0] = static_cast<float>(i);
        arr[1] = static_cast<float>(i) + 0.5f;
        arr[2] = static_cast<float>(i) + 0.25f;
        t.Fill();
    }
    t.Write();
    f.Close();
    return 0;
}

static int write_legacy_tlv(const char* path)
{
    TFile f(path, "RECREATE");
    if (f.IsZombie()) { std::fprintf(stderr, "cannot create %s\n", path); return 1; }
    TTree t("mc", "ctpwa DIYMC phase-space sample");
    const char* names[3] = {"pi+", "pi-", "pi0"};
    std::vector<TLorentzVector> lv(3);
    std::vector<TLorentzVector*> lvp(3);
    for (int a = 0; a < 3; ++a) {
        lvp[static_cast<std::size_t>(a)] = &lv[static_cast<std::size_t>(a)];
        t.Branch(names[a], "TLorentzVector", &lvp[static_cast<std::size_t>(a)]);
    }
    double w = 1.0;
    t.Branch("weight", &w, "weight/D");
    for (int i = 0; i < 3; ++i) {
        for (int a = 0; a < 3; ++a) {
            lv[static_cast<std::size_t>(a)].SetPxPyPzE(
                0.1 * (i + a + 1), 0.2 * (i + 1), -0.1 * (a + 1),
                2.0 + i + 0.5 * a);
        }
        w = 0.5 + i;
        t.Fill();
    }
    t.Write();
    f.Close();
    return 0;
}

int main(int argc, char** argv)
{
    if (argc != 3) {
        std::fprintf(stderr, "usage: fixture <mixed.root> <legacy_tlv.root>\n");
        return 2;
    }
    int rc = write_mixed(argv[1]);
    if (rc != 0) return rc;
    return write_legacy_tlv(argv[2]);
}
"""


def _fixture():
    """Compile/run the ROOT fixture helper once; return (mixed, legacy_tlv)."""
    global _FIXTURE
    if _FIXTURE is not None:
        return _FIXTURE
    st = _ensure_state()
    info = st["info"]
    build_dir = st["build_dir"]
    src_path = build_dir / "fixture_rootio_abi.cpp"
    exe_path = build_dir / "fixture_rootio_abi"
    src_text = FIXTURE_SRC.lstrip()
    needs = (
        not exe_path.is_file()
        or not src_path.is_file()
        or src_path.read_text() != src_text
        or exe_path.stat().st_mtime < src_path.stat().st_mtime
    )
    if needs:
        src_path.write_text(src_text)
        cxx = os.environ.get("CXX") or "g++"
        cmd = [
            cxx, "-O2", str(src_path), *info["cflags_tokens"],
            "-L" + info["libdir"],
            "-lCore", "-lRIO", "-lTree", "-lHist", "-lMatrix", "-lPhysics",
            "-lMathCore", "-ldl", f"-Wl,-rpath,{info['libdir']}",
            "-o", str(exe_path),
        ]
        p = _run(cmd, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(
                "fixture compile failed:\n"
                + "\n".join((p.stderr or p.stdout or "").splitlines()[-30:])
            )
    mixed = _tmp("fixture_mixed.root")
    legacy = _tmp("fixture_legacy_tlv.root")
    p = _run([str(exe_path), str(mixed), str(legacy)], timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"fixture generation failed: {p.stderr or p.stdout}")
    _FIXTURE = (mixed, legacy)
    return _FIXTURE


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------

def _assert_ok(rc, err, what):
    if rc != 0:
        raise AssertionError(f"{what}: expected OK, got rc={rc}, err={err!r}")


def _assert_err(rc, err, code, what, contains=()):
    if rc != code:
        raise AssertionError(f"{what}: expected rc={code}, got rc={rc}, err={err!r}")
    if not err:
        raise AssertionError(f"{what}: expected non-empty error text for rc={rc}")
    for needle in contains:
        if needle not in err:
            raise AssertionError(
                f"{what}: error text {err!r} does not contain {needle!r}"
            )


def _uproot_open(path):
    return uproot.open(str(path))


def _tlv_components(obj):
    m = obj.all_members
    p = m["fP"].all_members
    return np.array([m["fE"], p["fX"], p["fY"], p["fZ"]], dtype=np.float64)


def _matrix_values(f, name):
    obj = f[name]
    if obj.classname != "TMatrixT<double>":
        raise AssertionError(f"{name}: class is {obj.classname}")
    mem = obj.all_members
    nrows = int(mem["fNrows"])
    ncols = int(mem["fNcols"])
    return nrows, ncols, np.asarray(mem["fElements"], dtype=np.float64)


def _legends_values(f, tree="legends"):
    tree_obj = f[tree]
    arr = tree_obj["legend"].array(library="np")
    return [list(x) for x in arr]


def _read_hist1(f, path):
    obj = f[path]
    if obj.classname != "TH1F":
        raise AssertionError(f"{path}: class is {obj.classname}")
    return obj, np.asarray(obj.axis().edges(), dtype=np.float64), np.asarray(
        obj.values(), dtype=np.float64
    )


def _read_hist2(f, path):
    obj = f[path]
    if obj.classname != "TH2F":
        raise AssertionError(f"{path}: class is {obj.classname}")
    return (
        obj,
        np.asarray(obj.axis(0).edges(), dtype=np.float64),
        np.asarray(obj.axis(1).edges(), dtype=np.float64),
        np.asarray(obj.values(), dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def _test_versions_health_and_libcore_path():
    st = _ensure_state()
    info, rio = st["info"], st["rio"]
    v = rio.versions()
    assert v["abi"] == ABI_VERSION, v
    assert v["abi_major"] == ABI_MAJOR, v
    assert v["build"] == info["version"], (v, info["version"])
    assert v["runtime"] == info["version"], (v, info["version"])

    # libCore path resolves into the target ROOT libdir.
    rc, libcore, err = rio.libcore_path(1024)
    _assert_ok(rc, err, "runtime_libcore_path")
    assert libcore and os.path.isabs(libcore), libcore
    assert os.path.basename(libcore).startswith("libCore.so"), libcore
    assert os.path.realpath(os.path.dirname(libcore)) == info["libdir_real"], (
        libcore, info["libdir_real"]
    )

    # Exact-size buffer works; one byte short fails with EINVAL.
    rc, libcore2, err = rio.libcore_path(len(libcore) + 1)
    _assert_ok(rc, err, "libcore exact fit")
    assert libcore2 == libcore
    rc, _, err = rio.libcore_path(len(libcore))
    _assert_err(rc, err, EINVAL, "libcore buffer too small", contains=("too small",))
    e, n = rio.eb()
    rc = rio.lib.rootio_runtime_libcore_path(None, 0, e, n)
    _assert_err(rc, _dec(e), EINVAL, "libcore null buffer")

    # rootio_check succeeds, clears a dirty error buffer, and is repeatable.
    e, n = rio.eb()
    e.value = b"stale"
    rc = rio.lib.rootio_check(e, n)
    _assert_ok(rc, _dec(e), "rootio_check")
    assert _dec(e) == "", _dec(e)
    rc, err = rio.check()
    _assert_ok(rc, err, "rootio_check repeat")
    assert rio.lib.rootio_check(None, 0) == OK


def _test_reader_open_errors_and_close_idempotency():
    rio = _rio()
    assert rio.lib.rootio_reader_open.argtypes is not None
    mixed, _ = _fixture()

    # Invalid arguments.
    e, n = rio.eb()
    rc = rio.lib.rootio_reader_open(_b(str(mixed)), b"events", None, e, n)
    _assert_err(rc, _dec(e), EINVAL, "reader_open null out")
    e, n = rio.eb()
    rc = rio.lib.rootio_reader_open(None, b"events", ctypes.byref(c_void_p()), e, n)
    _assert_err(rc, _dec(e), EINVAL, "reader_open null path")
    e, n = rio.eb()
    rc = rio.lib.rootio_reader_open(b"", b"events", ctypes.byref(c_void_p()), e, n)
    _assert_err(rc, _dec(e), EINVAL, "reader_open empty path")

    # Missing file -> EIO (per ABI task semantics).
    rc, h, err = rio.reader_open(_tmp("does_not_exist.root"), "events")
    _assert_err(rc, err, EIO, "reader_open missing file", contains=("does_not_exist.root",))
    assert h is None

    # Missing tree -> ENOTFOUND.
    rc, h, err = rio.reader_open(mixed, "no_such_tree")
    _assert_err(rc, err, ENOTFOUND, "reader_open missing tree", contains=("no_such_tree",))
    assert h is None

    # Empty tree name -> ENOTFOUND.
    for empty in ("", None):
        e, n = rio.eb()
        out = c_void_p(123)
        rc = rio.lib.rootio_reader_open(
            _b(str(mixed)), _b(empty), ctypes.byref(out), e, n
        )
        _assert_err(rc, _dec(e), ENOTFOUND, "reader_open empty tree")
        assert out.value is None

    # Directory path -> EIO.
    rc, h, err = rio.reader_open(_tmp(""), "events")
    _assert_err(rc, err, EIO, "reader_open directory path")
    assert h is None

    # Object exists but is not a TTree -> ETYPE.
    rpath = _tmp("reader_non_tree.root")
    rc, rh, err = rio.result_open(rpath, "RECREATE")
    _assert_ok(rc, err, "result_open for non-tree")
    rc, err = rio.write_matrix(rh, "matobj", 2, np.array([1.0, 2.0, 3.0, 4.0]))
    _assert_ok(rc, err, "write_matrix for non-tree")
    rc, err = rio.result_close(rh)
    _assert_ok(rc, err, "result_close for non-tree")
    rc, h, err = rio.reader_open(rpath, "matobj")
    _assert_err(rc, err, ETYPE, "reader_open non-TTree object", contains=("matobj",))
    assert h is None

    # Reader close idempotency: close, close again, NULL, and empty pointer.
    rc, h, err = rio.reader_open(mixed, "events")
    _assert_ok(rc, err, "reader_open for close test")
    assert h is not None
    rio.reader_close(h)
    assert h.value is None
    rio.reader_close(h)  # second close: *r == NULL
    rio.lib.rootio_reader_close(None)
    empty = c_void_p(None)
    rio.lib.rootio_reader_close(ctypes.byref(empty))
    assert empty.value is None


def _test_write_mc_and_reader_roundtrip():
    rio = _rio()
    tmp = _tmp("mc_roundtrip.root")
    n_ev, n_br = 4, 3
    names = ["pi+", "pi-", "pi0"]
    rng = np.random.default_rng(20261224)
    mom = rng.normal(size=(n_ev, n_br, 4))
    # Make E numerically dominant like real four-momenta.
    mom[:, :, 0] = 1.0 + np.abs(mom[:, :, 0])
    weights = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)

    rc, err = rio.write_mc(
        tmp, "mc", "ctpwa DIYMC phase-space sample", names, n_ev, mom, weights
    )
    _assert_ok(rc, err, "write_mc")

    # uproot readback: exact schema, T** TLorentzVector branch objects.
    with _uproot_open(tmp) as f:
        assert [k.split(";")[0] for k in f.keys(recursive=False)] == ["mc"]
        t = f["mc"]
        assert t.title == "ctpwa DIYMC phase-space sample", t.title
        assert t.num_entries == n_ev
        assert list(t.keys()) == ["pi+", "pi-", "pi0", "weight"], list(t.keys())
        for i, bn in enumerate(["pi+", "pi-", "pi0"]):
            br = t[bn]
            assert br.typename == "TLorentzVector", (bn, br.typename)
            assert br.title == bn, (bn, br.title)
            vals = br.array(library="np")
            assert len(vals) == n_ev
            for ev in range(n_ev):
                got = _tlv_components(vals[ev])
                if not np.array_equal(got, mom[ev, i]):
                    raise AssertionError(
                        f"uproot TLV mismatch {bn} ev={ev}: {got} vs {mom[ev, i]}"
                    )
        wbr = t["weight"]
        assert wbr.typename == "double" and wbr.title == "weight/D"
        assert np.array_equal(wbr.array(library="np"), weights)

    # rootio reader roundtrip, including offset/count and duplicated branches.
    rc, h, err = rio.reader_open(tmp, "mc")
    _assert_ok(rc, err, "reader_open mc")
    try:
        rc, entries, err = rio.reader_entries(h)
        _assert_ok(rc, err, "reader_entries")
        assert entries == n_ev

        # Full block in requested (non-file) order.
        order = ["pi0", "pi+"]
        out = np.full((n_ev, 2, 4), -999.0, dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, order, 0, n_ev, out)
        _assert_ok(rc, err, "read_tlv full")
        expected = np.stack([mom[:, 2, :], mom[:, 0, :]], axis=1)
        assert np.array_equal(out, expected), (out, expected)

        # Offset/count slice.
        out = np.full((2, 3, 4), -999.0, dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, names, 1, 2, out)
        _assert_ok(rc, err, "read_tlv slice")
        assert np.array_equal(out, mom[1:3, :, :])

        # Duplicate requested branch is copied to both slots.
        out = np.full((2, 2, 4), -999.0, dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, ["pi-", "pi-"], 2, 2, out)
        _assert_ok(rc, err, "read_tlv duplicate branch")
        assert np.array_equal(out[:, 0, :], mom[2:4, 1, :])
        assert np.array_equal(out[:, 1, :], mom[2:4, 1, :])

        # Zero-count requests: output untouched; branch validation still runs.
        sentinel = out.copy()
        rc, err = rio.reader_read_tlv(h, ["pi+"], n_ev, 0, out)
        _assert_ok(rc, err, "read_tlv count=0 at end")
        assert np.array_equal(out, sentinel)
        rc, err = rio.reader_read_tlv(h, ["pi+"], 0, 0, None)  # NULL out with count=0
        _assert_ok(rc, err, "read_tlv count=0 null out")
        rc, err = rio.reader_read_tlv(h, ["nosuch"], 0, 0, None)
        _assert_err(rc, err, ENOTFOUND, "read_tlv count=0 missing branch")

        # read_double: full and sliced.
        wout = np.full(n_ev, -999.0, dtype=np.float64)
        rc, err = rio.reader_read_double(h, "weight", 0, n_ev, wout)
        _assert_ok(rc, err, "read_double weight")
        assert np.array_equal(wout, weights)
        wslice = np.full(2, -999.0, dtype=np.float64)
        rc, err = rio.reader_read_double(h, "weight", 1, 2, wslice)
        _assert_ok(rc, err, "read_double weight slice")
        assert np.array_equal(wslice, weights[1:3])
        rc, err = rio.reader_read_double(h, "weight", 0, 0, None)
        _assert_ok(rc, err, "read_double count=0 null out")
        rc, err = rio.reader_read_double(h, "nosuch", 0, 0, None)
        _assert_err(rc, err, ENOTFOUND, "read_double count=0 missing branch")

        # Interleave TLV and double reads on the same reader: no address leak.
        out2 = np.full((n_ev, 1, 4), -999.0, dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, ["pi-"], 0, n_ev, out2)
        _assert_ok(rc, err, "read_tlv before interleave double")
        assert np.array_equal(out2[:, 0, :], mom[:, 1, :])
        wout2 = np.full(n_ev, -999.0, dtype=np.float64)
        rc, err = rio.reader_read_double(h, "weight", 0, n_ev, wout2)
        _assert_ok(rc, err, "read_double after tlv")
        assert np.array_equal(wout2, weights)
        out3 = np.full((n_ev, 2, 4), -999.0, dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, ["pi+", "pi0"], 0, n_ev, out3)
        _assert_ok(rc, err, "read_tlv after interleave")
        assert np.array_equal(out3[:, 0, :], mom[:, 0, :])
        assert np.array_equal(out3[:, 1, :], mom[:, 2, :])
        wout3 = np.full(n_ev, -999.0, dtype=np.float64)
        rc, err = rio.reader_read_double(h, "weight", 0, n_ev, wout3)
        _assert_ok(rc, err, "read_double after interleave 2")
        assert np.array_equal(wout3, weights)

        # Error codes for bad reads.
        rc, err = rio.reader_read_tlv(h, ["nosuch"], 0, 1, out[:1])
        _assert_err(rc, err, ENOTFOUND, "read_tlv missing branch", contains=("nosuch",))
        rc, err = rio.reader_read_tlv(h, ["weight"], 0, 1, out[:1])
        _assert_err(rc, err, ETYPE, "read_tlv non-TLV branch", contains=("weight",))
        rc, err = rio.reader_read_tlv(h, ["pi+"], n_ev + 1, 0, None)
        _assert_err(rc, err, EINVAL, "read_tlv offset out of range")
        rc, err = rio.reader_read_tlv(h, ["pi+"], n_ev, 1, out[:1])
        _assert_err(rc, err, EINVAL, "read_tlv count out of range")
        rc, err = rio.reader_read_tlv(h, ["pi+"], -1, 1, out[:1])
        _assert_err(rc, err, EINVAL, "read_tlv negative offset")
        rc, err = rio.reader_read_tlv(h, ["pi+"], 0, -1, out[:1])
        _assert_err(rc, err, EINVAL, "read_tlv negative count")
        rc, err = rio.reader_read_tlv(h, ["pi+"], 0, 1, None)
        _assert_err(rc, err, EINVAL, "read_tlv null out count>0")
        rc, err = rio.reader_read_tlv(h, None, 0, 1, out[:1])
        _assert_err(rc, err, EINVAL, "read_tlv null branches")
        rc, err = rio.reader_read_tlv(h, [], 0, 1, out[:1], n_branches=0)
        _assert_err(rc, err, EINVAL, "read_tlv n_branches=0")
        rc, err = rio.reader_read_tlv(h, ["pi+", None], 0, 1, out[:1])
        _assert_err(rc, err, EINVAL, "read_tlv null branch name")

        rc, err = rio.reader_read_double(h, "nosuch", 0, 1, wout[:1])
        _assert_err(rc, err, ENOTFOUND, "read_double missing branch", contains=("nosuch",))
        rc, err = rio.reader_read_double(h, "pi+", 0, 1, wout[:1])
        _assert_err(rc, err, ETYPE, "read_double TLV branch", contains=("pi+",))
        rc, err = rio.reader_read_double(h, "weight", n_ev + 1, 0, None)
        _assert_err(rc, err, EINVAL, "read_double offset out of range")
        rc, err = rio.reader_read_double(h, "weight", 0, -1, wout[:1])
        _assert_err(rc, err, EINVAL, "read_double negative count")
        rc, err = rio.reader_read_double(h, "weight", 0, 1, None)
        _assert_err(rc, err, EINVAL, "read_double null out count>0")
        rc, err = rio.reader_read_double(h, None, 0, 1, wout[:1])
        _assert_err(rc, err, EINVAL, "read_double null branch")
        rc, err = rio.reader_read_double(h, "", 0, 1, wout[:1])
        _assert_err(rc, err, EINVAL, "read_double empty branch")
        e, n = rio.eb()
        rc = rio.lib.rootio_reader_entries(h, None, e, n)
        _assert_err(rc, _dec(e), EINVAL, "reader_entries null out")
        e, n = rio.eb()
        rc = rio.lib.rootio_reader_entries(None, ctypes.byref(c_ll()), e, n)
        _assert_err(rc, _dec(e), EINVAL, "reader_entries null handle")
    finally:
        rio.reader_close(h)


def _test_write_mc_variants_and_errors():
    rio = _rio()
    names = ["pi+", "pi-"]
    mom = np.array(
        [[[1.5, 0.1, 0.2, 0.3], [1.6, -0.1, -0.2, -0.3]],
         [[2.5, 0.4, 0.5, 0.6], [2.6, -0.4, -0.5, -0.6]]],
        dtype=np.float64,
    )
    weights = np.array([0.25, 0.75], dtype=np.float64)

    # No weights -> no weight branch.
    p = _tmp("mc_noweight.root")
    rc, err = rio.write_mc(
        p, "mc", "ctpwa DIYMC phase-space sample", names, 2, mom, None
    )
    _assert_ok(rc, err, "write_mc no weights")
    with _uproot_open(p) as f:
        t = f["mc"]
        assert list(t.keys()) == names, list(t.keys())
        assert t.num_entries == 2
    rc, h, err = rio.reader_open(p, "mc")
    _assert_ok(rc, err, "reader_open no weights")
    try:
        rc, err = rio.reader_read_double(h, "weight", 0, 1, np.zeros(1))
        _assert_err(rc, err, ENOTFOUND, "read_double weight absent")
        rc, entries, err = rio.reader_entries(h)
        _assert_ok(rc, err, "entries no weights")
        assert entries == 2
    finally:
        rio.reader_close(h)

    # Zero events with branches and without weights.
    p0 = _tmp("mc_zero_no_w.root")
    rc, err = rio.write_mc(p0, "mc", "empty mc", names, 0, None, None)
    _assert_ok(rc, err, "write_mc zero events")
    with _uproot_open(p0) as f:
        t = f["mc"]
        assert t.num_entries == 0
        assert list(t.keys()) == names
    rc, h, err = rio.reader_open(p0, "mc")
    _assert_ok(rc, err, "reader_open zero-events mc")
    try:
        rc, entries, err = rio.reader_entries(h)
        _assert_ok(rc, err, "entries zero")
        assert entries == 0
        out = np.zeros((1, 1, 4))
        rc, err = rio.reader_read_tlv(h, ["pi+"], 0, 0, out)
        _assert_ok(rc, err, "read_tlv zero events")
        rc, err = rio.reader_read_tlv(h, ["pi+"], 1, 0, None)
        _assert_err(rc, err, EINVAL, "read_tlv zero events offset 1")
    finally:
        rio.reader_close(h)

    # Zero events with non-NULL weights pointer -> weight branch present.
    p0w = _tmp("mc_zero_with_w.root")
    rc, err = rio.write_mc(
        p0w, "mc", "empty mc w", names, 0, None, np.zeros(1, dtype=np.float64)
    )
    _assert_ok(rc, err, "write_mc zero events with weights")
    with _uproot_open(p0w) as f:
        t = f["mc"]
        assert t.num_entries == 0
        assert list(t.keys()) == names + ["weight"], list(t.keys())
        assert t["weight"].typename == "double"

    # Validation errors.
    rc, err = rio.write_mc(_tmp("x.root"), "mc", "t", [], 0, None, None)
    _assert_err(rc, err, EINVAL, "write_mc empty branches")
    rc, err = rio.write_mc(_tmp("x.root"), None, "t", names, 0, None, None)
    _assert_err(rc, err, EINVAL, "write_mc null tree name")
    rc, err = rio.write_mc(_tmp("x.root"), "", "t", names, 0, None, None)
    _assert_err(rc, err, EINVAL, "write_mc empty tree name")
    rc, err = rio.write_mc(None, "mc", "t", names, 0, None, None)
    _assert_err(rc, err, EINVAL, "write_mc null path")
    rc, err = rio.write_mc(_tmp("x.root"), "mc", "t", names, -1, None, None)
    _assert_err(rc, err, EINVAL, "write_mc negative n_events")
    rc, err = rio.write_mc(_tmp("x.root"), "mc", "t", names, 2, None, None)
    _assert_err(rc, err, EINVAL, "write_mc null momenta n>0")
    rc, err = rio.write_mc(
        _tmp("x.root"), "mc", "t", ["pi+", "pi+"], 2, np.ones((2, 2, 4)), None
    )
    _assert_err(rc, err, EINVAL, "write_mc duplicate branches")
    rc, err = rio.write_mc(
        _tmp("x.root"), "mc", "t", ["weight"], 2, np.ones((2, 1, 4)), np.ones(2)
    )
    _assert_err(rc, err, EINVAL, "write_mc weight branch collision")
    rc, err = rio.write_mc(
        _tmp("x.root"), "mc", "t", ["pi+", None], 2, np.ones((2, 2, 4)), None
    )
    _assert_err(rc, err, EINVAL, "write_mc null branch name")
    rc, err = rio.write_mc(
        _tmp("x.root"), "mc", "t", ["pi+", ""], 2, np.ones((2, 2, 4)), None
    )
    _assert_err(rc, err, EINVAL, "write_mc empty branch name")

    # Failure injection: /dev/full and missing parent directory -> EWRITE.
    if os.path.exists("/dev/full"):
        rc, err = rio.write_mc("/dev/full", "mc", "t", names, 2, mom, weights)
        _assert_err(rc, err, EWRITE, "write_mc /dev/full", contains=("/dev/full",))
    missing_dir = _tmp("no_such_dir") / "x.root"
    rc, err = rio.write_mc(missing_dir, "mc", "t", names, 2, mom, weights)
    _assert_err(rc, err, EWRITE, "write_mc missing dir", contains=("no_such_dir",))
    assert not missing_dir.exists()


def _test_reader_numeric_leaves_and_legacy_tlv():
    rio = _rio()
    mixed, legacy = _fixture()

    rc, h, err = rio.reader_open(mixed, "events")
    _assert_ok(rc, err, "reader_open mixed leaves")
    try:
        rc, entries, err = rio.reader_entries(h)
        _assert_ok(rc, err, "entries mixed")
        assert entries == 3

        expected = {
            "weight": [0.5, 0.75, 1.0],
            "wf": [1.5, 2.5, 3.5],       # Float_t leaf
            "wi": [10.0, 11.0, 12.0],    # Int_t leaf
            "wu": [100.0, 101.0, 102.0], # UInt_t leaf
            "wl": [1000.0, 1001.0, 1002.0],  # Long64_t leaf
            "ws": [20.0, 21.0, 22.0],    # Short_t leaf
            "wb": [30.0, 31.0, 32.0],    # Char_t leaf
            "wo": [1.0, 0.0, 1.0],       # Bool_t leaf
        }
        for branch, exp in expected.items():
            out = np.full(3, -999.0, dtype=np.float64)
            rc, err = rio.reader_read_double(h, branch, 0, 3, out)
            _assert_ok(rc, err, f"read_double {branch}")
            if not np.array_equal(out, np.array(exp, dtype=np.float64)):
                raise AssertionError(f"{branch}: {out} != {exp}")

        out = np.full(2, -999.0, dtype=np.float64)
        rc, err = rio.reader_read_double(h, "wf", 1, 2, out)
        _assert_ok(rc, err, "read_double wf offset")
        assert np.array_equal(out, np.array([2.5, 3.5]))

        # Non-scalar / non-numeric leaves -> ETYPE.
        for bad in ("arr", "name"):
            out = np.zeros(3, dtype=np.float64)
            rc, err = rio.reader_read_double(h, bad, 0, 3, out)
            _assert_err(rc, err, ETYPE, f"read_double non-scalar {bad}",
                        contains=(bad,))
        # TLV reader on a numeric branch -> ETYPE.
        out_t = np.zeros((1, 1, 4), dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, ["weight"], 0, 1, out_t)
        _assert_err(rc, err, ETYPE, "read_tlv numeric branch")
    finally:
        rio.reader_close(h)

    # Tree written with the legacy EventWriter T** pattern (independent writer).
    rc, h, err = rio.reader_open(legacy, "mc")
    _assert_ok(rc, err, "reader_open legacy T** TLV")
    try:
        rc, entries, err = rio.reader_entries(h)
        _assert_ok(rc, err, "entries legacy")
        assert entries == 3
        out = np.full((3, 3, 4), -999.0, dtype=np.float64)
        rc, err = rio.reader_read_tlv(h, ["pi+", "pi-", "pi0"], 0, 3, out)
        _assert_ok(rc, err, "read_tlv legacy T**")
        for i in range(3):
            for a in range(3):
                exp = np.array(
                    [2.0 + i + 0.5 * a, 0.1 * (i + a + 1), 0.2 * (i + 1), -0.1 * (a + 1)]
                )
                if not np.array_equal(out[i, a], exp):
                    raise AssertionError(f"legacy TLV mismatch ev={i} a={a}: {out[i, a]} vs {exp}")
        wout = np.full(3, -999.0, dtype=np.float64)
        rc, err = rio.reader_read_double(h, "weight", 0, 3, wout)
        _assert_ok(rc, err, "read_double legacy weight")
        assert np.array_equal(wout, np.array([0.5, 1.5, 2.5]))
    finally:
        rio.reader_close(h)


def _test_result_schema_and_readback():
    rio = _rio()
    path = _tmp("result_schema.root")
    rc, h, err = rio.result_open(path, "RECREATE")
    _assert_ok(rc, err, "result_open schema")
    try:
        # 1) legends (incl. UTF-8, LaTeX and unsanitized names).
        legends = [
            r"J/\psi\to \eta\phi(1020)",
            "weight_Jpsi→eta+phi1020_phi1020→Kp+Km",
            "plain",
        ]
        rc, err = rio.write_legends(h, legends)
        _assert_ok(rc, err, "write_legends")

        # 2) saved_weight variant A: title "fitting result weights".
        n_ev = 3
        total = np.array([1.5, 2.5, 3.5], dtype=np.float64)
        partials = np.array([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]], dtype=np.float64)
        mom_names = ["Kp", "Km"]
        momenta = np.zeros((n_ev, 2, 4), dtype=np.float64)
        for i in range(n_ev):
            for m in range(2):
                momenta[i, m, 0] = 100.0 + 10.0 * i + m  # E
                momenta[i, m, 1] = 1.0 + i + 0.1 * m      # px
                momenta[i, m, 2] = 2.0 + 2.0 * i + 0.2 * m   # py
                momenta[i, m, 3] = 3.0 + 0.5 * m          # pz
        sw_a = SavedWeightArgs(
            tree_title="fitting result weights",
            n_events=n_ev,
            total_weight=total,
            partial_branch_names=["weight_0", "weight_1"],
            partials=partials,
            pair_branch_names=None,
            pair_weights=None,
            mom_names=mom_names,
            momenta=momenta,
        )
        rc, err = rio.write_saved_weight(h, sw_a)
        _assert_ok(rc, err, "write_saved_weight A")

        # 3) plot directory: axis labels + TH1F + TH2F.
        rc, err = rio.write_axis_labels(h, "mass_Kp_Km", "m(Kp Km) [GeV]", "counts")
        _assert_ok(rc, err, "write_axis_labels")
        h1_contents = [1.1, 2.2, 3.3, 4.4]
        rc, err = rio.write_hist1(h, "mass_Kp_Km", "hdata", 4, 1.0, 2.6, h1_contents)
        _assert_ok(rc, err, "write_hist1")
        # 2D y-fast layout: k = ix * ny + iy (deliberately asymmetric).
        h2_contents = [10.0, 11.0, 12.0, 20.0, 21.0, 22.0]
        rc, err = rio.write_hist2(
            h, "dalitz", "hfit", 2, 0.0, 1.0, 3, 0.0, 3.0, h2_contents
        )
        _assert_ok(rc, err, "write_hist2")

        # 4) row-major matrix + 5) integrals tree.
        mat_vals = np.arange(1.0, 10.0, dtype=np.float64)
        rc, err = rio.write_matrix(h, "interference_rec", 3, mat_vals)
        _assert_ok(rc, err, "write_matrix")
        rc, err = rio.write_integrals(
            h, 1000000.0, 8414652.88136271, 999.0, 1234.5, 2
        )
        _assert_ok(rc, err, "write_integrals")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "result_close schema")

    with _uproot_open(path) as f:
        # Top-level key order matches write order.
        keys = [k.split(";")[0] for k in f.keys(recursive=False)]
        assert keys == [
            "legends", "saved_weight", "mass_Kp_Km", "dalitz",
            "interference_rec", "integrals",
        ], keys
        classes = f.classnames(recursive=True)

        # legends
        t = f["legends"]
        assert t.title == "Amplitude Legends", t.title
        assert t.num_entries == 1
        assert t["legend"].typename == "std::vector<std::string>", t["legend"].typename
        assert _legends_values(f) == [legends], _legends_values(f)

        # saved_weight A
        t = f["saved_weight"]
        assert t.title == "fitting result weights", t.title
        assert t.num_entries == n_ev
        expected_branches = [
            "totalweight", "weight_0", "weight_1",
            "Kp_px", "Kp_py", "Kp_pz", "Kp_E",
            "Km_px", "Km_py", "Km_pz", "Km_E",
        ]
        assert list(t.keys()) == expected_branches, list(t.keys())
        for bn in expected_branches:
            assert t[bn].typename == "double", (bn, t[bn].typename)
            assert t[bn].title == bn + "/D", (bn, t[bn].title)
        assert np.array_equal(t["totalweight"].array(library="np"), total)
        assert np.array_equal(t["weight_0"].array(library="np"), partials[0])
        assert np.array_equal(t["weight_1"].array(library="np"), partials[1])
        for m, nm in enumerate(mom_names):
            assert np.array_equal(
                t[nm + "_px"].array(library="np"), momenta[:, m, 1]
            ), nm + "_px"
            assert np.array_equal(
                t[nm + "_py"].array(library="np"), momenta[:, m, 2]
            ), nm + "_py"
            assert np.array_equal(
                t[nm + "_pz"].array(library="np"), momenta[:, m, 3]
            ), nm + "_pz"
            assert np.array_equal(
                t[nm + "_E"].array(library="np"), momenta[:, m, 0]
            ), nm + "_E"

        # axis labels
        assert classes["mass_Kp_Km/xlabel;1"] == "TObjString"
        assert classes["mass_Kp_Km/ylabel;1"] == "TObjString"
        assert str(f["mass_Kp_Km/xlabel"]) == "m(Kp Km) [GeV]"
        assert str(f["mass_Kp_Km/ylabel"]) == "counts"
        assert "dalitz/xlabel;1" not in classes, classes

        # TH1F: empty title, float bin contents.
        hist, edges, vals = _read_hist1(f, "mass_Kp_Km/hdata")
        assert str(hist.title) == "", repr(hist.title)
        assert np.array_equal(edges, np.array([1.0, 1.4, 1.8, 2.2, 2.6]))
        exp_f = np.array([np.float32(v) for v in h1_contents], dtype=np.float64)
        assert np.array_equal(vals, exp_f), (vals, exp_f)

        # TH2F: empty title, y-fast layout, float quantization.
        hist2, ex, ey, vals2 = _read_hist2(f, "dalitz/hfit")
        assert str(hist2.title) == "", repr(hist2.title)
        assert np.array_equal(ex, np.array([0.0, 0.5, 1.0]))
        assert np.array_equal(ey, np.array([0.0, 1.0, 2.0, 3.0]))
        assert vals2.shape == (2, 3), vals2.shape
        exp2 = np.array(
            [[np.float32(h2_contents[ix * 3 + iy]) for iy in range(3)]
             for ix in range(2)],
            dtype=np.float64,
        )
        assert np.array_equal(vals2, exp2), (vals2, exp2)

        # TMatrixD row-major.
        nrows, ncols, mvals = _matrix_values(f, "interference_rec")
        assert (nrows, ncols) == (3, 3), (nrows, ncols)
        assert np.array_equal(mvals, mat_vals), mvals

        # integrals tree.
        t = f["integrals"]
        assert t.title == (
            "sum of weights and coherent totals of the interference matrices"
        ), t.title
        assert t.num_entries == 1
        assert list(t.keys()) == ["N_rec", "W_rec", "N_gen", "W_gen", "npartials"]
        assert t["N_rec"].typename == "double" and t["N_rec"].title == "N_rec/D"
        assert t["W_rec"].typename == "double" and t["W_rec"].title == "W_rec/D"
        assert t["N_gen"].typename == "double" and t["N_gen"].title == "N_gen/D"
        assert t["W_gen"].typename == "double" and t["W_gen"].title == "W_gen/D"
        assert t["npartials"].typename == "int32_t" and t["npartials"].title == "npartials/I"
        assert float(t["N_rec"].array(library="np")[0]) == 1000000.0
        assert float(t["W_rec"].array(library="np")[0]) == 8414652.88136271
        assert float(t["N_gen"].array(library="np")[0]) == 999.0
        assert float(t["W_gen"].array(library="np")[0]) == 1234.5
        assert int(t["npartials"].array(library="np")[0]) == 2


def _test_result_saved_weight_variants_and_zero_events():
    rio = _rio()

    # Variant B: interference weights (unsanitized partial names + pairs + moms).
    path_b = _tmp("result_sw_b.root")
    rc, h, err = rio.result_open(path_b, "RECREATE")
    _assert_ok(rc, err, "open variant B")
    try:
        n_ev = 2
        total = np.array([10.0, 20.0], dtype=np.float64)
        pnames = ["weight_Jpsi→eta+phi1020", "weight_R_KK→phi(1020)"]
        partials = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        prnames = ["interf_0_1", "interf_1_0"]
        pair_w = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float64)
        mnames = ["Jpsi", "Km"]
        momenta = np.arange(2 * 2 * 4, dtype=np.float64).reshape(2, 2, 4) + 0.25
        sw = SavedWeightArgs(
            tree_title="interference shapes per event",
            n_events=n_ev,
            total_weight=total,
            partial_branch_names=pnames,
            partials=partials,
            pair_branch_names=prnames,
            pair_weights=pair_w,
            mom_names=mnames,
            momenta=momenta,
        )
        rc, err = rio.write_saved_weight(h, sw)
        _assert_ok(rc, err, "write saved_weight B")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close variant B")

    with _uproot_open(path_b) as f:
        t = f["saved_weight"]
        assert t.title == "interference shapes per event", t.title
        assert t.num_entries == 2
        expected = (
            ["totalweight"]
            + pnames
            + prnames
            + [m + suf for m in mnames for suf in ("_px", "_py", "_pz", "_E")]
        )
        assert list(t.keys()) == expected, (list(t.keys()), expected)
        for bn in expected:
            assert t[bn].typename == "double", (bn, t[bn].typename)
        assert np.array_equal(t["totalweight"].array(library="np"), total)
        assert np.array_equal(t[pnames[0]].array(library="np"), partials[0])
        assert np.array_equal(t[pnames[1]].array(library="np"), partials[1])
        assert np.array_equal(t[prnames[0]].array(library="np"), pair_w[0])
        assert np.array_equal(t[prnames[1]].array(library="np"), pair_w[1])
        for m, nm in enumerate(mnames):
            for k, suf in ((1, "_px"), (2, "_py"), (3, "_pz"), (0, "_E")):
                got = t[nm + suf].array(library="np")
                assert np.array_equal(got, momenta[:, m, k]), (nm + suf, got)

    # Zero events with partial/pair/mom names but NULL data pointers (exactly
    # what the helper RPC sends when n_events == 0).
    path_z = _tmp("result_sw_zero.root")
    rc, h, err = rio.result_open(path_z, "RECREATE")
    _assert_ok(rc, err, "open zero-event")
    try:
        sw_z = SavedWeightArgs(
            tree_title="fitting result weights",
            n_events=0,
            total_weight=None,
            partial_branch_names=["weight_0", "weight_1"],
            partials=None,
            pair_branch_names=["interf_0_1"],
            pair_weights=None,
            mom_names=["Kp", "Km"],
            momenta=None,
        )
        rc, err = rio.write_saved_weight(h, sw_z)
        _assert_ok(rc, err, "write zero-event saved_weight")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close zero-event")

    with _uproot_open(path_z) as f:
        keys = [k.split(";")[0] for k in f.keys(recursive=False)]
        assert keys == ["saved_weight"], keys
        t = f["saved_weight"]
        assert t.num_entries == 0
        expected = [
            "totalweight", "weight_0", "weight_1", "interf_0_1",
            "Kp_px", "Kp_py", "Kp_pz", "Kp_E",
            "Km_px", "Km_py", "Km_pz", "Km_E",
        ]
        assert list(t.keys()) == expected, list(t.keys())
        for bn in expected:
            assert t[bn].typename == "double"
            assert len(t[bn].array(library="np")) == 0

    # Zero-event tree with no names at all: only totalweight branch.
    path_ze = _tmp("result_sw_zero_empty.root")
    rc, h, err = rio.result_open(path_ze, "RECREATE")
    _assert_ok(rc, err, "open zero-event empty")
    try:
        sw_empty = SavedWeightArgs(tree_title="fitting result weights", n_events=0)
        rc, err = rio.write_saved_weight(h, sw_empty)
        _assert_ok(rc, err, "write zero-event empty saved_weight")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close zero-event empty")
    with _uproot_open(path_ze) as f:
        t = f["saved_weight"]
        assert t.num_entries == 0
        assert list(t.keys()) == ["totalweight"], list(t.keys())

    # n_partials=0, n_pairs=0, n_mom=0 with events: only totalweight.
    path_o = _tmp("result_sw_totalonly.root")
    rc, h, err = rio.result_open(path_o, "RECREATE")
    _assert_ok(rc, err, "open totalonly")
    total = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    try:
        sw = SavedWeightArgs(
            tree_title="fitting result weights",
            n_events=3,
            total_weight=total,
            partial_branch_names=None,
            partials=None,
            pair_branch_names=None,
            pair_weights=None,
            mom_names=None,
            momenta=None,
        )
        rc, err = rio.write_saved_weight(h, sw)
        _assert_ok(rc, err, "write totalonly")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close totalonly")
    with _uproot_open(path_o) as f:
        t = f["saved_weight"]
        assert list(t.keys()) == ["totalweight"], list(t.keys())
        assert t.num_entries == 3
        assert np.array_equal(t["totalweight"].array(library="np"), total)


def _test_saved_weight_validation_errors():
    rio = _rio()
    path = _tmp("result_sw_errors.root")
    rc, h, err = rio.result_open(path, "RECREATE")
    _assert_ok(rc, err, "open sw errors")
    try:
        n_ev = 2
        total = np.array([1.0, 2.0], dtype=np.float64)
        partials = np.array([[1.0, 2.0]], dtype=np.float64)
        pair_w = np.array([[3.0, 4.0]], dtype=np.float64)
        momenta = np.ones((n_ev, 1, 4), dtype=np.float64)

        # NULL struct.
        rc, err = rio.write_saved_weight(h, None)
        _assert_err(rc, err, EINVAL, "sw null struct")

        bad_cases = [
            ("struct_size too small", dict(
                n_events=n_ev, total_weight=total, struct_size=ctypes.sizeof(SavedWeight) - 1)),
            ("flags nonzero", dict(
                n_events=n_ev, total_weight=total, flags=1)),
            ("negative n_events", dict(
                n_events=-1, total_weight=total)),
            ("negative n_partials", dict(
                n_events=n_ev, total_weight=total, n_partials=-1)),
            ("negative n_pairs", dict(
                n_events=n_ev, total_weight=total, n_pairs=-1)),
            ("negative n_mom", dict(
                n_events=n_ev, total_weight=total, n_mom=-1)),
            ("null total_weight", dict(
                n_events=n_ev, total_weight=None)),
            ("partials null with events", dict(
                n_events=n_ev, total_weight=total,
                partial_branch_names=["w0"], partials=None)),
            ("pair_weights null with events", dict(
                n_events=n_ev, total_weight=total,
                pair_branch_names=["p01"], pair_weights=None)),
            ("momenta null with events", dict(
                n_events=n_ev, total_weight=total,
                mom_names=["Kp"], momenta=None)),
            ("partial names null", dict(
                n_events=n_ev, total_weight=total,
                partial_branch_names=None, partials=partials, n_partials=1)),
            ("pair names null", dict(
                n_events=n_ev, total_weight=total,
                pair_branch_names=None, pair_weights=pair_w, n_pairs=1)),
            ("mom names null", dict(
                n_events=n_ev, total_weight=total,
                mom_names=None, momenta=momenta, n_mom=1)),
            ("empty partial name", dict(
                n_events=n_ev, total_weight=total,
                partial_branch_names=[""], partials=partials)),
            ("null partial name", dict(
                n_events=n_ev, total_weight=total,
                partial_branch_names=[None], partials=partials)),
            ("null pair name", dict(
                n_events=n_ev, total_weight=total,
                pair_branch_names=[None], pair_weights=pair_w)),
            ("null mom name", dict(
                n_events=n_ev, total_weight=total,
                mom_names=[None], momenta=momenta)),
            ("duplicate partial names", dict(
                n_events=n_ev, total_weight=total,
                partial_branch_names=["w0", "w0"],
                partials=np.array([[1.0, 2.0], [3.0, 4.0]]))),
            ("partial collides with totalweight", dict(
                n_events=n_ev, total_weight=total,
                partial_branch_names=["totalweight"], partials=partials)),
            ("mom component duplicate", dict(
                n_events=n_ev, total_weight=total,
                mom_names=["Kp", "Kp"], momenta=np.ones((n_ev, 2, 4)))),
        ]
        for label, kwargs in bad_cases:
            sw = SavedWeightArgs(**kwargs)
            rc, err = rio.write_saved_weight(h, sw)
            _assert_err(rc, err, EINVAL, f"saved_weight validation: {label}")
    finally:
        rc, err = rio.result_close(h)
        # Validation failures must not mark the handle as write-failed.
        _assert_ok(rc, err, "close after validation errors")
    with _uproot_open(path) as f:
        assert list(f.keys(recursive=False)) == [], list(f.keys(recursive=False))

    # Empty legends list (helper sends n_legends=0 with NULL) is valid.
    p2 = _tmp("result_empty_legends.root")
    rc, h, err = rio.result_open(p2, "RECREATE")
    _assert_ok(rc, err, "open empty legends")
    try:
        rc, err = rio.write_legends(h, None)
        _assert_ok(rc, err, "write_legends empty/null")
        rc, err = rio.write_legends(h, [])
        _assert_ok(rc, err, "write_legends empty/list")
        e, n = rio.eb()
        rc = rio.lib.rootio_result_write_legends(h, None, -1, e, n)
        _assert_err(rc, _dec(e), EINVAL, "write_legends negative n")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close empty legends")
    with _uproot_open(p2) as f:
        classes = f.classnames(recursive=True)
        assert classes.get("legends;1") == "TTree", classes
        assert classes.get("legends;2") == "TTree", classes
        assert _legends_values(f, "legends;1") == [[]]
        assert _legends_values(f, "legends;2") == [[]]


def _test_result_write_errors_and_failure_detection():
    rio = _rio()

    # --- Argument validation on a fresh result file (no ROOT errors recorded).
    path = _tmp("result_arg_errors.root")
    rc, h, err = rio.result_open(path, "RECREATE")
    _assert_ok(rc, err, "open arg errors")
    try:
        bad = []
        # write_legends
        rc, err = rio.write_legends(h, [None])
        bad.append(("legends null element", rc, err, EINVAL))
        rc, err = rio.write_legends(h, ["a", None])
        bad.append(("legends null element 2", rc, err, EINVAL))
        e, n = rio.eb()
        rc = rio.lib.rootio_result_write_legends(h, None, -1, e, n)
        bad.append(("legends negative count", rc, _dec(e), EINVAL))
        e, n = rio.eb()
        rc = rio.lib.rootio_result_write_legends(h, None, 1, e, n)
        bad.append(("legends null array positive count", rc, _dec(e), EINVAL))
        # axis_labels
        rc, err = rio.write_axis_labels(h, None, "x", "y")
        bad.append(("axis null dir", rc, err, EINVAL))
        rc, err = rio.write_axis_labels(h, "", "x", "y")
        bad.append(("axis empty dir", rc, err, EINVAL))
        rc, err = rio.write_axis_labels(h, "d", None, "y")
        bad.append(("axis null xlabel", rc, err, EINVAL))
        rc, err = rio.write_axis_labels(h, "d", "x", None)
        bad.append(("axis null ylabel", rc, err, EINVAL))
        # hist1
        for label, args in [
            ("hist1 nbins 0", ("d", "h", 0, 0.0, 1.0, [1.0])),
            ("hist1 nbins -1", ("d", "h", -1, 0.0, 1.0, [1.0])),
            ("hist1 lo==hi", ("d", "h", 2, 1.0, 1.0, [1.0, 2.0])),
            ("hist1 lo>hi", ("d", "h", 2, 2.0, 1.0, [1.0, 2.0])),
            ("hist1 nan range", ("d", "h", 2, float("nan"), 1.0, [1.0, 2.0])),
            ("hist1 null contents", ("d", "h", 2, 0.0, 1.0, None)),
            ("hist1 null dir", (None, "h", 2, 0.0, 1.0, [1.0, 2.0])),
            ("hist1 empty dir", ("", "h", 2, 0.0, 1.0, [1.0, 2.0])),
            ("hist1 null name", ("d", None, 2, 0.0, 1.0, [1.0, 2.0])),
            ("hist1 empty name", ("d", "", 2, 0.0, 1.0, [1.0, 2.0])),
        ]:
            rc, err = rio.write_hist1(h, *args)
            bad.append((label, rc, err, EINVAL))
        # hist2
        for label, args in [
            ("hist2 nx 0", ("d", "h", 0, 0.0, 1.0, 2, 0.0, 1.0, [1.0, 2.0])),
            ("hist2 ny -1", ("d", "h", 2, 0.0, 1.0, -1, 0.0, 1.0, [1.0, 2.0])),
            ("hist2 bad x range", ("d", "h", 2, 1.0, 1.0, 2, 0.0, 1.0, [1.0] * 4)),
            ("hist2 bad y range", ("d", "h", 2, 0.0, 1.0, 2, 2.0, 1.0, [1.0] * 4)),
            ("hist2 null contents", ("d", "h", 2, 0.0, 1.0, 2, 0.0, 1.0, None)),
            ("hist2 null dir", (None, "h", 2, 0.0, 1.0, 2, 0.0, 1.0, [1.0] * 4)),
            ("hist2 empty dir", ("", "h", 2, 0.0, 1.0, 2, 0.0, 1.0, [1.0] * 4)),
            ("hist2 null name", ("d", None, 2, 0.0, 1.0, 2, 0.0, 1.0, [1.0] * 4)),
        ]:
            rc, err = rio.write_hist2(h, *args)
            bad.append((label, rc, err, EINVAL))
        # matrix
        for label, args in [
            ("matrix n 0", ("m", 0, [1.0])),
            ("matrix n -1", ("m", -1, [1.0])),
            ("matrix null values", ("m", 2, None)),
            ("matrix null name", (None, 2, [1.0, 2.0, 3.0, 4.0])),
            ("matrix empty name", ("", 2, [1.0, 2.0, 3.0, 4.0])),
        ]:
            rc, err = rio.write_matrix(h, *args)
            bad.append((label, rc, err, EINVAL))
        # integrals
        rc, err = rio.write_integrals(h, 1, 2, 3, 4, -1)
        bad.append(("integrals negative n_partials", rc, err, EINVAL))
        # NULL handle
        rc, err = rio.write_legends(None, ["a"])
        bad.append(("write_legends null handle", rc, err, EINVAL))
        rc, err = rio.write_axis_labels(None, "d", "x", "y")
        bad.append(("write_axis_labels null handle", rc, err, EINVAL))
        rc, err = rio.write_hist1(None, "d", "h", 2, 0.0, 1.0, [1.0, 2.0])
        bad.append(("write_hist1 null handle", rc, err, EINVAL))
        rc, err = rio.write_hist2(None, "d", "h", 1, 0.0, 1.0, 1, 0.0, 1.0, [1.0])
        bad.append(("write_hist2 null handle", rc, err, EINVAL))
        rc, err = rio.write_matrix(None, "m", 1, [1.0])
        bad.append(("write_matrix null handle", rc, err, EINVAL))
        rc, err = rio.write_integrals(None, 1, 2, 3, 4, 1)
        bad.append(("write_integrals null handle", rc, err, EINVAL))
        rc, err = rio.write_saved_weight(None, SavedWeightArgs(n_events=0))
        bad.append(("write_saved_weight null handle", rc, err, EINVAL))

        for label, rc, err, expected in bad:
            _assert_err(rc, err, expected, f"validation: {label}")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close after arg validation errors")

    # --- Write failures at open time: /dev/full and missing dir.
    if os.path.exists("/dev/full"):
        rc, h, err = rio.result_open("/dev/full", "RECREATE")
        _assert_err(rc, err, EWRITE, "result_open /dev/full", contains=("/dev/full",))
        assert h is None
        rc, h, err = rio.result_open("/dev/full", "UPDATE")
        _assert_err(rc, err, EIO, "result_open /dev/full UPDATE", contains=("/dev/full",))
        assert h is None
    missing = _tmp("missing_dir") / "r.root"
    rc, h, err = rio.result_open(missing, "RECREATE")
    _assert_err(rc, err, EWRITE, "result_open missing dir", contains=("missing_dir",))
    assert h is None and not missing.exists()

    # Read-only directory: RECREATE must fail cleanly.
    ro_dir = _tmp("readonly_dir")
    ro_dir.mkdir(exist_ok=True)
    try:
        os.chmod(ro_dir, 0o555)
        ro_file = ro_dir / "out.root"
        rc, h, err = rio.result_open(ro_file, "RECREATE")
        _assert_err(rc, err, EWRITE, "result_open read-only dir")
        assert h is None
        rc, err = rio.write_mc(ro_file, "mc", "t", ["pi+"], 1, np.ones((1, 1, 4)), None)
        _assert_err(rc, err, EWRITE, "write_mc read-only dir")
    finally:
        os.chmod(ro_dir, 0o755)

    # --- RLIMIT_FSIZE in a child process: errors during Fill/Write and close
    # must be reported as ROOTIO_EWRITE (not silent success).
    outdir = _tmp("rlimit")
    outdir.mkdir(exist_ok=True)
    child = r"""
import ctypes, json, os, resource, signal, sys
import numpy as np
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
so, outdir = sys.argv[1], sys.argv[2]
lib = ctypes.CDLL(so, mode=getattr(os, "RTLD_NOW", 2))
c_p, c_sz, c_int, c_ll, c_d = ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_longlong, ctypes.c_double
P_D = ctypes.POINTER(c_d)
class SW(ctypes.Structure):
    _fields_ = [("struct_size", ctypes.c_uint32), ("flags", ctypes.c_uint32),
                ("tree_title", c_p), ("n_events", c_ll), ("total_weight", P_D),
                ("n_partials", c_int), ("partial_branch_names", ctypes.POINTER(c_p)),
                ("partials", P_D), ("n_pairs", c_int),
                ("pair_branch_names", ctypes.POINTER(c_p)), ("pair_weights", P_D),
                ("n_mom", c_int), ("mom_names", ctypes.POINTER(c_p)), ("momenta", P_D)]
lib.rootio_result_open.argtypes = [c_p, c_p, ctypes.POINTER(ctypes.c_void_p), c_p, c_sz]
lib.rootio_result_close.argtypes = [ctypes.POINTER(ctypes.c_void_p), c_p, c_sz]
lib.rootio_result_write_saved_weight.argtypes = [ctypes.c_void_p, ctypes.POINTER(SW), c_p, c_sz]
lib.rootio_write_mc_events.argtypes = [c_p, c_p, c_p, ctypes.POINTER(c_p), c_int, c_ll, P_D, P_D, c_p, c_sz]
lib.rootio_check.argtypes = [c_p, c_sz]
def eb(): return ctypes.create_string_buffer(4096), 4096
def dec(b): return b.value.decode(errors="replace") if b.value else ""
# Warm up TROOT/Cling before constraining file size.
e, n = eb(); lib.rootio_check(e, n)
resource.setrlimit(resource.RLIMIT_FSIZE, (512, resource.RLIM_INFINITY))
N = 3000
h = ctypes.c_void_p(); e, n = eb()
open_rc = lib.rootio_result_open(os.path.join(outdir, "rlimit_res.root").encode(), None, ctypes.byref(h), e, n)
e, n = eb()
total = np.arange(N, dtype=np.float64); part = np.arange(N, dtype=np.float64)
mom = np.ones((N, 2, 4), dtype=np.float64)
pn = (c_p * 1)(b"weight_0"); mn = (c_p * 2)(b"Kp", b"Km")
sw = SW(); sw.struct_size = ctypes.sizeof(SW); sw.flags = 0
sw.tree_title = b"fitting result weights"; sw.n_events = N
sw.total_weight = total.ctypes.data_as(P_D); sw.n_partials = 1
sw.partial_branch_names = pn; sw.partials = part.ctypes.data_as(P_D)
sw.n_pairs = 0; sw.pair_branch_names = None; sw.pair_weights = None
sw.n_mom = 2; sw.mom_names = mn; sw.momenta = mom.ctypes.data_as(P_D)
write_rc = lib.rootio_result_write_saved_weight(h, ctypes.byref(sw), e, n); write_err = dec(e)
e, n = eb()
close_rc = lib.rootio_result_close(ctypes.byref(h), e, n); close_err = dec(e)
cnames = (c_p * 2)(b"pi+", b"pi-")
moms = np.ones((N, 2, 4), dtype=np.float64); ws = np.arange(N, dtype=np.float64)
e, n = eb()
mc_rc = lib.rootio_write_mc_events(os.path.join(outdir, "rlimit_mc.root").encode(),
    b"mc", b"title", cnames, 2, N, moms.ctypes.data_as(P_D),
    ws.ctypes.data_as(P_D), e, n); mc_err = dec(e)
print(json.dumps({"open_rc": open_rc, "write_rc": write_rc, "write_err": write_err,
                  "close_rc": close_rc, "close_err": close_err,
                  "mc_rc": mc_rc, "mc_err": mc_err}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", child, str(rio.so_path), str(outdir)],
        capture_output=True, text=True, timeout=180,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"RLIMIT child failed rc={proc.returncode}\nstdout={proc.stdout[-2000:]}\nstderr={proc.stderr[-2000:]}"
        )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        raise AssertionError(f"RLIMIT child produced no JSON: {proc.stdout[-2000:]}")
    res = json.loads(lines[-1])
    assert res["open_rc"] == OK, res
    _assert_err(res["write_rc"], res["write_err"], EWRITE, "RLIMIT saved_weight write")
    _assert_err(res["close_rc"], res["close_err"], EWRITE, "RLIMIT result close")
    _assert_err(res["mc_rc"], res["mc_err"], EWRITE, "RLIMIT mc write")
    assert "kWriteError" in res["close_err"] or "write error" in res["close_err"] or "Fill" in res["close_err"] or "Write" in res["close_err"], res["close_err"]


def _test_result_open_modes_update_and_isolation():
    rio = _rio()

    # Invalid arguments.
    e, n = rio.eb()
    rc = rio.lib.rootio_result_open(_b(str(_tmp("x.root"))), None, None, e, n)
    _assert_err(rc, _dec(e), EINVAL, "result_open null out")
    for bad_path in (None, ""):
        e, n = rio.eb()
        out = c_void_p(123)
        rc = rio.lib.rootio_result_open(_b(bad_path), None, ctypes.byref(out), e, n)
        _assert_err(rc, _dec(e), EINVAL, "result_open bad path")
        assert out.value is None
    for bad_mode in ("READ", "BOGUS", "update", "RECREATE "):
        rc, h, err = rio.result_open(_tmp("x.root"), bad_mode)
        _assert_err(rc, err, EINVAL, f"result_open bad mode {bad_mode!r}")
        assert h is None

    # NULL / "" / "RECREATE" all create a new file; RECREATE overwrites.
    p = _tmp("result_modes.root")
    for idx, mode in enumerate((None, "", "RECREATE")):
        rc, h, err = rio.result_open(p, mode)
        _assert_ok(rc, err, f"result_open mode={mode!r}")
        rc, err = rio.write_matrix(h, f"m{idx}", 1, np.array([float(idx + 1)]))
        _assert_ok(rc, err, "write_matrix mode")
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close mode")
    with _uproot_open(p) as f:
        assert [k.split(";")[0] for k in f.keys(recursive=False)] == ["m2"], list(f.keys(recursive=False))

    # UPDATE appends to an existing file.
    rc, h, err = rio.result_open(p, "UPDATE")
    _assert_ok(rc, err, "result_open UPDATE existing")
    rc, err = rio.write_matrix(h, "added", 2, np.array([7.0, 8.0, 9.0, 10.0]))
    _assert_ok(rc, err, "write in UPDATE")
    rc, err = rio.result_close(h)
    _assert_ok(rc, err, "close UPDATE")
    with _uproot_open(p) as f:
        assert [k.split(";")[0] for k in f.keys(recursive=False)] == ["m2", "added"], list(f.keys(recursive=False))
        nrows, ncols, vals = _matrix_values(f, "added")
        assert (nrows, ncols) == (2, 2) and np.array_equal(vals, [7, 8, 9, 10])

    # UPDATE missing file must error with ENOTFOUND and NOT create the file.
    miss = _tmp("update_missing.root")
    rc, h, err = rio.result_open(miss, "UPDATE")
    _assert_err(rc, err, ENOTFOUND, "UPDATE missing file", contains=("update_missing.root",))
    assert h is None and not miss.exists()

    # UPDATE on an existing non-ROOT file -> EIO.
    txt = _tmp("not_a_root_file.txt")
    txt.write_text("not a root file\n" * 8)
    rc, h, err = rio.result_open(txt, "UPDATE")
    _assert_err(rc, err, EIO, "UPDATE non-ROOT file")
    assert h is None

    # Single writer per file (path normalization included).
    p2 = _tmp("result_single_writer.root")
    rc, h1, err = rio.result_open(p2, "RECREATE")
    _assert_ok(rc, err, "open writer 1")
    try:
        rc, h2, err = rio.result_open(p2, "RECREATE")
        _assert_err(rc, err, EINVAL, "double result writer", contains=("already open",))
        assert h2 is None
        alias = os.path.join(os.path.dirname(str(p2)), ".", os.path.basename(str(p2)))
        rc, h3, err = rio.result_open(alias, "RECREATE")
        _assert_err(rc, err, EINVAL, "double result writer alias", contains=("already open",))
        assert h3 is None
    finally:
        rc, err = rio.result_close(h1)
        _assert_ok(rc, err, "close writer 1")
    rc, h2, err = rio.result_open(p2, "RECREATE")
    _assert_ok(rc, err, "reopen writer after close")
    rc, err = rio.result_close(h2)
    _assert_ok(rc, err, "close writer 2")

    # Close idempotency.
    empty = c_void_p(None)
    rc, err = rio.result_close(empty)
    _assert_ok(rc, err, "result_close NULL pointer")
    e, n = rio.eb()
    rc = rio.lib.rootio_result_close(None, e, n)
    _assert_ok(rc, _dec(e), "result_close nullptr T**")

    # Interleaved writers: every object must land in the file it belongs to
    # (explicit cd + gDirectory restoration).
    pa = _tmp("result_interleave_a.root")
    pb = _tmp("result_interleave_b.root")
    rc, ha, err = rio.result_open(pa, "RECREATE")
    _assert_ok(rc, err, "open A")
    rc, hb, err = rio.result_open(pb, "RECREATE")
    _assert_ok(rc, err, "open B")
    try:
        rc, err = rio.write_legends(ha, ["legA"])
        _assert_ok(rc, err, "A legends")
        rc, err = rio.write_matrix(hb, "mB", 1, np.array([2.0]))
        _assert_ok(rc, err, "B matrix 1")
        rc, err = rio.write_matrix(ha, "mA", 1, np.array([1.0]))
        _assert_ok(rc, err, "A matrix")
        rc, err = rio.write_hist1(hb, "dB", "hB", 2, 0.0, 1.0, [1.0, 2.0])
        _assert_ok(rc, err, "B hist")
        rc, err = rio.write_hist1(ha, "dA", "hA", 2, 0.0, 1.0, [3.0, 4.0])
        _assert_ok(rc, err, "A hist")
        rc, err = rio.result_close(ha)
        _assert_ok(rc, err, "close A")
        ha = c_void_p(None)
        rc, err = rio.write_matrix(hb, "mB2", 1, np.array([3.0]))
        _assert_ok(rc, err, "B matrix 2 after A close")
        rc, err = rio.write_hist1(hb, "dA", "hA", 2, 0.0, 1.0, [5.0, 6.0])
        _assert_ok(rc, err, "B hist same dir name as A")
    finally:
        if ha.value:
            rc, err = rio.result_close(ha)
            _assert_ok(rc, err, "close A finally")
        rc, err = rio.result_close(hb)
        _assert_ok(rc, err, "close B")

    with _uproot_open(pa) as f:
        assert [k.split(";")[0] for k in f.keys(recursive=False)] == [
            "legends", "mA", "dA"
        ], list(f.keys(recursive=False))
        assert f.classnames(recursive=True) == {
            "legends;1": "TTree",
            "mA;1": "TMatrixT<double>",
            "dA;1": "TDirectory",
            "dA/hA;1": "TH1F",
        }, f.classnames(recursive=True)
    with _uproot_open(pb) as f:
        assert [k.split(";")[0] for k in f.keys(recursive=False)] == [
            "mB", "dB", "mB2", "dA"
        ], list(f.keys(recursive=False))
        classes = f.classnames(recursive=True)
        assert "dB/hB;1" in classes and "dA/hA;1" in classes, classes
        assert "mA;1" not in classes and "legends;1" not in classes, classes
        _, _, vals_b = _matrix_values(f, "mB2")
        assert np.array_equal(vals_b, [3.0])


def _test_repeated_writes_overwrite_and_cycles():
    """Default Write() cycles for TTree/TMatrixD; kOverwrite for hists/labels."""
    rio = _rio()
    path = _tmp("result_repeated_writes.root")
    rc, h, err = rio.result_open(path, "RECREATE")
    _assert_ok(rc, err, "open repeated writes")
    try:
        # TTree / TMatrixD use default Write(): repeated calls create cycles.
        rc, err = rio.write_legends(h, ["first"])
        _assert_ok(rc, err, "legends 1")
        rc, err = rio.write_legends(h, ["second"])
        _assert_ok(rc, err, "legends 2")

        # TH1F/TH2F/axis labels use TObject::kOverwrite: single key updated.
        rc, err = rio.write_hist1(h, "d", "hdata", 2, 0.0, 1.0, [1.0, 2.0])
        _assert_ok(rc, err, "hist1 1")
        rc, err = rio.write_hist1(h, "d", "hdata", 2, 0.0, 1.0, [3.0, 4.0])
        _assert_ok(rc, err, "hist1 2")
        rc, err = rio.write_hist2(h, "d2", "hfit", 1, 0.0, 1.0, 2, 0.0, 1.0, [1.0, 2.0])
        _assert_ok(rc, err, "hist2 1")
        rc, err = rio.write_hist2(h, "d2", "hfit", 1, 0.0, 1.0, 2, 0.0, 1.0, [5.0, 6.0])
        _assert_ok(rc, err, "hist2 2")
        rc, err = rio.write_axis_labels(h, "d", "x0", "y0")
        _assert_ok(rc, err, "labels 1")
        rc, err = rio.write_axis_labels(h, "d", "x1", "y1")
        _assert_ok(rc, err, "labels 2")

        rc, err = rio.write_matrix(h, "m", 1, np.array([1.0]))
        _assert_ok(rc, err, "matrix 1")
        rc, err = rio.write_matrix(h, "m", 1, np.array([2.0]))
        _assert_ok(rc, err, "matrix 2")
        rc, err = rio.write_integrals(h, 1.0, 2.0, 3.0, 4.0, 1)
        _assert_ok(rc, err, "integrals 1")
        rc, err = rio.write_integrals(h, 5.0, 6.0, 7.0, 8.0, 2)
        _assert_ok(rc, err, "integrals 2")
    finally:
        rc, err = rio.result_close(h)
        _assert_ok(rc, err, "close repeated writes")

    with _uproot_open(path) as f:
        classes = f.classnames(recursive=True)
        # Histograms and labels have exactly one (overwritten) key, no cycles.
        assert "d/hdata;1" in classes and "d/hdata;2" not in classes, classes
        assert "d2/hfit;1" in classes and "d2/hfit;2" not in classes, classes
        assert "d/xlabel;1" in classes and "d/xlabel;2" not in classes, classes
        assert "d/ylabel;1" in classes and "d/ylabel;2" not in classes, classes
        _, _, h1vals = _read_hist1(f, "d/hdata")
        exp_h1 = np.array([np.float32(3.0), np.float32(4.0)], dtype=np.float64)
        assert np.array_equal(h1vals, exp_h1), h1vals
        _, _, _, h2vals = _read_hist2(f, "d2/hfit")
        exp_h2 = np.array(
            [[np.float32(5.0), np.float32(6.0)]], dtype=np.float64
        )
        assert np.array_equal(h2vals, exp_h2), h2vals
        assert str(f["d/xlabel"]) == "x1"
        assert str(f["d/ylabel"]) == "y1"

        # TTree / TMatrixD default Write() cycle semantics: both cycles exist.
        for cls, names in (
            ("TTree", ("legends;1", "legends;2")),
            ("TMatrixT<double>", ("m;1", "m;2")),
            ("TTree", ("integrals;1", "integrals;2")),
        ):
            for name in names:
                assert name in classes, (name, classes)
                assert classes[name] == cls, (name, classes[name])
        assert _legends_values(f, "legends;1") == [["first"]]
        assert _legends_values(f, "legends;2") == [["second"]]
        for cycle, expected in (("m;1", 1.0), ("m;2", 2.0)):
            nrows, ncols, vals = _matrix_values(f, cycle)
            assert (nrows, ncols) == (1, 1) and np.array_equal(vals, [expected])
        for cycle, expected in (
            ("integrals;1", (1.0, 2.0, 3.0, 4.0, 1)),
            ("integrals;2", (5.0, 6.0, 7.0, 8.0, 2)),
        ):
            t = f[cycle]
            assert t.num_entries == 1
            got = (
                float(t["N_rec"].array(library="np")[0]),
                float(t["W_rec"].array(library="np")[0]),
                float(t["N_gen"].array(library="np")[0]),
                float(t["W_gen"].array(library="np")[0]),
                int(t["npartials"].array(library="np")[0]),
            )
            assert got == expected, (cycle, got, expected)


def _test_tgen_semantics():
    rio = _rio()
    masses = np.array([0.493677, 0.493677, 0.134977], dtype=np.float64)
    mother = 1.86484

    # create + cached wtmax
    rc, h, err = rio.tgen_create(mother, masses, 0)
    _assert_ok(rc, err, "tgen_create seed=0")
    assert h is not None
    try:
        rc, wm1, err = rio.tgen_weight_max(h)
        _assert_ok(rc, err, "tgen_weight_max")
        assert math.isfinite(wm1) and wm1 > 0.0, wm1
        rc, wm2, err = rio.tgen_weight_max(h)
        _assert_ok(rc, err, "tgen_weight_max cached")
        assert wm1 == wm2

        # Batch 1: 5 events.
        rc, moms1, ws1, trials1, err = rio.tgen_generate(h, 5, 3)
        _assert_ok(rc, err, "tgen_generate 5")
        assert trials1 == 5
        assert moms1.shape == (5, 3, 4)
        assert np.isfinite(moms1).all()
        assert np.isfinite(ws1).all() and (ws1 > 0).all(), (ws1.min(), ws1.max())
        assert np.allclose(moms1[:, :, 0].sum(axis=1), mother, rtol=0, atol=1e-12)
        assert np.allclose(moms1[:, :, 1:].sum(axis=1), 0.0, rtol=0, atol=1e-12)
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(h)
        _assert_ok(rc, err, "diagnostics after batch 1")
        assert (sw, rs, rcnt) == (1, 1, 1), (sw, rs, rcnt)

        # Cached wtmax unchanged after generation.
        rc, wm3, err = rio.tgen_weight_max(h)
        _assert_ok(rc, err, "weight_max after generate")
        assert wm3 == wm1

        # n=0: no swap, no RNG/restore_count change.
        rc, no_moms, no_ws, trials0, err = rio.tgen_generate(h, 0, 3)
        _assert_ok(rc, err, "tgen_generate 0")
        assert trials0 == 0 and no_moms is None and no_ws is None
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(h)
        _assert_ok(rc, err, "diagnostics after n=0")
        assert (sw, rs, rcnt) == (0, 1, 1), (sw, rs, rcnt)

        # Batch 2 continues the same TRandom3 stream; n=0 did not consume RNG.
        rc, moms2, ws2, trials2, err = rio.tgen_generate(h, 2, 3)
        _assert_ok(rc, err, "tgen_generate 2")
        assert trials2 == 2
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(h)
        _assert_ok(rc, err, "diagnostics after batch 2")
        assert (sw, rs, rcnt) == (1, 1, 2), (sw, rs, rcnt)

        # Fresh handle: 2+2 cross-batch must equal 4 in one batch.
        rc, hb, err = rio.tgen_create(mother, masses, 0)
        _assert_ok(rc, err, "tgen_create fresh")
        try:
            rc, b1m, b1w, t1, err = rio.tgen_generate(hb, 2, 3)
            _assert_ok(rc, err, "fresh gen 2")
            rc, b2m, b2w, t2, err = rio.tgen_generate(hb, 2, 3)
            _assert_ok(rc, err, "fresh gen 2b")
            rc, hc, err = rio.tgen_create(mother, masses, 0)
            _assert_ok(rc, err, "tgen_create single batch")
            try:
                rc, c4m, c4w, t4, err = rio.tgen_generate(hc, 4, 3)
                _assert_ok(rc, err, "single batch 4")
                assert np.array_equal(np.concatenate([b1m, b2m]), c4m)
                assert np.array_equal(np.concatenate([b1w, b2w]), c4w)
            finally:
                rio.tgen_destroy(hc)
        finally:
            rio.tgen_destroy(hb)

        # set_seed resets the stream; diagnostics counters are preserved.
        rc, before_m, before_w, _, err = rio.tgen_generate(h, 2, 3)
        _assert_ok(rc, err, "before set_seed gen")
        rc, err = rio.tgen_set_seed(h, 42)
        _assert_ok(rc, err, "tgen_set_seed 42")
        rc, s1m, s1w, _, err = rio.tgen_generate(h, 2, 3)
        _assert_ok(rc, err, "gen after set_seed 42")
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(h)
        _assert_ok(rc, err, "diag after set_seed gen")
        assert rcnt == 4, (sw, rs, rcnt)  # 1 + 1(n=0?) no: see below
        rc, err = rio.tgen_set_seed(h, 42)
        _assert_ok(rc, err, "tgen_set_seed 42 again")
        rc, s2m, s2w, _, err = rio.tgen_generate(h, 2, 3)
        _assert_ok(rc, err, "gen after set_seed 42 again")
        assert np.array_equal(s1m, s2m) and np.array_equal(s1w, s2w)
        # weight_max still cached.
        rc, wm4, err = rio.tgen_weight_max(h)
        _assert_ok(rc, err, "weight_max after set_seed")
        assert wm4 == wm1
    finally:
        rio.tgen_destroy(h)

    # seed=0 effective seed == low 32 bits 0x7F4A7C15 (TGenPhaseSpaceSource compat).
    rc, a, err = rio.tgen_create(mother, masses, 0)
    _assert_ok(rc, err, "create seed=0")
    rc, b, err = rio.tgen_create(mother, masses, 0x7F4A7C15)
    _assert_ok(rc, err, "create seed=0x7F4A7C15")
    try:
        rc, am, aw, _, err = rio.tgen_generate(a, 4, 3)
        _assert_ok(rc, err, "gen seed0")
        rc, bm, bw, _, err = rio.tgen_generate(b, 4, 3)
        _assert_ok(rc, err, "gen low32")
        assert np.array_equal(am, bm) and np.array_equal(aw, bw)
    finally:
        rio.tgen_destroy(a)
        rio.tgen_destroy(b)

    # Same seed twice -> bitwise identical; set_seed(0) on a fresh handle equals
    # create(seed=0).
    rc, a, err = rio.tgen_create(mother, masses, 777)
    _assert_ok(rc, err, "create 777")
    rc, b, err = rio.tgen_create(mother, masses, 777)
    _assert_ok(rc, err, "create 777b")
    rc, c, err = rio.tgen_create(mother, masses, 1)
    _assert_ok(rc, err, "create 1")
    try:
        rc, m_a, w_a, _, err = rio.tgen_generate(a, 3, 3)
        _assert_ok(rc, err, "gen a")
        rc, m_b, w_b, _, err = rio.tgen_generate(b, 3, 3)
        _assert_ok(rc, err, "gen b")
        assert np.array_equal(m_a, m_b) and np.array_equal(w_a, w_b)
        rc, err = rio.tgen_set_seed(c, 0)
        _assert_ok(rc, err, "set_seed 0")
        rc, m_c, w_c, _, err = rio.tgen_generate(c, 3, 3)
        _assert_ok(rc, err, "gen c")
        rc, d, err = rio.tgen_create(mother, masses, 0)
        _assert_ok(rc, err, "create seed0 d")
        try:
            rc, m_d, w_d, _, err = rio.tgen_generate(d, 3, 3)
            _assert_ok(rc, err, "gen d")
            assert np.array_equal(m_c, m_d) and np.array_equal(w_c, w_d)
        finally:
            rio.tgen_destroy(d)
    finally:
        rio.tgen_destroy(a)
        rio.tgen_destroy(b)
        rio.tgen_destroy(c)

    # 2-body and 18-body edge cases.
    for n_d, m_d, mm in ((2, [0.2, 0.3], 1.0), (18, [0.1] * 18, 3.0)):
        rc, hd, err = rio.tgen_create(mm, m_d, 123)
        _assert_ok(rc, err, f"create n={n_d}")
        try:
            rc, wmx, err = rio.tgen_weight_max(hd)
            _assert_ok(rc, err, f"weight_max n={n_d}")
            assert math.isfinite(wmx) and wmx > 0.0, wmx
            rc, md, wd, tr, err = rio.tgen_generate(hd, 2, n_d)
            _assert_ok(rc, err, f"generate n={n_d}")
            assert md.shape == (2, n_d, 4) and tr == 2
            assert np.isfinite(md).all()
            assert np.allclose(md[:, :, 0].sum(axis=1), mm, atol=1e-12, rtol=0)
            assert np.allclose(md[:, :, 1:].sum(axis=1), 0.0, atol=1e-12, rtol=0)
            assert np.isfinite(wd).all() and (wd > 0).all()
        finally:
            rio.tgen_destroy(hd)

    # Invalid create/validation diagnostics.
    for masses_arg, needle in (
        (None, "at least 2"),
        ([0.1], "at least 2"),
        ([0.1] * 19, "18"),
        ([0.1] * 25, "18"),
    ):
        rc, h, err = rio.tgen_create(2.0, masses_arg, 0)
        n_bad = 0 if masses_arg is None else len(masses_arg)
        _assert_err(rc, err, EINVAL, f"tgen n={n_bad}", contains=(needle,))
        assert h is None

    e, n = rio.eb()
    null_h = c_void_p(123)
    rc = rio.lib.rootio_tgen_create(2.0, None, 2, 0, ctypes.byref(null_h), e, n)
    _assert_err(rc, _dec(e), EINVAL, "tgen null masses", contains=("daughter_masses",))
    assert null_h.value is None
    rc, h, err = rio.tgen_create(1.0, [0.9, 0.9], 0)
    _assert_err(rc, err, EINVAL, "tgen below threshold", contains=("SetDecay",))
    assert h is None
    for bad_mother in (0.0, -1.0, float("nan"), float("inf")):
        rc, h, err = rio.tgen_create(bad_mother, [0.1, 0.1], 0)
        _assert_err(rc, err, EINVAL, f"tgen bad mother {bad_mother}")
        assert h is None
    for bad_mass in (-0.1, float("nan"), float("inf")):
        rc, h, err = rio.tgen_create(1.0, [0.1, bad_mass], 0)
        _assert_err(rc, err, EINVAL, f"tgen bad daughter {bad_mass}")
        assert h is None

    # TGen API validation / diagnostics errors.
    rc, h, err = rio.tgen_create(mother, masses, 5)
    _assert_ok(rc, err, "create for invalid calls")
    try:
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(h)
        _assert_ok(rc, err, "initial diagnostics")
        assert (sw, rs, rcnt) == (0, 0, 0), (sw, rs, rcnt)

        # generate n<0: EINVAL, diagnostics untouched.
        rc, _, _, trials, err = rio.tgen_generate(h, -1, 3)
        _assert_err(rc, err, EINVAL, "tgen n<0")
        assert trials == 0
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(h)
        _assert_ok(rc, err, "diag after n<0")
        assert (sw, rs, rcnt) == (0, 0, 0), (sw, rs, rcnt)

        # Null outputs/inputs.
        e, n = rio.eb()
        rc = rio.lib.rootio_tgen_generate(h, 1, None, None, None, e, n)
        _assert_err(rc, _dec(e), EINVAL, "tgen generate null out_trials")
        e, n = rio.eb()
        rc = rio.lib.rootio_tgen_generate(h, 1, None, ctypes.byref(c_d()), ctypes.byref(c_ll()), e, n)
        _assert_err(rc, _dec(e), EINVAL, "tgen generate null momenta")
        e, n = rio.eb()
        rc = rio.lib.rootio_tgen_generate(h, 1, ctypes.byref(c_d()), None, ctypes.byref(c_ll()), e, n)
        _assert_err(rc, _dec(e), EINVAL, "tgen generate null weights")
        e, n = rio.eb()
        rc = rio.lib.rootio_tgen_generate(None, 0, None, None, ctypes.byref(c_ll()), e, n)
        _assert_err(rc, _dec(e), EINVAL, "tgen generate null handle")
        rc, wm, err = rio.tgen_weight_max(None)
        _assert_err(rc, err, EINVAL, "weight_max null handle")
        rc, err = rio.tgen_set_seed(None, 1)
        _assert_err(rc, err, EINVAL, "set_seed null handle")
        rc, sw, rs, rcnt, err = rio.tgen_diagnostics(None)
        _assert_err(rc, err, EINVAL, "diagnostics null handle")
        e, n = rio.eb()
        rc = rio.lib.rootio_tgen_diagnostics(h, None, None, None, e, n)
        _assert_err(rc, _dec(e), EINVAL, "diagnostics null outputs")
        e, n = rio.eb()
        rc = rio.lib.rootio_tgen_weight_max(h, None, e, n)
        _assert_err(rc, _dec(e), EINVAL, "weight_max null out")
    finally:
        rio.tgen_destroy(h)

    # destroy idempotency.
    rc, h, err = rio.tgen_create(mother, masses, 1)
    _assert_ok(rc, err, "create for destroy")
    rio.tgen_destroy(h)
    assert h.value is None
    rio.tgen_destroy(h)
    rio.lib.rootio_tgen_destroy(None)
    empty = c_void_p(None)
    rio.lib.rootio_tgen_destroy(ctypes.byref(empty))


def _test_error_buffer_behaviour():
    rio = _rio()
    # Error text is truncated safely with NUL termination for tiny buffers.
    tiny = ctypes.create_string_buffer(16)
    rc = rio.lib.rootio_reader_open(
        _b(str(_tmp("missing_for_tiny.root"))), b"events",
        ctypes.byref(c_void_p()), tiny, 8,
    )
    _assert_err(rc, _dec(tiny), EIO, "tiny error buffer")
    assert tiny.raw[7] == 0, tiny.raw
    assert len(_dec(tiny)) == 7, _dec(tiny)

    # err == NULL / errcap == 0 is accepted everywhere.
    h_out = c_void_p()
    rc = rio.lib.rootio_reader_open(
        _b(str(_tmp("missing_for_null_err.root"))), b"events",
        ctypes.byref(h_out), None, 0,
    )
    assert rc == EIO and h_out.value is None
    assert rio.lib.rootio_check(None, 0) == OK
    rc = rio.lib.rootio_result_open(
        _b(str(_tmp("bad") )), b"BOGUS", ctypes.byref(h_out), None, 0
    )
    assert rc == EINVAL and h_out.value is None


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _collect_tests():
    return [
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("_test_") and callable(obj)
    ]


def run_all(verbose=True):
    tests = _collect_tests()
    passed = 0
    failed = []
    for name, fn in tests:
        label = name[len("_test_"):]
        import time as _time
        t0 = _time.monotonic()
        try:
            fn()
        except Exception:
            failed.append((label, traceback.format_exc()))
            if verbose:
                print(f"FAIL {label} ({_time.monotonic() - t0:.1f}s)")
        else:
            passed += 1
            if verbose:
                print(f"PASS {label} ({_time.monotonic() - t0:.1f}s)")
    st = _STATE
    if verbose and st is not None:
        print(
            f"rootio ABI: ROOT {st['info']['version']}, so={st['so']} ({st['so_how']}), "
            f"{passed}/{len(tests)} passed"
        )
    for label, tb in failed:
        print(f"--- {label} ---\n{tb}", file=sys.stderr)
    return passed, failed


def test_rootio_abi_suite():
    """Pytest entry: run the complete suite in a child process."""
    cmd = [sys.executable, str(HERE), "--child"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if p.returncode != 0:
        tail_out = "\n".join(p.stdout.splitlines()[-80:])
        tail_err = "\n".join(p.stderr.splitlines()[-80:])
        raise AssertionError(
            f"rootio ABI suite failed (rc={p.returncode})\n"
            f"--- stdout tail ---\n{tail_out}\n--- stderr tail ---\n{tail_err}"
        )


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--list" in args:
        for name, _ in _collect_tests():
            print(name[len("_test_"):])
        return 0
    passed, failed = run_all(verbose=True)
    st = _STATE
    if st is not None:
        shutil.rmtree(st["tmpdir"], ignore_errors=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
