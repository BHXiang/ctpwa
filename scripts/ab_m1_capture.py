#!/usr/bin/env python3
"""M1 clean-parent A/B 捕获（单侧实现）。

抓取一个 CTPWA 构建（clean parent `b901672` 或当前 HEAD）的公开行为快照：

1. 静态模型摘要（`DecayInfo` 公开 API）：`isValid` / `nAmplitudes` / `nFreeParams` /
   `amplitudeNames` / `resonanceNames` / `paramNames` / `resonanceParamNames` /
   `hasCouplingMatrix` / `exactchains()` / `amplitudes()` / `chains()` 逐链字段；
   HEAD 额外记录 M1 新增 API（`errors()` / `profile()` / `parameterPlan(0|1)`）。
2. 默认打印输出：`print(0/1/2/3)`、`summary()`、`printParamNames()`、
   `printExactChains()` 与每条链的 `ChainView.print()`。C++ 打印走 fd 1，
   脚本用 fd 级重定向捕获原始字节（避免与 Python 缓冲交错）。
3. ROOT 输出（代表配置）：固定 seed 参数向量（与 `scripts/ab_fingerprint.py` 的
   `make_params` 完全一致），调用 `writeResult(params, path, 0)` 与
   `writeResult(params, path, 1)`（`is_saved_weight=1`），用 uproot 提取对象名 /
   类名 / TTree 分支与类型 / TMatrix 数值 / 小树完整值 / 逐事件树的统计摘要。

本脚本只依赖公开 Python API，因此同一份脚本可分别以 parent 与 HEAD 的
`ctpwa` 包运行（由 `scripts/ab_m1_parent_vs_head.py` 负责切换环境）：

    # parent（clean b901672 worktree；cwd=parent/tests 保证 ./data 相对路径解析）
    cd build/ab_parent/tests && PYTHONPATH=.. CTPWA_QUIET=1 \
        python3 ../../../scripts/ab_m1_capture.py --label parent --out <dir>/capture_parent.json
    # head
    cd tests && PYTHONPATH=.. CTPWA_QUIET=1 \
        python3 ../scripts/ab_m1_capture.py --label head --out <dir>/capture_head.json

本脚本只读仓库，写 `--out` 与 `--root-dir`（应为 ignored 的 build 目录）。
"""
from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 默认配置集
# ---------------------------------------------------------------------------
# 静态/打印 A/B：覆盖 simple/with_trans/custom/constraints_fix/var_equal/trans_multi/
# example，以及 H1/H2 关注的其他形状（ident/Flatte/interp/dupjp/free_phsp/nested_free）。
DEFAULT_STATIC_CONFIGS = [
    "simple",
    "with_trans",
    "no_trans",
    "custom",
    "constraints_fix",
    "constraints_equal",       # var_equal
    "constraints_range",
    "trans_multi",
    "trans_multi_step",
    "flatte",
    "interp",
    "ident2",
    "ident3",
    "dupjp",
    "free_phsp",
    "nested_free",
    "example",                 # ../example/config.yml（K1_1410 恢复）
]
# ROOT 输出 A/B：simple + 带 trans 的 with_trans + B2 敏感（var_equal/custom）。
DEFAULT_ROOT_CONFIGS = ["simple", "with_trans", "constraints_equal", "custom"]

PRINT_CALLS = [
    ("print_0", lambda d: d.print(0)),
    ("print_1", lambda d: d.print(1)),
    ("print_2", lambda d: d.print(2)),
    ("print_3", lambda d: d.print(3)),
    ("summary", lambda d: d.summary()),
    ("printParamNames", lambda d: d.printParamNames()),
    ("printExactChains", lambda d: d.printExactChains()),
]

PARAMS_SEED = 20240917
TRUNC = 4000  # 捕获构造期 stdout/stderr 的最大长度（仅用于告警记录）

_LIBC = None


def _flush_all():
    """刷新 Python 与 C stdio 缓冲（C++ 打印可能穿过 stdio）。"""
    import sys as _sys
    for s in (_sys.stdout, _sys.stderr):
        try:
            s.flush()
        except Exception:
            pass
    try:
        global _LIBC
        if _LIBC is None:
            _LIBC = ctypes.CDLL(None)
        _LIBC.fflush(None)
    except Exception:
        pass


def capture_fds(fn, fds=(1, 2), tmpdir=None):
    """在 fd 级捕获 fn 执行期间的 stdout/stderr；返回 (result, streams, error)。"""
    _flush_all()
    files = {}
    saved = {}
    for fd in fds:
        tf = tempfile.NamedTemporaryFile(delete=False, dir=tmpdir, prefix=f"abcap{fd}_")
        files[fd] = tf.name
        saved[fd] = os.dup(fd)
        os.dup2(tf.fileno(), fd)
        tf.close()
    result = None
    err = None
    try:
        result = fn()
    except Exception as ex:  # 记录而不中断整体捕获
        err = f"{type(ex).__name__}: {ex}"
    finally:
        _flush_all()
        for fd in fds:
            try:
                os.dup2(saved[fd], fd)
            finally:
                os.close(saved[fd])
    streams = {}
    for fd, path in files.items():
        try:
            txt = Path(path).read_text(encoding="utf-8", errors="replace")
        except Exception as ex:
            txt = f"<read-error: {ex}>"
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        streams[fd] = txt
    return result, streams, err


def _trunc(s, n=TRUNC):
    s = s or ""
    return s if len(s) <= n else s[:n] + f"\n...[truncated {len(s) - n} chars]"


def resolve_config(name):
    """配置名 → 相对 cwd（应为对应树的 tests/ 目录）的路径。"""
    if name in ("example", "../example/config.yml"):
        return "../example/config.yml"
    if name.startswith("configs/") or name.startswith("../") or name.startswith("/"):
        return name
    return f"configs/{name}.yml"


# ---------------------------------------------------------------------------
# 静态模型摘要
# ---------------------------------------------------------------------------
COMMON_FIELDS = [
    ("isValid", lambda d: bool(d.isValid())),
    ("nAmplitudes", lambda d: int(d.nAmplitudes())),
    ("nFreeParams", lambda d: int(d.nFreeParams())),
    ("amplitudeNames", lambda d: list(d.amplitudeNames())),
    ("resonanceNames", lambda d: list(d.resonanceNames())),
    ("paramNames", lambda d: list(d.paramNames())),
    ("resonanceParamNames", lambda d: list(d.resonanceParamNames())),
    ("hasCouplingMatrix", lambda d: bool(d.hasCouplingMatrix())),
    ("exactchains", lambda d: list(d.exactchains())),
    ("amplitudes", lambda d: list(d.amplitudes())),
]


def extract_common(d):
    out = {}
    for name, fn in COMMON_FIELDS:
        try:
            out[name] = fn(d)
        except Exception as ex:
            out[name] = {"__error__": f"{type(ex).__name__}: {ex}"}
    chains = []
    try:
        for i, c in enumerate(d.chains()):
            entry = {}
            for attr in ("name", "topology", "steps", "intermediates", "amplitude_names"):
                try:
                    entry[attr] = getattr(c, attr)
                except Exception as ex:
                    entry[attr] = {"__error__": f"{type(ex).__name__}: {ex}"}
            for fn_name, fn in (
                ("amplitudes", lambda: list(c.amplitudes())),
                ("exactchains", lambda: list(c.exactchains())),
                ("counts", lambda: list(c.counts())),
            ):
                try:
                    entry[fn_name] = fn()
                except Exception as ex:
                    entry[fn_name] = {"__error__": f"{type(ex).__name__}: {ex}"}
            chains.append(entry)
    except Exception as ex:
        chains = [{"__error__": f"{type(ex).__name__}: {ex}"}]
    out["chains"] = chains
    return out


def _profile_dict(p):
    return {
        "nChains": int(p.nChains),
        "nWaves": int(p.nWaves),
        "nBlocks": int(p.nBlocks),
        "nAmplitudes": int(p.nAmplitudes),
        "nSlGroups": int(p.nSlGroups),
        "nPartialWaves": int(p.nPartialWaves),
        "nSlTotal": int(p.nSlTotal),
        "nSigmaTotal": int(p.nSigmaTotal),
        "nTheta": int(p.nTheta),
        "slcombsPerJp": [int(x) for x in p.slcombsPerJp],
        "nsigmaPerJp": [int(x) for x in p.nsigmaPerJp],
    }


def _plan_summary(plan):
    th = plan.theta
    slots = []
    try:
        for s in th.slots:
            slots.append({
                "name": s.name,
                "blockIndex": int(s.blockIndex),
                "resonanceIndex": int(s.resonanceIndex),
                "paramIndex": int(s.paramIndex),
                "initValue": float(s.initValue),
                "lower": float(s.lower),
                "upper": float(s.upper),
            })
    except Exception as ex:
        slots = [{"__error__": f"{type(ex).__name__}: {ex}"}]
    cp = plan.coupling
    return {
        "specName": str(plan.specName),
        "nVector": int(plan.nVector()),
        "nTheta": int(plan.nTheta()),
        "nParams": int(plan.nParams()),
        "paramNames": list(plan.paramNames()),
        "couplingParamNames": list(plan.couplingParamNames()),
        "thetaParamNames": list(plan.thetaParamNames()),
        "thetaSlots": slots,
        "thetaNames": list(th.names()),
        "thetaGhosts": [
            {
                "memberBlock": int(g.memberBlock),
                "memberResonance": int(g.memberResonance),
                "memberParam": int(g.memberParam),
                "ownerSlot": int(g.ownerSlot),
            }
            for g in th.varEqualGhosts
        ],
        "conjugateBroadcasts": [
            {
                "memberBlock": int(b.memberBlock),
                "memberResonance": int(b.memberResonance),
                "ownerBlock": int(b.ownerBlock),
                "ownerResonance": int(b.ownerResonance),
            }
            for b in th.conjugateBroadcasts
        ],
        "coupling": {
            "nAmps": int(cp.nAmps),
            "nFree": int(cp.nFree),
            "nChainFree": int(cp.nChainFree),
            "nStepFree": int(cp.nStepFree),
            "isComplexLinear": bool(cp.isComplexLinear),
            "kind": str(cp.kind),
            "paramNames": list(cp.paramNames),
            "chainNames": list(cp.chainNames),
            "ampChain": list(cp.ampChain),
            "ampChainRatio": [float(x) for x in cp.ampChainRatio],
            "ampStepParams": [list(x) for x in cp.ampStepParams],
        },
        "profile": _profile_dict(plan.profile),
    }


def extract_m1_added(d):
    """HEAD-only API（parent b901672 无这些接口）。"""
    out = {}
    if hasattr(d, "errors"):
        try:
            out["errors"] = list(d.errors())
        except Exception as ex:
            out["errors"] = {"__error__": f"{type(ex).__name__}: {ex}"}
    else:
        out["errors"] = None
    if hasattr(d, "profile"):
        try:
            out["profile"] = _profile_dict(d.profile())
        except Exception as ex:
            out["profile"] = {"__error__": f"{type(ex).__name__}: {ex}"}
    else:
        out["profile"] = None
    plans = {}
    if hasattr(d, "parameterPlan"):
        for mode in (0, 1):
            try:
                plans[str(mode)] = _plan_summary(d.parameterPlan(mode))
            except Exception as ex:
                plans[str(mode)] = {"__error__": f"{type(ex).__name__}: {ex}"}
    else:
        plans = None
    out["parameterPlan"] = plans
    out["api_present"] = {
        "errors": hasattr(d, "errors"),
        "profile": hasattr(d, "profile"),
        "parameterPlan": hasattr(d, "parameterPlan"),
    }
    return out


def capture_one_static(ctpwa, name, tmpdir):
    cfg = resolve_config(name)
    rec = {"name": name, "config": cfg}
    # capture_fds 返回 fn 的返回值，即构造出的 DecayInfo（构造期告警一并捕获）
    # 向后兼容：公共 API 精简后为 ctpwa.decayinfo；旧构建（clean-parent b901672）
    # 仍只有 ctpwa.DecayInfo。A/B 用同一脚本同时驱动 parent/head，两种名字都接受。
    decayinfo_cls = getattr(ctpwa, "decayinfo", None)
    if decayinfo_cls is None:
        decayinfo_cls = getattr(ctpwa, "DecayInfo")
    d, streams, err = capture_fds(lambda: decayinfo_cls(cfg), tmpdir=tmpdir)
    if err is not None or d is None:
        rec["construct"] = {"ok": False, "error": err or "DecayInfo() returned None",
                            "stdout": _trunc(streams.get(1, "")),
                            "stderr": _trunc(streams.get(2, ""))}
        return rec
    rec["construct"] = {"ok": True,
                        "stdout": _trunc(streams.get(1, "")),
                        "stderr": _trunc(streams.get(2, ""))}
    rec["fields"] = extract_common(d)
    rec["m1_added"] = extract_m1_added(d)

    prints = {}
    for key, fn in PRINT_CALLS:
        _, out_streams, e = capture_fds(lambda fn=fn: fn(d), tmpdir=tmpdir)
        entry = {"stdout": out_streams.get(1, ""), "stderr": out_streams.get(2, "")}
        if e is not None:
            entry["error"] = e
        prints[key] = entry
    # 每条链的 ChainView.print()
    try:
        chain_objs = list(d.chains())
    except Exception:
        chain_objs = []
    for i, c in enumerate(chain_objs):
        _, out_streams, e = capture_fds(lambda c=c: c.print(), tmpdir=tmpdir)
        entry = {"stdout": out_streams.get(1, ""), "stderr": out_streams.get(2, "")}
        if e is not None:
            entry["error"] = e
        prints[f"chain_{i}_print"] = entry
    rec["prints"] = prints
    return rec


# ---------------------------------------------------------------------------
# ROOT 输出
# ---------------------------------------------------------------------------
def make_params(ana):
    """与 scripts/ab_fingerprint.py::make_params 完全一致的固定 seed 参数向量。"""
    import torch
    n = ana.getNVector()
    nt = ana.getNFreeTheta()
    p = torch.zeros(2 * n + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator(device="cpu").manual_seed(PARAMS_SEED)
    if n > 1:
        p[1:n] = torch.rand(n - 1, generator=g) * 0.5
        p[n + 1:2 * n] = (torch.rand(n - 1, generator=g) - 0.5) * 0.5
    if nt:
        p[2 * n:] = ana.getFreeResParams()[0].to(torch.float64)
    return p


def _np_stats(arr):
    import numpy as np
    v = np.asarray(arr).reshape(-1)
    n = int(v.size)
    info = {"n": n, "shape": list(np.asarray(arr).shape), "dtype": str(v.dtype)}
    if n == 0:
        info.update({"min": None, "max": None, "mean": None, "sum": None,
                     "first": [], "last": [], "samples": [], "sample_indices": []})
        return info
    if np.issubdtype(v.dtype, np.number) or np.issubdtype(v.dtype, np.bool_):
        f = v.astype(np.float64, copy=False)
        info.update({
            "min": float(f.min()),
            "max": float(f.max()),
            "mean": float(f.mean()),
            "sum": float(f.sum()),
            "sha256_f64": hashlib.sha256(
                np.ascontiguousarray(f).tobytes()).hexdigest(),
            "first": [float(x) for x in f[:5]],
            "last": [float(x) for x in f[-5:]],
        })
        if n <= 16:
            info["values"] = [float(x) for x in f]
        else:
            idx = sorted(set(int(round(i * (n - 1) / 7)) for i in range(8)))
            info["sample_indices"] = idx
            info["samples"] = [float(f[i]) for i in idx]
    else:
        def _conv(x):
            if isinstance(x, (str, bytes)):
                return str(x)
            try:
                return [str(y) for y in x]
            except TypeError:
                return str(x)
        info["kind"] = "non-numeric"
        info["first"] = [_conv(x) for x in v[:2]]
        info["sha256_json"] = hashlib.sha256(
            json.dumps([_conv(x) for x in v], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        if n <= 8:
            info["values"] = [_conv(x) for x in v]
    return info


def extract_tree(o):
    branches = []
    try:
        typenames = o.typenames()
    except Exception:
        typenames = {}
    try:
        arrays = o.arrays(library="np")
    except Exception as ex:
        return {"class": "TTree", "num_entries": int(getattr(o, "num_entries", 0)),
                "branch_order": list(typenames.keys()),
                "typenames": {k: str(v) for k, v in typenames.items()},
                "branches": {}, "extract_error": f"{type(ex).__name__}: {ex}"}
    order = list(typenames.keys()) or list(arrays.keys())
    for b in order:
        if b not in arrays:
            branches.append({"name": b, "typename": str(typenames.get(b, "")),
                             "missing": True})
            continue
        st = _np_stats(arrays[b])
        branches.append({"name": b, "typename": str(typenames.get(b, "")), **st})
    return {
        "class": "TTree",
        "num_entries": int(getattr(o, "num_entries", 0)),
        "branch_order": order,
        "typenames": {k: str(v) for k, v in typenames.items()},
        "branches": branches,
    }


def extract_root_file(path):
    """用 uproot 提取 ROOT 文件对象名/类/分支/数值（大数组只存统计摘要+采样）。"""
    import uproot
    out = {"file": str(path), "file_size": os.path.getsize(path), "objects": {}}
    with uproot.open(str(path)) as f:
        keys = list(f.keys(recursive=False))
        out["keys"] = [k.split(";")[0] for k in keys]
        for key in keys:
            base = key.split(";")[0]
            cls = str(f.classname_of(key))
            o = f[key]
            if cls.startswith("TTree"):
                ent = extract_tree(o)
            elif cls.startswith("TMatrixT"):
                ent = {
                    "class": cls,
                    "rows": int(o.member("fNrows")),
                    "cols": int(o.member("fNcols")),
                    "elements": [float(x) for x in o.member("fElements")],
                }
            elif cls.startswith("TH1") or cls.startswith("TH2"):
                ent = {"class": cls}
                try:
                    ent["values"] = [float(x) for x in o.values()]
                    ent["edges"] = [float(x) for x in o.axis().edges()]
                except Exception as ex:
                    ent["extract_error"] = f"{type(ex).__name__}: {ex}"
            else:
                ent = {"class": cls}
                try:
                    mem = o.members
                    if isinstance(mem, dict):
                        ent["members"] = {
                            k: (float(v) if isinstance(v, (int, float)) else
                                [float(x) for x in v] if hasattr(v, "__len__") and
                                not isinstance(v, str) else str(v))
                            for k, v in mem.items()
                        }
                except Exception as ex:
                    ent["extract_error"] = f"{type(ex).__name__}: {ex}"
            out["objects"][base] = ent
    return out


def capture_one_root(ctpwa, name, root_dir, tmpdir):
    import torch  # noqa: F401（make_params 需要）
    cfg = resolve_config(name)
    rec = {"name": name, "config": cfg}
    t0 = time.time()
    try:
        ana = ctpwa.analysis(cfg)
        n, nt = ana.getNVector(), ana.getNFreeTheta()
        p = make_params(ana)
        rec.update({
            "n_vector": int(n),
            "n_theta": int(nt),
            "params": [float(x) for x in p],
            "params_seed": PARAMS_SEED,
        })
        pth = Path(root_dir)
        pth.mkdir(parents=True, exist_ok=True)
        out0 = pth / f"{name}_writeResult_0.root"
        out1 = pth / f"{name}_writeResult_sw.root"
        _, s0, e0 = capture_fds(lambda: ana.writeResult(p, str(out0), 0), tmpdir=tmpdir)
        if e0 is not None:
            rec["writeResult_0"] = {"ok": False, "error": e0,
                                    "stderr": _trunc(s0.get(2, ""))}
        else:
            rec["writeResult_0"] = {
                "ok": True, "path": str(out0),
                "stderr": _trunc(s0.get(2, "")),
                "root": extract_root_file(out0),
            }
        _, s1, e1 = capture_fds(lambda: ana.writeResult(p, str(out1), 1), tmpdir=tmpdir)
        if e1 is not None:
            rec["writeResult_sw"] = {"ok": False, "error": e1,
                                     "stderr": _trunc(s1.get(2, ""))}
        else:
            rec["writeResult_sw"] = {
                "ok": True, "path": str(out1),
                "stderr": _trunc(s1.get(2, "")),
                "root": extract_root_file(out1),
            }
    except Exception as ex:
        rec["error"] = f"{type(ex).__name__}: {ex}"
    rec["elapsed_s"] = round(time.time() - t0, 3)
    return rec


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def _env_info(ctpwa):
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cwd": os.getcwd(),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "CTPWA_QUIET": os.environ.get("CTPWA_QUIET"),
        "CTPWA_BACKEND": os.environ.get("CTPWA_BACKEND"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "argv": sys.argv,
        "script": str(Path(__file__).resolve()),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(),
    }
    try:
        import torch
        env["torch"] = torch.__version__
        env["torch_num_threads"] = int(torch.get_num_threads())
    except Exception as ex:
        env["torch_error"] = str(ex)
    try:
        import uproot
        env["uproot"] = uproot.__version__
    except Exception as ex:
        env["uproot_error"] = str(ex)
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except Exception:
        pass
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="head", help="本次捕获标签（parent/head/...）")
    ap.add_argument("--out", required=True, help="输出 capture JSON 路径")
    ap.add_argument("--static-configs", default=",".join(DEFAULT_STATIC_CONFIGS))
    ap.add_argument("--root-configs", default=",".join(DEFAULT_ROOT_CONFIGS))
    ap.add_argument("--skip-static", action="store_true")
    ap.add_argument("--skip-root", action="store_true")
    ap.add_argument("--root-dir", default=None,
                    help="ROOT 原始文件输出目录（默认 <out 同目录>/root_files）")
    ap.add_argument("--tmp-dir", default=None,
                    help="fd 捕获临时文件目录（默认系统临时目录）")
    args = ap.parse_args()

    static_cfgs = [c.strip() for c in args.static_configs.split(",") if c.strip()]
    root_cfgs = [c.strip() for c in args.root_configs.split(",") if c.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root_dir = Path(args.root_dir) if args.root_dir else out_path.parent / "root_files"

    import ctpwa

    data = {
        "schema_version": 1,
        "kind": "ab_m1_capture",
        "label": args.label,
        "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "ctpwa": {
            "file": ctpwa.__file__,
            "backend": ctpwa.backend(),
            "build_info": ctpwa.build_info(),
        },
        "env": _env_info(ctpwa),
        "static_configs": static_cfgs,
        "root_configs": root_cfgs,
        "static": {},
        "root": {},
    }
    print(f"[ab_m1_capture] label={args.label} ctpwa={ctpwa.__file__} "
          f"build={ctpwa.build_info()}", file=sys.stderr)

    if not args.skip_static:
        for name in static_cfgs:
            print(f"[ab_m1_capture] static {name} ...", file=sys.stderr)
            data["static"][name] = capture_one_static(ctpwa, name, args.tmp_dir)
    if not args.skip_root:
        for name in root_cfgs:
            print(f"[ab_m1_capture] root {name} ...", file=sys.stderr)
            data["root"][name] = capture_one_root(ctpwa, name, root_dir, args.tmp_dir)

    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[ab_m1_capture] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
