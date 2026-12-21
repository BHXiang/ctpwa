"""运行 provenance 记录/校验（doc/pytest-development-guide.md §7.4.3）。

记录并校验：源码 commit（含 dirty）、ctpwa.build_info()、CUDA 架构/设备、
tests 树（configs/data/golden/baselines + 测试源码）hash、运行环境。

用法（runner 脚本调用）::

    python3 -m support.provenance --out build/pytest-artifacts/prov.json
    python3 -m support.provenance --expect build/pytest-artifacts/prov.json --require-cuda --min-gpus 2
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .paths import REPO_ROOT, TESTS_DIR

_HASH_SUFFIXES = (".py", ".yml", ".yaml", ".json", ".dat", ".txt", ".root")
_EXCLUDE_PARTS = {"__pycache__", ".pytest_cache", "outputs", ".ipynb_checkpoints"}


def git_info() -> dict:
    info: dict = {"head": None, "dirty": None, "status": []}
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
            text=True, timeout=10,
        )
        if out.returncode == 0:
            info["head"] = out.stdout.strip()
        out = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
            text=True, timeout=10,
        )
        if out.returncode == 0:
            lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
            info["dirty"] = bool(lines)
            info["status"] = lines[:200]
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _iter_tests_files():
    for p in sorted(TESTS_DIR.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix not in _HASH_SUFFIXES:
            continue
        rel = p.relative_to(TESTS_DIR)
        if any(part in _EXCLUDE_PARTS for part in rel.parts):
            continue
        if any(part.startswith("_gen_") for part in rel.parts):
            continue
        if rel.parts and rel.parts[0] in ("tmp",):
            continue
        # hardware/golden 等资产也纳入；忽略临时构造产物
        yield p, rel


def tests_tree_hash() -> dict:
    """tests 树 hash：相对路径 + 内容，覆盖 configs/data/golden/baselines/测试源码。"""
    h = hashlib.sha256()
    count = 0
    for p, rel in _iter_tests_files():
        h.update(rel.as_posix().encode("utf-8"))
        h.update(b"\0")
        try:
            h.update(p.read_bytes())
        except OSError:
            continue
        h.update(b"\0")
        count += 1
    return {"sha256": h.hexdigest(), "files": count}


def cuda_arch() -> dict:
    import torch

    build_targets = _cuda_so_build_targets()
    out: dict = {
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "devices": [],
        # _cuda.so fatbin 实际目标架构（cuobjdump --list-elf）；无法读取时回退 env。
        # 用于校验“当前设备能否运行这份构建产物”（sm_80 构建不能跑 sm_120）。
        "build_targets": build_targets,
    }
    if out["cuda_available"]:
        for i in range(out["device_count"]):
            try:
                cap = torch.cuda.get_device_capability(i)
                out["devices"].append(
                    {
                        "index": i,
                        "name": torch.cuda.get_device_name(i),
                        "capability": f"sm{cap[0]}{cap[1]}",
                        "total_gb": round(
                            torch.cuda.get_device_properties(i).total_memory / 1024**3, 2
                        ),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                out["devices"].append({"index": i, "error": f"{type(exc).__name__}: {exc}"})
    return out


def _normalize_arch(token: str) -> str:
    """把 ``sm_120`` / ``sm120`` / ``12.0`` / ``8.0+PTX`` 归一成 ``120`` / ``80``。"""
    t = str(token).strip().lower().split("+")[0]
    for prefix in ("sm_", "compute_", "sm", "compute"):
        if t.startswith(prefix):
            t = t[len(prefix):]
            break
    return t.replace(".", "").replace("-", "")


def _arch_covers(build_arch: str, device_capability: str) -> bool:
    """构建目标是否覆盖设备 capability（``90a`` 视为覆盖 ``90``，反之亦然）。"""
    b = _normalize_arch(build_arch)
    d = _normalize_arch(device_capability)
    if not b or not d:
        return False
    return b == d or b.rstrip("a") == d.rstrip("a")


def _env_arch_tokens() -> list[str]:
    raw = os.environ.get("TORCH_CUDA_ARCH_LIST") or ""
    tokens = [x.strip() for x in re.split(r"[;,\s]+", raw) if x.strip()]
    return [f"sm_{_normalize_arch(x)}" for x in tokens]


def _cuda_so_build_targets() -> dict:
    """记录并解析 ``ctpwa/_cuda.so`` 的实际 fatbin 架构（不加载/不执行它）。"""
    so = REPO_ROOT / "ctpwa" / "_cuda.so"
    info: dict = {
        "so_path": "ctpwa/_cuda.so",
        "exists": so.is_file(),
        "mtime": None,
        "source": None,
        "arches": [],
    }
    if not so.is_file():
        env = _env_arch_tokens()
        if env:
            info.update(source="env(TORCH_CUDA_ARCH_LIST)", arches=env)
        return info
    try:
        info["mtime"] = datetime.datetime.fromtimestamp(
            so.stat().st_mtime, tz=datetime.timezone.utc
        ).isoformat()
    except OSError:
        pass
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump:
        try:
            out = subprocess.run(
                [cuobjdump, "--list-elf", str(so)],
                capture_output=True, text=True, timeout=30,
            )
            if out.returncode == 0:
                arches = sorted(
                    {f"sm_{m}" for m in re.findall(r"sm_(\d+[a-z]?)", out.stdout)}
                )
                if arches:
                    info.update(source="cuobjdump", arches=arches)
                    return info
        except Exception:  # noqa: BLE001 — 探测失败回退 env
            pass
    env = _env_arch_tokens()
    if env:
        info.update(source="env(TORCH_CUDA_ARCH_LIST)", arches=env)
    return info


def _build_targets_from_cuda(cuda: dict | None) -> list[str]:
    """取一份 provenance 的构建目标架构列表（fatbin 优先，其次 env 记录）。"""
    cuda = cuda or {}
    bt = cuda.get("build_targets") or {}
    arches = list(bt.get("arches") or [])
    if arches:
        return arches
    raw = cuda.get("torch_cuda_arch_list") or ""
    return [f"sm_{_normalize_arch(x)}" for x in re.split(r"[;,\s]+", raw) if x.strip()]


def _device_signature(cuda: dict | None) -> list[tuple[str, str]]:
    devs = (cuda or {}).get("devices") or []
    out: list[tuple[str, str]] = []
    for d in devs:
        cap = d.get("capability")
        if cap:
            out.append((str(cap), str(d.get("name") or "")))
    return out


def build_facts() -> dict:
    import ctpwa

    try:
        info = dict(ctpwa.build_info())
    except Exception as exc:  # noqa: BLE001
        info = {"error": f"{type(exc).__name__}: {exc}"}
    return {"backend": ctpwa.backend(), "build_info": info}


def collect_provenance() -> dict:
    import torch

    return {
        "schema": 1,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "cwd": os.getcwd(),
        "git": git_info(),
        "tests_tree": tests_tree_hash(),
        "build": build_facts(),
        "cuda": cuda_arch(),
        "env": {
            "CTPWA_DEVICE": os.environ.get("CTPWA_DEVICE"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "torch_num_threads": int(torch.get_num_threads()),
            "CTPWA_REQUIRE_MULTIGPU": os.environ.get("CTPWA_REQUIRE_MULTIGPU"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }


def compare_provenance(expected: dict, actual: dict, *,
                       require_same_hardware: bool = False) -> list[str]:
    """返回不匹配项（空列表 = 一致）。

    默认校验（本机→集群必须对齐）：
    - git commit、tests 树 hash、backend、precision/complex_bytes、build_info.commit；
    - **CUDA 目标兼容性**：actual 的 ``_cuda.so`` 构建目标必须覆盖 actual 设备
      capability（抓 sm_80 构建误跑 sm_120 / 旧产物架构不对）。
    ``require_same_hardware=True`` 时额外校验 expected/actual 的设备型号与构建
    目标架构完全一致（同机复跑/严格对照；本机→集群换卡重建时不要开）。
    """
    problems: list[str] = []
    exp_git = (expected.get("git") or {}).get("head")
    act_git = (actual.get("git") or {}).get("head")
    if exp_git and act_git and exp_git != act_git:
        problems.append(f"git head 不一致: expected={exp_git} actual={act_git}")
    exp_hash = (expected.get("tests_tree") or {}).get("sha256")
    act_hash = (actual.get("tests_tree") or {}).get("sha256")
    if exp_hash and act_hash and exp_hash != act_hash:
        problems.append(
            f"tests 树 hash 不一致: expected={exp_hash[:16]}... actual={act_hash[:16]}..."
        )
    exp_b = expected.get("build") or {}
    act_b = actual.get("build") or {}
    for field in ("backend",):
        if exp_b.get(field) and act_b.get(field) != exp_b.get(field):
            problems.append(f"build.{field} 不一致: expected={exp_b.get(field)} actual={act_b.get(field)}")
    for field in ("precision", "complex_bytes"):
        exp_v = (exp_b.get("build_info") or {}).get(field)
        act_v = (act_b.get("build_info") or {}).get(field)
        if exp_v is not None and act_v != exp_v:
            problems.append(f"build_info.{field} 不一致: expected={exp_v} actual={act_v}")

    exp_rev = (exp_b.get("build_info") or {}).get("git_revision")
    act_rev = (act_b.get("build_info") or {}).get("git_revision")
    if exp_rev and act_rev:
        exp_commit = str(exp_rev).split("-dirty")[0]
        act_commit = str(act_rev).split("-dirty")[0]
        if exp_commit != act_commit:
            problems.append(
                f"build_info.git_revision 不一致: expected={exp_rev} actual={act_rev}"
            )

    exp_cuda = expected.get("cuda") or {}
    act_cuda = actual.get("cuda") or {}
    act_backend = act_b.get("backend")
    if act_backend == "cuda":
        devices = [
            d for d in (act_cuda.get("devices") or [])
            if d.get("capability")
        ]
        targets = _build_targets_from_cuda(act_cuda)
        if devices and targets:
            missing = [
                f"{d.get('index')}:{d.get('name')}({d.get('capability')})"
                for d in devices
                if not any(_arch_covers(t, d["capability"]) for t in targets)
            ]
            if missing:
                problems.append(
                    "CUDA 架构不匹配: 设备 "
                    + ", ".join(missing)
                    + f" 不在 _cuda.so 构建目标 {targets} 中"
                    "（sm_80 构建不能跑 sm_120；请在目标卡架构上重建）"
                )
        exp_cuda_on = bool((exp_cuda or {}).get("cuda_available"))
        act_cuda_on = bool((act_cuda or {}).get("cuda_available"))
        if exp_cuda_on and not act_cuda_on:
            problems.append(
                "expected provenance 有可用 CUDA 设备，但 actual 无可用 CUDA 设备"
            )

    exp_sig = _device_signature(exp_cuda)
    act_sig = _device_signature(act_cuda)
    if require_same_hardware:
        if exp_sig and act_sig and exp_sig != act_sig:
            problems.append(
                f"CUDA 设备不一致（require-same-hardware）: "
                f"expected={exp_sig} actual={act_sig}"
            )
        exp_t = _build_targets_from_cuda(exp_cuda)
        act_t = _build_targets_from_cuda(act_cuda)
        if exp_t and act_t and sorted(exp_t) != sorted(act_t):
            problems.append(
                f"CUDA 构建目标架构不一致（require-same-hardware）: "
                f"expected={exp_t} actual={act_t}"
            )
    return problems


def _arch_summary(info: dict) -> str:
    cuda = info.get("cuda") or {}
    if not cuda.get("cuda_available"):
        return f"cuda: unavailable (device_count={cuda.get('device_count')})"
    devs = ", ".join(
        f"{d.get('index')}:{d.get('name')}({d.get('capability')})" for d in cuda.get("devices", [])
    )
    bt = cuda.get("build_targets") or {}
    return (
        f"cuda: {devs}; TORCH_CUDA_ARCH_LIST={cuda.get('torch_cuda_arch_list')!r}; "
        f"build_targets={bt.get('arches')} (source={bt.get('source')}, "
        f"mtime={bt.get('mtime')})"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="写入 provenance JSON")
    ap.add_argument("--expect", default=None, help="与已有 provenance JSON 比较")
    ap.add_argument("--require-cuda", action="store_true")
    ap.add_argument("--require-same-hardware", action="store_true",
                    help="expected/actual 的 GPU 型号与构建目标架构必须完全一致")
    ap.add_argument("--min-gpus", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="把 JSON 打到 stdout")
    a = ap.parse_args(argv)

    info = collect_provenance()
    problems: list[str] = []
    if a.expect:
        expected = json.loads(Path(a.expect).read_text(encoding="utf-8"))
        problems.extend(compare_provenance(
            expected, info, require_same_hardware=a.require_same_hardware))
    if a.require_cuda:
        if not (info.get("build") or {}).get("backend") == "cuda":
            problems.append("要求 CUDA 后端构建，但 backend != cuda")
        if not (info.get("cuda") or {}).get("cuda_available"):
            problems.append("要求可用 CUDA 设备，但 torch.cuda.is_available()=False")
    if a.min_gpus:
        got = int((info.get("cuda") or {}).get("device_count", 0))
        if got < a.min_gpus:
            problems.append(f"要求 >= {a.min_gpus} 张 GPU，实际可见 {got}")

    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    if a.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
    else:
        git = info["git"]
        b = info["build"]
        print(
            f"provenance: git={git.get('head')} dirty={git.get('dirty')} "
            f"backend={b.get('backend')} build_info={b.get('build_info')}"
        )
        print(f"provenance: tests_tree={info['tests_tree']['sha256'][:16]}... "
              f"files={info['tests_tree']['files']}")
        print(f"provenance: {_arch_summary(info)}")
        if problems:
            print("provenance 校验失败:")
            for p in problems:
                print(f"  - {p}")
        else:
            print("provenance 校验通过/无期望项")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
