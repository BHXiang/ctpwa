#!/usr/bin/env python3
"""wheel_audit.py — CI 用的 wheel 内容 / ELF 依赖审计（无需安装、无需 ROOT）。

检查项：
  1. wheel 必须包含两个主扩展、rootio 源码（供运行期按目标 ROOT 现场编译）、
     独立 runtime 入口与最小 C++ helper；entry_points 注册 ctpwa-rootio-runtime。
  2. ``ctpwa/_cpu.so`` / ``_cuda.so`` 的 DT_NEEDED 不含 ROOT 库，动态未定义符号
     不含 ROOT C++ 符号（主扩展构建期/运行期都不依赖 ROOT）。
  3. ``ctpwa/bin/ctpwa-rootio-helper`` 只依赖基础系统库（libc/libstdc++/libgcc_s/
     libm/libdl），不得链接 ROOT / Python / torch。
  4. 所有打包 ELF 的 GLIBCXX 版本需求 ≤ AlmaLinux 9 系统 libstdc++（GCC 11，
     GLIBCXX_3.4.29），GLIBC 版本需求 ≤ 2.34（manylinux_2_34 基线）。防止构建环境
     误链 conda 的新 libstdc++/libc（例如 conda ninja 带入 libstdcxx-16）。

用法:
    python scripts/ci/wheel_audit.py --wheel wheelhouse/ctpwa-*.whl \
        [--expect-version 0.3.31rc3] [--expect-tag manylinux_2_34_x86_64]

诊断用: ``--allow-missing-cuda`` 允许 CPU-only wheel（不检查 ``_cuda.so``）。
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REQUIRED_FILES = {
    "ctpwa/_cpu.so",
    "ctpwa/_cuda.so",
    "ctpwa/bin/ctpwa-rootio-helper",
    "ctpwa/rootio_src/rootio.cpp",
    "ctpwa/rootio_src/rootio_abi.h",
    "ctpwa/rootio_runtime.py",
    "ctpwa/rootio_builder.py",
    "ctpwa_rootio_runtime.py",
}

# rootio_src 必须包含的运行期入口符号（防止 wheel 里只有空壳/旧版源码）。
REQUIRED_ROOTIO_SYMBOLS = (
    "rootio_check",
    "rootio_reader_open",
    "rootio_result_open",
    "rootio_write_mc_events",
)

# 发布 wheel 的运行时基线：AlmaLinux 9 / RHEL 9（glibc 2.34，系统 GCC 11 libstdc++）。
GLIBCXX_MAX = (3, 4, 29)
GLIBC_MAX = (2, 34)

# 允许 helper 依赖的基础系统库（AlmaLinux 9 / glibc 2.34）。
HELPER_ALLOWED_NEEDED = {
    "libc.so.6",
    "libstdc++.so.6",
    "libgcc_s.so.1",
    "libm.so.6",
    "libdl.so.2",
    "ld-linux-x86-64.so.2",
}

# 主扩展不得出现的 ROOT 动态库（ROOT 库不打包，也不应出现在 NEEDED）。
ROOT_LIB_RE = re.compile(
    r"^lib("
    r"Core|RIO|Tree|TreePlayer|Hist|HistPainter|Matrix|Physics|MathCore|MathMore|"
    r"Cling|Net|Graf|Graf3d|Gpad|Rint|Postscript|Thread|Imt|MultiProc|"
    r"ROOTVecOps|ROOTNTuple|ROOTNTupleUtil|ROOTDataFrame|ROOTBasket|"
    r"EGPythia6|EGPythia8|Geom|GeomPainter|Ged|RHTTP|Smatrix|Spectrum|"
    r"Physics|MLP|Minuit|Minuit2|Foam|Fumili|Genetic|Quadp|Unuran|"
    r"vanilla|rtools|ROOTPythonizations|ROOTTPython|PyROOT"
    r")\.so"
)

ROOT_UNDEF_RE = re.compile(
    r"(TFile|TTree|TDirectory|TLeaf|TBranch|TLorentzVector|TGenPhaseSpace|"
    r"TMatrixD|TH1F|TH2F|TROOT|TInterpreter|TClonesArray|TSystem|"
    r"_ZN4ROOT|_ZNK4ROOT)"
)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except FileNotFoundError as exc:
        raise SystemExit(f"[audit] 缺少检查工具 {cmd[0]!r}: {exc}") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(
            f"[audit] 命令失败: {' '.join(cmd)}\n{exc.output}"
        ) from exc


def _needed(path: Path) -> list[str]:
    out = _run(["readelf", "-d", str(path)])
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)


def _undefined_symbols(path: Path) -> list[str]:
    out = _run(["nm", "-D", "--undefined-only", str(path)])
    return [ln.strip() for ln in out.splitlines() if ln.strip()]


def _max_version_symbol(path: Path, prefix: str) -> tuple[int, ...] | None:
    """从 `objdump -T` 中提取前缀（GLIBCXX/GLIBC）的最高版本号。"""
    out = _run(["objdump", "-T", str(path)])
    pat = re.compile(r"\b" + re.escape(prefix) + r"_(\d+(?:\.\d+)+)\b")
    versions = []
    for m in pat.finditer(out):
        versions.append(tuple(int(x) for x in m.group(1).split(".")))
    return max(versions) if versions else None


def _fmt_ver(v: tuple[int, ...] | None) -> str:
    return ".".join(str(x) for x in v) if v else "none"


def _check_runtime_baseline(path: Path, label: str) -> None:
    gxx = _max_version_symbol(path, "GLIBCXX")
    glibc = _max_version_symbol(path, "GLIBC")
    if gxx is not None and gxx > GLIBCXX_MAX:
        raise SystemExit(
            f"[audit] {label} 需要 GLIBCXX_{_fmt_ver(gxx)}，超过 Alma9 基线 "
            f"GLIBCXX_{_fmt_ver(GLIBCXX_MAX)}（常见原因：构建环境误链 conda libstdc++）"
        )
    if glibc is not None and glibc > GLIBC_MAX:
        raise SystemExit(
            f"[audit] {label} 需要 GLIBC_{_fmt_ver(glibc)}，超过 manylinux_2_34 基线 "
            f"GLIBC_{_fmt_ver(GLIBC_MAX)}"
        )
    print(
        f"[audit] {label}: GLIBCXX≤{_fmt_ver(gxx)}, GLIBC≤{_fmt_ver(glibc)} ✓"
    )


def audit_wheel(
    wheel: Path,
    expect_version: str | None = None,
    expect_tag: str | None = None,
    allow_missing_cuda: bool = False,
) -> None:
    if not wheel.is_file():
        raise SystemExit(f"[audit] wheel 不存在: {wheel}")
    print(f"[audit] wheel: {wheel} ({wheel.stat().st_size / 1024 / 1024:.1f} MiB)")

    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
        required = set(REQUIRED_FILES)
        if allow_missing_cuda:
            required.discard("ctpwa/_cuda.so")
        missing = sorted(required - names)
        if missing:
            raise SystemExit(f"[audit] wheel 缺少必需文件: {missing}")
        print(f"[audit] 必需文件齐全 ({len(required)} 项)")

        # rootio 源码必须是真的实现（不是占位文件）
        src = zf.read("ctpwa/rootio_src/rootio.cpp").decode("utf-8", "replace")
        absent = [s for s in REQUIRED_ROOTIO_SYMBOLS if s not in src]
        if absent:
            raise SystemExit(
                f"[audit] rootio_src/rootio.cpp 缺少运行期入口符号: {absent}"
            )
        print(f"[audit] rootio_src/rootio.cpp 含 {len(REQUIRED_ROOTIO_SYMBOLS)} 个入口符号 ✓")

        # entry_points 必须提供独立 runtime CLI（不 import ctpwa）
        eps = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if not eps:
            raise SystemExit("[audit] wheel 缺少 dist-info/entry_points.txt")
        ep_text = zf.read(eps[0]).decode("utf-8", "replace")
        if "ctpwa-rootio-runtime = ctpwa_rootio_runtime:main" not in ep_text:
            raise SystemExit(
                "[audit] entry_points 缺少 ctpwa-rootio-runtime = ctpwa_rootio_runtime:main\n"
                + ep_text
            )
        print("[audit] entry_points ctpwa-rootio-runtime ✓")

        # WHEEL 标签（CI 已把 linux_x86_64 改写为 manylinux_2_34_x86_64）。
        # 注意 WHEEL 里写的是完整 tag：Tag: cp312-cp312-manylinux_2_34_x86_64，
        # 不是裸 platform；因此按 platform 后缀匹配，并同时检查文件名。
        wheels = [n for n in names if n.endswith(".dist-info/WHEEL")]
        if not wheels:
            raise SystemExit("[audit] wheel 缺少 dist-info/WHEEL")
        wheel_meta = zf.read(wheels[0]).decode("utf-8", "replace")
        if expect_tag:
            tags = re.findall(r"^Tag:\s*(\S+)\s*$", wheel_meta, re.M)
            def _tag_matches(tag: str) -> bool:
                # 允许传完整 tag（cp312-cp312-manylinux_...）或 platform 后缀
                return tag == expect_tag or tag.endswith("-" + expect_tag)
            if not any(_tag_matches(t) for t in tags):
                raise SystemExit(
                    f"[audit] WHEEL Tag 不匹配期望 {expect_tag!r}；实际 tags={tags}\n"
                    + wheel_meta
                )
            if not wheel.name.endswith(expect_tag + ".whl") and not wheel.name.endswith(
                "-" + expect_tag + ".whl"
            ):
                raise SystemExit(
                    f"[audit] wheel 文件名 {wheel.name!r} 未带期望的标签 {expect_tag!r}"
                )
            print(f"[audit] WHEEL tags={tags}, filename tag ✓")

        # METADATA 版本（可选）
        metas = [n for n in names if n.endswith(".dist-info/METADATA")]
        if not metas:
            raise SystemExit("[audit] wheel 缺少 dist-info/METADATA")
        meta = zf.read(metas[0]).decode("utf-8", "replace")
        vm = re.search(r"^Version:\s*(\S+)\s*$", meta, re.M)
        if not vm:
            raise SystemExit("[audit] METADATA 缺少 Version")
        if expect_version and vm.group(1) != expect_version:
            raise SystemExit(
                f"[audit] METADATA 版本 {vm.group(1)} != 期望 {expect_version}"
            )
        print(f"[audit] metadata version={vm.group(1)} ✓")

        with tempfile.TemporaryDirectory(prefix="ctpwa_wheel_audit_") as td:
            root = Path(td)
            for member in required:
                zf.extract(member, root)
            _audit_extracted(root, allow_missing_cuda=allow_missing_cuda)


def _audit_extracted(root: Path, *, allow_missing_cuda: bool = False) -> None:
    # ---- helper：只依赖基础系统库 ----
    helper = root / "ctpwa/bin/ctpwa-rootio-helper"
    needed = _needed(helper)
    bad = sorted(set(needed) - HELPER_ALLOWED_NEEDED)
    if bad:
        raise SystemExit(
            f"[audit] ctpwa-rootio-helper 链接了不允许的库: {bad} (NEEDED={needed})"
        )
    print(f"[audit] helper NEEDED={needed} ✓")
    _check_runtime_baseline(helper, "helper")

    # ---- 主扩展：无 ROOT NEEDED / 无 ROOT 未定义符号 ----
    ext_rels = ["ctpwa/_cpu.so"]
    if not allow_missing_cuda:
        ext_rels.append("ctpwa/_cuda.so")
    for rel in ext_rels:
        so = root / rel
        nd = _needed(so)
        root_libs = [lib for lib in nd if ROOT_LIB_RE.match(lib)]
        if root_libs:
            raise SystemExit(f"[audit] {rel} 链接了 ROOT 库: {root_libs}")
        undef = _undefined_symbols(so)
        root_syms = [s for s in undef if ROOT_UNDEF_RE.search(s)]
        if root_syms:
            raise SystemExit(
                f"[audit] {rel} 含 ROOT 未定义符号（前 5 个）: {root_syms[:5]}"
            )
        print(
            f"[audit] {rel}: NEEDED={len(nd)} 项, 无 ROOT 库/符号 ✓"
        )
        _check_runtime_baseline(so, rel)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    parser.add_argument("--expect-version", default=None)
    parser.add_argument(
        "--expect-tag",
        default=None,
        help="期望的 platform tag（如 manylinux_2_34_x86_64）或完整 wheel tag",
    )
    parser.add_argument(
        "--allow-missing-cuda",
        action="store_true",
        help="诊断用：允许 CPU-only wheel（不检查 _cuda.so）",
    )
    args = parser.parse_args(argv)
    if (
        shutil.which("readelf") is None
        or shutil.which("nm") is None
        or shutil.which("objdump") is None
    ):
        raise SystemExit("[audit] 需要 binutils（readelf/nm/objdump）")
    audit_wheel(
        args.wheel,
        args.expect_version,
        args.expect_tag,
        allow_missing_cuda=args.allow_missing_cuda,
    )
    print("[audit] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
