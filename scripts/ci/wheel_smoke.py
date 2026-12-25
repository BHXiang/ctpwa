#!/usr/bin/env python3
"""wheel_smoke.py — 已安装 wheel 的端到端冒烟（CI 用）。

两种模式：
  * --mode no-root：构建环境无 ROOT。验证从 wheel 安装的 ctpwa 可导入、选择后端、
    rootio 保持惰性未绑定、`.dat` 数值路径可构造 analysis 并求 NLL；同时验证
    `ctpwa-rootio-runtime --version` 入口可用。
  * --mode root：Python/torch 环境无 ROOT，目标 ROOT 在独立 conda 环境（模拟集群/用户
    的异栈场景）。验证 runtime 冷编译 wheel 内 `ctpwa/rootio_src/rootio.cpp`、默认
    helper 启动、`writeResult` v1.0 schema（uproot 读回）、ROOT 输入四动量读取与 DAT
    的 NLL 一致性；主进程不得加载 libCore。

诊断用 ``--allow-cpu-only`` 允许 CPU-only wheel（不检查 `_cuda.so` 存在）。

用法（由 CI 或本地在仓库根执行）:
  python scripts/ci/wheel_smoke.py --mode no-root --repo-root .
  python scripts/ci/wheel_smoke.py --mode root --repo-root . \
      --expect-root-version 6.40.02 --out-dir /tmp/ctpwa-wheel-smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import ctpwa


N_DATA_EVENTS = 300
N_PHSP_EVENTS = 1200
N_BKG_EVENTS = 30


def _fail(msg: str) -> None:
    raise SystemExit(f"[wheel-smoke] FAIL: {msg}")


def _check(cond: bool, msg: str) -> None:
    if not cond:
        _fail(msg)
    print(f"[wheel-smoke]   ok: {msg}")


def _maps_text() -> str:
    try:
        return Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _runtime_cli() -> str:
    cand = shutil.which("ctpwa-rootio-runtime")
    if cand:
        return cand
    # 正常 pip 安装时 console script 在 env/bin（PATH 里）；pip --target 布局时
    # 在 <target>/bin，可分别从解释器目录与 ctpwa 包位置兜底定位。
    for base in (
        Path(sys.executable).resolve().parent,
        Path(ctpwa.__file__).resolve().parent.parent / "bin",
    ):
        near = base / "ctpwa-rootio-runtime"
        if near.is_file():
            return str(near)
    # pip --target 安装时脚本可能只在目标 bin 里；让调用方把 bin 加进 PATH。
    _fail(
        "找不到 ctpwa-rootio-runtime console script（请确认 wheel 已安装且 PATH 含其 bin）"
    )
    raise AssertionError


def _runtime_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.setdefault("CTPWA_ROOTIO_MODE", "helper")
    return env


def _run_runtime(args: list[str], *, env: dict[str, str] | None = None,
                 timeout: int = 360) -> str:
    cmd = [_runtime_cli(), *args]
    p = subprocess.run(
        cmd, capture_output=True, text=True, env=_runtime_env(env), timeout=timeout
    )
    if p.returncode != 0:
        _fail(
            f"{' '.join(cmd)} 失败 rc={p.returncode}\nstdout:\n{p.stdout}\nstderr:\n{p.stderr}"
        )
    return p.stdout


def _check_import_location(repo_root: Path, allow_cpu_only: bool = False) -> Path:
    mod = Path(ctpwa.__file__).resolve()
    src = (repo_root / "ctpwa").resolve()
    print(f"[wheel-smoke] ctpwa module: {mod}")
    if mod == src or str(mod).startswith(str(src) + os.sep):
        _fail(f"import ctpwa 命中了仓库源码树 {src}，而不是已安装的 wheel")
    _check(ctpwa.__version__, f"ctpwa.__version__ = {ctpwa.__version__}")
    info = dict(ctpwa.build_info())
    print(f"[wheel-smoke] build_info: {info}")
    # 注意: 发布 wheel 同时带 _cpu.so / _cuda.so，但激活 CPU 模块时 build_info()
    # 的 has_cuda 反映当前模块（False）；CUDA 后端存在性由 wheel_audit + 下面文件检查。
    _check((mod.parent / "_cpu.so").is_file(), "_cpu.so 随 wheel 安装")
    if not allow_cpu_only:
        _check((mod.parent / "_cuda.so").is_file(), "_cuda.so 随 wheel 安装")
    _check(ctpwa.backend() in ("cpu", "cuda"), f"backend() = {ctpwa.backend()}")
    return mod


def _root_maps_check() -> None:
    maps = _maps_text()
    if maps:
        _check("libCore" not in maps, "主进程 /proc/self/maps 不含 libCore（ROOT 只在 helper）")


def _make_params(ana):
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    if nt:
        p[2 * nv :] = ana.getFreeResParams()[0]
    return p


def _read_dat_events(path: Path, n_events: int, n_final: int = 3) -> np.ndarray:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    need = n_events * n_final
    if len(lines) < need:
        _fail(f"{path}: 行数 {len(lines)} < {need}")
    rows = [[float(x) for x in ln.split()] for ln in lines[:need]]
    return np.asarray(rows, dtype=np.float64).reshape(n_events, n_final, 4)


def _write_dat_events(path: Path, events: np.ndarray) -> Path:
    rows = events.reshape(-1, 4)
    path.write_text(
        "\n".join(" ".join(f"{v:.17g}" for v in row) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _replace_exact(text: str, old: str, new: str, count: int) -> str:
    found = text.count(old)
    if found != count:
        _fail(f"配置替换模板失配: {old!r} 期望 {count} 处，实际 {found} 处")
    return text.replace(old, new)


def _root_info(path: Path) -> str:
    return f'[ROOT, "{path}", "mc"]'


def _write_smoke_configs(
    repo_root: Path, out_dir: Path, data_ev: np.ndarray, phsp_ev: np.ndarray,
    bkg_ev: np.ndarray, gen,
) -> tuple[Path, Path]:
    """写缩小的 DAT / ROOT 输入并派生 eff2 的 DAT / ROOT 配置。"""
    base_yaml = (repo_root / "tests" / "configs" / "eff2.yml").read_text(encoding="utf-8")
    dat_paths: dict[str, Path] = {}
    root_paths: dict[str, Path] = {}
    for name, ev in (("data", data_ev), ("phsp", phsp_ev), ("bkg", bkg_ev)):
        dat_paths[name] = _write_dat_events(out_dir / f"{name}.dat", ev)
        rp = out_dir / f"{name}.root"
        gen.write(torch.from_numpy(ev), str(rp))
        root_paths[name] = rp
    # eff2 的 phsp 与 phsp_truth 指向同一文件；ROOT 也写同一份。
    dat_text = base_yaml
    dat_text = _replace_exact(
        dat_text, '  data: [dat, "./data/test_data.dat"]',
        f'  data: [dat, "{dat_paths["data"]}"]', 1,
    )
    dat_text = _replace_exact(
        dat_text, '  phsp: [dat, "./data/test_phsp.dat"]',
        f'  phsp: [dat, "{dat_paths["phsp"]}"]', 1,
    )
    dat_text = _replace_exact(
        dat_text, '  phsp_truth: [dat, "./data/test_phsp.dat"]',
        f'  phsp_truth: [dat, "{dat_paths["phsp"]}"]', 1,
    )
    dat_text = _replace_exact(
        dat_text, '  bkg:  [dat, "./data/test_sideband.dat"]',
        f'  bkg:  [dat, "{dat_paths["bkg"]}"]', 1,
    )
    root_text = base_yaml
    root_text = _replace_exact(
        root_text, '  data: [dat, "./data/test_data.dat"]',
        f'  data: {_root_info(root_paths["data"])}', 1,
    )
    root_text = _replace_exact(
        root_text, '  phsp: [dat, "./data/test_phsp.dat"]',
        f'  phsp: {_root_info(root_paths["phsp"])}', 1,
    )
    root_text = _replace_exact(
        root_text, '  phsp_truth: [dat, "./data/test_phsp.dat"]',
        f'  phsp_truth: {_root_info(root_paths["phsp"])}', 1,
    )
    root_text = _replace_exact(
        root_text, '  bkg:  [dat, "./data/test_sideband.dat"]',
        f'  bkg:  {_root_info(root_paths["bkg"])}', 1,
    )
    dat_cfg = out_dir / "eff2_dat_smoke.yml"
    root_cfg = out_dir / "eff2_root_smoke.yml"
    dat_cfg.write_text(dat_text, encoding="utf-8")
    root_cfg.write_text(root_text, encoding="utf-8")
    return dat_cfg, root_cfg


def _check_schema(out_sw: Path, ana, n_phsp: int) -> None:
    import uproot

    with uproot.open(out_sw) as f:
        keys = {k.split(";")[0] for k in f.keys()}
        expected = {
            "legends", "saved_weight", "interference_rec", "interference_gen",
            "integrals",
        }
        if keys != expected:
            _fail(
                f"writeResult v1.0 schema 对象集合不符: 多={sorted(keys - expected)} "
                f"缺={sorted(expected - keys)}"
            )
        print(f"[wheel-smoke]   ok: schema 对象集合 = {sorted(keys)}")

        legend_tree = f["legends"]
        raw = legend_tree["legend"].array()[0]
        names = [
            (x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x))
            for x in raw
        ]
        if names != list(ana.getLegends()):
            _fail(f"legends 内容 {names} != ana.getLegends() {ana.getLegends()}")
        print(f"[wheel-smoke]   ok: legends = {names}")

        sw = f["saved_weight"]
        branches = list(sw.keys())
        if sw.num_entries != n_phsp:
            _fail(f"saved_weight 事件数 {sw.num_entries} != {n_phsp}")
        if branches[0] != "totalweight" or branches[1:3] != ["weight_0", "weight_1"]:
            _fail(f"saved_weight 分支顺序异常: {branches[:6]}")
        tw = np.asarray(sw["totalweight"].array(library="np"), dtype=np.float64)
        if tw.shape != (n_phsp,) or not np.isfinite(tw).all() or not np.any(tw != 0.0):
            _fail("saved_weight totalweight 形状/有限性/非零检查失败")
        print(f"[wheel-smoke]   ok: saved_weight {sw.num_entries} entries, branches[0:3]={branches[:3]}")

        for name in ("interference_rec", "interference_gen"):
            o = f[name]
            n = int(o.member("fNrows"))
            mat = np.asarray(o.member("fElements"), dtype=float).reshape(n, n)
            if n != 2 or not np.allclose(mat, mat.T, atol=1e-12):
                _fail(f"{name}: 维度/对称性不符 n={n}")
            total = float(mat[0, 0] + mat[1, 1] + mat[0, 1])
            if abs(total - 1.0) > 1e-9:
                _fail(f"{name}: 归一化上三角和 {total} != 1")
        print("[wheel-smoke]   ok: interference_rec/gen 2x2 对称且归一")

        it = f["integrals"]
        iv = {b: it[b].array(library="np")[0] for b in it.keys()}
        if int(iv["npartials"]) != 2 or not (iv["W_rec"] > 0 and iv["W_gen"] > 0):
            _fail(f"integrals 内容异常: {iv}")
        print(f"[wheel-smoke]   ok: integrals npartials=2 W_rec={float(iv['W_rec']):.4g}")


def run_no_root(repo_root: Path, allow_cpu_only: bool = False) -> None:
    print("[wheel-smoke] mode=no-root")
    _check_import_location(repo_root, allow_cpu_only=allow_cpu_only)
    _check(shutil.which("root-config") is None, "构建环境无 root-config（验证零 ROOT 构建）")
    _check(not os.environ.get("ROOTSYS"), "ROOTSYS 未设置")

    out = _run_runtime(["--version"])
    print(f"[wheel-smoke] runtime --version: {out.strip()}")
    _check(bool(out.strip()), "ctpwa-rootio-runtime --version 可用")
    help_out = _run_runtime(["--help"])
    _check(
        "--ensure" in help_out and "--print-plan" in help_out,
        "ctpwa-rootio-runtime --help 可用",
    )

    info = dict(ctpwa._internal.rootio_info(False))
    _check(info.get("bound") is False, "import ctpwa 后 rootio 保持惰性（未绑定）")

    os.chdir(repo_root / "tests")
    ana = ctpwa.analysis(str(repo_root / "tests" / "configs" / "simple.yml"))
    p = _make_params(ana)
    nll = float(ana.getNLL(p))
    _check(np.isfinite(nll) and abs(nll) < 1e12, f".dat 数值路径 NLL={nll:.6f}")
    _check(
        dict(ctpwa._internal.rootio_info(False)).get("bound") is False,
        "纯 .dat 数值路径未触发 rootio 绑定",
    )
    _root_maps_check()
    print("[wheel-smoke] no-root PASS")


def run_root(
    repo_root: Path,
    expect_root_version: str,
    out_dir: Path,
    allow_cpu_only: bool = False,
) -> None:
    print(f"[wheel-smoke] mode=root (expect ROOT {expect_root_version})")
    _check_import_location(repo_root, allow_cpu_only=allow_cpu_only)

    root_cfg = os.environ.get("CTPWA_ROOT_CONFIG") or shutil.which("root-config")
    if not root_cfg:
        _fail("root 模式需要 CTPWA_ROOT_CONFIG 或 PATH 中的 root-config")
    ver = subprocess.check_output([root_cfg, "--version"], text=True).strip()
    print(f"[wheel-smoke] root-config: {root_cfg} -> {ver}")
    _check(ver == expect_root_version, f"目标 ROOT 版本 {ver} == {expect_root_version}")

    cache_dir = os.environ.get("CTPWA_ROOTIO_CACHE", "")
    if not cache_dir:
        _fail("root 模式必须设置 CTPWA_ROOTIO_CACHE（CI 用全新缓存验证现场编译）")
    os.makedirs(cache_dir, exist_ok=True)

    _check(
        dict(ctpwa._internal.rootio_info(False)).get("bound") is False,
        "import ctpwa 后 rootio 保持惰性（未绑定）",
    )
    ver_out = _run_runtime(["--version"])
    print(f"[wheel-smoke] runtime --version: {ver_out.strip()}")

    # 1) runtime --ensure：从 wheel 内 rootio_src 冷编译 + helper 干净环境自检
    ensure_json = _run_runtime(
        ["--ensure", "--mode", "helper", "--format", "json"], timeout=420
    )
    desc = json.loads(ensure_json)
    print(
        "[wheel-smoke] --ensure: "
        f"root_version={desc.get('root_version')} cache_hit={desc.get('cache_hit')} "
        f"compile_s={desc.get('compile_seconds')} mode={desc.get('mode')}"
    )
    _check(desc.get("root_version") == expect_root_version, "descriptor.root_version 匹配目标 ROOT")
    _check(desc.get("mode") == "helper", "descriptor.mode = helper（默认隔离后端）")
    so_path = Path(str(desc.get("so_path", "")))
    _check(so_path.is_file(), f"rootio.so 已构建: {so_path}")
    _check(
        str(so_path.resolve()).startswith(str(Path(cache_dir).resolve()) + os.sep),
        "rootio.so 位于本次全新 cache 目录（确实现场编译而非预编译产物）",
    )
    _check(Path(str(desc.get("helper_path", ""))).is_file(), "helper 二进制存在")
    _check(float(desc.get("compile_seconds") or 0.0) > 0.0, "发生了现场编译（compile_seconds > 0）")

    # 2) 准备缩减数据（DAT + ROOT）并比较 NLL
    out_dir.mkdir(parents=True, exist_ok=True)
    tests_dir = repo_root / "tests"
    os.chdir(tests_dir)
    gen = ctpwa._internal.PhaseSpaceGenerator(
        str(tests_dir / "configs" / "eff2.yml")
    )
    data_ev = _read_dat_events(tests_dir / "data" / "test_data.dat", N_DATA_EVENTS)
    phsp_ev = _read_dat_events(tests_dir / "data" / "test_phsp.dat", N_PHSP_EVENTS)
    bkg_ev = _read_dat_events(tests_dir / "data" / "test_sideband.dat", N_BKG_EVENTS)
    dat_cfg, root_input_cfg = _write_smoke_configs(
        repo_root, out_dir, data_ev, phsp_ev, bkg_ev, gen
    )
    print(f"[wheel-smoke] 已写入缩减 DAT/ROOT 输入: {out_dir}")

    ana_dat = ctpwa.analysis(str(dat_cfg))
    params = _make_params(ana_dat)
    nll_dat = float(ana_dat.getNLL(params))
    _check(np.isfinite(nll_dat), f"DAT NLL={nll_dat:.9f}")
    del ana_dat

    ana_root = ctpwa.analysis(str(root_input_cfg))
    nll_root = float(ana_root.getNLL(params))
    rel = abs(nll_root - nll_dat) / max(abs(nll_dat), 1e-30)
    _check(
        np.isfinite(nll_root) and rel < 1e-10,
        f"ROOT 输入 NLL={nll_root:.9f} 与 DAT 一致（rel={rel:.2e}）",
    )
    _root_maps_check()

    # 3) writeResult：v1.0 schema + uproot 读回
    os.environ.setdefault("CTPWA_WR_NO_ERR", "1")
    out_sw = out_dir / "wheel_smoke_saved_weight.root"
    ana_root.writeResult(params, str(out_sw), 1, schema_profile="1.0")
    _check(out_sw.is_file() and out_sw.stat().st_size > 0, f"writeResult 写出 {out_sw}")
    _check_schema(out_sw, ana_root, N_PHSP_EVENTS)

    info = dict(ctpwa._internal.rootio_info(False))
    print(f"[wheel-smoke] rootio_info: bound={info.get('bound')} backend={info.get('backend')} "
          f"root_version={info.get('root_version')} endpoint={info.get('endpoint')}")
    _check(info.get("bound") is True, "writeResult 后 rootio 已绑定")
    _check(info.get("backend") == "helper", "rootio_info.backend = helper")
    _check(info.get("root_version") == expect_root_version, "rootio_info.root_version 匹配目标 ROOT")
    _check(Path(str(info.get("so_path", ""))).is_file(), "rootio_info.so_path 存在")
    _check(Path(str(info.get("helper_log", ""))).is_file(), "helper_log 存在")
    _root_maps_check()
    print("[wheel-smoke] root PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("no-root", "root"), required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--expect-root-version", default="")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--allow-cpu-only",
        action="store_true",
        help="诊断用：允许 CPU-only wheel（不检查 _cuda.so 存在）",
    )
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    if not (repo_root / "tests" / "configs" / "eff2.yml").is_file():
        _fail(f"--repo-root 不是 ctpwa 仓库根: {repo_root}")
    if args.mode == "no-root":
        run_no_root(repo_root, allow_cpu_only=args.allow_cpu_only)
    else:
        if not args.expect_root_version:
            _fail("--mode root 需要 --expect-root-version")
        if args.out_dir is None:
            args.out_dir = Path(tempfile.mkdtemp(prefix="ctpwa_wheel_smoke_"))
        run_root(
            repo_root,
            args.expect_root_version,
            args.out_dir.resolve(),
            allow_cpu_only=args.allow_cpu_only,
        )
    print("[wheel-smoke] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
