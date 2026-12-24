"""功能层（functional）：rootio v2 默认 helper 全链路、schema v1.0 与写失败注入。

抓什么 bug：
  * 默认路径（不设 ``CTPWA_ROOTIO_MODE``）没有真的走 helper、或主进程被加载 ROOT
    （``/proc/self/maps`` 出现 libCore）/ helper 链了 ROOT/Python/torch；
  * ``writeResult`` / ``writeInterfResult`` 的 v1.0 对象/分支/类型/数值被 rootio 化
    改坏（schema 冻结，§8.1/§8.2）；``schema_profile`` 默认/显式 "1.0" 行为不一致或
    未知版本未在改状态/写文件前拒绝；
  * 写盘失败（目录不存在 / ``/dev/full``）静默成功、先打印成功日志或留下半截文件；
  * TGenPhaseSpace 的 gRandom 诊断字段在默认 helper 模式下丢失（应透传 rootio
    diagnostics）；
  * ``import ctpwa`` 未设置 C++ fallback 所需的 ``CTPWA_PYTHON_EXE`` /
    ``CTPWA_ROOTIO_RUNTIME``（且不能改公共 ``__all__``）。

所需环境：后端通用（``dev``）；读 ROOT 需 uproot（缺失自动 skip）；默认 helper 路径
需要可用的 ``ctpwa/rootio_runtime.py`` + 目标 ROOT；输出/临时数据写 ``tmp_path``。
使用 ``ctpwa._internal.rootio_info`` 的用例标 ``internal``。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import ctpwa
from support.configs import derive_config, read_config, replace_exact, write_config
from support.params import make_params
from support.paths import DATA_DIR, REPO_ROOT, config_path

uproot = pytest.importorskip("uproot")

pytestmark = pytest.mark.internal

# 缩减数据集：保持 3 体运动学/拟合口径，仅缩短 phsp 扫描以让 helper 全链路用例保持秒级。
N_DATA_EVENTS = 300
N_PHSP_EVENTS = 1200
N_BKG_EVENTS = 30


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def _slice_events(src: Path, dst: Path, n_events: int, n_final: int = 3) -> Path:
    lines = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    need = n_events * n_final
    assert len(lines) >= need, f"{src}: 行数 {len(lines)} < {need}"
    dst.write_text("\n".join(lines[:need]) + "\n", encoding="utf-8")
    return dst


def _small_config(tmp_path: Path, base: str, name: str) -> Path:
    """从 base 配置派生缩减数据的临时配置（data/phsp/phsp_truth/bkg 全部切片）。"""
    phsp = _slice_events(DATA_DIR / "test_phsp.dat", tmp_path / "phsp.dat", N_PHSP_EVENTS)
    data = _slice_events(DATA_DIR / "test_data.dat", tmp_path / "data.dat", N_DATA_EVENTS)
    bkg = _slice_events(DATA_DIR / "test_sideband.dat", tmp_path / "bkg.dat", N_BKG_EVENTS)
    text = read_config(base)
    text = replace_exact(text, '"./data/test_phsp.dat"', f'"{phsp}"', count=2)
    text = replace_exact(text, '"./data/test_data.dat"', f'"{data}"', count=1)
    text = replace_exact(text, '"./data/test_sideband.dat"', f'"{bkg}"', count=1)
    cfg = tmp_path / name
    write_config(cfg, text)
    return cfg


@pytest.fixture(scope="module")
def small_eff2_cfg(tmp_path_factory):
    """缩减版 eff2（两分波 + phsp_truth，用于 schema/interf/失败注入）。"""
    return _small_config(tmp_path_factory.mktemp("rootio_eff2"), "eff2", "eff2_small.yml")


@pytest.fixture(scope="module")
def small_simple_cfg(tmp_path_factory):
    """缩减版 simple（单分波；用于 tgen 等轻量用例）。"""
    return _small_config(tmp_path_factory.mktemp("rootio_simple"), "simple", "simple_small.yml")


def _maps_text(pid: int | None = None) -> str:
    path = "/proc/self/maps" if pid is None else f"/proc/{pid}/maps"
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _find_helper_pid(log_path: str) -> int | None:
    """按 helper -log-file 参数在 /proc 中定位当前进程启动的 helper。"""
    if not log_path:
        return None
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
                return int(d.name)
        if log_path in args:
            return int(d.name)
    return None


def _helper_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    # stat: pid (comm) state ...；comm 可能含空格，取最后一个 ')' 后第一个字段。
    rp = stat.rfind(")")
    if rp < 0:
        return False
    fields = stat[rp + 2 :].split()
    return bool(fields) and fields[0] not in ("Z", "X")


def _root_libdir() -> str | None:
    # 与 rootio_runtime.discover_root_config 同优先级：显式 CTPWA_ROOT_CONFIG
    # 优先于 PATH（否则用 CTPWA_ROOT_CONFIG 指向非默认 ROOT 跑本测试时会拿错期望 libdir）。
    rc = os.environ.get("CTPWA_ROOT_CONFIG") or shutil.which("root-config")
    if not rc:
        return None
    rc = os.path.expanduser(rc)
    if not os.path.isfile(rc):
        return None
    try:
        return subprocess.check_output([rc, "--libdir"], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def _ldd(binary: str) -> str:
    ldd = shutil.which("ldd")
    if not ldd:
        return ""
    try:
        return subprocess.run(
            [ldd, binary], capture_output=True, text=True, timeout=20
        ).stdout
    except Exception:  # noqa: BLE001
        return ""


# ---------------------------------------------------------------------------
# 1) import ctpwa 的 rootio 环境契约（不改公共 __all__）
# ---------------------------------------------------------------------------
def test_import_sets_rootio_env_without_public_api_change():
    py = os.environ.get("CTPWA_PYTHON_EXE", "")
    rt = os.environ.get("CTPWA_ROOTIO_RUNTIME", "")
    assert py and Path(py).exists(), (
        f"import ctpwa 后 CTPWA_PYTHON_EXE 应指向存在解释器，实际 {py!r}"
    )
    assert rt and Path(rt).is_file(), (
        f"import ctpwa 后 CTPWA_ROOTIO_RUNTIME 应指向 ctpwa/rootio_runtime.py，实际 {rt!r}"
    )
    assert Path(rt).name == "rootio_runtime.py"
    assert Path(rt).resolve().parent == (REPO_ROOT / "ctpwa").resolve()
    # 公共 API 不因 env 设置改变。
    assert set(ctpwa.__all__) == {
        "decayinfo", "dev", "analysis", "toymc", "backend", "build_info",
    }
    assert not hasattr(ctpwa, "rootio_info"), "rootio_info 不得泄漏为公共 API"


# ---------------------------------------------------------------------------
# 2) 默认 helper 全链路 + schema v1.0 + schema_profile
# ---------------------------------------------------------------------------
def test_default_helper_end_to_end_schema_v1_0(
    small_eff2_cfg, tmp_path, dev, fresh_analysis, monkeypatch
):
    """默认 helper：writeResult/writeInterfResult 输出 v1.0 schema，且 ROOT 只在 helper。

    覆盖：
      * 主进程 maps 无 libCore；rootio_info 报告 backend=helper；
      * helper 进程 cmdline/ldd/maps：干净目标 ROOT，无 libtorch/libpython；
      * writeResult(is_saved_weight=1) 的 legends/saved_weight/interference_*/integrals；
      * schema_profile 默认消失 = 显式 "1.0"（对象集合一致、无版本元数据）；
      * writeInterfResult 的 saved_weight 树 title/分支顺序/未 sanitize 的波名；
      * 未知 schema_profile 在任何文件变更前拒绝。
    """
    # 默认 helper：不设 CTPWA_ROOTIO_MODE（若外部设置则清掉，测试默认值）。
    monkeypatch.delenv("CTPWA_ROOTIO_MODE", raising=False)
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")  # 不写误差矩阵：省 Hessian，聚焦 v1.0 固定对象

    ana = fresh_analysis(str(small_eff2_cfg))
    params = make_params(ana, dev)

    # ---- writeResult：显式 schema_profile="1.0" + is_saved_weight=1 ----
    out_sw = tmp_path / "wr_saved.root"
    ana.writeResult(params, str(out_sw), 1, schema_profile="1.0")
    assert out_sw.exists() and out_sw.stat().st_size > 0

    info = ctpwa._internal.rootio_info()
    assert info["bound"] is True, f"rootio_info 应报告已绑定: {info}"
    assert info["backend"] == "helper", (
        f"默认模式必须走 helper（不得自动 inprocess）: {info}"
    )
    assert info["endpoint"].startswith(("fd:", "uds:")), f"endpoint 异常: {info}"
    assert info["so_path"] and Path(info["so_path"]).exists(), f"so_path 异常: {info}"
    assert info["helper_log"] and Path(info["helper_log"]).is_file(), (
        f"helper_log 应存在: {info}"
    )
    # 主进程（pytest）自身不加载 ROOT：ROOT 只在 helper 子进程。
    assert "libCore" not in _maps_text(), (
        "默认 helper 模式下主进程 /proc/self/maps 不得出现 libCore"
    )

    # helper 进程：cmdline / ldd / maps（定位不到 helper 时跳过二进制侧检查，不误报）
    helper_pid = _find_helper_pid(info["helper_log"])
    if helper_pid is None:
        pytest.skip("找不到当前 helper 进程（可能已退出）；跳过 helper ldd/maps 断言")
    args = [
        a.decode("utf-8", "replace")
        for a in Path(f"/proc/{helper_pid}/cmdline").read_bytes().split(b"\0")
        if a
    ]
    assert "--rootio-so" in args and args[args.index("--rootio-so") + 1] == info["so_path"]
    assert "--parent-pid" in args and args[args.index("--parent-pid") + 1] == str(os.getpid())
    assert "--uds" in args or "--fd" in args
    helper_bin = args[0]
    ldd_out = _ldd(helper_bin)
    for lib in ("libCore", "libpython", "libtorch", "libc10"):
        assert lib not in ldd_out, (
            f"ctpwa-rootio-helper 不得链接 {lib}（ldd 输出）:\n{ldd_out}"
        )
    hmaps = _maps_text(helper_pid)
    assert "libCore" in hmaps, "helper 应加载目标 ROOT 的 libCore"
    for bad in ("libtorch", "libc10", "libpython", "_cpu.so", "_cuda.so"):
        assert bad not in hmaps, (
            f"helper 干净环境 maps 不应含宿主 {bad}（helper 不应加载 torch/ctpwa 扩展）"
        )
    root_libdir = _root_libdir()
    if root_libdir:
        real = os.path.realpath(root_libdir)
        assert real in hmaps or root_libdir in hmaps, (
            f"helper maps 中的 ROOT 应来自目标 libdir {root_libdir}"
        )

    # ---- 结果文件 v1.0 schema（is_saved_weight=1, CTPWA_WR_NO_ERR=1）----
    with uproot.open(out_sw) as f:
        keys = {k.split(";")[0] for k in f.keys()}
        expected = {
            "legends", "saved_weight", "interference_rec", "interference_gen",
            "integrals",
        }
        assert keys == expected, (
            f"writeResult v1.0 对象集合不符: 多={sorted(keys - expected)}，"
            f"缺={sorted(expected - keys)}"
        )
        for extra in ("ctpwa_schema", "schema_version", "schema"):
            assert extra not in keys, f"v1.0 默认输出不得写入版本元数据 {extra}"

        # legends
        lt = f["legends"]
        assert lt.title == "Amplitude Legends"
        assert list(lt.keys()) == ["legend"]
        assert lt.num_entries == 1
        raw_legend = lt["legend"].array()[0]
        names = [
            (x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x))
            for x in raw_legend
        ]
        assert names == list(ana.getLegends()), (
            f"legends 树内容 {names} != ana.getLegends() {ana.getLegends()}"
        )

        # saved_weight：title/分支顺序/类型/事件数
        sw = f["saved_weight"]
        assert sw.title == "fitting result weights"
        branches = list(sw.keys())
        assert sw.num_entries == N_PHSP_EVENTS
        assert branches[0] == "totalweight"
        assert branches[1:3] == ["weight_0", "weight_1"], (
            f"saved_weight 分波分支应紧跟 totalweight: {branches[:5]}"
        )
        rest = branches[3:]
        # eff2 的 EventData.momenta 含初态 Jpsi + 末态 Kp/Km/eta（共 4 粒子 × 4 分支）。
        assert len(rest) == 4 * 4, f"动量分支应为 4 粒子×4: {rest}"
        mom_names = []
        for i in range(0, len(rest), 4):
            grp = rest[i : i + 4]
            assert [g.split("_")[-1] for g in grp] == ["px", "py", "pz", "E"], (
                f"动量分支组 {grp} 顺序应为 px/py/pz/E"
            )
            prefix = grp[0].rsplit("_", 1)[0]
            assert all(g.rsplit("_", 1)[0] == prefix for g in grp)
            mom_names.append(prefix)
        assert set(mom_names) == {"Jpsi", "Kp", "Km", "eta"}, (
            f"动量分支粒子集合: {mom_names}"
        )
        tn = sw.typenames()
        assert all(str(tn[b]).startswith(("double", "Double_t")) for b in branches), (
            f"saved_weight 分支类型应全为 double: {tn}"
        )
        tw = np.asarray(sw["totalweight"].array(library="np"), dtype=np.float64)
        assert tw.shape == (N_PHSP_EVENTS,)
        assert np.isfinite(tw).all() and np.any(tw != 0.0), "totalweight 应有限且非全零"

        # interference_*：2×2 对称、归一化后上三角和 = 1
        for tag, name in (("rec", "interference_rec"), ("gen", "interference_gen")):
            o = f[name]
            n = int(o.member("fNrows"))
            assert n == 2, f"{name} 维度 {n} != 2"
            mat = np.asarray(o.member("fElements"), dtype=float).reshape(n, n)
            assert np.allclose(mat, mat.T, atol=1e-12), f"{name} 应左右对称"
            assert float(mat[0, 0] + mat[1, 1] + mat[0, 1]) == pytest.approx(1.0, rel=1e-9), (
                f"{name} 归一化上三角和应为 1（W 归一）: {mat.tolist()}"
            )
            # 对角是 |A_i|²/W ≥ 0；off 是 2Re(A_i A_j*)/W，可为负（干涉项）。
            assert np.all(np.diag(mat) >= -1e-12), f"{name} 对角出现负值: {mat.tolist()}"

        # integrals
        it = f["integrals"]
        assert it.title == "sum of weights and coherent totals of the interference matrices"
        assert list(it.keys()) == ["N_rec", "W_rec", "N_gen", "W_gen", "npartials"]
        assert it.num_entries == 1
        iv = {b: it[b].array(library="np")[0] for b in it.keys()}
        assert int(iv["npartials"]) == 2
        assert iv["W_rec"] > 0 and iv["W_gen"] > 0
        assert iv["N_rec"] > 0 and iv["N_gen"] > 0

    # ---- schema_profile 默认消失与显式 "1.0" 一致；is_saved_weight=0 不写 saved_weight ----
    out_default = tmp_path / "wr_default.root"
    ana.writeResult(params, str(out_default), 0)  # 默认 schema_profile
    with uproot.open(out_default) as fdef, uproot.open(out_sw) as fsw:
        kdef = {k.split(";")[0] for k in fdef.keys()}
        ksw = {k.split(";")[0] for k in fsw.keys()}
        assert kdef == ksw - {"saved_weight"}, (
            f"默认 schema_profile 与显式 '1.0' 输出对象不一致: {kdef} vs {ksw}"
        )

    # ---- 未知 schema_profile：在任何文件/状态变更前报错 ----
    bad_prof = tmp_path / "wr_bad_profile.root"
    with pytest.raises(RuntimeError, match="schema_profile|1\\.0"):
        ana.writeResult(params, str(bad_prof), 0, schema_profile="9.9")
    assert not bad_prof.exists(), "未知 schema_profile 不得创建输出文件"
    bad_prof_i = tmp_path / "wr_bad_profile_i.root"
    with pytest.raises(RuntimeError, match="schema_profile|1\\.0"):
        ana.writeInterfResult(params, str(bad_prof_i), [[0, 1]], schema_profile="9.9")
    assert not bad_prof_i.exists()

    # pybind kwarg 存在（docstring 签名与调用均能体现）
    assert "schema_profile" in (ctpwa.analysis.writeResult.__doc__ or "")
    assert "schema_profile" in (ctpwa.analysis.writeInterfResult.__doc__ or "")

    # ---- writeInterfResult：saved_weight 树（title/分支顺序/未 sanitize 波名）----
    out_i = tmp_path / "wr_interf.root"
    ana.writeInterfResult(params, str(out_i), [[0, 1]], schema_profile="1.0")
    with uproot.open(out_i) as fi:
        ikeys = {k.split(";")[0] for k in fi.keys()}
        assert ikeys == {"saved_weight"}, f"writeInterfResult 顶层对象异常: {ikeys}"
        tree = fi["saved_weight"]
        assert tree.title == "interference shapes per event"
        assert tree.num_entries == N_PHSP_EVENTS
        br = list(tree.keys())
        assert br[0] == "totalweight"
        assert len(br) == 1 + 2 + 1 + 4 * 4, f"interf 分支数/结构异常: {br}"
        wnames = br[1:3]
        assert all(n.startswith("weight_") for n in wnames), wnames
        # 设计 §8.2：writeInterfResult 的波名分支不 sanitize（原始拓扑名可含 →/+）。
        assert any(("→" in n or "+" in n) for n in wnames), (
            f"writeInterfResult 分波分支名应保留原始拓扑名（不 sanitize）: {wnames}"
        )
        assert br[3] == "interf_0_1", f"干涉对分支名/位置异常: {br[3:5]}"
        tail = br[4:]
        assert len(tail) == 16 and all(
            t.endswith(("_px", "_py", "_pz", "_E")) for t in tail
        ), f"interf 动量分支异常: {tail}"
        tn = tree.typenames()
        assert all(str(tn[b]).startswith(("double", "Double_t")) for b in br), tn
        tw = np.asarray(tree["totalweight"].array(library="np"), dtype=np.float64)
        assert np.isfinite(tw).all() and np.any(tw != 0.0)


# ---------------------------------------------------------------------------
# 3) 写失败注入：抛异常、不打印成功日志、不留下半截文件
# ---------------------------------------------------------------------------
def test_write_failure_injection_no_silent_success(
    small_eff2_cfg, tmp_path, dev, fresh_analysis, monkeypatch, capfd
):
    """目标目录不存在 / /dev/full：writeResult & writeInterfResult 必须报错且不打印成功。"""
    monkeypatch.delenv("CTPWA_ROOTIO_MODE", raising=False)
    monkeypatch.setenv("CTPWA_WR_NO_ERR", "1")
    ana = fresh_analysis(str(small_eff2_cfg))
    params = make_params(ana, dev)

    missing = tmp_path / "no_such_dir" / "out.root"
    capfd.readouterr()
    with pytest.raises(RuntimeError) as exc_r:
        ana.writeResult(params, str(missing), 0)
    cap_r = capfd.readouterr()
    assert not missing.exists(), "writeResult 失败不应留下半截文件"
    assert "writeResult:" not in cap_r.out, (
        f"writeResult 失败时不得打印成功日志:\n{cap_r.out}"
    )
    msg = str(exc_r.value)
    assert any(k in msg for k in ("out.root", "RootResultWriter", "rootio", "ROOT")), (
        f"写失败异常应带上下文（路径/rootio）: {msg!r}"
    )

    missing_i = tmp_path / "no_such_dir_i" / "interf.root"
    capfd.readouterr()
    with pytest.raises(RuntimeError):
        ana.writeInterfResult(params, str(missing_i), [[0, 1]])
    cap_i = capfd.readouterr()
    assert not missing_i.exists(), "writeInterfResult 失败不应留下半截文件"
    assert "writeInterfResult:" not in cap_i.out, (
        f"writeInterfResult 失败时不得打印成功日志（close 必须先于成功日志）:\n{cap_i.out}"
    )

    # /dev/full：写盘/close 阶段失败必须显式抛出且不打印成功日志（环境不可写则跳过）。
    if os.access("/dev/full", os.W_OK):
        for call in ("writeResult", "writeInterfResult"):
            capfd.readouterr()
            with pytest.raises(RuntimeError):
                if call == "writeResult":
                    ana.writeResult(params, "/dev/full", 0)
                else:
                    ana.writeInterfResult(params, "/dev/full", [[0, 1]])
            cap = capfd.readouterr()
            assert f"{call}:" not in cap.out, (
                f"/dev/full 写失败时 {call} 不得打印成功日志:\n{cap.out}"
            )
    else:
        # 环境不提供可写 /dev/full 时跳过该子检查（前面断言已执行；不把整条用例
        # 标 skip）；满盘失败注入另由 C++ test_result_writer 的无效目录 + /dev/full
        # 分支覆盖。
        print("[skip] /dev/full not writable; skip full-disk injection sub-check")


# ---------------------------------------------------------------------------
# 4) TGenPhaseSpace gRandom 诊断在默认 helper 模式下透传
# ---------------------------------------------------------------------------
def test_tgen_diagnostics_helper_mode(monkeypatch):
    """helper 模式下 lastGRandomSwapped/Restored/restore_count 仍正确（rootio diagnostics 透传）。"""
    monkeypatch.delenv("CTPWA_ROOTIO_MODE", raising=False)
    cfg = str(config_path("simple.yml"))
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=123)
    b1 = tsrc.next(200)
    assert b1.momenta.shape == (200, 3, 4)
    assert b1.base_weights.shape == (200,)
    assert tsrc.lastGRandomSwapped is True
    assert tsrc.lastGRandomRestored is True
    assert tsrc.gRandomRestoreCount == 1
    info = ctpwa._internal.rootio_info()
    assert info["backend"] == "helper", f"tgen 默认应走 helper: {info}"

    tsrc.next(200)
    assert tsrc.lastGRandomRestored is True
    assert tsrc.gRandomRestoreCount == 2

    tsrc.setSeed(123)
    b2 = tsrc.next(200)
    assert np.allclose(
        b2.momenta.numpy(), b1.momenta.numpy(), atol=0, rtol=0
    ), "helper 模式下 setSeed 重放应逐位一致"
    assert tsrc.gRandomRestoreCount == 3
    assert tsrc.lastGRandomRestored is True

    # 空批次：不 swap/restore（计数不变）
    e0 = tsrc.next(0)
    assert e0.n_events == 0 and e0.trials == 0
    assert tsrc.gRandomRestoreCount == 3
