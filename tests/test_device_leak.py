"""设备显存泄漏回归：按"存活分配数"判定，而不是按字节。

背景：`BlockTemp` 里的 `d_res_off/d_res_cnt` 曾经每个事件窗口 × 每个 block ×
每张 GPU 分配一次却从不释放。一次只漏 8 字节，`cudaMemGetInfo` 的噪声（MB 级）
完全看不出；但真实分析是大统计量，一次 Hessian 有成百上千个窗口/block，
几次调用后就是持续的显存碎片，最终 OOM。

所以这里的判据是**计数**：`ctpwa.analysis._alloc_ledger()` 会打开分配台账
（`include/device/AllocLedger.h`，链接期 `--wrap=cudaMalloc/cudaFree`），
返回当前"尚未释放的分配个数"。每个操作先热身一次（把 cublas handle、workspace
这类**一次性缓存**分配掉），再重复若干次，要求存活数**不增长**。

这样：
  * 8 字节的泄漏也会被抓住（只要泄漏次数 > 0）；
  * 不受缓存、碎片、分配器噪声影响；
  * 不需要大统计量，测试跑得很快。
"""
import os
import subprocess
import sys

import pytest
import torch

import ctpwa

from conftest import CONFIGS_DIR, TESTS_DIR, make_params

# 台账两端都生效：CUDA 靠编译期改名（AllocWrap.h），CPU 靠 ctpwa::alloc/dealloc
# 这个唯一入口（src/device/Backend.cpp）。所以**没有 GPU 的 CI 也会跑这条**——
# "漏释放"是纯逻辑错误，与后端无关。

# 允许的抖动：个别路径第一次调用会惰性建立 cublas handle / 事件池。
# 热身之后仍应为 0；留 0 表示"严格"。
TOL = 0


def _live():
    return ctpwa.analysis._alloc_ledger()["live_count"]   # None = 只查询


def _sync():
    """CPU 构建下没有 CUDA 运行时，不能无条件 synchronize。"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _check_growth(label, fn, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    _sync()
    before = _live()
    for _ in range(reps):
        fn()
    _sync()
    after = _live()
    delta = after - before
    assert delta <= TOL, (
        f"{label}: 重复 {reps} 次后存活分配 +{delta}（{before} → {after}）——疑似设备内存泄漏。"
        "一次只漏几个小分配时字节级探测看不出来，但大统计量下会累积成 OOM。"
    )


@pytest.fixture(scope="module")
def dev():
    """后端无关的设备：CUDA 构建用 cuda:0，CPU 构建用 cpu。"""
    return torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")


@pytest.fixture(scope="module")
def ana():
    a = ctpwa.analysis(str(CONFIGS_DIR / "flatte.yml"))
    ctpwa.analysis._alloc_ledger(True)   # 打开台账并清零
    return a


def test_get_nll_does_not_leak(ana, dev):
    params = make_params(ana, dev)
    _check_growth("getNLL", lambda: ana.getNLL(params))


def test_get_hessian_does_not_leak(ana, dev):
    """这条钉住 BlockTemp 泄漏：Hessian 内部按窗口 × block × GPU 分配临时缓冲。"""
    params = make_params(ana, dev)
    _check_growth("getHessian", lambda: ana.getHessian(params))


def test_get_intensity_does_not_leak(ana, dev):
    params = make_params(ana, dev)
    mom = torch.from_numpy(
        __import__("numpy").loadtxt(TESTS_DIR / "data" / "test_phsp.dat")
    ).double().reshape(-1, 3, 4)[:64]
    _check_growth("getIntensity", lambda: ana.getIntensity(mom, params))


def test_generate_mc_does_not_leak(ana, dev):
    params = make_params(ana, dev)
    _check_growth("generateMC",
                  lambda: ana.generateMC(32, params, seed=7, batch=2000))


def test_write_result_does_not_leak(ana, dev, tmp_path):
    params = make_params(ana, dev)
    out = tmp_path / "leak.root"
    _check_growth("writeResult",
                  lambda: ana.writeResult(params, str(out), 0, []),
                  warmup=1, reps=3)


def test_write_result_helper_exception_frees_partial_momenta(dev, tmp_path,
                                                            monkeypatch):
    """G2B 复审残余：convertToLorentzVectors 构造途中异常不得泄漏已分配指针。

    故障注入点位于 helper 内部、第一个 GPU 指针已登记（旧实现尚未交给调用方
    RAII）之后；通过 CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc 触发。若 helper
    未在内部持有 RAII，抛异常时该设备指针会留在 AllocLedger 里（live_count +1）。
    """
    a = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        params = make_params(a, dev)
        # 显式传正定 H：避免 writeResult 内部走 getHessian()→
        # Parameters::precomputeJacobian（每次 free+realloc 6 个持久 Jacobian 缓冲，
        # 在逐指针台账里 reset 后会成为 live，干扰本用例只测 momenta RAII 的目标）。
        H = torch.eye(a.getNParams(), dtype=torch.float64, device=dev) * 100.0
        out = tmp_path / "warm.root"
        # 先完整走一遍以建立一次性缓存（OutputWorkspace 等），再清零台账。
        a.writeResult(params, str(out), 0, [], H)
        ctpwa.analysis._alloc_ledger(True)
        assert _live() == 0
        monkeypatch.setenv("CTPWA_TEST_FAIL_MOMENTA_HELPER", "after_alloc")
        out2 = tmp_path / "fail.root"
        with pytest.raises(RuntimeError, match="CTPWA_TEST_FAIL_MOMENTA_HELPER"):
            a.writeResult(params, str(out2), 0, [], H)
        _sync()
        assert _live() == 0, (
            "convertToLorentzVectors 构造途中异常后仍有存活设备分配（RAII 未覆盖 helper 内部）"
        )
    finally:
        monkeypatch.delenv("CTPWA_TEST_FAIL_MOMENTA_HELPER", raising=False)
        a.release()


def test_write_interf_result_does_not_leak(ana, dev, tmp_path):
    """writeInterfResult resident path (raw device buffers -> DevBuffer RAII)."""
    a = ctpwa.analysis(str(CONFIGS_DIR / "eff2.yml"))
    try:
        params = make_params(a, dev)
        out = tmp_path / "leak_interf.root"
        _check_growth(
            "writeInterfResult (resident)",
            lambda: a.writeInterfResult(params, str(out), [[0, 1]]),
            warmup=1,
            reps=3,
        )
    finally:
        a.release()


def test_write_interf_result_streaming_does_not_leak(ana, dev, tmp_path):
    """writeInterfResult streaming (phsp_freed) path: per-chunk buffers + workspace."""
    a = ctpwa.analysis(str(CONFIGS_DIR / "free_phsp.yml"))
    try:
        params = make_params(a, dev)
        out = tmp_path / "leak_interf_stream.root"
        _check_growth(
            "writeInterfResult (streaming)",
            lambda: a.writeInterfResult(params, str(out), [[0, 1]]),
            warmup=1,
            reps=3,
        )
    finally:
        a.release()


def test_release_frees_analysis_owned_workspaces():
    """analysis::release() 必须把 NLL/Hessian 按 analysis 持有的缓冲全部释放。

    回归：旧版 ComputeNLL 的函数级 static 设备缓存不随 analysis 释放，
    release 后仍会留下 live_count；这里在台账打开的状态下完整走一遍
    NLL + Hessian → release。

    放在子进程里跑，避免同进程其它测试遗留的分配/GC 干扰绝对 live_count。
    """
    code = """
import torch, ctpwa
from conftest import CONFIGS_DIR, make_params
ctpwa.analysis._alloc_ledger(True)
a = ctpwa.analysis(str(CONFIGS_DIR / "flatte.yml"))
dev = torch.device("cuda:0") if ctpwa.backend() == "cuda" else torch.device("cpu")
p = make_params(a, dev)
a.getNLL(p)
a.getHessian(p)
a.release()
print(ctpwa.analysis._alloc_ledger()["live_count"])
"""
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(TESTS_DIR),
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, f"子进程失败:\n{r.stderr[-1200:]}"
    live = int(r.stdout.strip().splitlines()[-1])
    assert live == 0, f"release 后仍有存活设备分配: {live}"
