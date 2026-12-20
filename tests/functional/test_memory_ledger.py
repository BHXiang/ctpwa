"""设备显存泄漏回归：按"存活分配数"判定，而不是按字节。

功能层（后端通用；使用 ``dev`` fixture）覆盖：
- ``_alloc_ledger()`` 打开分配台账（``include/device/AllocLedger.h``；CPU 后端走
  ``ctpwa::alloc/dealloc`` 唯一出口，CUDA 后端按构建期 AllocWrap 记账）；
- 每个操作先热身（把 cublas handle/workspace 这类一次性缓存分配掉），再重复若干次，
  要求存活数不增长——8 字节泄漏也会被抓住，且不受缓存/碎片/分配器噪声影响；
- 故障注入：``convertToLorentzVectors`` 构造途中异常不得泄漏已分配指针
  （``CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc``）；
- ``analysis::release()`` 必须释放 NLL/Hessian 按 analysis 持有的缓冲（子进程跑，
  避免同进程其它测试遗留的分配/GC 干扰绝对 live_count）。

背景：`BlockTemp` 里的 `d_res_off/d_res_cnt` 曾每个事件窗口 × 每个 block × 每张
GPU 分配一次却从不释放；一次只漏 8 字节，`cudaMemGetInfo` 的噪声（MB 级）完全
看不出，但大统计量下一次 Hessian 有成百上千个窗口/block，几次调用后就是持续的
显存碎片，最终 OOM。

使用 ``_alloc_ledger`` 私有诊断 → 整文件标 ``internal``。
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import ctpwa
from support.ledger import alloc_ledger, ledger_disable, ledger_reset
from support.params import make_params
from support.paths import CONFIGS_DIR, DATA_DIR, REPO_ROOT, TESTS_DIR

pytestmark = pytest.mark.internal

# 允许的抖动：个别路径第一次调用会惰性建立 cublas handle / 事件池。
# 热身之后仍应为 0；留 0 表示"严格"。
TOL = 0


def _live():
    return alloc_ledger()["live_count"]   # None = 只查询


def _sync():
    """CPU 构建下没有 CUDA 运行时，不能无条件 synchronize。"""
    if ctpwa.backend() == "cuda" and torch.cuda.is_available():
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
def ana():
    """模块共享的 flatte analysis；先建实例再开台账（其初始化分配不计入）。

    注意：本 fixture 还负责**打开台账**——使用它的用例即使自己新建 analysis，
    也依赖它保证 _live() 反映真实分配而不是恒 0。
    """
    a = ctpwa.analysis(str(CONFIGS_DIR / "flatte.yml"))
    ledger_reset()
    try:
        yield a
    finally:
        a.release()
        ledger_disable()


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
        np.loadtxt(DATA_DIR / "test_phsp.dat")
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


def test_write_result_helper_exception_frees_partial_momenta(ana, dev, tmp_path,
                                                            monkeypatch,
                                                            fresh_analysis):
    """G2B 复审残余：convertToLorentzVectors 构造途中异常不得泄漏已分配指针。

    故障注入点位于 helper 内部、第一个 GPU 指针已登记（旧实现尚未交给调用方
    RAII）之后；通过 CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc 触发。若 helper
    未在内部持有 RAII，抛异常时该设备指针会留在 AllocLedger 里（live_count +1）。

    ``ana`` 参数（不直接使用）保证模块台账 fixture 先建立、模块结束时恢复/关闭，
    这样单独 ``-k`` 跑本用例也不会把台账长期留在开启状态。
    """
    a = fresh_analysis("eff2")
    params = make_params(a, dev)
    # 显式传正定 H：避免 writeResult 内部走 getHessian()→
    # Parameters::precomputeJacobian（每次 free+realloc 6 个持久 Jacobian 缓冲，
    # 在逐指针台账里 reset 后会成为 live，干扰本用例只测 momenta RAII 的目标）。
    H = torch.eye(a.getNParams(), dtype=torch.float64, device=dev) * 100.0
    out = tmp_path / "warm.root"
    # 先完整走一遍以建立一次性缓存（OutputWorkspace 等），再清零台账。
    a.writeResult(params, str(out), 0, [], H)
    ledger_reset()
    assert _live() == 0
    monkeypatch.setenv("CTPWA_TEST_FAIL_MOMENTA_HELPER", "after_alloc")
    out2 = tmp_path / "fail.root"
    with pytest.raises(RuntimeError, match="CTPWA_TEST_FAIL_MOMENTA_HELPER"):
        a.writeResult(params, str(out2), 0, [], H)
    _sync()
    assert _live() == 0, (
        "convertToLorentzVectors 构造途中异常后仍有存活设备分配（RAII 未覆盖 helper 内部）"
    )


def test_write_interf_result_does_not_leak(ana, dev, tmp_path, fresh_analysis):
    """writeInterfResult resident path (raw device buffers -> DevBuffer RAII)."""
    a = fresh_analysis("eff2")
    params = make_params(a, dev)
    out = tmp_path / "leak_interf.root"
    _check_growth(
        "writeInterfResult (resident)",
        lambda: a.writeInterfResult(params, str(out), [[0, 1]]),
        warmup=1,
        reps=3,
    )


def test_write_interf_result_streaming_does_not_leak(ana, dev, tmp_path,
                                                     fresh_analysis):
    """writeInterfResult streaming (phsp_freed) path: per-chunk buffers + workspace."""
    a = fresh_analysis("free_phsp")
    params = make_params(a, dev)
    out = tmp_path / "leak_interf_stream.root"
    _check_growth(
        "writeInterfResult (streaming)",
        lambda: a.writeInterfResult(params, str(out), [[0, 1]]),
        warmup=1,
        reps=3,
    )


def test_release_frees_analysis_owned_workspaces():
    """analysis::release() 必须把 NLL/Hessian 按 analysis 持有的缓冲全部释放。

    回归：旧版 ComputeNLL 的函数级 static 设备缓存不随 analysis 释放，
    release 后仍会留下 live_count；这里在台账打开的状态下完整走一遍
    NLL + Hessian → release。

    放在子进程里跑，避免同进程其它测试遗留的分配/GC 干扰绝对 live_count。
    """
    code = (
        "import sys, os, torch, ctpwa;"
        f"sys.path.insert(0, {str(REPO_ROOT)!r});"
        f"sys.path.insert(0, {str(TESTS_DIR)!r});"
        f"os.chdir({str(TESTS_DIR)!r});"
        "from support.params import make_params;"
        "from support.paths import CONFIGS_DIR;"
        "ctpwa.analysis._alloc_ledger(True);"
        "a = ctpwa.analysis(str(CONFIGS_DIR / 'flatte.yml'));"
        "dev = torch.device('cuda:0') if ctpwa.backend() == 'cuda' else torch.device('cpu');"
        "p = make_params(a, dev);"
        "a.getNLL(p); a.getHessian(p); a.release();"
        "print('LIVE', ctpwa.analysis._alloc_ledger()['live_count'])"
    )
    pythonpath = [str(REPO_ROOT), str(TESTS_DIR)]
    if os.environ.get("PYTHONPATH"):
        pythonpath.append(os.environ["PYTHONPATH"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(TESTS_DIR), env=env,
        capture_output=True, text=True, timeout=300,
    )
    assert r.returncode == 0, f"子进程失败:\n{r.stderr[-1200:]}"
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("LIVE ")]
    assert line, f"子进程未输出 LIVE: {r.stdout[-500:]}"
    live = int(line[-1].split()[1])
    assert live == 0, f"release 后仍有存活设备分配: {live}"
