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
import pytest
import torch

import ctpwa

from conftest import CONFIGS_DIR, TESTS_DIR, is_cuda_build, make_params

pytestmark = [
    pytest.mark.skipif(not is_cuda_build(), reason="分配台账只在 CUDA 构建下生效（--wrap）"),
]

# 允许的抖动：个别路径第一次调用会惰性建立 cublas handle / 事件池。
# 热身之后仍应为 0；留 0 表示"严格"。
TOL = 0


def _live():
    return ctpwa.analysis._alloc_ledger()["live_count"]   # None = 只查询


def _check_growth(label, fn, warmup=2, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    before = _live()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    after = _live()
    delta = after - before
    assert delta <= TOL, (
        f"{label}: 重复 {reps} 次后存活分配 +{delta}（{before} → {after}）——疑似设备内存泄漏。"
        "一次只漏几个小分配时字节级探测看不出来，但大统计量下会累积成 OOM。"
    )


@pytest.fixture(scope="module")
def ana():
    a = ctpwa.analysis(str(CONFIGS_DIR / "flatte.yml"))
    ctpwa.analysis._alloc_ledger(True)   # 打开台账并清零
    return a


def test_get_nll_does_not_leak(ana, device):
    params = make_params(ana, device)
    _check_growth("getNLL", lambda: ana.getNLL(params))


def test_get_hessian_does_not_leak(ana, device):
    """这条钉住 BlockTemp 泄漏：Hessian 内部按窗口 × block × GPU 分配临时缓冲。"""
    params = make_params(ana, device)
    _check_growth("getHessian", lambda: ana.getHessian(params))


def test_get_intensity_does_not_leak(ana, device):
    params = make_params(ana, device)
    mom = torch.from_numpy(
        __import__("numpy").loadtxt(TESTS_DIR / "data" / "test_phsp.dat")
    ).double().reshape(-1, 3, 4)[:64]
    _check_growth("getIntensity", lambda: ana.getIntensity(mom, params))


def test_generate_mc_does_not_leak(ana, device):
    params = make_params(ana, device)
    _check_growth("generateMC",
                  lambda: ana.generateMC(32, params, seed=7, batch=2000))


def test_write_result_does_not_leak(ana, device, tmp_path):
    params = make_params(ana, device)
    out = tmp_path / "leak.root"
    _check_growth("writeResult",
                  lambda: ana.writeResult(params, str(out), 0, []),
                  warmup=1, reps=3)
