"""多卡（hardware/multigpu）：写出/尾批 truth 与主设备恢复回归。

迁移自 ``tests/test_write_result_robustness.py`` 的 3 个双卡用例（保留原测试名）：
  * ``test_truth_batch_smaller_than_gpu_count``：``phsp_truth`` 只有 1 个事件且
    ``CTPWA_TRUTH_BATCH=1``，强制 ``n_batch < n_gpus``（tail batch ``active_gpus<cap``）；
    不得把空 map 交给 AmpGen；FF 与单卡参考一致、NLL 有限。
  * ``test_recalc_amp_restores_primary_device``：``reCalcAmp`` 后 current device 仍是主卡 0。
  * ``test_sequential_analyses_restore_primary_device``：连续构造/析构 analysis
    不能把 current device 留在 1（否则下一个对象选错主卡）。

原用例在单卡常态 skip；本文件由 ``hardware/multigpu`` 自动 marker 在 <2 卡时 skip。
参考值用独立子进程 ``CUDA_VISIBLE_DEVICES=0`` 现算（``support.multigpu``）。
所需环境：>=2 张真实 CUDA GPU；使用 ``_fit_plan``/layout 诊断 → ``internal``。
"""

from __future__ import annotations

import gc
import math

import pytest
import torch

import ctpwa
from support.asserts import assert_finite
from support.configs import derive_config
from support.ledger import fit_plan
from support.multigpu import single_gpu_reference
from support.params import coupling_from_params, make_params
from support.paths import CONFIGS_DIR, DATA_DIR

pytestmark = [pytest.mark.hardware, pytest.mark.multigpu, pytest.mark.internal]

_DEV = "cuda:0"


def _params(ana, seed: int = 42):
    return make_params(ana, torch.device(_DEV), seed=seed)


def _coupling(ana, p):
    return coupling_from_params(ana, p, _DEV)


def test_truth_batch_smaller_than_gpu_count(tmp_path, monkeypatch, compare_ref,
                                            record_mgpu):
    """``n_batch<n_gpus`` 时不得把空 map 交给 AmpGen（tail batch active_gpus<cap）。"""
    lines = (DATA_DIR / "test_phsp.dat").read_text(encoding="utf-8").splitlines()
    one = tmp_path / "one.dat"
    one.write_text("\n".join(lines[:3]) + "\n", encoding="utf-8")
    cfg = derive_config(
        tmp_path,
        "eff2",
        name="one_truth.yml",
        replacements={
            '  phsp_truth: [dat, "./data/test_phsp.dat"]': f'  phsp_truth: [dat, "{one}"]'
        },
    )
    monkeypatch.setenv("CTPWA_TRUTH_BATCH", "1")

    ana = ctpwa.analysis(str(cfg))
    try:
        payload = record_mgpu(ana, "truth-batch<gpu-count", config=str(cfg))
        plan = fit_plan(ana)
        n_gpus = int(plan["nGpus"])
        assert n_gpus >= 2, f"需要 >=2 卡: nGpus={n_gpus}"
        assert int(plan["batchScanEvents"]) == 1, (
            f"CTPWA_TRUTH_BATCH=1 未进入计划: batchScanEvents={plan['batchScanEvents']}"
        )
        ctx = {
            "nGpus": n_gpus,
            "config": str(cfg),
            "truth_events": 1,
            "truth_batch": 1,
            "batchScanEvents": plan["batchScanEvents"],
        }
        # 每张卡 resident 仍有事件（空的是 truth 批，不是 resident 分片）
        for g, row in enumerate(plan["eventLayout"]["events"]):
            assert sum(row) > 0, f"GPU{g} resident 为空（应被拒绝） | {ctx}"

        p = _params(ana)
        cpl = _coupling(ana, p)
        H = torch.eye(int(p.numel()), dtype=torch.float64, device=_DEV) * 100.0
        ff = ana.getFitFractions(cpl, H)
        ff = ff.detach().cpu().double()
        assert tuple(ff.shape) == (2, 2), (
            f"getFitFractions shape={tuple(ff.shape)} != (2,2) | {ctx}"
        )
        assert_finite(ff, name="truth=1 FF", context=ctx)
        nll = float(ana.getNLL(p))
        assert math.isfinite(nll), f"truth_batch< nGpus 后 NLL 非有限: {nll} | {ctx}"

        # 与单卡参考（同一 config、同一 TRUTH_BATCH=1）比对
        ref = single_gpu_reference(
            str(cfg),
            code="""
n = ana.getNVector()
dt = torch.float32 if int(ctpwa.build_info()["complex_bytes"]) == 8 else torch.float64
cpl = torch.complex(p[:n].to(dt), p[n:2 * n].to(dt)).contiguous().to("cuda:0")
H = torch.eye(p.numel(), dtype=torch.float64, device="cuda:0") * 100.0
ff = ana.getFitFractions(cpl, H).detach().cpu().double()
out["ff_center"] = ff[:, 0].tolist()
out["ff_err"] = ff[:, 1].tolist()
out["nll"] = float(ana.getNLL(p))
""",
        )
        compare_ref(
            "truth-batch<gpu-count ff",
            {"ff_center": ref["ff_center"], "ff_err": ref["ff_err"]},
            {"ff_center": ff[:, 0].numpy().tolist(), "ff_err": ff[:, 1].numpy().tolist()},
            rtol=2e-7,
            atol=2e-9,
            context=ctx,
        )
        compare_ref(
            "truth-batch<gpu-count nll",
            {"nll": ref["nll"]},
            {"nll": nll},
            rtol=1e-8,
            atol=1e-10,
            context=ctx,
        )
        print(
            f"[multigpu] truth-batch<gpu-count ok: nGpus={n_gpus} "
            f"truth=1 batch=1 ff={ff[:, 0].tolist()}"
        )
    finally:
        ana.release()


def test_recalc_amp_restores_primary_device(fresh_analysis, record_mgpu):
    """``reCalcAmp`` 内部切卡后必须恢复调用前/主设备（current device 留在 0）。"""
    torch.cuda.set_device(0)
    ana = fresh_analysis("eff2")
    record_mgpu(ana, "recalc-amp", config=str(CONFIGS_DIR / "eff2.yml"))
    p = _params(ana)
    nll0 = float(ana.getNLL(p))
    assert math.isfinite(nll0), f"初始 NLL 非有限: {nll0}"
    theta = ana.getFreeResParams()[0].double().to(torch.device(_DEV))
    try:
        ana.reCalcAmp(theta * 1.05)
        assert torch.cuda.current_device() == 0, (
            f"reCalcAmp 后 current device={torch.cuda.current_device()} != 0"
        )
        nll1 = float(ana.getNLL(p))
        assert math.isfinite(nll1), f"reCalcAmp(1.05θ) 后 NLL 非有限: {nll1}"
    finally:
        ana.reCalcAmp(theta)
    assert torch.cuda.current_device() == 0, (
        f"reCalcAmp 恢复 θ 后 current device={torch.cuda.current_device()} != 0"
    )
    nll2 = float(ana.getNLL(p))
    assert math.isfinite(nll2), f"reCalcAmp 恢复 θ 后 NLL 非有限: {nll2}"


def test_sequential_analyses_restore_primary_device(record_mgpu):
    """析构不能把 current device 留在 1，害下一个对象选错主卡。

    注意：这里必须直接构造并 ``del``（不放进 fixture 列表），否则对象被夹具引用
    不会析构，测不到析构路径的设备恢复。
    """
    cfg = CONFIGS_DIR / "eff2.yml"
    torch.cuda.set_device(0)
    for i in range(3):
        ana = ctpwa.analysis(str(cfg))
        record_mgpu(ana, f"sequential-analysis#{i}", config=str(cfg))
        p = _params(ana)
        nll = float(ana.getNLL(p))
        assert math.isfinite(nll), f"sequence#{i} NLL 非有限: {nll}"
        assert torch.cuda.current_device() == 0, (
            f"sequence#{i} 求值后 current device={torch.cuda.current_device()} != 0"
        )
        del ana
        gc.collect()
        assert torch.cuda.current_device() == 0, (
            f"sequence#{i} 析构后 current device={torch.cuda.current_device()} != 0"
            "（下一个 analysis 会选错主卡）"
        )
