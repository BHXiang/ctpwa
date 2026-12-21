"""多卡（hardware/multigpu）：两个 analysis 在 2 卡交替求值/写出/强度/重算的状态与设备隔离。

抓什么 bug（guide §7.4.2）：
  * 两个 ``analysis`` 实例各自持有 per-GPU workspace / snapshot / θ 状态；在 2 卡上交替调用
    ``getNLL`` / ``getHessian`` / ``getIntensity`` / ``writeResult`` / ``reCalcAmp`` 后，
    任一实例的 NLL、梯度、Hessian、强度、ROOT 矩阵/积分必须与"自己单独求值"的基线一致，
    不能被另一实例污染；且两实例参数点不同（基线本身必须可区分，避免假通过）。
  * 所有调用后 current device 必须仍为主卡 0；``reCalcAmp`` 不得把设备/状态留给另一实例。
  * ``release()`` 后两实例均失效，且两张卡的 raw 显存回落到基线（各自释放所有卡）；
    这是本机无 2 卡时无法验证、但双卡门禁必须实际跑的路径。

实现：A/B 均用 ``eff2``（2 分波 + 4 个 θ），pA/pB 用不同耦合 seed 且 pB 的 θ 缩放 0.95。
基线在交错调用之前逐实例求值，交错后再求值比较；单卡 1-vs-N 由
``test_derived_multigpu.py`` / ``multigpu_parity.py`` 覆盖，本文件专注**实例间状态/设备不串**。

所需环境：>=2 张真实 CUDA GPU（自动 skip）；使用 ``_fit_plan``/layout 诊断 → ``internal``。
"""

from __future__ import annotations

import gc
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close, assert_finite
from support.configs import absolutize_data_paths, read_config, replace_exact, write_config
from support.params import make_params
from support.paths import CONFIGS_DIR, DATA_DIR
from support.root_io import read_root_matrices, root_keys

pytestmark = [pytest.mark.hardware, pytest.mark.multigpu, pytest.mark.internal]

_DEV = "cuda:0"
_TAU = "_state_tmp"


def _phsp_events(n: int) -> torch.Tensor:
    arr = np.loadtxt(DATA_DIR / "test_phsp.dat")
    ev = torch.from_numpy(np.asarray(arr, dtype=np.float64)).reshape(-1, 3, 4)
    return ev[:n].contiguous()


def _params(ana, seed: int):
    return make_params(ana, torch.device(_DEV), seed=seed)


def _nll_grad(ana, p):
    q = p.detach().clone().requires_grad_(True)
    loss = ana.getNLL(q)
    grad, = torch.autograd.grad(loss, q)
    return float(loss.detach().cpu()), grad.detach().cpu().double().numpy()


def _root_payload(path: Path) -> dict:
    """读 ROOT 的 rec/gen/err 矩阵与 integrals（用于实例自身前后/实例间比较）。"""
    assert path.exists() and path.stat().st_size > 0, f"writeResult 未写出 {path}"
    keys = root_keys(path)
    required = {"integrals", "interference_rec", "interference_gen",
                "interference_rec_err", "interference_gen_err"}
    assert required <= keys, f"ROOT 缺少对象: missing={sorted(required - keys)} keys={sorted(keys)}"
    mats = read_root_matrices(path)
    payload = {
        tag: np.asarray(mats[tag], dtype=float).reshape(-1).tolist()
        for tag in ("rec", "gen", "rec_err", "gen_err")
    }
    payload["integrals"] = dict(mats["integrals"])
    return payload


def _write_tiny_config(tmp_path: Path) -> Path:
    """构造极小合法 simple 配置（用于预热/释放基线，避免首次模块加载污染显存比较）。"""
    lines = (DATA_DIR / "test_phsp.dat").read_text(encoding="utf-8").splitlines()
    dat = tmp_path / "tiny.dat"
    dat.write_text("\n".join(lines[: 2 * 3]) + "\n", encoding="utf-8")
    text = read_config("simple")
    for key in ("data", "phsp", "bkg"):
        pat = re.compile(rf'^(\s*{key}\s*:\s*)\[dat,\s*"[^"]+"\]$', re.M)
        m = pat.search(text)
        assert m is not None, f"simple 缺少 Data.{key}"
        text = replace_exact(text, m.group(0), f'{m.group(1)}[dat, "{dat}"]', label=key)
    return write_config(tmp_path / "tiny_state_warm.yml", absolutize_data_paths(text))


def test_two_analyses_interleaved_state_and_release_on_all_gpus(
    tmp_path, record_mgpu, compare_ref
):
    """2 个 eff2 analysis 在 2 卡交替 NLL/Hessian/getIntensity/writeResult/reCalcAmp。"""
    n_gpus = int(torch.cuda.device_count())
    assert n_gpus >= 2
    cfg_path = CONFIGS_DIR / "eff2.yml"

    # ---- 预热所有卡 context + 一次极小 analysis（模块加载/Gram 等一次性分配）----
    for i in range(n_gpus):
        torch.cuda.set_device(i)
        _ = torch.empty(1, device=f"cuda:{i}").zero_()
        torch.cuda.synchronize(i)
        del _
    torch.cuda.set_device(0)
    warm_cfg = _write_tiny_config(tmp_path)
    warm = ctpwa.analysis(str(warm_cfg))
    wp = None
    try:
        wp = _params(warm, 42)
        assert math.isfinite(float(warm.getNLL(wp)))
    finally:
        wp = None
        warm.release()
        del wp, warm
        gc.collect()
    torch.cuda.synchronize()
    free_base = {i: int(torch.cuda.mem_get_info(i)[0]) for i in range(n_gpus)}
    torch_alloc_base = {i: int(torch.cuda.memory_allocated(i)) for i in range(n_gpus)}

    A = B = None
    pA = pB = None
    H_fixed = None
    thetaA = None
    try:
        A = ctpwa.analysis(str(cfg_path))
        B = ctpwa.analysis(str(cfg_path))
        recA = record_mgpu(A, "state-A", config=str(cfg_path))
        recB = record_mgpu(B, "state-B", config=str(cfg_path))
        n_gpus_A = int(recA["nGpus"])
        n_gpus_B = int(recB["nGpus"])
        assert n_gpus_A == n_gpus_B == n_gpus, (
            f"两实例 nGpus 不一致: A={n_gpus_A} B={n_gpus_B} visible={n_gpus}"
        )
        ctx = {
            "nGpus": n_gpus,
            "config": str(cfg_path),
            "config_A": str(cfg_path),
            "config_B": str(cfg_path),
        }

        pA = _params(A, seed=42)
        pB = _params(B, seed=7)
        n_vec = int(A.getNVector())
        n_theta = int(A.getNFreeTheta())
        if n_theta:
            # pB 同时换耦合（不同 seed）与 θ（0.95×名义值），确保两实例状态可区分。
            pB[2 * n_vec :] = pA[2 * n_vec :] * 0.95
        ev = _phsp_events(33)
        H_fixed = torch.eye(int(pA.numel()), dtype=torch.float64,
                            device=torch.device(_DEV)) * 100.0

        # ---- 基线：逐实例单独求值 ----
        nllA0, gradA0 = _nll_grad(A, pA)
        nllB0, gradB0 = _nll_grad(B, pB)
        assert math.isfinite(nllA0) and math.isfinite(nllB0)
        assert abs(nllA0 - nllB0) > 1e-6 * max(1.0, abs(nllA0)), (
            f"两实例参数点不同，NLL 基线应可区分: nllA={nllA0} nllB={nllB0}"
        )
        hessA0 = A.getHessian(pA).detach().cpu().double()
        hessB0 = B.getHessian(pB).detach().cpu().double()
        intA0 = A.getIntensity(ev, pA).detach().cpu().double()
        intB0 = B.getIntensity(ev, pB).detach().cpu().double()
        assert_finite(intA0, name="A intensity baseline", context=ctx)
        assert_finite(intB0, name="B intensity baseline", context=ctx)
        assert not torch.allclose(intA0, intB0), "两实例 intensity 基线不应完全相同"
        outA0 = tmp_path / "A0.root"
        outB0 = tmp_path / "B0.root"
        A.writeResult(pA, str(outA0), 0, [], H_fixed)
        B.writeResult(pB, str(outB0), 0, [], H_fixed)
        rootA0 = _root_payload(outA0)
        rootB0 = _root_payload(outB0)
        assert not np.allclose(rootA0["rec"], rootB0["rec"], rtol=1e-6, atol=1e-8), (
            "两实例 rec 矩阵基线不应完全相同"
        )
        assert torch.cuda.current_device() == 0, "基线求值后 current device 不在主卡 0"

        # ---- 交错调用：A/B 交替 NLL → Hessian → intensity → writeResult ----
        nllA1 = float(A.getNLL(pA))
        assert torch.cuda.current_device() == 0
        nllB1 = float(B.getNLL(pB))
        assert torch.cuda.current_device() == 0
        hessA1 = A.getHessian(pA).detach().cpu().double()
        assert torch.cuda.current_device() == 0
        hessB1 = B.getHessian(pB).detach().cpu().double()
        assert torch.cuda.current_device() == 0
        intA1 = A.getIntensity(ev, pA).detach().cpu().double()
        assert torch.cuda.current_device() == 0
        intB1 = B.getIntensity(ev, pB).detach().cpu().double()
        assert torch.cuda.current_device() == 0
        outA1 = tmp_path / "A1.root"
        outB1 = tmp_path / "B1.root"
        A.writeResult(pA, str(outA1), 0, [], H_fixed)
        assert torch.cuda.current_device() == 0
        B.writeResult(pB, str(outB1), 0, [], H_fixed)
        assert torch.cuda.current_device() == 0

        # ---- reCalcAmp 跨实例：改 A 的 θ 不得影响 B 的状态/设备 ----
        thetaA = A.getFreeResParams()[0].double().to(torch.device(_DEV))
        try:
            A.reCalcAmp(thetaA * 1.02)
            assert torch.cuda.current_device() == 0, (
                f"A.reCalcAmp 后 current device={torch.cuda.current_device()} != 0"
            )
            nllB_during = float(B.getNLL(pB))
            assert torch.cuda.current_device() == 0, (
                f"B.getNLL 后 current device={torch.cuda.current_device()} != 0"
            )
            assert_close(
                nllB_during,
                nllB0,
                rtol=1e-8,
                atol=1e-10,
                name="A.reCalcAmp 不应改变 B 的 NLL",
                context=ctx,
            )
        finally:
            A.reCalcAmp(thetaA)
        assert torch.cuda.current_device() == 0
        nllA_restored = float(A.getNLL(pA))
        assert_close(
            nllA_restored,
            nllA0,
            rtol=1e-8,
            atol=1e-10,
            name="A.reCalcAmp 恢复 θ 后 NLL",
            context=ctx,
        )

        # 第二轮交错：确认状态仍各自稳定
        nllA2 = float(A.getNLL(pA))
        nllB2 = float(B.getNLL(pB))
        hessA2 = A.getHessian(pA).detach().cpu().double()
        hessB2 = B.getHessian(pB).detach().cpu().double()
        intA2 = A.getIntensity(ev, pA).detach().cpu().double()
        intB2 = B.getIntensity(ev, pB).detach().cpu().double()
        outA2 = tmp_path / "A2.root"
        outB2 = tmp_path / "B2.root"
        A.writeResult(pA, str(outA2), 0, [], H_fixed)
        B.writeResult(pB, str(outB2), 0, [], H_fixed)
        assert torch.cuda.current_device() == 0

        # ---- 与各自基线比较（状态不串） ----
        for label, got, exp in (
            ("A nll#1", nllA1, nllA0),
            ("B nll#1", nllB1, nllB0),
            ("A nll#2", nllA2, nllA0),
            ("B nll#2", nllB2, nllB0),
        ):
            assert_close(got, exp, rtol=1e-8, atol=1e-10, name=label, context=ctx)
        assert_close(hessA1, hessA0, rtol=1e-6, atol=1e-8,
                     name="A Hessian#1", context=ctx)
        assert_close(hessB1, hessB0, rtol=1e-6, atol=1e-8,
                     name="B Hessian#1", context=ctx)
        assert_close(hessA2, hessA0, rtol=1e-6, atol=1e-8,
                     name="A Hessian#2", context=ctx)
        assert_close(hessB2, hessB0, rtol=1e-6, atol=1e-8,
                     name="B Hessian#2", context=ctx)
        for label, got, exp in (
            ("A intensity#1", intA1, intA0),
            ("B intensity#1", intB1, intB0),
            ("A intensity#2", intA2, intA0),
            ("B intensity#2", intB2, intB0),
        ):
            assert_close(got, exp, rtol=1e-9, atol=1e-12, name=label, context=ctx)

        for label, path, baseline in (
            ("A write#1", outA1, rootA0),
            ("B write#1", outB1, rootB0),
            ("A write#2", outA2, rootA0),
            ("B write#2", outB2, rootB0),
        ):
            got = _root_payload(path)
            compare_ref(
                f"state {label}",
                baseline,
                got,
                rtol=1e-6,
                atol=1e-8,
                context={**ctx, "instance": label[0]},
            )

        print(
            f"[multigpu] state ok: nGpus={n_gpus} nllA={nllA0:.6g} nllB={nllB0:.6g} "
            f"A/B 各自交替后一致"
        )
    finally:
        # ---- release 释放所有卡：两实例失效 + 每卡显存回到预热基线 ----
        if A is not None:
            A.release()
        if B is not None:
            B.release()
        # 释放测试持有的 torch 设备张量（params/H 等），再核对显存/设备。
        H_fixed = None
        thetaA = None
        pA = pB = None
        del H_fixed, thetaA, pA, pB
        gc.collect()
        for i in range(n_gpus):
            torch.cuda.synchronize(i)
        if A is not None:
            assert not A.isValid(), "A.release() 后仍 isValid"
        if B is not None:
            assert not B.isValid(), "B.release() 后仍 isValid"
        assert torch.cuda.current_device() == 0, (
            f"release 后 current device={torch.cuda.current_device()} != 0"
        )
        if "free_base" in locals():
            for i in range(n_gpus):
                free_after = int(torch.cuda.mem_get_info(i)[0])
                leaked = free_base[i] - free_after
                assert leaked <= 16 * 1024**2, (
                    f"release 后 GPU{i} 显存未回到基线: base_free={free_base[i]} "
                    f"after_free={free_after} leaked={leaked / 1024**2:.1f} MiB "
                    f"(2 analysis 应在所有卡释放 buffer)"
                )
                alloc_after = int(torch.cuda.memory_allocated(i))
                assert alloc_after == torch_alloc_base[i], (
                    f"release 后 GPU{i} Torch allocator 残留: base={torch_alloc_base[i]} "
                    f"after={alloc_after}"
                )
