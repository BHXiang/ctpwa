"""多卡（hardware/multigpu）：Objective（NLL/grad/Hessian）与 generateMC 的 1-vs-N 一致性。

抓什么 bug（guide §7.4.2 optional 项）：
  * ``analysis.getObjective()`` 底层经 ``getNLL``/autograd/``getHessian``，其 value/
    gradient/Hessian 在 2 卡上必须与单卡参考一致（跨卡归约、主卡 scratch 正确）；
  * ``generateMC(mode="weighted")`` 内部经 ``getIntensity``（batch API 固定单上下文）；
    2 卡 analysis 上生成的事件/权重必须与单卡参考一致，且 ``weights`` 等于同一批
    事件的 ``getIntensity``（weighted = 平坦事例 + |M|² 权重约定）。

参考值：独立子进程 ``CUDA_VISIBLE_DEVICES=0`` 现算（``support.multigpu.single_gpu_reference``）。
容差：NLL/事件 rtol 1e-8~1e-7（hybrid float2 口径），Hessian rtol 1e-5（跨卡求和树），
仍远小于漏算/重复计数/错主卡等真实错误。

所需环境：>=2 张真实 CUDA GPU（自动 skip）；使用 ``_fit_plan``/layout 诊断 → ``internal``。
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close, assert_finite
from support.multigpu import single_gpu_reference
from support.params import make_params
from support.paths import CONFIGS_DIR

pytestmark = [pytest.mark.hardware, pytest.mark.multigpu, pytest.mark.internal]

_DEV = "cuda:0"
_MC_N = 64
_MC_SEED = 1234
_MC_BATCH = 256

_REF_CODE = """
obj = ana.getObjective()
out["obj_value"] = float(obj.value(p).detach().cpu())
out["obj_grad"] = obj.gradient(p).detach().cpu().double().reshape(-1).tolist()
out["obj_hess"] = obj.hessian(p).detach().cpu().double().reshape(-1).tolist()
res = ana.generateMC(64, p, seed=1234, mode="weighted", batch=256)
ev = res["events"].detach().cpu().double()
w = res["weights"].detach().cpu().double()
out["mc_shape"] = list(ev.shape)
out["mc_events"] = ev.reshape(-1).tolist()
out["mc_weights"] = w.reshape(-1).tolist()
"""


@pytest.fixture(scope="module")
def objective_env(tmp_path_factory, mgpu_env):
    """simple 配置的多卡 analysis + 单卡参考（Objective + generateMC）。"""
    cfg = CONFIGS_DIR / "simple.yml"
    ana = ctpwa.analysis(str(cfg))
    p = make_params(ana, torch.device(_DEV), seed=42)
    ref = single_gpu_reference(str(cfg), code=_REF_CODE)
    try:
        yield {"cfg": cfg, "ana": ana, "p": p, "ref": ref}
    finally:
        ana.release()


def test_objective_and_generate_mc_multigpu(objective_env, compare_ref, record_mgpu):
    """Objective value/grad/Hessian 与 generateMC weighted 的 1 卡 vs N 卡一致性。"""
    ana = objective_env["ana"]
    p = objective_env["p"]
    ref = objective_env["ref"]
    cfg = objective_env["cfg"]
    payload = record_mgpu(ana, "objective-toymc", config=str(cfg))
    n_gpus = int(payload["nGpus"])
    assert n_gpus >= 2, f"需要 >=2 卡: nGpus={n_gpus}"
    ctx = {"nGpus": n_gpus, "config": str(cfg), "mc_n": _MC_N, "mc_seed": _MC_SEED}

    # ---- Objective: value / gradient / Hessian ----
    obj = ana.getObjective()
    n_params = int(obj.nParams)
    assert n_params == int(ana.getNParams()), (
        f"Objective nParams={n_params} != analysis.getNParams()={ana.getNParams()} | {ctx}"
    )
    value = obj.value(p)
    grad = obj.gradient(p)
    hess = obj.hessian(p)
    value_f = float(value.detach().cpu())
    grad_f = grad.detach().cpu().double().reshape(-1).numpy()
    hess_f = hess.detach().cpu().double().reshape(-1).numpy()
    assert math.isfinite(value_f), f"Objective value 非有限: {value_f} | {ctx}"
    assert grad_f.shape == (n_params,), f"Objective grad shape={grad_f.shape} | {ctx}"
    assert hess_f.shape == (n_params * n_params,), (
        f"Objective Hessian shape={hess_f.shape} | {ctx}"
    )
    assert_finite(grad_f, name="Objective gradient", context=ctx)
    assert_finite(hess_f, name="Objective Hessian", context=ctx)

    compare_ref(
        "objective value",
        {"obj_value": ref["obj_value"]},
        {"obj_value": value_f},
        rtol=1e-8,
        atol=1e-10,
        context=ctx,
    )
    compare_ref(
        "objective grad",
        {"obj_grad": ref["obj_grad"]},
        {"obj_grad": grad_f.tolist()},
        rtol=2e-7,
        atol=1e-10,
        context=ctx,
    )
    compare_ref(
        "objective hessian",
        {"obj_hess": ref["obj_hess"]},
        {"obj_hess": hess_f.tolist()},
        rtol=1e-5,
        atol=1e-7,
        context=ctx,
    )

    # ---- generateMC weighted：事件/权重 1-vs-N + weights == getIntensity(events) ----
    res = ana.generateMC(_MC_N, p, seed=_MC_SEED, mode="weighted", batch=_MC_BATCH)
    ev = res["events"].detach().cpu().double()
    w = res["weights"].detach().cpu().double()
    assert list(ev.shape) == ref["mc_shape"], (
        f"generateMC events shape={list(ev.shape)} != ref {ref['mc_shape']} | {ctx}"
    )
    assert list(ev.shape) == [_MC_N, 3, 4], f"events shape={list(ev.shape)} | {ctx}"
    assert tuple(w.shape) == (_MC_N,), f"weights shape={tuple(w.shape)} != ({_MC_N},) | {ctx}"
    assert_finite(ev, name="multi-GPU generateMC events", context=ctx)
    assert_finite(w, name="multi-GPU generateMC weights", context=ctx)
    compare_ref(
        "generateMC events",
        {"mc_events": ref["mc_events"]},
        {"mc_events": ev.reshape(-1).numpy().tolist()},
        rtol=1e-7,
        atol=1e-9,
        context=ctx,
    )
    compare_ref(
        "generateMC weights",
        {"mc_weights": ref["mc_weights"]},
        {"mc_weights": w.reshape(-1).numpy().tolist()},
        rtol=1e-7,
        atol=1e-9,
        context=ctx,
    )
    # 内部一致性：weighted 模式 weights 应等于同一批事件的 getIntensity。
    I = ana.getIntensity(ev.to("cpu", torch.float64).contiguous(), p)
    assert_close(
        w,
        I,
        rtol=1e-8,
        atol=1e-10,
        name="multi-GPU generateMC weights == getIntensity(events)",
        context=ctx,
    )
    print(
        f"[multigpu] objective+toymc ok: nGpus={n_gpus} value={value_f:.8g} "
        f"grad_norm={float(np.linalg.norm(grad_f)):.6g} mc_n={len(ev)}"
    )
