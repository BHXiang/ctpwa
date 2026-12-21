"""L3 3 体过程：小步拟合、writeResult 与 reCalcAmp 参数路径。

抓的 bug：
- 拟合循环中 NLL/梯度出现 NaN 或梯度方向错误（simple、with_trans）；
- writeResult 在普通与 trans 折叠参数路径上崩溃或写出空文件；
- theta 扰动不进入 NLL、reCalcAmp 更新振幅崩溃。

后端通用（``dev`` fixture；CPU 构建在 CPU 上跑）；输出全部写 ``tmp_path``。
迁移自 tests/test_endtoend.py 的非真实数据用例；真实数据用例见
tests/scenarios/test_real_data.py。
"""

from __future__ import annotations

import pytest
import torch

import ctpwa

from support.params import make_params


def _clamp_theta(params, ana, n_vec):
    """将 theta 夹持在自由参数 bounds 内（模拟真实优化器的约束行为）。

    toy 数据无物理结构，无约束梯度下降会推着 theta 跑飞触发 1e30 保护，
    因此拟合测试用 bounds 夹持（与 fit.py 的 free_range 行为一致）。
    """
    free_res = ana.getFreeResParams()  # [3, n_res]: init, lower, upper
    lower = free_res[1].to(device=params.device, dtype=torch.float64)
    upper = free_res[2].to(device=params.device, dtype=torch.float64)
    theta = params[2 * n_vec:]
    params[2 * n_vec:] = torch.clamp(theta, lower, upper)
    return params


# ============================================================
# 拟合收敛 / 数值稳定
# ============================================================

@pytest.mark.parametrize("config_key", ["simple", "with_trans"])
def test_fit_nll_decreases(fresh_analysis, dev, config_key):
    """带 bounds 的小步梯度下降：NLL 有限、梯度有限，且从 step 1 起单调下降。

    Track B 修复（旧实现回归）：旧代码在 step 0 先 ``prev = cur`` 再判
    ``prev == cur``，条件恒真 → 2 个参数化例恒 skip，实际从未验证梯度方向。
    修复要点：
    - 步长取 ``lr=1e-4``：实测 simple / with_trans 在 8 步内 NLL 严格单调下降；
      ``lr=1e-3`` 时 toy 数据梯度较激进而震荡（NLL 会上升），不适合做单调判据；
    - step 0 单独记录为 ``history[0]``，从 step 1 起与前一步比较（不再 skip）；
    - 额外断言总下降量显著 > 0，避免"恒不下降"的退化通过。
    """
    # 拟合步会更新 θ → 用 fresh_analysis，避免把拟合后的 recorded θ 留给后续用例
    ana = fresh_analysis(config_key)
    n_vec = ana.getNVector()
    params = _clamp_theta(make_params(ana, dev).clone(), ana, n_vec)
    params = params.requires_grad_(True)
    lr = 1e-4
    n_steps = 8
    history = []
    for step in range(n_steps):
        nll = ana.getNLL(params)
        assert torch.isfinite(nll), (
            f"{config_key} step{step}: NLL 非有限 ({float(nll):.6g}); "
            f"backend={ctpwa.backend()}"
        )
        grad = torch.autograd.grad(nll, params)[0]
        assert torch.isfinite(grad).all(), (
            f"{config_key} step{step}: 梯度非有限; backend={ctpwa.backend()}"
        )
        history.append(float(nll.detach()))
        updated = (params - lr * grad).detach()
        params = _clamp_theta(updated, ana, n_vec).requires_grad_(True)
        if step >= 1:
            prev, cur = history[step - 1], history[step]
            assert cur <= prev + 1e-6, (
                f"{config_key} step{step}: NLL 上升 {prev:.6f} -> {cur:.6f} "
                f"(lr={lr:g}, backend={ctpwa.backend()})"
            )
    total_drop = history[0] - history[-1]
    assert total_drop > 1e-3, (
        f"{config_key}: 梯度下降未产生有效下降 total_drop={total_drop:.6g} "
        f"(history={history}, lr={lr:g}, backend={ctpwa.backend()})"
    )


def test_fit_no_nan(fresh_analysis, dev):
    """拟合过程中 NLL 与梯度始终保持有限（防 NaN 传播）。"""
    ana = fresh_analysis("with_trans")
    n_vec = ana.getNVector()
    params = _clamp_theta(make_params(ana, dev).clone(), ana, n_vec)
    params = params.requires_grad_(True)
    for step in range(5):
        nll = ana.getNLL(params)
        assert torch.isfinite(nll), f"step{step}: NLL 非有限"
        grad = torch.autograd.grad(nll, params)[0]
        assert torch.isfinite(grad).all(), f"step{step}: 梯度非有限"
        updated = (params - 1e-3 * grad).detach()
        params = _clamp_theta(updated, ana, n_vec).requires_grad_(True)


# ============================================================
# writeResult
# ============================================================

def test_write_result(fresh_analysis, dev, tmp_path):
    """writeResult 正常生成输出文件（不崩溃、非空）；输出进 tmp_path。"""
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    out_file = tmp_path / "test_result.root"
    ana.writeResult(params, str(out_file), 0)
    assert out_file.exists(), "writeResult 未生成文件"
    assert out_file.stat().st_size > 0, "writeResult 输出为空文件"


def test_write_result_with_trans(fresh_analysis, dev, tmp_path):
    """trans 约束下 writeResult 也应正常（防折叠参数路径崩溃）。"""
    ana = fresh_analysis("with_trans")
    params = make_params(ana, dev)
    out_file = tmp_path / "test_result_trans.root"
    ana.writeResult(params, str(out_file), 0)
    assert out_file.exists(), "writeResult 未生成文件"


# ============================================================
# reCalcAmp
# ============================================================

def test_recalc_amp_changes_nll(fresh_analysis, dev):
    """theta 扰动 → NLL 变化；reCalcAmp 手动更新不崩溃。

    注：getNLL 每次 forward 内部都 reComputeAmps(params 的 theta)，
    所以 reCalcAmp 的更新会被覆盖——这里验证的是 theta 参数路径本身。
    """
    ana = fresh_analysis("simple")
    params = make_params(ana, dev)
    nll0 = ana.getNLL(params).item()

    n_vec = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    assert n_theta > 0, "simple config 应有自由共振态参数"

    # theta 微扰后 NLL 必须变化（共振态参数进入 NLL 的路径）
    params_pert = params.clone()
    params_pert[2 * n_vec:] *= 1.01
    nll1 = ana.getNLL(params_pert).item()
    assert nll1 != pytest.approx(nll0, abs=1e-6), (
        "theta 扰动后 NLL 应变化"
    )

    # reCalcAmp 用扰动 theta 更新振幅，不崩溃
    ana.reCalcAmp(params_pert[2 * n_vec:])
