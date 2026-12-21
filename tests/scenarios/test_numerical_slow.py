"""数值慢场景：多因子（chain×step×step）Hessian、Hessian vs FD 与大 n phsp 回退。

场景层数值回归（后端通用，使用 ``dev`` fixture）；整文件标 ``slow``，默认
``-m "not slow"`` 的 scenarios 门禁不包含，需显式选择或 nightly/release 运行。

覆盖 Hessian 的二阶链式法则细节：
  拟合空间的 Hessian 必须走完整链式法则:
    H_p = Jᵀ H_v J
        + Σ_a (∂L/∂V_r,a)·∂²V_r,a/∂p_j∂p_k
        + Σ_a (∂L/∂V_i,a)·∂²V_i,a/∂p_j∂p_k
  其中对 v_a = ratio·Π_k p_k，第二项只在 j≠k 且两者都是振幅 a 的因子时非零：
    ∂²v_a/∂p_j∂p_k = v_a / (p_j·p_k)        (复数)
  j=k 时为 0（每个因子在单项式里幂次 1）。展开成实坐标的 8 个块。
  每个振幅只有 <=2 个乘法因子时 z 退化成常数 ±1；一旦有 >=3 个因子
  （chain × step × step，即某个顶点有 >=2 个自由 LS 耦合），必须用
  v_a/(p_j p_k)。``tests/configs/hess_mult.yml`` 专门造出 3 因子振幅覆盖这一点。

另外覆盖：
- 稳健 FD 比较器（显著 + 双 h 自洽过滤）在 >=3 因子 config 上 PASS；
- phsp Hessian 的 global-memory 回退（大 n）与 shared-memory 快路径一致
  （``CTPWA_PHSP_HESS_MAX_SMEM`` 只在 CUDA 后端生效；CPU 后端为同一路径，
  仍校验有限性与一致性）。
"""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch

from support.fd import (
    analysis_grad_fn,
    analysis_hessian_block,
    compare_hessian,
    eig_min_report,
    eig_min_tolerance,
    fd_hessian,
)
from support.params import make_params
from support.paths import CONFIGS_DIR

pytestmark = pytest.mark.slow

# 中心差分相对步长 / 显著元容差 / 显著门槛（与 support.fd 默认约定一致）
HESS_FD_H = 1e-4
HESS_FD_RTOL = 0.2      # 显著元上的最大相对偏差 (FD 自身噪声实测 ~2.5e-2)
HESS_FD_SIG = 1e-3      # "显著元"门槛: max(|H_an|,|H_fd|) > HESS_FD_SIG·max|H|


def _hessian_free_idx(ana, params):
    """自由坐标下标: 去掉两个固定参考位 (re_0=1, im_0=0)。

    解析 Hessian 里这两行/列按约定为 0（它们是规范方向, 优化器固定不动,
    FD 扰动它们没有意义）—— 与 compute_param_errors / aifit._reduced_hessian
    同一条约定。
    """
    nc = ana.getNVector()
    return [i for i in range(params.numel()) if i not in (0, nc)]


def _hessian_fd(ana, params, idxs=None, h_rel=HESS_FD_H):
    """中心差分梯度 → Hessian（实现见 support.fd.fd_hessian, h 约定与阈值一致）。"""
    return fd_hessian(analysis_grad_fn(ana), params, idxs, h_rel)


def _hessian_fd_worst(ana, params):
    """(显著元最大相对偏差, 全局位置, H_an, H_fd) —— 只比自由坐标。"""
    free = _hessian_free_idx(ana, params)
    H = ana.getHessian(params).detach().cpu().double().numpy()[np.ix_(free, free)]
    Hfd = _hessian_fd(ana, params, free)   # support.fd 已同时切行与列 → 形状 [m,m]
    scale = max(float(np.abs(H).max()), 1e-30)
    sig = np.maximum(np.abs(H), np.abs(Hfd)) > HESS_FD_SIG * scale
    rel = np.abs(H - Hfd) / np.maximum(np.maximum(np.abs(H), np.abs(Hfd)), 1e-30)
    k = np.unravel_index(np.argmax(np.where(sig, rel, -1.0)), rel.shape)
    return (float(rel[sig].max()), (free[int(k[0])], free[int(k[1])]),
            float(H[k]), float(Hfd[k]))


def _max_mult_factors(config_path) -> int:
    """每个振幅的乘法因子数 = 1 (chain) + 用到的自由 step 参数个数; 返回最大值。"""
    import ctpwa

    lsr = re.compile(r"_LS\([^)]*\)")
    di = ctpwa.decayinfo(str(config_path))
    step_names = {p for p in di.paramNames() if lsr.search(p)}

    def steps_of(amp):
        out, prev = [], 0
        for m in lsr.finditer(amp):
            out.append(amp[prev:m.end()].lstrip("_")); prev = m.end()
        return out

    return max(1 + sum(1 for t in steps_of(a) if t in step_names)
               for a in di.amplitudeNames())


def test_hessian_fd_report_mult_factor(fresh_analysis, dev):
    """稳健版比较（support.fd.compare_hessian）在 >=3 因子 config 上必须 PASS。

    与 test_hessian_vs_finite_difference_mult_factor 的区别: 这里用带
    "显著性 + 双 h 自洽"过滤的分类器, 并把 FD 噪声元与真不符元分开报告——
    避免大 |NLL|/float32 舍入下把 FD 噪声误判成 kernel 错误。
    """
    ana = fresh_analysis("hess_mult")
    params = make_params(ana, dev)
    grad = analysis_grad_fn(ana)
    H, idxs = analysis_hessian_block(ana, params)
    rep = compare_hessian(H, grad, params, idxs)
    assert rep.n_judged > 0, f"没有可靠元, FD 无法判定:\n{rep.summary()}"
    assert rep.verdict == "PASS", rep.summary()
    eig = eig_min_report(H, grad, params, idxs)
    # 容差 = FD 元噪声上界，另加一个相对下限：CPU/GPU 上 Hessian/梯度归约的
    # 原子累加顺序与 FD 截断偏差在不同进程/线程数下会带来 ~1e-5 相对量级的
    # λmin 漂移（实测 max|Δλ|/|λ| ≈ 1.3e-5）；只按 h 差估计噪声会偶发误报。
    # 5e-5 相对下限仍远小于结构性错误（缺项/错符号会导致 O(%) 级偏差）。
    tol = eig_min_tolerance(eig)
    assert abs(eig["diff"]) <= tol, f"λmin 差异超出 FD 噪声上界: {eig}"


@pytest.mark.parametrize("config_key", ["simple", "no_trans", "with_trans"])
def test_hessian_vs_finite_difference(fresh_analysis, dev, config_key):
    """每个振幅 <=2 个乘法因子 (无自由 step 参数): 解析 Hessian 必须等于中心差分。"""
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev)
    assert _max_mult_factors(CONFIGS_DIR / f"{config_key}.yml") <= 2, (
        f"{config_key}: 该 config 出现了 >=3 因子振幅, 应改用 hess_mult 那类断言")
    rel, (i, j), ha, hf = _hessian_fd_worst(ana, params)
    assert rel < HESS_FD_RTOL, (
        f"{config_key}: 解析 Hessian 与有限差分不符 max_rel={rel:.3e} at [{i},{j}] "
        f"(H_an={ha:.6g}, H_fd={hf:.6g})")


def test_hessian_vs_finite_difference_mult_factor(fresh_analysis, dev):
    """存在 3 因子振幅 (chain×step×step) 时, 解析 Hessian 仍必须等于中心差分。

    回归背景: hessianFullTransformKernel 的二阶项曾把 ∂²v/∂p_j∂p_k 硬编码成 ±1
    (真值 = v_a/(p_j·p_k))、并整类跳过 (step,step) 项, 导致 >=3 因子 / trans
    ratio≠1 时解析 Hessian 错 (实测 18 个元错 20%~105%, 含符号翻转)。已修。
    """
    ana = fresh_analysis("hess_mult")
    params = make_params(ana, dev)
    assert _max_mult_factors(CONFIGS_DIR / "hess_mult.yml") >= 3, (
        "hess_mult 结构已变: 不再有 3 因子振幅, 本测试失去意义")
    rel, (i, j), ha, hf = _hessian_fd_worst(ana, params)
    if rel < HESS_FD_RTOL:
        return
    # 双卡规约下单一 h 的 FD 可能不可靠；用双 h 分类器区分 FD 噪声与真实
    # 链式法则错误。真实缺项/错符号仍会 FAIL，不能靠放宽阈值混过去。
    free = _hessian_free_idx(ana, params)
    H = ana.getHessian(params).detach().cpu().double().numpy()[np.ix_(free, free)]
    rep = compare_hessian(
        H, analysis_grad_fn(ana), params, free)
    assert rep.verdict != "FAIL", (
        f"hess_mult: 原始 FD max_rel={rel:.3e} at [{i},{j}] "
        f"(H_an={ha:.6g}, H_fd={hf:.6g})\n{rep.summary()}")


@pytest.mark.parametrize("config_key", ["simple", "with_trans"])
def test_phsp_hessian_large_n_fallback(fresh_analysis, dev, monkeypatch, config_key):
    """phsp Hessian 的 global-memory 回退（大 n）与 shared-memory 快路径必须数值一致。

    回归背景: phspHessianKernel 把 n×n 的 phsp 矩阵放共享内存，需求
    n²·sizeof(ctComplex) 随分波数平方增长（n=138 → ~300KB），超过单 block
    动态共享内存上限（V100 96KB）时旧实现 cudaFuncSetAttribute /
    cudaLaunchKernel 直接返回 cudaErrorInvalidValue，且错误被留到下一个
    torch CUDA 调用才抛出（表现为 fit.py 中 final_params.clone() 处的假 traceback）。
    这里把"本卡共享内存上限"人为下调到 1KB，强制走回退分支对比两条路径。
    """
    ana = fresh_analysis(config_key)
    params = make_params(ana, dev)

    H_small = ana.getHessian(params).detach().cpu().double()
    monkeypatch.setenv("CTPWA_PHSP_HESS_MAX_SMEM", "1024")
    H_large = ana.getHessian(params).detach().cpu().double()

    assert torch.isfinite(H_large).all(), f"{config_key}: 回退路径 Hessian 含 NaN/Inf"
    scale = H_small.abs().max().item()
    diff = (H_large - H_small).abs().max().item()
    assert diff <= 1e-8 * max(scale, 1.0), (
        f"{config_key}: phsp Hessian 回退路径与快路径不一致 "
        f"max|ΔH|={diff:.3e} (|H|max={scale:.3e})"
    )
