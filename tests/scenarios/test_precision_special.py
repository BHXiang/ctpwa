"""精度/特化场景：多通道 Flatte Hessian 与 BWR 解析二阶特化对照。

场景层：
- ``test_flatte_multi_channel_hessian``：多通道 Flatte 的 Hessian 回归
  （P=5 / P=9，检查可启动、有限、形状正确）。后端通用（CPU 上 flatte8 实测
  ~25–50s）→ 标 ``slow``；CPU 构建也可运行验证。
- ``test_bwr_spec_matches_bytecode``：BWR 解析特化（纯解析二阶旁路）对照。
  computeCustomHessianKernel 对符合资格的 BWR（param_count==2, q0 链子质量与 θ
  无关）走纯解析二阶（bwrSpecEval 闭式），替代 ~1.7 万条字节码展开（实测 UH
  phsp 段提速 ~20×）。本测试保证特化与字节码数值一致:
    1. simple（BWR）: CTPWA_NO_BWR_SPEC=1（字节码） vs 默认（特化）hessian
       逐元素相对差 < 1e-8（实测 ~1e-14, 解析闭式）;
    2. Flatte/Interp 模型不受影响（无特化资格 → 两模式 hessian 完全一致）。
  BWR 解析特化只接了 CUDA kernel；CPU 走字节码路径，故该用例标
  ``cuda_required``（CPU 构建自动 skip；由 CUDA 侧回归覆盖）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from support.params import make_params
from support.paths import CONFIGS_DIR


@pytest.mark.slow
@pytest.mark.parametrize("cfg,nt", [("flatte4.yml", 5), ("flatte8.yml", 9)])
def test_flatte_multi_channel_hessian(cfg, nt, fresh_analysis, dev):
    """多通道 Flatte 的 Hessian 回归：P=5 / P=9，检查可启动、有限、形状正确。"""
    ana = fresh_analysis(str(CONFIGS_DIR / cfg))
    assert ana.getNFreeTheta() == nt
    p = make_params(ana, dev)
    H = ana.getHessian(p)
    n = 2 * ana.getNVector() + nt
    assert tuple(H.shape) == (n, n)
    assert torch.isfinite(H).all()


def _hess(key, use_bytecode, monkeypatch, fresh_analysis, device):
    if use_bytecode:
        monkeypatch.setenv("CTPWA_NO_BWR_SPEC", "1")
    else:
        monkeypatch.delenv("CTPWA_NO_BWR_SPEC", raising=False)
    ana = fresh_analysis(str(CONFIGS_DIR / f"{key}.yml"))
    p = make_params(ana, device)
    return ana.getHessian(p).detach().cpu().numpy()


@pytest.mark.cuda_required
@pytest.mark.parametrize("key", ["simple", "flatte"])
def test_bwr_spec_matches_bytecode(key, monkeypatch, fresh_analysis, cuda_device):
    h_bc = _hess(key, True, monkeypatch, fresh_analysis, cuda_device)
    h_sp = _hess(key, False, monkeypatch, fresh_analysis, cuda_device)
    denom = max(float(np.abs(h_bc).max()), 1e-30)
    rel = float(np.abs(h_bc - h_sp).max()) / denom
    if key == "simple":
        # BWR 走解析特化（实测 rel ~1e-14）
        assert rel < 1e-8, f"{key}: 特化 vs 字节码 rel={rel:.2e}"
    else:
        # Flatte 无特化资格 → 应完全一致
        assert rel < 1e-12, f"{key}: 非特化模型被误伤 rel={rel:.2e}"
