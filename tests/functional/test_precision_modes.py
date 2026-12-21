"""精度档位回归：precision:auto/hybrid/double/float 的默认值、奇偶性与写出。

功能层 GPU/特殊构建用例（合并原 ``test_precision.py`` + ``test_float_mode.py``）。

背景：大统计量分波默认省显存——double .so 上 `precision: auto`（config 缺省）
解析为混合精度（float_amps_=true：驻留振幅矩阵 A 存 float2，显存减半，
核心计算仍是 double，NLL 漂移 ~1e-9 相对量级）；需要全 double 数值时显式写
`precision: double`。

覆盖：
1. 默认值：auto 缺省 = 混合精度，显式 double 不带标记（行为断言 NLL 逐位一致）；
2. 数值奇偶：同一 config 的 precision:hybrid 与 precision:double 实例
   NLL / 梯度 / Hessian / getFitFractions / getEfficiency 逐值一致；
3. precision:float（全 float 档，原 test_float_mode）：
   fixed-θ（interp）与 free-θ（simple）NLL/梯度对 double、Hessian 对 double、
   fixed-θ writeResult 冒烟；
4. 两种精度下 writeResult 都正常出文件（防回归到 gate/崩溃）。

环境约束：
- 需要真实 CUDA 设备 + CUDA 构建（``cuda_required``；CPU 构建自动 skip）；
- 奇偶对比需要 double .so（float .so 上 precision:double 会抛错），因此再加
  一个 double-.so skip 条件（build 精度要求，不是后端/设备选择）；
- 临时配置与输出全部写入 ``tmp_path_factory`` / ``tmp_path``，不落仓库目录；
- 耦合向量统一用 ``support.params``（CPU 生成再搬设备 + 按 .so 精度构造），
  保证跨后端/重复运行同一组参数。
"""

from __future__ import annotations

import pytest
import torch

import ctpwa
from support.configs import inject_precision, read_config, write_config
from support.params import coupling_from_params, make_params

pytestmark = [
    pytest.mark.cuda_required,
    pytest.mark.skipif(
        ctpwa.dev().compiledPrecision() != "double",
        reason="奇偶对比需要 double .so（float .so 上 precision:double 会抛错）",
    ),
]


# ---------------------------------------------------------------
# helpers
# ---------------------------------------------------------------

class _PrecisionArena:
    """在 tmp_path_factory 下生成派生 config 并缓存/释放 analysis。"""

    def __init__(self, root):
        self.root = root
        self._cache = {}

    def analysis(self, name: str, precision: str | None = None):
        """生成 <name>_<precision|auto>.yml（必要时前插 precision 根键）并缓存实例。"""
        key = (name, precision)
        if key not in self._cache:
            base = read_config(name)
            text = base if precision is None else inject_precision(base, precision)
            cfg = write_config(
                self.root / f"{name}_{precision or 'auto'}.yml", text)
            self._cache[key] = ctpwa.analysis(str(cfg))
        return self._cache[key]

    def pair(self, name: str):
        # hybrid = 原 precision:float 的"float-A 混合"行为（precision:float 已升级为全 float 档）
        return self.analysis(name, "hybrid"), self.analysis(name, "double")

    def close(self):
        for ana in self._cache.values():
            try:
                ana.release()
            except Exception:  # noqa: BLE001
                pass


@pytest.fixture(scope="module")
def arena(tmp_path_factory):
    a = _PrecisionArena(tmp_path_factory.mktemp("precision_modes"))
    yield a
    a.close()


def _coupling(ana, device, seed: int = 3):
    """构造双 .so 需要的复耦合向量（统一走 support.params，CPU 生成再搬设备）。"""
    params = make_params(ana, device, seed=seed)
    return coupling_from_params(ana, params, device)


def _nll_grad(ana, device):
    p = make_params(ana, device).requires_grad_(True)
    nll = float(ana.getNLL(p))
    g = torch.autograd.grad(ana.getNLL(p), p)[0].detach().cpu()
    return nll, g


# ---------------------------------------------------------------
# 默认值：auto → 混合精度 float-A
# ---------------------------------------------------------------

def test_auto_default_is_hybrid_float(arena, cuda_device):
    """config 缺省 precision（auto）应等同显式 hybrid（A float2 + double 核心），
    而非 double。

    用行为断言（NLL 逐位一致）替代打印文本检查——"std::cout 标记 + pytest
    capfd"组合在 SLURM/libstdc++ 环境下不稳定（直跑有标记、capfd 下偶发丢失，
    与档位行为无关）。
    """
    ana_auto = arena.analysis("simple", None)      # 无 precision 键 → auto
    ana_hyb = arena.analysis("simple", "hybrid")
    ana_dbl = arena.analysis("simple", "double")
    p = make_params(ana_dbl, cuda_device)
    nll_auto = float(ana_auto.getNLL(p))
    nll_hyb = float(ana_hyb.getNLL(p))
    nll_dbl = float(ana_dbl.getNLL(p))
    # atomic 归约顺序跨调用非确定 → 允许最后几位抖动（rtol 1e-12），
    # 仍远小于 hybrid-vs-double 的 ~1e-8 量级差
    assert abs(nll_auto - nll_hyb) / max(abs(nll_hyb), 1e-30) < 1e-12, (
        "precision:auto 应与 hybrid 一致(rtol 1e-12), "
        f"auto={nll_auto:.13f} hybrid={nll_hyb:.13f}"
    )
    rel = abs(nll_auto - nll_dbl) / max(abs(nll_dbl), 1e-30)
    assert rel < 1e-6, f"auto(hybrid) 与 double 偏差 rel={rel:.2e}（应 ~1e-8）"


# ---------------------------------------------------------------
# NLL / 梯度 / Hessian 奇偶
# ---------------------------------------------------------------

def test_nll_parity(arena, cuda_device):
    """float-A 与 double-A 的 NLL 一致（实测 |Δ|/|NLL| ~ 6e-10）。"""
    af, ad = arena.pair("simple")
    params = make_params(ad, cuda_device)
    nf = af.getNLL(params).item()
    nd = ad.getNLL(params).item()
    assert nf == pytest.approx(nd, rel=1e-5, abs=1e-3), (
        f"NLL 奇偶失配: float={nf:.10f} double={nd:.10f}"
    )


def test_gradient_parity(arena, cuda_device):
    """float-A 与 double-A 的梯度一致（排除固定参考 v0 的数值噪声分量）。"""
    af, ad = arena.pair("simple")
    params = make_params(ad, cuda_device)
    n_vec = ad.getNVector()

    gf = torch.autograd.grad(af.getNLL(params.requires_grad_(True)), params)[0].detach()
    gd = torch.autograd.grad(ad.getNLL(params.requires_grad_(True)), params)[0].detach()

    mask = torch.ones_like(gd, dtype=torch.bool)
    mask[0] = False
    mask[n_vec] = False
    assert mask.any(), "无自由参数可比"
    d = (gf[mask] - gd[mask]).abs()
    scale = gd[mask].abs().clamp_min(1e-6)
    max_rel = (d / scale).max().item()
    assert max_rel < 1e-3, f"梯度奇偶失配, max rel = {max_rel:.2e}"


def test_hessian_parity(arena, cuda_device):
    """float-A 与 double-A 的统一 Hessian 一致（实测 max|ΔH|/max|H| ~ 3e-9）。"""
    af, ad = arena.pair("simple")
    params = make_params(ad, cuda_device)
    hf = af.getHessian(params).detach()
    hd = ad.getHessian(params).detach()
    assert hf.shape == hd.shape
    assert torch.allclose(hf, hd, rtol=1e-4, atol=1e-3), (
        f"Hessian 奇偶失配: max|dH|={(hf - hd).abs().max().item():.3e}"
    )


# ---------------------------------------------------------------
# getFitFractions / getEfficiency 奇偶（双波 config eff2）
# ---------------------------------------------------------------

def test_fit_fractions_parity(arena, cuda_device):
    """双波拟合分数 float-A 与 double-A 一致（中心值 + 误差列）。"""
    af, ad = arena.pair("eff2")
    v = _coupling(ad, cuda_device)
    ff_f = af.getFitFractions(v).cpu()
    ff_d = ad.getFitFractions(v).cpu()
    assert ff_f.shape == ff_d.shape == (2, 2)
    d = (ff_f - ff_d).abs().max().item()
    assert d < 1e-8, f"getFitFractions 奇偶失配, max|d|={d:.3e}"
    # 非平凡性: 两波份额都非 0/1, 且有误差
    center = ff_d[:, 0]
    assert torch.all(center > 0.05) and torch.all(center < 0.95), center.tolist()


def test_efficiency_parity(arena, cuda_device):
    """效率 float-A 与 double-A 一致（ε≡1 中心值 + MC 统计误差列）。"""
    af, ad = arena.pair("eff2")
    v = _coupling(ad, cuda_device)
    ef = af.getEfficiency(v).cpu()
    ed = ad.getEfficiency(v).cpu()
    assert ef.shape == ed.shape == (2, 2)
    d = (ef - ed).abs().max().item()
    assert d < 1e-8, f"getEfficiency 奇偶失配, max|d|={d:.3e}"
    assert torch.all((ef[:, 0] - 1.0).abs() < 1e-6), ef[:, 0].tolist()


# ---------------------------------------------------------------
# float 模式（原 test_float_mode.py）
# ---------------------------------------------------------------

def test_float_fixed_theta_matches_double(arena, cuda_device):
    """fixed-θ（interp，无自由参数）: float 档与 double 档 NLL/梯度一致。"""
    a_f = arena.analysis("interp", "float")
    a_d = arena.analysis("interp", "double")
    nll_f, g_f = _nll_grad(a_f, cuda_device)
    nll_d, g_d = _nll_grad(a_d, cuda_device)
    rel = abs(nll_f - nll_d) / max(abs(nll_d), 1e-30)
    assert rel < 1e-5, f"fixed-θ NLL float vs double rel={rel:.2e}"
    gdiff = (g_f - g_d).abs().max().item()
    assert gdiff < 1e-3, f"fixed-θ grad float vs double maxdiff={gdiff:.2e}"


def test_float_free_theta_matches(arena, cuda_device):
    """free-θ（simple）: Float 档 getNLL+梯度可用，θ 梯度与 double 差异 ~1e-5 量级。"""
    a_f = arena.analysis("simple", "float")
    a_d = arena.analysis("simple", "double")
    nll_f, g_f = _nll_grad(a_f, cuda_device)
    nll_d, g_d = _nll_grad(a_d, cuda_device)
    rel = abs(nll_f - nll_d) / max(abs(nll_d), 1e-30)
    assert rel < 1e-6, f"free-θ NLL float vs double rel={rel:.2e}"
    nv = a_f.getNVector()
    gdiff = (g_f[2 * nv:] - g_d[2 * nv:]).abs().max().item()
    assert gdiff < 1e-3, f"free-θ θ梯度 float vs double maxdiff={gdiff:.2e}"


def test_float_hessian_matches(arena, cuda_device):
    """Float 档 getHessian = hybrid 路径（A float2 + double 计算），与 double 一致。"""
    a_f = arena.analysis("simple", "float")
    a_d = arena.analysis("simple", "double")
    p = make_params(a_d, cuda_device).detach()
    Hf = a_f.getHessian(p).cpu()
    Hd = a_d.getHessian(p).cpu()
    rel = (Hf - Hd).abs().max().item() / max(Hd.abs().max().item(), 1e-30)
    assert rel < 1e-5, f"hessian float vs double rel={rel:.2e}"


def test_float_fixed_theta_write_result(arena, tmp_path, cuda_device):
    """fixed-θ float 档 writeResult 冒烟（A float2 + 消费端上转路径）。"""
    ana = arena.analysis("interp", "float")
    p = make_params(ana, cuda_device).requires_grad_(True)
    out = tmp_path / "w.root"
    ana.writeResult(p.detach(), str(out))
    assert out.exists() and out.stat().st_size > 0


# ---------------------------------------------------------------
# float 模式 writeResult 冒烟（原 gate 语义: FF/EFF 外的低频路径同套上转）
# ---------------------------------------------------------------

@pytest.mark.parametrize("precision", ["hybrid", "double"])
def test_write_result_smoke(precision, arena, cuda_device):
    """两种精度下 writeResult 都正常出文件（防回归到 gate/崩溃）。"""
    af = arena.analysis("simple", precision)
    params = make_params(af, cuda_device)
    out_file = arena.root / f"test_result_{precision}.root"
    af.writeResult(params, str(out_file), 0)
    assert out_file.exists(), f"{precision}: writeResult 未生成文件"
    assert out_file.stat().st_size > 0, f"{precision}: writeResult 空文件"
