"""L1 debug 层：构建标识 / 公共 API / 构造入口 smoke（CPU 后端）。

层：debug（debug_core，cpu_only）。抓的 bug：import 失败、backend/build_info
缺失或错报、公共 6 名/`_internal` 断链、analysis 构造失败、CPU 张量被拒、精度
映射把 float 档跑成非 double、DIYMC 相空间产生器不可用。
环境：CPU 后端构建（``CTPWA_DEVICE=cpu``）；``test_cuda_tensor_rejected`` 另需
本机有 CUDA 设备才执行（否则 skip）。

与 functional/test_public_api_contract.py 的分工：API 面精确断言（``__all__``
等）在 L2；这里只保证公共入口可用、构造不崩。
"""

import pytest
import torch

import ctpwa
from support.configs import derive_config
from support.params import make_params
from support.paths import CONFIGS_DIR

pytestmark = [pytest.mark.debug_core, pytest.mark.cpu_only]

CPU = torch.device("cpu")


# ---------------------------------------------------------------- 公开 API
@pytest.mark.internal
def test_documented_api_present():
    """README/示例中的公共名字必须可直接访问；内部 API 通过 `_internal`。"""
    for name in ("analysis", "decayinfo", "dev", "toymc",
                 "backend", "build_info"):
        assert hasattr(ctpwa, name), (
            f"ctpwa.{name} 缺失（backend={ctpwa.backend()}, build_info={ctpwa.build_info()}）"
        )
    for name in ("PhaseSpaceGenerator", "RuntimeBuilder", "Objective",
                 "TGenPhaseSpaceSource"):
        assert hasattr(ctpwa._internal, name), f"ctpwa._internal.{name} 缺失"
    # 文档中仍保留的 diagnostics 子模块
    __import__("ctpwa.diagnostics")


def test_decay_info_usable(make_analysis):
    """decayinfo 不只是“有这个名字”，要真的能构造并从 analysis 取到。"""
    ana = make_analysis("simple")
    info = ana.getDecayInfo()
    assert isinstance(info, ctpwa.decayinfo), (
        f"getDecayInfo 返回 {type(info)!r}，期望 ctpwa.decayinfo; "
        f"backend={ctpwa.backend()}, config=simple"
    )
    assert info.isValid(), f"simple: DecayInfo 无效: {info.errors()}"
    assert info.nAmplitudes() > 0, "simple: 振幅数应为正"


def test_analysis_construct_smoke(fresh_analysis):
    """最小构造 smoke：simple 配置能构造出可用 analysis 并正常释放（teardown）。"""
    ana = fresh_analysis("simple")
    ctx = f"backend={ctpwa.backend()}, config=simple"
    assert ana.isValid(), f"simple 构造失败: {ctx}"
    n_vec, n_theta = ana.getNVector(), ana.getNFreeTheta()
    assert n_vec >= 1, f"nVector={n_vec} 应为正 ({ctx})"
    assert ana.getNParams() == 2 * n_vec + n_theta, (
        f"getNParams 与 2*nVector+nTheta 不一致: "
        f"nParams={ana.getNParams()}, nVector={n_vec}, nTheta={n_theta} ({ctx})"
    )
    assert len(ana.getParamNames()) == n_vec + n_theta, (
        f"参数名数量应与自由参数数一致: {len(ana.getParamNames())} != {n_vec + n_theta} ({ctx})"
    )


# ---------------------------------------------------------------- 构建标识
def test_backend_string():
    assert ctpwa.backend() == "cpu", (
        f"cpu_only 模块应在 CPU 后端运行，实际 backend={ctpwa.backend()!r}"
    )


def test_build_info_dict():
    info = ctpwa.build_info()
    assert set(["backend", "precision", "complex_bytes", "has_cuda"]) <= set(info), (
        f"build_info 缺字段: {sorted(info)}"
    )
    assert info["git_revision"], f"build_info 缺 git_revision: {info}"
    assert info["build_time"], f"build_info 缺 build_time: {info}"
    assert info["backend"] == "cpu" and info["has_cuda"] is False, (
        f"CPU 构建的 build_info 异常: {info}"
    )


# ---------------------------------------------------------------- 设备校验
def test_cpu_tensor_accepted(make_analysis):
    ana = make_analysis("simple")
    p = make_params(ana, CPU)
    nll = ana.getNLL(p)
    assert torch.isfinite(nll), (
        f"simple: CPU 参数上 NLL 非有限: {nll.item()!r}; backend={ctpwa.backend()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="本机无 CUDA 设备")
def test_cuda_tensor_rejected(make_analysis):
    """CPU 构建喂 CUDA 张量必须报错，而不是在 kernel 里解引用野指针。"""
    ana = make_analysis("simple")
    p = make_params(ana, CPU).cuda()
    with pytest.raises(RuntimeError, match="CPU|device|设备"):
        ana.getNLL(p)


# ---------------------------------------------------------------- 扩展向量
def test_extended_vector(make_analysis):
    """自由耦合 → 扩展振幅耦合；单振幅 trivially 等于自身。"""
    ana = make_analysis("simple")
    v = torch.tensor([1.0 + 0.0j], dtype=torch.complex128)
    out = ana.getExtendedVector(v)
    assert out.device.type == "cpu", f"扩展向量设备应为 cpu，实际 {out.device}"
    assert out.numel() == 1, f"扩展向量长度应为 1，实际 {out.numel()}"
    assert out[0].item() == pytest.approx(1.0 + 0.0j), f"扩展向量值异常: {out}"


# ---------------------------------------------------------------- 精度映射
def test_precision_float_accepted_as_double(tmp_path, make_analysis, fresh_analysis):
    """CPU 后端固定 double：precision: float 照收，但数值应与 double 完全一致。"""
    cfg = derive_config(
        tmp_path, "simple", prepend="precision: float\n",
        name="simple_precision_float.yml",
    )
    ana_f = fresh_analysis(str(cfg))
    ana_d = make_analysis("simple")
    pf = make_params(ana_f, CPU)
    pd = make_params(ana_d, CPU)
    a = ana_f.getNLL(pf).item()
    b = ana_d.getNLL(pd).item()
    assert a == pytest.approx(b, rel=1e-12, abs=1e-12), (
        f"float 档未映射到 double: float={a!r} vs double={b!r}; "
        f"backend={ctpwa.backend()}, precision={ctpwa.build_info().get('precision')}"
    )


# ---------------------------------------------------------------- 相空间产生
@pytest.mark.internal
def test_phase_space_generator_cpu():
    """DIYMC 相空间产生本来就是 CPU 的，CPU 构建下必须照常可用。"""
    gen = ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / "simple.yml"))
    ev = gen.generate(1000)
    assert ev.shape[0] == 1000, f"生成事件数异常: shape={tuple(ev.shape)}"
    assert ev.dtype == torch.float64, f"事件 dtype 应为 float64，实际 {ev.dtype}"
    assert ev.device.type == "cpu", f"事件设备应为 cpu，实际 {ev.device}"
