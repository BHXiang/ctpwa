"""CPU 后端的 Python API 行为：构建标识、设备校验、精度映射、扩展向量。

只在**当前进程选中 CPU 后端**时运行（GPU 机器上请用 ``CTPWA_DEVICE=cpu``）。
"""

import os

import pytest
import torch

import ctpwa
from conftest import CONFIGS_DIR, cpu_only, make_params

pytestmark = cpu_only

CPU = torch.device("cpu")


# ---------------------------------------------------------------- 公开 API
PUBLIC_API = {
    "decayinfo": "class",
    "dev": "class",
    "analysis": "class",
    "toymc": "class",
    "backend": "function",
    "build_info": "function",
}

#: 这些历史/内部名字**不得**再出现在顶层公共命名空间；统一在 `ctpwa._internal`。
INTERNAL_NOT_PUBLIC = (
    "DecayInfo", "DeviceManager", "devicemanager", "ToyMC",
    "RuntimeBuilder", "RuntimeSpec", "AmpEvaluator", "AmplitudeRuntime",
    "ParameterizationSpec", "ParameterPlan", "CouplingMap",
    "PhaseSpaceGenerator", "PhaseSpaceSource", "GenbodPhaseSpaceSource",
    "TGenPhaseSpaceSource", "PhaseSpaceBatch",
    "Objective", "LikelihoodTerm", "GaussianConstraintTerm",
    "QuadraticPenaltyTerm", "ObjectiveEvaluation", "writeMC",
)


def test_public_facade_is_minimal_and_internal_namespace_forwards_backend():
    """顶层公共 API 只有 4 个小写类 + backend/build_info；其余在 `_internal`。

    历史教训（0.3.15→0.3.16）是“漏转发”；现在公共门面刻意保持精简：
      * `__all__` 精确等于 6 个公共名字；
      * 4 个公共类均为小写（decayinfo/dev/analysis/toymc）；
      * 旧 CamelCase/调试类型不再出现在顶层；
      * 后端模块的全部非下划线符号仍通过 `ctpwa._internal` 可访问（测试/高级用途）。
    """
    import importlib
    import inspect

    assert set(ctpwa.__all__) == set(PUBLIC_API), (
        f"ctpwa.__all__ 应精确为公共 API {sorted(PUBLIC_API)}，实际 {ctpwa.__all__}"
    )
    for name, kind in PUBLIC_API.items():
        assert hasattr(ctpwa, name), f"ctpwa.{name} 缺失"
        obj = getattr(ctpwa, name)
        if kind == "class":
            assert inspect.isclass(obj), f"ctpwa.{name} 应为类"
        else:
            assert callable(obj), f"ctpwa.{name} 应为可调用"
        assert name == name.lower(), f"公共名字应小写: {name}"

    for old in INTERNAL_NOT_PUBLIC:
        assert not hasattr(ctpwa, old), (
            f"{old} 不应再是顶层公共 API（请用 ctpwa._internal.{old}）"
        )

    impl = importlib.import_module(f"ctpwa._{ctpwa.backend()}")
    missing = [
        n for n in dir(impl)
        if not n.startswith("_") and not hasattr(ctpwa._internal, n)
    ]
    assert not missing, f"_internal 未转发后端符号: {missing}"
    # 内部命名空间保留旧 CamelCase 别名，方便旧测试/调试代码指向同一 pybind 类型。
    assert ctpwa._internal.DecayInfo is ctpwa.decayinfo
    assert ctpwa._internal.DeviceManager is ctpwa.dev
    assert ctpwa._internal.devicemanager is ctpwa.dev
    assert ctpwa._internal.ToyMC is ctpwa.toymc


def test_documented_api_present():
    """README/示例中的公共名字必须可直接访问；内部 API 通过 `_internal`。"""
    for name in ("analysis", "decayinfo", "dev", "toymc",
                 "backend", "build_info"):
        assert hasattr(ctpwa, name), f"ctpwa.{name} 缺失"
    for name in ("PhaseSpaceGenerator", "RuntimeBuilder", "Objective",
                 "TGenPhaseSpaceSource"):
        assert hasattr(ctpwa._internal, name), f"ctpwa._internal.{name} 缺失"
    # 文档中仍保留的 diagnostics 子模块
    __import__("ctpwa.diagnostics")


def test_decay_info_usable():
    """decayinfo 不只是"有这个名字"，要真的能构造。"""
    ana = ctpwa.analysis(str(CONFIGS_DIR / "simple.yml"))
    info = ana.getDecayInfo() if hasattr(ana, "getDecayInfo") else None
    if info is None:
        pytest.skip("analysis 未暴露 getDecayInfo")
    assert isinstance(info, ctpwa.decayinfo)


# ---------------------------------------------------------------- 构建标识
def test_backend_string():
    assert ctpwa.backend() == "cpu"


def test_build_info_dict():
    info = ctpwa.build_info()
    assert set(["backend", "precision", "complex_bytes", "has_cuda"]) <= set(info)
    assert info["git_revision"]
    assert info["build_time"]
    assert info["backend"] == "cpu" and info["has_cuda"] is False


# ---------------------------------------------------------------- 设备校验
def test_cpu_tensor_accepted(make_analysis):
    ana = make_analysis("simple")
    p = make_params(ana, CPU)
    assert torch.isfinite(ana.getNLL(p))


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
    assert out.device.type == "cpu"
    assert out.numel() == 1
    assert out[0].item() == pytest.approx(1.0 + 0.0j)


# ---------------------------------------------------------------- 精度映射
def _write_float_config(tmp_path):
    """复制 simple.yml 并加上 precision: float（CPU 应该接受并降级为 double）。"""
    src = CONFIGS_DIR / "simple.yml"
    text = src.read_text(encoding="utf-8")
    dst = CONFIGS_DIR / "_gen_cpu_precision_float.yml"   # tests/_gen_*.yml 已 gitignore
    dst.write_text("precision: float\n" + text, encoding="utf-8")
    return dst


def test_precision_float_accepted_as_double(make_analysis):
    """CPU 后端固定 double：precision: float 照收，但数值应与 double 完全一致。"""
    path = _write_float_config(None)
    try:
        ana_f = ctpwa.analysis(str(path))
        ana_d = make_analysis("simple")
        pf = make_params(ana_f, CPU)
        pd = make_params(ana_d, CPU)
        a = ana_f.getNLL(pf).item()
        b = ana_d.getNLL(pd).item()
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12), f"float 档未映射到 double: {a!r} vs {b!r}"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ---------------------------------------------------------------- 相空间产生
def test_phase_space_generator_cpu():
    """DIYMC 相空间产生本来就是 CPU 的，CPU 构建下必须照常可用。"""
    gen = ctpwa._internal.PhaseSpaceGenerator(str(CONFIGS_DIR / "simple.yml"))
    ev = gen.generate(1000)
    assert ev.shape[0] == 1000
    assert ev.dtype == torch.float64
    assert ev.device.type == "cpu"
