"""M1 / G1 架构边界验收测试（静态依赖审计 + 公共模型 API 边界）。

对应 ARCHITECTURE_REFACTOR_PLAN.md：
- §3.3.1 静态模型唯一入口：公共静态模型只有 `DecayInfo`（内部不可变 PImpl Plan）；
- §4 INV-01 / INV-09：`ResultBuilder`/`PhspGramBuild` 不得反向 include `Analysis.h`；
  模型/计划层（config）不得依赖上层；
- §5 Phase 1 P1.2/P1.5：DecayInfo PImpl、helper 迁到独立 support 头；
- §7.3 公共 API 兼容：旧公开入口仍可用，内部实现名不成为公共 API。

测试全部为 host-only（除最后一个轻量 `analysis(simple)` 冒烟），不读数据文件、不需要 GPU：

    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_architecture_boundaries.py -v
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import ctpwa

REPO = Path(__file__).resolve().parent.parent
INCLUDE = REPO / "include"
SRC = REPO / "src"
CONFIGS_DIR = Path(__file__).resolve().parent / "configs"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _strip_comments(text: str) -> str:
    """去掉 C/C++ 注释（保留字符串/换行结构即可，测试只做正则审计）。"""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _includes(path: Path) -> list[str]:
    """返回文件里 `#include <...>` / `#include "..."` 的目标（去注释）。"""
    text = _strip_comments(path.read_text(encoding="utf-8"))
    return re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', text, flags=re.M)


def _norm(inc: str) -> str:
    return inc.replace("\\", "/")


def _is_analysis_header(inc: str) -> bool:
    n = _norm(inc)
    return n == "Analysis.h" or n.endswith("/Analysis.h")


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def _build_local_include_index():
    """本地 include 解析索引：相对路径与 basename 均映射到仓库内文件。"""
    files = {}
    for root in (INCLUDE, SRC):
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp"):
                files[_rel(p)] = p
    by_name: dict[str, list[str]] = {}
    for rel, p in files.items():
        by_name.setdefault(p.name, []).append(rel)
    return files, by_name


def _resolve_include(inc: str, files, by_name) -> list[str]:
    n = _norm(inc)
    if n in files:
        return [n]
    return list(by_name.get(Path(n).name, []))


def _transitive_reaches(start_rel: str, target_rel: str) -> list[str] | None:
    """在仓库本地头文件依赖图中做 BFS；返回从 start 到 target 的 include 路径。"""
    files, by_name = _build_local_include_index()
    if start_rel not in files:
        raise KeyError(f"找不到源文件 {start_rel}")
    parent: dict[str, str | None] = {start_rel: None}
    stack = [start_rel]
    while stack:
        cur = stack.pop()
        for inc in _includes(files[cur]):
            for nxt in _resolve_include(inc, files, by_name):
                if nxt == target_rel:
                    chain = [nxt]
                    x: str | None = cur
                    while x is not None:
                        chain.append(x)
                        x = parent[x]
                    return list(reversed(chain))
                if nxt not in parent:
                    parent[nxt] = cur
                    stack.append(nxt)
    return None


# ---------------------------------------------------------------------------
# 1) P1.5 / INV-09：反向 include 清理
# ---------------------------------------------------------------------------

def test_result_builder_does_not_include_analysis_header():
    rel = "src/app/ResultBuilder.cu"
    incs = _includes(REPO / rel)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad = [i for i in incs if _is_analysis_header(i)]
    assert not bad, f"{rel} 仍反向 include Analysis.h: {bad}"
    assert any(_norm(i).endswith("AppSupport.h") for i in incs), (
        f"{rel} 应直接 include 独立 support 头 AppSupport.h，实际: {incs}"
    )
    chain = _transitive_reaches(rel, "include/app/Analysis.h")
    assert chain is None, (
        f"{rel} 经本地头文件传递依赖到 Analysis.h: {' -> '.join(chain or [])}"
    )


def test_phsp_gram_build_does_not_include_analysis_header():
    rel = "src/fit/PhspGramBuild.cu"
    incs = _includes(REPO / rel)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad = [i for i in incs if _is_analysis_header(i)]
    assert not bad, f"{rel} 仍反向 include Analysis.h: {bad}"
    assert any(_norm(i).endswith("PhspStreaming.h") for i in incs), (
        f"{rel} 应直接 include 独立 support 头 PhspStreaming.h，实际: {incs}"
    )
    chain = _transitive_reaches(rel, "include/app/Analysis.h")
    assert chain is None, (
        f"{rel} 经本地头文件传递依赖到 Analysis.h: {' -> '.join(chain or [])}"
    )


def test_support_headers_are_independent_and_hold_moved_helpers():
    """P1.5：helper 迁到独立 support 头；它们不得反向依赖 Analysis.h。"""
    app_support = INCLUDE / "app" / "AppSupport.h"
    phsp_streaming = INCLUDE / "fit" / "PhspStreaming.h"
    analysis_h = INCLUDE / "app" / "Analysis.h"
    assert app_support.exists(), "缺少 include/app/AppSupport.h（P1.5）"
    assert phsp_streaming.exists(), "缺少 include/fit/PhspStreaming.h（P1.5）"
    assert analysis_h.exists(), "缺少 include/app/Analysis.h"

    for hdr in (app_support, phsp_streaming):
        incs = _includes(hdr)
        bad = [i for i in incs if _is_analysis_header(i)]
        assert not bad, f"{_rel(hdr)} 不得依赖 Analysis.h: {bad}"

    app_body = _strip_comments(app_support.read_text(encoding="utf-8"))
    for sym in (
        "jpLabel",
        "readWeightsFromFile",
        "convertToLorentzVectors",
        "mergeMaps",
        "sanitizeROOTName",
    ):
        assert re.search(rf"\b{re.escape(sym)}\s*\(", app_body), (
            f"AppSupport.h 缺少迁出的 helper {sym}"
        )

    phsp_body = _strip_comments(phsp_streaming.read_text(encoding="utf-8"))
    for sym in (
        "castPhspBatchToDoubleKernel",
        "scalePhspAmpsDoubleKernel",
        "scalePhspAmpsDouble",
        "scalePhspSByWeightKernel",
        "axpyZComplexKernel",
        "axpyZComplex",
    ):
        assert re.search(rf"\b{re.escape(sym)}\s*\(", phsp_body), (
            f"PhspStreaming.h 缺少迁出的 helper {sym}"
        )

    # Analysis.h 仍 include 两个 support 头，保持既有调用者可见性。
    analysis_incs = [_norm(i) for i in _includes(analysis_h)]
    assert any(i.endswith("AppSupport.h") for i in analysis_incs)
    assert any(i.endswith("PhspStreaming.h") for i in analysis_incs)


# ---------------------------------------------------------------------------
# 2) 模型/计划层不依赖上层（INV-08 / INV-09）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rel",
    [
        "include/config/Info.cuh",
        "include/config/ParameterPlan.cuh",
        "src/config/Info.cu",
        "src/config/ParameterPlan.cu",
    ],
)
def test_model_layer_does_not_depend_on_analysis_or_app(rel):
    path = REPO / rel
    assert path.exists(), f"缺少 {rel}"
    incs = _includes(path)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad = [
        i for i in incs
        if _is_analysis_header(i)
        or _norm(i).startswith("app/")
        or _norm(i).startswith("analysis/")
    ]
    assert not bad, f"{rel} 不应依赖上层 analysis/app: {bad}"
    chain = _transitive_reaches(rel, "include/app/Analysis.h")
    assert chain is None, (
        f"{rel} 经本地头文件传递依赖到 Analysis.h: {' -> '.join(chain or [])}"
    )


# ---------------------------------------------------------------------------
# 3) DecayInfo PImpl / 唯一公共静态模型
# ---------------------------------------------------------------------------

def test_decay_info_public_header_uses_opaque_immutable_pimpl():
    """P1.2 / INV-01：公共头只暴露 opaque Plan + shared_ptr<const Plan>。"""
    hdr_path = INCLUDE / "config" / "Info.cuh"
    body = _strip_comments(hdr_path.read_text(encoding="utf-8"))
    assert re.search(r"\bstruct\s+Plan\s*;", body), (
        "DecayInfo 公共头应前置声明 opaque `struct Plan;`"
    )
    assert re.search(r"std::shared_ptr\s*<\s*const\s+Plan\s*>\s+plan_\s*;", body), (
        "DecayInfo 应只通过 `std::shared_ptr<const Plan> plan_;` 持有不可变模型"
    )
    assert not re.search(r"\bstruct\s+Plan\s*\{", body), (
        "Plan 的完整定义不得出现在公共头中（应只在 .cu 内实现）"
    )
    # 模型层不得包含数据读取/设备字段（静态模型与数据/设备解耦）。
    for forbidden in ("readMomentaFromDat", "Vp4_all", "d_all_amplitudes"):
        assert forbidden not in body, f"DecayInfo 公共头不应含数据/设备成员 {forbidden}"

    info_cu = _strip_comments((SRC / "config" / "Info.cu").read_text(encoding="utf-8"))
    assert re.search(r"\bstruct\s+DecayInfo::Plan\s*\{", info_cu), (
        "DecayInfo::Plan 的完整定义应位于 src/config/Info.cu"
    )

    # 内部实现名 ModelPlan 不得出现在 DecayInfo 公共类型/入口（只能是内部别名）。
    assert not re.search(r"\b(class|struct)\s+ModelPlan\b", body), (
        "不得在公共头新增独立公共类型 ModelPlan"
    )


def test_public_model_api_surface():
    """公共静态模型只有小写 `decayinfo`；计划/绑定类型仅在 `_internal`，内部 Plan/ModelPlan 不导出。"""
    assert hasattr(ctpwa, "decayinfo")
    assert not hasattr(ctpwa, "DecayInfo"), "CamelCase 旧名不应是公共 API"
    Spec = getattr(ctpwa._internal, "ParameterizationSpec", None)
    assert Spec is not None, "ctpwa._internal.ParameterizationSpec 未暴露"
    assert Spec.FREEPARAMS != Spec.VSPACE
    for cls_name in ("ParameterPlan", "CouplingMap", "ThetaBindings", "ThetaSlot", "Profile"):
        assert hasattr(ctpwa._internal, cls_name), f"ctpwa._internal.{cls_name} 未暴露（内部合同）"
        assert not hasattr(ctpwa, cls_name), f"{cls_name} 不应是顶层公共 API"
    assert not hasattr(ctpwa._internal, "ModelPlan"), "内部实现名 ModelPlan 不得成为公共类型"
    assert not hasattr(ctpwa._internal, "Plan"), "内部 PImpl 类型 Plan 不得成为公共类型"

    info = ctpwa.decayinfo(str(CONFIGS_DIR / "simple.yml"))
    assert info.isValid(), info.errors()
    for attr in ("errors", "isValid", "profile", "parameterPlan",
                 "paramNames", "resonanceParamNames", "nFreeParams"):
        assert callable(getattr(info, attr, None)), f"decayinfo 缺少 API {attr}"

    for mode in (0, 1):
        plan = info.parameterPlan(mode)
        assert isinstance(plan, ctpwa._internal.ParameterPlan)
        assert isinstance(plan.coupling, ctpwa._internal.CouplingMap)
        assert isinstance(plan.theta, ctpwa._internal.ThetaBindings)
        assert isinstance(plan.profile, ctpwa._internal.Profile)
        for slot in plan.theta.slots:
            assert isinstance(slot, ctpwa._internal.ThetaSlot)


def test_analysis_get_decay_info_exposes_same_static_model():
    """analysis 新增 getDecayInfo()：返回共享不可变模型的 DecayInfo，计划与 analysis 一致。"""
    cfg = str(CONFIGS_DIR / "simple.yml")
    standalone = ctpwa.decayinfo(cfg)
    ana = ctpwa.analysis(cfg, 0)
    try:
        gi = ana.getDecayInfo()
        assert isinstance(gi, ctpwa.decayinfo), "getDecayInfo() 应返回 DecayInfo"
        assert gi.isValid(), f"analysis 的 DecayInfo 应有效: {gi.errors()}"
        # 共享同一静态模型：与独立构造的 DecayInfo 逐项一致。
        assert gi.exactchains() == standalone.exactchains()
        assert gi.amplitudeNames() == standalone.amplitudeNames()
        assert gi.paramNames() == standalone.paramNames()
        assert gi.resonanceParamNames() == standalone.resonanceParamNames()
        for mode in (0, 1):
            assert (gi.parameterPlan(mode).paramNames()
                    == standalone.parameterPlan(mode).paramNames())
            assert gi.parameterPlan(mode).profile.nAmplitudes == standalone.profile().nAmplitudes
        # analysis 的参数向量/名字来自该静态模型计划。
        assert list(ana.getParamNames()) == gi.parameterPlan(0).paramNames()
        assert ana.getNVector() == gi.parameterPlan(0).nVector()
        assert ana.getNFreeTheta() == gi.parameterPlan(0).nTheta()
    finally:
        ana.release()
