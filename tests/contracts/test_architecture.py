"""静态/架构合同：include 图、输出/状态/运行时边界、PImpl 与 Phase 2B/2C 删除契约。

三层之外（contracts）：只读源码/头文件/绑定源码，外加少量便宜的 `import ctpwa`
（公共命名空间/绑定 docstring 检查）。不构造 analysis、不读数据、不碰 GPU。

覆盖（ARCHITECTURE_REFACTOR_PLAN.md §4 INV-01/08/09、§5 Phase 1 P1.2/P1.5、
Phase 2B / G2B、Phase 2C 删除与复审加固）：
  1. 反向 include 清理：`ResultBuilder`/`PhspGramBuild` 不得（直接或传递）include
     `Analysis.h`；support 头独立且持有迁出的 helper；模型/计划层不依赖上层。
  2. `DecayInfo` 公共头只暴露 opaque `Plan` + `shared_ptr<const Plan>`。
  3. 公共命名空间/pybind 绑定不导出 state/snapshot/result 类型或内部 viewer。
  4. 输出边界：`output/` 不依赖 state/analysis；Writer 只消费 host `FitResult`；
     `AnalysisWrite` 把写出委托给 output 层。
  5. `FitSnapshot` 调用作用域、非 owning、不可 copy/move；不长期存储。
  6. `Analysis.h` 单一 runtime + state 所有权；app 层不重展开模型；无长期 snapshot/result。
  7. `AnalysisState`/`EventData` 所有权与只读接口；include 方向；Phase 2C 删除。
  8. `writeInterfResult` deprecated 标记（C++ 注释 + Python docstring）；C++ 状态合同测试存在；
     Phase 2C 复审加固边界（19 regions / batch_api_cache / getAmps 收口 / RAII）。

include/code 扫描统一走 `support.static_audit`；C++ class/struct 成员解析器留在本文件
（仅此处需要，未放进 support）。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import ctpwa
from support.paths import INCLUDE_DIR, REPO_ROOT, SRC_DIR, TESTS_DIR
from support.static_audit import (
    includes,
    is_analysis_header,
    is_root_include,
    norm_include,
    read_repo,
    read_text,
    rel_repo_path,
    strip_comments,
    strip_comments_and_strings,
    transitive_reaches,
)

# State / result types that must not leak into the public Python namespace or output layer.
STATE_RESULT_TYPES = [
    "AnalysisState",
    "FitSnapshot",
    "EventData",
    "FitResult",
    "FitAmplitudeOps",
    "AmplitudeCache",
    "GramCache",
    "EventDataBuilder",
    "StateEpoch",
]

STATE_HEADER_NAMES = {"EventData.h", "AnalysisState.h", "FitSnapshot.h", "Analysis.h"}


# ---------------------------------------------------------------------------
# Source scanning helpers (comments/strings masked via support.static_audit)
# ---------------------------------------------------------------------------
def _code(path: Path) -> str:
    """Comment-free, string-masked code of a source file (for token/declaration scans)."""
    return strip_comments_and_strings(read_text(path))


def _norm_inc_all(incs: list[str]) -> list[str]:
    return [norm_include(i) for i in incs]


# ---------------------------------------------------------------------------
# Minimal C++ class/struct body parser (brace/access aware, comments/strings masked)
# ---------------------------------------------------------------------------
_ACCESS_RE = re.compile(r"(?:^|\n)\s*(public|private|protected)\s*:\s*")


def _extract_body(code: str, decl_regex: str) -> str:
    m = re.search(decl_regex, code)
    assert m, f"declaration not found: {decl_regex}"
    brace = code.find("{", m.end())
    assert brace >= 0, f"opening brace not found after: {decl_regex}"
    depth = 0
    for j in range(brace, len(code)):
        if code[j] == "{":
            depth += 1
        elif code[j] == "}":
            depth -= 1
            if depth == 0:
                return code[brace + 1 : j]
    raise AssertionError(f"unbalanced braces after {decl_regex}")


def _apply_access(text: str, access: str):
    pos = 0
    parts: list[str] = []
    for m in _ACCESS_RE.finditer(text):
        parts.append(text[pos : m.start()])
        access = m.group(1)
        pos = m.end()
    parts.append(text[pos:])
    return "".join(parts), access


def _parse_items(body: str, default_access: str = "private"):
    """Split a class/struct body into top-level declarations/definitions.

    Returns dicts: {access, header, body}.  ``body`` is None for ;-terminated
    declarations and the inner text for brace-delimited definitions/nested types.
    """
    items: list[dict] = []
    access = default_access
    buf: list[str] = []
    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if c == "{":
            header, access = _apply_access("".join(buf), access)
            buf = []
            header = header.strip()
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                j += 1
            inner = body[i + 1 : j - 1]
            if header or inner.strip():
                items.append({"access": access, "header": header, "body": inner})
            i = j
            continue
        if c == ";":
            header, access = _apply_access("".join(buf), access)
            buf = []
            header = header.strip()
            if header:
                items.append({"access": access, "header": header, "body": None})
            i += 1
            continue
        buf.append(c)
        i += 1
    header, access = _apply_access("".join(buf), access)
    header = header.strip()
    if header:
        items.append({"access": access, "header": header, "body": None})
    return items


_TYPE_DECL_RE = re.compile(
    r"^(?:class|struct|enum|union|using|typedef|friend|static_assert|template|namespace|return)\b"
)


def _data_members(items, access: str | None = None) -> list[str]:
    """Top-level data-member declarations (not nested types / methods)."""
    out: list[str] = []
    for it in items:
        if access is not None and it["access"] != access:
            continue
        if it["body"] is not None:
            continue
        h = it["header"].strip()
        if not h or _TYPE_DECL_RE.match(h):
            continue
        # Operator overloads (e.g. ``EventData& operator=(EventData&&) noexcept``)
        # contain ``=`` in the name and are methods, not data members.
        if re.search(r"\boperator\b", h):
            continue
        before_eq = h.split("=", 1)[0]
        if "(" in before_eq:
            continue
        out.append(h)
    return out


def _method_headers(items, access: str | None = None) -> list[tuple[str, str, str, bool]]:
    """(method_name, header, access, has_body) for method declarations/definitions."""
    out: list[tuple[str, str, str, bool]] = []
    for it in items:
        if access is not None and it["access"] != access:
            continue
        h = it["header"].strip()
        if not h:
            continue
        if it["body"] is not None or "(" in h.split("=", 1)[0]:
            m = re.search(r"([~\w]+)\s*\(", h)
            out.append((m.group(1) if m else "", h, it["access"], it["body"] is not None))
    return out


def _class_items(path: Path, decl_regex: str, default_access: str = "private"):
    code = _code(path)
    return _parse_items(_extract_body(code, decl_regex), default_access=default_access)


def _app_files(include_main: bool = True) -> list[Path]:
    files = [
        p
        for p in list((INCLUDE_DIR / "app").rglob("*")) + list((SRC_DIR / "app").rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".cu", ".cpp")
    ]
    if not include_main:
        files = [p for p in files if p.name != "main.cu"]
    return sorted(files)


def _output_files() -> list[Path]:
    return sorted(
        p
        for p in list((INCLUDE_DIR / "output").rglob("*")) + list((SRC_DIR / "output").rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp")
    )


def _fit_files() -> list[Path]:
    return sorted(
        p
        for p in list((INCLUDE_DIR / "fit").rglob("*")) + list((SRC_DIR / "fit").rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp")
    )


# ===========================================================================
# 1) P1.5 / INV-09：反向 include 清理
# ===========================================================================

def test_result_builder_does_not_include_analysis_header():
    rel = "src/app/ResultBuilder.cu"
    incs = includes(REPO_ROOT / rel)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad = [i for i in incs if is_analysis_header(i)]
    assert not bad, f"{rel} 仍反向 include Analysis.h: {bad}"
    assert any(norm_include(i).endswith("AppSupport.h") for i in incs), (
        f"{rel} 应直接 include 独立 support 头 AppSupport.h，实际: {incs}"
    )
    chain = transitive_reaches(rel, "include/app/Analysis.h")
    assert chain is None, (
        f"{rel} 经本地头文件传递依赖到 Analysis.h: {' -> '.join(chain or [])}"
    )


def test_phsp_gram_build_does_not_include_analysis_header():
    rel = "src/fit/PhspGramBuild.cu"
    incs = includes(REPO_ROOT / rel)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad = [i for i in incs if is_analysis_header(i)]
    assert not bad, f"{rel} 仍反向 include Analysis.h: {bad}"
    assert any(norm_include(i).endswith("PhspStreaming.h") for i in incs), (
        f"{rel} 应直接 include 独立 support 头 PhspStreaming.h，实际: {incs}"
    )
    chain = transitive_reaches(rel, "include/app/Analysis.h")
    assert chain is None, (
        f"{rel} 经本地头文件传递依赖到 Analysis.h: {' -> '.join(chain or [])}"
    )


def test_support_headers_are_independent_and_hold_moved_helpers():
    """P1.5：helper 迁到独立 support 头；它们不得反向依赖 Analysis.h。"""
    app_support = INCLUDE_DIR / "app" / "AppSupport.h"
    phsp_streaming = INCLUDE_DIR / "fit" / "PhspStreaming.h"
    analysis_h = INCLUDE_DIR / "app" / "Analysis.h"
    assert app_support.exists(), "缺少 include/app/AppSupport.h（P1.5）"
    assert phsp_streaming.exists(), "缺少 include/fit/PhspStreaming.h（P1.5）"
    assert analysis_h.exists(), "缺少 include/app/Analysis.h"

    for hdr in (app_support, phsp_streaming):
        incs = includes(hdr)
        bad = [i for i in incs if is_analysis_header(i)]
        assert not bad, f"{rel_repo_path(hdr)} 不得依赖 Analysis.h: {bad}"

    app_body = strip_comments(read_text(app_support))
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

    phsp_body = strip_comments(read_text(phsp_streaming))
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
    analysis_incs = [norm_include(i) for i in includes(analysis_h)]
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
    path = REPO_ROOT / rel
    assert path.exists(), f"缺少 {rel}"
    incs = includes(path)
    assert incs, f"{rel} 没有任何 include，扫描失败"
    bad = [
        i for i in incs
        if is_analysis_header(i)
        or norm_include(i).startswith("app/")
        or norm_include(i).startswith("analysis/")
    ]
    assert not bad, f"{rel} 不应依赖上层 analysis/app: {bad}"
    chain = transitive_reaches(rel, "include/app/Analysis.h")
    assert chain is None, (
        f"{rel} 经本地头文件传递依赖到 Analysis.h: {' -> '.join(chain or [])}"
    )


# ---------------------------------------------------------------------------
# 3) DecayInfo PImpl / 唯一公共静态模型
# ---------------------------------------------------------------------------

def test_decay_info_public_header_uses_opaque_immutable_pimpl():
    """P1.2 / INV-01：公共头只暴露 opaque Plan + shared_ptr<const Plan>。"""
    hdr_path = INCLUDE_DIR / "config" / "Info.cuh"
    body = strip_comments(read_text(hdr_path))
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

    info_cu = strip_comments(read_text(SRC_DIR / "config" / "Info.cu"))
    assert re.search(r"\bstruct\s+DecayInfo::Plan\s*\{", info_cu), (
        "DecayInfo::Plan 的完整定义应位于 src/config/Info.cu"
    )

    # 内部实现名 ModelPlan 不得出现在 DecayInfo 公共类型/入口（只能是内部别名）。
    assert not re.search(r"\b(class|struct)\s+ModelPlan\b", body), (
        "不得在公共头新增独立公共类型 ModelPlan"
    )


# ===========================================================================
# 4) Public namespace / pybind: no state, snapshot or result types
# ===========================================================================
def test_pybind_does_not_expose_state_snapshot_or_result_types():
    """`src/app/main.cu` 绑定不 include state/result 头，也不绑定这些类型或内部 viewer。"""
    main_cu = SRC_DIR / "app" / "main.cu"
    assert main_cu.exists(), "missing src/app/main.cu"
    incs = includes(main_cu)
    # Analysis.h is the public class header main.cu must include; the internal
    # state/snapshot/result headers must not be pulled into the binding TU directly.
    bind_forbidden = {
        "EventData.h",
        "AnalysisState.h",
        "FitSnapshot.h",
        "FitResult.h",
        "FitAmplitudeOps.h",
    }
    bad_incs = [i for i in incs if Path(norm_include(i)).name in bind_forbidden]
    assert not bad_incs, f"main.cu must not include state/FitSnapshot/result headers: {bad_incs}"

    code = _code(main_cu)
    for name in STATE_RESULT_TYPES:
        assert not re.search(rf"\b{name}\b", code), (
            f"main.cu references internal state/result type {name} in pybind code"
        )

    raw_nc = strip_comments(read_text(main_cu))
    bound = re.findall(r'\.def\s*\(\s*"([^"]+)"', raw_nc)
    assert bound, "failed to parse .def names from main.cu"
    for bad in ("snapshot", "analysisstate", "fitresult", "fitamplitudeops", "eventdata"):
        hits = sorted(b for b in bound if bad in b.lower())
        assert not hits, f"main.cu binds state/snapshot/result-named method(s): {hits}"
    for forbidden in ("getEventData", "getAnalysisState", "getRuntime"):
        assert forbidden not in bound, (
            f"main.cu must not bind internal viewer {forbidden} into the public API"
        )


# ===========================================================================
# 5) Output boundary: no state headers / state types; Writer consumes host FitResult
# ===========================================================================
def test_output_layer_does_not_include_state_or_analysis_headers():
    targets = [
        "include/app/EventData.h",
        "include/app/AnalysisState.h",
        "include/app/FitSnapshot.h",
        "include/app/Analysis.h",
    ]
    out_files = _output_files()
    assert out_files, "no output source files found"

    for p in out_files:
        rel = rel_repo_path(p)
        incs = includes(p)
        bad = sorted(i for i in incs if Path(norm_include(i)).name in STATE_HEADER_NAMES)
        assert not bad, f"{rel} directly includes state/analysis header(s): {bad}"
        for target in targets:
            chain = transitive_reaches(rel, target)
            assert chain is None, (
                f"{rel} transitively includes {target}: {' -> '.join(chain or [])}"
            )

    # Same purity rule as scripts/check_output_purity.sh, plus state type names.
    for p in out_files:
        code = _code(p)
        assert not re.search(r"\banalysis\b", code), (
            f"{rel_repo_path(p)} references analysis in code (output/ must only consume FitResult)"
        )
        for name in ("FitSnapshot", "AnalysisState", "EventData", "FitAmplitudeOps"):
            assert not re.search(rf"\b{name}\b", code), (
                f"{rel_repo_path(p)} references state type {name} in code"
            )


def test_fit_result_is_host_only():
    path = INCLUDE_DIR / "output" / "FitResult.h"
    assert path.exists(), "missing include/output/FitResult.h"
    incs = includes(path)
    forbidden_inc = re.compile(
        r"torch|cuda|DevBuffer|MultiGpu|DeviceGuard|Analysis|EventData|FitSnapshot|app/|runtime/",
        re.I,
    )
    bad = [i for i in incs if forbidden_inc.search(i)]
    assert not bad, f"FitResult.h must be host-only; forbidden includes: {bad}"

    code = _code(path)
    for token in (
        "Analysis",
        "AnalysisState",
        "FitSnapshot",
        "EventData",
        "FitAmplitudeOps",
        "torch",
        "cuda",
        "DevBuffer",
        "MultiGpuStorage",
        "d_all_amplitudes",
        "d_phsp_matrix",
        "ctComplex",
        "std::function",
    ):
        assert not re.search(rf"\b{re.escape(token)}\b", code), (
            f"FitResult.h must stay host-only; found {token} in code"
        )

    items = _parse_items(_extract_body(code, r"\bstruct\s+FitResult\b"), default_access="public")
    members = _data_members(items)
    assert members, "FitResult has no data members"
    joined = " ".join(members)
    for field in (
        "n_partials",
        "n_phsp",
        "total",
        "partials",
        "phsp_integral",
        "data_integral",
        "norm_factor",
        "plots",
        "legends",
        "parameters",
        "interference_rec",
        "interference_gen",
        "have_rec",
        "have_truth",
        "error_matrices",
        "integrals",
        "interf_weights",
    ):
        assert re.search(rf"\b{field}\b", joined), f"FitResult missing host field {field}"
    for m in members:
        assert "*" not in m, f"FitResult member is a raw pointer (not host-container only): {m}"
        assert not re.search(r"\bdevice\b|\bcuda\b|\btorch\b", m, re.I), (
            f"FitResult member carries device/torch type: {m}"
        )

    # P2B.4: FitResult is the complete host carrier (params/matrices/errors/
    # integrals/interf pairs) — all nested structs must stay host-container only.
    nested = {
        "FitParameters": ("values", "names", "n_vector", "n_theta"),
        "FitInterferenceMatrix": ("n_partials", "diag", "off", "N", "W"),
        "FitMatrixBlock": ("name", "n", "values"),
        "FitIntegrals": ("N_rec", "W_rec", "N_gen", "W_gen", "n_partials", "present"),
        "FitInterfWeights": ("partial_names", "pair_names", "weights"),
    }
    for sname, fields in nested.items():
        assert re.search(rf"\bstruct\s+{sname}\b", code), (
            f"FitResult.h missing nested host struct {sname}"
        )
        inner = _extract_body(code, rf"\bstruct\s+{sname}\b")
        imembers = _data_members(_parse_items(inner, default_access="public"))
        assert imembers, f"FitResult::{sname} has no data members"
        ijoined = " ".join(imembers)
        for field in fields:
            assert re.search(rf"\b{field}\b", ijoined), (
                f"FitResult::{sname} missing host field {field}"
            )
        for m in imembers:
            assert "*" not in m, f"FitResult::{sname} member is a raw pointer: {m}"
            assert not re.search(r"\bdevice\b|\bcuda\b|\btorch\b", m, re.I), (
                f"FitResult::{sname} member carries device/torch type: {m}"
            )


def test_root_result_writer_consumes_only_host_fit_result():
    """rootio redesign：Writer 只消费 host FitResult，经 rootio facade 写出，不碰 ROOT。

    - 仍禁止 state/torch/CUDA/analysis 等非 host 依赖；
    - 禁止 ROOT include / ROOT 类型 / ``TFile`` / ``file()``：ROOT I/O 全部在
      rootio helper/so 侧，主程序 writer 只做 host 编码；
    - 必须经 ``<rootio/RootIO.h>`` + ``rootio::ResultWriter`` 写出（host 编码后交
      facade），并保留显式 ``close()``（幂等；AnalysisWrite 正常路径显式调）。
    """
    hdr = INCLUDE_DIR / "output" / "RootResultWriter.h"
    src = SRC_DIR / "output" / "RootResultWriter.cu"
    assert hdr.exists() and src.exists(), "missing RootResultWriter.{h,cu}"

    forbidden_inc = re.compile(
        r"torch|cuda|DevBuffer|MultiGpu|DeviceGuard|Analysis|EventData|FitSnapshot|"
        r"app/|runtime/|AmpGen|ComplexType",
        re.I,
    )
    for p in (hdr, src):
        bad = [i for i in includes(p) if forbidden_inc.search(i)]
        assert not bad, f"{rel_repo_path(p)} must be host-only / FitResult-only; forbidden includes: {bad}"

    root_types = (
        "TFile", "TTree", "TDirectory", "TBranch", "TLeaf", "TH1F", "TH2F", "TH1",
        "TH2", "TMatrixD", "TObjString", "TLorentzVector", "TROOT", "TString",
        "TRandom", "TRandom3", "TGenPhaseSpace", "TGraph", "TF1", "TObjArray",
    )
    root_type_re = re.compile(r"\b(?:" + "|".join(root_types) + r")\b")
    for p in (hdr, src):
        bad_root_inc = [i for i in includes(p) if is_root_include(i)]
        assert not bad_root_inc, (
            f"{rel_repo_path(p)} must not include ROOT headers (ROOT I/O is delegated to "
            f"the rootio facade): {bad_root_inc}"
        )

    for p in (hdr, src):
        code = _code(p)
        for token in (
            "FitSnapshot",
            "AnalysisState",
            "EventData",
            "FitAmplitudeOps",
            "AmplitudeCache",
            "GramCache",
            "torch",
            "at::",
            "cuda",
            "DevBuffer",
            "MultiGpuStorage",
            "d_all_amplitudes",
            "d_phsp_matrix",
            "\banalysis\b",
        ):
            pat = token if token.startswith("\\b") else rf"\b{re.escape(token)}"
            assert not re.search(pat, code), (
                f"{rel_repo_path(p)} must not reference {token} (Writer only consumes host FitResult)"
            )
        assert not root_type_re.search(code), (
            f"{rel_repo_path(p)} must not reference ROOT class types "
            f"({sorted(set(root_type_re.findall(code)))}); ROOT I/O belongs to rootio"
        )

    code_hdr = _code(hdr)
    # TFile 句柄不再属于 Writer；file() 访问器随 TFile 一并删除（rootio facade 持有句柄）。
    assert not re.search(r"\bfile\s*\(\s*\)", code_hdr), (
        "RootResultWriter.h must not expose file() (TFile handle belongs to the rootio facade)"
    )
    items = _parse_items(
        _extract_body(code_hdr, r"\bclass\s+RootResultWriter\b"), default_access="private"
    )
    members = _data_members(items)
    for m in members:
        assert not re.search(
            r"FitSnapshot|AnalysisState|EventData|torch|Tensor|DevBuffer|MultiGpuStorage|cuda",
            m,
        ), f"RootResultWriter holds non-host/state member: {m}"
        assert not root_type_re.search(m), (
            f"RootResultWriter holds ROOT-typed member (must be host/rootio handle): {m}"
        )

    methods = _method_headers(items)
    assert methods, "RootResultWriter has no methods"
    method_text = " ".join(h for _, h, _, _ in methods)
    for token in ("FitSnapshot", "AnalysisState", "EventData", "torch", "Tensor", "cuda", "DevBuffer"):
        assert token not in method_text, (
            f"RootResultWriter method signature references {token}; Writer must only take host FitResult"
        )
    assert not root_type_re.search(method_text), (
        "RootResultWriter method signature exposes ROOT types "
        f"({sorted(set(root_type_re.findall(method_text)))})"
    )
    # The per-event writers receive the host FitResult carrier.
    assert re.search(r"writeSavedWeight\s*\(\s*const\s+FitResult\s*&", method_text), (
        "RootResultWriter::writeSavedWeight must take FitResult const&"
    )
    assert re.search(r"writeInterfWeights\s*\(\s*const\s+FitResult\s*&", method_text), (
        "RootResultWriter::writeInterfWeights must take FitResult const&"
    )
    assert re.search(r"writeDerivedResults\s*\(\s*const\s+FitResult\s*&", method_text), (
        "RootResultWriter::writeDerivedResults must take FitResult const&"
    )
    assert re.search(
        r"writeInterfWeights\s*\(\s*const\s+FitResult\s*&\s*\w+\s*,\s*"
        r"const\s+SavedWeightInputs\s*&",
        method_text,
    ), (
        "writeInterfWeights must consume FitResult (interf_weights) + host "
        "SavedWeightInputs only (no side-channel name/weight vectors)"
    )
    interf_sigs = [h for _, h, _, _ in methods if re.search(r"\bwriteInterfWeights\b", h)]
    assert interf_sigs and "std::vector" not in interf_sigs[0], (
        "writeInterfWeights must not accept side-channel std::vector arguments"
    )
    assert any(re.search(r"\bclose\s*\(\s*\)", h) for _, h, _, _ in methods), (
        "RootResultWriter must declare explicit close() (idempotent; AnalysisWrite calls it "
        "before completion logging / refreshMemoryLedger)"
    )

    # Writer implementation must actually consume the new FitResult fields, and delegate
    # every write operation to the rootio facade (host encoding in writer, ROOT I/O in rootio).
    src_code = _code(src)
    src_incs = [norm_include(i) for i in includes(src)]
    assert any(i.endswith("RootIO.h") for i in src_incs), (
        "RootResultWriter.cu must include the rootio facade header (<rootio/RootIO.h>); "
        f"includes={src_incs}"
    )
    assert re.search(r"\b(?:ctpwa::)?rootio::ResultWriter\b", src_code), (
        "RootResultWriter.cu must write through rootio::ResultWriter (facade)"
    )
    for token in (
        "writeDerivedResults",
        "result.have_rec",
        "result.have_truth",
        "result.interference_rec",
        "result.interference_gen",
        "result.error_matrices",
        "result.integrals",
        "result.interf_weights",
    ):
        assert token in src_code, (
            f"RootResultWriter.cu does not consume FitResult carrier token {token!r}"
        )
    for facade_method in (
        "write_legends",
        "write_saved_weight",
        "write_axis_labels",
        "write_hist1",
        "write_hist2",
        "write_matrix",
        "write_integrals",
        "close",
    ):
        assert facade_method in src_code, (
            f"RootResultWriter.cu must delegate {facade_method!r} to rootio::ResultWriter"
        )


def test_analysis_write_delegates_writing_to_output_layer():
    path = SRC_DIR / "app" / "AnalysisWrite.cu"
    assert path.exists(), "missing src/app/AnalysisWrite.cu"
    incs = _norm_inc_all(includes(path))
    assert any(i.endswith("FitResult.h") for i in incs), (
        "AnalysisWrite.cu should build a host FitResult (include <FitResult.h>)"
    )
    assert any(i.endswith("RootResultWriter.h") for i in incs), (
        "AnalysisWrite.cu should delegate writing to RootResultWriter"
    )
    assert not [i for i in incs if is_root_include(i)], (
        "AnalysisWrite.cu must not include ROOT headers directly; all ROOT I/O goes through "
        "RootResultWriter -> rootio facade"
    )

    code = _code(path)
    assert re.search(r"\bFitResult\b", code), "AnalysisWrite.cu does not use the FitResult carrier"
    assert re.search(r"RootResultWriter\s+\w+\s*\(", code), (
        "AnalysisWrite.cu does not construct RootResultWriter"
    )
    # ROOT object/tree creation belongs to the output layer, not app/.
    for token in (
        "TTree", "TFile", "TDirectory", "TH1F", "TH2F", "TMatrixD", "TObjString",
        "TLorentzVector", "TROOT", "TString",
    ):
        assert not re.search(rf"\b{token}\b", code), (
            f"AnalysisWrite.cu directly uses ROOT class {token}; writing must be delegated to output/"
        )
    assert not re.search(r"\bnew\s+(?:TTree|TFile|TH1F|TH2F|TMatrixD)\b", code)

    # rootio redesign：正常写出路径必须显式 close()（幂等，可抛写盘错误）——析构只做异常兜底；
    # 顺序（close 在完成日志/refreshMemoryLedger 之前）由 test_write_state_static.py 锁定。
    for sig in (
        r"\bvoid\s+analysis::writeResult\s*\(",
        r"\bvoid\s+analysis::writeInterfResult\s*\(",
    ):
        body = _extract_body(code, sig)
        assert re.search(r"\.\s*close\s*\(\s*\)", body), (
            f"AnalysisWrite {sig}: normal write path must explicitly call writer.close() "
            "(before completion log / refreshMemoryLedger); destructor is fallback only"
        )

    # P2B.4: derived results are carried by FitResult; AnalysisWrite must not
    # bypass it with mi.P_diag / err_tensors calls into the writer.
    for direct in ("writeInterferenceMatrix", "writeMatrix", "writeIntegrals"):
        assert not re.search(rf"\b{direct}\s*\(", code), (
            f"AnalysisWrite.cu still calls RootResultWriter::{direct} directly; "
            "derived results must go through FitResult + writeDerivedResults"
        )
    assert re.search(r"writeDerivedResults\s*\(\s*fit_result\s*\)", code), (
        "writeResult must delegate derived results via "
        "root_writer.writeDerivedResults(fit_result)"
    )
    assert re.search(r"writeInterfWeights\s*\(\s*fit_result\s*,\s*sw\s*\)", code), (
        "writeInterfResult must pass its FitResult (carrying interf_weights) to "
        "RootResultWriter::writeInterfWeights(fit_result, sw)"
    )
    assert not re.search(
        r"\b(?:root_writer|writer)\s*\.\s*\w+\s*\([^;]*\b(?:err_tensors|mi\.)", code, re.S
    ), "AnalysisWrite.cu passes side-channel mi/err_tensors into RootResultWriter"


# ===========================================================================
# 6) FitSnapshot contract: call-scoped, non-owning, non-copyable
# ===========================================================================
def test_fit_snapshot_is_call_scoped_non_owning_and_non_copyable():
    path = INCLUDE_DIR / "app" / "FitSnapshot.h"
    assert path.exists(), "missing include/app/FitSnapshot.h"
    incs = _norm_inc_all(includes(path))
    for bad in ("Analysis.h", "EventData.h", "AnalysisState.h", "AmpGen.cuh"):
        assert not any(i.endswith(bad) for i in incs), (
            f"FitSnapshot.h should use forward declarations, not include {bad}"
        )
    assert not any("pybind" in i for i in incs), "FitSnapshot.h must not depend on pybind11"

    code = _code(path)
    for pat, desc in (
        (r"FitSnapshot\s*\(\s*const\s+FitSnapshot\s*&\s*\)\s*=\s*delete", "copy constructor"),
        (r"FitSnapshot\s*\(\s*FitSnapshot\s*&&\s*\)\s*=\s*delete", "move constructor"),
        (
            r"operator\s*=\s*\(\s*const\s+FitSnapshot\s*&\s*\)\s*=\s*delete",
            "copy assignment",
        ),
        (r"operator\s*=\s*\(\s*FitSnapshot\s*&&\s*\)\s*=\s*delete", "move assignment"),
    ):
        assert re.search(pat, code), f"FitSnapshot must delete its {desc} (call-scoped only)"

    items = _parse_items(
        _extract_body(code, r"\bclass\s+FitSnapshot\b"), default_access="private"
    )
    assert re.search(r"\bfriend\s+class\s+AnalysisState\s*;", code), (
        "FitSnapshot constructor must be private with friend class AnalysisState"
    )
    ctors = [
        it
        for it in items
        if "FitSnapshot" in it["header"]
        and re.search(r"FitSnapshot\s*\(\s*const\s+AnalysisState\s*&", it["header"])
    ]
    assert ctors, "FitSnapshot(const AnalysisState&, const EventData&) constructor not found"
    for it in ctors:
        assert it["access"] == "private", (
            "FitSnapshot(state, events) constructor must be private (only AnalysisState creates it)"
        )

    members = _data_members(items)
    assert members, "FitSnapshot has no data members"
    assert any("weak_ptr" in m for m in members), (
        "FitSnapshot should hold a weak token (state destruction -> error, not UAF)"
    )
    # Version/epoch-check contract: snapshot stores theta/amp/gram versions + epoch
    # and checks them on every accessor.
    for sym in ("theta_version_", "amp_version_", "gram_version_", "epoch_"):
        assert any(sym in m for m in members), (
            f"FitSnapshot must record {sym} for version/epoch checks"
        )
    for method in (
        "thetaVersion",
        "amplitudeVersion",
        "gramVersion",
        "epoch",
        "valid",
        "requireEpoch",
    ):
        assert re.search(rf"\b{method}\s*\(", code), (
            f"FitSnapshot missing version/epoch API {method}()"
        )
    for m in members:
        assert not re.search(r"\bshared_ptr\b", m), f"FitSnapshot must be non-owning (shared_ptr): {m}"
        assert not re.search(r"std::vector|std::map|std::function", m), (
            f"FitSnapshot must not copy large caches or capture callbacks: {m}"
        )
        # Non-owning pointers to state/events are fine; owning them by value is not.
        assert not re.search(r"(?:const\s+)?(?:EventData|AnalysisState|AmplitudeCache|GramCache)\s+\w+\s*$", m), (
            f"FitSnapshot owns state/data by value: {m}"
        )
        assert "torch::Tensor" not in m, f"FitSnapshot must not own a theta tensor copy: {m}"

    # The implementation must actually enforce token/epoch/version checks and
    # throw std::logic_error on stale snapshots.
    impl = _code(SRC_DIR / "app" / "AnalysisState.cu")
    for token in (
        "FitSnapshot::requireEpoch",
        "token_.expired()",
        "epoch != epoch_",
        "theta_version",
        "amp_version",
        "gram_version",
        "std::logic_error",
    ):
        assert token in impl, (
            f"src/app/AnalysisState.cu FitSnapshot implementation missing {token!r} "
            "(version/epoch check contract)"
        )

    # No long-lived FitSnapshot storage anywhere in the app layer (static/container/function).
    for p in _app_files(include_main=True):
        if p.name == "FitSnapshot.h":
            continue
        c = _code(p)
        for pat, desc in (
            (r"(?:vector|array|optional|unique_ptr|shared_ptr|deque|list)\s*<\s*(?:ctpwa::)?FitSnapshot", "FitSnapshot container"),
            (r"\bstatic\s+(?:ctpwa::)?FitSnapshot\b", "static FitSnapshot"),
            (r"\bthread_local\s+(?:ctpwa::)?FitSnapshot\b", "thread_local FitSnapshot"),
            (r"std::function\s*<[^;>]*FitSnapshot", "std::function capturing FitSnapshot"),
        ):
            assert not re.search(pat, c), f"{rel_repo_path(p)} stores {desc} (FitSnapshot is call-scoped only)"


# ===========================================================================
# 7) Analysis.h: single runtime + state ownership; no model re-expansion
# ===========================================================================
def test_analysis_h_single_runtime_and_state_ownership():
    path = INCLUDE_DIR / "app" / "Analysis.h"
    assert path.exists(), "missing include/app/Analysis.h"
    items = _class_items(path, r"\bclass\s+analysis\b", default_access="private")
    members = _data_members(items)
    assert members, "failed to parse analysis data members"

    rt_members = [m for m in members if re.search(r"\bAmplitudeRuntime\b", m)]
    assert len(rt_members) == 1, (
        f"analysis must own exactly one AmplitudeRuntime; found {rt_members}"
    )
    rt_decl = rt_members[0]
    assert re.search(r"unique_ptr\s*<[^>]*AmplitudeRuntime", rt_decl), (
        f"analysis runtime must be owned via std::unique_ptr; got: {rt_decl}"
    )
    assert "shared_ptr" not in rt_decl, f"runtime must not be shared: {rt_decl}"

    ev_members = [m for m in members if re.search(r"\bEventData\b", m)]
    st_members = [m for m in members if re.search(r"\bAnalysisState\b", m)]
    assert len(ev_members) == 1, f"analysis must hold exactly one EventData; found {ev_members}"
    assert len(st_members) == 1, f"analysis must hold exactly one AnalysisState; found {st_members}"

    # No long-lived snapshot/result objects, evaluators or model handles.
    bad_members = [
        m
        for m in members
        if re.search(r"\b(?:FitSnapshot|FitResult|AmpEvaluator|AmpCasDecay|Amp2BD|AmpCalc)\b", m)
        or "amp_calc_" in m
    ]
    assert not bad_members, (
        f"analysis holds forbidden long-lived member(s): {bad_members}"
    )

    code = _code(path)
    for token in (
        "AmpCasDecay",
        "Amp2BD",
        "amp_calc_",
        "calculateAmplitudes",
        "makeEvaluator",
        "makeRuntime",
        "AmpEvaluator",
        r"shared_ptr\s*<[^>]*AmplitudeRuntime",
    ):
        pat = token if token.startswith("shared_ptr") else rf"\b{re.escape(token)}\b"
        assert not re.search(pat, code), (
            f"Analysis.h still references forbidden model/runtime token {token!r}"
        )

    # The state headers/snapshot are wired in (analysis must use EventData/AnalysisState).
    assert re.search(r"std::unique_ptr\s*<\s*ctpwa::AmplitudeRuntime\s*>", code), (
        "Analysis.h should declare the runtime as std::unique_ptr<ctpwa::AmplitudeRuntime>"
    )


def test_app_layer_has_no_model_reexpansion_or_extra_runtime():
    files = _app_files(include_main=False)  # main.cu binds the public 2A API (makeRuntime etc.)
    assert files, "no app source files found"
    all_code = "\n".join(_code(p) for p in files)

    # P2B.1: model expansion only in the runtime/AmpGen layer, never in app/.
    for token in (
        "AmpCasDecay",
        "Amp2BD",
        "amp_calc_",
        "calculateAmplitudes",
        "reComputeAmps",
        "computeSLAmps",
        r"\.getAmps\s*\(",
        r"\.addBlock\s*\(",
        r"make_shared\s*<\s*AmpCasDecay",
    ):
        pat = token if token.startswith("\\") or "\\" in token else rf"\b{re.escape(token)}\b"
        hits = []
        for p in files:
            m = re.search(pat, _code(p))
            if m:
                hits.append(rel_repo_path(p))
        assert not hits, f"app layer still contains model-expansion token {token!r}: {hits}"

    # Exactly one fit-runtime factory call and one owning runtime member in app/.
    owners = re.findall(r"unique_ptr\s*<[^>]*AmplitudeRuntime\s*>", all_code)
    assert len(owners) == 1, f"expected exactly one unique_ptr<AmplitudeRuntime> in app/, got {len(owners)}"
    factories = re.findall(r"\bmakeFitRuntime\s*\(", all_code)
    assert len(factories) == 1, (
        f"analysis must create its fit runtime exactly once via makeFitRuntime; got {len(factories)}"
    )
    assert re.search(r"\bRuntimeBuilder\b", all_code), (
        "analysis should construct its fit runtime through RuntimeBuilder"
    )
    assert not re.search(
        r"make_(?:unique|shared)\s*<\s*(?:ctpwa::)?AmplitudeRuntime", all_code
    ), "app layer must not construct AmplitudeRuntime directly (only RuntimeBuilder::makeFitRuntime)"
    for token in ("makeEvaluator", "AmpEvaluator", r"\bmakeRuntime\b"):
        pat = token if "\\" in token else rf"\b{re.escape(token)}\b"
        hits = [rel_repo_path(p) for p in files if re.search(pat, _code(p))]
        assert not hits, f"app layer must not use {token}: {hits}"
    assert not re.search(r"shared_ptr\s*<[^>]*AmplitudeRuntime", all_code), (
        "app layer must not share an AmplitudeRuntime via shared_ptr"
    )

    # main.cu (lead-owned) must not expand the model either.
    main_code = _code(SRC_DIR / "app" / "main.cu")
    for token in ("AmpCasDecay", "Amp2BD", "calculateAmplitudes"):
        assert not re.search(rf"\b{token}\b", main_code), (
            f"main.cu references model-expansion token {token}"
        )


def test_analysis_h_has_no_long_lived_snapshot_or_fit_result():
    path = INCLUDE_DIR / "app" / "Analysis.h"
    items = _class_items(path, r"\bclass\s+analysis\b", default_access="private")
    members = _data_members(items)
    for m in members:
        assert not re.search(r"\bFitSnapshot\b|\bFitResult\b", m), (
            f"analysis must not hold a long-lived FitSnapshot/FitResult member: {m}"
        )
    # Nor may the analysis class expose them through method signatures: they are
    # internal call-scope objects, not part of the public/C++ analysis API.
    for name, header, _, _ in _method_headers(items):
        assert not re.search(r"\b(?:FitSnapshot|FitResult)\b", header), (
            f"analysis method {name or header[:60]!r} exposes FitSnapshot/FitResult in its signature"
        )

    # No containers/static objects of FitResult/FitSnapshot in app/ (call-scope locals only).
    for p in _app_files(include_main=True):
        c = _code(p)
        for pat, desc in (
            (
                r"(?:vector|array|optional|unique_ptr|shared_ptr|deque|list)\s*<\s*(?:ctpwa::)?(?:FitSnapshot|FitResult)",
                "container of snapshot/result",
            ),
            (r"\bstatic\s+(?:ctpwa::)?(?:FitSnapshot|FitResult)\b", "static snapshot/result"),
            (r"\bthread_local\s+(?:ctpwa::)?(?:FitSnapshot|FitResult)\b", "thread_local snapshot/result"),
        ):
            assert not re.search(pat, c), f"{rel_repo_path(p)} stores {desc} (must be call-scoped)"


# ===========================================================================
# 8) AnalysisState / EventData ownership + include direction
# ===========================================================================
def test_analysis_state_owns_no_weights_momenta_or_data():
    hdr = INCLUDE_DIR / "app" / "AnalysisState.h"
    src = SRC_DIR / "app" / "AnalysisState.cu"
    assert hdr.exists() and src.exists(), "missing AnalysisState.{h,cu}"

    incs = _norm_inc_all(includes(hdr))
    assert not any(i.endswith("EventData.h") for i in incs), (
        "AnalysisState.h must forward-declare EventData (it does not own data)"
    )
    assert not any(i.endswith("Analysis.h") for i in incs), "AnalysisState.h must not include Analysis.h"

    code = _code(hdr)
    for token in (
        "LorentzVector",
        "Vp4_all",
        "EventLayout",
        "ConfigParser",
        "EventCounts",
        "AmplitudeLayout",
        "dataWeights",
        "phspWeights",
        "bkgWeights",
        "momenta",
        "double*",
        "double *",
    ):
        assert token not in code, f"AnalysisState.h must not carry data/weight ownership token {token!r}"

    # EventData may appear only as the read-only snapshot() argument (and forward decl).
    stripped = re.sub(r"snapshot\s*\(\s*const\s+EventData\s*&\s*\w+\s*\)\s*const", "", code)
    stripped = re.sub(r"\bclass\s+EventData\s*;", "", stripped)
    assert not re.search(r"\bEventData\b", stripped), (
        "AnalysisState.h uses EventData outside the read-only snapshot(const EventData&) contract"
    )

    items = _parse_items(
        _extract_body(code, r"\bclass\s+AnalysisState\b"), default_access="private"
    )
    members = _data_members(items)
    assert members, "failed to parse AnalysisState data members"
    for m in members:
        assert not re.search(
            r"std::vector|std::map|double\s*\*|EventData|LorentzVector|shared_ptr", m
        ), f"AnalysisState owns data/weight-like member: {m}"

    # Contract API surface (two-level sync + versions + call-scoped snapshot).
    for method in (
        "adoptCaches",
        "ensureAmplitudes",
        "ensureGram",
        "theta",
        "thetaHost",
        "amplitudes",
        "gram",
        "thetaValid",
        "amplitudesValid",
        "derivativesValid",
        "gramValid",
        "epoch",
        "thetaVersion",
        "amplitudeVersion",
        "gramVersion",
        "snapshot",
        "invalidateAll",
        "release",
    ):
        assert re.search(rf"\b{method}\s*\(", code), (
            f"AnalysisState API missing required method {method}"
        )

    # State layer must not launch kernels or allocate/copy device buffers itself
    # (device work is injected through FitAmplitudeOps); context probes for release
    # (cudaGetDevice/cudaFree) are allowed.
    scode = _code(src)
    for token in (
        "cudaMalloc",
        "cudaMemcpy",
        "cudaMemGetInfo",
        "cudaMemset",
        "CTPWA_KERNEL",
        "CTPWA_LAUNCH",
        "computeSLAmps",
        "getAmps",
        "reComputeAmps",
        "Analysis.h",
        "Config.cuh",
    ):
        assert token not in scode, (
            f"AnalysisState.cu must stay a pure state layer; found forbidden token {token!r}"
        )


def test_event_data_is_read_only_with_no_writable_setters():
    path = INCLUDE_DIR / "app" / "EventData.h"
    assert path.exists(), "missing include/app/EventData.h"
    items = _class_items(path, r"\bclass\s+EventData\b", default_access="private")
    public_members = _data_members(items, access="public")
    assert public_members == [], f"EventData must not expose public data members: {public_members}"

    code = _code(path)
    body = _extract_body(code, r"\bclass\s+EventData\b")
    assert not re.search(r"\bmutable\b", body), "EventData must not use mutable members"

    # Copy is deleted; move is allowed.  Builder (not EventData) owns the setters.
    assert re.search(r"EventData\s*\(\s*const\s+EventData\s*&\s*\)\s*=\s*delete", body), (
        "EventData must be non-copyable"
    )
    assert re.search(r"EventData\s*\(\s*EventData\s*&&\s*\)\s*noexcept", body), (
        "EventData must be movable (move-only value semantics)"
    )
    public_methods = _method_headers(items, access="public")
    assert public_methods, "failed to parse EventData public methods"
    allowed_nonconst = {"EventData", "release", ""}  # ctors/dtors/move-ops + lifecycle
    for name, header, _, _ in public_methods:
        if name in allowed_nonconst or "operator=" in header or name.startswith("~"):
            continue
        assert re.search(r"\)\s*const\b", header), (
            f"EventData public accessor must be const: {header}"
        )
        assert not re.match(r"^(?:set|add|clear|reset|assign|replace|mutate|put)", name, re.I), (
            f"EventData has a writable setter {name}: {header}"
        )

    # Every data accessor returns a const view / read-only value.
    for getter in (
        "nGpus",
        "events",
        "eventsOffsets",
        "ampOffsets",
        "layout",
        "amplitudeLayout",
        "counts",
        "momenta",
        "dataOrder",
        "particles",
        "dataFiles",
        "dataWeights",
        "phspWeights",
        "bkgWeights",
        "dataTotalWeight",
        "phspTotalWeight",
        "bkgIntegral",
        "released",
    ):
        assert re.search(rf"\b{getter}\s*\(\s*\)\s*const", code), (
            f"EventData missing const accessor {getter}()"
        )
    # Reference-returning getters must return const references (no writable views).
    for ref_getter in (
        "events",
        "eventsOffsets",
        "ampOffsets",
        "layout",
        "amplitudeLayout",
        "momenta",
        "dataOrder",
        "particles",
        "dataFiles",
        "dataWeights",
        "phspWeights",
        "bkgWeights",
    ):
        pat = re.compile(rf"const\b[^;{{}}]*\b{ref_getter}\s*\(\s*\)\s*const")
        assert pat.search(body), (
            f"EventData::{ref_getter}() must return a const reference (read-only view)"
        )

    # Setters live on EventDataBuilder only.
    builder_body = _extract_body(code, r"\bclass\s+EventDataBuilder\b")
    for setter in ("setLayout", "setMomenta", "setWeights", "build"):
        assert re.search(rf"\b{setter}\s*\(", builder_body), (
            f"EventDataBuilder missing {setter}()"
        )
        assert not re.search(rf"\b{setter}\s*\(", body), (
            f"EventData must not define writable {setter}()"
        )


def test_state_headers_do_not_include_analysis_and_fit_does_not_reverse_include_state():
    state_files = [
        INCLUDE_DIR / "app" / "EventData.h",
        INCLUDE_DIR / "app" / "AnalysisState.h",
        INCLUDE_DIR / "app" / "FitSnapshot.h",
        SRC_DIR / "app" / "EventData.cu",
        SRC_DIR / "app" / "AnalysisState.cu",
    ]
    for p in state_files:
        assert p.exists(), f"missing state file {rel_repo_path(p)}"
        rel = rel_repo_path(p)
        bad = [i for i in includes(p) if Path(norm_include(i)).name == "Analysis.h"]
        assert not bad, f"{rel} must not include Analysis.h: {bad}"
        chain = transitive_reaches(rel, "include/app/Analysis.h")
        assert chain is None, (
            f"{rel} transitively reaches Analysis.h: {' -> '.join(chain or [])}"
        )

    # include/fit (and src/fit) consume explicit ctx structs; they must not
    # reverse-include the new app state headers or Analysis.h.
    targets = {
        "include/app/EventData.h",
        "include/app/AnalysisState.h",
        "include/app/FitSnapshot.h",
        "include/app/Analysis.h",
    }
    fit_files = _fit_files()
    assert fit_files, "no fit files found"
    for p in fit_files:
        rel = rel_repo_path(p)
        incs = includes(p)
        bad = sorted(i for i in incs if Path(norm_include(i)).name in STATE_HEADER_NAMES)
        assert not bad, f"{rel} directly includes app state/analysis header(s): {bad}"
        for target in targets:
            chain = transitive_reaches(rel, target)
            assert chain is None, (
                f"{rel} transitively reaches {target}: {' -> '.join(chain or [])}"
            )


# ===========================================================================
# 9) Phase 2C deletion: no FitAllocationAdapter / MemoryLayout second layout
# ===========================================================================
def test_phase_2c_removed_fit_allocation_adapter_and_memory_layout():
    """G2C: the Phase 2B TEMPORARY adapter and the MemoryLayout second layout are gone.

    Fit/Resident sizing/allocation/chunking must be consumed from
    ``FitExecutionPlan`` (ExecutionPlanApply.h); keeping either deleted header or
    a stale include would silently reintroduce a second source of truth.
    """
    # 1) No header/source artifacts named after the deleted types.
    adapter_files = sorted(
        list(INCLUDE_DIR.rglob("*FitAllocationAdapter*"))
        + list(SRC_DIR.rglob("*FitAllocationAdapter*"))
    )
    assert not adapter_files, f"FitAllocationAdapter artifacts still present: {adapter_files}"
    layout_files = sorted(
        list(INCLUDE_DIR.rglob("*MemoryLayout*")) + list(SRC_DIR.rglob("*MemoryLayout*"))
    )
    assert not layout_files, f"MemoryLayout artifacts still present: {layout_files}"
    assert not (INCLUDE_DIR / "app" / "FitAllocationAdapter.h").exists()
    assert not (INCLUDE_DIR / "device" / "MemoryLayout.h").exists()

    # 2) No source file includes or references them in code (comments may mention
    #    the historical removal; comments are stripped by _code()).
    scan = (
        list(INCLUDE_DIR.rglob("*.h"))
        + list(INCLUDE_DIR.rglob("*.cuh"))
        + list(SRC_DIR.rglob("*.cu"))
        + list(SRC_DIR.rglob("*.cpp"))
    )
    for p in scan:
        code = _code(p)
        for token in ("FitAllocationAdapter", "MemoryLayout"):
            assert not re.search(rf"\b{token}\b", code), (
                f"{rel_repo_path(p)} still references deleted type {token} in code"
            )
        for inc in includes(p):
            norm = norm_include(inc)
            assert not norm.endswith("FitAllocationAdapter.h"), (
                f"{rel_repo_path(p)} still includes FitAllocationAdapter.h"
            )
            assert not norm.endswith("MemoryLayout.h"), (
                f"{rel_repo_path(p)} still includes MemoryLayout.h"
            )

    # 3) The replacement consumer is wired in app/ (execution-plan allocations).
    apply_hdr = INCLUDE_DIR / "app" / "ExecutionPlanApply.h"
    assert apply_hdr.exists(), "missing include/app/ExecutionPlanApply.h (plan consumer)"
    apply_code = _code(apply_hdr)
    for needle in (
        "allocateResidentAmplitudes",
        "allocateGram",
        "allocateBatchAmplitudes",
        "resident_a_bytes",
        "gram_bytes",
        "gram_double_bytes",
        "batch_a_bytes",
    ):
        assert needle in apply_code, f"ExecutionPlanApply.h missing plan consumer token {needle!r}"
    wired = [
        rel_repo_path(p)
        for p in _app_files(include_main=False)
        if any(n.endswith("ExecutionPlanApply.h") for n in _norm_inc_all(includes(p)))
    ]
    assert wired, "ExecutionPlanApply.h is not included by any app source (dead consumer?)"


# ===========================================================================
# 10) writeInterfResult deprecated marker (C++ comments + Python docstring)
# ===========================================================================
def test_write_interf_result_marked_deprecated_cpp():
    for rel in ("include/app/Analysis.h", "src/app/AnalysisWrite.cu"):
        raw = read_repo(rel)
        hits = [m.start() for m in re.finditer(r"writeInterfResult", raw)]
        assert hits, f"{rel} does not mention writeInterfResult"
        # The marker may sit before the declaration/definition comment, or be
        # [[deprecated]] on the declaration itself; accept any occurrence whose
        # documentation neighbourhood mentions deprecation.
        marked = any(
            re.search(r"deprecated", raw[max(0, idx - 1500) : idx + 300], re.I)
            for idx in hits
        )
        assert marked, (
            f"{rel}: writeInterfResult must be marked [deprecated] in the C++ comments "
            "(see design §3.6.8 / §4.5)"
        )


def test_write_interf_result_marked_deprecated_python_docstring():
    fn = getattr(ctpwa.analysis, "writeInterfResult", None)
    assert fn is not None, "ctpwa.analysis.writeInterfResult is not bound"
    doc = getattr(fn, "__doc__", "") or ""
    assert doc.strip(), "ctpwa.analysis.writeInterfResult has no Python docstring"
    assert re.search(r"deprecated", doc, re.I), (
        "Python docstring/help for writeInterfResult must mark [deprecated] "
        "(main.cu binding is lead-owned; patch the binding docstring). "
        f"Current doc: {doc!r}"
    )


# ===========================================================================
# 11) C++ state/snapshot host test present and covering the contract
# ===========================================================================
def test_cpp_state_contract_test_source_present_and_covers_contract():
    path = TESTS_DIR / "cpu_backend" / "test_analysis_state.cpp"
    assert path.exists(), (
        "missing tests/cpu_backend/test_analysis_state.cpp (m2-state deliverable)"
    )
    raw = read_text(path)
    for token in (
        "EventData",
        "AnalysisState",
        "FitSnapshot",
        "ensureAmplitudes",
        "ensureGram",
        "invalidateAll",
        "snapshot",
        "weak",
        "phsp_freed",
    ):
        assert token in raw, f"test_analysis_state.cpp does not cover {token}"


# ===========================================================================
# 12) Phase 2C 复审加固 boundary contracts (v2.1)
# ===========================================================================
def test_phase_2c_hardening_boundary_contracts():
    """19 regions / batch_api_cache / getAmps 收口 / 峰值成员 / 策略与写出计划纯 host / skip 语义 / RAII 边界。"""
    # --- Analysis.h: 4 个峰值成员 + 只读诊断 getter（不引入 FitSnapshot/FitResult 成员）。
    ana_h = _code(INCLUDE_DIR / "app" / "Analysis.h")
    for member in (
        "std::vector<std::size_t> output_full_peak_bytes_;",
        "std::vector<std::size_t> gram_workspace_peak_bytes_;",
        "std::vector<std::size_t> hessian_transient_peak_bytes_;",
        "std::vector<std::size_t> scan_workspace_peak_bytes_;",
    ):
        assert member in ana_h, f"Analysis.h missing peak member {member}"

    # --- 19 regions 固定顺序，仅 resident_a exact（含第 19 region batch_api_cache）。
    plan_h = _code(INCLUDE_DIR / "runtime" / "ExecutionPlan.h")
    for name in (
        "output_full", "gram_workspace", "hessian_transient", "scan_workspace",
        "scan_runtime_cache", "batch_api_cache",
    ):
        assert name in plan_h, f"ExecutionPlan.h missing region {name}"
    plan_cu = read_text(REPO_ROOT / "src" / "runtime" / "ExecutionPlan.cu")
    for name in (
        "resident_a", "sl_table_peak", "sl_table_aux", "sl_scratch_peak",
        "runtime_cache", "nll_workspace", "hessian_workspace", "hessian_transient",
        "output_workspace", "output_full", "batch_a", "scan_workspace",
        "scan_runtime_cache", "batch_api_cache", "gram", "gram_double",
        "gram_workspace", "input_weights", "theta",
    ):
        assert f'add_region("{name}"' in plan_cu, f"ExecutionPlan.cu missing region {name}"
    # 只有 resident_a 允许 exact=true（其它 region 全部 budget）。
    for m in re.finditer(r'add_region\("([^"]+)",\s*[^,]+,\s*(true|false)\)', plan_cu):
        name, exact = m.group(1), m.group(2)
        assert (name == "resident_a") == (exact == "true"), (
            f"region {name} exact={exact} breaks 'only resident_a exact'"
        )

    # --- 冻结策略 / 写出计划头必须是纯 host（不依赖 torch/CUDA/app/state）。
    forbidden = (
        "torch/", "cuda_runtime", "cublas", "AmpGen", "DevBuffer", "Analysis.h",
        "EventData.h", "AnalysisState.h", "DeviceManager",
    )
    for rel in ("include/runtime/ExecutionPolicy.h", "include/output/WriteMemoryPlan.h"):
        incs = _norm_inc_all(includes(REPO_ROOT / rel))
        bad = [i for i in incs if any(f in i for f in forbidden)]
        assert not bad, f"{rel} 含不允许的依赖: {bad}"
        code = _code(REPO_ROOT / rel)
        assert "cudaMalloc" not in code and "cudaMemGetInfo" not in code

    # --- BatchIntegrals: workspace DevBuffer RAII + 可选峰值报告；chunk 仍来自计划。
    bi_h = _code(INCLUDE_DIR / "fit" / "BatchIntegrals.h")
    assert "std::vector<std::size_t>* workspace_peak_bytes = nullptr;" in bi_h
    bi_cu = _code(SRC_DIR / "fit" / "BatchIntegrals.cu")
    assert "ctpwa::DevBuffer<ctComplex>" in bi_cu
    assert "ctpwa::DevBuffer<double>" in bi_cu
    assert "cudaMalloc" not in bi_cu and "cudaFree" not in bi_cu
    assert "ctx.batch_size" in bi_cu
    assert "workspace_peak_bytes" in bi_cu

    # --- Initialize SKIP 语义：仅已知容量不足 + env 才跳过；query failure 不可绕过。
    init = re.sub(r"\s+", " ", read_text(SRC_DIR / "app" / "Initialize.cu"))
    assert "cap.capacity_known" in init and "cap.skip_allowed" in init
    assert "capacity_skip_allowed(cap)" in init
    assert "cannot bypass" in init

    # --- 新计划字段已镜像进 _fit_plan() 诊断 dict。
    apply_h = read_text(INCLUDE_DIR / "app" / "ExecutionPlanApply.h")
    for key in (
        "outputFullBytes", "outputMomentaBytes", "gramWorkspaceBytes",
        "hessianTransientBytes", "hessianSegmentChunkEvents",
        "scanRuntimeCacheBytes", "scanReduceScratchBytes",
        "batchApiMaxEvents", "batchApiAmpcalcCacheBytes", "batchApiSlPeakBytes",
        "batchApiSlAuxBytes", "batchApiSlScratchBytes", "batchApiABytes",
        "batchApiWorkspaceBytes", "batchApiOutputBytes", "batchApiCacheBytes",
        "policy",
    ):
        assert f'"{key}"' in apply_h, f"fitPlanDict missing {key}"

    # --- 第 19 region batch_api_cache + batch API 报告接线（v2.2 复审阻断①）---
    assert "batch_api_cache_bytes" in plan_h and "batch_api_max_events" in plan_h
    assert "fitBatchApiCachePeakBytesPerGpu" in _code(INCLUDE_DIR / "runtime" / "Runtime.h")
    am = re.sub(r"\s+", " ", _code(SRC_DIR / "app" / "AnalysisMethods.cu"))
    assert "runtime_->fitBatchApiCachePeakBytesPerGpu()" in am
    assert '"batch_api_cache"' in read_text(SRC_DIR / "app" / "AnalysisMethods.cu")
    assert "refreshMemoryLedger();" in re.sub(
        r"\s+", " ", _code(SRC_DIR / "app" / "Initialize.cu")
    )

    # --- getAmps 收口（v2.2 复审阻断②）---
    amp_cu = read_text(SRC_DIR / "amplitude" / "AmpGen.cu")
    start = amp_cu.index("void AmpCasDecay::getAmps(")
    end = amp_cu.index("void AmpCasDecay::releaseStaticData()", start)
    get_amps_body = strip_comments(amp_cu[start:end])
    sig = get_amps_body[: get_amps_body.index("{")]
    for tok in ("d_resonances", "d_all_params", "d_all_channels",
                "d_amp_offsets", "d_event_offsets", "num_offsets"):
        assert tok in sig, f"AmpCasDecay::getAmps 新签名缺少持久指针参数 {tok}"
    for forbidden in ("cudaMalloc", "cudaFree", "cudaMemcpy"):
        assert forbidden not in get_amps_body, (
            f"AmpCasDecay::getAmps 仍存在瞬态分配/上传: {forbidden}"
        )
    amp_h = read_text(INCLUDE_DIR / "amplitude" / "AmpGen.cuh")
    assert "computeBlockAmplitudes(" in amp_h
    assert "getAmps 内即用即弃" not in amp_h, "AmpGen.cuh 报告注释仍排除 getAmps 瞬态"
    rt = re.sub(r"\s+", " ", _code(SRC_DIR / "runtime" / "Runtime.cu"))
    assert "->getAmps(" not in rt and ".getAmps(" not in rt, (
        "Runtime.cu 仍直接调用 cas->getAmps（应改用 computeBlockAmplitudes）"
    )
    assert rt.count("computeBlockAmplitudes(") >= 2


def test_legacy_slamp_path_removed_and_fast_slamp_is_single_backend_agnostic_path():
    """SL 振幅只保留 FastSLAmp 一条实现（CUDA/CPU 共用），旧核/开关不得回潮。"""
    ampgen = _code(SRC_DIR / "amplitude" / "AmpGen.cu")
    assert "computeSLAmpKernelFast" in ampgen
    assert not re.search(r"\bcomputeSLAmpKernel\s*\(", ampgen), (
        "旧 computeSLAmpKernel 仍出现在 AmpGen.cu"
    )
    assert "CTPWA_FAST_SLAMP" not in ampgen, "CTPWA_FAST_SLAMP 开关应已删除"
    assert "d_amp_buffer" not in ampgen, "旧 computeSLAmps scratch 路径仍存在"

    amp_h = _code(INCLUDE_DIR / "amplitude" / "AmpGen.cuh")
    assert not re.search(r"\bcomputeSLAmpKernel\s*\(", amp_h), (
        "AmpGen.cuh 仍声明旧 computeSLAmpKernel"
    )

    fast_h = _code(INCLUDE_DIR / "amplitude" / "FastSLAmp.cuh")
    assert "computeSLAmpKernelFast" in fast_h
    assert "CTPWA_HAS_CUDA" not in fast_h, (
        "FastSLAmp.cuh 不得再整体用 CTPWA_HAS_CUDA 包住（需 CUDA/CPU 共用）"
    )
    assert "CTPWA_KERNEL" in fast_h and "CTPWA_TID()" in fast_h

    amp_cu = _code(SRC_DIR / "amplitude" / "Amplitude.cu")
    assert "pwa_amp" not in amp_cu, "旧 pwa_amp 公式实现应已删除"
    assert "cmf_element" not in amp_cu, "旧 cmf_element 公式实现应已删除"
