"""M1 底座修复（task-17）：静态模型层纯 host 边界测试。

目标（session-69ecb 评审核验 + ARCHITECTURE_REFACTOR_PLAN.md Phase 1 / G1）：
  * `DecayInfo` / `ParameterPlan` / `CouplingMatrix` / `ModelHost` / `DecayDesc` /
    `Resonance` / `PermTopology` 可在**无 torch/CUDA** 下编译链接；
  * `Info.cu` 不再 include `AmpGen.cuh`、不再构造 `AmpCasDecay`（其析构会
    cudaFree），SL 组合改用 host-only `Amp2BD` + `slCombinations`；
  * `Info.cu` 与 `AmpProgram.cu` 共用 `ModelHost` 的单份 Amp2BD/SL/全同组/nSigma
    推导，不再各写一份；
  * `ParameterPlan.cuh` 不再拉 `Parameters.cuh`（torch/CUDA），耦合矩阵结构拆到
    纯标准库 `CouplingMatrix.h`/`.cu`；
  * `Resonance.cuh` 去掉未使用的 `ComplexType.h`/thrust；
  * `AmpCasDecay::getSLCombinations` 委托 host-only `slCombinations`；
  * 纯 host 单测 `tests/cpu_backend/test_model_host_only.cpp` 真实不链接
    torch/CUDA/Backend（只允许 yaml-cpp 与 include/cpu_shims 的 thrust 头垫片）；
    AmpProgram（纯 host 蓝图）也在同一 target 中构建并校验 chain×JP nodes/
    nSL/全同组/block 绑定与 Info/ParameterPlan 逐项一致。

本文件含两类测试：
  1. 静态依赖/文本审计（不导入 ctpwa、不依赖已构建 .so）；
  2. 行为测试：编译并运行纯 host C++ 单测，检查可执行文件输出与 `ldd` 依赖。

运行：

    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_pure_host_model.py -v
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
INCLUDE = REPO / "include"
SRC = REPO / "src"
TESTS = REPO / "tests"


# ---------------------------------------------------------------------------
# 通用静态审计 helpers
# ---------------------------------------------------------------------------
def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _includes(path: Path) -> list[str]:
    text = _strip_comments(path.read_text(encoding="utf-8"))
    return re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', text, flags=re.M)


def _norm(inc: str) -> str:
    return inc.replace("\\", "/")


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def _body(rel: str) -> str:
    return _strip_comments((REPO / rel).read_text(encoding="utf-8"))


def _build_local_include_index():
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


def _external_includes(start_rel: str) -> tuple[set[str], set[str]]:
    """返回 (外部 include 名集合, 本地可达文件集合)。"""
    files, by_name = _build_local_include_index()
    seen: set[str] = set()
    external: set[str] = set()
    stack = [start_rel]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for inc in _includes(files[cur]):
            local = _resolve_include(inc, files, by_name)
            if local:
                for nxt in local:
                    if nxt not in seen:
                        stack.append(nxt)
            else:
                external.add(_norm(inc))
    return external, seen


# 纯 host 闭包中不得出现的设备/上层依赖
_FORBIDDEN_LOCAL_TARGETS = (
    "include/parameters/Parameters.cuh",
    "include/amplitude/AmpGen.cuh",
    "include/device/ComplexType.h",
    "include/model/ResModel.cuh",  # 含 thrust 设备向量/复数模板，Info 不应传递到达
)
_FORBIDDEN_EXTERNAL_PATTERNS = (
    r"^(torch|c10|ATen|pybind11)/",
    r"^(thrust|cub)/",
    r"(^|/)cuda(_runtime)?\.h$",
    r"(^|/)cuComplex\.h$",
    r"(^|/)cublas_v2\.h$",
    r"(^|/)cuda_fp16\.h$",
)

_PURE_HOST_STARTS = (
    "include/config/Info.cuh",
    "include/config/ParameterPlan.cuh",
    "include/config/CouplingMatrix.h",
    "include/config/ModelHost.h",
    "include/config/DecayDesc.h",
    "include/model/Resonance.cuh",
    "src/config/Info.cu",
    "src/config/ParameterPlan.cu",
    "src/config/CouplingMatrix.cu",
    "src/config/ModelHost.cu",
    "src/config/DecayDesc.cu",
    "src/amplitude/PermTopology.cu",
    "include/amplitude/Polarization.h",
    "src/amplitude/Polarization.cu",
    "include/runtime/AmpProgram.h",
    "src/runtime/AmpProgram.cu",
)


# ---------------------------------------------------------------------------
# 1) 传递依赖闭包：纯 host 模型层不得到达 torch/CUDA/Parameters/AmpGen
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("start", _PURE_HOST_STARTS)
def test_pure_host_include_closure_has_no_device_or_runtime_deps(start):
    assert (REPO / start).exists(), f"缺少 {start}"
    for target in _FORBIDDEN_LOCAL_TARGETS:
        chain = _transitive_reaches(start, target)
        assert chain is None, (
            f"{start} 传递依赖到 {target}: {' -> '.join(chain or [])}"
        )
    external, local_seen = _external_includes(start)
    bad = [
        inc for inc in sorted(external)
        if any(re.search(pat, inc) for pat in _FORBIDDEN_EXTERNAL_PATTERNS)
    ]
    assert not bad, f"{start} 依赖了 torch/CUDA/thrust/pybind 头: {bad}"
    # 这些纯 host 入口连 cpu_shims 的 thrust 垫片都不应需要（CustomExpr 除外）。
    shim_hits = sorted(p for p in local_seen if p.startswith("include/cpu_shims/"))
    assert not shim_hits, (
        f"{start} 传递依赖到 thrust 垫片（应仅对 CustomExpr/ResModel 允许）: {shim_hits}"
    )


def test_custom_expr_host_compile_needs_only_cstdint_fix():
    """CustomExpr.cu 在无 torch 传递头时需自带 <cstdint>（task-17 已补）。"""
    body = _body("src/model/CustomExpr.cu")
    assert re.search(r"^\s*#\s*include\s*<cstdint>", body, flags=re.M), (
        "src/model/CustomExpr.cu 缺少 <cstdint>；纯 host 编译 uint64_t 会失败"
    )
    # 它经 ResModel.cuh 使用 thrust 头垫片，但不得直接包含 torch/CUDA/pybind。
    external, local_seen = _external_includes("src/model/CustomExpr.cu")
    bad = [
        inc for inc in sorted(external)
        if any(re.search(pat, inc) for pat in _FORBIDDEN_EXTERNAL_PATTERNS[:2])
        or any(re.search(pat, inc) for pat in _FORBIDDEN_EXTERNAL_PATTERNS[2:])
    ]
    assert not bad, f"src/model/CustomExpr.cu 直接依赖设备/运行期头: {bad}"
    # 它的 thrust 依赖只允许落在 cpu_shims 头垫片（纯 host 编译；不链接 CUDA）。
    thrust_local = [
        p for p in local_seen if p.startswith("include/cpu_shims/thrust/")
    ]
    assert thrust_local, "CustomExpr.cu 经 ResModel.cuh 使用 cpu_shims thrust 垫片"
    assert all(p.startswith("include/cpu_shims/") for p in thrust_local)


# ---------------------------------------------------------------------------
# 2) 文件级文本审计（session-69ecb 核验项）
# ---------------------------------------------------------------------------
def test_info_cu_is_pure_host_and_uses_host_sl_derivation():
    body = _body("src/config/Info.cu")
    for bad in (
        "AmpGen.cuh",
        "AmpCasDecay",
        "cudaFree",
        "cudaMalloc",
        "getSLCombinations",
        "torch",
        "thrust",
        "Parameters.cuh",
    ):
        assert bad not in body, f"src/config/Info.cu 不应再含 {bad!r}"
    for needed in (
        "#include <ModelHost.h>",
        "#include <DecayDesc.h>",
        "buildChainSteps",
        "collectIdenticalGroups",
        "computeChainNSigma",
        "slCombinations(nodes)",
    ):
        assert needed in body, f"src/config/Info.cu 缺少 host-only 推导入口 {needed!r}"
    incs = _includes(REPO / "src/config/Info.cu")
    assert not any("AmpGen" in i for i in incs), f"Info.cu 仍 include AmpGen: {incs}"
    assert not any("Parameters" in i for i in incs), f"Info.cu 仍 include Parameters: {incs}"


def test_info_cuh_drops_parameters_include():
    body = _body("include/config/Info.cuh")
    for bad in (
        "Parameters.cuh",
        "AmpGen",
        "AmpCasDecay",
        "cudaFree",
        "torch",
        "thrust",
        "ComplexType",
    ):
        assert bad not in body, f"include/config/Info.cuh 不应含 {bad!r}"
    incs = _includes(REPO / "include/config/Info.cuh")
    assert not any(i.endswith("Parameters.cuh") for i in incs), incs
    # CouplingMatrixResult 仍对 Info.cuh 可见（直接 include 或经 ParameterPlan.cuh）
    assert "CouplingMatrix" in body or any(
        i.endswith("ParameterPlan.cuh") for i in incs
    )
    assert _transitive_reaches("include/config/Info.cuh",
                               "include/parameters/Parameters.cuh") is None


def test_parameter_plan_header_is_host_only_and_comment_fixed():
    body = _body("include/config/ParameterPlan.cuh")
    for bad in (
        "Parameters.cuh", "torch", "thrust", "ComplexType",
        "AmpGen", "AmpCasDecay", "cudaFree", "cudaMalloc",
    ):
        assert bad not in body, f"ParameterPlan.cuh 不应含 {bad!r}"
    assert "第一版仅复线性" not in body, "ParameterPlan.cuh 过时注释未修正"
    incs = _includes(REPO / "include/config/ParameterPlan.cuh")
    assert any(i.endswith("CouplingMatrix.h") for i in incs), incs
    assert "isComplexLinear" in body and "kind" in body
    assert "multiplicative_chain_x_step" in body
    assert _transitive_reaches("include/config/ParameterPlan.cuh",
                               "include/parameters/Parameters.cuh") is None


def test_resonance_header_has_no_device_complex_dependency():
    body = _body("include/model/Resonance.cuh")
    for bad in (
        "ComplexType", "thrust", "torch", "cuda", "AmpGen",
        "AmpCasDecay", "Parameters.cuh", "cudaFree", "cudaMalloc",
    ):
        assert bad not in body, f"Resonance.cuh 不应含 {bad!r}"
    incs = [_norm(i) for i in _includes(REPO / "include/model/Resonance.cuh")]
    assert "ComplexType.h" not in incs, incs
    assert not any(i.startswith("thrust/") for i in incs), incs
    assert all(
        re.match(r"^(map|memory|set|string|utility|vector)$", i) for i in incs
    ), f"Resonance.cuh 应只依赖标准库: {incs}"


def test_coupling_matrix_split_and_parameters_compat():
    cm_h = _body("include/config/CouplingMatrix.h")
    for sym in (
        "struct SLKey",
        "struct StepCouplingDef",
        "struct AmpStepSLMap",
        "struct CouplingMatrixResult",
        "class CouplingMatrixBuilder",
        "buildWithTrans",
        "void print",
    ):
        assert sym in cm_h, f"CouplingMatrix.h 缺少 {sym}"
    for bad in ("torch", "thrust", "cuda", "Parameters.cuh", "AmpGen", "ComplexType"):
        assert bad not in cm_h, f"CouplingMatrix.h 不应含 {bad!r}"
    cm_incs = [_norm(i) for i in _includes(REPO / "include/config/CouplingMatrix.h")]
    assert set(cm_incs) <= {"iostream", "map", "string", "utility", "vector"}, cm_incs

    cm_cu = _body("src/config/CouplingMatrix.cu")
    assert "CouplingMatrixBuilder::buildWithTrans" in cm_cu
    assert "CouplingMatrixResult::print" in cm_cu
    for bad in ("torch", "thrust", "cuda", "Parameters.cuh", "AmpGen", "ComplexType"):
        assert bad not in cm_cu, f"CouplingMatrix.cu 不应含 {bad!r}"

    p_h = _body("include/parameters/Parameters.cuh")
    assert "#include <CouplingMatrix.h>" in p_h
    assert "struct SLKey" not in p_h, "SLKey 仍重复定义在 Parameters.cuh"
    assert "class CouplingMatrixBuilder" not in p_h, (
        "CouplingMatrixBuilder 仍定义在 Parameters.cuh"
    )
    assert "CouplingMatrixResult" in p_h, "Parameters 仍应可见 CouplingMatrixResult"

    p_cu = _body("src/parameters/Parameters.cu")
    assert "CouplingMatrixBuilder::buildWithTrans" not in p_cu, (
        "buildWithTrans 实现仍留在 Parameters.cu（会把 host 逻辑绑进 torch/CUDA TU）"
    )
    assert "CouplingMatrixResult::print" not in p_cu, (
        "CouplingMatrixResult::print 实现仍留在 Parameters.cu"
    )


def test_decay_desc_sl_combinations_host_and_ampcas_delegates():
    dd_h = _body("include/config/DecayDesc.h")
    assert re.search(
        r"std::vector\s*<\s*std::vector\s*<\s*SL\s*>\s*>\s+slCombinations\s*\(",
        dd_h,
    ), "DecayDesc.h 缺少 slCombinations 声明"
    dd_cu = _body("src/config/DecayDesc.cu")
    assert re.search(
        r"std::vector\s*<\s*std::vector\s*<\s*SL\s*>\s*>\s+slCombinations\s*\(",
        dd_cu,
    ), "DecayDesc.cu 缺少 slCombinations 定义"
    for bad in ("torch", "thrust", "cuda", "AmpGen", "Parameters.cuh"):
        assert bad not in dd_cu, f"DecayDesc.cu 不应含 {bad!r}"

    ampgen = _body("src/amplitude/AmpGen.cu")
    m = re.search(
        r"std::vector\s*<\s*std::vector\s*<\s*SL\s*>\s*>\s+"
        r"AmpCasDecay::getSLCombinations\s*\(\s*\)\s*const\s*\{(.*?)\n\}",
        ampgen,
        flags=re.S,
    )
    assert m, "未找到 AmpCasDecay::getSLCombinations 定义"
    fn_body = m.group(1)
    assert "slCombinations(desc_.nodes())" in fn_body, (
        "AmpCasDecay::getSLCombinations 应委托 free slCombinations(desc_.nodes())"
    )
    assert "for (" not in fn_body and "temp" not in fn_body, (
        "AmpCasDecay::getSLCombinations 仍保留旧笛卡尔积实现"
    )


def test_model_host_helper_is_shared_by_info_and_ampprogram():
    mh_h = _body("include/config/ModelHost.h")
    for sym in (
        "struct ChainStepModel",
        "buildChainSteps(",
        "buildChainNodes(",
        "collectIdenticalGroups(",
        "computeChainNSigma(",
    ):
        assert sym in mh_h, f"ModelHost.h 缺少 {sym}"
    for bad in ("torch", "thrust", "cuda", "AmpGen", "Parameters.cuh"):
        assert bad not in mh_h, f"ModelHost.h 不应含 {bad!r}"

    mh_cu = _body("src/config/ModelHost.cu")
    for sym in (
        "buildChainSteps",
        "buildChainNodes",
        "collectIdenticalGroups",
        "computeChainNSigma",
        "buildPermTopology",
    ):
        assert sym in mh_cu, f"ModelHost.cu 缺少 {sym}"
    for bad in ("torch", "thrust", "cuda", "AmpGen", "Parameters.cuh", "AmpCasDecay"):
        assert bad not in mh_cu, f"ModelHost.cu 不应含 {bad!r}"

    info = _body("src/config/Info.cu")
    amp = _body("src/runtime/AmpProgram.cu")
    assert "ctpwa::buildChainSteps" in info
    assert "ctpwa::buildChainNodes" in amp
    assert "#include <ModelHost.h>" in amp
    for dup in (
        "std::vector<DecayNodeHost> buildChainNodes(",
        "int computeChainNSigma(",
        "std::vector<std::pair<std::vector<std::string>, bool>> collectIdenticalGroups(",
    ):
        assert dup not in amp, f"AmpProgram.cu 仍有重复 helper 定义: {dup}"


def test_setup_py_adds_new_host_sources_only():
    setup_text = (REPO / "setup.py").read_text(encoding="utf-8")
    core = re.search(r"SOURCES_CORE\s*=\s*\[(.*?)\n\]", setup_text, flags=re.S)
    assert core, "setup.py 中找不到 SOURCES_CORE"
    core_body = core.group(1)
    for src in ("src/config/CouplingMatrix.cu", "src/config/ModelHost.cu"):
        assert src in core_body, f"setup.py SOURCES_CORE 缺少 {src}"
    # 只新增源文件：不把纯 host 逻辑塞进 SOURCES_BACKEND（避免 CPU/CUDA 分歧）
    backend = re.search(r"SOURCES_BACKEND\s*=\s*\[(.*?)\]", setup_text, flags=re.S)
    assert backend
    assert "CouplingMatrix.cu" not in backend.group(1)
    assert "ModelHost.cu" not in backend.group(1)


def test_build_and_run_pure_host_target_avoids_torch_cuda():
    script = (REPO / "tests/cpu_backend/build_and_run.sh").read_text(encoding="utf-8")
    assert "--pure-host-only" in script, "build_and_run.sh 缺少 --pure-host-only 入口"
    m = re.search(
        r"build_test_model_host_only\s*\(\s*\)\s*\{(.*?)\n\}\n",
        script,
        flags=re.S,
    )
    assert m, "未找到 build_test_model_host_only 函数"
    body_lines = [
        line for line in m.group(1).splitlines()
        if not line.lstrip().startswith("#")
    ]
    body = "\n".join(body_lines)
    for bad_pat in (
        r"\bTORCH_INC\b", r"\bTORCH_LIB\b", r"-ltorch", r"-ltorch_cpu", r"-lc10",
        r"-lcudart", r"-lcuda\b", r"-lcublas", r"cuda/include", r"torch/include",
        r"python_include", r"\bPY_INC\b",
    ):
        assert not re.search(bad_pat, body), (
            f"纯 host target 不得使用 torch/CUDA 配置（命中 {bad_pat}）:\n{body}"
        )
    for needed in (
        "-lyaml-cpp",
        "src/config/Info.cu",
        "src/config/CouplingMatrix.cu",
        "src/config/ModelHost.cu",
        "src/config/DecayDesc.cu",
        "src/config/ParameterPlan.cu",
        "src/model/Resonance.cu",
        "src/amplitude/Polarization.cu",
        "src/runtime/AmpProgram.cu",
        "tests/cpu_backend/test_model_host_only.cpp",
    ):
        assert needed in body, f"纯 host target 缺少 {needed}"
    # 默认执行路径也会运行该 target
    tail = script.split("build_test_model_host_only()", 1)[1]
    assert tail.count("build_test_model_host_only") >= 2, (
        "默认路径应在末尾调用 build_test_model_host_only（另有 --pure-host-only 分支）"
    )
    assert re.search(r"if \[\[ .*HOST_ONLY.*==.*1.*\]\].*build_test_model_host_only",
                     tail, flags=re.S), "缺少 --pure-host-only 调用分支"
    assert tail.rstrip().endswith("build_test_model_host_only"), (
        "默认执行路径末尾应调用 build_test_model_host_only"
    )


# ---------------------------------------------------------------------------
# 3) 行为测试：真实编译并运行纯 host C++ 单测（不链接 torch/CUDA/Backend）
# ---------------------------------------------------------------------------
_HOST_TARGET_SOURCES = (
    "src/config/Config.cu",
    "src/config/CouplingMatrix.cu",
    "src/config/ModelHost.cu",
    "src/config/DecayDesc.cu",
    "src/config/ParameterPlan.cu",
    "src/config/Info.cu",
    "src/model/Resonance.cu",
    "src/model/CustomExpr.cu",
    "src/model/ResModel.cu",
    "src/amplitude/PermTopology.cu",
    "src/amplitude/Polarization.cu",
    "src/runtime/AmpProgram.cu",
    "tests/cpu_backend/test_model_host_only.cpp",
)
_HOST_BIN = REPO / "build/cpu_backend/test_model_host_only"


def _host_binary_stale() -> bool:
    if not _HOST_BIN.exists():
        return True
    bin_mtime = _HOST_BIN.stat().st_mtime
    inputs = [REPO / s for s in _HOST_TARGET_SOURCES]
    inputs += [
        REPO / "tests/cpu_backend/build_and_run.sh",
        REPO / "include/config/CouplingMatrix.h",
        REPO / "include/config/ModelHost.h",
        REPO / "include/config/Info.cuh",
        REPO / "include/config/ParameterPlan.cuh",
        REPO / "include/config/DecayDesc.h",
        REPO / "include/model/Resonance.cuh",
        REPO / "include/amplitude/Polarization.h",
        REPO / "include/runtime/AmpProgram.h",
    ]
    return any(p.exists() and p.stat().st_mtime > bin_mtime for p in inputs)


def test_pure_host_cpp_target_builds_runs_and_has_no_torch_cuda_deps():
    if _host_binary_stale():
        build = subprocess.run(
            ["bash", str(REPO / "tests/cpu_backend/build_and_run.sh"),
             "--pure-host-only"],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert build.returncode == 0, (
            "纯 host C++ 单测构建/运行失败:\n"
            f"--- stdout ---\n{build.stdout[-4000:]}\n"
            f"--- stderr ---\n{build.stderr[-4000:]}"
        )
        assert "all checks passed" in build.stdout
    run = subprocess.run(
        [str(_HOST_BIN), str(REPO)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, (
        f"纯 host 可执行文件运行失败 rc={run.returncode}:\n"
        f"{run.stdout[-4000:]}\n{run.stderr[-2000:]}"
    )
    assert "all checks passed" in run.stdout
    assert re.search(r"checks=\d+ failures=0", run.stdout), run.stdout[-1000:]

    # 动态依赖必须是纯 host：不得出现 libtorch / libc10 / libcudart / libcuda / libpython
    ldd = shutil.which("ldd")
    assert ldd, "环境缺少 ldd，无法验证纯 host 链接依赖"
    dep = subprocess.run([ldd, str(_HOST_BIN)], capture_output=True, text=True)
    assert dep.returncode == 0, dep.stderr
    forbidden = re.findall(
        r"(libtorch\w*|libc10\w*|libcudart\w*|libcuda\w*|libcublas\w*|libpython\w*)",
        dep.stdout,
    )
    assert not forbidden, f"纯 host 单测仍链接 torch/CUDA/Python 库: {forbidden}\n{dep.stdout}"
    assert "libyaml-cpp" in dep.stdout
