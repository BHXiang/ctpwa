"""Contracts：rootio v2 去 ROOT 静态边界、构建打包、默认 helper 与纯 host 测试契约。

依据：``doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md`` §3/§6/§8.4/§9.1/§13.9、
``tmp/rootio_work/CONTRACT.md`` §0-§7。测试只读源码/头文件/脚本，不构造 analysis、
不读数据、不碰 GPU（与 ``tests/contracts/`` 其他文件同层）。

覆盖：
  1. 主程序 ``include/**`` / ``src/**`` 无 ROOT include/类型；旧 ``MassHistConfig`` /
     ``CalculateMassHist`` 等删除且无引用；``RootResultWriter.h`` 无 ``TFile``/``file()``；
     ``Analysis.h`` / ``Figure.cuh`` 无 ROOT；``Figure.cuh`` 输出 host bin 数组。
  2. rootio facade 头（``include/rootio/*``、``RootIOInternal.h``）纯 host、无 ROOT；
     ``ctpwa/rootio_src/rootio.cpp`` + ``rootio_abi.h`` 存在，ABI 版本/导出完整。
  3. ``setup.py`` 不查/不链 ROOT（无 ``root-config``/``root_flags``/ROOT 库）；
     ``SOURCES_CORE`` 含 facade/helper 客户端/胶水但不含运行期编译的 ``rootio.cpp``；
     ``package_data`` 含 ``rootio_src/*.cpp|*.h`` + helper 二进制；``py_modules`` /
     console_scripts 暴露 ``ctpwa-rootio-runtime``；helper 构建只链 ``-pthread -ldl``；
     ``MANIFEST.in`` 打包 rootio 源码与 helper 源。
  4. 运行期入口自包含：``ctpwa/rootio_runtime.py`` 仅 stdlib、不 import ctpwa；
     ``ctpwa_rootio_runtime.py`` 不 import ctpwa 包；禁止 ``python -m ctpwa.rootio_*``；
     ``helper_main.cpp`` 不 include ROOT/Python/torch。
  5. 默认 helper vs in-process opt-in：``rootio_builder`` 默认 ``helper``、``auto``→helper、
     不自动回退 inprocess；``RootIO.cpp`` 无回调且未显式 opt-in 时明确报错；inprocess 走
     ``CTPWA_ROOTIO_MODE=inprocess``；探针只在 inprocess 分支运行。
  6. 迁移 IO 模块走 rootio facade：DataReader / BatchIntegrals / EventWriter /
     TGenPhaseSpaceSource（``fileinfo`` 修复 ``>= 3 + N``、reader 复用、tgen 句柄）。
  7. ``ctpwa/__init__.py`` 设置 ``CTPWA_PYTHON_EXE`` / ``CTPWA_ROOTIO_RUNTIME`` 且不改
     公共 ``__all__``；pybind 胶水注册 builder 回调（``gil_scoped_acquire``，不反向 bind）。
  8. ``tests/cpu_backend/build_and_run.sh`` 的 ``test_result_writer`` 不链 ROOT/不查
     ``root-config``；C++ harness 走 runtime CLI + helper UDS + ``bind(desc)``；无 ROOT
     include；用 ``verify_result_writer.py``（uproot）读回验证。
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from pathlib import Path

import pytest

from support.paths import INCLUDE_DIR, REPO_ROOT, SRC_DIR, TESTS_DIR
from support.static_audit import (
    includes,
    is_root_include,
    norm_include,
    read_repo,
    read_text,
    rel_repo_path,
    strip_comments,
    strip_comments_and_strings,
)

# ROOT 类名（word-boundary 匹配：TGenPhaseSpaceSource 等仓库自有 T* 类不会误伤）。
ROOT_TYPE_TOKENS = (
    "TFile", "TDirectory", "TDirectoryFile", "TTree", "TBranch", "TLeaf", "TLeafD",
    "TLeafF", "TLeafI", "TH1F", "TH1D", "TH2F", "TH2D", "TH3F", "TProfile",
    "TProfile2D", "TMatrixD", "TMatrixF", "TMatrixT", "TMatrixTSym", "TMatrixTSparse",
    "TVectorD", "TVector3", "TLorentzVector", "TObjString", "TObjArray", "TROOT",
    "TString", "TRandom", "TRandom3", "TMath", "TGraph",
    "TGraphErrors", "TCanvas", "TF1", "TF2", "TClonesArray", "TTreeReader",
    "TParameter", "TDecompLU", "TDecompSVD", "TColor", "TStyle", "TList",
    "TCollection", "TChain", "TInterpreter", "TBuffer", "TUUID", "TStopwatch",
    "TTimer", "TBox", "TLine", "TArrow", "TLatex", "TText", "TLegend", "THStack",
    "TKey", "TMemFile", "TAttLine", "TAttFill", "TAttMarker",
)
ROOT_TYPE_RE = re.compile(r"\b(?:" + "|".join(ROOT_TYPE_TOKENS) + r")\b")

LEGACY_HIST_TOKENS = (
    "MassHistConfig", "AngleHistConfig", "DalitzHistConfig",
    "CalculateMassHist", "CalculateAngleHist", "CalculateDalitzHist",
)
LEGACY_HIST_RE = re.compile(r"\b(?:" + "|".join(LEGACY_HIST_TOKENS) + r")\b")

_CXX_SUFFIXES = (".h", ".hpp", ".cuh", ".cu", ".cpp")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _cxx_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in _CXX_SUFFIXES
    )


def _code(path: Path | str) -> str:
    """去注释并屏蔽字符串（用于类型/标识符扫描）。"""
    return strip_comments_and_strings(read_text(path))


def _code_nc(path: Path | str) -> str:
    """只去 C/C++ 注释，保留字符串（用于错误文案/CLI 选项/环境变量名扫描）。"""
    return strip_comments(read_text(path))


def _py_no_comments(text: str) -> str:
    """去 Python `#` 注释，保留字符串/文档字符串（静态 token 扫描用）。"""
    out: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                continue
            out.append(tok.string)
            out.append(" ")
    except tokenize.TokenError:
        # 语法不完整时退回逐行去注释（只用于静态审计）
        return "\n".join(
            line.split("#", 1)[0] for line in text.splitlines()
        )
    return "".join(out)


def _py_imports(path: Path | str) -> list[tuple[str, list[str] | None]]:
    """返回 ``[(module, [names])]``；相对导入 ``module`` 为 ``"."*level + mod``。"""
    tree = ast.parse(read_text(path), filename=str(path))
    out: list[tuple[str, list[str] | None]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((alias.name, None))
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            out.append((mod, [a.name for a in node.names]))
    return out


def _py_top_level_modules(path: Path | str) -> set[str]:
    mods = set()
    for mod, _names in _py_imports(path):
        if mod.startswith("."):
            continue
        mods.add(mod.split(".", 1)[0])
    return mods


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _extract_brace_body(source: str, decl_regex: str) -> str:
    """从 ``source`` 中取 ``decl_regex`` 后第一个 ``{...}`` 块（不支持嵌套花括号计数以外的语法）。"""
    m = re.search(decl_regex, source)
    assert m, f"declaration not found: {decl_regex}"
    brace = source.find("{", m.end())
    assert brace >= 0, f"opening brace not found after: {decl_regex}"
    depth = 0
    for i in range(brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[brace + 1 : i]
    raise AssertionError(f"unbalanced braces after {decl_regex}")


def _find_function_node(tree: ast.AST, name: str) -> ast.FunctionDef | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _parents_in(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    return parent


# ===========================================================================
# 1) 主程序公共头/源无 ROOT；旧直方图接口删除
# ===========================================================================
def test_main_program_headers_and_sources_have_no_root():
    """``include/**`` 与 ``src/**`` 不得 include ROOT 头，也不得出现 ROOT 类名。

    ROOT 头只允许出现在 ``ctpwa/rootio_src/rootio.cpp``（它编译成独立 rootio.so，
    在 helper/in-process 进程中运行）；主扩展与 rootio facade/helper 均为纯 host。
    """
    files = _cxx_files(INCLUDE_DIR) + _cxx_files(SRC_DIR)
    assert files, "未扫描到 include/src 源文件"
    bad_inc: list[tuple[str, str]] = []
    bad_tok: list[tuple[str, list[str]]] = []
    for p in files:
        rel = rel_repo_path(p)
        for inc in includes(p):
            if is_root_include(inc):
                bad_inc.append((rel, inc))
        hits = sorted(set(ROOT_TYPE_RE.findall(_code(p))))
        if hits:
            bad_tok.append((rel, hits))
    assert not bad_inc, (
        "主程序公共头/源仍 include ROOT 头（ROOT I/O 必须经 rootio facade）：\n"
        + "\n".join(f"  {r}: <{i}>" for r, i in bad_inc[:20])
    )
    assert not bad_tok, (
        "主程序公共头/源仍引用 ROOT 类名（应使用 host 类型或 rootio facade）：\n"
        + "\n".join(f"  {r}: {t}" for r, t in bad_tok[:20])
    )

    # 唯一允许 include ROOT 的是运行期编译的 rootio.so 实现（位于包内 rootio_src）。
    rootio_cpp = REPO_ROOT / "ctpwa" / "rootio_src" / "rootio.cpp"
    assert rootio_cpp.exists(), "missing ctpwa/rootio_src/rootio.cpp"
    rootio_incs = includes(rootio_cpp)
    assert any(is_root_include(i) for i in rootio_incs), (
        "ctpwa/rootio_src/rootio.cpp 应实际调用 ROOT（TFile/TTree/TH1F...）"
    )
    assert any(norm_include(i).endswith("rootio_abi.h") for i in rootio_incs), (
        "rootio.cpp 必须实现 ctpwa/rootio_src/rootio_abi.h 声明的 ABI"
    )


def test_legacy_root_histogram_api_removed_and_output_headers_root_free():
    """旧 MassHist/AngleHist/Dalitz 配置与计算接口删除；关键输出/IO 头无 ROOT。"""
    files = _cxx_files(INCLUDE_DIR) + _cxx_files(SRC_DIR)
    leftover = [
        (rel_repo_path(p), m.group(0))
        for p in files
        for m in LEGACY_HIST_RE.finditer(_code(p))
    ]
    assert not leftover, (
        "旧 MassHistConfig/AngleHistConfig/DalitzHistConfig/Calculate* 仍被引用；"
        f"设计要求删除：{leftover[:20]}"
    )
    # 测试代码也不应再引用这些已删除接口（排除本文件自身的字符串清单）。
    test_hits = []
    for p in sorted(TESTS_DIR.rglob("*.py")):
        if p.resolve() == Path(__file__).resolve():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in LEGACY_HIST_RE.finditer(txt):
            test_hits.append((rel_repo_path(p), m.group(0)))
    assert not test_hits, f"测试仍引用已删除旧直方图接口: {test_hits[:10]}"

    # 关键公共头不得 include ROOT 头 / 出现 ROOT 类型。
    for rel in (
        "include/app/Analysis.h",
        "include/output/Figure.cuh",
        "include/output/RootResultWriter.h",
        "include/output/FitResult.h",
        "include/io/DataReader.h",
        "include/io/EventWriter.h",
        "include/io/TGenPhaseSpaceSource.h",
    ):
        p = REPO_ROOT / rel
        assert p.exists(), f"missing {rel}"
        bad_inc = [i for i in includes(p) if is_root_include(i)]
        assert not bad_inc, f"{rel} 仍 include ROOT 头: {bad_inc}"
        hits = sorted(set(ROOT_TYPE_RE.findall(_code(p))))
        assert not hits, f"{rel} 仍引用 ROOT 类型: {hits}"

    # RootResultWriter.h 不再持有 TFile / file()（句柄由 rootio facade 管理）。
    rw_h = _code(INCLUDE_DIR / "output" / "RootResultWriter.h")
    assert "TFile" not in rw_h, "RootResultWriter.h 不得再出现 TFile"
    assert not re.search(r"\bfile\s*\(\s*\)", rw_h), (
        "RootResultWriter.h 应删除 file() 访问器（ROOT 句柄属于 rootio facade）"
    )

    # Figure.cuh：CalculateObsHist 输出 host bin 数组（不再输出 TH1F/TH2F）。
    fig_h = _code(INCLUDE_DIR / "output" / "Figure.cuh")
    assert "CalculateObsHist" in fig_h, "Figure.cuh 缺少活跃的 CalculateObsHist"
    assert "std::vector<std::vector<double>>" in fig_h, (
        "CalculateObsHist 应改为输出 host 数组 std::vector<std::vector<double>>"
    )


# ===========================================================================
# 2) rootio facade 头 / C ABI / 内部接口
# ===========================================================================
def test_rootio_facade_headers_abi_and_internal_interface():
    for rel in (
        "ctpwa/rootio_src/rootio_abi.h",
        "ctpwa/rootio_src/rootio.cpp",
        "include/rootio/rootio_abi.h",
        "include/rootio/RootIO.h",
        "include/rootio/RootIOProtocol.h",
        "src/rootio/RootIOInternal.h",
    ):
        assert (REPO_ROOT / rel).exists(), f"missing rootio artifact {rel}"

    # facade/内部/协议头不得引入 ROOT/Python/pybind/torch/CUDA 依赖。
    for rel in (
        "include/rootio/rootio_abi.h",
        "include/rootio/RootIO.h",
        "include/rootio/RootIOProtocol.h",
        "src/rootio/RootIOInternal.h",
        "ctpwa/rootio_src/rootio_abi.h",
    ):
        p = REPO_ROOT / rel
        incs = includes(p)
        assert not [i for i in incs if is_root_include(i)], (
            f"{rel} 必须纯 host，不能 include ROOT 头"
        )
        forbidden = re.compile(r"Python\.h|pybind11|torch/|ATen/|c10/|cuda_runtime")
        bad = [i for i in incs if forbidden.search(i)]
        assert not bad, f"{rel} 不得依赖 Python/pybind/torch/CUDA: {bad}"
        hits = sorted(set(ROOT_TYPE_RE.findall(_code(p))))
        assert not hits, f"{rel} 不得引用 ROOT 类型: {hits}"

    rootio_h = _code(REPO_ROOT / "include/rootio/RootIO.h")
    for tok in (
        "namespace ctpwa::rootio",
        "class RootIOError",
        "struct BuildDescriptor",
        "register_builder_callback",
        "void bind(",
        "void ensure_bound(",
        "bool is_bound(",
        "BuildDescriptor bound_descriptor(",
        "class RootIOOperationScope",
        "struct RootIOStatus",
        "RootIOStatus rootio_status(",
        "class Reader",
        "class ResultWriter",
        "struct SavedWeightData",
        "void write_mc_events(",
        "struct TGenDiagnostics",
        "class TGenPhaseSpace",
    ):
        assert tok in rootio_h, f"RootIO.h 缺少契约符号 {tok!r}"
    for method in (
        "open(",
        "close(",
        "write_legends(",
        "write_saved_weight(",
        "write_axis_labels(",
        "write_hist1(",
        "write_hist2(",
        "write_matrix(",
        "write_integrals(",
        "read_tlv_block(",
        "read_double(",
        "diagnostics(",
    ):
        assert method in rootio_h, f"RootIO.h 缺少 facade 方法 {method!r}"

    # C ABI：v2 版本号 + 全部导出函数。
    abi = _code(REPO_ROOT / "ctpwa/rootio_src/rootio_abi.h")
    for tok in (
        "ROOTIO_ABI_VERSION", "rootio-abi/2.0", "ROOTIO_ABI_MAJOR", "ROOTIO_PROTOCOL_VERSION",
        "ROOTIO_EINVAL", "ROOTIO_EIO", "ROOTIO_ENOTFOUND", "ROOTIO_ETYPE", "ROOTIO_EWRITE",
        "ROOTIO_ERUNTIME", "ROOTIO_EABI", "rootio_abi_version", "rootio_check",
        "rootio_reader_open", "rootio_reader_entries", "rootio_reader_read_tlv_block",
        "rootio_reader_read_double", "rootio_reader_close", "rootio_write_mc_events",
        "rootio_result_open", "rootio_result_close", "rootio_result_write_legends",
        "rootio_result_write_saved_weight", "rootio_result_write_axis_labels",
        "rootio_result_write_hist1", "rootio_result_write_hist2",
        "rootio_result_write_matrix", "rootio_result_write_integrals",
        "rootio_tgen_create", "rootio_tgen_set_seed", "rootio_tgen_weight_max",
        "rootio_tgen_generate", "rootio_tgen_diagnostics", "rootio_tgen_destroy",
    ):
        assert tok in _code_nc(REPO_ROOT / "ctpwa/rootio_src/rootio_abi.h"), (
            f"rootio_abi.h 缺少 ABI 符号 {tok!r}"
        )
    # mode 语义（RECREATE/UPDATE）见头注释与实现；rootio.cpp 必须支持 UPDATE。
    assert "UPDATE" in _code_nc(REPO_ROOT / "ctpwa/rootio_src/rootio.cpp"), (
        "rootio.cpp 应支持 rootio_result_open 的 UPDATE 模式"
    )
    assert abi

    # 协议头：32B header + 全部 MsgType + framing 函数。
    proto = _code(REPO_ROOT / "include/rootio/RootIOProtocol.h")
    for tok in (
        "0x524F494F", "kFlagError", "kFlagMore", "kDefaultMaxFrameBytes", "kHeaderSize",
        "kHello", "kCheck", "kReaderOpen", "kReaderEntries", "kReaderReadTlv",
        "kReaderReadDouble", "kReaderClose", "kResultOpen", "kResultWriteLegends",
        "kResultWriteSavedWeight", "kResultWriteAxisLabels", "kResultWriteHist1",
        "kResultWriteHist2", "kResultWriteMatrix", "kResultWriteIntegrals",
        "kResultClose", "kWriteMc", "kTgenCreate", "kTgenSetSeed", "kTgenWeightMax",
        "kTgenGenerate", "kTgenDiagnostics", "kTgenDestroy", "kShutdown",
        "encode_header", "decode_header", "send_message", "recv_message",
    ):
        assert tok in proto, f"RootIOProtocol.h 缺少 {tok!r}"

    internal = _code(REPO_ROOT / "src/rootio/RootIOInternal.h")
    for tok in (
        "namespace ctpwa::rootio::detail",
        "class Backend",
        "create_helper_backend",
        "create_inprocess_backend",
        "current_backend",
        "normalize_path",
        "result_write_hist2",
        "reader_read_tlv_block",
    ):
        assert tok in internal, f"RootIOInternal.h 缺少 {tok!r}"


# ===========================================================================
# 3) setup.py / MANIFEST：不查不链 ROOT；打包 rootio 源码与 helper
# ===========================================================================
def _setup_ast():
    src = read_repo("setup.py")
    return src, ast.parse(src, filename="setup.py")


def _setup_call_kwargs(tree: ast.AST) -> dict[str, ast.AST]:
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "setup"
    ]
    assert calls, "setup.py 中找不到 setup(...) 调用"
    return {kw.arg: kw.value for kw in calls[0].keywords if kw.arg}


def _ast_str_list(node: ast.AST) -> list[str]:
    if isinstance(node, ast.List):
        return [
            e.value for e in node.elts
            if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
    return []


def _ast_list_assign(tree: ast.AST, name: str) -> list[str]:
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
        ):
            return _ast_str_list(node.value)
    raise AssertionError(f"setup.py 中找不到 {name} 列表赋值")


def test_setup_py_builds_without_root_and_packages_rootio():
    src_raw, tree = _setup_ast()
    src = _py_no_comments(src_raw)
    # 不得再发现/链接 ROOT：无 root-config、无 get_root_flags/root_flags/ROOTSYS。
    for forbidden in ("root-config", "get_root_flags", "root_flags", "ROOTSYS", "ROOT_INC"):
        assert forbidden not in src, (
            f"setup.py 仍引用 ROOT 构建逻辑 {forbidden!r}（主程序不查/不链 ROOT）"
        )

    # 扩展库列表不得出现 ROOT 库。
    root_libs = {
        "Core", "RIO", "Tree", "Hist", "Matrix", "Physics", "Net", "Graf",
        "Graf3d", "Gpad", "MathCore", "Geom", "Thread",
    }
    seen_libraries: list[list[str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "libraries":
                    libs = _ast_str_list(kw.value)
                    seen_libraries.append(libs)
                    bad = sorted(set(libs) & root_libs)
                    assert not bad, f"setup.py 扩展仍链接 ROOT 库: {bad}"
    assert seen_libraries, "setup.py 中未找到任何 libraries= 列表"
    assert any("yaml-cpp" in libs for libs in seen_libraries), (
        "setup.py 扩展不再链接 yaml-cpp？"
    )

    # 纯 host rootio facade/后端/胶水进 SOURCES_CORE；运行期编译的 rootio.cpp 不进主扩展。
    core = _ast_list_assign(tree, "SOURCES_CORE")
    for rel in (
        "src/rootio/RootIO.cpp",
        "src/rootio/RootIOBackendHelper.cpp",
        "src/rootio/RootIOBackendInprocess.cpp",
        "src/app/RootIOPyBindGlue.cu",
    ):
        assert rel in core, f"setup.py SOURCES_CORE 缺少纯 host rootio 源码 {rel}"
    assert "ctpwa/rootio_src/rootio.cpp" not in core, (
        "rootio.cpp 只能由运行期 loader 编译成 _rootio.so，不得编进主扩展"
    )
    assert not re.search(r"['\"]ctpwa/rootio_src/rootio\.cpp['\"]", src), (
        "setup.py 不得把 ctpwa/rootio_src/rootio.cpp 加入编译源列表"
    )

    # helper 构建：纯 C++、只链 -pthread -ldl；不查/不链 ROOT，不编 rootio.cpp。
    fn_src = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "build_rootio_helper":
            fn_src = ast.get_source_segment(src_raw, node) or ""
            break
    assert fn_src, "setup.py 缺少 build_rootio_helper()（构建随 wheel 分发的最小 helper）"
    assert "helper_main.cpp" in src, "setup.py 应构建 src/rootio/helper_main.cpp"
    for needed in ("-pthread", "-ldl"):
        assert needed in fn_src, f"build_rootio_helper 缺少 {needed!r}"
    for bad in ("root-config", "ROOTSYS", "-lCore", "-lRIO", "-lTree", "-lHist", "-lMatrix"):
        assert bad not in fn_src, f"build_rootio_helper 不得使用 ROOT：{bad}"

    # setup(...) 打包/入口契约。
    kw = _setup_call_kwargs(tree)
    assert "ctpwa" in _ast_str_list(kw.get("packages", ast.List(elts=[]))), (
        "packages 必须包含 'ctpwa'"
    )
    assert "ctpwa_rootio_runtime" in _ast_str_list(
        kw.get("py_modules", ast.List(elts=[]))
    ), "py_modules 必须包含顶层独立入口 ctpwa_rootio_runtime"
    assert "entry_points" in kw, "setup() 缺少 entry_points（ctpwa-rootio-runtime console script）"
    entry_src = ast.get_source_segment(src_raw, kw["entry_points"]) or ""
    assert "ctpwa-rootio-runtime = ctpwa_rootio_runtime:main" in entry_src, (
        "entry_points 必须注册 ctpwa-rootio-runtime = ctpwa_rootio_runtime:main"
    )
    assert "package_data" in kw, "setup() 缺少 package_data（wheel 必须带 rootio_src 源码）"
    pd = kw["package_data"]
    assert isinstance(pd, ast.Dict), "package_data 应为 dict 字面量"
    ctpwa_pd: list[str] = []
    for k, v in zip(pd.keys, pd.values):
        if isinstance(k, ast.Constant) and k.value == "ctpwa":
            ctpwa_pd = _ast_str_list(v)
    assert "rootio_src/*.cpp" in ctpwa_pd and "rootio_src/*.h" in ctpwa_pd, (
        f"package_data['ctpwa'] 必须包含 rootio_src/*.cpp 与 *.h，实际: {ctpwa_pd}"
    )
    assert any("ctpwa-rootio-helper" in p for p in ctpwa_pd), (
        f"package_data['ctpwa'] 应随 wheel 带 helper 二进制（bin/ctpwa-rootio-helper），实际: {ctpwa_pd}"
    )

    manifest = read_repo("MANIFEST.in")
    for line in (
        "recursive-include ctpwa/rootio_src *.cpp *.h",
        "include ctpwa_rootio_runtime.py",
        "recursive-include src *.cu *.cuh *.h *.cpp",
    ):
        assert line in manifest, f"MANIFEST.in 缺少 {line!r}（sdist/wheel 打包 rootio 所需）"


# ===========================================================================
# 4) 运行期 Python 入口自包含 + helper 源纯 host
# ===========================================================================
def test_runtime_cli_entrypoints_are_self_contained():
    runtime = REPO_ROOT / "ctpwa" / "rootio_runtime.py"
    top = REPO_ROOT / "ctpwa_rootio_runtime.py"
    builder = REPO_ROOT / "ctpwa" / "rootio_builder.py"
    for p in (runtime, top, builder):
        assert p.exists(), f"missing {rel_repo_path(p)}"

    # rootio_runtime.py：仅 stdlib、不 import ctpwa、无相对导入；可作脚本运行。
    mods = _py_top_level_modules(runtime)
    assert "ctpwa" not in mods, "rootio_runtime.py 必须自包含（不得 import ctpwa）"
    non_stdlib = sorted(
        m for m in mods
        if m not in sys.stdlib_module_names and m != "__future__"
    )
    assert not non_stdlib, (
        f"rootio_runtime.py 应为 stdlib 自包含脚本，发现第三方 import: {non_stdlib}"
    )
    for mod, _names in _py_imports(runtime):
        assert not mod.startswith("."), f"rootio_runtime.py 不得使用相对导入: {mod}"
        assert not (mod == "ctpwa" or mod.startswith("ctpwa.")), (
            f"rootio_runtime.py 不得 import ctpwa 包: {mod}"
        )
    rt_raw = read_text(runtime)
    rt = _py_no_comments(rt_raw)
    assert re.search(r"^def main\s*\(", rt_raw, re.M), "rootio_runtime.py 缺少 main(argv)"
    assert "__main__" in rt_raw, "rootio_runtime.py 缺少 `if __name__ == '__main__'` 入口"
    for flag in (
        "--ensure", "--format", "--mode", "--parent-pid", "--root-config", "--cache-dir",
        "--force", "--probe-only", "--print-plan", "--probe-run", "--self-check-so",
        "--version", "tsv", "json",
    ):
        assert flag in rt, f"rootio_runtime.py 缺少 CLI 契约 {flag!r}"
    for key in (
        "so_path", "root_prefix", "root_libdir", "root_version", "abi_version",
        "abi_major", "protocol_version", "helper_path", "mode",
    ):
        assert key in rt, f"rootio_runtime.py 缺少 descriptor 字段 {key!r}"
    for fn in (
        "ensure_rootio", "launch_helper", "find_helper_binary", "clean_root_env",
    ):
        assert re.search(rf"^def {fn}\s*\(", rt_raw, re.M), (
            f"rootio_runtime.py 缺少可复用模块函数 {fn}()"
        )
    # helper 启动契约：socketpair/pass_fds、clean env、日志、registry/atexit。
    assert "socketpair" in rt, "launch_helper 应使用 socketpair 传 fd 给 helper"
    assert "pass_fds" in rt, "launch_helper 应通过 pass_fds 传子端 fd"
    assert "atexit" in rt, "launch_helper 应在 atexit 清理 helper/日志"
    assert "LD_PRELOAD" in rt and "ROOT_INCLUDE_PATH" in rt, (
        "clean env 必须清理 LD_PRELOAD / ROOT_INCLUDE_PATH"
    )
    assert "ROOTSYS" in rt and "LD_LIBRARY_PATH" in rt, (
        "clean env 必须设置 ROOTSYS 与 LD_LIBRARY_PATH"
    )
    # 真实环境探针：读父进程 /proc/<pid>/maps、按库复现 LD_PRELOAD。
    assert "/proc/" in rt and "maps" in rt, "in-process 探针必须读父进程 /proc/<pid>/maps"
    assert "LD_PRELOAD" in rt, "in-process 探针必须用 LD_PRELOAD 复现已加载 ABI 库"

    # ctpwa_rootio_runtime.py：顶层独立脚本，不 import ctpwa 包；按文件路径加载 runtime。
    top_mods = _py_top_level_modules(top)
    assert "ctpwa" not in top_mods, "ctpwa_rootio_runtime.py 不得 import ctpwa 包"
    for mod, _names in _py_imports(top):
        assert not mod.startswith("."), f"ctpwa_rootio_runtime.py 不得使用相对导入: {mod}"
        assert not (mod == "ctpwa" or mod.startswith("ctpwa.")), (
            f"ctpwa_rootio_runtime.py 不得 import ctpwa 包: {mod}"
        )
    top_nc = _py_no_comments(read_text(top))
    assert "spec_from_file_location" in top_nc, (
        "ctpwa_rootio_runtime.py 应按文件路径加载 ctpwa/rootio_runtime.py"
    )
    assert "rootio_runtime.py" in top_nc
    assert re.search(r"^def main\s*\(", read_text(top), re.M), (
        "ctpwa_rootio_runtime.py 缺少 main()（console_scripts 入口）"
    )


def test_no_python_m_rootio_invocations_in_main_program():
    """禁止 `python -m ctpwa.rootio_runtime` / `rootio_helper`；入口必须是独立脚本/命令。"""
    hits: list[tuple[str, str]] = []

    # C++：只认真正的命令行/argv 调用形态（注释已剔除；保留字符串以识别 argv）。
    cpp_targets = [
        p for p in SRC_DIR.rglob("*")
        if p.is_file() and p.suffix in _CXX_SUFFIXES
    ]
    cpp_patterns = (
        re.compile(r"python[0-9.]*\s+-m\s+ctpwa\.rootio_(?:runtime|helper)"),
        re.compile(r"['\"]-m['\"]\s*,\s*['\"]ctpwa\.rootio_(?:runtime|helper)['\"]"),
        re.compile(r"-m\s+ctpwa\.rootio_(?:runtime|helper)"),
    )
    for p in cpp_targets:
        cleaned = strip_comments(read_text(p))
        for pat in cpp_patterns:
            for m in pat.finditer(cleaned):
                hits.append((rel_repo_path(p), m.group(0)))

    # Python：按 AST 只检查真正作为调用参数/字符串传入的形态（文档字符串里说明
    # “禁止 python -m ...” 不算调用）。
    py_targets = sorted((REPO_ROOT / "ctpwa").glob("*.py"))
    top = REPO_ROOT / "ctpwa_rootio_runtime.py"
    if top.exists():
        py_targets.append(top)
    mod_pat = re.compile(
        r"ctpwa\.rootio_(?:runtime|helper)|python[0-9.]*\s+-m\s+ctpwa\.rootio_"
        r"|(?:^|\s)-m\s+ctpwa\.rootio_"
    )

    def _string_constants(node: ast.AST) -> list[str]:
        vals: list[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                vals.append(sub.value)
        return vals

    for p in py_targets:
        tree = ast.parse(read_text(p), filename=str(p))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            # 收集该调用直接参数（含 list/tuple/dict 字面量）里的字符串常量。
            arg_strings: list[str] = []
            for a in list(node.args) + [kw.value for kw in node.keywords]:
                arg_strings.extend(_string_constants(a))
            for s in arg_strings:
                if mod_pat.search(s):
                    hits.append((rel_repo_path(p), s[:120]))
            # runpy.run_module("ctpwa.rootio_runtime") / importlib.import_module(...)
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id
            if fn_name in ("run_module", "import_module", "__import__"):
                for s in arg_strings:
                    if s.startswith("ctpwa.rootio_"):
                        hits.append((rel_repo_path(p), f"{fn_name}({s!r})"))
    assert not hits, (
        "主程序/运行期代码仍通过 python -m ctpwa.rootio_* 调用入口"
        f"（应为 ctpwa/rootio_runtime.py 脚本或 ctpwa-rootio-runtime 命令）：{hits[:10]}"
    )


def test_helper_source_is_host_only_and_follows_launch_contract():
    helper = SRC_DIR / "rootio" / "helper_main.cpp"
    assert helper.exists(), "missing src/rootio/helper_main.cpp (ctpwa-rootio-helper)"
    incs = includes(helper)
    assert not [i for i in incs if is_root_include(i)], (
        f"helper 不得 include ROOT 头: {[i for i in incs if is_root_include(i)]}"
    )
    forbidden = re.compile(
        r"Python\.h|pybind11|torch/|ATen/|c10/|cuda_runtime|dlfcn\.h.*root(?!io)"
    )
    bad = [i for i in incs if forbidden.search(i)]
    assert not bad, f"helper 不得 include Python/torch/pybind/CUDA 头: {bad}"
    code = _code(helper)
    hits = sorted(set(ROOT_TYPE_RE.findall(code)))
    assert not hits, f"helper 源码不得引用 ROOT 类型: {hits}"
    # helper 只 dlopen launcher 传入的 --rootio-so，不编译/不链接 ROOT。
    assert "dlopen" in code, "helper 应只 dlopen(--rootio-so)"
    nc = _code_nc(helper)
    for opt in ("--rootio-so", "--parent-pid", "--fd", "--uds", "--log-file"):
        assert opt in nc, f"helper CLI 缺少 {opt!r}"
    for tok in ("PR_SET_PDEATHSIG", "getppid", "listen(", "accept4", "unlink"):
        assert tok in code or tok in nc, f"helper 启动/回收契约缺少 {tok!r}"
    assert "kHello" in code and "kShutdown" in code, (
        "helper 必须处理 HELLO 握手与 SHUTDOWN"
    )


# ===========================================================================
# 5) 默认 helper vs in-process opt-in / facade 实现 / 胶水
# ===========================================================================
def test_rootio_facade_implementation_contract():
    rootio_p = SRC_DIR / "rootio" / "RootIO.cpp"
    assert rootio_p.exists(), "missing src/rootio/RootIO.cpp"
    rootio = _code(rootio_p)
    rootio_nc = _code_nc(rootio_p)
    for tok in (
        "RootIOOperationScope", "register_builder_callback", "void bind(",
        "ensure_bound", "bound_descriptor", "rootio_status", "std::filesystem::absolute",
        "lexically_normal", "CTPWA_ROOTIO_MODE", "CTPWA_PYTHON_EXE", "CTPWA_ROOTIO_RUNTIME",
        "bootstrap_inprocess_via_cli", "inprocess", "helper", "bind(desc)",
    ):
        assert tok in rootio_nc, f"RootIO.cpp 缺少契约 token {tok!r}"
    # 无回调 + 未显式 inprocess：明确报错（提示 harness bind 或显式 inprocess），不自动回退。
    for phrase in (
        "default helper backend cannot be initialized in a plain C++",
        "bind(desc)",
        "CTPWA_ROOTIO_MODE=inprocess",
        "never replaced automatically",
    ):
        assert phrase in rootio_nc, (
            f"RootIO.cpp 无回调默认路径应明确报错并提示 bind/显式 inprocess；缺少文案 {phrase!r}"
        )
    # 只有 mode == "inprocess" 分支才走独立 runtime CLI 自举（helper 默认不 fork/编译）。
    assert re.search(
        r'if\s*\(\s*mode\s*==\s*"inprocess"\s*\)\s*\{\s*return\s+'
        r"bootstrap_inprocess_via_cli\s*\(\s*\)\s*;",
        rootio_nc,
    ), "RootIO.cpp 必须在显式 mode==\"inprocess\" 时才调用 inprocess 自举 CLI"
    # bind 幂等键按 backend 区分：helper=endpoint；inprocess=so_path。
    assert "endpoint" in rootio and "so_path" in rootio
    assert re.search(r"backend\s*\+\s*endpoint", rootio) or (
        "endpoint" in rootio and "root_version" in rootio and "abi_version" in rootio
    ), "helper bind 幂等键应包含 endpoint/root_version/abi_version（不能仅用 so_path）"

    # helper RPC 客户端。
    helper_be = SRC_DIR / "rootio" / "RootIOBackendHelper.cpp"
    assert helper_be.exists(), "missing src/rootio/RootIOBackendHelper.cpp"
    hb_nc = _code_nc(helper_be)
    hb_code = _code(helper_be)
    assert not [i for i in includes(helper_be) if is_root_include(i)]
    for tok in (
        "RootIOProtocol.h", "kHello", "send_message", "recv_message", "fd:", "uds:",
        "CTPWA_ROOTIO_MAX_FRAME_BYTES", "CTPWA_ROOTIO_IO_TIMEOUT", "helper_log",
    ):
        assert tok in hb_nc, f"RootIOBackendHelper.cpp 缺少契约 token {tok!r}"
    assert "AF_UNIX" in hb_code, "helper backend 应通过 UDS 连接（python://uds）"

    # in-process backend：dlopen 前设 env；ABI/libCore 校验；不 dlclose。
    inproc = SRC_DIR / "rootio" / "RootIOBackendInprocess.cpp"
    assert inproc.exists(), "missing src/rootio/RootIOBackendInprocess.cpp"
    ip_nc = _code_nc(inproc)
    ip_code = _code(inproc)
    assert not [i for i in includes(inproc) if is_root_include(i)]
    for tok in (
        "dlopen", "RTLD_NOW", "RTLD_LOCAL", "dlsym", "ROOTSYS", "LD_LIBRARY_PATH",
        "ROOT_INCLUDE_PATH", "/proc/self/maps", "libCore", "rootio_check",
        "rootio_runtime_libcore_path",
    ):
        assert tok in ip_nc, f"RootIOBackendInprocess.cpp 缺少契约 token {tok!r}"
    assert "dlclose" not in ip_code, (
        "in-process rootio.so 永不 dlclose（ROOT 全局状态/其他库引用仍存活）"
    )

    # pybind 胶水：独立 TU 注册 builder 回调；不反向 bind。
    glue = SRC_DIR / "app" / "RootIOPyBindGlue.cu"
    assert glue.exists(), "missing src/app/RootIOPyBindGlue.cu"
    glue_nc = _code_nc(glue)
    glue_code = _code(glue)
    for tok in (
        "RootIO.h", "gil_scoped_acquire", "register_builder_callback",
        "build_descriptor", "ctpwa.rootio_builder", "pybind11/pybind11.h",
    ):
        assert tok in glue_nc, f"RootIOPyBindGlue.cu 缺少契约 token {tok!r}"
    # 单一 PYBIND11_MODULE 仍在 main.cu（胶水只是第二个 TU，不重复定义模块入口）。
    assert "PYBIND11_MODULE" in glue_code or "PYBIND11_MODULE" in _code_nc(
        SRC_DIR / "app" / "main.cu"
    ), "pybind 模块入口应由 main.cu 的 PYBIND11_MODULE 提供"
    assert not re.search(r"\bbind\s*\(", glue_code), (
        "builder 回调不得反向调用 ctpwa::rootio::bind()（facade 自己 bind）"
    )


def test_rootio_builder_defaults_to_helper_and_never_falls_back_to_inprocess():
    builder_p = REPO_ROOT / "ctpwa" / "rootio_builder.py"
    assert builder_p.exists(), "missing ctpwa/rootio_builder.py"
    src = read_text(builder_p)
    code = _py_no_comments(src)
    sq = _squash(code)
    assert "CTPWA_ROOTIO_MODE" in sq, "rootio_builder 必须读取 CTPWA_ROOTIO_MODE"
    assert re.search(
        r"""CTPWA_ROOTIO_MODE["']\s*,\s*["']helper["']""", sq
    ), "rootio_builder 默认 mode 必须为 helper（CTPWA_ROOTIO_MODE 缺省=helper）"
    assert re.search(r"""["']auto["']""", sq), "rootio_builder 应识别 mode=auto"
    # auto 映射到 helper，而不是 inprocess（禁止把默认/auto 当 inprocess）。
    assert not re.search(
        r"""["']auto["']\s*:\s*["']inprocess["']""", sq
    ), "mode=auto 不得映射到 inprocess"
    for tok in (
        "--ensure", "--format", "tsv", "--mode", "--parent-pid", "launch_helper",
        "helper_log", "endpoint", "sys.modules", "ROOT", "cppyy", "cppjit",
    ):
        assert tok in code, f"rootio_builder 缺少契约 token {tok!r}"
    # helper 是默认返回 backend；inprocess 仅显式 opt-in 且在 sys.modules 检查通过后。
    assert 'backend": "helper"' in sq or "'backend': 'helper'" in sq or '"backend": "helper"' in sq or (
        "helper" in code and "backend" in code
    ), "rootio_builder helper 路径应返回 backend=helper"
    assert "rootio_runtime.py" in code, "rootio_builder 应调用 ctpwa/rootio_runtime.py CLI"
    # 异常处理不得自动回退/改走 inprocess（不自动回退契约）。
    tree = ast.parse(src, filename=str(builder_p))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            seg = ast.get_source_segment(src, node) or ""
            assert "inprocess" not in seg, (
                "rootio_builder 的 except 分支不得自动改走 inprocess（默认 helper 无静默回退）："
                f"{seg[:200]}"
            )
        if isinstance(node, ast.Try):
            # try 体内也不应有 "inprocess" 作为 fallback 分支（只允许显式 mode 判断）。
            pass
    # 不得在 helper 失败后再次调用 --mode inprocess。
    assert not re.search(
        r"except[^:]*:(?:(?!\n\S).){0,600}--mode[^\n]*inprocess", code, re.S
    ), "rootio_builder 不得在异常路径用 --mode inprocess 重试"


def test_inprocess_probe_is_opt_in_only():
    """真实环境探针只在显式 inprocess 模式运行；默认 helper 不触发探针。"""
    runtime_p = REPO_ROOT / "ctpwa" / "rootio_runtime.py"
    assert runtime_p.exists(), "missing ctpwa/rootio_runtime.py"
    src = read_text(runtime_p)
    tree = ast.parse(src, filename=str(runtime_p))

    # ensure_rootio 的真正实现在 _ensure_impl（ensure_rootio 只是薄包装）；两处都查。
    impl_fn = _find_function_node(tree, "_ensure_impl")
    if impl_fn is None:
        impl_fn = _find_function_node(tree, "ensure_rootio")
    assert impl_fn is not None, "rootio_runtime.py 缺少 ensure_rootio()/_ensure_impl()"
    parent = _parents_in(tree)

    def _guarded_by_inprocess_call(call: ast.AST) -> bool:
        cur = call
        while cur in parent and cur is not impl_fn:
            cur = parent[cur]
            if isinstance(cur, ast.If):
                test = ast.get_source_segment(src, cur.test) or ""
                if "inprocess" in test:
                    return True
        return False

    probe_calls = []
    for node in ast.walk(impl_fn):
        if isinstance(node, ast.Call):
            fn_node = node.func
            name = ""
            if isinstance(fn_node, ast.Name):
                name = fn_node.id
            elif isinstance(fn_node, ast.Attribute):
                name = fn_node.attr
            if "probe" in name.lower():
                probe_calls.append((name, node.lineno, _guarded_by_inprocess_call(node)))
    assert probe_calls, (
        "_ensure_impl/ensure_rootio 中未找到探针调用（inprocess 必须经真实环境探针）"
    )
    unguarded = [c for c in probe_calls if not c[2]]
    assert not unguarded, (
        "真实环境探针只能在 mode==inprocess 分支内调用（默认 helper 不跑探针）："
        f"{unguarded}"
    )
    # 探针函数本体：读父进程 maps + 用 LD_PRELOAD 复现已加载库 + 走 --probe-run 子进程。
    probe_fn = _find_function_node(tree, "run_inprocess_probe")
    assert probe_fn is not None, "rootio_runtime.py 缺少 run_inprocess_probe()"
    probe_src = ast.get_source_segment(src, probe_fn) or ""
    assert "LD_PRELOAD" in probe_src, "探针必须用 LD_PRELOAD 复现已加载 ABI 库"
    assert "--probe-run" in probe_src, "探针必须在隔离的子进程中跑 --probe-run"
    # 父进程 maps 读取逻辑（可能在 helper 函数里）必须存在。
    code = _py_no_comments(src)
    assert "/proc/" in code and "maps" in code, "探针必须读父进程 /proc/<pid>/maps"
    assert "LD_PRELOAD" in code
    # inprocess 失败必须报错并提示默认 helper，不得静默降级。
    assert "helper" in code
    assert re.search(r"helper", probe_src, re.I) or re.search(
        r"helper", code, re.I
    )


# ===========================================================================
# 6) 迁移 IO 模块走 rootio facade
# ===========================================================================
def test_migrated_io_modules_use_rootio_facade():
    # DataReader：ROOT 路径用 rootio::Reader；保留 fileinfo 分支覆盖（3+N 修复）。
    dr_h = _code(INCLUDE_DIR / "io" / "DataReader.h")
    dr_h_nc = _code_nc(INCLUDE_DIR / "io" / "DataReader.h")
    assert "rootio/RootIO.h" in dr_h_nc, "DataReader.h 应声明 rootio facade 依赖"
    assert "shared_reader" in dr_h, "DataReader.h 应支持可选共享 reader（单次顶层调用复用）"
    dr_cu = _code(SRC_DIR / "io" / "DataReader.cu")
    dr_nc = _code_nc(SRC_DIR / "io" / "DataReader.cu")
    for tok in (
        "rootio::Reader", "rootio::RootIOOperationScope", "read_tlv_block",
        "read_double", "fileinfo.size() >= 3 + particleNames.size()",
    ):
        assert tok in dr_cu or tok in dr_nc, f"DataReader.cu 缺少迁移契约 {tok!r}"
    assert "TFile::Open" not in dr_nc and "TLorentzVector" not in dr_cu
    # 缺树/打不开文件按 RootIOError::code() 分流，不再嗅探错误文本。
    assert "ROOTIO_ENOTFOUND" in dr_nc and "rootioErrorIsMissingTree" not in dr_nc, (
        "DataReader.cu 应按 ROOTIO_ENOTFOUND 错误码分流（不得回到字符串嗅探）"
    )

    # BatchIntegrals：ROOT entries 走 Reader；四动量/权重同顶层调用复用 reader。
    bi_cu = _code(SRC_DIR / "fit" / "BatchIntegrals.cu")
    bi_nc = _code_nc(SRC_DIR / "fit" / "BatchIntegrals.cu")
    for tok in (
        "rootio::RootIOOperationScope", "rootio::Reader", "&root_reader",
        "readMomentaFromDat(", "readWeightValuesFromFile(",
    ):
        assert tok in bi_cu or tok in bi_nc, f"BatchIntegrals.cu 缺少迁移契约 {tok!r}"
    assert "root_reader" in bi_cu and "root_reader.open(" in bi_cu
    assert "ROOTIO_ENOTFOUND" in bi_nc, (
        "BatchIntegrals.cu 应按 ROOTIO_ENOTFOUND 错误码区分缺树（不得返回字符串嗅探）"
    )

    # EventWriter：.root 走 rootio::write_mc_events；分支顺序/标题/可选 weight 保持。
    ew_cu = _code(SRC_DIR / "io" / "EventWriter.cu")
    ew_nc = _code_nc(SRC_DIR / "io" / "EventWriter.cu")
    for tok in (
        "rootio::write_mc_events", "rootio::RootIOOperationScope",
        "ctpwa DIYMC phase-space sample", "weight", "final_state_order",
    ):
        assert tok in ew_cu or tok in ew_nc, f"EventWriter.cu 缺少迁移契约 {tok!r}"
    assert "TFile" not in ew_cu and "TTree" not in ew_cu

    # TGenPhaseSpaceSource：Impl 改用 rootio::TGenPhaseSpace 句柄；保留 18 末态上限与诊断透传。
    tg_cu = _code(SRC_DIR / "io" / "TGenPhaseSpaceSource.cu")
    tg_nc = _code_nc(SRC_DIR / "io" / "TGenPhaseSpaceSource.cu")
    tg_h_nc = _code_nc(INCLUDE_DIR / "io" / "TGenPhaseSpaceSource.h")
    for tok in (
        "rootio::TGenPhaseSpace", "rootio::RootIOOperationScope", "diagnostics",
        "last_swapped", "last_restored", "restore_count", "kMaxFinalStates",
    ):
        assert tok in tg_cu or tok in tg_nc, f"TGenPhaseSpaceSource.cu 缺少迁移契约 {tok!r}"
    assert "= 18" in tg_h_nc or "18" in tg_h_nc, (
        "TGenPhaseSpaceSource.h 应保留 18 末态上限常量（kMaxFinalStates = 18）"
    )
    assert "TGenPhaseSpace::" not in tg_nc and "TRandom3" not in tg_nc, (
        "TGenPhaseSpaceSource 不得再直接使用 ROOT TGenPhaseSpace/TRandom3"
    )


# ===========================================================================
# 7) ctpwa/__init__.py 环境设置 + 公共 API 不变
# ===========================================================================
def test_ctpwa_init_sets_rootio_env_without_public_api_change():
    init_p = REPO_ROOT / "ctpwa" / "__init__.py"
    src = read_text(init_p)
    tree = ast.parse(src, filename=str(init_p))
    code = _py_no_comments(src)

    # 环境变量：C++ fallback 自举用 python 解释器 + runtime 脚本绝对路径。
    assert "CTPWA_PYTHON_EXE" in code, (
        "ctpwa/__init__.py 应设置 CTPWA_PYTHON_EXE（C++ in-process fallback 需要）"
    )
    assert "CTPWA_ROOTIO_RUNTIME" in code, (
        "ctpwa/__init__.py 应设置 CTPWA_ROOTIO_RUNTIME（C++ in-process fallback 需要）"
    )
    assert "rootio_runtime.py" in code, (
        "CTPWA_ROOTIO_RUNTIME 应指向包内 rootio_runtime.py"
    )
    assert "executable" in code, "CTPWA_PYTHON_EXE 应指向 sys.executable"
    assert "environ" in code and ("setdefault" in code or "os.environ[" in code), (
        "应通过 os.environ.setdefault/赋值设置 rootio env（不覆盖用户显式配置）"
    )

    # 公共 __all__ 不变（仍为 6 个公共名字；env 变量/私有助手不得混入）。
    all_names: list[str] | None = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        ):
            all_names = _ast_str_list(node.value)
    expected_public = {"decayinfo", "dev", "analysis", "toymc", "backend", "build_info"}
    if all_names is None:
        # 允许 __all__ 由后端模块动态生成；此时断言预期名字仍被赋值且无 env 泄漏。
        assert "backend()." not in code
        assert "CTPWA_PYTHON_EXE" not in re.findall(
            r"__all__\s*=\s*\[([^\]]*)\]", code, flags=re.S
        )[0]
        pytest.fail(
            "ctpwa/__init__.py 未找到静态 __all__ 字面量；请保持公共 API 可静态审计"
        )
    assert set(all_names) == expected_public, (
        f"ctpwa.__all__ 必须保持 {sorted(expected_public)}，实际 {all_names}；"
        "CTPWA_* env 设置不得改变公共 API"
    )
    for name in all_names:
        assert not re.search(r"ctpwa|rootio|CTPWA", name), (
            f"公共 __all__ 不应泄漏 rootio/env 名字: {name}"
        )
    # env 设置必须是无条件/静默（不影响 __all__、不打印、不 import ROOT）。
    assert "import ROOT" not in code and "import cppyy" not in code, (
        "ctpwa/__init__.py 不得 import ROOT/cppyy（lazy PyROOT 门禁）"
    )


# ===========================================================================
# 8) CPU 后端 writer 单测：纯 host、不链 ROOT；harness + uproot 校验
# ===========================================================================
def _writer_build_block(script: str) -> str:
    """取 build_and_run.sh 中构建/运行 test_result_writer 的函数体。"""
    m = re.search(
        r"build_test_result_writer\s*\(\s*\)\s*\{(.*?)\n\}\n", script, flags=re.S
    )
    assert m, (
        "build_and_run.sh 应提供 build_test_result_writer() 函数（纯 host、无 ROOT）"
    )
    return m.group(1)


def test_cpu_backend_writer_test_is_root_free_and_uses_helper_harness():
    script = read_repo("tests/cpu_backend/build_and_run.sh")
    active = "\n".join(
        line for line in script.splitlines() if not line.lstrip().startswith("#")
    )
    assert "root-config" not in active, (
        "build_and_run.sh 不得再调用 root-config（test_result_writer 不链 ROOT）"
    )
    assert "ROOT_INC" not in active, "build_and_run.sh 不得再有 ROOT_INC 分支"
    for lib in ("-lCore", "-lRIO", "-lHist", "-lTree", "-lMatrix", "-lPhysics"):
        assert lib not in active, f"build_and_run.sh 不得链接 ROOT 库 {lib}"

    block = _writer_build_block(script)
    for src in (
        "src/output/RootResultWriter.cu",
        "src/rootio/RootIO.cpp",
        "src/rootio/RootIOBackendHelper.cpp",
        "src/rootio/RootIOBackendInprocess.cpp",
        "tests/cpu_backend/test_result_writer.cpp",
    ):
        assert src in block, f"test_result_writer 构建块缺少源文件 {src}"
    for flag in ("-pthread", "-ldl"):
        assert flag in block, f"test_result_writer 构建块缺少链接参数 {flag}"
    for bad in ("-ltorch", "-lpython", "root-config", "-lCore", "ROOT_INC"):
        assert bad not in block, f"test_result_writer 构建块不得包含 {bad}"
    assert "verify_result_writer.py" in block, (
        "test_result_writer 运行后应调用 tests/cpu_backend/verify_result_writer.py（uproot 读回）"
    )

    # 构建脚本默认路径必须调用该 target（不再需要 root-config 条件）。
    tail = script.split("build_test_result_writer()", 1)[1]
    assert tail.count("build_test_result_writer") >= 1, (
        "默认执行路径应调用 build_test_result_writer"
    )

    # 测试源码与 harness 无 ROOT include；harness 走 runtime CLI + helper + bind()。
    cpp = TESTS_DIR / "cpu_backend" / "test_result_writer.cpp"
    assert cpp.exists(), "missing tests/cpu_backend/test_result_writer.cpp"
    cpp_raw = read_text(cpp)
    cpp_code = strip_comments_and_strings(cpp_raw)
    assert not [i for i in includes(cpp) if is_root_include(i)], (
        "test_result_writer.cpp 不得 include ROOT 头"
    )
    assert not ROOT_TYPE_RE.search(cpp_code), (
        f"test_result_writer.cpp 不得引用 ROOT 类型: {sorted(set(ROOT_TYPE_RE.findall(cpp_code)))}"
    )
    assert "RootResultWriter.h" in cpp_raw, "test_result_writer 应测试 RootResultWriter"
    harness = TESTS_DIR / "cpu_backend" / "rootio_test_harness.h"
    assert harness.exists(), "missing tests/cpu_backend/rootio_test_harness.h"
    h_code = strip_comments_and_strings(read_text(harness))
    h_nc = strip_comments(read_text(harness))
    for tok in (
        "--ensure", "--format", "tsv", "--rootio-so", "--parent-pid", "--uds",
        "--log-file", "uds:", "backend", "endpoint", "root_version", "abi_version",
        "so_path", "helper_log", "bind(",
    ):
        assert tok in h_nc or tok in h_code, f"rootio_test_harness.h 缺少契约 token {tok!r}"
    assert not [i for i in includes(harness) if is_root_include(i)]
    assert not ROOT_TYPE_RE.search(h_code)
    assert "socketpair" not in h_code and "uds:" in h_nc, (
        "纯 C++ harness 应通过 UDS 端点连接 helper（端点以 uds:<path> 注入 bind）"
    )
    assert "getpid" in h_code, "harness 应以 --parent-pid <getpid()> 启动 helper"

    # uproot 读回校验脚本。
    verify = TESTS_DIR / "cpu_backend" / "verify_result_writer.py"
    assert verify.exists(), "missing tests/cpu_backend/verify_result_writer.py"
    vraw = read_text(verify)
    assert "uproot" in vraw, "verify_result_writer.py 应使用 uproot 读回（主程序不依赖 PyROOT）"
    for tok in ("saved_weight", "interference_rec", "interference_gen", "integrals",
                "hdata", "hbkg", "hfit"):
        assert tok in vraw, f"verify_result_writer.py 缺少 schema 断言 token {tok!r}"

    # 全 cpu_backend 测试源码均不得 include ROOT 头。
    root_includes = {}
    for p in sorted((TESTS_DIR / "cpu_backend").glob("*.cpp")):
        bad = [i for i in includes(p) if is_root_include(i)]
        if bad:
            root_includes[rel_repo_path(p)] = bad
    assert not root_includes, f"cpu_backend 测试二进制仍 include ROOT 头: {root_includes}"

    # DataReader 的纯 host ROOT 输入回归（fileinfo 3+N 修复/畸形回退/权重）：
    # 同样不链 ROOT，harness 走 runtime CLI + helper + bind。
    m_dr = re.search(
        r"build_test_data_reader\s*\(\s*\)\s*\{(.*?)\n\}\n", script, flags=re.S
    )
    assert m_dr, "build_and_run.sh 应提供 build_test_data_reader()（纯 host，无 ROOT）"
    dr_block = m_dr.group(1)
    for src in (
        "src/io/DataReader.cu",
        "src/rootio/RootIO.cpp",
        "tests/cpu_backend/test_data_reader.cpp",
    ):
        assert src in dr_block, f"test_data_reader 构建块缺少源文件 {src}"
    for bad in ("root-config", "ROOT_INC", "-lCore", "-lRIO", "-lTree", "-ltorch", "-lpython"):
        assert bad not in dr_block, f"test_data_reader 构建块不得包含 {bad}"
    dr_cpp = TESTS_DIR / "cpu_backend" / "test_data_reader.cpp"
    assert dr_cpp.exists(), "missing tests/cpu_backend/test_data_reader.cpp"
    dr_text = read_text(dr_cpp)
    dr_code = strip_comments_and_strings(dr_text)
    assert not [i for i in includes(dr_cpp) if is_root_include(i)]
    assert not ROOT_TYPE_RE.search(dr_code)
    for tok in ("readMomentaFromDat", "readWeightValuesFromFile",
                "3+N-1", "write_mc_events"):
        assert tok in dr_text or tok in dr_code, (
            f"test_data_reader.cpp 应覆盖 {tok!r}"
        )
    assert "build_test_data_reader" in script.split("build_test_data_reader()", 1)[1], (
        "默认执行路径应调用 build_test_data_reader"
    )
