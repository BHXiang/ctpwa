"""M2 Phase 2B (G2B) static architecture contracts: state layer, runtime, output boundary.

Host-only: these tests only read source files (plus a cheap ``import ctpwa`` for
public-namespace checks); they do not build, initialize analyses, read data or
touch the GPU.  Behavioral acceptance lives in ``test_state_interleaving.py``,
``test_m2_state_protocol.py`` and ``test_m2_write_interf.py``.

Contracts audited here (ARCHITECTURE_REFACTOR_PLAN.md §5 Phase 2B / G2B;
doc/architecture-m2-phase2b-design.md §1.3, §2, §3.2-§3.5, §4):

  1. Public namespace: ``ctpwa`` does not export ``AnalysisState``,
     ``FitSnapshot``, ``EventData``, ``FitResult``, ``FitAmplitudeOps`` (nor
     ``AmplitudeCache``/``GramCache``/``EventDataBuilder``);
     ``src/app/main.cu`` binds no state/snapshot/result type or method.
  2. FitSnapshot: call-scoped, non-owning, non-copyable/non-movable, private
     constructor, version-checked via weak token; not stored in containers /
     static objects / std::function; not in pybind or Writer.
  3. Output boundary: ``include/output`` + ``src/output`` do not include
     ``EventData.h``/``AnalysisState.h``/``FitSnapshot.h``/``Analysis.h`` (direct
     or transitive) and contain no ``analysis``/state code references; the
     Writer consumes only host ``FitResult``; ``FitResult.h`` / RootResultWriter
     are host-only (no torch/CUDA/device pointers/state types).
  4. Analysis ownership: ``Analysis.h`` holds exactly one owned fit
     ``AmplitudeRuntime`` (``unique_ptr``), one ``EventData`` and one
     ``AnalysisState``; no ``shared_ptr<AmplitudeRuntime>``, no ``AmpEvaluator``,
     no ``AmpCasDecay``/``Amp2BD``/``amp_calc_``/``calculateAmplitudes`` model
     re-expansion anywhere in the app layer; no long-lived ``FitSnapshot`` or
     ``FitResult`` members.
  5. State layer ownership: ``AnalysisState`` owns no weights/momenta/data/layout
     and launches no kernels; ``EventData`` exposes const accessors only (no
     writable setters); state headers do not include ``Analysis.h``; ``include/fit``
     does not reverse-include the app state headers.
  6. Phase 2C deletion is complete: the temporary ``FitAllocationAdapter`` and
     the second layout type ``MemoryLayout`` no longer exist in ``include/`` /
     ``src/`` (no headers, no includes, no code tokens).  Fit/Resident sizing,
     allocation and chunking are consumed from ``FitExecutionPlan`` instead.
  7. ``writeInterfResult`` is marked deprecated in C++ comments and in the Python
     binding docstring.
  8. The m2-state C++ host test (``tests/cpu_backend/test_analysis_state.cpp``)
     is present and covers the state/snapshot contract (its build/run command is
     documented inside the file; the C++ gate is run by lead).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import ctpwa

REPO = Path(__file__).resolve().parent.parent
INCLUDE = REPO / "include"
SRC = REPO / "src"
TESTS = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS / "configs"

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
# Source scanning helpers (comment/string aware)
# ---------------------------------------------------------------------------
def _read(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def _strip_comments(text: str) -> str:
    """Remove C/C++ comments while preserving string literals and newlines."""
    out: list[str] = []
    i, n = 0, len(text)
    state = "code"
    while i < n:
        c = text[i]
        if state == "code":
            if c == "/" and i + 1 < n and text[i + 1] == "/":
                state = "line"
                out.append(" ")
                i += 2
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                state = "block"
                out.append(" ")
                i += 2
            elif c == '"':
                state = "str"
                out.append(c)
                i += 1
            elif c == "'":
                state = "chr"
                out.append(c)
                i += 1
            else:
                out.append(c)
                i += 1
        elif state == "line":
            if c == "\n":
                out.append("\n")
                state = "code"
            else:
                out.append(" ")
            i += 1
        elif state == "block":
            if c == "*" and i + 1 < n and text[i + 1] == "/":
                out.append(" ")
                i += 2
                state = "code"
            else:
                out.append("\n" if c == "\n" else " ")
                i += 1
        elif state == "str":
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(text[i])
                i += 1
            elif c == '"':
                state = "code"
        else:  # chr
            out.append(c)
            i += 1
            if c == "\\" and i < n:
                out.append(text[i])
                i += 1
            elif c == "'":
                state = "code"
    return "".join(out)


def _mask_strings(code: str) -> str:
    """Mask string/char literal contents with spaces (braces/tokens inside are ignored)."""
    out: list[str] = []
    i, n = 0, len(code)
    state = "code"
    while i < n:
        c = code[i]
        if state == "code":
            if c == '"':
                out.append('"')
                state = "str"
                i += 1
            elif c == "'":
                out.append("'")
                state = "chr"
                i += 1
            else:
                out.append(c)
                i += 1
        elif state == "str":
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif c == '"':
                out.append('"')
                state = "code"
                i += 1
            else:
                out.append(" " if c != "\n" else "\n")
                i += 1
        else:  # chr
            if c == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif c == "'":
                out.append("'")
                state = "code"
                i += 1
            else:
                out.append(" " if c != "\n" else "\n")
                i += 1
    return "".join(out)


def _code(path: Path) -> str:
    """Comment-free, string-masked code of a source file (for token/declaration scans)."""
    return _mask_strings(_strip_comments(_read(path)))


def _includes(path: Path) -> list[str]:
    text = _strip_comments(_read(path))
    return re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', text, flags=re.M)


def _rel(path: Path) -> str:
    return Path(path).resolve().relative_to(REPO).as_posix()


def _norm_inc(inc: str) -> str:
    return inc.replace("\\", "/")


def _local_include_index():
    files: dict[str, Path] = {}
    for root in (INCLUDE, SRC):
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp"):
                files[_rel(p)] = p
    by_name: dict[str, list[str]] = {}
    for rel, p in files.items():
        by_name.setdefault(p.name, []).append(rel)
    return files, by_name


def _resolve_include(inc: str, files, by_name) -> list[str]:
    n = _norm_inc(inc)
    cands: list[str] = []
    if n in files:
        cands.append(n)
    for prefix in ("include/", "src/"):
        if prefix + n in files:
            cands.append(prefix + n)
    if not cands:
        cands = list(by_name.get(Path(n).name, []))
    return cands


def _transitive_reach(start_rel: str, target_rel: str) -> list[str] | None:
    """BFS in the local include graph; returns the include chain or None."""
    files, by_name = _local_include_index()
    if start_rel not in files:
        raise KeyError(f"missing source file {start_rel}")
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
        for p in list((INCLUDE / "app").rglob("*")) + list((SRC / "app").rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".cu", ".cpp")
    ]
    if not include_main:
        files = [p for p in files if p.name != "main.cu"]
    return sorted(files)


def _output_files() -> list[Path]:
    return sorted(
        p
        for p in list((INCLUDE / "output").rglob("*")) + list((SRC / "output").rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp")
    )


def _fit_files() -> list[Path]:
    return sorted(
        p
        for p in list((INCLUDE / "fit").rglob("*")) + list((SRC / "fit").rglob("*"))
        if p.is_file() and p.suffix in (".h", ".hpp", ".cuh", ".cu", ".cpp")
    )


# ===========================================================================
# 1) Public namespace / pybind: no state, snapshot or result types
# ===========================================================================
def test_public_namespace_does_not_export_state_or_result_types():
    for name in STATE_RESULT_TYPES:
        assert not hasattr(ctpwa, name), (
            f"ctpwa public namespace must not export internal state/result type {name}"
        )
        assert not hasattr(ctpwa._internal, name), (
            f"ctpwa._internal must not bind internal state/result type {name}"
        )
    exported = set(getattr(ctpwa, "__all__", []))
    leaked = sorted(exported & set(STATE_RESULT_TYPES))
    assert not leaked, f"ctpwa.__all__ leaks internal state/result types: {leaked}"


def test_pybind_does_not_expose_state_snapshot_or_result_types():
    main_cu = SRC / "app" / "main.cu"
    assert main_cu.exists(), "missing src/app/main.cu"
    incs = _includes(main_cu)
    # Analysis.h is the public class header main.cu must include; the internal
    # state/snapshot/result headers must not be pulled into the binding TU directly.
    bind_forbidden = {
        "EventData.h",
        "AnalysisState.h",
        "FitSnapshot.h",
        "FitResult.h",
        "FitAmplitudeOps.h",
    }
    bad_incs = [i for i in incs if Path(_norm_inc(i)).name in bind_forbidden]
    assert not bad_incs, f"main.cu must not include state/FitSnapshot/result headers: {bad_incs}"

    code = _code(main_cu)
    for name in STATE_RESULT_TYPES:
        assert not re.search(rf"\b{name}\b", code), (
            f"main.cu references internal state/result type {name} in pybind code"
        )

    raw_nc = _strip_comments(_read(main_cu))
    bound = re.findall(r'\.def\s*\(\s*"([^"]+)"', raw_nc)
    assert bound, "failed to parse .def names from main.cu"
    lower = {b.lower() for b in bound}
    for bad in ("snapshot", "analysisstate", "fitresult", "fitamplitudeops", "eventdata"):
        hits = sorted(b for b in bound if bad in b.lower())
        assert not hits, f"main.cu binds state/snapshot/result-named method(s): {hits}"
    for forbidden in ("getEventData", "getAnalysisState", "getRuntime"):
        assert forbidden not in bound, (
            f"main.cu must not bind internal viewer {forbidden} into the public API"
        )


def test_public_analysis_api_surface_preserved():
    """P2B.6: public analysis API stays available; internal viewers stay C++-only."""
    expected = [
        "getNLL",
        "getHessian",
        "reCalcAmp",
        "writeResult",
        "writeInterfResult",
        "getFitFractions",
        "getEfficiency",
        "getIntensity",
        "generateMC",
        "getPhspTensor",
        "getDataTensor",
        "getBkgTensor",
        "getSLVectors",
        "getFreeBlockInfo",
        "getDecayInfo",
        "getNVector",
        "getNFreeTheta",
        "getParamNames",
        "getFreeResParams",
        "release",
        "isValid",
    ]
    for name in expected:
        assert callable(getattr(ctpwa.analysis, name, None)), (
            f"public analysis API {name} disappeared (P2B.6 requires keeping the public API)"
        )
    for forbidden in (
        "getEventData",
        "getAnalysisState",
        "getRuntime",
        "snapshot",
        "getFitSnapshot",
        "getFitResult",
    ):
        assert not hasattr(ctpwa.analysis, forbidden), (
            f"analysis.{forbidden} must not be part of the public Python API"
        )


# ===========================================================================
# 2) Output boundary: no state headers / state types; Writer consumes host FitResult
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
        rel = _rel(p)
        incs = _includes(p)
        bad = sorted(i for i in incs if Path(_norm_inc(i)).name in STATE_HEADER_NAMES)
        assert not bad, f"{rel} directly includes state/analysis header(s): {bad}"
        for target in targets:
            chain = _transitive_reach(rel, target)
            assert chain is None, (
                f"{rel} transitively includes {target}: {' -> '.join(chain or [])}"
            )

    # Same purity rule as scripts/check_output_purity.sh, plus state type names.
    for p in out_files:
        code = _code(p)
        assert not re.search(r"\banalysis\b", code), (
            f"{_rel(p)} references analysis in code (output/ must only consume FitResult)"
        )
        for name in ("FitSnapshot", "AnalysisState", "EventData", "FitAmplitudeOps"):
            assert not re.search(rf"\b{name}\b", code), (
                f"{_rel(p)} references state type {name} in code"
            )


def test_fit_result_is_host_only():
    path = INCLUDE / "output" / "FitResult.h"
    assert path.exists(), "missing include/output/FitResult.h"
    incs = _includes(path)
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
    hdr = INCLUDE / "output" / "RootResultWriter.h"
    src = SRC / "output" / "RootResultWriter.cu"
    assert hdr.exists() and src.exists(), "missing RootResultWriter.{h,cu}"

    forbidden_inc = re.compile(
        r"torch|cuda|DevBuffer|MultiGpu|DeviceGuard|Analysis|EventData|FitSnapshot|"
        r"app/|runtime/|AmpGen|ComplexType",
        re.I,
    )
    for p in (hdr, src):
        bad = [i for i in _includes(p) if forbidden_inc.search(i)]
        assert not bad, f"{_rel(p)} must be host-only / FitResult-only; forbidden includes: {bad}"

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
                f"{_rel(p)} must not reference {token} (Writer only consumes host FitResult)"
            )

    code_hdr = _code(hdr)
    items = _parse_items(
        _extract_body(code_hdr, r"\bclass\s+RootResultWriter\b"), default_access="private"
    )
    members = _data_members(items)
    for m in members:
        assert not re.search(
            r"FitSnapshot|AnalysisState|EventData|torch|Tensor|DevBuffer|MultiGpuStorage|cuda",
            m,
        ), f"RootResultWriter holds non-host/state member: {m}"

    methods = _method_headers(items)
    assert methods, "RootResultWriter has no methods"
    method_text = " ".join(h for _, h, _, _ in methods)
    for token in ("FitSnapshot", "AnalysisState", "EventData", "torch", "Tensor", "cuda", "DevBuffer"):
        assert token not in method_text, (
            f"RootResultWriter method signature references {token}; Writer must only take host FitResult"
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

    # Writer implementation must actually consume the new FitResult fields.
    src_code = _code(src)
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


def test_analysis_write_delegates_writing_to_output_layer():
    path = SRC / "app" / "AnalysisWrite.cu"
    assert path.exists(), "missing src/app/AnalysisWrite.cu"
    incs = _norm_inc_all(_includes(path))
    assert any(i.endswith("FitResult.h") for i in incs), (
        "AnalysisWrite.cu should build a host FitResult (include <FitResult.h>)"
    )
    assert any(i.endswith("RootResultWriter.h") for i in incs), (
        "AnalysisWrite.cu should delegate writing to RootResultWriter"
    )

    code = _code(path)
    assert re.search(r"\bFitResult\b", code), "AnalysisWrite.cu does not use the FitResult carrier"
    assert re.search(r"RootResultWriter\s+\w+\s*\(", code), (
        "AnalysisWrite.cu does not construct RootResultWriter"
    )
    # ROOT object/tree creation belongs to the output layer, not app/.
    for token in ("TTree", "TFile", "TH1F", "TH2F", "TMatrixD", "TObjString", "TLorentzVector"):
        assert not re.search(rf"\b{token}\b", code), (
            f"AnalysisWrite.cu directly uses ROOT class {token}; writing must be delegated to output/"
        )
    assert not re.search(r"\bnew\s+(?:TTree|TFile|TH1F|TH2F|TMatrixD)\b", code)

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


def _norm_inc_all(incs: list[str]) -> list[str]:
    return [_norm_inc(i) for i in incs]


# ===========================================================================
# 3) FitSnapshot contract: call-scoped, non-owning, non-copyable
# ===========================================================================
def test_fit_snapshot_is_call_scoped_non_owning_and_non_copyable():
    path = INCLUDE / "app" / "FitSnapshot.h"
    assert path.exists(), "missing include/app/FitSnapshot.h"
    incs = _norm_inc_all(_includes(path))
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
    impl = _code(SRC / "app" / "AnalysisState.cu")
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
            assert not re.search(pat, c), f"{_rel(p)} stores {desc} (FitSnapshot is call-scoped only)"


# ===========================================================================
# 4) Analysis.h: single runtime + state ownership; no model re-expansion
# ===========================================================================
def test_analysis_h_single_runtime_and_state_ownership():
    path = INCLUDE / "app" / "Analysis.h"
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
                hits.append(_rel(p))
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
        hits = [_rel(p) for p in files if re.search(pat, _code(p))]
        assert not hits, f"app layer must not use {token}: {hits}"
    assert not re.search(r"shared_ptr\s*<[^>]*AmplitudeRuntime", all_code), (
        "app layer must not share an AmplitudeRuntime via shared_ptr"
    )

    # main.cu (lead-owned) must not expand the model either.
    main_code = _code(SRC / "app" / "main.cu")
    for token in ("AmpCasDecay", "Amp2BD", "calculateAmplitudes"):
        assert not re.search(rf"\b{token}\b", main_code), (
            f"main.cu references model-expansion token {token}"
        )


def test_analysis_h_has_no_long_lived_snapshot_or_fit_result():
    path = INCLUDE / "app" / "Analysis.h"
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
            assert not re.search(pat, c), f"{_rel(p)} stores {desc} (must be call-scoped)"


# ===========================================================================
# 5) AnalysisState / EventData ownership + include direction
# ===========================================================================
def test_analysis_state_owns_no_weights_momenta_or_data():
    hdr = INCLUDE / "app" / "AnalysisState.h"
    src = SRC / "app" / "AnalysisState.cu"
    assert hdr.exists() and src.exists(), "missing AnalysisState.{h,cu}"

    incs = _norm_inc_all(_includes(hdr))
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
    path = INCLUDE / "app" / "EventData.h"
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
        INCLUDE / "app" / "EventData.h",
        INCLUDE / "app" / "AnalysisState.h",
        INCLUDE / "app" / "FitSnapshot.h",
        SRC / "app" / "EventData.cu",
        SRC / "app" / "AnalysisState.cu",
    ]
    for p in state_files:
        assert p.exists(), f"missing state file {_rel(p)}"
        rel = _rel(p)
        bad = [i for i in _includes(p) if Path(_norm_inc(i)).name == "Analysis.h"]
        assert not bad, f"{rel} must not include Analysis.h: {bad}"
        chain = _transitive_reach(rel, "include/app/Analysis.h")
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
        rel = _rel(p)
        incs = _includes(p)
        bad = sorted(i for i in incs if Path(_norm_inc(i)).name in STATE_HEADER_NAMES)
        assert not bad, f"{rel} directly includes app state/analysis header(s): {bad}"
        for target in targets:
            chain = _transitive_reach(rel, target)
            assert chain is None, (
                f"{rel} transitively reaches {target}: {' -> '.join(chain or [])}"
            )


# ===========================================================================
# 6) Phase 2C deletion: no FitAllocationAdapter / MemoryLayout second layout
# ===========================================================================
def test_phase_2c_removed_fit_allocation_adapter_and_memory_layout():
    """G2C: the Phase 2B TEMPORARY adapter and the MemoryLayout second layout are gone.

    Fit/Resident sizing/allocation/chunking must be consumed from
    ``FitExecutionPlan`` (ExecutionPlanApply.h); keeping either deleted header or
    a stale include would silently reintroduce a second source of truth.
    """
    # 1) No header/source artifacts named after the deleted types.
    adapter_files = sorted(
        list(INCLUDE.rglob("*FitAllocationAdapter*"))
        + list(SRC.rglob("*FitAllocationAdapter*"))
    )
    assert not adapter_files, f"FitAllocationAdapter artifacts still present: {adapter_files}"
    layout_files = sorted(
        list(INCLUDE.rglob("*MemoryLayout*")) + list(SRC.rglob("*MemoryLayout*"))
    )
    assert not layout_files, f"MemoryLayout artifacts still present: {layout_files}"
    assert not (INCLUDE / "app" / "FitAllocationAdapter.h").exists()
    assert not (INCLUDE / "device" / "MemoryLayout.h").exists()

    # 2) No source file includes or references them in code (comments may mention
    #    the historical removal; comments are stripped by _code()).
    scan = (
        list(INCLUDE.rglob("*.h"))
        + list(INCLUDE.rglob("*.cuh"))
        + list(SRC.rglob("*.cu"))
        + list(SRC.rglob("*.cpp"))
    )
    for p in scan:
        code = _code(p)
        for token in ("FitAllocationAdapter", "MemoryLayout"):
            assert not re.search(rf"\b{token}\b", code), (
                f"{_rel(p)} still references deleted type {token} in code"
            )
        for inc in _includes(p):
            norm = _norm_inc(inc)
            assert not norm.endswith("FitAllocationAdapter.h"), (
                f"{_rel(p)} still includes FitAllocationAdapter.h"
            )
            assert not norm.endswith("MemoryLayout.h"), (
                f"{_rel(p)} still includes MemoryLayout.h"
            )

    # 3) The replacement consumer is wired in app/ (execution-plan allocations).
    apply_hdr = INCLUDE / "app" / "ExecutionPlanApply.h"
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
        _rel(p)
        for p in _app_files(include_main=False)
        if any(n.endswith("ExecutionPlanApply.h") for n in _norm_inc_all(_includes(p)))
    ]
    assert wired, "ExecutionPlanApply.h is not included by any app source (dead consumer?)"


# ===========================================================================
# 7) writeInterfResult deprecated marker (C++ comments + Python docstring)
# ===========================================================================
def test_write_interf_result_marked_deprecated_cpp():
    for rel in ("include/app/Analysis.h", "src/app/AnalysisWrite.cu"):
        raw = _read(REPO / rel)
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
# 8) C++ state/snapshot host test present and covering the contract
# ===========================================================================
def test_cpp_state_contract_test_source_present_and_covers_contract():
    path = TESTS / "cpu_backend" / "test_analysis_state.cpp"
    assert path.exists(), (
        "missing tests/cpu_backend/test_analysis_state.cpp (m2-state deliverable)"
    )
    raw = _read(path)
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
# 9) Phase 2C 复审加固 boundary contracts (v2.1)
# ===========================================================================
def test_phase_2c_hardening_boundary_contracts():
    """19 regions / batch_api_cache / getAmps 收口 / 峰值成员 / 策略与写出计划纯 host / skip 语义 / RAII 边界。"""
    # --- Analysis.h: 4 个峰值成员 + 只读诊断 getter（不引入 FitSnapshot/FitResult 成员）。
    ana_h = _code(INCLUDE / "app" / "Analysis.h")
    for member in (
        "std::vector<std::size_t> output_full_peak_bytes_;",
        "std::vector<std::size_t> gram_workspace_peak_bytes_;",
        "std::vector<std::size_t> hessian_transient_peak_bytes_;",
        "std::vector<std::size_t> scan_workspace_peak_bytes_;",
    ):
        assert member in ana_h, f"Analysis.h missing peak member {member}"

    # --- 19 regions 固定顺序，仅 resident_a exact（含第 19 region batch_api_cache）。
    plan_h = _code(INCLUDE / "runtime" / "ExecutionPlan.h")
    for name in (
        "output_full", "gram_workspace", "hessian_transient", "scan_workspace",
        "scan_runtime_cache", "batch_api_cache",
    ):
        assert name in plan_h, f"ExecutionPlan.h missing region {name}"
    plan_cu = _read(REPO / "src" / "runtime" / "ExecutionPlan.cu")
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
        incs = _norm_inc_all(_includes(REPO / rel))
        bad = [i for i in incs if any(f in i for f in forbidden)]
        assert not bad, f"{rel} 含不允许的依赖: {bad}"
        code = _code(REPO / rel)
        assert "cudaMalloc" not in code and "cudaMemGetInfo" not in code

    # --- BatchIntegrals: workspace DevBuffer RAII + 可选峰值报告；chunk 仍来自计划。
    bi_h = _code(INCLUDE / "fit" / "BatchIntegrals.h")
    assert "std::vector<std::size_t>* workspace_peak_bytes = nullptr;" in bi_h
    bi_cu = _code(SRC / "fit" / "BatchIntegrals.cu")
    assert "ctpwa::DevBuffer<ctComplex>" in bi_cu
    assert "ctpwa::DevBuffer<double>" in bi_cu
    assert "cudaMalloc" not in bi_cu and "cudaFree" not in bi_cu
    assert "ctx.batch_size" in bi_cu
    assert "workspace_peak_bytes" in bi_cu

    # --- Initialize SKIP 语义：仅已知容量不足 + env 才跳过；query failure 不可绕过。
    init = re.sub(r"\s+", " ", _read(SRC / "app" / "Initialize.cu"))
    assert "cap.capacity_known" in init and "cap.skip_allowed" in init
    assert "capacity_skip_allowed(cap)" in init
    assert "cannot bypass" in init

    # --- 新计划字段已镜像进 _fit_plan() 诊断 dict。
    apply_h = _read(INCLUDE / "app" / "ExecutionPlanApply.h")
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
    assert "fitBatchApiCachePeakBytesPerGpu" in _code(INCLUDE / "runtime" / "Runtime.h")
    am = re.sub(r"\s+", " ", _code(SRC / "app" / "AnalysisMethods.cu"))
    assert "runtime_->fitBatchApiCachePeakBytesPerGpu()" in am
    assert '"batch_api_cache"' in _read(SRC / "app" / "AnalysisMethods.cu")
    assert "refreshMemoryLedger();" in re.sub(
        r"\s+", " ", _code(SRC / "app" / "Initialize.cu")
    )

    # --- getAmps 收口（v2.2 复审阻断②）---
    amp_cu = _read(SRC / "amplitude" / "AmpGen.cu")
    start = amp_cu.index("void AmpCasDecay::getAmps(")
    end = amp_cu.index("void AmpCasDecay::releaseStaticData()", start)
    get_amps_body = _strip_comments(amp_cu[start:end])
    sig = get_amps_body[: get_amps_body.index("{")]
    for tok in ("d_resonances", "d_all_params", "d_all_channels",
                "d_amp_offsets", "d_event_offsets", "num_offsets"):
        assert tok in sig, f"AmpCasDecay::getAmps 新签名缺少持久指针参数 {tok}"
    for forbidden in ("cudaMalloc", "cudaFree", "cudaMemcpy"):
        assert forbidden not in get_amps_body, (
            f"AmpCasDecay::getAmps 仍存在瞬态分配/上传: {forbidden}"
        )
    amp_h = _read(INCLUDE / "amplitude" / "AmpGen.cuh")
    assert "computeBlockAmplitudes(" in amp_h
    assert "getAmps 内即用即弃" not in amp_h, "AmpGen.cuh 报告注释仍排除 getAmps 瞬态"
    rt = re.sub(r"\s+", " ", _code(SRC / "runtime" / "Runtime.cu"))
    assert "->getAmps(" not in rt and ".getAmps(" not in rt, (
        "Runtime.cu 仍直接调用 cas->getAmps（应改用 computeBlockAmplitudes）"
    )
    assert rt.count("computeBlockAmplitudes(") >= 2
