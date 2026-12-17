"""M1 / G1 模型层 host-only 边界测试（不读数据文件、不需要 GPU/analysis）。

对应 ARCHITECTURE_REFACTOR_PLAN.md：
- §3.3.1 / §4 INV-01/06：`DecayInfo` 是纯静态模型，不读数据文件即可构造/查询/打印；
- §5 Phase 1 P1.1/P1.2：ConfigParser 不检查 Data 指向的 .dat/.root 是否存在；
  `DecayInfo` 对「声明了缺失数据文件」的配置仍可构造/打印；`analysis` 才在运行期
  读取数据时显式失败（RuntimeError，不再挂起/返回半初始化对象）；
- §7.3 默认兼容：`DecayInfo.print()`/`printParamNames()` 默认 FREEPARAMS 语义不变；
  theta 列表修正（fix_var/var_equal/trans）反映到打印输出。

注意：非法 config 的详细负面用例已由 `tests/test_config_validation.py` 覆盖，
本文件专注「模型层不碰数据」与「analysis 数据 fail-fast」这两条边界。

运行（CPU 后端，需已构建 `ctpwa/_cpu.so`）：

    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_model_host_only.py -v
"""

from __future__ import annotations

import ctypes
import re
from pathlib import Path

import pytest

import ctpwa

TESTS_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = TESTS_DIR / "configs"
SIMPLE = CONFIGS_DIR / "simple.yml"

# simple.yml 中声明的数据文件（相对 tests/ 解析，见 conftest.py）。
_DATA_FILES = {
    "data": "./data/test_data.dat",
    "phsp": "./data/test_phsp.dat",
    "bkg": "./data/test_sideband.dat",
}


def _variant_config(tmp_path: Path, missing_keys=(), name: str = "config.yml") -> Path:
    """复制 simple.yml，把指定数据文件声明替换为不存在的路径。"""
    text = SIMPLE.read_text(encoding="utf-8")
    for key in missing_keys:
        old = _DATA_FILES[key]
        assert old in text, f"simple.yml 中未找到 {key} 数据声明 {old}"
        text = text.replace(old, f"./data/__missing_{key}__.dat")
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _flush_cpp_stdout() -> None:
    """C++ printf 走 libc stdout 缓冲；捕获前显式 flush（capfd 才能稳定读到）。"""
    ctypes.CDLL(None).fflush(None)


def _capture_stdout(capfd, fn) -> str:
    capfd.readouterr()  # 清空之前的输出
    fn()
    _flush_cpp_stdout()
    return capfd.readouterr().out


def _parse_param_print(out: str):
    """解析 `printParamNames()` 输出。

    返回 (header_dict, [(idx, kind, name), ...])；kind ∈ {"chain","step","theta"}。
    """
    lines = out.splitlines()
    header_line = next((l for l in lines if l.startswith("# param names:")), None)
    assert header_line is not None, f"printParamNames 缺少 header 行:\n{out}"
    header = {
        "count": int(re.search(r"# param names:\s*(\d+)", header_line).group(1)),
        "theta": int(re.search(r"theta:\s*(\d+)", header_line).group(1)),
        "waves": int(re.search(r"waves:\s*(\d+)", header_line).group(1)),
    }
    rows = []
    for line in lines:
        m = re.match(r"^\s*\[\s*(\d+)\]\s+\((chain|step|theta)\s*\)\s+(.*)$", line)
        if m:
            rows.append((int(m.group(1)), m.group(2), m.group(3).strip()))
    return header, rows


def _parse_exact_chains_print(out: str):
    lines = out.splitlines()
    header_idx = next(
        (i for i, l in enumerate(lines) if l.startswith("# exact chains:")), None
    )
    assert header_idx is not None, f"printExactChains 缺少 header:\n{out}"
    count = int(re.search(r"# exact chains:\s*(\d+)", lines[header_idx]).group(1))
    chains = [l.strip() for l in lines[header_idx + 1:] if l.strip()]
    return count, chains


def _indexed_section(out: str, title_prefix: str):
    """解析形如 `Title (N):` + `  [i] name` 的段落；返回 [(i, name)] 或 None。"""
    lines = out.splitlines()
    start = next((i for i, l in enumerate(lines) if l.startswith(title_prefix)), None)
    if start is None:
        return None
    items = []
    for line in lines[start + 1:]:
        m = re.match(r"^\s*\[\s*(\d+)\]\s+(.*)$", line)
        if not m:
            break
        items.append((int(m.group(1)), m.group(2).strip()))
    return items


# ---------------------------------------------------------------------------
# 1) DecayInfo 不读数据文件即可构造/查询/打印
# ---------------------------------------------------------------------------

def test_decay_info_is_host_only_with_missing_data(tmp_path, capfd):
    """声明了不存在 data/phsp/bkg 的 config：DecayInfo 仍可构造、查询、打印。"""
    cfg = _variant_config(tmp_path, missing_keys=("data", "phsp", "bkg"))
    ref = ctpwa.DecayInfo(str(SIMPLE))
    info = ctpwa.DecayInfo(str(cfg))

    assert info.isValid(), f"DecayInfo 不应因 Data 文件缺失而失效: {info.errors()}"
    assert list(info.errors()) == [], f"合法静态模型不应有 errors: {info.errors()}"

    # 静态模型视图与数据文件无关：与声明存在 data 的 simple.yml 完全一致。
    assert info.nAmplitudes() == ref.nAmplitudes() == 1
    assert info.exactchains() == ref.exactchains()
    assert info.amplitudeNames() == ref.amplitudeNames()
    assert info.resonanceNames() == ref.resonanceNames()
    assert info.paramNames() == ref.paramNames()
    assert info.resonanceParamNames() == ref.resonanceParamNames()
    assert [(c.name, c.counts()) for c in info.chains()] == [
        (c.name, c.counts()) for c in ref.chains()
    ]
    assert info.amplitudes() == ref.amplitudes()

    # 两种参数化计划都可在无数据条件下完整派生。
    for mode in (0, 1):
        p = info.parameterPlan(mode)
        pr = ref.parameterPlan(mode)
        assert p.paramNames() == pr.paramNames()
        assert p.nVector() == pr.nVector() and p.nTheta() == pr.nTheta()
        assert list(p.coupling.ampChain) == list(pr.coupling.ampChain)
        assert list(p.profile.slcombsPerJp) == list(pr.profile.slcombsPerJp)
    assert info.profile().nAmplitudes == ref.profile().nAmplitudes

    # 打印不依赖数据：同一模型（仅 Data 路径不同）输出必须逐字一致。
    out_ref_1 = _capture_stdout(capfd, lambda: ref.print(1))
    out_info_1 = _capture_stdout(capfd, lambda: info.print(1))
    assert out_info_1 == out_ref_1, (
        "DecayInfo.print 输出不应受 Data 文件是否存在影响\n"
        f"--- 声明缺失 data ---\n{out_info_1}\n--- simple.yml ---\n{out_ref_1}"
    )
    assert "=== DecayInfo ===" in out_info_1
    assert "Particles: 4" in out_info_1
    assert "Chains: 1 | Amplitudes: 1 | Exact chains: 1" in out_info_1

    # 其余扁平打印入口在缺失数据时同样可用。
    out_exact = _capture_stdout(capfd, lambda: info.printExactChains())
    count, chains = _parse_exact_chains_print(out_exact)
    assert count == len(chains) == len(info.exactchains())
    assert chains == info.exactchains()

    out_params = _capture_stdout(capfd, lambda: info.printParamNames())
    header, rows = _parse_param_print(out_params)
    # header 的 `# param names: N` 只计耦合名（与旧输出一致）；theta 另列。
    assert header["count"] == len(info.paramNames())
    assert header["theta"] == len(info.resonanceParamNames())
    assert [r[2] for r in rows] == info.paramNames() + info.resonanceParamNames()

    out3 = _capture_stdout(capfd, lambda: info.print(3))
    amp_items = _indexed_section(out3, "Amplitudes (")
    assert amp_items is not None and [n for _, n in amp_items] == info.amplitudeNames()
    assert [n for _, n in amp_items] == ref.amplitudeNames()
    theta_items = _indexed_section(out3, "Theta params (")
    assert theta_items is not None and [n for _, n in theta_items] == info.resonanceParamNames()


@pytest.mark.parametrize("missing_key", ["data", "phsp", "bkg"])
def test_analysis_fails_fast_when_declared_data_missing(tmp_path, missing_key):
    """声明了缺失数据文件时：DecayInfo 仍有效，analysis 运行期显式失败（不挂起）。"""
    cfg = _variant_config(tmp_path, missing_keys=(missing_key,))
    info = ctpwa.DecayInfo(str(cfg))
    assert info.isValid(), f"DecayInfo 不应检查 Data 文件是否存在: {info.errors()}"
    assert list(info.errors()) == []

    with pytest.raises(RuntimeError) as exc:
        ctpwa.analysis(str(cfg))

    msg = str(exc.value)
    key = f"__missing_{missing_key}__.dat"
    hint = ("data", "phsp", "bkg", "missing", "file", "open", "read", "文件", "读取")
    assert key in msg or any(h in msg.lower() or h in msg for h in hint), (
        f"analysis 因缺失 {missing_key} 失败时应给出可行动诊断（文件名/读取失败原因），"
        f"实际异常信息: {msg!r}"
    )


# ---------------------------------------------------------------------------
# 2) 默认 print/paramNames 语义（FREEPARAMS）与有意修正
# ---------------------------------------------------------------------------

def test_print_default_freeparams_semantics(capfd):
    """simple.yml：默认 print()/printParamNames() 保持 FREEPARAMS 语义。"""
    info = ctpwa.DecayInfo(str(SIMPLE))
    assert info.isValid(), info.errors()
    assert info.paramNames() == ["Jpsi→eta+phi1680_phi1680→Kp+Km"]
    assert info.resonanceParamNames() == ["phi1680_mass", "phi1680_width"]

    # print() 默认 level=1；print(0) 是 summary()；print(2/3) 逐级增加明细。
    out_default = _capture_stdout(capfd, lambda: info.print())
    out_level1 = _capture_stdout(capfd, lambda: info.print(1))
    out_level0 = _capture_stdout(capfd, lambda: info.print(0))
    out_level2 = _capture_stdout(capfd, lambda: info.print(2))
    out_level3 = _capture_stdout(capfd, lambda: info.print(3))
    out_summary = _capture_stdout(capfd, lambda: info.summary())
    assert out_default == out_level1, "print() 默认应等价于 print(1)"
    assert out_level0 == out_summary, "print(0) 应等价于 summary()"

    assert out_level1.startswith("=== DecayInfo ===\n")
    assert "Particles: 4" in out_level1
    assert "Chains: 1 | Amplitudes: 1 | Exact chains: 1" in out_level1
    assert "Constraints: 0 | Param names: 1 | Resonance theta: 2 (unique 2)" in out_level1
    assert "Chains (1):" in out_level1 and "Chains (1):" not in out_level0
    assert "Exact chains (1):" in out_level2 and "Exact chains (1):" not in out_level1
    assert "[Jpsi->eta+phi1680, phi1680->Kp+Km]" in out_level2
    assert "Amplitudes (1):" in out_level3 and "Amplitudes (1):" not in out_level2

    amp_items = _indexed_section(out_level3, "Amplitudes (")
    assert [n for _, n in amp_items] == info.amplitudeNames()
    param_items = _indexed_section(out_level3, "Param names (")
    assert [n for _, n in param_items] == info.paramNames()
    theta_items = _indexed_section(out_level3, "Theta params (")
    assert [n for _, n in theta_items] == info.resonanceParamNames()

    # printExactChains：header 计数 + 与 exactchains() 逐行一致。
    out_exact = _capture_stdout(capfd, lambda: info.printExactChains())
    count, chains = _parse_exact_chains_print(out_exact)
    assert count == len(chains) == len(info.exactchains())
    assert chains == info.exactchains()

    # printParamNames：耦合段 + theta 段，下标与拟合参数向量一致。
    out_params = _capture_stdout(capfd, lambda: info.printParamNames())
    header, rows = _parse_param_print(out_params)
    assert header["count"] == 1
    assert header["theta"] == 2
    assert header["waves"] == 1
    assert [r[0] for r in rows] == [0, 1, 2]
    assert [r[1] for r in rows] == ["chain", "theta", "theta"]
    assert [r[2] for r in rows] == info.paramNames() + info.resonanceParamNames()


def test_print_corrected_theta_bindings(capfd):
    """fix_var/var_equal/trans 修正后的 theta 列表必须反映在打印输出里（非旧错误列表）。"""
    # var_equal: r2_mass 共享 r1_mass（ghost 无独立槽）。
    eq = ctpwa.DecayInfo(str(CONFIGS_DIR / "constraints_equal.yml"))
    assert eq.isValid(), eq.errors()
    assert eq.resonanceParamNames() == ["r1_mass", "r1_width", "r2_width"]

    out_params = _capture_stdout(capfd, lambda: eq.printParamNames())
    header, rows = _parse_param_print(out_params)
    assert header["theta"] == 3, f"var_equal 后 theta 应为 3，实际 header={header}"
    assert [r[2] for r in rows if r[1] == "theta"] == ["r1_mass", "r1_width", "r2_width"]
    assert not any("r2_mass" in line for line in out_params.splitlines()), (
        f"被 var_equal 合并的 r2_mass 不应作为独立 theta 打印:\n{out_params}"
    )

    out_summary = _capture_stdout(capfd, lambda: eq.summary())
    assert "Param names: 2" in out_summary
    assert "Resonance theta: 3 (unique 3)" in out_summary, (
        f"summary 应显示修正后的 theta 数:\n{out_summary}"
    )

    out3 = _capture_stdout(capfd, lambda: eq.print(3))
    theta_items = _indexed_section(out3, "Theta params (")
    assert [n for _, n in theta_items] == eq.resonanceParamNames()

    # fix_var: r1_mass 固定，不出现在 theta 段。
    fix = ctpwa.DecayInfo(str(CONFIGS_DIR / "constraints_fix.yml"))
    out_fix = _capture_stdout(capfd, lambda: fix.printParamNames())
    _, rows_fix = _parse_param_print(out_fix)
    assert [r[2] for r in rows_fix if r[1] == "theta"] == ["r1_width", "r2_mass", "r2_width"]
    assert "r1_mass" not in out_fix

    # trans: with_trans 的 K1_1410 只出现一次（不再重复两次）。
    trans = ctpwa.DecayInfo(str(CONFIGS_DIR / "with_trans.yml"))
    assert trans.isValid(), trans.errors()
    out_trans = _capture_stdout(capfd, lambda: trans.printParamNames())
    header_t, rows_t = _parse_param_print(out_trans)
    theta_names = [r[2] for r in rows_t if r[1] == "theta"]
    assert header_t["theta"] == 4
    assert theta_names == ["phi1680_mass", "phi1680_width",
                           "K1_1410_mass", "K1_1410_width"]
    assert sum("K1_1410_mass" in line for line in out_trans.splitlines()) == 1, (
        f"with_trans theta 不应重复 K1_1410_mass:\n{out_trans}"
    )
