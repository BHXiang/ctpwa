"""L2 配置解析/校验分离与 fail-fast 合同（ARCHITECTURE_REFACTOR_PLAN.md P1.1 / INV-06）。

覆盖：
- 合法最小配置（无 DecayChains/Resonances，PhaseSpaceGenerator 使用）仍可解析；
- 缺失文件、YAML 语法错、根不是 mapping、后段类型错；
- Particles / Data / Constraints / Resonances / DecayChains 基本结构校验；
- 显式外部文件（Resonances、Constraints.chains/chains_exact）缺失/空/非法 fail-fast；
- 无链/空链、未知共振态、过滤后空链等模型级错误；
- 空 JP 块 / 空中间态跳过语义：只忽略空块、被使用中间态为空则跳过整条 chain
  （warning，不报错）、全部跳过时模型仍 invalid；非空 JP 块非法仍硬错误；
- Plot 非法显式项 fail-fast，legacy mass/cosbeta/dalitz 仍接受；
- 不在 ConfigParser 阶段检查 Data 指向的 .dat/.root 是否存在；
- tests/configs 与 example/config.yml 的兼容性扫描。

全部临时配置写入 pytest `tmp_path`，不写仓库 `tests/configs/`。

接口约定（见 doc/architecture-m1-notes.md）：
- 解析/显式外部文件错误 → `ConfigParser::errors()` / `isValid()==false`；
  `DecayInfo` 保持可查询（不抛异常），`analysis` 构造期抛 `RuntimeError`。
- 模型级错误（DecayChains 非空、每链有 decay steps、intermediate 引用的共振态存在、
  过滤后链非空等）由 `validateModel()` 报告；`DecayInfo.errors()` 合并两部分。
- 无 DecayChains 的最小配置在 ConfigParser 阶段有效（PhaseSpaceGenerator 可用），
  但作为物理模型无效（DecayInfo / analysis 失败）。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import ctpwa
from support.configs import (
    absolutize_data_paths,
    read_config,
    replace_exact,
    write_config,
)
from support.paths import CONFIGS_DIR, EXAMPLE_DIR

EXAMPLE_CONFIG = EXAMPLE_DIR / "config.yml"

# 故意指向不存在的路径：ConfigParser 不应在解析阶段检查数据文件是否存在。
MISSING_DATA = "/__ctpwa_config_validation_missing__/no_such_data.dat"
MISSING_ROOT = "/__ctpwa_config_validation_missing__/no_such_phsp.root"

_PARTICLES = """\
Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}
"""

_DATA = f"""\
Data:
  order: [Kp, Km, eta]
  data: [dat, "{MISSING_DATA}"]
  phsp: [dat, "{MISSING_DATA}"]
"""

_CHAINS = """\
DecayChains:
  chain1:
    decay:
      - Jpsi: [eta, R_KK]
      - R_KK: [Kp, Km]
    R_KK:
      - [J: 1, P: -1]: [phi1680]
    legend: [R_KK, " ", eta]
"""

_RESONANCES = """\
Resonances:
  phi1680:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
"""

# compact 格式（intermediates: + R_KK:）的等价最小链
_COMPACT_CHAINS = """\
DecayChains:
  chain1:
    Jpsi: [[eta, R_KK]]
    R_KK: [Kp, Km]
    intermediates:
      R_KK:
        - [J: 1, P: -1]: [phi1680]
"""


def _config(
    *,
    particles: str = _PARTICLES,
    data: str = _DATA,
    chains: str = _CHAINS,
    resonances: str = _RESONANCES,
    constraints: str = "",
    plot: str = "",
    precision: str = "",
) -> str:
    """拼接一个 config；传空字符串表示省略该 section。"""
    parts = [part for part in
             (precision, particles, data, chains, resonances, constraints, plot)
             if part]
    return "\n".join(part.strip("\n") for part in parts) + "\n"


def _write(tmp_path: Path, text: str, name: str = "config.yml") -> Path:
    return write_config(tmp_path / name, text)


def _assert_invalid(
    tmp_path: Path,
    text: str,
    *needles: str,
    name: str = "config.yml",
    from_analysis: bool = False,
):
    """断言配置无效：DecayInfo 可查询 isValid()==False + errors()；可选断言 analysis 抛错。"""
    path = _write(tmp_path, text, name)
    info = ctpwa.decayinfo(str(path))
    assert not info.isValid(), f"配置应无效，但 DecayInfo.isValid()=True; errors={info.errors()}"
    errs = list(info.errors())
    assert errs, "无效配置必须通过 DecayInfo.errors() 暴露诊断信息"
    joined = "\n".join(errs).lower()
    for needle in needles:
        assert needle.lower() in joined, (
            f"errors() 中缺少 {needle!r}；实际 errors={errs}"
        )
    if from_analysis:
        with pytest.raises(RuntimeError):
            ctpwa.analysis(str(path))
    return info, path, errs


# ============================================================
# 1) 合法配置 / 最小配置 / 兼容性
# ============================================================

def test_valid_config_with_missing_data_files_is_host_only_valid(tmp_path):
    """合法配置的 Data 指向不存在的 .dat/.root 时，解析阶段仍应成功。

    文件存在性由运行期 DataReader 检查；ConfigParser 不能提前拒绝，否则会破坏
    test_truth_weights_bad_file_raises 等运行期报错路径。
    """
    data = f"""\
Data:
  order: [Kp, Km, eta]
  data: [dat, "{tmp_path / 'missing_data.dat'}"]
  phsp: [ROOT, "{tmp_path / 'missing_phsp.root'}", TTree, Kp, Km, eta]
"""
    path = _write(tmp_path, _config(data=data))
    dinfo = ctpwa.decayinfo(str(path))
    assert dinfo.isValid(), dinfo.errors()
    assert list(dinfo.errors()) == []
    assert dinfo.nAmplitudes() > 0
    assert len(dinfo.chains()) == 1


@pytest.mark.internal
def test_minimal_phasespace_config_parses_but_is_not_a_model(tmp_path):
    """无 DecayChains/Resonances 的最小配置：PhaseSpaceGenerator 可用；
    ConfigParser 解析有效（无解析错误），但 DecayInfo 因模型级无链而无效。"""
    minimal = """\
Particles:
  X: {J: 1, P: -1, mass: 1.5}
  K1: {J: 0, P: -1, mass: 0.4937}
  K2: {J: 0, P: -1, mass: 0.4937}
Data:
  order: [K1, K2]
"""
    path = _write(tmp_path, minimal)

    gen = ctpwa._internal.PhaseSpaceGenerator(str(path), "X")
    assert list(gen.finalStates()) == ["K1", "K2"]
    ev = gen.generate(20, seed=3)
    assert tuple(ev.shape) == (20, 2, 4)

    info = ctpwa.decayinfo(str(path))
    assert not info.isValid()
    errs = list(info.errors())
    joined = "\n".join(errs).lower()
    # 错误必须是模型级（无链），而不是解析级（文件/粒子表错误）。
    assert "decay" in joined and "chain" in joined
    assert "failed to load config file" not in joined
    assert "particles section is missing" not in joined

    with pytest.raises(RuntimeError, match="invalid config"):
        ctpwa.analysis(str(path))


def test_zero_mass_particle_allowed(tmp_path):
    """gamma 等无质量粒子合法（现有 7 个 tests/configs 使用 mass: 0.0）。"""
    particles = """\
Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  gamma: {J: 1, P: -1, mass: 0.0}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}
"""
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(particles=particles))))
    assert info.isValid(), info.errors()


def test_external_resonance_fragment_is_not_standalone_config():
    """resonance_simple.yml 是外部共振态片段（无 Particles/Data/Chains），
    不要求它能单独作为完整 config 使用；simple_ext.yml 通过它正常解析。"""
    frag = ctpwa.decayinfo(str(CONFIGS_DIR / "resonance_simple.yml"))
    assert not frag.isValid()
    assert any("Particles" in e for e in frag.errors())

    ext = ctpwa.decayinfo(str(CONFIGS_DIR / "simple_ext.yml"))
    assert ext.isValid(), ext.errors()
    assert ext.nAmplitudes() > 0


def test_existing_configs_compat_scan():
    """兼容性扫描：现有 tests/configs（除已知非完整模型）与 example/config.yml 不得被严格校验误伤。

    两个明确不按“合法完整模型”参与扫描的文件：
      * resonance_simple.yml：外部共振态片段（无 Particles/Data/Chains），见下方专门用例；
      * custom_p33.yml：故意超出 Custom 32 参数上限的负例（test_forward_ad 期望 analysis 拒绝）；
        它应通过 ConfigParser 解析/结构校验，仅在模型构建/运行期被拒绝。

    `_` 前缀文件（如并行/临时测试生成的 ``_gen_*.yml``）不是随库发布的 config，跳过，
    避免并行运行时短暂出现的临时配置把兼容性扫描误判成“新 config 被拒绝”。
    """
    intentionally_invalid = {"resonance_simple.yml", "custom_p33.yml"}
    files = [f for f in sorted(CONFIGS_DIR.glob("*.yml"))
             if f.name not in intentionally_invalid and not f.name.startswith("_")]
    if EXAMPLE_CONFIG.exists():
        files.append(EXAMPLE_CONFIG)

    rejected = []
    for f in files:
        info = ctpwa.decayinfo(str(f))
        if not info.isValid():
            rejected.append((str(f), list(info.errors())))
    assert not rejected, f"严格校验误伤现有 config: {rejected}"


def test_custom_p33_is_structurally_valid_but_rejected_by_model_limit():
    """custom_p33.yml 是模型上限负例：应有模型构建错误，而不是 ConfigParser 解析错误。"""
    info = ctpwa.decayinfo(str(CONFIGS_DIR / "custom_p33.yml"))
    assert not info.isValid()
    joined = "\n".join(info.errors()).lower()
    assert "at most 32 free params" in joined
    assert "failed to load config file" not in joined
    assert "particles." not in joined


# ============================================================
# 2) 文件 / YAML / 根结构错误
# ============================================================

def test_missing_config_file_fails(tmp_path):
    path = tmp_path / "does_not_exist.yml"
    info = ctpwa.decayinfo(str(path))
    assert not info.isValid()
    joined = "\n".join(info.errors()).lower()
    assert "load config file" in joined
    with pytest.raises(RuntimeError, match="invalid config"):
        ctpwa.analysis(str(path))


def test_yaml_syntax_error_fails(tmp_path):
    _assert_invalid(
        tmp_path,
        "Particles:\n  Jpsi: {J: 1, P: -1, mass: 3.0\nData:\n  order: [Kp]\n",
        "load config file",
        from_analysis=True,
    )


def test_root_not_mapping_fails(tmp_path):
    _assert_invalid(
        tmp_path,
        "- Particles\n- Data\n",
        "top-level yaml mapping",
        from_analysis=True,
    )


def test_empty_file_fails(tmp_path):
    _assert_invalid(tmp_path, "# only comments\n", "top-level yaml mapping")


# ============================================================
# 3) Particles / Data 结构校验
# ============================================================

@pytest.mark.parametrize(
    "particles,needle",
    [
        ("", "particles section is missing"),
        ("Particles: []\n", "particles must be a mapping"),
        ("Particles: {}\n", "particles section contains no"),
        (
            _PARTICLES.replace("mass: 0.5478", "mass: -0.1"),
            "mass must be >= 0",
        ),
        (
            _PARTICLES.replace(
                "eta: {J: 0, P: -1, mass: 0.5478}",
                "eta: {J: 0, P: 0, mass: 0.5478}",
            ),
            "p must be +1 or -1",
        ),
        (
            _PARTICLES.replace(
                "eta: {J: 0, P: -1, mass: 0.5478}",
                "eta: {P: -1, mass: 0.5478}",
            ),
            "missing j",
        ),
        (
            _PARTICLES.replace(
                "eta: {J: 0, P: -1, mass: 0.5478}",
                "eta: {J: abc, P: -1, mass: 0.5478}",
            ),
            "invalid j",
        ),
        (
            _PARTICLES.replace(
                "eta: {J: 0, P: -1, mass: 0.5478}",
                "eta: {J: 0, P: -1}",
            ),
            "missing mass",
        ),
    ],
)
def test_invalid_particles_fail(tmp_path, particles, needle):
    _assert_invalid(tmp_path, _config(particles=particles), needle)


@pytest.mark.parametrize(
    "data,needle",
    [
        ("Data: [Kp, Km, eta]\n", "data must be a mapping"),
        (
            f'Data:\n  order: "Kp,Km,eta"\n  data: [dat, "{MISSING_DATA}"]\n',
            "data.order must be a sequence",
        ),
        (
            f'Data:\n  order: [Kp, Km, eta]\n  data: [dat, "{MISSING_DATA}"]\n  bkg: 5\n',
            "data.bkg must be a sequence",
        ),
    ],
)
def test_invalid_data_section_fails(tmp_path, data, needle):
    _assert_invalid(tmp_path, _config(data=data), needle)


def test_data_order_unknown_particle_fails(tmp_path):
    data = f"""\
Data:
  order: [Kp, Km, Zzz]
  data: [dat, "{MISSING_DATA}"]
"""
    _assert_invalid(tmp_path, _config(data=data), "data.order references unknown particle", "zzz")


# ============================================================
# 4) 后段类型错误（旧实现会 warning 后留下 isValid()==True 的半配置）
# ============================================================

def test_late_constraints_type_errors_fail(tmp_path):
    constraints = """\
Constraints:
  maxL: [1, 2]
  trans: "nope"
"""
    _assert_invalid(
        tmp_path,
        _config(constraints=constraints),
        "maxl",
        "trans",
        from_analysis=True,
    )


def test_decaychains_wrong_type_fails(tmp_path):
    _assert_invalid(
        tmp_path,
        _config(chains="DecayChains: [chain1, chain2]\n"),
        "decaychains must be a mapping",
    )


def test_resonances_missing_model_fails(tmp_path):
    resonances = """\
Resonances:
  phi1680:
    J: 1
    P: -1
    parameters: [1.66, 0.125]
"""
    _assert_invalid(tmp_path, _config(resonances=resonances), "missing model")


def test_resonances_bad_free_type_fails(tmp_path):
    resonances = """\
Resonances:
  phi1680:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: 5
"""
    _assert_invalid(tmp_path, _config(resonances=resonances), "free must be a sequence")


@pytest.mark.parametrize(
    "constraints,needle",
    [
        ("Constraints:\n  maxL: [1, 2]\n", "maxl"),
        ("Constraints:\n  bf_d: -1\n", "bf_d"),
        ("Constraints:\n  has_bf: maybe\n", "has_bf"),
        ("Constraints:\n  fix_var: 5\n", "fix_var"),
        ("Constraints:\n  var_range:\n    r1_mass: [1.0]\n", "var_range"),
        ("Constraints:\n  var_equal: [[r1_mass]]\n", "var_equal"),
        ("Constraints:\n  gauss_constr:\n    r1_mass: -0.1\n", "gauss_constr"),
        ("Constraints:\n  identical: [[Kp, Zzz]]\n", "identical"),
        ("Constraints:\n  free_phsp_amplitudes: maybe\n", "free_phsp_amplitudes"),
        ("Constraints:\n  chains: []\n", "empty list"),
        ("Constraints:\n  chains: 5\n", "constraints.chains"),
        ("Constraints:\n  chains_exact: [\"not a chain\"]\n", "bracketed chain"),
        ("Constraints:\n  trans:\n    - [a, b]: {x: 1}\n", "trans value"),
        ("Constraints:\n  trans: \"nope\"\n", "trans must be a sequence"),
    ],
)
def test_invalid_constraints_fields_fail(tmp_path, constraints, needle):
    _assert_invalid(tmp_path, _config(constraints=constraints), needle)


def test_invalid_precision_fails(tmp_path):
    _assert_invalid(tmp_path, _config(precision="precision: bogus\n"), "invalid precision")


@pytest.mark.parametrize("prec", ["auto", "hybrid", "float", "double"])
def test_valid_precision_values_accepted(tmp_path, prec):
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(precision=f"precision: {prec}\n"))))
    assert info.isValid(), info.errors()


# ============================================================
# 5) 显式外部文件：Resonances
# ============================================================

def test_external_resonances_missing_fails(tmp_path):
    _assert_invalid(
        tmp_path,
        _config(resonances="Resonances: no_such_resonances.yml\n"),
        "resonances",
        "no_such_resonances.yml",
        from_analysis=True,
    )


def test_external_resonances_yaml_error_fails(tmp_path):
    (tmp_path / "bad_res.yml").write_text(
        "Resonances:\n  phi1680: [unclosed\n", encoding="utf-8"
    )
    _assert_invalid(
        tmp_path,
        _config(resonances="Resonances: bad_res.yml\n"),
        "resonances",
        "failed to load external file",
    )


def test_external_resonances_empty_or_nonmap_fails(tmp_path):
    (tmp_path / "empty_res.yml").write_text("# comments only\n", encoding="utf-8")
    _assert_invalid(
        tmp_path,
        _config(resonances="Resonances: empty_res.yml\n"),
        "resonances",
        "is empty",
    )

    (tmp_path / "list_res.yml").write_text("- phi1680\n- phi1020\n", encoding="utf-8")
    _assert_invalid(
        tmp_path,
        _config(resonances="Resonances: list_res.yml\n"),
        "resonances",
        "must contain a mapping",
        name="config2.yml",
    )


def test_external_resonances_valid(tmp_path):
    (tmp_path / "res_table.yml").write_text(
        """\
Resonances:
  phi1680:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
""",
        encoding="utf-8",
    )
    info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(resonances="Resonances: res_table.yml\n")))
    )
    assert info.isValid(), info.errors()
    assert info.nAmplitudes() > 0


# ============================================================
# 6) 显式外部文件：Constraints.chains / chains_exact
# ============================================================

@pytest.mark.parametrize(
    "fname,content,needle",
    [
        ("missing_filter.txt", None, "not found or unreadable"),
        ("empty_filter.txt", "# comment only\n\n", "is empty"),
    ],
)
def test_external_chains_filter_missing_or_empty_fails(tmp_path, fname, content, needle):
    if content is not None:
        (tmp_path / fname).write_text(content, encoding="utf-8")
    _assert_invalid(
        tmp_path,
        _config(constraints=f"Constraints:\n  chains: {fname}\n"),
        "constraints.chains",
        needle,
        from_analysis=True,
    )


def test_external_chains_filter_valid_and_no_match(tmp_path):
    (tmp_path / "filter.txt").write_text("chain1\n", encoding="utf-8")
    info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(constraints="Constraints:\n  chains: filter.txt\n")))
    )
    assert info.isValid(), info.errors()

    (tmp_path / "no_match.txt").write_text("no_such_chain_pattern\n", encoding="utf-8")
    _assert_invalid(
        tmp_path,
        _config(constraints="Constraints:\n  chains: no_match.txt\n"),
        "filter",
        "no decay chains",
        name="no_match_cfg.yml",
        from_analysis=True,
    )


@pytest.mark.parametrize(
    "fname,content,needle",
    [
        ("missing_exact.txt", None, "not found or unreadable"),
        ("empty_exact.txt", "# only comment\n", "is empty"),
        ("bad_exact.txt", "not a chain\n", "bracketed chain"),
    ],
)
def test_external_chains_exact_files_fail(tmp_path, fname, content, needle):
    if content is not None:
        (tmp_path / fname).write_text(content, encoding="utf-8")
    _assert_invalid(
        tmp_path,
        _config(constraints=f"Constraints:\n  chains_exact: {fname}\n"),
        "constraints.chains_exact",
        needle,
        from_analysis=True,
    )


def test_external_chains_exact_valid_and_no_match(tmp_path):
    (tmp_path / "exact.txt").write_text(
        "# generated\n[Jpsi->eta+phi1680, phi1680->Kp+Km]\n", encoding="utf-8"
    )
    info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(constraints="Constraints:\n  chains_exact: exact.txt\n")))
    )
    assert info.isValid(), info.errors()
    assert info.nAmplitudes() > 0

    (tmp_path / "exact_nomatch.txt").write_text("[Xx->Yy+Zz]\n", encoding="utf-8")
    _assert_invalid(
        tmp_path,
        _config(constraints="Constraints:\n  chains_exact: exact_nomatch.txt\n"),
        "filter",
        "no decay chains",
        name="exact_nomatch_cfg.yml",
        from_analysis=True,
    )


def test_chains_filter_selects_nothing_model_invalid(tmp_path):
    constraints = 'Constraints:\n  chains: ["zzz_no_match"]\n'
    _assert_invalid(
        tmp_path,
        _config(constraints=constraints),
        "filter",
        "no decay chains",
        from_analysis=True,
    )


def test_chains_exact_selects_nothing_model_invalid(tmp_path):
    constraints = 'Constraints:\n  chains_exact: ["[Xx->Yy+Zz]"]\n'
    _assert_invalid(
        tmp_path,
        _config(constraints=constraints),
        "filter",
        "no decay chains",
        from_analysis=True,
    )


# ============================================================
# 7) 模型级结构：无链 / 空链 / 每链至少一个 step
# ============================================================

def test_no_decaychains_model_invalid(tmp_path):
    _assert_invalid(
        tmp_path,
        _config(chains=""),
        "decaychains",
        from_analysis=True,
    )


def test_empty_decaychains_model_invalid(tmp_path):
    _assert_invalid(
        tmp_path,
        _config(chains="DecayChains: {}\n"),
        "decaychains",
        from_analysis=True,
    )


def test_chain_without_decay_steps_invalid(tmp_path):
    chains = """\
DecayChains:
  chain1:
    R_KK:
      - [J: 1, P: -1]: [phi1680]
"""
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "decay",
        from_analysis=True,
    )


@pytest.mark.parametrize(
    "chains,needle",
    [
        ("DecayChains:\n  chain1: null\n", "chain definition must be a mapping"),
        (
            "DecayChains:\n  chain1:\n    decay: not_a_sequence\n",
            "decay must be a sequence",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK, Kp]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1, P: -1]: [phi1680]\n",
            "exactly 2 daughters",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1]: [phi1680]\n",
            "missing p",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1, P: -1]: phi1680\n",
            "jp block value must be a sequence of resonance names",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1, P: -1]: [null]\n",
            "must be a non-empty string",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK: {}\n",
            "must be a sequence of [j: .., p: ..]",
        ),
        # 空 JP 块不能掩盖 JP 键本身的非法（非法 J/P、缺失 J/P 仍是硬错误）
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1]: []\n",
            "missing p",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1, P: 0]: []\n",
            "invalid p in jp block",
        ),
        (
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - {}\n",
            "missing j and p",
        ),
        (
            "DecayChains:\n  chain1:\n    Jpsi: [eta, R_KK]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n        - [J: 1, P: -1]: [phi1680]\n",
            "malformed compact",
        ),
        (
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp]\n"
            "    intermediates:\n      R_KK:\n        - [J: 1, P: -1]: [phi1680]\n",
            "exactly 2 daughters",
        ),
        (
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK: \"bogus\"\n",
            "must be a sequence of spin/jp entries",
        ),
        (
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n        - [J: 0]: []\n",
            "missing p",
        ),
        (
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n        - {}\n",
            "missing j and p",
        ),
    ],
)
def test_malformed_decaychains_structure_fails(tmp_path, chains, needle):
    _assert_invalid(tmp_path, _config(chains=chains), needle)


# ============================================================
# 8) 未知共振态 / 粒子连续性 / JP 兼容
# ============================================================

def test_unknown_resonance_in_intermediates_model_invalid(tmp_path):
    chains = _CHAINS.replace("- [J: 1, P: -1]: [phi1680]",
                             "- [J: 1, P: -1]: [no_such_res]")
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "unknown resonance",
        "no_such_res",
        from_analysis=True,
    )


def test_unknown_resonance_in_one_chain_rejects_whole_model(tmp_path):
    """一条半配置链（引用未知共振态）不能因另一条链可构建而被放过。"""
    chains = """\
DecayChains:
  chain1:
    decay:
      - Jpsi: [eta, R_KK]
      - R_KK: [Kp, Km]
    R_KK:
      - [J: 1, P: -1]: [phi1680]
  chain2:
    decay:
      - Jpsi: [Kp, R_bad]
      - R_bad: [Km, eta]
    R_bad:
      - [J: 1, P: -1]: [no_such_res]
"""
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "chain2",
        "unknown resonance",
        "no_such_res",
        from_analysis=True,
    )


def test_unknown_intermediate_in_decay_step_model_invalid(tmp_path):
    chains = _CHAINS.replace("      - R_KK: [Kp, Km]\n",
                             "      - R_KK: [Kp, Kx]\n")
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "unknown particle/intermediate",
        "kx",
    )


def test_resonance_jp_mismatch_model_invalid(tmp_path):
    chains = _CHAINS.replace("[J: 1, P: -1]: [phi1680]",
                             "[J: 2, P: -1]: [phi1680]")
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "does not match",
        "jp block",
    )


def test_auto_detect_unknown_resonance_fails(tmp_path):
    chains = """\
DecayChains:
  chain1:
    Jpsi: [[eta, R_KK]]
    R_KK: [Kp, Km]
    intermediates:
      R_KK:
        - [no_such_res]
"""
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "auto-detect references unknown resonance",
        "no_such_res",
    )


def test_auto_detect_requires_resonance_jp(tmp_path):
    chains = """\
DecayChains:
  chain1:
    Jpsi: [[eta, R_KK]]
    R_KK: [Kp, Km]
    intermediates:
      R_KK:
        - [phi1680]
"""
    resonances = """\
Resonances:
  phi1680:
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
"""
    _assert_invalid(
        tmp_path,
        _config(chains=chains, resonances=resonances),
        "define j and p",
    )


def test_explicit_jp_with_resonance_without_jp_valid(tmp_path):
    """baryon_cp 风格：Resonances 条目可不写 J/P，由显式 [J,P] 块注入。"""
    chains = _CHAINS.replace("- [J: 1, P: -1]: [phi1680]",
                             "- [J: 1, P: -1]: [N]")
    resonances = """\
Resonances:
  N:
    model: BWR
    parameters: [2.0, 0.15]
    free: [0, 1]
"""
    info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(chains=chains, resonances=resonances)))
    )
    assert info.isValid(), info.errors()
    assert info.nAmplitudes() > 0


# ============================================================
# 9) Plot：非法显式项 fail-fast，legacy 格式仍接受
# ============================================================

@pytest.mark.parametrize(
    "plot,needle",
    [
        (
            "Plot:\n  - bins: [10]\n    ranges: [[0, 1]]\n",
            "missing expr/expression",
        ),
        (
            'Plot:\n  - expr: "NoSuch([Kp])"\n    bins: [10]\n    ranges: [[0, 1]]\n',
            "unknown observation function",
        ),
        (
            'Plot:\n  - expr: ["M([Kp,Km])", "M2([Kp,Km])", "M([Kp,eta])"]\n'
            "    bins: [10, 10, 10]\n    ranges: [[0, 1], [0, 1], [0, 1]]\n",
            "1 (1d) or 2 (2d)",
        ),
        (
            'Plot:\n  - expr: ["M([Kp,Km])", "M2([Kp,Km])"]\n'
            "    bins: [10]\n    ranges: [[0, 1], [0, 1]]\n",
            "bins count",
        ),
        (
            'Plot:\n  - expr: ["M([Kp,Km])", "M2([Kp,Km])"]\n'
            "    bins: [10, 10]\n    ranges: [[0, 1]]\n",
            "ranges count",
        ),
        (
            'Plot:\n  - expr: "M([Kp,Km])"\n    bins: [10]\n',
            "missing range/ranges",
        ),
        (
            'Plot:\n  - expr: "M([Kp,Km])"\n    bins: [10]\n    ranges: [[1, 0]]\n',
            "lower bound must be < upper bound",
        ),
        (
            'Plot:\n  - expr: "M([Kp,Zzz])"\n    bins: [10]\n    ranges: [[0, 1]]\n',
            "unknown particle 'zzz'",
        ),
        (
            "Plot: plot_items.yml\n",
            "plot must be a list",
        ),
        (
            "Plot:\n  bogus: []\n",
            "unknown key 'bogus'",
        ),
        (
            "Plot: {}\n",
            "no recognized legacy keys",
        ),
    ],
)
def test_invalid_plot_items_fail(tmp_path, plot, needle):
    _assert_invalid(tmp_path, _config(plot=plot), needle)


def test_legacy_plot_map_still_accepted(tmp_path):
    """test_data_weights_write 会往 simple.yml 追加 legacy Plot；不得视为非法。"""
    legacy_plot = """\
Plot:
  mass:
    - input: [[Kp, Km]]
      bins: 100
      range: [0.0, 4.0]
      display: ["M(Kp,Km)", "Events"]
  cosbeta:
    - input: [[Jpsi], [Kp, Km], [Kp]]
      bins: 50
      range: [-1.0, 1.0]
      display: ["cos", "Events"]
  dalitz:
    - input: [[Kp, Km], [Kp, eta]]
      bins: [20, 20]
      range: [[0.0, 20.0], [0.0, 20.0]]
      display: ["M2", "M2"]
"""
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(plot=legacy_plot))))
    assert info.isValid(), info.errors()


# ============================================================
# 10) analysis 构造期 fail-fast（模型级/解析级都抛 RuntimeError）
# ============================================================

def test_analysis_raises_runtime_error_on_invalid_configs(tmp_path):
    unknown_res_chains = _CHAINS.replace(
        "- [J: 1, P: -1]: [phi1680]", "- [J: 1, P: -1]: [no_such_res]"
    )
    cases = [
        ("missing_file", None),
        ("external_chains_missing",
         _config(constraints="Constraints:\n  chains: no_such_filter.txt\n")),
        ("unknown_resonance", _config(chains=unknown_res_chains)),
        ("filter_selects_nothing",
         _config(constraints='Constraints:\n  chains: ["zzz_no_match"]\n')),
        ("no_chains", _config(chains="")),
    ]
    for index, (label, text) in enumerate(cases):
        if text is None:
            path = tmp_path / "does_not_exist_for_analysis.yml"
        else:
            path = _write(tmp_path, text, f"invalid_{index}_{label}.yml")
        with pytest.raises(RuntimeError, match="invalid config"):
            ctpwa.analysis(str(path))


# ============================================================
# 11) 空 JP 块 / 空中间态：跳过 chain（用户确认语义）
#   空 JP 块只忽略该块；被 chain 使用的中间态剪完为空 → 整条 chain 跳过（warning）；
#   全部 chain 被跳过 → DecayInfo 仍 invalid（模型级错误）/ analysis 抛 RuntimeError。
#   非空 JP 块的真实错误仍是硬错误。
# ============================================================

def _chain_names(info):
    return [chain.name for chain in info.chains()]


def test_empty_jp_block_ignored_while_other_jp_kept_expanded(tmp_path, capfd):
    """expanded: [J,P]: [] / null 只忽略该块，同链其它非空 JP 块仍展开。"""
    base_info = ctpwa.decayinfo(str(_write(tmp_path, _config(), "base.yml")))
    assert base_info.isValid(), base_info.errors()
    assert base_info.nAmplitudes() > 0

    chains = _CHAINS.replace(
        "      - [J: 1, P: -1]: [phi1680]\n",
        "      - [J: 1, P: -1]: [phi1680]\n"
        "      - [J: 0, P: +1]: []\n"
        "      - [J: 2, P: -1]:\n",
    )
    capfd.readouterr()
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(chains=chains), "cfg.yml")))
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert list(info.errors()) == []
    assert _chain_names(info) == ["chain1"]
    assert list(info.amplitudeNames()) == list(base_info.amplitudeNames())
    assert info.nAmplitudes() == base_info.nAmplitudes()
    # 两个空 JP 块只打印 stderr warning，且不引入任何振幅。
    assert cap.err.count("ignoring empty JP block") == 2
    assert "R_KK" in cap.err
    assert "J=0, P=+1" in cap.err and "J=2, P=-1" in cap.err


@pytest.mark.parametrize(
    "bad_rkk",
    [
        "    R_bad:\n      - [J: 1, P: -1]: []\n",
        "    R_bad: []\n",
        "    R_bad:\n",
    ],
)
def test_chain_with_only_empty_jp_skipped_other_chain_kept_expanded(
    tmp_path, capfd, bad_rkk
):
    """expanded: 被使用中间态全空（[]/null/空 JP 块）→ 跳过整条 chain，其它链正常。"""
    base_info = ctpwa.decayinfo(str(_write(tmp_path, _config(), "base.yml")))
    assert base_info.isValid(), base_info.errors()
    assert base_info.nAmplitudes() > 0

    chains = _CHAINS + (
        "  chain2:\n"
        "    decay:\n"
        "      - Jpsi: [Kp, R_bad]\n"
        "      - R_bad: [Km, eta]\n"
        + bad_rkk
    )
    capfd.readouterr()
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(chains=chains), "cfg.yml")))
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert list(info.errors()) == []
    assert _chain_names(info) == ["chain1"]
    assert list(info.amplitudeNames()) == list(base_info.amplitudeNames())
    assert "skipping decay chain 'chain2'" in cap.err
    assert "empty JP block for intermediate 'R_bad'" in cap.err


@pytest.mark.parametrize(
    "unused",
    [
        "    R_unused: []\n",
        "    R_unused:\n",
        "    R_unused:\n      - [J: 0, P: +1]: []\n",
    ],
)
def test_unused_empty_intermediate_pruned_without_killing_chain(
    tmp_path, capfd, unused
):
    """未被 decay steps 使用的空中间态只剪掉条目，不应误杀 chain。"""
    base_info = ctpwa.decayinfo(str(_write(tmp_path, _config(), "base.yml")))
    assert base_info.isValid(), base_info.errors()
    assert base_info.nAmplitudes() > 0

    capfd.readouterr()
    info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(chains=_CHAINS + unused), "cfg.yml"))
    )
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert list(info.errors()) == []
    assert _chain_names(info) == ["chain1"]
    assert list(info.amplitudeNames()) == list(base_info.amplitudeNames())
    assert "R_unused" in cap.err
    assert "ignoring empty JP block" in cap.err
    assert "skipping decay chain" not in cap.err


@pytest.mark.parametrize(
    "label,chains",
    [
        (
            "expanded_explicit",
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n      - [J: 1, P: -1]: []\n",
        ),
        (
            "expanded_list",
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK: []\n",
        ),
        (
            "expanded_null",
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n",
        ),
        (
            "compact_explicit",
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n        - [J: 1, P: -1]: []\n",
        ),
        (
            "compact_list",
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK: []\n",
        ),
        (
            "compact_null",
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n",
        ),
        (
            "compact_auto_empty",
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n        - []\n",
        ),
    ],
)
def test_all_chains_empty_jp_model_invalid_and_analysis_raises(tmp_path, label, chains):
    """所有 chain 都被空 JP 跳过：模型仍 invalid（明确错误），analysis 抛 RuntimeError。"""
    info, _, _ = _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "skipped",
        "empty jp",
        "chain1",
        from_analysis=True,
        name=f"all_empty_jp_{label}.yml",
    )
    assert info.nAmplitudes() == 0


def test_empty_jp_block_ignored_while_other_jp_kept_compact(tmp_path, capfd):
    """compact: 显式 JP 空块（[] / null）只忽略该块，其余非空块仍展开。"""
    base_info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(chains=_COMPACT_CHAINS), "base.yml"))
    )
    assert base_info.isValid(), base_info.errors()
    assert base_info.nAmplitudes() > 0

    chains = _COMPACT_CHAINS.replace(
        "        - [J: 1, P: -1]: [phi1680]\n",
        "        - [J: 1, P: -1]: [phi1680]\n"
        "        - [J: 0, P: +1]: []\n"
        "        - [J: 2, P: -1]:\n",
    )
    capfd.readouterr()
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(chains=chains), "cfg.yml")))
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert list(info.errors()) == []
    assert _chain_names(info) == ["chain1_R_KK"]
    assert list(info.amplitudeNames()) == list(base_info.amplitudeNames())
    assert info.nAmplitudes() == base_info.nAmplitudes()
    assert cap.err.count("ignoring empty JP block") == 2
    assert "R_KK" in cap.err


@pytest.mark.parametrize(
    "entries,needle",
    [
        # auto-detect 空块被忽略，非空 auto-detect 块保留（与显式 [J,P] 同一模型）
        ("        - [phi1680]\n        - []\n", "auto-detect resonance list is empty"),
        # 显式空 JP 块 + 非空 auto-detect 块混合
        ("        - [J: 0, P: +1]: []\n        - [phi1680]\n", "ignoring empty JP block"),
    ],
)
def test_compact_auto_detect_empty_jp_ignored(tmp_path, capfd, entries, needle):
    """compact auto-detect：空列表项按空 JP 块忽略，非空条目仍生效。"""
    base_info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(chains=_COMPACT_CHAINS), "base.yml"))
    )
    assert base_info.isValid(), base_info.errors()
    chains = _COMPACT_CHAINS.replace(
        "      R_KK:\n        - [J: 1, P: -1]: [phi1680]\n",
        "      R_KK:\n" + entries,
    )
    capfd.readouterr()
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(chains=chains), "cfg.yml")))
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert list(info.errors()) == []
    assert list(info.amplitudeNames()) == list(base_info.amplitudeNames())
    assert needle in cap.err


_COMPACT_TWO_CHANNELS = """\
DecayChains:
  chain1:
    Jpsi:
      - [eta, R_KK]
      - [Kp, R_Keta]
    R_KK: [Kp, Km]
    R_Keta: [Km, eta]
    intermediates:
{rkk_entry}      R_Keta:
        - [J: 1, P: -1]: [phi1680]
"""

_COMPACT_ONLY_KETA = """\
DecayChains:
  chain1:
    Jpsi:
      - [Kp, R_Keta]
    R_Keta: [Km, eta]
    intermediates:
      R_Keta:
        - [J: 1, P: -1]: [phi1680]
"""


@pytest.mark.parametrize(
    "rkk_entry",
    [
        "      R_KK: []\n",
        "      R_KK:\n",
        "      R_KK:\n        - [J: 1, P: -1]: []\n",
        "      R_KK:\n        - []\n",
    ],
)
def test_compact_chain_with_empty_jp_skipped_other_kept(tmp_path, capfd, rkk_entry):
    """compact: R_KK（含 decay mode）JP 为空 → 整条 R_KK chain 跳过，R_Keta chain 保留。"""
    base_info = ctpwa.decayinfo(
        str(_write(tmp_path, _config(chains=_COMPACT_ONLY_KETA), "base.yml"))
    )
    assert base_info.isValid(), base_info.errors()
    assert base_info.nAmplitudes() > 0

    chains = _COMPACT_TWO_CHANNELS.format(rkk_entry=rkk_entry)
    capfd.readouterr()
    info = ctpwa.decayinfo(str(_write(tmp_path, _config(chains=chains), "cfg.yml")))
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert list(info.errors()) == []
    assert _chain_names(info) == ["chain1_R_Keta"]
    assert list(info.amplitudeNames()) == list(base_info.amplitudeNames())
    assert "skipping decay chain 'chain1_R_KK'" in cap.err
    assert "R_KK" in cap.err


def test_chain_filter_sees_pruned_chain_list(tmp_path, capfd):
    """空 JP 跳过的 chain 在 Constraints.chains 过滤前移除：过滤计数/结果一致。"""
    chains = _CHAINS + (
        "  chain2:\n"
        "    decay:\n"
        "      - Jpsi: [Kp, R_bad]\n"
        "      - R_bad: [Km, eta]\n"
        "    R_bad:\n"
        "      - [J: 1, P: -1]: []\n"
    )
    constraints = 'Constraints:\n  chains: ["chain1"]\n'
    capfd.readouterr()
    info = ctpwa.decayinfo(
        str(
            _write(
                tmp_path,
                _config(chains=chains, constraints=constraints),
                "cfg.yml",
            )
        )
    )
    cap = capfd.readouterr()

    assert info.isValid(), info.errors()
    assert _chain_names(info) == ["chain1"]
    assert "Chain filter: 1/1 chains selected" in cap.out
    assert "skipping decay chain 'chain2'" in cap.err


def test_empty_jp_blocks_do_not_swallow_non_empty_jp_errors(tmp_path):
    """空 JP 块可忽略，但非空 JP 块的未知共振/未知粒子仍是硬错误（含被跳过链里的）。"""
    cases = [
        (
            "unknown_res_alongside_empty",
            "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
            "      - R_KK: [Kp, Km]\n    R_KK:\n"
            "      - [J: 1, P: -1]: [no_such_res]\n"
            "      - [J: 0, P: +1]: []\n",
            ["unknown resonance", "no_such_res"],
        ),
        (
            "compact_unknown_res_alongside_empty",
            "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n"
            "    intermediates:\n      R_KK:\n"
            "        - [J: 1, P: -1]: [no_such_res]\n"
            "        - [J: 0, P: +1]: []\n",
            ["unknown resonance", "no_such_res"],
        ),
        (
            "skipped_chain_unknown_res_elsewhere",
            _CHAINS
            + "  chain2:\n    decay:\n      - Jpsi: [Kp, R_bad]\n"
            "      - R_bad: [Km, eta]\n    R_bad:\n"
            "      - [J: 1, P: -1]: []\n"
            "    R_other:\n      - [J: 1, P: -1]: [no_such_res]\n",
            ["unknown resonance", "no_such_res"],
        ),
        (
            "skipped_chain_unknown_particle",
            _CHAINS
            + "  chain2:\n    decay:\n      - Jpsi: [Kp, R_bad]\n"
            "      - R_bad: [Kx, eta]\n    R_bad:\n"
            "      - [J: 1, P: -1]: []\n",
            ["unknown particle/intermediate", "kx"],
        ),
    ]
    for index, (label, chains, needles) in enumerate(cases):
        _assert_invalid(
            tmp_path,
            _config(chains=chains),
            *needles,
            name=f"hard_error_{index}_{label}.yml",
            from_analysis=True,
        )


@pytest.mark.parametrize(
    "chains",
    [
        # expanded：顶层没有 R_KK 条目（从未声明）
        "DecayChains:\n  chain1:\n    decay:\n      - Jpsi: [eta, R_KK]\n"
        "      - R_KK: [Kp, Km]\n",
        # compact：没有 intermediates 条目（从未声明）
        "DecayChains:\n  chain1:\n    Jpsi: [[eta, R_KK]]\n    R_KK: [Kp, Km]\n",
    ],
)
def test_undeclared_intermediate_keeps_hard_error(tmp_path, chains):
    """从未声明的中间态不按空 JP 跳过，保留旧的未知粒子/中间态硬错误。"""
    _assert_invalid(
        tmp_path,
        _config(chains=chains),
        "unknown particle/intermediate",
        "r_kk",
        from_analysis=True,
    )


def test_real_config_analysis_constructs_with_empty_jp_block(tmp_path, capfd):
    """真实数据最小 analysis：追加空 JP 块不改变模型；因空 JP 跳过的 chain 不参与振幅。"""
    base_text = absolutize_data_paths(read_config("simple"))
    base_cfg = write_config(tmp_path / "simple_base.yml", base_text)
    extra_empty_cfg = write_config(
        tmp_path / "simple_extra_empty_jp.yml",
        replace_exact(
            base_text,
            "      - [J: 1, P: -1]: [phi1680]\n",
            "      - [J: 1, P: -1]: [phi1680]\n"
            "      - [J: 0, P: +1]: []\n",
            count=1,
        ),
    )
    skipped_chain_cfg = write_config(
        tmp_path / "simple_skipped_chain.yml",
        replace_exact(
            base_text,
            "\nResonances:\n",
            "\n  chain2:\n    decay:\n      - Jpsi: [Kp, R_Keta]\n"
            "      - R_Keta: [Km, eta]\n    R_Keta:\n"
            "      - [J: 1, P: -1]: []\n\nResonances:\n",
            count=1,
        ),
    )

    base = ctpwa.analysis(str(base_cfg))
    try:
        base_nv = base.getNVector()
        base_nt = base.getNFreeTheta()
        base_names = list(base.getAmplitudeNames())
        assert base_nv > 0

        for index, cfg in enumerate((extra_empty_cfg, skipped_chain_cfg)):
            capfd.readouterr()
            ana = ctpwa.analysis(str(cfg))
            cap = capfd.readouterr()
            try:
                assert ana.getNVector() == base_nv
                assert ana.getNFreeTheta() == base_nt
                assert list(ana.getAmplitudeNames()) == base_names
            finally:
                ana.release()
            # 空 JP 块只打印 warning，不改变模型；被跳过链不进入分析。
            assert "ignoring empty JP block" in cap.err
            if index == 1:
                assert "skipping decay chain 'chain2'" in cap.err

        assert _chain_names(ctpwa.decayinfo(str(extra_empty_cfg))) == ["chain1"]
        assert _chain_names(ctpwa.decayinfo(str(skipped_chain_cfg))) == ["chain1"]
    finally:
        base.release()
