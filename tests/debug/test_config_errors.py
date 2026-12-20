"""L1 debug 层：配置解析/校验常见失败模式的最小复现（新命名 smoke）。

层：debug（debug_core）。抓的 bug：ConfigParser 把解析错误降级成 warning
（留下 isValid()==True 的半配置）、缺少 Particles/Data/DecayChains/Resonances
不报错、analysis 对无效配置不 fail-fast、声明缺失数据文件时 analysis 挂起或
返回半初始化对象。
环境：CPU 构建即可；全部为纯解析/失败路径，不读真实数据。

与 functional/test_config_validation.py 的分工：完整 89 例（负例矩阵/外部文件/
Plot/兼容性扫描）在 L2；这里只保留最常见的 10 类快速调试入口，使用新测试名。
"""

import pytest

import ctpwa
from support.configs import derive_config, write_config

pytestmark = pytest.mark.debug_core

# 故意指向不存在的路径：ConfigParser 不应在解析阶段检查数据文件是否存在。
MISSING_DATA = "/__ctpwa_config_validation_missing__/no_such_data.dat"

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

# simple.yml 中声明的数据文件（相对 tests/ 解析）。
_SIMPLE_DATA_FILES = {
    "data": "./data/test_data.dat",
    "phsp": "./data/test_phsp.dat",
    "bkg": "./data/test_sideband.dat",
}


def _config(
    *,
    particles: str = _PARTICLES,
    data: str = _DATA,
    chains: str = _CHAINS,
    resonances: str = _RESONANCES,
    constraints: str = "",
) -> str:
    """拼接一个 config；传空字符串表示省略该 section。"""
    parts = [part for part in (particles, data, chains, resonances, constraints) if part]
    return "\n".join(part.strip("\n") for part in parts) + "\n"


def _write(tmp_path, text: str, name: str = "config.yml"):
    return write_config(tmp_path / name, text)


def _assert_invalid(tmp_path, text: str, *needles: str, name: str = "config.yml"):
    """断言配置无效：DecayInfo.isValid()==False 且 errors() 带可诊断信息。"""
    path = _write(tmp_path, text, name)
    info = ctpwa.decayinfo(str(path))
    assert not info.isValid(), (
        f"配置应无效，但 DecayInfo.isValid()=True; path={path}, errors={list(info.errors())}"
    )
    errs = list(info.errors())
    assert errs, f"无效配置必须通过 DecayInfo.errors() 暴露诊断信息: {path}"
    joined = "\n".join(errs).lower()
    for needle in needles:
        assert needle.lower() in joined, (
            f"errors() 中缺少 {needle!r}; path={path}, errors={errs}"
        )
    return info, path


# ============================================================
# 1) 文件 / YAML / 根结构
# ============================================================

def test_missing_config_file_smoke(tmp_path):
    """不存在的 config：DecayInfo 可查询无效原因；analysis 构造期显式失败。"""
    path = tmp_path / "does_not_exist.yml"
    info = ctpwa.decayinfo(str(path))
    assert not info.isValid(), f"缺失文件应无效: {path}"
    joined = "\n".join(info.errors()).lower()
    assert "load config file" in joined, f"errors 应说明加载失败: {list(info.errors())}"
    with pytest.raises(RuntimeError, match="invalid config"):
        ctpwa.analysis(str(path))


def test_yaml_syntax_error_smoke(tmp_path):
    """YAML 语法错必须在解析阶段被捕获并暴露原始错误位置。"""
    text = "Particles:\n  Jpsi: {J: 1, P: -1, mass: 3.0\nData:\n  order: [Kp]\n"
    _assert_invalid(tmp_path, text, "load config file", name="bad_syntax.yml")
    with pytest.raises(RuntimeError, match="invalid config"):
        ctpwa.analysis(str(tmp_path / "bad_syntax.yml"))


def test_root_not_mapping_smoke(tmp_path):
    """根节点不是 mapping 的 YAML 不能当成空配置继续。"""
    _assert_invalid(tmp_path, "- Particles\n- Data\n", "top-level yaml mapping",
                    name="root_list.yml")
    with pytest.raises(RuntimeError, match="invalid config"):
        ctpwa.analysis(str(tmp_path / "root_list.yml"))


# ============================================================
# 2) Particles / Data 结构
# ============================================================

@pytest.mark.parametrize(
    "particles,needle",
    [
        ("", "particles section is missing"),
        (
            _PARTICLES.replace("mass: 0.5478", "mass: -0.1"),
            "mass must be >= 0",
        ),
    ],
)
def test_missing_particles_smoke(tmp_path, particles, needle):
    """Particles 缺失或字段非法（如负质量）必须报错。"""
    _assert_invalid(tmp_path, _config(particles=particles), needle,
                    name="bad_particles.yml")


@pytest.mark.parametrize(
    "data,needle",
    [
        (
            f'Data:\n  order: "Kp,Km,eta"\n  data: [dat, "{MISSING_DATA}"]\n',
            "data.order must be a sequence",
        ),
        (
            f'Data:\n  order: [Kp, Km, Zzz]\n  data: [dat, "{MISSING_DATA}"]\n',
            "data.order references unknown particle",
        ),
    ],
)
def test_bad_data_section_smoke(tmp_path, data, needle):
    """Data 段结构错（order 非序列/引用未知粒子）必须报错。"""
    _assert_invalid(tmp_path, _config(data=data), needle, name="bad_data.yml")


@pytest.mark.parametrize("missing_key", ["data", "phsp"])
def test_missing_data_file_fails_fast_smoke(tmp_path, missing_key):
    """声明了缺失数据文件：DecayInfo 仍有效（host-only），analysis 运行期显式失败。"""
    missing = tmp_path / f"__missing_{missing_key}__.dat"
    old = f'"{_SIMPLE_DATA_FILES[missing_key]}"'
    cfg = derive_config(
        tmp_path,
        "simple",
        replacements=[(old, f'"{missing}"')],
        name=f"simple_missing_{missing_key}.yml",
    )
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid(), f"DecayInfo 不应检查 Data 文件是否存在: {info.errors()}"
    assert list(info.errors()) == [], f"合法静态模型不应有 errors: {info.errors()}"

    with pytest.raises(RuntimeError) as exc:
        ctpwa.analysis(str(cfg))
    msg = str(exc.value)
    hint = ("data", "phsp", "missing", "file", "open", "read", "文件", "读取")
    assert missing.name in msg or any(h in msg.lower() or h in msg for h in hint), (
        f"analysis 因缺失 {missing_key} 失败时应给出可行动诊断（文件名/读取失败原因），"
        f"实际异常信息: {msg!r}"
    )


# ============================================================
# 3) DecayChains / Resonances 模型级错误
# ============================================================

@pytest.mark.parametrize(
    "chains,needle",
    [
        ("", "decaychains"),
        ("DecayChains: {}\n", "decaychains"),
    ],
)
def test_missing_decaychains_smoke(tmp_path, chains, needle):
    """无 DecayChains / 空 DecayChains 的配置不是物理模型。"""
    _assert_invalid(tmp_path, _config(chains=chains), needle, name="no_chains.yml")


def test_resonances_missing_model_smoke(tmp_path):
    """Resonances 条目缺 model 字段必须报错（不能落回某个默认线形）。"""
    resonances = """\
Resonances:
  phi1680:
    J: 1
    P: -1
    parameters: [1.66, 0.125]
"""
    _assert_invalid(tmp_path, _config(resonances=resonances), "missing model",
                    name="res_no_model.yml")


def test_unknown_resonance_smoke(tmp_path):
    """intermediate 引用未知共振态必须报错（并指出名字）。"""
    chains = _CHAINS.replace("- [J: 1, P: -1]: [phi1680]",
                             "- [J: 1, P: -1]: [no_such_res]")
    _assert_invalid(tmp_path, _config(chains=chains), "unknown resonance", "no_such_res",
                    name="unknown_res.yml")


# ============================================================
# 4) analysis 构造期 fail-fast
# ============================================================

def test_analysis_construct_fails_fast_smoke(tmp_path):
    """模型级错误（未知共振态/无链）在 analysis 构造期抛 RuntimeError。"""
    unknown_chains = _CHAINS.replace("- [J: 1, P: -1]: [phi1680]",
                                     "- [J: 1, P: -1]: [no_such_res]")
    cases = {
        "unknown_resonance": _config(chains=unknown_chains),
        "no_chains": _config(chains=""),
    }
    for label, text in cases.items():
        path = _write(tmp_path, text, f"invalid_{label}.yml")
        with pytest.raises(RuntimeError, match="invalid config"):
            ctpwa.analysis(str(path))
