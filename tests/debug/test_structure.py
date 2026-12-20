"""L1 debug 层：config 解析、参数数量与 trans 折叠结构不变量（host/轻量）。

层：debug（extended）。抓的 bug：config 初始化失败、外部共振态文件与内联不等价、
同 [J,P] 块被覆盖/重复、ls 白名单不生效、chains 文件过滤不生效、trans 折叠不
减少自由耦合、参数名数量/唯一性/折叠残留名字错位、自由共振参数形状错。
环境：CPU 构建即可；不调用 getNLL（纯结构查询；分析构造由 shared fixture 复用）。

与 functional/test_device_manager.py 的分工：DeviceManager/capacity 7 例在 L2；
本文件只保留 config/参数/trans 结构用例（来自旧 test_structure.py 的 17 例）。
"""

import pytest

import ctpwa
from support.asserts import assert_close
from support.paths import CONFIGS_DIR


def _ctx(key: str, ana=None) -> str:
    extra = ""
    if ana is not None:
        extra = (
            f", nVector={ana.getNVector()}, nTheta={ana.getNFreeTheta()}, "
            f"nParams={ana.getNParams()}"
        )
    return f"backend={ctpwa.backend()}, config={key}{extra}"


# ============================================================
# config 加载
# ============================================================

@pytest.mark.parametrize("config_key", ["simple", "no_trans", "with_trans", "simple_ext"])
def test_config_loads(make_analysis, config_key):
    """所有 config 都能正确初始化。"""
    ana = make_analysis(config_key)
    assert ana.isValid(), f"{config_key}.yml 初始化失败 ({_ctx(config_key, ana)})"
    assert ana.getNVector() > 0, f"自由耦合参数数应为正 ({_ctx(config_key, ana)})"


def test_external_resonance_equivalent(make_analysis):
    """Resonances 引用外部文件 (simple_ext) 与内联 (simple) 必须完全等价。"""
    ana_inline = make_analysis("simple")
    ana_ext = make_analysis("simple_ext")
    assert ana_ext.isValid(), f"simple_ext.yml 初始化失败 ({_ctx('simple_ext', ana_ext)})"
    assert ana_ext.getNVector() == ana_inline.getNVector(), (
        f"nVector 不一致 ({_ctx('simple_ext', ana_ext)} vs simple)"
    )
    assert ana_ext.getNFreeTheta() == ana_inline.getNFreeTheta(), (
        f"nFreeTheta 不一致 ({_ctx('simple_ext', ana_ext)} vs simple)"
    )
    assert ana_ext.getNParams() == ana_inline.getNParams(), (
        f"nParams 不一致 ({_ctx('simple_ext', ana_ext)} vs simple)"
    )
    # 共振态解析结果（自由参数初值矩阵）应逐元素一致
    assert_close(
        ana_ext.getFreeResParams(), ana_inline.getFreeResParams(),
        rtol=1e-12, atol=1e-12, name="getFreeResParams(simple_ext) vs simple",
        context={"backend": ctpwa.backend()},
    )


def test_same_jp_blocks_merge():
    """同一 intermediate 下两个相同 [J,P] 块必须合并：不丢共振态、不重复。

    回归背景（Info.cu）: intermediate_resonance_map 用赋值而非累加，后一个
    [J,P] 块覆盖前一个 → 前一块的共振态整条丢失，后一块被列两次。症状:
    图例名重复、干涉矩阵出现逐元素相同的两行、振幅成为全同复制（Hessian
    出现精确零方向）。真实案例: J/psi → omega K_S K_S 的 R_Ksomega 写成
      - [J: 1, P: 1]: [K1_1400]
      - [J: 1, P: 1]: [K1_1270]
    → K1_1400 消失、K1_1270 振幅 ×2。
    """
    di = ctpwa.decayinfo(str(CONFIGS_DIR / "dupjp.yml"))
    assert di.isValid(), f"dupjp: DecayInfo 无效: {di.errors()}"
    waves = list(di.resonanceNames())
    amps = list(di.amplitudeNames())

    assert len(waves) == len(set(waves)), f"wave 名重复（索引撞车）: {waves}"
    assert len(amps) == len(set(amps)), "振幅名重复"
    assert sum("phi1680" in w for w in waves) == 1, f"phi1680 应恰好 1 条 wave: {waves}"
    assert sum("phi2170" in w for w in waves) == 1, f"phi2170 应恰好 1 条 wave: {waves}"
    assert any("phi1680" in a for a in amps), "phi1680 的振幅被丢掉了"
    assert any("phi2170" in a for a in amps), "phi2170 的振幅被丢掉了"


def test_ls_filter_reduces_waves(make_analysis):
    """sl 分波白名单应减少 SL 组合数（4 → 1），并保持其余结构一致。"""
    ana_base = make_analysis("ls_filter")
    ana_filt = make_analysis("ls_filter_constrained")
    assert ana_base.getNVector() == 4, (
        f"基线应为 4 个分波, 实际 {ana_base.getNVector()} ({_ctx('ls_filter', ana_base)})"
    )
    assert ana_filt.getNVector() == 1, (
        f"约束后应为 1 个分波, 实际 {ana_filt.getNVector()} "
        f"({_ctx('ls_filter_constrained', ana_filt)})"
    )
    # 约束只影响 SL 组合，不改变共振态自由参数
    assert ana_filt.getNFreeTheta() == ana_base.getNFreeTheta(), (
        f"free theta 不应变化: filt={ana_filt.getNFreeTheta()}, "
        f"base={ana_base.getNFreeTheta()}"
    )


def test_chain_filter_file(make_analysis):
    """Constraints.chains 外部文件过滤: 匹配 chain1 → 与 simple 完全等价。"""
    ana_simple = make_analysis("simple")
    ana_filt = make_analysis("simple_filtered")
    assert ana_filt.isValid(), f"simple_filtered.yml 初始化失败 ({_ctx('simple_filtered', ana_filt)})"
    assert ana_filt.getNVector() == ana_simple.getNVector(), (
        f"过滤后 nVector 应与 simple 一致 ({_ctx('simple_filtered', ana_filt)} vs simple)"
    )
    assert ana_filt.getNFreeTheta() == ana_simple.getNFreeTheta(), (
        f"free theta 应与 simple 一致 ({_ctx('simple_filtered', ana_filt)} vs simple)"
    )


def test_config_load_nonexistent_fails():
    """不存在的 config：analysis 构造期显式失败；DecayInfo 可查询无效原因。

    INV-06：配置解析/模型校验失败必须显式失败，不能生成“有效但空”的分析对象。
    DecayInfo 仍允许构造为 isValid()==False（host-only 诊断/打印）。
    """
    path = CONFIGS_DIR / "does_not_exist_for_structure.yml"
    with pytest.raises(RuntimeError, match="invalid config/model"):
        ctpwa.analysis(str(path))
    di = ctpwa.decayinfo(str(path))
    assert not di.isValid(), f"缺失 config 应无效: {path}"
    assert di.errors(), "无效配置应带可诊断的 errors()"


# ============================================================
# 参数数量一致性
# ============================================================

def test_n_params_consistency(make_analysis):
    """getNParams() == 2 * n_vector + n_theta。"""
    for key in ["simple", "no_trans", "with_trans"]:
        ana = make_analysis(key)
        expected = 2 * ana.getNVector() + ana.getNFreeTheta()
        assert ana.getNParams() == expected, (
            f"{key}: getNParams 不一致: {ana.getNParams()} != {expected} "
            f"({_ctx(key, ana)})"
        )


def test_param_names_count_matches(make_analysis):
    """参数名数量必须等于实际自由参数数（每个复数参数一个名字）。

    回归案例 1：trans 折叠后 getParamNames 仍返回全部振幅名（含折叠的）。
    回归案例 2：trans 折叠后 resonanceParamNames 返回重复的 theta 名。
    """
    for key in ["simple", "no_trans", "with_trans"]:
        ana = make_analysis(key)
        names = ana.getParamNames()
        expected = ana.getNVector() + ana.getNFreeTheta()
        assert len(names) == expected, (
            f"{key}: 参数名数 {len(names)} != 自由参数数 {expected} "
            f"(nVector={ana.getNVector()}, nTheta={ana.getNFreeTheta()}); "
            f"{_ctx(key, ana)}"
        )


def test_param_names_unique_with_trans(make_analysis):
    """with_trans: 参数名必须唯一（trans 折叠后每个参数一个名字）。

    回归案例：K1_1410_mass 出现两次（被折叠 chain 的重复 slot 名）。
    """
    ana = make_analysis("with_trans")
    names = ana.getParamNames()
    dup = [n for n in names if names.count(n) > 1]
    assert len(set(names)) == len(names), (
        f"with_trans: 参数名有重复: {dup} ({_ctx('with_trans', ana)})"
    )


def test_no_folded_names_in_params(make_analysis):
    """with_trans 时，被折叠链（Km 反冲）的振幅名不应出现在参数名中。

    回归案例：vspace 模式 getParamNames 返回全部 28 个振幅名（含 10 个折叠的）。
    振幅名格式为拓扑名（如 "Jpsi→Km+K1_1410_SL(...)"），
    R_Keta_1（Km 反冲）的振幅名以 "Jpsi→Km+" 开头。
    """
    ana = make_analysis("with_trans")
    names = ana.getParamNames()
    folded = [n for n in names if n.startswith("Jpsi→Km+")]
    assert not folded, (
        f"被折叠的 R_Keta_1（Km 反冲）振幅名不应出现: {folded} ({_ctx('with_trans', ana)})"
    )
    # 正向检查：Kp 反冲的 R_Keta_0 振幅名应出现
    kp_names = [n for n in names if n.startswith("Jpsi→Kp+")]
    assert len(kp_names) > 0, (
        f"R_Keta_0（Kp 反冲）振幅名应出现在参数名中 ({_ctx('with_trans', ana)})"
    )


# ============================================================
# trans 折叠
# ============================================================

def test_trans_folding_reduces_n_free(make_analysis):
    """有 trans 时自由耦合参数数必须小于无 trans 时。

    no_trans: 6 个振幅（2 R_KK + 2 R_Keta_0 + 2 R_Keta_1）
    with_trans: 4 个（R_Keta_1 折叠进 R_Keta_0）
    """
    ana_no = make_analysis("no_trans")
    ana_tr = make_analysis("with_trans")
    assert ana_tr.getNVector() < ana_no.getNVector(), (
        f"trans 应减少自由参数数: no_trans={ana_no.getNVector()}, "
        f"with_trans={ana_tr.getNVector()}"
    )


def test_trans_folding_exact_count(make_analysis):
    """with_trans 的具体参数数量（与 config 结构强相关）。

    no_trans: R_KK×2 + R_Keta_0×2 + R_Keta_1×2 = 6 个耦合参数
    with_trans: R_KK×2 + R_Keta_0×2 = 4 个（R_Keta_1 折叠）
    """
    ana_no = make_analysis("no_trans")
    ana_tr = make_analysis("with_trans")
    assert ana_no.getNVector() == 6, (
        f"no_trans 应为 6 个自由耦合参数，实际 {ana_no.getNVector()} "
        f"({_ctx('no_trans', ana_no)})"
    )
    assert ana_tr.getNVector() == 4, (
        f"with_trans 应为 4 个自由耦合参数，实际 {ana_tr.getNVector()} "
        f"({_ctx('with_trans', ana_tr)})"
    )


def test_deep_trans_folding_exact_count(make_analysis):
    """深层 trans 约束（默认 chain×step / FREEPARAMS 参数化）:
    R_Keta 是 R_chic1 的子中间态（链名不含 R_Keta_N 子串）。

    约束 [R_Keta_0, R_Keta_1]: 1 按“中间态实例序号”语义匹配:
    16 条振幅，R_Keta_1 折叠进 R_Keta_0 → chain×step 参数化下 2 chain + 2 step = 4 参数；
    若未折叠应为 8。比率 1.0 回归: 折叠判定不能依赖 ratio≠1（trans 值可为 1）。
    （vspace 逐振幅参数化下折叠后为 8 —— 见 c22fd07 时期的语义）
    """
    ana = make_analysis("with_deep_trans")
    assert ana.getNVector() == 4, (
        "with_deep_trans(chain×step) 应为 4 个自由耦合参数（R_Keta_1 折叠, 4/8），"
        f"实际 {ana.getNVector()} ({_ctx('with_deep_trans', ana)})"
    )


# ============================================================
# 共振态自由参数
# ============================================================

def test_free_res_params(make_analysis):
    """自由共振态参数信息 [init, lower, upper] 形状正确。"""
    ana = make_analysis("simple")
    info = ana.getFreeResParams()  # [3, n_res]
    assert info.shape[0] == 3, (
        f"自由共振态参数应为 [3, n_res]，实际 shape={tuple(info.shape)} "
        f"({_ctx('simple', ana)})"
    )
    n_theta = ana.getNFreeTheta()
    assert info.shape[1] == n_theta, (
        f"getFreeResParams 与 getNFreeTheta 不一致: {info.shape[1]} != {n_theta} "
        f"({_ctx('simple', ana)})"
    )
    # 下界 < 上界
    for i in range(n_theta):
        assert info[1, i] < info[2, i], (
            f"参数 {i} 下界应小于上界: lower={info[1, i].item()}, upper={info[2, i].item()}"
        )
