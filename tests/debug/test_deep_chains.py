"""L1 debug 层：深层衰变链展开（DFS 多分支 + 同名兄弟递增去重）。

层：debug（extended）。抓的 bug：深层链展开多分支漏/重、同名兄弟配对错误
（同一末态粒子被两个兄弟同时占用）、实例序号退化、Analysis 端构建与展开结果
不一致（链/分波数错）。
环境：CPU 即可（host 链展开 + ppbar_2pi0 构造；不需要 GPU/数据）。

- deep_4pi0.yml: 对称同名中间态 R_2pi0+R_2pi0（链 A）与 3 级深层链（链 B）。
- ppbar_2pi0.yml: π⁺π⁻π⁺π⁻ 场景，R_2pi0 有 4 种模式——非等价配对必须恰为
  2 条链（{pip1,pim1}+{pip2,pim2} 与 {pip1,pim2}+{pip2,pim1}），
  同一 π 被两个兄弟同时使用（如 {pip1,pim1}+{pip2,pim1}）不允许出现。

原实现通过 ``DecayInfo.print()`` + ctypes flush 捕获 stdout 断言；这里改为
直接断言 ChainView 的结构数据（name/topology/steps），不依赖 stdout 缓冲。
"""

import ctpwa
from support.paths import CONFIGS_DIR


def _decay_chains(name: str):
    info = ctpwa.decayinfo(str(CONFIGS_DIR / f"{name}.yml"))
    assert info.isValid(), f"{name}: DecayInfo 无效: {info.errors()}"
    return info, list(info.chains())


def test_deep_4pi0_symmetric_and_3level_chains():
    """对称兄弟各配对一次 + 3 级深层链，共 2 条；链名含完整中间态路径。"""
    info, chains = _decay_chains("deep_4pi0")
    assert len(chains) == 2, f"deep_4pi0 应有 2 条链，实际 {[c.name for c in chains]}"
    by_name = {c.name: c for c in chains}
    names = list(by_name)
    assert names == [
        "decay1_R_4pi0_R_2pi0",
        "decay1_R_4pi0_R_3pi0_R_2pi0",
    ], f"链名/顺序异常: {names}"

    # 链 A: R_2pi0 两种模式各一次（不重名），无实例序号。
    chain_a = by_name["decay1_R_4pi0_R_2pi0"]
    assert chain_a.topology == (
        "Jpsi→gamma+R_4pi0_R_4pi0→R_2pi0+R_2pi0_R_2pi0→pi03+pi04_R_2pi0→pi01+pi02"
    ), f"链 A topology 异常: {chain_a.topology}"
    assert chain_a.steps == [
        "Jpsi->gamma+R_4pi0",
        "R_4pi0->R_2pi0+R_2pi0",
        "R_2pi0->pi03+pi04",
        "R_2pi0->pi01+pi02",
    ], f"链 A steps 异常: {chain_a.steps}"

    # 链 B: 3 级深层，链名含完整路径。
    chain_b = by_name["decay1_R_4pi0_R_3pi0_R_2pi0"]
    assert chain_b.topology == (
        "Jpsi→gamma+R_4pi0_R_4pi0→pi01+R_3pi0_R_3pi0→pi02+R_2pi0_R_2pi0→pi03+pi04"
    ), f"链 B topology 异常: {chain_b.topology}"
    assert chain_b.steps == [
        "Jpsi->gamma+R_4pi0",
        "R_4pi0->pi01+R_3pi0",
        "R_3pi0->pi02+R_2pi0",
        "R_2pi0->pi03+pi04",
    ], f"链 B steps 异常: {chain_b.steps}"

    # 恰好 2 条链（无多余分支：pi01/pi02 不得被链 A 的 R_2pi0 占用）。
    assert sum(name.startswith("decay1_R_4pi0") for name in names) == 2, names
    assert "decay1_R_4pi0_R_2pi0_0" not in by_name, f"链名不应带序号: {names}"
    assert len(info.exactchains()) == 2, f"exactchains 数异常: {info.exactchains()}"


def test_ppbar_two_pairings_exactly():
    """4 模式 → 恰 2 条链：{pip1,pim1}+{pip2,pim2} 与 {pip1,pim2}+{pip2,pim1}。"""
    info, chains = _decay_chains("ppbar_2pi0")
    names = [c.name for c in chains]
    assert len(chains) == 2, f"ppbar_2pi0 应有 2 条链，实际 {names}"
    assert names == [
        "decay1_R_4pi0_R_2pi0_0",
        "decay1_R_4pi0_R_2pi0_1",
    ], f"链名异常: {names}"
    by_name = {c.name: c for c in chains}
    assert by_name["decay1_R_4pi0_R_2pi0_0"].topology == (
        "Jpsi→gamma+R_4pi0_R_4pi0→R_2pi0+R_2pi0_R_2pi0→pip1+pim1_R_2pi0→pip2+pim2"
    ), f"链 0 topology 异常: {by_name['decay1_R_4pi0_R_2pi0_0'].topology}"
    assert by_name["decay1_R_4pi0_R_2pi0_0"].steps == [
        "Jpsi->gamma+R_4pi0",
        "R_4pi0->R_2pi0+R_2pi0",
        "R_2pi0->pip1+pim1",
        "R_2pi0->pip2+pim2",
    ], f"链 0 steps 异常: {by_name['decay1_R_4pi0_R_2pi0_0'].steps}"
    assert by_name["decay1_R_4pi0_R_2pi0_1"].topology == (
        "Jpsi→gamma+R_4pi0_R_4pi0→R_2pi0+R_2pi0_R_2pi0→pip1+pim2_R_2pi0→pip2+pim1"
    ), f"链 1 topology 异常: {by_name['decay1_R_4pi0_R_2pi0_1'].topology}"
    assert by_name["decay1_R_4pi0_R_2pi0_1"].steps == [
        "Jpsi->gamma+R_4pi0",
        "R_4pi0->R_2pi0+R_2pi0",
        "R_2pi0->pip1+pim2",
        "R_2pi0->pip2+pim1",
    ], f"链 1 steps 异常: {by_name['decay1_R_4pi0_R_2pi0_1'].steps}"

    # 同一 π 不被两个兄弟同时使用（{0,0}+{2,0}... 类错误配对）。
    # topology 使用与旧 print 输出相同的共振名/箭头格式。
    all_topologies = " | ".join(chain.topology for chain in chains)
    for bad in (
        "R_2pi0→pip2+pim1_R_2pi0→pip2+pim1",  # pim1 双用
        "R_2pi0→pip1+pim1_R_2pi0→pip1+pim2",  # pip1 双用
        "R_2pi0→pip2+pim2_R_2pi0→pip2+pim2",  # 全同（去重失败）
    ):
        assert bad not in all_topologies, f"非法配对出现: {bad}"
    # 排序退化 {2,·}/{3,·}（无候选）与等价配对 {0,2}/{1,3} 不生成。
    assert sum(name.startswith("decay1_R_4pi0_R_2pi0_") for name in names) == 2, names
    assert len(info.exactchains()) == 2, f"exactchains 数异常: {info.exactchains()}"


def test_ppbar_analysis_builds_valid_waves(fresh_analysis):
    """2 条链 × X4pi0 2 分波 = 4 个耦合参数，Analysis 端构建无误（ONE 无 theta）。"""
    ana = fresh_analysis("ppbar_2pi0")
    assert ana.getNVector() == 4, (
        f"ppbar_2pi0: nVector 应为 4（2 链 × 2 分波），实际 {ana.getNVector()}"
    )
    assert ana.getNFreeTheta() == 0, (
        f"ppbar_2pi0: X4pi0 为 ONE 模型，nFreeTheta 应为 0，实际 {ana.getNFreeTheta()}"
    )
