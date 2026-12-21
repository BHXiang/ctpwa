"""静态合同：AmpProgram 只消费 ChainInfo 的已展开结果（INV-01）。

层：contracts（三层之外）。抓的 bug：AmpProgram.cu 在运行期重新做模型展开
（链节点 / SL 组合 / 共振组合 / 全同组 / nSigma），使构造期与运行期出现两套
展开逻辑并漂移。这里只做源码扫描，不构造 analysis、不读数据、不需要 GPU。
"""

from support.static_audit import read_repo, strip_comments


def test_ampprogram_consumes_chaininfo_without_reexpansion():
    """INV-01：AmpProgram 只消费 Info 构造期已展开的 ChainInfo 结果，不重建模型。"""
    src = read_repo("src/runtime/AmpProgram.cu")
    code = strip_comments(src)
    for forbidden in (
        "buildChainNodes",
        "buildResonanceCombinations",
        "countSLCombinations",
        "collectIdenticalGroups",
        "computeChainNSigma",
        "slCombinations(",
        "intermediate_resonance_map",
        "#include <ModelHost.h>",
    ):
        assert forbidden not in code, (
            f"AmpProgram.cu 出现模型重展开符号 {forbidden!r}（违反 INV-01）"
        )
    for consumed in (
        "nodes_per_jp",
        "sl_combinations_per_jp",
        "resonance_combos_per_jp",
        "identical_groups",
        "nsigma_per_jp",
        "resolvedResonanceCombos",
        # build 期一次性预计算（SL 组合 + 置换拓扑），运行期不重算
        "sl_combinations",
        "precomputeChainPermTopology",
        "buildPermTopology",
        "perm_index_space",
        "perm_maps",
        "perm_signs",
    ):
        assert consumed in code, f"AmpProgram.cu 未消费 ChainInfo.{consumed}"
