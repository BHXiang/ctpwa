// include/config/ModelHost.h — 静态模型 host 侧单份推导 helper（纯 host）
//
// Info.cu（DecayInfo 构建）与 AmpProgram.cu（运行期蓝图）原先各自复制了一份
// “particles + JP comb + DecayStepConfig + globalMaxL → spins/parities/
// identical/sl_filter/Amp2BD/DecayNodeHost” 推导逻辑（M1 复核发现）。
// 统一到本模块后，SL 列表/计数/顺序与全同粒子 nSigma 只有一份实现：
//   * buildChainSteps / buildChainNodes：每步 Amp2BD + DecayNodeHost；
//   * collectIdenticalGroups / computeChainNSigma：链级全同组与置换拓扑 nSigma。
//
// INV-01（M2 hotfix）：模型只在 DecayInfo 构造期展开一次，结果保存在
// ChainInfo 的 nodes_per_jp / sl_combinations_per_jp / resonance_combos_per_jp /
// identical_groups / nsigma_per_jp；AmpProgram（及其它运行期消费者）直接读取，
// 不得再调用本模块重建。Info.cu 是 buildChainSteps / collectIdenticalGroups /
// computeChainNSigma 的唯一生产调用方；buildChainNodes 仅测试/诊断对照使用。
// 仅依赖 Config.cuh / DecayDesc.h / 标准库；不 include torch/CUDA/AmpGen。
#ifndef CTPWA_MODEL_HOST_H
#define CTPWA_MODEL_HOST_H

#include <Config.cuh>
#include <DecayDesc.h>

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

// 一步两体衰变的 host 静态模型。除 Amp2BD/DecayNodeHost 外，保留 Info.cu
// 的 verbose 打印与耦合 step key 需要的元数据（spins/parities/identical 等）。
struct ChainStepModel {
    DecayNodeHost node;              // Amp2BD + mother/daug1/daug2
    std::array<int, 3> spins{};      // 2J+1（已应用 JP comb 覆盖）
    std::array<int, 3> parities{};
    bool identical_daughters = false;
    bool is_boson = true;
    bool p_break = false;
    bool has_bf = true;
    double bf_d = 3.0;
};

// 按旧 Info/AmpProgram 逐字一致的顺序与语义构建一条链的每一步：
//   1) particles 提供 mother/daughters 的 J/P；
//   2) jp_comb（ChainInfo::intermediate_combs 的元素）按名字覆盖 J/P；
//   3) Constraints.identical 自动判全同子粒子与 Bose/Fermi；
//   4) step.sl_filter（set<pair<S,L>>）与 global_max_l 传入 Amp2BD。
// 任一步 daughters 数 != 2 时抛 std::invalid_argument（config 校验层通常已拦截）。
std::vector<ChainStepModel> buildChainSteps(
    const std::vector<Particle>& particles,
    const DecayChainConfig& chain,
    const std::vector<Particle>& jp_comb,
    int global_max_l);

// 同 buildChainSteps，只保留 DecayNodeHost 列表。
// 注意：仅测试/诊断对照用（校验 ChainInfo::nodes_per_jp 与重新推导一致）；
// 生产运行期路径直接消费 ChainInfo::nodes_per_jp，不得调用本函数重建节点。
std::vector<DecayNodeHost> buildChainNodes(
    const std::vector<Particle>& particles,
    const DecayChainConfig& chain,
    const std::vector<Particle>& jp_comb,
    int global_max_l);

// 该链涉及的全同粒子组（按 particle 出现顺序；与旧 Info/AmpProgram 收集一致）。
std::vector<std::pair<std::vector<std::string>, bool>> collectIdenticalGroups(
    const std::vector<Particle>& particles,
    const DecayChainConfig& chain);

// 与旧 Info.cu nsigma_for_chain / AmpProgram.cu 估算完全一致的置换拓扑数
// （安静模式；无全同组 → 1）。
int computeChainNSigma(
    const DecayChainConfig& chain,
    const std::vector<std::pair<std::vector<std::string>, bool>>& identical_groups);

}  // namespace ctpwa

#endif  // CTPWA_MODEL_HOST_H
