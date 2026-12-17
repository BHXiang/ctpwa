// include/runtime/AmpProgram.h — 不可变 host 振幅程序（M2 / Phase 2A）
//
// AmpProgram 是 RuntimeBuilder 从 DecayInfo + ParameterPlan 一次构建的 host-only
// 蓝图：物理 block/共振态模板/自由参数绑定/SL 节点描述/最终态顺序/极化映射。
//   * 不含任何设备指针、显卡缓冲或可变参数状态；
//   * 可被同一 RuntimeBuilder 的多个 runtime 共享（只读）；
//   * 不依赖 analysis、数据文件或 GPU；运行期设备资源归 AmplitudeRuntime。
#pragma once

#include <Config.cuh>
#include <DecayDesc.h>
#include <ParameterPlan.cuh>
#include <Resonance.cuh>

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

class DecayInfo;  // 全局命名空间（include/config/Info.cuh）

namespace ctpwa {

// 一批四动量：CPU float64 连续 [n_events, n_final, 4]（E, px, py, pz）。
// 列顺序必须等于 AmpProgram::finalStateOrder()（即 config Data.order）。
struct MomentaBatch {
    int n_events = 0;
    int n_final = 0;
    std::vector<double> data;

    bool valid() const
    {
        return n_events >= 0 && n_final >= 0 &&
               data.size() == static_cast<std::size_t>(n_events) *
                                  static_cast<std::size_t>(n_final) * 4;
    }
};

// 一条 chain × JP 组合对应一个 AmpCasDecay 实例（与运行时 block 的 cas_idx 对齐）。
struct AmpProgramChain {
    int chain_index = -1;       // DecayInfo::chainInfos() 下标
    int jp_index = -1;          // 该链 intermediate_combs 下标
    std::string chain_name;
    std::vector<DecayNodeHost> nodes;  // 每步 Amp2BD + 母/子粒子名
    std::vector<std::pair<std::vector<std::string>, bool>> identical_groups;
    int n_slcombs = 0;
    std::vector<int> block_indices;  // 指向 AmpProgram::blocks() 的下标（按注册顺序）
};

// 一个共振组合 block 的运行期输入（与 ParameterPlan::blocks 顺序一致）。
struct AmpProgramBlock {
    int chain_program_index = -1;  // 指向 AmpProgram::chains() 下标（cas）
    int site = 0;                  // 全局振幅起始列
    int n_slcombs = 0;
    // 共振态模板（已应用 config/fix_var 初值；runtime 每次 evaluate 的起点）。
    std::vector<Resonance> resonances;
    // 与 resonances 对齐的 free/free_range/skip/conjugate（来自 ParameterPlan）。
    std::vector<std::vector<int>> free_indices;
    std::vector<std::vector<std::vector<double>>> free_ranges;
    std::set<std::string> skip_slots_for;
    std::map<std::string, std::string> conjugate_name_map;
    // 由 ParameterPlan theta 槽派生（name → [lower, upper]），交给 AmpCalc 建槽。
    std::map<std::string, std::pair<double, double>> var_range_override;
    // 原始 ParameterPlan block（溯源/测试）。
    BlockBinding plan;
};

class AmpProgram {
public:
    // 从不可变静态模型与参数计划构建程序；模型/计划不一致或缺少必要元数据时抛
    // std::runtime_error（显式失败，不生成半可用程序）。
    static std::shared_ptr<const AmpProgram> build(const DecayInfo& info,
                                                   const ParameterPlan& plan);

    const std::vector<Particle>& particles() const { return particles_; }
    const std::vector<std::string>& finalStateOrder() const { return final_state_order_; }
    const std::vector<AmpProgramChain>& chains() const { return chains_; }
    const std::vector<AmpProgramBlock>& blocks() const { return blocks_; }
    const ParameterPlan& parameterPlan() const { return plan_; }
    const Profile& profile() const { return plan_.profile; }
    const std::vector<std::vector<std::string>>& varEqualGroups() const { return var_equal_groups_; }
    // 构造期决定是否可在某 JP 物化后提前释放无自由参数的静态 SL 表
    // （与旧 analysis::earlyStaticSLReleaseEnabled 同规则：无 trans/var_equal 约束且
    //  未设置 CTPWA_KEEP_SLAMP）。Phase 2B 的 fit runtime 用它在 resident 物化时保持
    //  与旧 calculateAmplitudes 相同的释放时机。
    bool earlyStaticSLReleaseEnabled() const { return early_static_sl_release_; }

    int nAmplitudes() const { return profile().n_amplitudes; }
    int nPolarizations() const { return n_polar_; }
    int nPolarizationsTotal() const { return n_polar_total_; }
    const std::vector<int>& polarizationMap() const { return polarization_map_; }
    int nTheta() const { return plan_.nTheta(); }
    int nVector() const { return plan_.nVector(); }

private:
    AmpProgram() = default;

    std::vector<Particle> particles_;
    std::vector<std::string> final_state_order_;
    std::vector<AmpProgramChain> chains_;
    std::vector<AmpProgramBlock> blocks_;
    ParameterPlan plan_;
    std::vector<std::vector<std::string>> var_equal_groups_;
    bool early_static_sl_release_ = false;
    int n_polar_ = 1;
    int n_polar_total_ = 1;
    std::vector<int> polarization_map_;
};

}  // namespace ctpwa
