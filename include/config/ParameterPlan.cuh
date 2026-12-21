#ifndef CTPWA_PARAMETER_PLAN_CUH
#define CTPWA_PARAMETER_PLAN_CUH

// include/config/ParameterPlan.cuh — 静态模型的参数计划契约（M1 / Phase 1）
//
// ParameterPlan 是 DecayInfo 在某个 ParameterizationSpec 下的不可变派生结果：
//   * CouplingMap：独立耦合参数 → 全部振幅系数映射；显式区分
//     complex_linear（无步级自由参数）与 multiplicative_chain_x_step
//     （现有 FREEPARAMS 的 chain×step 乘法因子）两类结构，见
//     CouplingMap::isComplexLinear()/kind()；
//   * ThetaBindings：自由 theta → 各共振态参数槽，含共享/owner/ghost 与边界；
//   * BlockBinding：运行期构造振幅 block 所需的每块参数元数据（共振态顺序、
//     free 参数列表、free_range、trans skip/conjugate 信息、全局 amp site）；
//   * Profile：与参数化无关的静态模型计数。
//
// 契约：
//   - ParameterPlan 由 DecayInfo + ParameterizationSpec 派生一次，之后只读；
//   - VSPACE 只改变 CouplingMap（参数映射），不重新展开物理链/共振组合；
//   - nuisance/profile 等统计参数不进入本结构（属于 Objective/拟合层）；
//   - ThetaBindings 的顺序/名字/边界必须与运行期实际 AmpCalc slots 一致
//     （以实际 AmpCalc slots / 拟合参数行为为 golden）。

#include <CouplingMatrix.h>  // CouplingMatrixResult / SLKey / StepCouplingDef 等（纯 host）

#include <string>
#include <vector>

namespace ctpwa {

// 参数化模式。显式传给 DecayInfo::parameterPlan(spec)，不由 RuntimeSpec 承担。
enum class ParameterizationSpec : int {
    FREEPARAMS = 0,  // chain × step 耦合参数（默认、向后兼容）
    VSPACE = 1,      // 逐振幅参数（保留 trans 折叠）
};

inline const char* parameterizationSpecName(ParameterizationSpec spec)
{
    switch (spec) {
        case ParameterizationSpec::FREEPARAMS: return "FREEPARAMS";
        case ParameterizationSpec::VSPACE: return "VSPACE";
    }
    return "UNKNOWN";
}

// int fit_mode（旧 Python API）→ ParameterizationSpec。非法值返回 false。
inline bool parameterizationSpecFromInt(int fit_mode, ParameterizationSpec* out)
{
    if (out == nullptr) return false;
    switch (fit_mode) {
        case 0: *out = ParameterizationSpec::FREEPARAMS; return true;
        case 1: *out = ParameterizationSpec::VSPACE; return true;
        default: return false;
    }
}

// ---------------------------------------------------------------------------
// CouplingMap：独立耦合参数 → 振幅系数映射（结构由 isComplexLinear()/kind() 标明）
// ---------------------------------------------------------------------------
struct CouplingMap {
    CouplingMatrixResult matrix{};
    // 自由耦合参数名，顺序 = matrix 中 free 下标顺序。
    std::vector<std::string> param_names;

    int nFree() const { return matrix.n_free; }
    int nAmps() const { return matrix.n_amps; }

    // 当前映射结构（M1 显式澄清）：
    //   n_step_free == 0：v[a] = amp_chain_ratio[a] * p[amp_chain[a]]，复线性；
    //   n_step_free  > 0：v[a] = ratio[a] * p[chain[a]] * Π p[n_chain_free + s]，
    //                     即现有 FREEPARAMS 的 chain×step 乘法因子分解。
    // CouplingMap 把该结构逐字段暴露（amp_chain/amp_chain_ratio/amp_step_params），
    // 不把它伪装成一般线性映射；其它非线性映射（如辐射衰变专用耦合）另立 ADR。
    bool isComplexLinear() const { return matrix.n_step_free == 0; }
    const char* kind() const
    {
        return isComplexLinear() ? "complex_linear" : "multiplicative_chain_x_step";
    }
};

// ---------------------------------------------------------------------------
// ThetaBindings：自由 theta → 共振态参数槽
// ---------------------------------------------------------------------------
struct ThetaSlot {
    std::string name;
    int block_index = -1;       // 全局 block 序号（AmpCalc::blocks_ 顺序）
    int resonance_index = -1;   // 该 block 内共振态下标
    int param_index = -1;       // 共振态 getOrderedParams() 下标
    double init_value = 0.0;
    double lower = 0.0;
    double upper = 0.0;
};

// var_equal：被合并成员 → owner 槽（全局槽下标）
struct ThetaGhost {
    int member_block = -1;
    int member_resonance = -1;
    int member_param = -1;
    int owner_slot = -1;
};

// 同名共振/trans 伙伴共享：成员 block 的共振参数广播自 owner block/res。
struct ThetaConjugateBroadcast {
    int member_block = -1;
    int member_resonance = -1;
    int owner_block = -1;
    int owner_resonance = -1;
};

struct ThetaBindings {
    std::vector<ThetaSlot> slots;
    std::vector<ThetaGhost> var_equal_ghosts;
    std::vector<ThetaConjugateBroadcast> conjugate_broadcasts;

    int nFree() const { return static_cast<int>(slots.size()); }
    std::vector<std::string> names() const
    {
        std::vector<std::string> out;
        out.reserve(slots.size());
        for (const auto& s : slots) out.push_back(s.name);
        return out;
    }
};

// ---------------------------------------------------------------------------
// BlockBinding：运行期构造一个振幅 block 的参数元数据
// ---------------------------------------------------------------------------
struct ResonanceBinding {
    std::string name;   // 共振态名（Resonance::getName()）
    std::string tag;    // 中间态 tag（Resonance::getTag()）
    // 该共振态在 free 列表中的有序参数下标（已应用 free/fix_var/free_var）。
    std::vector<int> free_params;
    // 每个 free 参数位置的 free_range（原样来自 config；空 = 使用默认 ±50%）。
    std::vector<std::vector<double>> free_ranges;
    // trans 折叠：该共振态在本 block 不建槽（共享 owner 的参数）。
    bool skip_slot = false;
    // skip_slot 且异名配对时的 owner 共振态名；同名共享时为空。
    std::string conjugate_to;
};

struct BlockBinding {
    int chain_index = -1;              // DecayInfo::chainInfos() 下标
    std::string chain_name;
    int block_index_in_chain = -1;     // 该链内共振组合序号（AmpCalc 注册时 ci）
    int site = 0;                      // 全局振幅起始下标（= AmpCalc addBlock site）
    int n_slcombs = 0;                 // 该 block 的 SL 组合数 / 振幅列数
    std::vector<ResonanceBinding> resonances;
};

// ---------------------------------------------------------------------------
// Profile：与参数化无关的静态模型计数
// ---------------------------------------------------------------------------
struct Profile {
    int n_chains = 0;
    int n_waves = 0;        // 共振组合数（= block 数）
    int n_blocks = 0;       // 与 n_waves 同义（AmpCalc block 数）
    int n_amplitudes = 0;   // 可拟合振幅列数（wave × SL）
    // 分波数（= nSLvectors.size() = 每波一个 SL 计数项；通常等于 n_waves）
    int n_sl_groups = 0;
    int n_partial_waves = 0; // 与 n_sl_groups 同义（旧日志的 partial waves）
    // Σ slcombs_per_jp（chain×JP 级、未乘 nSigma；与 n_sigma_total 配对供显存预检）
    int n_sl_total = 0;
    int n_sigma_total = 0;  // Σ nsigma_per_jp
    int n_theta = 0;        // 自由 theta 槽数
    std::vector<int> slcombs_per_jp;
    std::vector<int> nsigma_per_jp;
};

// ---------------------------------------------------------------------------
// ParameterPlan：某个 ParameterizationSpec 下的完整不可变参数计划
// ---------------------------------------------------------------------------
struct ParameterPlan {
    ParameterizationSpec spec = ParameterizationSpec::FREEPARAMS;
    CouplingMap coupling;
    ThetaBindings theta;
    std::vector<BlockBinding> blocks;
    Profile profile;

    int nVector() const { return coupling.nFree(); }
    int nTheta() const { return theta.nFree(); }
    int nParams() const { return 2 * nVector() + nTheta(); }

    // 拟合参数向量名：[Re/Im 耦合参数名（各一份，按 free 下标）| theta 名]。
    // 注意：params_.paramNames() 只存一份耦合名 + theta 名；这里保持同序。
    std::vector<std::string> couplingParamNames() const { return coupling.param_names; }
    std::vector<std::string> thetaParamNames() const { return theta.names(); }
    std::vector<std::string> paramNames() const
    {
        std::vector<std::string> out = coupling.param_names;
        auto th = theta.names();
        out.insert(out.end(), th.begin(), th.end());
        return out;
    }
};

namespace detail {

// 由 FREEPARAMS 耦合映射派生 VSPACE 耦合映射（保留 trans 折叠），不重展开物理模型。
// 实现见 src/config/ParameterPlan.cu；仅供 DecayInfo 构造计划使用。
CouplingMap deriveVSpaceCouplingMap(const CouplingMap& freeparams,
                                    const std::vector<std::string>& amplitude_names);

// 在 ThetaBindings.slots 上应用 Constraints.var_equal 合并（与 AmpCalc::applyVarEqual
// 同一算法：owner = 组内第一个有槽的名字，成员槽移除并记录 ghost）。
void applyVarEqualToBindings(ThetaBindings& bindings,
                             const std::vector<std::vector<std::string>>& var_equal_groups);

}  // namespace detail

}  // namespace ctpwa

#endif  // CTPWA_PARAMETER_PLAN_CUH
