#ifndef INFO_CUH
#define INFO_CUH

#include <Config.cuh>
#include <CouplingMatrix.h>
#include <DecayDesc.h>
#include <ParameterPlan.cuh>
#include <Resonance.cuh>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

// Built by DecayInfo, consumed by Analysis::calculateAmplitudes / AmpProgram.
//
// INV-01（模型只展开一次）：物理链、每步 Amp2BD/DecayNodeHost、SL 组合表、
// 共振组合与全同粒子组只在 DecayInfo 构造期展开一次，结果保存在下列 *per_jp /
// identical_groups 字段中；runtime/AmpProgram 只消费这些不可变 host 结果，
// 不得重新推导 SL/共振组合。
struct ChainInfo {
    // 共振组合项：{tag, name}（tag 为 intermediate 名；用于查表解析 const Resonance*）。
    using ResonanceRef = std::pair<std::string, std::string>;
    using ResonanceCombo = std::vector<ResonanceRef>;
    using SLCombo = std::vector<SL>;

    std::string name;
    std::map<std::pair<std::string, std::vector<int>>, std::vector<Resonance>>
        intermediate_resonance_map;
    std::vector<std::vector<Particle>> intermediate_combs;
    // 与 intermediate_combs 对齐：第 jp 个 JP 组合的每步 DecayNodeHost。
    std::vector<std::vector<DecayNodeHost>> nodes_per_jp;
    // 与 intermediate_combs 对齐：第 jp 个 JP 组合共享的 SL 组合表；
    // sl_combinations_per_jp[jp].size() == slcombs_per_jp[jp]。
    std::vector<std::vector<SLCombo>> sl_combinations_per_jp;
    // 与 intermediate_combs 对齐：第 jp 个 JP 组合的共振组合；每项按
    // intermediate_combs[jp] 的中介态顺序保存 {tag, name}（不再做笛卡尔积）。
    std::vector<std::vector<ResonanceCombo>> resonance_combos_per_jp;
    // 每链一次的全同粒子组（与 collectIdenticalGroups 结果一致）。
    std::vector<std::pair<std::vector<std::string>, bool>> identical_groups;
    // 每个 JP 组合对应一张由全部共振态组合共享的 SL 表；逐项为 nSLCombs。
    // 显存预检应累计这里的值，不能用包含共振态重复展开的总振幅数。
    std::vector<int> slcombs_per_jp;
    // 与 slcombs_per_jp 对齐：全同粒子置换拓扑数（含恒等）；无全同粒子为 1。
    std::vector<int> nsigma_per_jp;
    std::vector<std::string> amplitude_names;  // 该链的振幅名(_LS 格式)

    // 将已保存的共振组合按 tag/name 查表解析为 const Resonance*（不做笛卡尔积）。
    // 每个 combo 的第 k 项对应 intermediate_combs[jp_index][k] 的
    // (name, spin, parity) JP 槽，只在该槽的 intermediate_resonance_map 列表内
    // 按 {tag, name} 查找。返回指针指向 intermediate_resonance_map 内元素
    // （与 ChainInfo 同生命周期，只读）。
    // jp_index 越界、combo 形状或查表失败时抛 std::runtime_error。
    std::vector<std::vector<const Resonance*>> resolvedResonanceCombos(
        std::size_t jp_index) const;
};

// 用户侧链视图（分层浏览用）: 一条展开链的只读结构 + 按需取完整链串/波名
struct ChainView {
    std::string name;                          // 链名(与 chains 子串过滤一致)
    std::string topology;                      // 拓扑串 "Jpsi→R+γ_R→d1+d2_..."(与旧 print 一致)
    std::vector<std::string> steps;            // 每步 "mother->d1+d2"(含 sl/ls 白名单文本)
    std::vector<std::string> intermediates;    // 每行 "int: [J,P]: res1 res2 ..."
    std::vector<std::string> amplitude_names;  // 该链波名(_LS 格式)
    int n_resonances = 0;                      // 该链共振态总数
    std::vector<std::string> exact_chain_strings; // 全部完整链串(与 chains_exact 同一实现, 预生成)

    // 完整链串: containing 非空时只返回含它的串
    std::vector<std::string> exactchains(const std::string &containing = "") const;
    std::vector<std::string> amplitudes() const { return amplitude_names; }
    // counts = {中间态数, 共振态总数, 完整链串数, 振幅数}
    std::vector<int> counts() const;
    void print() const;
};

// DecayInfo 是唯一公共静态物理模型入口（M1 / Phase 1）。
//
// 内部用不可变 PImpl `Plan` 持有物理链、共振态、JP/SL、全同组/nSigma、
// 模式无关参数元数据、默认 FREEPARAMS ParameterPlan、VSPACE 派生计划与 Profile。
// 物理链只在构造期展开一次；`parameterPlan(spec)` 只做参数映射派生（VSPACE
// 不重新展开物理模型）。共享 DecayInfo 是安全的：所有消费者看到的都是同一份
// 不可变模型；可变 AmplitudeRuntime/workspace 不属于 DecayInfo。
class DecayInfo {
public:
    using ParameterizationSpec = ctpwa::ParameterizationSpec;
    using CouplingMap = ctpwa::CouplingMap;
    using ThetaBindings = ctpwa::ThetaBindings;
    using ParameterPlan = ctpwa::ParameterPlan;
    using Profile = ctpwa::Profile;

    DecayInfo(const std::string& config_file = "config.yml");
    DecayInfo(const ConfigParser& parser);  // 复用已解析的 parser

    bool isValid() const;
    // 构造期收集的解析/校验错误（ConfigParser + 模型级校验）。
    const std::vector<std::string>& errors() const;

    // 只读配置视图（供 RuntimeBuilder/AmpProgram 等读取模型构建所需元数据；
    // 不暴露可变配置，也不要求读取任何数据文件）。
    const ConfigParser& configParser() const;
    const std::vector<std::string>& dataOrder() const;
    int globalMaxL() const;

    // Particles
    const std::vector<Particle>& particles() const;

    // Decay chains
    const std::vector<ChainInfo>& chainInfos() const;

    // Amplitude names (old-style, per-resonance×SL)
    const std::vector<std::string>& amplitudeNames() const;
    int nAmplitudes() const;

    // Resonance names
    const std::vector<std::string>& resonanceNames() const;

    // Coupling matrix parameter names (chain + step params, FREEPARAMS 默认)
    const std::vector<std::string>& paramNames() const;
    int nFreeParams() const;

    // Coupling matrix details (FREEPARAMS 默认)
    const CouplingMatrixResult& couplingMatrix() const;
    bool hasCouplingMatrix() const;

    // Constraints
    const std::vector<ConstraintConfig>& constraints() const;

    // 真实自由 theta 参数名（按实际 AmpCalc slots 顺序；修正 Custom/fix_var/
    // var_equal/trans 下的旧偏差）。
    const std::vector<std::string>& resonanceParamNames() const;

    // Number of SL combinations per partial wave
    const std::vector<int>& nSLvectors() const;

    // 静态模型计数（与参数化无关）
    const Profile& profile() const;

    // 参数计划：FREEPARAMS（默认）/ VSPACE；派生一次、之后只读。
    const ParameterPlan& parameterPlan(ParameterizationSpec spec) const;
    const ParameterPlan& parameterPlan(int fit_mode) const;  // 0/1；非法值抛异常
    const ParameterPlan& defaultParameterPlan() const;       // FREEPARAMS

    // Print summary
    void print(int level = 1) const;   // 0=总览 1=链概览(默认) 2=链明细+完整链串 3=全部振幅
    void summary() const;              // 只打总览

    // 分层浏览（层级对象, 对应 Python: d.chains[i].exactchains(...)）
    std::vector<ChainView> chains() const;
    // 完整链串: chain<0 = 全部链; containing 非空时只返回包含它的串
    std::vector<std::string> exactchains(int chain = -1,
                                         const std::string &containing = "") const;
    // 扁平打印全部完整链串(一行一条, 首行 # 计数; containing 非空时过滤)
    // 输出可直接保存为 chains_exact 外部文件(自动跳过 # 注释)
    void printExactChains(const std::string &containing = "") const;
    // 扁平打印全部拟合参数名(chain×step 耦合段: 链参数+步参数; 末尾共振态 θ 段;
    // 下标与拟合参数向量/parameters.txt 一致; containing 非空时只打印含它的参数)
    void printParamNames(const std::string &containing = "") const;
    // 波名: chain<0 = 全部链; resonance 非空时只返回名字含该子串的
    std::vector<std::string> amplitudes(int chain = -1,
                                        const std::string &resonance = "") const;

private:
    struct Plan;  // 定义于 src/config/Info.cu；外部不可见、不可变
    static std::shared_ptr<const Plan> makePlan(const ConfigParser& parser);
    std::shared_ptr<const Plan> plan_;
};

#endif // INFO_CUH
