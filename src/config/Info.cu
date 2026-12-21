#include <Info.cuh>
#include <CouplingMatrix.h>
#include <DecayDesc.h>
#include <ModelHost.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using ctpwa::BlockBinding;
using ctpwa::CouplingMap;
using ctpwa::ParameterPlan;
using ctpwa::ParameterizationSpec;
using ctpwa::Profile;
using ctpwa::ResonanceBinding;
using ctpwa::ThetaBindings;
using ctpwa::ThetaSlot;

// Helper: print spin as proper J (config stores 2J+1)
static inline void printJ(int spin) {
    if (spin % 2 != 0) std::cout << (spin - 1) / 2;
    else std::cout << spin - 1 << "/2";
}

// Helper: 内部 2S+1 → 物理自旋字符串（"0"/"1"/"1/2"/"3/2"...）
static inline std::string physSpinStr(int twoS1) {
    if (twoS1 % 2 != 0) return std::to_string((twoS1 - 1) / 2);
    return std::to_string(twoS1 - 1) + "/2";
}

// 内部 {2S+1, L} 白名单 → 用户侧文本 "(L,S物理)"
static std::string slFilterText(const std::vector<std::vector<int>>& f)
{
    if (f.empty()) return "";
    std::string s = " {";
    for (size_t i = 0; i < f.size(); ++i) {
        if (i) s += " ";
        s += "(" + std::to_string(f[i][1]) + "," + physSpinStr(f[i][0]) + ")";
    }
    s += "}";
    return s;
}

namespace {

// ---------------------------------------------------------------------------
// PlanData：DecayInfo::Plan 的实际数据；在 .cu 内可见，外部只持有不可变视图。
// ---------------------------------------------------------------------------
struct PlanData {
    ConfigParser config_parser;
    bool valid = false;
    std::vector<std::string> errors;

    std::vector<Particle> particles;
    std::vector<ChainInfo> chains_info;
    std::vector<std::string> amplitude_names;
    std::vector<std::string> resonance_names;
    std::vector<std::string> coupling_param_names;
    std::vector<std::string> theta_param_names;
    std::vector<int> nsl_vectors;
    std::vector<ConstraintConfig> constraints;
    CouplingMatrixResult coupling_matrix{};
    bool use_coupling_matrix = false;
    int n_chain_free_after_trans = 0;
    std::map<std::string, std::string> chain_display_map;

    Profile profile;
    ParameterPlan freeparams_plan;
    ParameterPlan vspace_plan;
};

void addErrorOnce(PlanData& plan, const std::string& msg)
{
    if (std::find(plan.errors.begin(), plan.errors.end(), msg) == plan.errors.end())
        plan.errors.push_back(msg);
}

// 与 AmpCalc::addBlock 的 expandFreeIndices + calculateAmplitudes 的 free 语义一致。
std::vector<int> expandedFreeParams(const Resonance& res,
                                    const std::vector<int>& free_indices)
{
    const auto ordered = res.getOrderedParams();
    std::vector<int> out;
    if (free_indices.empty()) return out;
    if (free_indices.size() == 1 && free_indices[0] == -1) {
        for (int i = 0; i < static_cast<int>(ordered.size()); ++i) out.push_back(i);
    } else {
        for (int idx : free_indices) {
            if (idx >= 0 && idx < static_cast<int>(ordered.size())) out.push_back(idx);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 物理链展开（静态模型只展开一次）。保持旧 buildDecayChains 的全部物理语义；
// 仅移除旧 resonance_param_names_ 的 Custom 特例（theta 名改由 ParameterPlan 派生）。
// ---------------------------------------------------------------------------
void buildModelChains(PlanData& plan,
                      const std::vector<DecayChainConfig>& chains,
                      const std::map<std::string, ResonanceConfig>& config_resonances,
                      int global_max_l)
{
    CouplingMatrixBuilder coupling_matrix_builder_;

    for (const auto& chain : chains) {
        ChainInfo info;
        info.name = chain.name;

        // --- Build intermediate_resonance_map & intermediate_combs ---
        std::map<std::pair<std::string, std::vector<int>>, std::vector<Resonance>>
            intermediate_resonance_map;
        std::vector<std::vector<Particle>> intermediate_particles;

        for (const auto& rc : chain.resonance_chains) {
            std::vector<Particle> particles_jp;
            for (const auto& sc : rc.spin_chains) {
                Particle ip = {rc.intermediate, (int)sc.spin_parity[0], (int)sc.spin_parity[1], -1.0};
                std::vector<Resonance> rlist;
                for (const auto& rname : sc.resonances) {
                    auto it = config_resonances.find(rname);
                    if (it == config_resonances.end()) {
                        addErrorOnce(plan, "resonance '" + rname +
                            "' referenced by chain '" + chain.name +
                            "' is not defined in Resonances");
                        continue;
                    }
                    // J 哨兵（-1，Resonances 段未写 J）→ 跳过一致性过滤，
                    // 量子数完全由 intermediates 的 [J, P] 决定
                    if (it->second.J < 0 || it->second.J == sc.spin_parity[0]) {
                        std::vector<std::pair<double,double>> ch;
                        for (const auto& c : it->second.channels)
                            if (c.size() >= 2) ch.emplace_back(c[0], c[1]);
                        // 势垒因子: 把该共振态作为母粒子的衰变步的解析后最终值
                        // （三级作用域已在 Config::resolveStepBF 决议到 step）
                        // 注入 options["d"]/options["has_bf"]，供 addBlock 构建符号微分 aux。
                        std::map<std::string, std::string> ropts = it->second.options;
                        for (const auto& step : chain.decay_steps) {
                            if (step.mother == rc.intermediate) {
                                ropts["d"] = std::to_string(step.bf_d);
                                ropts["has_bf"] = step.has_bf ? "1" : "0";
                                break;
                            }
                        }
                        rlist.emplace_back(rname, rc.intermediate, ip.spin, ip.parity,
                                           it->second.type, it->second.parameters, ch,
                                           ropts);
                    }
                }
                // 同一 intermediate 下出现多个 **相同 [J,P]** 的块 = 同一组的共振态并集。
                // 旧实现用赋值 (=) → 后一覆盖前一：前一块的共振态整条丢失，而
                // particles_jp 仍为每个块 push 一个 JP 选择 → 组合数翻倍，后一块的
                // 共振态被列两次（图例/干涉矩阵出现逐元素相同的两行，振幅也变成
                // 两条全同的复制 → Hessian 出现精确零方向）。
                auto jp_key = std::make_pair(rc.intermediate,
                                             std::vector<int>{(int)sc.spin_parity[0],
                                                              (int)sc.spin_parity[1]});
                auto& jp_slot = intermediate_resonance_map[jp_key];
                jp_slot.insert(jp_slot.end(), rlist.begin(), rlist.end());
                bool jp_seen = false;
                for (const auto& p : particles_jp)
                    if (p.name == ip.name && p.spin == ip.spin && p.parity == ip.parity) {
                        jp_seen = true;
                        break;
                    }
                if (!jp_seen) particles_jp.push_back(ip);
            }
            intermediate_particles.push_back(particles_jp);
        }
        info.intermediate_resonance_map = intermediate_resonance_map;

        // Cartesian product of intermediate J^P choices
        std::vector<std::vector<Particle>> intermediate_combs = {{}};
        for (const auto& plist : intermediate_particles) {
            decltype(intermediate_combs) temp;
            for (const auto& comb : intermediate_combs)
                for (const auto& p : plist) {
                    auto nc = comb; nc.push_back(p); temp.push_back(nc);
                }
            intermediate_combs = std::move(temp);
        }
        info.intermediate_combs = intermediate_combs;

        // 全同粒子置换拓扑数只依赖链结构与 Constraints.identical，与 JP 无关；
        // 在 Info 阶段先算出来，供显存预检的 SL 表大小（nSigma × nSL）使用。
        // 统一由 host-only ModelHost helper 计算（与 AmpProgram 共用同一实现）。
        const auto identical_groups =
            ctpwa::collectIdenticalGroups(plan.particles, chain);
        const int nsigma_for_chain =
            ctpwa::computeChainNSigma(chain, identical_groups);
        info.identical_groups = identical_groups;

        // --- Process each intermediate J^P combination ---
        std::map<std::string, std::vector<int>> chain_step_map;

        for (const auto& comb : intermediate_combs) {
            // 每步 Amp2BD/DecayNodeHost 由 host-only ModelHost 统一构建（与
            // AmpProgram 共用同一份推导；不再构造 AmpCasDecay/设备对象）。
            const auto step_models =
                ctpwa::buildChainSteps(plan.particles, chain, comb, global_max_l);

            // Save step info locally (without resonance name yet)
            struct StepInfo {
                std::string mother, d1, d2;
                std::array<int,3> spins, parities;
                bool id_d, is_boson, p_break, has_bf;
                double bf_d;
                std::vector<SL> sl_list;
            };
            std::vector<StepInfo> step_infos;
            std::vector<DecayNodeHost> nodes;
            step_infos.reserve(step_models.size());
            nodes.reserve(step_models.size());

            for (const auto& sm : step_models) {
                const DecayNodeHost& node = sm.node;
                nodes.push_back(node);
                // Save step info for later registration with resonance name
                step_infos.push_back({node.mother, node.daug1, node.daug2,
                    sm.spins, sm.parities, sm.identical_daughters, sm.is_boson,
                    sm.p_break, sm.has_bf, sm.bf_d, node.amp.getSL()});
            }

            // 与旧 AmpCasDecay::getSLCombinations() 逐项相同的纯 host 笛卡尔积
            auto slcombs = ::slCombinations(nodes);
            // 保存已展开节点/SL 表（INV-01：AmpProgram 直接消费，不再重建）。
            info.nodes_per_jp.push_back(std::move(nodes));
            // 一张 cas/JP 的 SL 表会被下面所有 resonance_combinations 共享。
            // 保存未按共振态重复展开的计数，供 Analysis 的逐卡显存预检使用。
            info.slcombs_per_jp.push_back(static_cast<int>(slcombs.size()));
            info.nsigma_per_jp.push_back(nsigma_for_chain);

            // Print decay chain structure for this J^P combination
            // （默认关闭, 5 体全模型会刷屏; CTPWA_VERBOSE_CHAINS=1 打开调试）
            if (getenv("CTPWA_VERBOSE_CHAINS")) {
                for (size_t si = 0; si < step_infos.size(); ++si) {
                    if (si > 0) std::cout << ", ";
                    const auto& sinf = step_infos[si];
                    std::cout << sinf.mother << "("; printJ(sinf.spins[0]);
                    std::cout << (sinf.parities[0] == 1 ? "+)" : sinf.parities[0] == -1 ? "-)" : ")");
                    std::cout << "→" << sinf.d1 << "("; printJ(sinf.spins[1]);
                    std::cout << (sinf.parities[1] == 1 ? "+)" : sinf.parities[1] == -1 ? "-)" : ")");
                    std::cout << sinf.d2 << "("; printJ(sinf.spins[2]);
                    std::cout << (sinf.parities[2] == 1 ? "+)" : sinf.parities[2] == -1 ? "-)" : ")");
                    // Print SL list for this step（用户侧: LS 序 + 物理自旋）
                    std::cout << " {";
                    for (size_t sli = 0; sli < sinf.sl_list.size(); ++sli) {
                        if (sli > 0) std::cout << " ";
                        std::cout << "(" << sinf.sl_list[sli].L << ",";
                        printJ(sinf.sl_list[sli].S);
                        std::cout << ")";
                    }
                    std::cout << "}";
                }
                std::cout << std::endl;
            }

            // Build resonance combinations
            std::vector<std::vector<std::pair<std::string,std::string>>> res_combos = {{}};
            for (const auto& p : comb) {
                auto key = std::make_pair(p.name, std::vector<int>{p.spin, p.parity});
                const auto& rlist = intermediate_resonance_map[key];
                decltype(res_combos) temp;
                for (const auto& rc : res_combos)
                    for (const auto& r : rlist) {
                        auto nc = rc; nc.push_back({r.getTag(), r.getName()}); temp.push_back(nc);
                    }
                res_combos = std::move(temp);
            }

            // Print resonances for each combination（CTPWA_VERBOSE_CHAINS=1 时打开）
            if (getenv("CTPWA_VERBOSE_CHAINS") && !res_combos.empty()) {
                std::cout << "Res:";
                for (size_t ki = 0; ki < res_combos.size(); ++ki) {
                    std::cout << " {";
                    for (size_t rj = 0; rj < res_combos[ki].size(); ++rj) {
                        if (rj > 0) std::cout << ", ";
                        std::cout << res_combos[ki][rj].second;
                    }
                    std::cout << "}";
                }
                std::cout << std::endl;
            }

            for (size_t ki = 0; ki < res_combos.size(); ++ki) {
                // Build readable topology name
                auto replace_tag = [&](const std::string& name) -> std::string {
                    for (const auto& rp : res_combos[ki])
                        if (rp.first == name) return rp.second;
                    return name;
                };
                std::string topo_name;
                for (const auto& step : chain.decay_steps) {
                    if (!topo_name.empty()) topo_name += "_";
                    topo_name += replace_tag(step.mother) + "→"
                              + replace_tag(step.daughters[0]) + "+"
                              + replace_tag(step.daughters[1]);
                }

                // res_name = topology (human-readable amplitude prefix)
                std::string res_name = topo_name;

                // chain_key: 原始链名 + simplified key for sharing/trans
                // Same intermediate+resonance in different CP channels share chain param.
                // chains_exact 多命中实例的 name 带共振态签名，但耦合/步分组必须
                // 用原始链名，否则 trans 约束无法把实例配对折叠。
                const std::string& chain_struct_name =
                    chain.base_name.empty() ? chain.name : chain.base_name;
                std::string chain_key = chain_struct_name;
                for (const auto& rp : res_combos[ki])
                    chain_key += "_" + rp.first + "[" + rp.second + "]";

                // chain display name = topology (for param_names_ output)
                plan.chain_display_map[chain_key] = topo_name;

                // --- Register steps WITH resonance name (key fix) ---
                std::vector<int> step_indices;
                for (const auto& sinf : step_infos) {
                    // Find resonance for this step's intermediate (mother or daughter)
                    std::string rname_for_step;
                    for (const auto& rp : res_combos[ki]) {
                        if (rp.first == sinf.mother || rp.first == sinf.d1 || rp.first == sinf.d2) {
                            rname_for_step = rp.second; break;
                        }
                    }
                    std::string step_key = chain_struct_name + "___"  // chain identity
                        + sinf.mother + ">" + sinf.d1 + "," + sinf.d2
                        + "_J" + std::to_string(sinf.spins[0]) + "-" + std::to_string(sinf.spins[1]) + "-" + std::to_string(sinf.spins[2])
                        + "_P" + std::to_string(sinf.parities[0]) + "-" + std::to_string(sinf.parities[1]) + "-" + std::to_string(sinf.parities[2])
                        + (sinf.id_d ? (sinf.is_boson ? "_idB" : "_idF") : "")
                        + (sinf.p_break ? "_pb" : "") + (!sinf.has_bf ? "_nbf" : "")
                        + "_R" + rname_for_step;
                    auto step_label_r = [&](const std::string& nm) -> std::string {
                        for (const auto& rp : res_combos[ki])
                            if (rp.first == nm) return rp.second;
                        return nm;
                    };
                    std::string step_label = step_label_r(sinf.mother) + "→"
                        + step_label_r(sinf.d1) + "+" + step_label_r(sinf.d2);
                    std::vector<SLKey> sl_keys;
                    for (const auto& sl : sinf.sl_list) sl_keys.push_back({sl.S, sl.L});
                    int s_idx = coupling_matrix_builder_.addStep(step_key, step_label, sl_keys);
                    step_indices.push_back(s_idx);
                }

                plan.nsl_vectors.push_back(static_cast<int>(slcombs.size()));

                for (size_t si = 0; si < slcombs.size(); ++si) {
                    const auto& slcomb = slcombs[si];
                    // Build name with per-step LS: step1_LS(L,S)_step2_LS(L,S)...（S 物理自旋）
                    std::string full_name;
                    for (size_t sni = 0; sni < slcomb.size() && sni < chain.decay_steps.size(); ++sni) {
                        if (!full_name.empty()) full_name += "_";
                        const auto& step = chain.decay_steps[sni];
                        const auto& sl = slcomb[sni];
                        full_name += replace_tag(step.mother) + "→"
                                  + replace_tag(step.daughters[0]) + "+"
                                  + replace_tag(step.daughters[1])
                                  + "_LS(" + std::to_string(sl.L) + ","
                                  + physSpinStr(sl.S) + ")";
                    }
                    plan.amplitude_names.push_back(full_name);
                    info.amplitude_names.push_back(full_name);

                    // Step→SL mapping for coupling matrix
                    std::vector<std::pair<int,int>> step_sl_pairs;
                    for (size_t ni = 0; ni < slcomb.size() && ni < step_indices.size(); ++ni) {
                        int si_step = step_indices[ni];
                        const auto& sl = slcomb[ni];
                        const auto& sl_list = coupling_matrix_builder_.getSteps()[si_step].sl_list;
                        int sl_idx = -1;
                        for (size_t ssi = 0; ssi < sl_list.size(); ++ssi)
                            if (sl_list[ssi].S == sl.S && sl_list[ssi].L == sl.L)
                                { sl_idx = (int)ssi; break; }
                        step_sl_pairs.push_back({si_step, sl_idx});
                    }
                    coupling_matrix_builder_.addAmplitude(
                        (int)plan.amplitude_names.size() - 1, chain_key, step_sl_pairs);
                }
                plan.resonance_names.push_back(res_name);
            }

            // 保存本 JP 的已展开结果（move；之前仅只读使用）。
            info.sl_combinations_per_jp.push_back(std::move(slcombs));
            info.resonance_combos_per_jp.push_back(std::move(res_combos));
        }
        plan.chains_info.push_back(info);
    }

    // --- Build coupling matrix & apply trans constraints ---
    if (!plan.amplitude_names.empty()) {
        // Build trans data from constraints
        //   trans_names[i]  = {name0, name1, ...}（name0 为基准）
        //   trans_ratios[i] = {ratio1, ratio2, ...}（name_j 相对 name0；只取实部）
        std::vector<std::vector<std::string>> trans_names;
        std::vector<std::vector<double>> trans_vals;
        for (const auto& c : plan.constraints) {
            if (c.type != "trans") continue;
            trans_names.push_back(c.names);
            std::vector<double> vals;
            vals.reserve(c.values.size());
            for (const auto& v : c.values) vals.push_back(std::real(v));
            trans_vals.push_back(std::move(vals));
        }
        plan.coupling_matrix = coupling_matrix_builder_.buildWithTrans(
            trans_names, trans_vals);
        plan.use_coupling_matrix = true;

        // Build param_names_ from result (only active params, readable names)
        for (const auto& cn : plan.coupling_matrix.chain_names) {
            auto dit = plan.chain_display_map.find(cn);
            plan.coupling_param_names.push_back(dit != plan.chain_display_map.end()
                ? dit->second : cn);
        }
        plan.n_chain_free_after_trans = static_cast<int>(plan.coupling_matrix.chain_names.size());

        for (size_t si = 0; si < plan.coupling_matrix.steps.size(); ++si) {
            const auto& s = plan.coupling_matrix.steps[si];
            if (s.first_free_idx < 0) continue; // folded or all-fixed
            for (int sli = 1; sli < s.n_sl(); ++sli) {
                plan.coupling_param_names.push_back(
                    s.label + "_LS("
                    + std::to_string(s.sl_list[sli].L) + ","
                    + physSpinStr(s.sl_list[sli].S) + ")");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 参数计划：从静态模型派生 blocks + theta bindings。
// 与 analysis::calculateAmplitudes + AmpCalc::addBlock + applyVarEqual 的顺序/语义
// 逐项对齐（不重复展开物理模型；只遍历链/JP/共振组合与参数元数据）。
// ---------------------------------------------------------------------------
void buildBlocksAndTheta(const PlanData& plan,
                         std::vector<BlockBinding>& out_blocks,
                         ThetaBindings& out_theta)
{
    out_blocks.clear();
    out_theta = ThetaBindings{};

    const ConfigParser& parser = plan.config_parser;
    const auto& config_res = parser.getResonances();
    const auto& fix_var_map = parser.getFixVar();
    const auto& free_var_set = parser.getFreeVar();
    const auto& var_range_map = parser.getVarRange();

    // 跨链 trans 链接（与 analysis::calculateAmplitudes 同一算法：约束名子串匹配
    // 到首条链名，再建立双向 linked 关系）。
    std::map<std::string, std::set<std::string>> chain_linked;
    for (const auto& c : plan.constraints) {
        if (c.type != "trans" || c.names.size() < 2) continue;
        std::vector<std::string> matched;
        for (const auto& cn : c.names) {
            for (const auto& ch : plan.chains_info) {
                if (ch.name.find(cn) != std::string::npos) {
                    matched.push_back(ch.name);
                    break;
                }
            }
        }
        for (size_t i = 0; i < matched.size(); ++i)
            for (size_t j = 0; j < matched.size(); ++j)
                if (i != j) chain_linked[matched[i]].insert(matched[j]);
    }

    // 与运行时边遍历边填充的 chain_resonances / chain_comb_index 同状态
    std::map<std::string, std::vector<std::vector<std::string>>> chain_resonances;
    std::map<std::string, int> chain_comb_index;
    std::vector<std::vector<const Resonance*>> block_res;  // parallel to out_blocks

    int global_site = 0;
    for (int chain_idx = 0; chain_idx < static_cast<int>(plan.chains_info.size()); ++chain_idx) {
        const ChainInfo& ci_info = plan.chains_info[chain_idx];
        const auto& intermediate_combs = ci_info.intermediate_combs;

        for (int jp_idx = 0; jp_idx < static_cast<int>(intermediate_combs.size()); ++jp_idx) {
            const int nsl = (jp_idx < static_cast<int>(ci_info.slcombs_per_jp.size()))
                ? ci_info.slcombs_per_jp[jp_idx] : 0;

            // 直接消费 ChainInfo 已在构造期展开的共振组合（按 tag/name 查表解析，
            // 与旧 calculateAmplitudes 笛卡尔积同顺序；INV-01 不重新展开）。
            const auto res_combos =
                ci_info.resolvedResonanceCombos(static_cast<std::size_t>(jp_idx));

            for (const auto& res_combo : res_combos) {
                const int ci = chain_comb_index[ci_info.name]++;
                BlockBinding block;
                block.chain_index = chain_idx;
                block.chain_name = ci_info.name;
                block.block_index_in_chain = ci;
                block.site = global_site;
                block.n_slcombs = nsl;
                block.resonances.resize(res_combo.size());

                // free / fix_var / free_var 语义（与 calculateAmplitudes 对齐）
                for (size_t ri = 0; ri < res_combo.size(); ++ri) {
                    const Resonance& res = *res_combo[ri];
                    ResonanceBinding& rb = block.resonances[ri];
                    rb.name = res.getName();
                    rb.tag = res.getTag();
                    auto it = config_res.find(res.getName());
                    if (it != config_res.end() && !it->second.free.empty()) {
                        std::vector<int> free_idx =
                            expandedFreeParams(res, it->second.free);
                        if (!fix_var_map.empty()) {
                            const auto& pnames = res.getOrderedParamNames();
                            for (auto itf = free_idx.begin(); itf != free_idx.end(); ) {
                                std::string nm = ((int)*itf < (int)pnames.size())
                                    ? res.getName() + "_" + pnames[*itf]
                                    : res.getName() + "_p" + std::to_string(*itf);
                                if (fix_var_map.count(nm) && !free_var_set.count(nm))
                                    itf = free_idx.erase(itf);
                                else ++itf;
                            }
                        }
                        rb.free_params = std::move(free_idx);
                        rb.free_ranges = it->second.free_range;
                    }
                }

                // trans 折叠：与 calculateAmplitudes 相同顺序依赖（只在这里计算，
                // 不再让 analysis 侧另算一份）。
                std::set<std::string> skip_slots_for;
                std::map<std::string, std::string> conjugate_name_map;
                for (size_t ri = 0; ri < res_combo.size(); ++ri) {
                    const Resonance& res = *res_combo[ri];
                    if (skip_slots_for.count(res.getName()) != 0) continue;
                    auto cl_it = chain_linked.find(ci_info.name);
                    if (cl_it == chain_linked.end()) continue;
                    for (const auto& linked_chain : cl_it->second) {
                        auto lit = chain_resonances.find(linked_chain);
                        if (lit == chain_resonances.end()) continue;
                        if (ci >= static_cast<int>(lit->second.size())) continue;
                        if (ri >= static_cast<int>(lit->second[ci].size())) continue;
                        bool has_same = false;
                        for (const auto& per_ci : lit->second)
                            for (const auto& nm : per_ci)
                                if (nm == res.getName()) { has_same = true; break; }
                        if (has_same) break;
                        const auto& owner_name = lit->second[ci][ri];
                        skip_slots_for.insert(res.getName());
                        if (res.getName() != owner_name)
                            conjugate_name_map[res.getName()] = owner_name;
                        break;
                    }
                }
                for (size_t ri = 0; ri < res_combo.size(); ++ri) {
                    const Resonance& res = *res_combo[ri];
                    if (skip_slots_for.count(res.getName()) != 0) {
                        block.resonances[ri].skip_slot = true;
                        auto cmit = conjugate_name_map.find(res.getName());
                        if (cmit != conjugate_name_map.end())
                            block.resonances[ri].conjugate_to = cmit->second;
                    }
                }

                // 记录该链、该共振组合顺序的名字（供后续 trans 位置匹配）
                {
                    std::vector<std::string> names;
                    names.reserve(res_combo.size());
                    for (const auto* r : res_combo) names.push_back(r->getName());
                    if (ci >= static_cast<int>(chain_resonances[ci_info.name].size()))
                        chain_resonances[ci_info.name].resize(static_cast<size_t>(ci) + 1);
                    chain_resonances[ci_info.name][ci] = std::move(names);
                }

                out_blocks.push_back(std::move(block));
                block_res.push_back(res_combo);
                global_site += nsl;
            }
        }
    }

    // theta 槽：与 AmpCalc::addBlock 相同顺序（block → resonance → expanded free 参数）。
    std::map<std::string, std::pair<int, int>> resonance_owners;
    for (int bi = 0; bi < static_cast<int>(out_blocks.size()); ++bi) {
        const BlockBinding& block = out_blocks[bi];
        const auto& res_ptrs = block_res[bi];
        for (int ri = 0; ri < static_cast<int>(block.resonances.size()); ++ri) {
            const ResonanceBinding& rb = block.resonances[ri];
            if (rb.skip_slot) {
                const std::string owner_name =
                    rb.conjugate_to.empty() ? rb.name : rb.conjugate_to;
                auto oit = resonance_owners.find(owner_name);
                if (oit != resonance_owners.end()) {
                    out_theta.conjugate_broadcasts.push_back(
                        {bi, ri, oit->second.first, oit->second.second});
                }
                continue;
            }
            auto oit = resonance_owners.find(rb.name);
            if (oit != resonance_owners.end() && !rb.free_params.empty()) {
                out_theta.conjugate_broadcasts.push_back(
                    {bi, ri, oit->second.first, oit->second.second});
                continue;
            }
            // 同名共振全局共享参数槽；即使没有 free_params 也登记为 owner
            // （与 AmpCalc::addBlock 行为一致）。
            resonance_owners[rb.name] = {bi, ri};
            const Resonance& res = *res_ptrs[ri];
            const auto ordered = res.getOrderedParams();
            const auto& pnames = res.getOrderedParamNames();
            for (size_t si = 0; si < rb.free_params.size(); ++si) {
                const int p_idx = rb.free_params[si];
                const double val = (p_idx >= 0 && p_idx < static_cast<int>(ordered.size()))
                    ? ordered[p_idx] : 0.0;
                double lower = 0.0, upper = 0.0;
                if (si < rb.free_ranges.size() && rb.free_ranges[si].size() >= 2) {
                    lower = rb.free_ranges[si][0];
                    upper = rb.free_ranges[si][1];
                } else {
                    const double half = std::abs(val) * 0.5;
                    lower = val - half;
                    upper = val + half;
                }
                const std::string pname = (p_idx >= 0 && p_idx < static_cast<int>(pnames.size()))
                    ? pnames[p_idx] : ("p" + std::to_string(p_idx));
                const std::string slot_name = rb.name + "_" + pname;
                auto vri = var_range_map.find(slot_name);
                if (vri != var_range_map.end()) {
                    lower = vri->second.first;
                    upper = vri->second.second;
                }
                ThetaSlot slot;
                slot.name = slot_name;
                slot.block_index = bi;
                slot.resonance_index = ri;
                slot.param_index = p_idx;
                slot.init_value = val;
                slot.lower = lower;
                slot.upper = upper;
                out_theta.slots.push_back(std::move(slot));
            }
        }
    }

    ctpwa::detail::applyVarEqualToBindings(out_theta, parser.getVarEqual());
}

void validateModelData(PlanData& plan)
{
    std::vector<std::string> model_errors;
    plan.config_parser.validateModel(&model_errors);
    for (const auto& e : model_errors) addErrorOnce(plan, e);

    if (plan.chains_info.empty())
        addErrorOnce(plan, "model has no decay chains after parsing/filtering");
    if (plan.amplitude_names.empty())
        addErrorOnce(plan, "model has no amplitudes (check JP/SL reachability, "
                           "intermediates and Resonances definitions)");

    // INV-01：Info 是唯一展开点；保存的已展开结果必须与 JP 组合/计数/链结构
    // 逐项对齐（字段错位即模型内部错误，显式 fail-fast）。
    const auto& decay_chains = plan.config_parser.getDecayChains();
    for (std::size_t ci = 0; ci < plan.chains_info.size(); ++ci) {
        const ChainInfo& ch = plan.chains_info[ci];
        const std::size_t n_jp = ch.intermediate_combs.size();
        if (ch.slcombs_per_jp.size() != n_jp ||
            ch.nsigma_per_jp.size() != n_jp ||
            ch.nodes_per_jp.size() != n_jp ||
            ch.sl_combinations_per_jp.size() != n_jp ||
            ch.resonance_combos_per_jp.size() != n_jp) {
            addErrorOnce(plan, "internal model error: chain '" + ch.name +
                "' expanded JP arrays are not aligned with intermediate_combs (JP=" +
                std::to_string(n_jp) + ", nodes=" +
                std::to_string(ch.nodes_per_jp.size()) + ", sl_tables=" +
                std::to_string(ch.sl_combinations_per_jp.size()) + ", res_combos=" +
                std::to_string(ch.resonance_combos_per_jp.size()) + ", slcombs=" +
                std::to_string(ch.slcombs_per_jp.size()) + ", nsigma=" +
                std::to_string(ch.nsigma_per_jp.size()) + ")");
            continue;
        }
        const std::size_t n_steps = ci < decay_chains.size()
            ? decay_chains[ci].decay_steps.size() : 0;
        for (std::size_t jp = 0; jp < n_jp; ++jp) {
            const std::string ctx = "internal model error: chain '" + ch.name +
                "' JP[" + std::to_string(jp) + "]: ";
            if (ch.sl_combinations_per_jp[jp].size() !=
                static_cast<std::size_t>(ch.slcombs_per_jp[jp])) {
                addErrorOnce(plan, ctx + "slcombs_per_jp=" +
                    std::to_string(ch.slcombs_per_jp[jp]) +
                    " != sl_combinations_per_jp size " +
                    std::to_string(ch.sl_combinations_per_jp[jp].size()));
            }
            if (ch.nodes_per_jp[jp].size() != n_steps) {
                addErrorOnce(plan, ctx + "nodes_per_jp has " +
                    std::to_string(ch.nodes_per_jp[jp].size()) +
                    " steps != decay_steps " + std::to_string(n_steps));
            }
            for (const auto& slcombo : ch.sl_combinations_per_jp[jp]) {
                if (slcombo.size() != n_steps) {
                    addErrorOnce(plan, ctx +
                        "sl_combinations_per_jp entry step count " +
                        std::to_string(slcombo.size()) + " != decay_steps " +
                        std::to_string(n_steps));
                    break;
                }
            }
            if (ch.nsigma_per_jp[jp] != ch.nsigma_per_jp[0]) {
                addErrorOnce(plan, ctx + "nsigma_per_jp=" +
                    std::to_string(ch.nsigma_per_jp[jp]) + " != chain nSigma " +
                    std::to_string(ch.nsigma_per_jp[0]));
            }
            for (const auto& rcombo : ch.resonance_combos_per_jp[jp]) {
                if (rcombo.size() != ch.intermediate_combs[jp].size()) {
                    addErrorOnce(plan, ctx + "resonance combo has " +
                        std::to_string(rcombo.size()) +
                        " entries != intermediate count " +
                        std::to_string(ch.intermediate_combs[jp].size()));
                    break;
                }
            }
        }
    }
}

void buildParameterPlans(PlanData& plan)
{
    // Profile：与参数化无关的静态计数
    Profile& prof = plan.profile;
    prof = Profile{};
    prof.n_chains = static_cast<int>(plan.chains_info.size());
    prof.n_waves = static_cast<int>(plan.resonance_names.size());
    prof.n_blocks = prof.n_waves;
    prof.n_amplitudes = static_cast<int>(plan.amplitude_names.size());
    prof.n_sl_groups = static_cast<int>(plan.nsl_vectors.size());
    prof.n_partial_waves = prof.n_sl_groups;
    for (const auto& ci : plan.chains_info) {
        prof.slcombs_per_jp.insert(prof.slcombs_per_jp.end(),
                                   ci.slcombs_per_jp.begin(), ci.slcombs_per_jp.end());
        prof.nsigma_per_jp.insert(prof.nsigma_per_jp.end(),
                                  ci.nsigma_per_jp.begin(), ci.nsigma_per_jp.end());
    }
    for (int n : prof.slcombs_per_jp) prof.n_sl_total += n;
    for (int n : prof.nsigma_per_jp) prof.n_sigma_total += n;

    // FREEPARAMS 计划（默认）
    ParameterPlan& fp = plan.freeparams_plan;
    fp = ParameterPlan{};
    fp.spec = ParameterizationSpec::FREEPARAMS;
    fp.coupling.matrix = plan.coupling_matrix;
    fp.coupling.param_names = plan.coupling_param_names;
    buildBlocksAndTheta(plan, fp.blocks, fp.theta);

    prof.n_theta = fp.theta.nFree();
    fp.profile = prof;

    // VSPACE 计划：只重算 CouplingMap + 参数名；物理模型/theta 槽不重新展开。
    ParameterPlan& vp = plan.vspace_plan;
    vp = ParameterPlan{};
    vp.spec = ParameterizationSpec::VSPACE;
    vp.coupling = ctpwa::detail::deriveVSpaceCouplingMap(fp.coupling, plan.amplitude_names);
    vp.theta = fp.theta;
    vp.blocks = fp.blocks;
    vp.profile = prof;

    plan.theta_param_names = fp.theta.names();

    // 内部一致性检查：block 列数之和应等于振幅名数；block 数应等于波数
    int total_cols = 0;
    for (const auto& b : fp.blocks) total_cols += b.n_slcombs;
    if (total_cols != prof.n_amplitudes)
        addErrorOnce(plan, "internal model error: block amplitude columns (" +
                           std::to_string(total_cols) + ") != nAmplitudes (" +
                           std::to_string(prof.n_amplitudes) + ")");
    if (static_cast<int>(fp.blocks.size()) != prof.n_waves)
        addErrorOnce(plan, "internal model error: block count (" +
                           std::to_string(fp.blocks.size()) + ") != wave count (" +
                           std::to_string(prof.n_waves) + ")");
}

void initPlanData(PlanData& plan, const ConfigParser& parser)
{
    plan = PlanData{};
    plan.config_parser = parser;

    if (!parser.isValid()) {
        plan.errors = parser.errors();
        if (plan.errors.empty()) plan.errors.push_back("config is invalid");
        plan.valid = false;
        return;
    }

    plan.particles = parser.getParticles();
    plan.constraints = parser.getConstraints();

    buildModelChains(plan, parser.getDecayChains(), parser.getResonances(),
                     parser.getGlobalMaxL());
    validateModelData(plan);
    buildParameterPlans(plan);

    if (!plan.errors.empty()) plan.valid = false;
    else plan.valid = true;
}

}  // namespace

// ChainInfo::resolvedResonanceCombos — 把 Info 构造期保存的共振组合（{tag,name}）
// 查表解析为 const Resonance*。不做笛卡尔积展开；只按 intermediate_combs 的位置
// 在对应 JP 槽的共振列表里查找（与旧 calculateAmplitudes/AmpProgram 顺序一致）。
std::vector<std::vector<const Resonance*>> ChainInfo::resolvedResonanceCombos(
    std::size_t jp_index) const
{
    const std::string ctx = "ChainInfo '" + name + "' JP[" +
                            std::to_string(jp_index) + "]";
    if (jp_index >= intermediate_combs.size() ||
        jp_index >= resonance_combos_per_jp.size()) {
        throw std::runtime_error(
            ctx + ": resolvedResonanceCombos: jp_index out of range "
                  "(intermediate_combs=" + std::to_string(intermediate_combs.size()) +
                  ", resonance_combos_per_jp=" +
                  std::to_string(resonance_combos_per_jp.size()) + ")");
    }

    // 每个 JP 槽内 {tag, name} → const Resonance* 的查表索引（只建一次）。
    using SlotKey = std::pair<std::string, std::vector<int>>;
    std::map<SlotKey, std::map<ResonanceRef, const Resonance*>> slot_lookup;
    for (const auto& kv : intermediate_resonance_map) {
        auto& by_ref = slot_lookup[kv.first];
        for (const auto& r : kv.second)
            by_ref.emplace(ResonanceRef{r.getTag(), r.getName()}, &r);
    }

    const std::vector<Particle>& comb = intermediate_combs[jp_index];
    const std::vector<ResonanceCombo>& saved = resonance_combos_per_jp[jp_index];
    std::vector<std::vector<const Resonance*>> out;
    out.reserve(saved.size());

    for (std::size_t ci = 0; ci < saved.size(); ++ci) {
        const ResonanceCombo& ref_combo = saved[ci];
        if (ref_combo.size() != comb.size()) {
            throw std::runtime_error(
                ctx + " combo[" + std::to_string(ci) +
                "]: resonance_combos_per_jp entry has " +
                std::to_string(ref_combo.size()) +
                " resonances but intermediate_combs has " +
                std::to_string(comb.size()) + " intermediates");
        }
        std::vector<const Resonance*> resolved;
        resolved.reserve(ref_combo.size());
        for (std::size_t k = 0; k < ref_combo.size(); ++k) {
            const Particle& p = comb[k];
            const Resonance* found = nullptr;
            const SlotKey key = {p.name, {p.spin, p.parity}};
            auto sit = slot_lookup.find(key);
            if (sit != slot_lookup.end()) {
                auto rit = sit->second.find(ref_combo[k]);
                if (rit != sit->second.end()) found = rit->second;
            }
            if (!found) {
                throw std::runtime_error(
                    ctx + " combo[" + std::to_string(ci) + "] pos[" +
                    std::to_string(k) + "]: saved resonance {" +
                    ref_combo[k].first + "," + ref_combo[k].second +
                    "} not found in intermediate_resonance_map for intermediate '" +
                    p.name + "' [J(2J+1)=" + std::to_string(p.spin) +
                    ", P=" + std::to_string(p.parity) + "]");
            }
            resolved.push_back(found);
        }
        out.push_back(std::move(resolved));
    }
    return out;
}

struct DecayInfo::Plan {
    PlanData data;
};

std::shared_ptr<const DecayInfo::Plan> DecayInfo::makePlan(const ConfigParser& parser)
{
    auto plan = std::make_shared<Plan>();
    try {
        initPlanData(plan->data, parser);
    } catch (const std::exception& e) {
        addErrorOnce(plan->data, std::string("failed to build model: ") + e.what());
        plan->data.valid = false;
    }
    return plan;
}

DecayInfo::DecayInfo(const std::string& config_file)
{
    ConfigParser parser(config_file);
    plan_ = makePlan(parser);
}

DecayInfo::DecayInfo(const ConfigParser& parser)
{
    plan_ = makePlan(parser);
}

bool DecayInfo::isValid() const
{
    return plan_ && plan_->data.valid;
}

const std::vector<std::string>& DecayInfo::errors() const
{
    static const std::vector<std::string> kEmpty;
    return plan_ ? plan_->data.errors : kEmpty;
}

const ConfigParser& DecayInfo::configParser() const
{
    static const ConfigParser kEmpty;
    return plan_ ? plan_->data.config_parser : kEmpty;
}

const std::vector<std::string>& DecayInfo::dataOrder() const
{
    return configParser().getDataOrder();
}

int DecayInfo::globalMaxL() const
{
    return configParser().getGlobalMaxL();
}

const std::vector<Particle>& DecayInfo::particles() const
{
    static const std::vector<Particle> kEmpty;
    return plan_ ? plan_->data.particles : kEmpty;
}

const std::vector<ChainInfo>& DecayInfo::chainInfos() const
{
    static const std::vector<ChainInfo> kEmpty;
    return plan_ ? plan_->data.chains_info : kEmpty;
}

const std::vector<std::string>& DecayInfo::amplitudeNames() const
{
    static const std::vector<std::string> kEmpty;
    return plan_ ? plan_->data.amplitude_names : kEmpty;
}

int DecayInfo::nAmplitudes() const
{
    return static_cast<int>(amplitudeNames().size());
}

const std::vector<std::string>& DecayInfo::resonanceNames() const
{
    static const std::vector<std::string> kEmpty;
    return plan_ ? plan_->data.resonance_names : kEmpty;
}

const std::vector<std::string>& DecayInfo::paramNames() const
{
    static const std::vector<std::string> kEmpty;
    return plan_ ? plan_->data.coupling_param_names : kEmpty;
}

int DecayInfo::nFreeParams() const
{
    return static_cast<int>(paramNames().size());
}

const CouplingMatrixResult& DecayInfo::couplingMatrix() const
{
    static const CouplingMatrixResult kEmpty{};
    return plan_ ? plan_->data.coupling_matrix : kEmpty;
}

bool DecayInfo::hasCouplingMatrix() const
{
    return plan_ && plan_->data.use_coupling_matrix;
}

const std::vector<ConstraintConfig>& DecayInfo::constraints() const
{
    static const std::vector<ConstraintConfig> kEmpty;
    return plan_ ? plan_->data.constraints : kEmpty;
}

const std::vector<std::string>& DecayInfo::resonanceParamNames() const
{
    static const std::vector<std::string> kEmpty;
    return plan_ ? plan_->data.theta_param_names : kEmpty;
}

const std::vector<int>& DecayInfo::nSLvectors() const
{
    static const std::vector<int> kEmpty;
    return plan_ ? plan_->data.nsl_vectors : kEmpty;
}

const DecayInfo::Profile& DecayInfo::profile() const
{
    static const Profile kEmpty;
    return plan_ ? plan_->data.profile : kEmpty;
}

const DecayInfo::ParameterPlan& DecayInfo::parameterPlan(ParameterizationSpec spec) const
{
    if (spec == ParameterizationSpec::FREEPARAMS)
        return plan_->data.freeparams_plan;
    if (spec == ParameterizationSpec::VSPACE)
        return plan_->data.vspace_plan;
    throw std::invalid_argument("DecayInfo::parameterPlan: unknown ParameterizationSpec");
}

const DecayInfo::ParameterPlan& DecayInfo::parameterPlan(int fit_mode) const
{
    ParameterizationSpec spec = ParameterizationSpec::FREEPARAMS;
    if (!parameterizationSpecFromInt(fit_mode, &spec))
        throw std::invalid_argument("DecayInfo::parameterPlan: invalid fit_mode " +
                                    std::to_string(fit_mode) + " (expected 0=FREEPARAMS, 1=VSPACE)");
    return parameterPlan(spec);
}

const DecayInfo::ParameterPlan& DecayInfo::defaultParameterPlan() const
{
    return parameterPlan(ParameterizationSpec::FREEPARAMS);
}

void DecayInfo::summary() const
{
    const auto& d = plan_->data;
    printf("=== DecayInfo ===\n");
    printf("Particles: %zu\n", d.particles.size());
    for (const auto& p : d.particles)
        printf("  %s J=%s P=%d mass=%.4f\n", p.name.c_str(),
               physSpinStr(p.spin).c_str(), p.parity, p.mass);
    size_t n_ec = 0;
    for (const auto& c : chains()) n_ec += (size_t)c.counts()[2];
    printf("Chains: %zu | Amplitudes: %zu | Exact chains: %zu\n",
           d.chains_info.size(), d.amplitude_names.size(), n_ec);
    std::set<std::string> unique_theta;
    for (const auto& n : d.theta_param_names) unique_theta.insert(n);
    printf("Constraints: %zu | Param names: %zu | Resonance theta: %zu (unique %zu)\n",
           d.constraints.size(), d.coupling_param_names.size(),
           d.theta_param_names.size(), unique_theta.size());
    if (!d.valid) {
        printf("VALID: false (%zu error(s))\n", d.errors.size());
        for (const auto& e : d.errors) printf("  ERROR: %s\n", e.c_str());
    }
}

void DecayInfo::print(int level) const
{
    summary();
    if (level <= 0) return;
    auto cvs = chains();
    printf("Chains (%zu):\n", cvs.size());
    for (size_t ci = 0; ci < cvs.size(); ++ci) {
        const auto& c = cvs[ci];
        const auto cnt = c.counts();
        printf("  [%zu] %s: %s  (ints=%d res=%d chains=%d waves=%d)\n",
               ci, c.name.c_str(), c.topology.c_str(),
               cnt[0], cnt[1], cnt[2], cnt[3]);
        if (level >= 2) {
            for (const auto& s : c.steps) printf("      step %s\n", s.c_str());
            for (const auto& s : c.intermediates) printf("      int  %s\n", s.c_str());
            auto ec = c.exactchains();
            printf("      Exact chains (%zu):\n", ec.size());
            for (const auto& s : ec) printf("        %s\n", s.c_str());
        }
    }
    if (level >= 2) {
        const auto& constraints = plan_->data.constraints;
        printf("Constraints (%zu):\n", constraints.size());
        for (const auto& c : constraints) {
            std::string names_str;
            for (size_t ni = 0; ni < c.names.size(); ++ni) {
                if (ni > 0) names_str += ", ";
                names_str += c.names[ni];
            }
            printf("  trans: [%s]", names_str.c_str());
            if (!c.values.empty()) printf(" = (%.1f)", std::real(c.values[0]));
            printf("\n");
        }
    }
    if (level >= 3) {
        const auto& d = plan_->data;
        printf("Amplitudes (%zu):\n", d.amplitude_names.size());
        for (size_t i = 0; i < d.amplitude_names.size(); ++i)
            printf("  [%zu] %s\n", i, d.amplitude_names[i].c_str());
        printf("Param names (%zu):\n", d.coupling_param_names.size());
        for (size_t i = 0; i < d.coupling_param_names.size(); ++i)
            printf("  [%zu] %s\n", i, d.coupling_param_names[i].c_str());
        printf("Theta params (%zu):\n", d.theta_param_names.size());
        for (size_t i = 0; i < d.theta_param_names.size(); ++i)
            printf("  [%zu] %s\n", i, d.theta_param_names[i].c_str());
    }
}

std::vector<ChainView> DecayInfo::chains() const
{
    std::vector<ChainView> out;
    if (!plan_) return out;
    const auto& d = plan_->data;
    const auto& dcs = d.config_parser.getDecayChains();
    for (size_t ci = 0; ci < dcs.size() && ci < d.chains_info.size(); ++ci) {
        const auto& dc = dcs[ci];
        const auto& info = d.chains_info[ci];
        ChainView cv;
        cv.name = dc.name;
        {
            std::string topo;
            for (const auto& st : dc.decay_steps) {
                if (!topo.empty()) topo += "_";
                topo += st.mother + "→" + st.daughters[0] + "+" + st.daughters[1];
            }
            cv.topology = topo;
        }
        cv.exact_chain_strings = d.config_parser.getExactChainStrings(dc);
        cv.amplitude_names = info.amplitude_names;
        for (const auto& st : dc.decay_steps) {
            cv.steps.push_back(st.mother + "->" + st.daughters[0]
                               + "+" + st.daughters[1]
                               + slFilterText(st.sl_filter));
        }
        for (const auto& rc : dc.resonance_chains) {
            std::string s = rc.intermediate + ":";
            for (const auto& sc : rc.spin_chains) {
                s += " [" + physSpinStr(sc.spin_parity[0]) + ","
                   + std::to_string(sc.spin_parity[1]) + "]:";
                for (const auto& r : sc.resonances) {
                    s += " " + r;
                    ++cv.n_resonances;
                }
            }
            cv.intermediates.push_back(s);
        }
        out.push_back(std::move(cv));
    }
    return out;
}

std::vector<std::string> DecayInfo::exactchains(
    int chain, const std::string& containing) const
{
    if (!plan_) return {};
    const auto& d = plan_->data;
    if (chain < 0) {
        std::vector<std::string> out;
        const auto& dcs = d.config_parser.getDecayChains();
        for (size_t i = 0; i < dcs.size(); ++i) {
            auto v = d.config_parser.getExactChainStrings(dcs[i], containing);
            out.insert(out.end(), v.begin(), v.end());
        }
        return out;
    }
    return d.config_parser.getExactChainStrings(chain, containing);
}

std::vector<std::string> DecayInfo::amplitudes(
    int chain, const std::string& resonance) const
{
    if (!plan_) return {};
    const auto& d = plan_->data;
    const std::vector<std::string>* names = nullptr;
    if (chain < 0) names = &d.amplitude_names;
    else if ((size_t)chain < d.chains_info.size()) names = &d.chains_info[chain].amplitude_names;
    else return {};
    if (resonance.empty()) return *names;
    std::vector<std::string> out;
    for (const auto& n : *names)
        if (n.find(resonance) != std::string::npos) out.push_back(n);
    return out;
}

void DecayInfo::printExactChains(const std::string& containing) const
{
    auto ec = exactchains(-1, containing);
    printf("# exact chains: %zu\n", ec.size());
    for (const auto& s : ec) printf("%s\n", s.c_str());
}

// 拟合参数名扁平打印（与 printExactChains 并列的调试入口; CPU 即可）
// 布局与拟合参数向量一致: [Re_coupling | Im_coupling | theta]; 下标即 parameters.txt 的 idx
void DecayInfo::printParamNames(const std::string& containing) const
{
    if (!plan_) return;
    const auto& d = plan_->data;
    const auto& param_names = d.coupling_param_names;
    const auto& theta_names = d.theta_param_names;
    const size_t n_coup = param_names.size();
    const size_t n_theta = theta_names.size();
    if (!d.use_coupling_matrix || n_coup == 0) {
        printf("# param names: %zu (无耦合矩阵/无振幅, 检查链过滤与分波白名单)\n", n_coup);
        return;
    }
    const auto& cm = d.coupling_matrix;
    const size_t n_chain = static_cast<size_t>(cm.n_chain_free);
    printf("# param names: %zu (chain×step: %zu chain + %d step) | waves: %d | theta: %zu\n",
           n_coup, n_chain, cm.n_step_free, cm.n_amps, n_theta);
    for (size_t i = 0; i < n_coup; ++i) {
        if (!containing.empty()
            && param_names[i].find(containing) == std::string::npos)
            continue;
        printf("  [%2zu] %s %s\n", i,
               i < n_chain ? "(chain)" : "(step )",
               param_names[i].c_str());
    }
    for (size_t j = 0; j < n_theta; ++j) {
        if (!containing.empty()
            && theta_names[j].find(containing) == std::string::npos)
            continue;
        printf("  [%2zu] (theta) %s\n", n_coup + j, theta_names[j].c_str());
    }
    if (containing.empty())
        printf("note: 拟合脚本通常把 [0] 固定为 1+0i 作参考相位(见 fit.py); 引擎本身不固定\n");
}

// ---- ChainView ----
std::vector<std::string> ChainView::exactchains(const std::string& containing) const
{
    if (containing.empty()) return exact_chain_strings;
    std::vector<std::string> out;
    for (const auto& s : exact_chain_strings)
        if (s.find(containing) != std::string::npos) out.push_back(s);
    return out;
}

std::vector<int> ChainView::counts() const
{
    std::vector<int> out(4, 0);
    out[0] = (int)intermediates.size();
    out[1] = n_resonances;
    out[2] = (int)exact_chain_strings.size();
    out[3] = (int)amplitude_names.size();
    return out;
}

void ChainView::print() const
{
    auto cnt = counts();
    printf("Chain: %s  (ints=%d res=%d chains=%d waves=%d)\n",
           name.c_str(), cnt[0], cnt[1], cnt[2], cnt[3]);
    for (const auto& s : steps) printf("  step %s\n", s.c_str());
    for (const auto& s : intermediates) printf("  int  %s\n", s.c_str());
    auto ec = exactchains();
    printf("  Exact chains (%zu):\n", ec.size());
    for (const auto& s : ec) printf("    %s\n", s.c_str());
    printf("  Amplitudes (%zu):\n", amplitude_names.size());
    for (const auto& s : amplitude_names) printf("    %s\n", s.c_str());
}
