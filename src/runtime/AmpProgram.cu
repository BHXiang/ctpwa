// src/runtime/AmpProgram.cu — 不可变 host 振幅程序构建（M2 / Phase 2A）
//
// 本文件把 DecayInfo（静态模型）+ ParameterPlan（参数计划）转成运行期可复用的
// host-only 蓝图 AmpProgram：
//   * chains_：每条 chain×JP 一个 AmpProgramChain（DecayNodeHost/Amp2BD、全同粒子组、
//     共振组合数、block 下标）；运行期据此为每条 chain×JP 建一个 AmpCasDecay；
//   * blocks_：与 ParameterPlan::blocks 顺序一致的 AmpProgramBlock（Resonance 模板
//     副本已应用 fix_var、free_indices/free_ranges、trans skip/conjugate、
//     var_range_override、site/nSL 与原始 plan 溯源）。
//
// 物理/顺序语义与旧 `Analysis::calculateAmplitudes` 逐项对齐：
//   1) chain 顺序 = ConfigParser::getDecayChains()（= DecayInfo::chainInfos()）；
//   2) 每条 chain 的 JP 组合 = ChainInfo::intermediate_combs；
//   3) 每步 Amp2BD 的 spins/parities（particles + JP 覆盖）、全同子粒子判定、sl_filter、
//      maxL=DecayInfo::globalMaxL()、p_break/has_bf/bf_d 与旧路径相同；
//   4) 共振组合 = (comb 中各中间态) × intermediate_resonance_map[key] 的笛卡尔积，
//      顺序为旧 calculateAmplitudes 的嵌套顺序（前一个中间态变化最慢）；
//   5) fix_var 覆盖：对每个 Resonance 副本按 `name_param` 写入（free_var 取消）；
//   6) trans 折叠 skip/conjugate、同名共振共享、var_equal owner/ghost 与
//      ParameterPlan::theta 槽逐项校验。
//
// 不读数据文件、不建任何设备资源；模型与 plan 不一致时显式抛 std::runtime_error，
// 不生成半可用程序。

#include <runtime/AmpProgram.h>

#include <Info.cuh>
#include <PermTopology.h>
#include <Polarization.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

namespace {

[[noreturn]] void fail(const std::string& msg)
{
    throw std::runtime_error("AmpProgram::build: " + msg);
}

std::string joinInts(const std::vector<int>& v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

std::string joinNames(const std::vector<std::string>& v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += v[i];
    }
    s += "]";
    return s;
}

std::string joinRanges(const std::vector<std::vector<double>>& v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ",";
        s += "[";
        for (std::size_t j = 0; j < v[i].size(); ++j) {
            if (j) s += ",";
            s += std::to_string(v[i][j]);
        }
        s += "]";
    }
    s += "]";
    return s;
}

// 校验用浮点比较（theta.init_value 由同一份 config 数值派生；允许极小误差，
// 便于 plan 经 Python/C++ 往返后的严格校验）。
bool closeDouble(double a, double b)
{
    if (a == b) return true;
    if (std::isnan(a) || std::isnan(b)) return false;
    const double scale = std::max({1.0, std::abs(a), std::abs(b)});
    return std::abs(a - b) <= 1e-12 * scale;
}

// 与 Info.cu/old calculateAmplitudes 相同的 free 展开：{-1}=全部；否则取合法下标。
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

// 每条 chain 的全同粒子组（与旧 calculateAmplitudes/Info.cu 收集逻辑一致）。
std::vector<std::pair<std::vector<std::string>, bool>> collectIdenticalGroups(
    const std::vector<Particle>& particles, const DecayChainConfig& chain)
{
    std::set<std::string> chain_particles;
    for (const auto& step : chain.decay_steps) {
        chain_particles.insert(step.mother);
        for (const auto& d : step.daughters) chain_particles.insert(d);
    }
    std::map<std::string, std::vector<std::string>> groups_by_name;
    std::map<std::string, bool> group_boson;
    for (const auto& p : particles) {
        if (p.identical_group.empty() ||
            chain_particles.find(p.name) == chain_particles.end())
            continue;
        groups_by_name[p.identical_group].push_back(p.name);
        group_boson[p.identical_group] = !p.is_fermion();
    }
    std::vector<std::pair<std::vector<std::string>, bool>> groups;
    for (const auto& [gname, members] : groups_by_name) {
        if (members.size() >= 2)
            groups.push_back({members, group_boson[gname]});
    }
    return groups;
}

// 按旧 calculateAmplitudes 的每一步逻辑重建 Amp2BD/DecayNodeHost。
std::vector<DecayNodeHost> buildChainNodes(const std::vector<Particle>& particles,
                                           const DecayChainConfig& chain,
                                           const std::vector<Particle>& comb,
                                           int global_max_l)
{
    std::vector<DecayNodeHost> nodes;
    nodes.reserve(chain.decay_steps.size());
    for (const auto& step : chain.decay_steps) {
        if (step.daughters.size() != 2) {
            fail("chain '" + chain.name + "' step '" + step.mother +
                 "' must have exactly 2 daughters (got " +
                 std::to_string(step.daughters.size()) + ")");
        }
        std::array<int, 3> spins = {0, 0, 0};
        std::array<int, 3> parities = {0, 0, 0};
        for (const auto& particle : particles) {
            if (particle.name == step.mother) {
                spins[0] = particle.spin;
                parities[0] = particle.parity;
            }
            for (std::size_t i = 0; i < step.daughters.size(); ++i) {
                if (particle.name == step.daughters[i]) {
                    spins[i + 1] = particle.spin;
                    parities[i + 1] = particle.parity;
                }
            }
        }
        for (const auto& res_jp : comb) {
            if (res_jp.name == step.mother) {
                spins[0] = res_jp.spin;
                parities[0] = res_jp.parity;
            }
            for (std::size_t i = 0; i < step.daughters.size(); ++i) {
                if (res_jp.name == step.daughters[i]) {
                    spins[i + 1] = res_jp.spin;
                    parities[i + 1] = res_jp.parity;
                }
            }
        }
        // 全同粒子由 Constraints.identical 自动检测（无需手动开关）
        bool identical_d = false;
        bool is_boson = true;
        const Particle* d1 = nullptr;
        const Particle* d2 = nullptr;
        for (const auto& p : particles) {
            if (p.name == step.daughters[0]) d1 = &p;
            if (p.name == step.daughters[1]) d2 = &p;
        }
        if (d1 && d2 && !d1->identical_group.empty() &&
            d1->identical_group == d2->identical_group) {
            identical_d = true;
            is_boson = !d1->is_fermion();
        }
        // 分波白名单: [[S, L], ...] → set<pair<int,int>>（与旧路径同序）
        std::set<std::pair<int, int>> sl_filter;
        for (const auto& sf : step.sl_filter)
            if (sf.size() >= 2) sl_filter.insert({sf[0], sf[1]});
        Amp2BD amp2bd(spins, parities, identical_d, is_boson, global_max_l,
                      step.p_break, step.has_bf, step.bf_d, std::move(sl_filter));
        nodes.push_back(DecayNodeHost{amp2bd, step.mother,
                                      step.daughters[0], step.daughters[1]});
    }
    return nodes;
}

// 与 AmpCasDecay::getSLCombinations().size() 等价：任一步无合法 SL → 0；无节点 → 1。
int countSLCombinations(const std::vector<DecayNodeHost>& nodes)
{
    if (nodes.empty()) return 1;
    std::int64_t n = 1;
    for (const auto& node : nodes) {
        const std::size_t m = node.amp.getSL().size();
        if (m == 0) return 0;
        n *= static_cast<std::int64_t>(m);
        if (n > std::numeric_limits<int>::max())
            fail("SL combination count overflows int");
    }
    return static_cast<int>(n);
}

// 与 Info.cu buildModelChains 中 nsigma_for_chain 的估算完全一致（安静模式）。
int computeChainNSigma(
    const DecayChainConfig& chain,
    const std::vector<std::pair<std::vector<std::string>, bool>>& identical_groups)
{
    if (identical_groups.empty()) return 1;
    std::vector<ctpwa::PermChainNode> topo_nodes;
    std::map<std::string, int> particle_to_index;
    int next_index = 0;
    for (const auto& step : chain.decay_steps) {
        if (step.daughters.size() < 2) continue;
        topo_nodes.push_back({step.mother, step.daughters[0], step.daughters[1]});
        for (const auto& nm : {step.mother, step.daughters[0], step.daughters[1]})
            if (particle_to_index.count(nm) == 0)
                particle_to_index[nm] = next_index++;
    }
    ctpwa::PermTopology topo = ctpwa::buildPermTopology(
        ctpwa::PermTopologyNameInputs{topo_nodes, particle_to_index,
                                      identical_groups, chain.name, true});
    return std::max(1, topo.nSigma());
}

// 跨链 trans 链接（与 Info.cu buildBlocksAndTheta 同一算法）。
std::map<std::string, std::set<std::string>> buildChainLinked(
    const std::vector<ConstraintConfig>& constraints,
    const std::vector<ChainInfo>& chain_infos)
{
    std::map<std::string, std::set<std::string>> chain_linked;
    for (const auto& c : constraints) {
        if (c.type != "trans" || c.names.size() < 2) continue;
        std::vector<std::string> matched;
        for (const auto& cn : c.names) {
            for (const auto& ch : chain_infos) {
                if (ch.name.find(cn) != std::string::npos) {
                    matched.push_back(ch.name);
                    break;
                }
            }
        }
        for (std::size_t i = 0; i < matched.size(); ++i)
            for (std::size_t j = 0; j < matched.size(); ++j)
                if (i != j) chain_linked[matched[i]].insert(matched[j]);
    }
    return chain_linked;
}

// 该 JP 组合下的共振组合（与 old calculateAmplitudes 的笛卡尔积顺序一致）。
std::vector<std::vector<const Resonance*>> buildResonanceCombinations(
    const ChainInfo& chain_info, const std::vector<Particle>& comb)
{
    std::vector<std::vector<const Resonance*>> combos = {{}};
    for (const auto& particle : comb) {
        const std::pair<std::string, std::vector<int>> key = {
            particle.name, {particle.spin, particle.parity}};
        std::vector<const Resonance*> rlist;
        auto it = chain_info.intermediate_resonance_map.find(key);
        if (it != chain_info.intermediate_resonance_map.end())
            for (const auto& r : it->second) rlist.push_back(&r);
        std::vector<std::vector<const Resonance*>> next;
        next.reserve(combos.size() * rlist.size());
        for (const auto& rc : combos) {
            for (const Resonance* r : rlist) {
                std::vector<const Resonance*> nc = rc;
                nc.push_back(r);
                next.push_back(std::move(nc));
            }
        }
        combos = std::move(next);
    }
    return combos;
}

// fix_var 覆盖：对 block 的 Resonance 模板副本按 `resName_paramName` 写值；
// free_var 取消（与旧 calculateAmplitudes 相同；作用于所有参数，不限 free）。
void applyFixVarOverrides(std::vector<Resonance>& resonances,
                          const std::map<std::string, double>& fix_var_map,
                          const std::set<std::string>& free_var_set)
{
    if (fix_var_map.empty()) return;
    for (auto& res : resonances) {
        const auto& pnames = res.getOrderedParamNames();
        for (std::size_t pi = 0; pi < pnames.size(); ++pi) {
            const std::string nm = res.getName() + "_" + pnames[pi];
            auto it = fix_var_map.find(nm);
            if (it != fix_var_map.end() && !free_var_set.count(nm))
                res.setParam(static_cast<int>(pi), it->second);
        }
    }
}

}  // namespace

std::shared_ptr<const AmpProgram> AmpProgram::build(const DecayInfo& info,
                                                    const ParameterPlan& plan)
{
    // ------------------------------------------------------------------
    // 0) 静态模型有效性
    // ------------------------------------------------------------------
    if (!info.isValid()) {
        std::string msg = "DecayInfo is invalid";
        const auto& errs = info.errors();
        if (!errs.empty()) {
            msg += ": ";
            for (std::size_t i = 0; i < errs.size(); ++i) {
                if (i) msg += "; ";
                msg += errs[i];
            }
        }
        fail(msg);
    }
    const ConfigParser& parser = info.configParser();
    const auto& config_chains = parser.getDecayChains();
    const auto& chain_infos = info.chainInfos();
    const auto& particles = info.particles();
    if (config_chains.empty() || chain_infos.empty())
        fail("model has no decay chains (DecayInfo::chainInfos() is empty)");
    if (config_chains.size() != chain_infos.size())
        fail("model inconsistency: ConfigParser has " +
             std::to_string(config_chains.size()) +
             " chains but DecayInfo::chainInfos() has " +
             std::to_string(chain_infos.size()));
    for (std::size_t i = 0; i < chain_infos.size(); ++i) {
        if (chain_infos[i].name != config_chains[i].name) {
            fail("model inconsistency at chain " + std::to_string(i) +
                 ": chainInfos name '" + chain_infos[i].name +
                 "' != config chain name '" + config_chains[i].name + "'");
        }
    }

    auto program = std::shared_ptr<AmpProgram>(new AmpProgram());
    program->particles_ = particles;

    // 最终态粒子列顺序（= config Data.order）：运行期 MomentaBatch 的列序。
    program->final_state_order_ = info.dataOrder();
    if (program->final_state_order_.empty()) {
        fail("config Data.order is empty; runtime amplitude evaluation needs the "
             "final-state particle order");
    }

    // 初态极化映射（与 analysis::initializePolarization 同一实现）。
    {
        ctpwa::PolarizationInit pol = ctpwa::initializePolarization(program->particles_);
        program->n_polar_ = pol.n_polar;
        program->n_polar_total_ = pol.n_polar_total;
        program->polarization_map_ = std::move(pol.map);
        if (program->n_polar_ <= 0 || program->n_polar_total_ <= 0)
            fail("invalid polarization dimensions (n_polar=" +
                 std::to_string(program->n_polar_) + ", n_polar_total=" +
                 std::to_string(program->n_polar_total_) + ")");
        if (program->n_polar_total_ < program->n_polar_)
            fail("invalid polarization dimensions (n_polar_total=" +
                 std::to_string(program->n_polar_total_) + " < n_polar=" +
                 std::to_string(program->n_polar_) + ")");
        if (!program->polarization_map_.empty() &&
            static_cast<int>(program->polarization_map_.size()) != program->n_polar_)
            fail("polarization map size (" +
                 std::to_string(program->polarization_map_.size()) +
                 ") != n_polar (" + std::to_string(program->n_polar_) + ")");
    }

    // ------------------------------------------------------------------
    // 1) 参数计划基本校验
    // ------------------------------------------------------------------
    if (plan.spec != ParameterizationSpec::FREEPARAMS &&
        plan.spec != ParameterizationSpec::VSPACE) {
        fail("ParameterPlan has unknown ParameterizationSpec enum value " +
             std::to_string(static_cast<int>(plan.spec)));
    }

    const Profile& info_profile = info.profile();
    const Profile& plan_profile = plan.profile;
    auto requireProfileScalar = [&](const char* field, std::int64_t a,
                                    std::int64_t b) {
        if (a != b) {
            fail(std::string("ParameterPlan.profile.") + field +
                 " mismatch: plan=" + std::to_string(a) +
                 " model=" + std::to_string(b));
        }
    };
    requireProfileScalar("n_chains", plan_profile.n_chains, info_profile.n_chains);
    requireProfileScalar("n_waves", plan_profile.n_waves, info_profile.n_waves);
    requireProfileScalar("n_blocks", plan_profile.n_blocks, info_profile.n_blocks);
    requireProfileScalar("n_amplitudes", plan_profile.n_amplitudes,
                         info_profile.n_amplitudes);
    requireProfileScalar("n_sl_groups", plan_profile.n_sl_groups,
                         info_profile.n_sl_groups);
    requireProfileScalar("n_partial_waves", plan_profile.n_partial_waves,
                         info_profile.n_partial_waves);
    requireProfileScalar("n_sl_total", plan_profile.n_sl_total,
                         info_profile.n_sl_total);
    requireProfileScalar("n_sigma_total", plan_profile.n_sigma_total,
                         info_profile.n_sigma_total);
    requireProfileScalar("n_theta", plan_profile.n_theta, info_profile.n_theta);
    if (plan_profile.slcombs_per_jp != info_profile.slcombs_per_jp)
        fail("ParameterPlan.profile.slcombs_per_jp does not match model");
    if (plan_profile.nsigma_per_jp != info_profile.nsigma_per_jp)
        fail("ParameterPlan.profile.nsigma_per_jp does not match model");

    // 耦合映射的结构性校验（只查尺寸/一致性；数值映射由运行期按 plan.coupling 使用）。
    {
        const CouplingMatrixResult& cm = plan.coupling.matrix;
        if (cm.n_amps != plan_profile.n_amplitudes) {
            fail("ParameterPlan.coupling.n_amps (" + std::to_string(cm.n_amps) +
                 ") != profile.n_amplitudes (" +
                 std::to_string(plan_profile.n_amplitudes) + ")");
        }
        if (static_cast<int>(cm.amp_chain.size()) != cm.n_amps ||
            static_cast<int>(cm.amp_chain_ratio.size()) != cm.n_amps ||
            static_cast<int>(cm.amp_step_params.size()) != cm.n_amps) {
            fail("ParameterPlan.coupling has inconsistent per-amplitude arrays "
                 "(n_amps=" + std::to_string(cm.n_amps) + ", amp_chain=" +
                 std::to_string(cm.amp_chain.size()) + ", amp_chain_ratio=" +
                 std::to_string(cm.amp_chain_ratio.size()) + ", amp_step_params=" +
                 std::to_string(cm.amp_step_params.size()) + ")");
        }
        if (static_cast<int>(plan.coupling.param_names.size()) != cm.n_free) {
            fail("ParameterPlan.coupling.param_names size (" +
                 std::to_string(plan.coupling.param_names.size()) +
                 ") != coupling.n_free (" + std::to_string(cm.n_free) + ")");
        }
    }

    // ------------------------------------------------------------------
    // 2) 按旧 calculateAmplitudes 顺序重建 chain×JP / block
    // ------------------------------------------------------------------
    const auto& config_res = parser.getResonances();
    const auto& fix_var_map = parser.getFixVar();
    const auto& free_var_set = parser.getFreeVar();
    const auto& var_equal_groups = parser.getVarEqual();
    const auto chain_linked = buildChainLinked(info.constraints(), chain_infos);

    std::map<std::string, std::vector<std::vector<std::string>>> chain_resonances;
    std::map<std::string, int> chain_comb_index;
    std::vector<int> expected_slcombs_flat;
    std::vector<int> expected_nsigmas_flat;

    int global_site = 0;
    std::size_t block_cursor = 0;

    for (std::size_t chain_idx = 0; chain_idx < chain_infos.size(); ++chain_idx) {
        const ChainInfo& ci_info = chain_infos[chain_idx];
        const DecayChainConfig& chain_cfg = config_chains[chain_idx];
        const std::string chain_ctx = "chain " + std::to_string(chain_idx) +
                                      " ('" + ci_info.name + "')";

        if (ci_info.intermediate_combs.size() != ci_info.slcombs_per_jp.size() ||
            ci_info.intermediate_combs.size() != ci_info.nsigma_per_jp.size()) {
            fail(chain_ctx + ": intermediate_combs/slcombs_per_jp/nsigma_per_jp "
                 "sizes are inconsistent (" +
                 std::to_string(ci_info.intermediate_combs.size()) + "/" +
                 std::to_string(ci_info.slcombs_per_jp.size()) + "/" +
                 std::to_string(ci_info.nsigma_per_jp.size()) + ")");
        }

        const auto identical_groups = collectIdenticalGroups(particles, chain_cfg);
        const int expected_nsigma = computeChainNSigma(chain_cfg, identical_groups);
        int chain_amp_names = 0;

        for (std::size_t jp_idx = 0; jp_idx < ci_info.intermediate_combs.size(); ++jp_idx) {
            const std::vector<Particle>& comb = ci_info.intermediate_combs[jp_idx];
            const std::string jp_ctx = chain_ctx + " JP[" + std::to_string(jp_idx) + "]";

            const std::vector<DecayNodeHost> nodes =
                buildChainNodes(particles, chain_cfg, comb, info.globalMaxL());
            if (nodes.empty())
                fail(jp_ctx + ": chain has no decay steps (Amp2BD node list is empty)");
            const int nsl = countSLCombinations(nodes);

            if (ci_info.slcombs_per_jp[jp_idx] != nsl) {
                fail(jp_ctx + ": ChainInfo slcombs_per_jp=" +
                     std::to_string(ci_info.slcombs_per_jp[jp_idx]) +
                     " != rebuilt SL combinations " + std::to_string(nsl));
            }
            if (ci_info.nsigma_per_jp[jp_idx] != expected_nsigma) {
                fail(jp_ctx + ": ChainInfo nsigma_per_jp=" +
                     std::to_string(ci_info.nsigma_per_jp[jp_idx]) +
                     " != rebuilt nSigma " + std::to_string(expected_nsigma));
            }
            expected_slcombs_flat.push_back(nsl);
            expected_nsigmas_flat.push_back(expected_nsigma);

            auto res_combos = buildResonanceCombinations(ci_info, comb);
            chain_amp_names += nsl * static_cast<int>(res_combos.size());

            // 每条 chain×JP 对应一个 AmpCasDecay（即使该 JP 无共振组合/无 block，
            // 也保留 chain 程序位置以对齐 SL 组合计数；block_indices 可为空）。
            AmpProgramChain chain_prog;
            chain_prog.chain_index = static_cast<int>(chain_idx);
            chain_prog.jp_index = static_cast<int>(jp_idx);
            chain_prog.chain_name = ci_info.name;
            chain_prog.nodes = nodes;
            chain_prog.identical_groups = identical_groups;
            chain_prog.n_slcombs = nsl;
            const int chain_prog_idx = static_cast<int>(program->chains_.size());
            program->chains_.push_back(std::move(chain_prog));

            for (const auto& res_combo : res_combos) {
                const int ci = chain_comb_index[ci_info.name]++;
                const std::string block_ctx = jp_ctx + " combo[" + std::to_string(ci) + "]";

                if (block_cursor >= plan.blocks.size()) {
                    fail("ParameterPlan has fewer blocks (" +
                         std::to_string(plan.blocks.size()) +
                         ") than the model (missing block at " + block_ctx + ")");
                }
                const BlockBinding& pb = plan.blocks[block_cursor];

                // ---- block 顺序/site/nSL 校验 ----
                if (pb.chain_index != static_cast<int>(chain_idx)) {
                    fail("ParameterPlan block[" + std::to_string(block_cursor) +
                         "] chain_index=" + std::to_string(pb.chain_index) +
                         " != expected " + std::to_string(chain_idx) +
                         " (" + block_ctx + ")");
                }
                if (pb.chain_name != ci_info.name) {
                    fail("ParameterPlan block[" + std::to_string(block_cursor) +
                         "] chain_name='" + pb.chain_name + "' != expected '" +
                         ci_info.name + "' (" + block_ctx + ")");
                }
                if (pb.block_index_in_chain != ci) {
                    fail("ParameterPlan block[" + std::to_string(block_cursor) +
                         "] block_index_in_chain=" +
                         std::to_string(pb.block_index_in_chain) + " != expected " +
                         std::to_string(ci) + " (" + block_ctx + ")");
                }
                if (pb.site != global_site) {
                    fail("ParameterPlan block[" + std::to_string(block_cursor) +
                         "] site=" + std::to_string(pb.site) + " != expected " +
                         std::to_string(global_site) + " (" + block_ctx + ")");
                }
                if (pb.n_slcombs != nsl) {
                    fail("ParameterPlan block[" + std::to_string(block_cursor) +
                         "] n_slcombs=" + std::to_string(pb.n_slcombs) +
                         " != expected " + std::to_string(nsl) + " (" + block_ctx + ")");
                }
                if (pb.resonances.size() != res_combo.size()) {
                    fail("ParameterPlan block[" + std::to_string(block_cursor) +
                         "] resonance count=" + std::to_string(pb.resonances.size()) +
                         " != model " + std::to_string(res_combo.size()) +
                         " (" + block_ctx + ")");
                }

                // ---- trans 折叠的期望 skip/conjugate（与 Info.cu 同一顺序依赖） ----
                std::set<std::string> expected_skip;
                std::map<std::string, std::string> expected_conj;
                {
                    std::set<std::string> skip_slots_for;
                    std::map<std::string, std::string> conjugate_name_map;
                    for (std::size_t ri = 0; ri < res_combo.size(); ++ri) {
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
                            for (const auto& per_ci : lit->second) {
                                for (const auto& nm : per_ci) {
                                    if (nm == res.getName()) { has_same = true; break; }
                                }
                                if (has_same) break;
                            }
                            if (has_same) break;
                            const std::string& owner_name = lit->second[ci][ri];
                            skip_slots_for.insert(res.getName());
                            if (res.getName() != owner_name)
                                conjugate_name_map[res.getName()] = owner_name;
                            break;
                        }
                    }
                    expected_skip = std::move(skip_slots_for);
                    expected_conj = std::move(conjugate_name_map);
                }

                // ---- 逐共振态校验 name/tag/free/free_range/skip/conjugate ----
                for (std::size_t ri = 0; ri < res_combo.size(); ++ri) {
                    const Resonance& src_res = *res_combo[ri];
                    const ResonanceBinding& rb = pb.resonances[ri];
                    const std::string res_ctx = block_ctx + " res[" + std::to_string(ri) +
                                                "] ('" + src_res.getName() + "')";
                    if (rb.name != src_res.getName()) {
                        fail("ParameterPlan block[" + std::to_string(block_cursor) +
                             "] resonance name='" + rb.name + "' != model '" +
                             src_res.getName() + "' (" + res_ctx + ")");
                    }
                    if (rb.tag != src_res.getTag()) {
                        fail("ParameterPlan block[" + std::to_string(block_cursor) +
                             "] resonance tag='" + rb.tag + "' != model '" +
                             src_res.getTag() + "' (" + res_ctx + ")");
                    }

                    // free 列表/free_range 期望值（config free − fix_var + free_var）
                    auto cit = config_res.find(src_res.getName());
                    if (cit == config_res.end()) {
                        fail("resonance '" + src_res.getName() +
                             "' is not defined in config Resonances (" + res_ctx + ")");
                    }
                    std::vector<int> expected_free;
                    std::vector<std::vector<double>> expected_ranges;
                    if (!cit->second.free.empty()) {
                        expected_free = expandedFreeParams(src_res, cit->second.free);
                        if (!fix_var_map.empty()) {
                            const auto& pnames = src_res.getOrderedParamNames();
                            for (auto itf = expected_free.begin();
                                 itf != expected_free.end();) {
                                const std::string nm =
                                    (static_cast<int>(*itf) < static_cast<int>(pnames.size()))
                                        ? (src_res.getName() + "_" + pnames[*itf])
                                        : (src_res.getName() + "_p" +
                                           std::to_string(*itf));
                                if (fix_var_map.count(nm) && !free_var_set.count(nm))
                                    itf = expected_free.erase(itf);
                                else
                                    ++itf;
                            }
                        }
                        expected_ranges = cit->second.free_range;
                    }
                    if (rb.free_params != expected_free) {
                        fail("ParameterPlan block[" + std::to_string(block_cursor) +
                             "] resonance '" + rb.name + "' free_params=" +
                             joinInts(rb.free_params) + " != expected " +
                             joinInts(expected_free) + " from config free/fix_var (" +
                             res_ctx + ")");
                    }
                    if (rb.free_ranges != expected_ranges) {
                        fail("ParameterPlan block[" + std::to_string(block_cursor) +
                             "] resonance '" + rb.name + "' free_ranges=" +
                             joinRanges(rb.free_ranges) + " != config free_range " +
                             joinRanges(expected_ranges) + " (" + res_ctx + ")");
                    }

                    const bool exp_skip = expected_skip.count(rb.name) != 0;
                    if (rb.skip_slot != exp_skip) {
                        fail("ParameterPlan block[" + std::to_string(block_cursor) +
                             "] resonance '" + rb.name + "' skip_slot=" +
                             (rb.skip_slot ? "true" : "false") + " != expected " +
                             (exp_skip ? "true" : "false") + " from trans folding (" +
                             res_ctx + ")");
                    }
                    const auto cj_it = expected_conj.find(rb.name);
                    const std::string exp_conj =
                        (cj_it != expected_conj.end()) ? cj_it->second : std::string();
                    if (rb.conjugate_to != exp_conj) {
                        fail("ParameterPlan block[" + std::to_string(block_cursor) +
                             "] resonance '" + rb.name + "' conjugate_to='" +
                             rb.conjugate_to + "' != expected '" + exp_conj +
                             "' from trans folding (" + res_ctx + ")");
                    }
                }

                // ---- 构建 AmpProgramBlock ----
                AmpProgramBlock block;
                block.chain_program_index = chain_prog_idx;
                block.site = pb.site;
                block.n_slcombs = pb.n_slcombs;
                block.plan = pb;

                // 共振态模板副本：先复制，再应用 fix_var（与旧 calculateAmplitudes 同序）
                block.resonances.reserve(res_combo.size());
                for (const Resonance* r : res_combo) block.resonances.push_back(*r);
                applyFixVarOverrides(block.resonances, fix_var_map, free_var_set);

                block.free_indices.reserve(pb.resonances.size());
                block.free_ranges.reserve(pb.resonances.size());
                for (const auto& rb : pb.resonances) {
                    block.free_indices.push_back(rb.free_params);
                    block.free_ranges.push_back(rb.free_ranges);
                    if (rb.skip_slot) {
                        block.skip_slots_for.insert(rb.name);
                        if (!rb.conjugate_to.empty())
                            block.conjugate_name_map[rb.name] = rb.conjugate_to;
                    }
                }

                const int block_idx = static_cast<int>(program->blocks_.size());
                program->blocks_.push_back(std::move(block));
                program->chains_[chain_prog_idx].block_indices.push_back(block_idx);

                // 记录该链、该共振组合顺序的名字（供后续 trans 位置匹配）
                {
                    std::vector<std::string> names;
                    names.reserve(res_combo.size());
                    for (const Resonance* r : res_combo) names.push_back(r->getName());
                    auto& cr = chain_resonances[ci_info.name];
                    if (static_cast<int>(cr.size()) <= ci)
                        cr.resize(static_cast<std::size_t>(ci) + 1);
                    cr[static_cast<std::size_t>(ci)] = std::move(names);
                }

                global_site += nsl;
                ++block_cursor;
            }
        }

        if (chain_amp_names != static_cast<int>(ci_info.amplitude_names.size())) {
            fail(chain_ctx + ": rebuilt amplitude count " +
                 std::to_string(chain_amp_names) +
                 " != ChainInfo amplitude_names size " +
                 std::to_string(ci_info.amplitude_names.size()));
        }
    }

    if (block_cursor != plan.blocks.size()) {
        fail("ParameterPlan has " + std::to_string(plan.blocks.size()) +
             " blocks but the model rebuilt only " +
             std::to_string(block_cursor) + " (stale/foreign plan?)");
    }

    // ------------------------------------------------------------------
    // 3) Profile 与重建结果对账
    // ------------------------------------------------------------------
    {
        if (plan_profile.n_amplitudes <= 0)
            fail("ParameterPlan.profile.n_amplitudes must be > 0");
        int total_columns = 0;
        for (const auto& b : program->blocks_) total_columns += b.n_slcombs;
        const int n_blocks = static_cast<int>(program->blocks_.size());
        const int n_chains = static_cast<int>(chain_infos.size());
        const int n_sl_groups = static_cast<int>(info.nSLvectors().size());
        if (plan_profile.n_chains != n_chains)
            fail("ParameterPlan.profile.n_chains=" +
                 std::to_string(plan_profile.n_chains) + " != rebuilt " +
                 std::to_string(n_chains));
        if (plan_profile.n_blocks != n_blocks || plan_profile.n_waves != n_blocks)
            fail("ParameterPlan.profile.n_blocks/n_waves (" +
                 std::to_string(plan_profile.n_blocks) + "/" +
                 std::to_string(plan_profile.n_waves) + ") != rebuilt blocks " +
                 std::to_string(n_blocks));
        if (plan_profile.n_amplitudes != total_columns)
            fail("ParameterPlan.profile.n_amplitudes=" +
                 std::to_string(plan_profile.n_amplitudes) +
                 " != rebuilt block columns " + std::to_string(total_columns));
        if (plan_profile.n_amplitudes != static_cast<int>(info.amplitudeNames().size()))
            fail("ParameterPlan.profile.n_amplitudes=" +
                 std::to_string(plan_profile.n_amplitudes) +
                 " != DecayInfo amplitude name count " +
                 std::to_string(info.amplitudeNames().size()));
        if (plan_profile.n_sl_groups != n_sl_groups ||
            plan_profile.n_partial_waves != n_sl_groups)
            fail("ParameterPlan.profile.n_sl_groups/n_partial_waves (" +
                 std::to_string(plan_profile.n_sl_groups) + "/" +
                 std::to_string(plan_profile.n_partial_waves) + ") != nSLvectors " +
                 std::to_string(n_sl_groups));
        if (plan_profile.n_sl_groups != n_blocks)
            fail("ParameterPlan.profile.n_sl_groups=" +
                 std::to_string(plan_profile.n_sl_groups) +
                 " != rebuilt blocks " + std::to_string(n_blocks));
        if (plan_profile.slcombs_per_jp != expected_slcombs_flat)
            fail("ParameterPlan.profile.slcombs_per_jp " +
                 joinInts(plan_profile.slcombs_per_jp) + " != rebuilt " +
                 joinInts(expected_slcombs_flat));
        if (plan_profile.nsigma_per_jp != expected_nsigmas_flat)
            fail("ParameterPlan.profile.nsigma_per_jp " +
                 joinInts(plan_profile.nsigma_per_jp) + " != rebuilt " +
                 joinInts(expected_nsigmas_flat));
        int sum_sl = 0, sum_sigma = 0;
        for (int n : expected_slcombs_flat) sum_sl += n;
        for (int n : expected_nsigmas_flat) sum_sigma += n;
        if (plan_profile.n_sl_total != sum_sl)
            fail("ParameterPlan.profile.n_sl_total=" +
                 std::to_string(plan_profile.n_sl_total) + " != " +
                 std::to_string(sum_sl));
        if (plan_profile.n_sigma_total != sum_sigma)
            fail("ParameterPlan.profile.n_sigma_total=" +
                 std::to_string(plan_profile.n_sigma_total) + " != " +
                 std::to_string(sum_sigma));
    }

    // ------------------------------------------------------------------
    // 4) Theta 槽一致性校验（由 blocks/plan 重建期望槽，再与 plan.theta 比对）
    //    - 槽身份/顺序/name/init_value、var_equal ghost 与 conjugate broadcast 必须
    //      与 plan.theta 完全一致；
    //    - lower/upper 以 plan.theta 为权威（随后写入 var_range_override 交给
    //      AmpCalc::addBlock 建槽），不要求等于 config 默认值，便于 plan 级范围定制。
    // ------------------------------------------------------------------
    ThetaBindings expected_theta;
    {
        std::map<std::string, std::pair<int, int>> resonance_owners;
        for (int bi = 0; bi < static_cast<int>(program->blocks_.size()); ++bi) {
            const AmpProgramBlock& block = program->blocks_[static_cast<std::size_t>(bi)];
            for (int ri = 0; ri < static_cast<int>(block.plan.resonances.size()); ++ri) {
                const ResonanceBinding& rb = block.plan.resonances[static_cast<std::size_t>(ri)];
                if (rb.skip_slot) {
                    const std::string owner_name =
                        rb.conjugate_to.empty() ? rb.name : rb.conjugate_to;
                    auto oit = resonance_owners.find(owner_name);
                    if (oit != resonance_owners.end()) {
                        expected_theta.conjugate_broadcasts.push_back(
                            {bi, ri, oit->second.first, oit->second.second});
                    }
                    continue;
                }
                auto oit = resonance_owners.find(rb.name);
                if (oit != resonance_owners.end() && !rb.free_params.empty()) {
                    expected_theta.conjugate_broadcasts.push_back(
                        {bi, ri, oit->second.first, oit->second.second});
                    continue;
                }
                // 同名共振全局共享参数槽；即使没有 free_params 也登记为 owner
                // （与 AmpCalc::addBlock 行为一致）。
                resonance_owners[rb.name] = {bi, ri};

                const Resonance& res = block.resonances[static_cast<std::size_t>(ri)];
                const auto ordered = res.getOrderedParams();
                const auto& pnames = res.getOrderedParamNames();
                for (std::size_t si = 0; si < rb.free_params.size(); ++si) {
                    const int p_idx = rb.free_params[si];
                    const double val =
                        (p_idx >= 0 && p_idx < static_cast<int>(ordered.size()))
                            ? ordered[static_cast<std::size_t>(p_idx)]
                            : 0.0;
                    const std::string pname =
                        (p_idx >= 0 && p_idx < static_cast<int>(pnames.size()))
                            ? pnames[static_cast<std::size_t>(p_idx)]
                            : ("p" + std::to_string(p_idx));
                    ThetaSlot slot;
                    slot.name = rb.name + "_" + pname;
                    slot.block_index = bi;
                    slot.resonance_index = ri;
                    slot.param_index = p_idx;
                    slot.init_value = val;
                    slot.lower = 0.0;   // 边界以 plan.theta 为权威，此处只占位
                    slot.upper = 0.0;
                    expected_theta.slots.push_back(std::move(slot));
                }
            }
        }
        ctpwa::detail::applyVarEqualToBindings(expected_theta, var_equal_groups);
    }

    {
        if (plan.theta.slots.size() != expected_theta.slots.size()) {
            fail("ParameterPlan theta slot count=" +
                 std::to_string(plan.theta.slots.size()) + " != rebuilt from blocks " +
                 std::to_string(expected_theta.slots.size()));
        }
        for (std::size_t i = 0; i < plan.theta.slots.size(); ++i) {
            const ThetaSlot& got = plan.theta.slots[i];
            const ThetaSlot& exp = expected_theta.slots[i];
            if (got.name != exp.name || got.block_index != exp.block_index ||
                got.resonance_index != exp.resonance_index ||
                got.param_index != exp.param_index ||
                !closeDouble(got.init_value, exp.init_value)) {
                fail("ParameterPlan theta.slots[" + std::to_string(i) +
                     "] mismatch: plan={name='" + got.name + "', block=" +
                     std::to_string(got.block_index) + ", res=" +
                     std::to_string(got.resonance_index) + ", param=" +
                     std::to_string(got.param_index) + ", init=" +
                     std::to_string(got.init_value) + "} vs rebuilt={name='" +
                     exp.name + "', block=" + std::to_string(exp.block_index) +
                     ", res=" + std::to_string(exp.resonance_index) + ", param=" +
                     std::to_string(exp.param_index) + ", init=" +
                     std::to_string(exp.init_value) + "}");
            }
        }
        auto requireGhost = [&](const ThetaGhost& a, const ThetaGhost& b,
                                const std::string& what) {
            if (a.member_block != b.member_block ||
                a.member_resonance != b.member_resonance ||
                a.member_param != b.member_param || a.owner_slot != b.owner_slot) {
                fail("ParameterPlan " + what + " mismatch");
            }
        };
        if (plan.theta.var_equal_ghosts.size() !=
            expected_theta.var_equal_ghosts.size()) {
            fail("ParameterPlan var_equal_ghosts count=" +
                 std::to_string(plan.theta.var_equal_ghosts.size()) +
                 " != rebuilt " +
                 std::to_string(expected_theta.var_equal_ghosts.size()));
        }
        for (std::size_t i = 0; i < plan.theta.var_equal_ghosts.size(); ++i)
            requireGhost(plan.theta.var_equal_ghosts[i],
                         expected_theta.var_equal_ghosts[i],
                         "var_equal_ghosts[" + std::to_string(i) + "]");
        auto requireBroadcast = [&](const ThetaConjugateBroadcast& a,
                                    const ThetaConjugateBroadcast& b,
                                    const std::string& what) {
            if (a.member_block != b.member_block ||
                a.member_resonance != b.member_resonance ||
                a.owner_block != b.owner_block ||
                a.owner_resonance != b.owner_resonance) {
                fail("ParameterPlan " + what + " mismatch");
            }
        };
        if (plan.theta.conjugate_broadcasts.size() !=
            expected_theta.conjugate_broadcasts.size()) {
            fail("ParameterPlan conjugate_broadcasts count=" +
                 std::to_string(plan.theta.conjugate_broadcasts.size()) +
                 " != rebuilt " +
                 std::to_string(expected_theta.conjugate_broadcasts.size()));
        }
        for (std::size_t i = 0; i < plan.theta.conjugate_broadcasts.size(); ++i)
            requireBroadcast(plan.theta.conjugate_broadcasts[i],
                             expected_theta.conjugate_broadcasts[i],
                             "conjugate_broadcasts[" + std::to_string(i) + "]");
    }

    if (plan_profile.n_theta != plan.theta.nFree()) {
        fail("ParameterPlan.profile.n_theta=" +
             std::to_string(plan_profile.n_theta) + " != theta.nFree()=" +
             std::to_string(plan.theta.nFree()));
    }

    // ------------------------------------------------------------------
    // 5) var_range_override：plan.theta 全部 free 槽的 name → [lower, upper]
    //    （含未显式写 var_range 的槽；运行时逐 block 传给 AmpCalc::addBlock，
    //     使 AmpCalc slots 边界与 plan.theta 一致，含 var_equal 合并后的 owner 槽）
    // ------------------------------------------------------------------
    {
        std::map<std::string, std::pair<double, double>> overrides;
        for (const ThetaSlot& slot : plan.theta.slots) {
            auto ins = overrides.emplace(slot.name, std::make_pair(slot.lower, slot.upper));
            if (!ins.second) {
                fail("ParameterPlan theta has duplicate slot name '" + slot.name + "'");
            }
        }
        for (auto& block : program->blocks_) block.var_range_override = overrides;
    }

    // ------------------------------------------------------------------
    // 6) 落定 plan 副本 / var_equal / 返回不可变程序
    // ------------------------------------------------------------------
    program->plan_ = plan;
    program->var_equal_groups_ = var_equal_groups;
    {
        bool has_shared_constraint = false;
        for (const auto& c : info.configParser().getConstraints()) {
            if (c.type == "trans" || c.type == "var_equal") {
                has_shared_constraint = true;
                break;
            }
        }
        program->early_static_sl_release_ =
            (std::getenv("CTPWA_KEEP_SLAMP") == nullptr) && !has_shared_constraint;
    }
    return program;
}

}  // namespace ctpwa
