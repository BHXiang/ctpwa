// src/config/ModelHost.cu — 静态模型 host 侧单份推导实现（纯 host）
//
// 逻辑逐字来自旧 Info.cu buildModelChains 与旧 AmpProgram.cu 的
// buildChainNodes/collectIdenticalGroups/computeChainNSigma；两份重复实现已合并，
// 保证 SL 顺序/计数、Amp2BD 参数与全同粒子 nSigma 完全一致。
// INV-01：生产路径只由 Info.cu 在构造期调用（结果存入 ChainInfo）；AmpProgram
// 已改为消费 ChainInfo，不再调用本模块；buildChainNodes 仅测试/诊断对照使用。
#include <ModelHost.h>
#include <PermTopology.h>

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ctpwa {

std::vector<ChainStepModel> buildChainSteps(
    const std::vector<Particle>& particles,
    const DecayChainConfig& chain,
    const std::vector<Particle>& jp_comb,
    int global_max_l)
{
    std::vector<ChainStepModel> steps;
    steps.reserve(chain.decay_steps.size());
    for (const auto& step : chain.decay_steps) {
        if (step.daughters.size() != 2) {
            throw std::invalid_argument(
                "chain '" + chain.name + "' step '" + step.mother +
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
        for (const auto& res_jp : jp_comb) {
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
        steps.push_back(ChainStepModel{
            DecayNodeHost{amp2bd, step.mother, step.daughters[0], step.daughters[1]},
            spins, parities, identical_d, is_boson,
            step.p_break, step.has_bf, step.bf_d});
    }
    return steps;
}

std::vector<DecayNodeHost> buildChainNodes(
    const std::vector<Particle>& particles,
    const DecayChainConfig& chain,
    const std::vector<Particle>& jp_comb,
    int global_max_l)
{
    std::vector<ChainStepModel> steps =
        buildChainSteps(particles, chain, jp_comb, global_max_l);
    std::vector<DecayNodeHost> nodes;
    nodes.reserve(steps.size());
    for (auto& step : steps) nodes.push_back(std::move(step.node));
    return nodes;
}

std::vector<std::pair<std::vector<std::string>, bool>> collectIdenticalGroups(
    const std::vector<Particle>& particles,
    const DecayChainConfig& chain)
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

}  // namespace ctpwa
