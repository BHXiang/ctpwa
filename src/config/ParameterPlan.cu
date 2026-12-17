// src/config/ParameterPlan.cu — ParameterPlan 的纯 host 派生算法
//
// 本文件只做参数映射派生，不展开物理链/共振组合：
//   * deriveVSpaceCouplingMap：FREEPARAMS CouplingMap → VSPACE CouplingMap（保留 trans）
//   * applyVarEqualToBindings：ThetaBindings 上的 var_equal 合并（与 AmpCalc 同算法）

#include <ParameterPlan.cuh>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace ctpwa {
namespace detail {

CouplingMap deriveVSpaceCouplingMap(const CouplingMap& freeparams,
                                    const std::vector<std::string>& amplitude_names)
{
    const CouplingMatrixResult& cm = freeparams.matrix;
    CouplingMap out;
    out.matrix = CouplingMatrixResult{};
    CouplingMatrixResult& id = out.matrix;

    id.n_amps = static_cast<int>(amplitude_names.size());
    id.n_step_free = 0;
    id.amp_step_params.resize(static_cast<size_t>(id.n_amps));
    // 旧 Initialize.cu 语义：先 resize 到 n_amps（值初始化为 0），split 分支只填
    // active 振幅；非 split 分支整体复制 cm.amp_chain。
    id.amp_chain.assign(static_cast<size_t>(id.n_amps), 0);
    id.amp_chain_ratio = cm.amp_chain_ratio;

    // 判断是否需要"拆分"：chain 含多个 owner 振幅（同一共振态有多个 SL 组合）。
    // 不能用 ratio != 1 判定——trans 约束值本身可为 1.0。
    std::map<int, std::vector<int>> chain_owners;
    for (int ai = 0; ai < static_cast<int>(cm.amp_chain.size()); ++ai) {
        if (cm.amp_chain[ai] < 0) continue;
        chain_owners[cm.amp_chain[ai]].push_back(ai);
    }
    bool needs_split = false;
    for (const auto& [ci, owners] : chain_owners) {
        (void)ci;
        if (owners.size() > 1) {
            needs_split = true;
            break;
        }
    }

    std::map<int, std::string> free_idx_to_name;
    if (!needs_split) {
        id.amp_chain = cm.amp_chain;
        id.chain_names = cm.chain_names;
        id.n_chain_free = cm.n_chain_free;
        id.n_free = id.n_chain_free;
    } else {
        // 恢复原始 chain 归属与链内排序（amp_map 按 chain_key 分组、amp_idx 升序）。
        std::map<std::string, std::vector<int>> orig_chain_amps;
        for (const auto& am : cm.amp_map) {
            orig_chain_amps[am.chain_key].push_back(am.amp_idx);
        }
        for (auto& [ck, amps] : orig_chain_amps) {
            (void)ck;
            std::sort(amps.begin(), amps.end());
        }

        // 折叠判定：映射到同一 active chain 的多条原链共享参数。组内第一条原链
        // （按字符串序，即展开顺序）的振幅分配独立参数，其余按位置对齐到组代表。
        std::map<int, std::map<std::string, std::vector<int>>> groups;  // ac → ck → amps
        for (const auto& [ck, amps] : orig_chain_amps) {
            if (amps.empty() || cm.amp_chain[amps[0]] < 0) continue;
            groups[cm.amp_chain[amps[0]]][ck] = amps;
        }
        std::map<int, std::vector<int>> ac_free_indices;
        int next_free = 0;
        for (const auto& [ac, ck_amps] : groups) {
            for (const auto& [ck, amps] : ck_amps) {
                bool is_owner = (ck == ck_amps.begin()->first);
                const std::vector<int>& owner_amps = ck_amps.begin()->second;
                if (is_owner) {
                    for (int ai : amps) {
                        id.amp_chain[ai] = next_free;
                        ac_free_indices[ac].push_back(next_free);
                        next_free++;
                    }
                } else {
                    const auto& free_indices = ac_free_indices[ac];
                    for (size_t pos = 0;
                         pos < amps.size() && pos < free_indices.size() &&
                         pos < owner_amps.size(); ++pos) {
                        id.amp_chain[amps[pos]] = free_indices[pos];
                    }
                }
            }
        }
        id.n_chain_free = next_free;
        id.n_free = next_free;
    }

    // 参数名与旧 analysis::getParamNames() 的 VSPACE 分支保持一致：
    //   只取 amp_chain_ratio == 1 的振幅作为 free 参数名（ratio != 1 的折叠链
    //   不应把自己的振幅名写成参数名）；同名 free index 后写覆盖。
    // 若某 free index 没有 ratio==1 的振幅（异常/残缺配置），回退到全部振幅的
    // 最后写入者，保证名字向量长度仍等于 n_free（参数名与参数数一致）。
    std::map<int, std::string> fallback_idx_to_name;
    for (int ai = 0; ai < static_cast<int>(id.amp_chain.size()) &&
                     ai < static_cast<int>(amplitude_names.size()); ++ai) {
        int f = id.amp_chain[ai];
        if (f < 0) continue;
        fallback_idx_to_name[f] = amplitude_names[ai];
        const bool unit_ratio =
            ai < static_cast<int>(id.amp_chain_ratio.size()) &&
            std::abs(id.amp_chain_ratio[ai] - 1.0) < 1e-10;
        if (unit_ratio) free_idx_to_name[f] = amplitude_names[ai];
    }
    out.param_names.clear();
    out.param_names.reserve(static_cast<size_t>(id.n_chain_free));
    for (int idx = 0; idx < id.n_chain_free; ++idx) {
        auto it = free_idx_to_name.find(idx);
        if (it != free_idx_to_name.end()) {
            out.param_names.push_back(it->second);
        } else {
            auto fit = fallback_idx_to_name.find(idx);
            out.param_names.push_back(fit != fallback_idx_to_name.end()
                                          ? fit->second : std::string());
        }
    }
    return out;
}

void applyVarEqualToBindings(ThetaBindings& bindings,
                             const std::vector<std::vector<std::string>>& var_equal_groups)
{
    if (var_equal_groups.empty() || bindings.slots.empty()) return;

    std::map<std::string, int> name_to_slot;
    for (int s = 0; s < static_cast<int>(bindings.slots.size()); ++s)
        name_to_slot[bindings.slots[s].name] = s;

    std::set<int> to_remove;
    struct PendingGhost {
        ThetaGhost ghost;
        int owner_pre = -1;
    };
    std::vector<PendingGhost> pending;

    for (const auto& group : var_equal_groups) {
        if (group.size() < 2) continue;
        int owner_slot = -1;
        for (const auto& nm : group) {
            auto it = name_to_slot.find(nm);
            if (it != name_to_slot.end()) {
                owner_slot = it->second;
                break;
            }
        }
        if (owner_slot < 0) continue;  // 无可用槽：与运行时一样跳过（不视为致命）
        if (to_remove.count(owner_slot)) continue;
        for (const auto& nm : group) {
            auto it = name_to_slot.find(nm);
            if (it == name_to_slot.end() || it->second == owner_slot) continue;
            int ms = it->second;
            const ThetaSlot& s = bindings.slots[ms];
            pending.push_back(
                {ThetaGhost{s.block_index, s.resonance_index, s.param_index, -1},
                 owner_slot});
            to_remove.insert(ms);
        }
    }
    if (to_remove.empty()) return;

    // 降序移除，避免下标漂移。
    for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it)
        bindings.slots.erase(bindings.slots.begin() + *it);

    for (auto& p : pending) {
        int owner_after = p.owner_pre;
        for (int m : to_remove)
            if (m < owner_after) --owner_after;
        p.ghost.owner_slot = owner_after;
        bindings.var_equal_ghosts.push_back(p.ghost);
    }
}

}  // namespace detail
}  // namespace ctpwa
