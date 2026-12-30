// include/config/ThetaLayout.h — 每 block 的 θ 导数本地布局（纯 host）
//
// 一个 block 的振幅可能依赖多个共振态；每个共振态的自由参数可能来自：
//   * 本 block 自己的 θ 槽（slots）；
//   * var_equal ghost（本 block 某个共振态的参数等于别的槽）；
//   * conjugate/trans 广播（该共振态的参数槽在 owner block，本 block 只是成员）。
//
// 本地 d_dF 布局必须把这些来源合成一个"自己的槽 ∪ 广播槽"的并集：每个共振态
// 占一段连续的本地下标 [res_dF_offset, +res_dF_count)，free_global_idx /
// free_param_idx 与这段布局逐项对应。只按 owner 的整块槽表覆盖（旧实现）会让
// "既有自己的自由参数、又是某个广播成员"的 block 丢掉自己的槽，并把广播成员的
// 导数写进 owner 的槽位——NLL 值不受影响，但 θ 梯度 / Hessian / 参数误差归属错误。
#pragma once

#include <utility>
#include <vector>

namespace ctpwa {

struct ThetaLayoutSlot {
    int block_index = -1;
    int resonance_index = -1;
    int param_index = -1;
};

struct ThetaLayoutGhost {
    int member_block = -1;
    int member_resonance = -1;
    int member_param = -1;
    int owner_slot = -1;
};

struct ThetaLayoutBroadcast {
    int member_block = -1;
    int member_resonance = -1;
    int owner_block = -1;
    int owner_resonance = -1;
};

// 一个 block 的本地自由参数布局（下标 j = 本地导数条目）。
struct BlockThetaLayout {
    int n_free = 0;          // = free_global_idx.size()（d_dF 的本地自由度）
    int n_update = 0;        // = 本 block 自己的槽 + var_equal ghost（更新 map 长度）
    std::vector<int> free_global_idx;  // j → 全局 θ 槽下标
    std::vector<int> free_param_idx;   // j → 该共振态 params[] 下标
    std::vector<int> res_dF_offset;    // 每共振态本地自由位置起始
    std::vector<int> res_dF_count;     // 每共振态本地自由位置数
};

// 由参数计划（slots/ghosts/broadcasts）派生每个 block 的并集布局。
// 顺序：先本块自己的共振态（按共振态下标；每态内先自己的槽（全局槽顺序）再
// ghost（ghost 列表顺序）），再广播成员的共振态（按共振态下标；镜像 owner 在
// 同一共振态上的整段条目 = owner 槽 + owner ghost）。这样自身 θ 槽保持在
// free_global_idx 前缀（与既有 amplitudeDerivatives 契约一致）。重复
// (member_block, member_resonance) 广播时后者覆盖前者，与
// AmpCalc::conjugate_broadcast_（std::map 赋值）一致。
inline std::vector<BlockThetaLayout> buildBlockThetaLayouts(
    int n_blocks,
    const std::vector<int>& block_n_res,
    const std::vector<ThetaLayoutSlot>& slots,
    const std::vector<ThetaLayoutGhost>& ghosts,
    const std::vector<ThetaLayoutBroadcast>& broadcasts)
{
    struct Entry {
        int global_slot;
        int param;
    };
    std::vector<BlockThetaLayout> out;
    if (n_blocks <= 0) return out;
    out.resize(static_cast<std::size_t>(n_blocks));

    // own[bi][ri]：自有槽 + ghost（按共振态分组的条目）；广播时取 owner 的这段。
    std::vector<std::vector<std::vector<Entry>>> own(
        static_cast<std::size_t>(n_blocks));
    for (int bi = 0; bi < n_blocks; ++bi) {
        const int ri = (bi < static_cast<int>(block_n_res.size()))
                           ? block_n_res[static_cast<std::size_t>(bi)] : 0;
        const int R = ri > 0 ? ri : 0;
        own[static_cast<std::size_t>(bi)].resize(static_cast<std::size_t>(R));
        out[static_cast<std::size_t>(bi)].res_dF_offset.assign(
            static_cast<std::size_t>(R), 0);
        out[static_cast<std::size_t>(bi)].res_dF_count.assign(
            static_cast<std::size_t>(R), 0);
    }
    std::vector<int> own_count(static_cast<std::size_t>(n_blocks), 0);
    for (std::size_t s = 0; s < slots.size(); ++s) {
        const ThetaLayoutSlot& sl = slots[s];
        if (sl.block_index < 0 || sl.block_index >= n_blocks) continue;
        const int R = static_cast<int>(own[static_cast<std::size_t>(sl.block_index)].size());
        if (sl.resonance_index < 0 || sl.resonance_index >= R) continue;
        own[static_cast<std::size_t>(sl.block_index)]
           [static_cast<std::size_t>(sl.resonance_index)]
               .push_back({static_cast<int>(s), sl.param_index});
        own_count[static_cast<std::size_t>(sl.block_index)]++;
    }
    std::vector<int> ghost_count(static_cast<std::size_t>(n_blocks), 0);
    for (const ThetaLayoutGhost& g : ghosts) {
        if (g.member_block < 0 || g.member_block >= n_blocks) continue;
        const int R = static_cast<int>(own[static_cast<std::size_t>(g.member_block)].size());
        if (g.member_resonance < 0 || g.member_resonance >= R) continue;
        own[static_cast<std::size_t>(g.member_block)]
           [static_cast<std::size_t>(g.member_resonance)]
               .push_back({g.owner_slot, g.member_param});
        ghost_count[static_cast<std::size_t>(g.member_block)]++;
    }
    std::vector<std::pair<int, int>> bcast_key;
    std::vector<std::pair<int, int>> bcast_owner;
    for (const ThetaLayoutBroadcast& c : broadcasts) {
        if (c.member_block < 0 || c.member_block >= n_blocks) continue;
        if (c.owner_block < 0 || c.owner_block >= n_blocks) continue;
        bool replaced = false;
        for (std::size_t k = 0; k < bcast_key.size(); ++k) {
            if (bcast_key[k].first == c.member_block &&
                bcast_key[k].second == c.member_resonance) {
                bcast_owner[k] = {c.owner_block, c.owner_resonance};
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            bcast_key.push_back({c.member_block, c.member_resonance});
            bcast_owner.push_back({c.owner_block, c.owner_resonance});
        }
    }
    auto broadcast_of = [&](int bi, int r, int* ob, int* orr) -> bool {
        for (std::size_t k = 0; k < bcast_key.size(); ++k) {
            if (bcast_key[k].first == bi && bcast_key[k].second == r) {
                *ob = bcast_owner[k].first;
                *orr = bcast_owner[k].second;
                return true;
            }
        }
        return false;
    };

    static const std::vector<Entry> kEmpty;
    for (int bi = 0; bi < n_blocks; ++bi) {
        BlockThetaLayout& L = out[static_cast<std::size_t>(bi)];
        const int R = static_cast<int>(own[static_cast<std::size_t>(bi)].size());
        int cur = 0;
        // pass 0: 本块自己的共振态（非广播）；pass 1: 广播成员。自身 θ 槽因此
        // 落在 free_global_idx 前缀。
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = 0; r < R; ++r) {
                int ob = -1, orr = -1;
                const bool is_bc = broadcast_of(bi, r, &ob, &orr);
                if ((pass == 0 && is_bc) || (pass == 1 && !is_bc)) continue;
                L.res_dF_offset[static_cast<std::size_t>(r)] = cur;
                const std::vector<Entry>* src =
                    &own[static_cast<std::size_t>(bi)][static_cast<std::size_t>(r)];
                if (is_bc) {
                    if (ob >= 0 && ob < n_blocks) {
                        const int Ro =
                            static_cast<int>(own[static_cast<std::size_t>(ob)].size());
                        if (orr >= 0 && orr < Ro)
                            src = &own[static_cast<std::size_t>(ob)]
                                      [static_cast<std::size_t>(orr)];
                        else
                            src = &kEmpty;
                    } else {
                        src = &kEmpty;
                    }
                }
                for (const Entry& e : *src) {
                    L.free_global_idx.push_back(e.global_slot);
                    L.free_param_idx.push_back(e.param);
                }
                L.res_dF_count[static_cast<std::size_t>(r)] =
                    static_cast<int>(src->size());
                cur += static_cast<int>(src->size());
            }
        }
        L.n_free = cur;
        L.n_update = own_count[static_cast<std::size_t>(bi)] +
                     ghost_count[static_cast<std::size_t>(bi)];
    }
    return out;
}

}  // namespace ctpwa
