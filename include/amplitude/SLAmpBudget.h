// SLAmpBudget.h — pure-host memory budget for the single FastSLAmp path.
//
// FastSLAmp is the only SL-amplitude implementation after the refactor.  Its
// transient peak is:
//   * per-batch scratch: n_events * (3 * maxAmp + transT) complex elements;
//   * per-call tables: dims/desc/cgOff/sphOff ints + CG/sph doubles +
//     the fixed Wigner-D term table.
// This header is shared by ExecutionPlan (budget ledger) and AmpGen.cu
// (computeSLAmpsImpl), so the planned and actual numbers cannot drift.
#pragma once

#include <runtime/AmpProgram.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

namespace ctpwa {

constexpr int kFastSLAmpMaxD = 8;
constexpr int kFastSLAmpMaxTerms = 8;
constexpr int kFastSLAmpMaxL = 8;
constexpr int kFastSLAmpMaxTotalDim = 32;  // dim > 32 needs >16 Wigner-D terms
constexpr int kFastSLAmpNodeDescInts = 8;
constexpr std::size_t kFastSLAmpTermBytes = 16;  // double coeff + int a + int b

struct FastSLAmpBudget {
    std::size_t scratch_per_sl = 0;  // complex elements per (event, node chain)
    std::size_t table_bytes = 0;     // per-call device tables
    int maxAmp = 0;
    int transT = 0;
};

inline FastSLAmpBudget fast_slamp_budget_from_arrays(
    const std::vector<int>& dj, const std::vector<int>& dj1,
    const std::vector<int>& dj2,
    const std::vector<std::string>& mother,
    const std::vector<std::string>& daug1,
    const std::vector<std::string>& daug2,
    const std::vector<int>& sl_L)
{
    FastSLAmpBudget out;
    const int n_nodes = static_cast<int>(dj.size());
    if (n_nodes <= 0 || sl_L.empty() ||
        static_cast<int>(dj1.size()) != n_nodes ||
        static_cast<int>(dj2.size()) != n_nodes ||
        static_cast<int>(mother.size()) != n_nodes ||
        static_cast<int>(daug1.size()) != n_nodes ||
        static_cast<int>(daug2.size()) != n_nodes) {
        return out;
    }
    const int n_sl = static_cast<int>(sl_L.size() / static_cast<std::size_t>(n_nodes));
    const int n_sl_nodes = static_cast<int>(sl_L.size());
    if (n_sl <= 0 || n_sl * n_nodes != n_sl_nodes) return out;

    std::vector<int> ampSize(n_nodes, 0);
    std::vector<std::string> labels;
    std::vector<std::size_t> shapes;
    int maxAmp = 1;
    int T = 1;
    for (int ni = 0; ni < n_nodes; ++ni) {
        const int D = dj[ni] > 0 ? dj[ni] : 1;
        const int D1 = dj1[ni] > 0 ? dj1[ni] : 1;
        const int D2 = dj2[ni] > 0 ? dj2[ni] : 1;
        if (D > kFastSLAmpMaxTotalDim || D1 > kFastSLAmpMaxTotalDim ||
            D2 > kFastSLAmpMaxTotalDim)
            return FastSLAmpBudget{};
        ampSize[ni] = D * D1 * D2;
        int outSize = 0;
        if (ni == 0) {
            outSize = ampSize[ni];
            labels = {mother[0], daug1[0], daug2[0]};
            shapes = {static_cast<std::size_t>(D), static_cast<std::size_t>(D1),
                      static_cast<std::size_t>(D2)};
        } else {
            int ci = -1;
            for (int j = 0; j < static_cast<int>(labels.size()); ++j) {
                if (labels[j] == mother[ni]) {
                    ci = j;
                    break;
                }
            }
            if (ci < 0) return FastSLAmpBudget{};
            std::size_t rem = 1;
            for (int j = 0; j < static_cast<int>(shapes.size()); ++j)
                if (j != ci) rem *= shapes[j];
            outSize = static_cast<int>(rem * static_cast<std::size_t>(D1) *
                                       static_cast<std::size_t>(D2));
            labels.erase(labels.begin() + ci);
            shapes.erase(shapes.begin() + ci);
            labels.push_back(daug1[ni]);
            shapes.push_back(static_cast<std::size_t>(D1));
            labels.push_back(daug2[ni]);
            shapes.push_back(static_cast<std::size_t>(D2));
        }
        if (ampSize[ni] > maxAmp) maxAmp = ampSize[ni];
        if (outSize > maxAmp) maxAmp = outSize;
        const int md = D1 > D2 ? D1 : D2;
        const int t = D1 * D1 + D2 * D2 + 2 * md * md;
        if (t > T) T = t;
    }

    std::size_t sphStride = 0;
    std::size_t amp_sum = 0;
    for (int ni = 0; ni < n_nodes; ++ni) amp_sum += static_cast<std::size_t>(ampSize[ni]);
    const std::size_t cgStride = static_cast<std::size_t>(n_sl) * amp_sum;
    for (int i = 0; i < n_sl_nodes; ++i) {
        sphStride += static_cast<std::size_t>(2 * sl_L[static_cast<std::size_t>(i)] + 1);
    }

    const std::size_t n_cg_off = static_cast<std::size_t>(n_sl_nodes);
    const std::size_t int_elems =
        3u * static_cast<std::size_t>(n_nodes) +
        static_cast<std::size_t>(kFastSLAmpNodeDescInts) * static_cast<std::size_t>(n_nodes) +
        2u * n_cg_off;
    const std::size_t double_elems = 2u * cgStride + sphStride;
    const std::size_t ttab_elems =
        static_cast<std::size_t>(kFastSLAmpMaxD + 1) *
        static_cast<std::size_t>(kFastSLAmpMaxD) *
        static_cast<std::size_t>(kFastSLAmpMaxD) *
        static_cast<std::size_t>(kFastSLAmpMaxTerms);

    out.scratch_per_sl = static_cast<std::size_t>(3 * maxAmp + T);
    out.table_bytes = int_elems * sizeof(int) + double_elems * sizeof(double) +
                      ttab_elems * kFastSLAmpTermBytes;
    out.maxAmp = maxAmp;
    out.transT = T;
    return out;
}

inline FastSLAmpBudget fast_slamp_budget_for_chain(const AmpProgramChain& chain)
{
    std::vector<int> dj, dj1, dj2, sl_L;
    std::vector<std::string> mother, daug1, daug2;
    dj.reserve(chain.nodes.size());
    dj1.reserve(chain.nodes.size());
    dj2.reserve(chain.nodes.size());
    mother.reserve(chain.nodes.size());
    daug1.reserve(chain.nodes.size());
    daug2.reserve(chain.nodes.size());
    for (const auto& node : chain.nodes) {
        const auto& jv = node.amp.getJValues();
        dj.push_back(std::get<0>(jv));
        dj1.push_back(std::get<1>(jv));
        dj2.push_back(std::get<2>(jv));
        mother.push_back(node.mother);
        daug1.push_back(node.daug1);
        daug2.push_back(node.daug2);
    }
    for (const auto& combo : chain.sl_combinations)
        for (const auto& sl : combo) sl_L.push_back(sl.L);
    return fast_slamp_budget_from_arrays(dj, dj1, dj2, mother, daug1, daug2, sl_L);
}

}  // namespace ctpwa
