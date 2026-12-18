// test_model_host_only.cpp — M1 底座修复：纯 host 静态模型/参数计划单测
//
// 判据：本可执行文件不链接 torch / CUDA / Backend，只链接纯 host 源
// （Config / CouplingMatrix / ModelHost / DecayDesc / ParameterPlan / Info /
// Resonance / CustomExpr / ResModel / PermTopology / Polarization / AmpProgram）
// 与 yaml-cpp。
// 覆盖：
//   * host-only slCombinations 的笛卡尔积顺序与 Amp2BD 分波顺序；
//   * ModelHost helper（buildChainSteps/buildChainNodes、全同组与 nSigma）与
//     ChainInfo 保存的已展开结果逐项一致（INV-01：Info 是唯一展开点）；
//   * DecayInfo 在 simple / with_trans / custom / constraints_fix / example 等
//     配置上的 isValid / chain / amplitude / exactchains / parameterPlan /
//     slcombs / profile 字段（与 tests/baselines/static_model_baseline.json
//     及旧实现一致）；
//   * ChainInfo 的 nodes_per_jp / sl_combinations_per_jp / resonance_combos_per_jp /
//     identical_groups / nsigma_per_jp 与 ModelHost/旧笛卡尔积独立推导逐项一致；
//   * AmpProgram（纯 host 不可变蓝图）在代表性配置 × FREEPARAMS/VSPACE 下
//     由 Info/ParameterPlan 成功构建，chain×JP nodes/nSL/全同组/共振组合顺序
//     逐项等于 ChainInfo 已展开结果与 ParameterPlan（验证 AmpProgram 只消费、
//     不重新展开）；
//   * CouplingMatrixResult::print 与 DecayInfo::print 系列输出可运行且格式不变；
//   * 全部 34 个 golden 配置的通用不变量（FREEPARAMS/VSPACE）。
//
// 运行：tests/cpu_backend/build_and_run.sh（会传入 repo root 作为 argv[1]）。

#include <Config.cuh>
#include <CouplingMatrix.h>
#include <DecayDesc.h>
#include <Info.cuh>
#include <ModelHost.h>
#include <PermTopology.h>
#include <Polarization.h>
#include <runtime/AmpProgram.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

static int g_checks = 0;
static int g_fail = 0;

static std::string joinStrs(const std::vector<std::string>& v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += v[i];
    }
    s += "]";
    return s;
}

static std::string joinInts(const std::vector<int>& v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

static std::string joinDoubles(const std::vector<double>& v)
{
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) s += ", ";
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", v[i]);
        s += buf;
    }
    s += "]";
    return s;
}

static void failAt(const char* file, int line, const std::string& label,
                   const char* what, const std::string& detail = "")
{
    ++g_fail;
    std::printf("  FAIL %s:%d  %s%s  %s\n", file, line,
                label.empty() ? "" : ("[" + label + "] ").c_str(), what,
                detail.empty() ? "" : ("  " + detail).c_str());
}

static void checkStr(const char* file, int line, const std::string& label,
                     const char* what, const std::string& got,
                     const std::string& want)
{
    ++g_checks;
    if (got == want) return;
    failAt(file, line, label, what,
           "got=" + got + " want=" + want);
}

static void checkInt(const char* file, int line, const std::string& label,
                     const char* what, long long got, long long want)
{
    ++g_checks;
    if (got == want) return;
    failAt(file, line, label, what,
           "got=" + std::to_string(got) + " want=" + std::to_string(want));
}

static void checkBool(const char* file, int line, const std::string& label,
                      const char* what, bool got, bool want)
{
    ++g_checks;
    if (got == want) return;
    failAt(file, line, label, what,
           std::string("got=") + (got ? "true" : "false") +
               " want=" + (want ? "true" : "false"));
}

static void checkDouble(const char* file, int line, const std::string& label,
                        const char* what, double got, double want)
{
    ++g_checks;
    const double scale = std::max({1.0, std::abs(got), std::abs(want)});
    if (std::abs(got - want) <= 1e-12 * scale) return;
    failAt(file, line, label, what,
           "got=" + std::to_string(got) + " want=" + std::to_string(want));
}

static void checkIntVec(const char* file, int line, const std::string& label,
                        const char* what, const std::vector<int>& got,
                        const std::vector<int>& want)
{
    ++g_checks;
    if (got == want) return;
    failAt(file, line, label, what,
           "got=" + joinInts(got) + " want=" + joinInts(want));
}

static void checkDoubleVec(const char* file, int line, const std::string& label,
                           const char* what, const std::vector<double>& got,
                           const std::vector<double>& want)
{
    ++g_checks;
    bool ok = got.size() == want.size();
    for (std::size_t i = 0; ok && i < got.size(); ++i) {
        const double scale = std::max({1.0, std::abs(got[i]), std::abs(want[i])});
        ok = std::abs(got[i] - want[i]) <= 1e-12 * scale;
    }
    if (ok) return;
    failAt(file, line, label, what,
           "got=" + joinDoubles(got) + " want=" + joinDoubles(want));
}

static void checkStrVec(const char* file, int line, const std::string& label,
                        const char* what, const std::vector<std::string>& got,
                        const std::vector<std::string>& want)
{
    ++g_checks;
    if (got == want) return;
    failAt(file, line, label, what,
           "got=" + joinStrs(got) + " want=" + joinStrs(want));
}

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) failAt(__FILE__, __LINE__, "", #cond);                  \
    } while (0)
#define CHECK_L(cond, label)                                                 \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) failAt(__FILE__, __LINE__, (label), #cond);             \
    } while (0)
#define CHECK_INT(got, want)                                                 \
    checkInt(__FILE__, __LINE__, "", #got, (got), (want))
#define CHECK_INT_L(got, want, label)                                        \
    checkInt(__FILE__, __LINE__, (label), #got, (got), (want))
#define CHECK_BOOL(got, want)                                                \
    checkBool(__FILE__, __LINE__, "", #got, (got), (want))
#define CHECK_DBL(got, want)                                                 \
    checkDouble(__FILE__, __LINE__, "", #got, (got), (want))
#define CHECK_STR(got, want)                                                 \
    checkStr(__FILE__, __LINE__, "", #got, (got), (want))
#define CHECK_STRLIST(got, want)                                             \
    checkStrVec(__FILE__, __LINE__, "", #got, (got), (want))
#define CHECK_STRLIST_L(got, want, label)                                    \
    checkStrVec(__FILE__, __LINE__, (label), #got, (got), (want))
#define CHECK_INTLIST(got, want)                                             \
    checkIntVec(__FILE__, __LINE__, "", #got, (got), (want))
#define CHECK_INTLIST_L(got, want, label)                                    \
    checkIntVec(__FILE__, __LINE__, (label), #got, (got), (want))
#define CHECK_DBLLIST(got, want)                                             \
    checkDoubleVec(__FILE__, __LINE__, "", #got, (got), (want))

// 捕获 C printf（Info.cu 的 print 系列走 printf）输出，用于校验默认打印兼容性。
static std::string captureStdout(const std::function<void()>& fn)
{
    std::fflush(stdout);
    std::cout.flush();
    int saved = ::dup(STDOUT_FILENO);
    FILE* tmp = std::tmpfile();
    if (saved < 0 || tmp == nullptr) {
        if (tmp) std::fclose(tmp);
        if (saved >= 0) ::close(saved);
        return {};
    }
    if (::dup2(::fileno(tmp), STDOUT_FILENO) < 0) {
        std::fclose(tmp);
        ::close(saved);
        return {};
    }
    std::string out;
    try {
        fn();
        std::cout.flush();
        std::fflush(stdout);
        (void)::dup2(saved, STDOUT_FILENO);
        ::close(saved);
        std::rewind(tmp);
        char buf[4096];
        std::size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), tmp)) > 0)
            out.append(buf, n);
        std::fclose(tmp);
    } catch (...) {
        (void)::dup2(saved, STDOUT_FILENO);
        ::close(saved);
        std::fclose(tmp);
        throw;
    }
    return out;
}

static std::string g_root;

static std::string configPath(const std::string& name)
{
    return g_root + "/tests/configs/" + name + ".yml";
}

static std::vector<std::string> pairsOf(const std::vector<SL>& sls)
{
    std::vector<std::string> out;
    for (const auto& sl : sls)
        out.push_back(std::to_string(sl.S) + "," + std::to_string(sl.L));
    return out;
}

static std::string pairsOfComb(const std::vector<SL>& comb)
{
    std::string s;
    for (std::size_t i = 0; i < comb.size(); ++i) {
        if (i) s += "|";
        s += std::to_string(comb[i].S) + "," + std::to_string(comb[i].L);
    }
    return s;
}

// 测试侧独立 oracle：按旧 Info/AmpProgram 的笛卡尔积顺序展开某 chain×JP 的
// 共振组合（{tag, name}），用于校验 ChainInfo::resonance_combos_per_jp 的内容。
static std::vector<std::vector<std::pair<std::string, std::string>>>
expandResonanceRefs(const ChainInfo& ci, std::size_t jp)
{
    std::vector<std::vector<std::pair<std::string, std::string>>> combos = {{}};
    for (const auto& p : ci.intermediate_combs[jp]) {
        const auto key = std::make_pair(p.name, std::vector<int>{p.spin, p.parity});
        std::vector<std::pair<std::string, std::string>> rlist;
        auto it = ci.intermediate_resonance_map.find(key);
        if (it != ci.intermediate_resonance_map.end())
            for (const auto& r : it->second)
                rlist.push_back({r.getTag(), r.getName()});
        std::vector<std::vector<std::pair<std::string, std::string>>> next;
        for (const auto& rc : combos)
            for (const auto& r : rlist) {
                auto nc = rc;
                nc.push_back(r);
                next.push_back(std::move(nc));
            }
        combos = std::move(next);
    }
    return combos;
}

// INV-01 核心：ChainInfo 保存的已展开 host 结果必须与独立推导逐项一致
// （nodes/SL 表/共振组合/全同组/nSigma 均来自 Info 构造期唯一一次展开）。
static void checkChainInfoExpanded(const DecayInfo& info, const std::string& label)
{
    const auto& decay_chains = info.configParser().getDecayChains();
    const auto& chain_infos = info.chainInfos();
    CHECK_L(decay_chains.size() == chain_infos.size(), label);
    for (std::size_t ci = 0; ci < chain_infos.size() && ci < decay_chains.size(); ++ci) {
        const ChainInfo& c_info = chain_infos[ci];
        const DecayChainConfig& chain_cfg = decay_chains[ci];
        const std::size_t n_jp = c_info.intermediate_combs.size();
        CHECK_INT_L(static_cast<int>(c_info.nodes_per_jp.size()),
                    static_cast<int>(n_jp), label);
        CHECK_INT_L(static_cast<int>(c_info.sl_combinations_per_jp.size()),
                    static_cast<int>(n_jp), label);
        CHECK_INT_L(static_cast<int>(c_info.resonance_combos_per_jp.size()),
                    static_cast<int>(n_jp), label);
        CHECK_INT_L(static_cast<int>(c_info.slcombs_per_jp.size()),
                    static_cast<int>(n_jp), label);
        CHECK_INT_L(static_cast<int>(c_info.nsigma_per_jp.size()),
                    static_cast<int>(n_jp), label);

        // identical_groups / nSigma：Info 保存值 == 独立 ModelHost 推导
        const auto want_ident =
            ctpwa::collectIdenticalGroups(info.particles(), chain_cfg);
        const int want_nsigma =
            ctpwa::computeChainNSigma(chain_cfg, want_ident);
        CHECK_INT_L(static_cast<int>(c_info.identical_groups.size()),
                    static_cast<int>(want_ident.size()), label);
        for (std::size_t gi = 0; gi < c_info.identical_groups.size() &&
                                  gi < want_ident.size(); ++gi) {
            CHECK_L(c_info.identical_groups[gi].first == want_ident[gi].first,
                    label);
            CHECK_L(c_info.identical_groups[gi].second == want_ident[gi].second,
                    label);
        }

        for (std::size_t jp = 0; jp < n_jp; ++jp) {
            const std::string jp_label = label + " ci" + std::to_string(ci) +
                                         "/jp" + std::to_string(jp);
            CHECK_INT_L(c_info.nsigma_per_jp[jp], want_nsigma, jp_label);

            // nodes_per_jp：== ModelHost::buildChainNodes 独立重建结果
            const auto want_nodes = ctpwa::buildChainNodes(
                info.particles(), chain_cfg, c_info.intermediate_combs[jp],
                info.globalMaxL());
            const auto& saved_nodes = c_info.nodes_per_jp[jp];
            CHECK_INT_L(static_cast<int>(saved_nodes.size()),
                        static_cast<int>(want_nodes.size()), jp_label);
            for (std::size_t ni = 0; ni < saved_nodes.size() &&
                                      ni < want_nodes.size(); ++ni) {
                const auto& got = saved_nodes[ni];
                const auto& want = want_nodes[ni];
                CHECK_L(got.mother == want.mother, jp_label);
                CHECK_L(got.daug1 == want.daug1, jp_label);
                CHECK_L(got.daug2 == want.daug2, jp_label);
                CHECK_L(got.amp.getJValues() == want.amp.getJValues(), jp_label);
                CHECK_L(got.amp.getParities() == want.amp.getParities(), jp_label);
                CHECK_L(got.amp.getPbreak() == want.amp.getPbreak(), jp_label);
                CHECK_L(got.amp.getHasBf() == want.amp.getHasBf(), jp_label);
                CHECK_L(got.amp.getBfD() == want.amp.getBfD(), jp_label);
                CHECK_L(pairsOf(got.amp.getSL()) == pairsOf(want.amp.getSL()),
                        jp_label);
            }

            // sl_combinations_per_jp：== slCombinations(nodes)，且 size == 计数
            const auto want_sl = slCombinations(saved_nodes);
            const auto& saved_sl = c_info.sl_combinations_per_jp[jp];
            CHECK_INT_L(static_cast<int>(saved_sl.size()),
                        c_info.slcombs_per_jp[jp], jp_label);
            CHECK_INT_L(static_cast<int>(saved_sl.size()),
                        static_cast<int>(want_sl.size()), jp_label);
            for (std::size_t si = 0; si < saved_sl.size() &&
                                      si < want_sl.size(); ++si) {
                CHECK_L(pairsOfComb(saved_sl[si]) == pairsOfComb(want_sl[si]),
                        jp_label);
            }

            // resonance_combos_per_jp：== 旧笛卡尔积展开顺序/内容
            const auto want_refs = expandResonanceRefs(c_info, jp);
            const auto& saved_refs = c_info.resonance_combos_per_jp[jp];
            CHECK_INT_L(static_cast<int>(saved_refs.size()),
                        static_cast<int>(want_refs.size()), jp_label);
            for (std::size_t rci = 0; rci < saved_refs.size() &&
                                       rci < want_refs.size(); ++rci) {
                CHECK_L(saved_refs[rci] == want_refs[rci], jp_label);
            }

            // resolvedResonanceCombos：查表解析结果与保存的 {tag,name} 逐项一致
            const auto resolved = c_info.resolvedResonanceCombos(jp);
            CHECK_INT_L(static_cast<int>(resolved.size()),
                        static_cast<int>(saved_refs.size()), jp_label);
            for (std::size_t rci = 0; rci < resolved.size() &&
                                       rci < saved_refs.size(); ++rci) {
                CHECK_INT_L(static_cast<int>(resolved[rci].size()),
                            static_cast<int>(saved_refs[rci].size()), jp_label);
                for (std::size_t k = 0; k < resolved[rci].size() &&
                                         k < saved_refs[rci].size(); ++k) {
                    CHECK_L(resolved[rci][k] != nullptr, jp_label);
                    if (!resolved[rci][k]) continue;
                    CHECK_L(resolved[rci][k]->getTag() == saved_refs[rci][k].first,
                            jp_label);
                    CHECK_L(resolved[rci][k]->getName() == saved_refs[rci][k].second,
                            jp_label);
                    // 指针必须指向 ChainInfo::intermediate_resonance_map 内稳定元素
                    // （不是临时/会移动对象）。
                    const auto& part = c_info.intermediate_combs[jp][k];
                    const auto map_key = std::make_pair(
                        part.name, std::vector<int>{part.spin, part.parity});
                    auto mit = c_info.intermediate_resonance_map.find(map_key);
                    bool in_map = false;
                    if (mit != c_info.intermediate_resonance_map.end())
                        for (const auto& r : mit->second)
                            if (&r == resolved[rci][k]) { in_map = true; break; }
                    CHECK_L(in_map, jp_label);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1) host-only SL 组合与 ModelHost 共享 helper
// ---------------------------------------------------------------------------
static void test_sl_and_model_host_helpers()
{
    std::printf("[case] slCombinations / Amp2BD / ModelHost helpers\n");

    // A: 1- -> 1- + 1-，允许 (S,L) = (1,1),(3,1),(5,1),(5,3)（S 为 2S+1）
    Amp2BD a({3, 3, 3}, {-1, -1, -1}, /*identical=*/false, /*boson=*/true,
             /*maxL=*/4);
    CHECK_STRLIST(pairsOf(a.getSL()),
                  (std::vector<std::string>{"1,1", "3,1", "5,1", "5,3"}));
    // B: 1- -> 2- + 0-，允许 (5,1),(5,3)
    Amp2BD b({3, 5, 1}, {-1, -1, -1}, false, true, 4);
    CHECK_STRLIST(pairsOf(b.getSL()),
                  (std::vector<std::string>{"5,1", "5,3"}));

    DecayNodeHost na{a, "Jpsi", "rho", "R"};
    DecayNodeHost nb{b, "R", "pip", "pim"};

    // 空链约定：{{}}（大小 1）
    const auto empty = slCombinations({});
    CHECK_INT(static_cast<int>(empty.size()), 1);
    CHECK(empty[0].empty());

    // 单步：与 Amp2BD::getSL() 逐项一致
    const auto one = slCombinations({na});
    CHECK_INT(static_cast<int>(one.size()), 4);
    CHECK_INT(static_cast<int>(one[0].size()), 1);
    CHECK_INT(one[0][0].S, 1);
    CHECK_INT(one[0][0].L, 1);
    CHECK_INT(one[1][0].S, 3);
    CHECK_INT(one[1][0].L, 1);
    CHECK_INT(one[2][0].S, 5);
    CHECK_INT(one[2][0].L, 1);
    CHECK_INT(one[3][0].S, 5);
    CHECK_INT(one[3][0].L, 3);

    // 两步笛卡尔积顺序：外层遍历已有组合，内层遍历该步 getSL()
    const auto two = slCombinations({na, nb});
    CHECK_INT(static_cast<int>(two.size()), 8);
    const std::vector<std::string> want_two = {
        "1,1|5,1", "1,1|5,3", "3,1|5,1", "3,1|5,3",
        "5,1|5,1", "5,1|5,3", "5,3|5,1", "5,3|5,3",
    };
    std::vector<std::string> got_two;
    for (const auto& c : two) got_two.push_back(pairsOfComb(c));
    CHECK_STRLIST(got_two, want_two);

    // sl_filter 白名单：{2S+1=1, L=1} 仅保留 (1,1)
    Amp2BD filtered({3, 3, 3}, {-1, -1, -1}, false, true, 4, false, true,
                    3.0, std::set<std::pair<int, int>>{{1, 1}});
    CHECK_STRLIST(pairsOf(filtered.getSL()),
                  (std::vector<std::string>{"1,1"}));

    // ModelHost：以 ident2 为例验证 buildChainSteps/buildChainNodes/全同组/nSigma
    DecayInfo ident2(configPath("ident2"));
    CHECK(ident2.isValid());
    const auto& chain_cfg = ident2.configParser().getDecayChains()[0];
    const auto& ci = ident2.chainInfos()[0];
    CHECK_INT(static_cast<int>(ci.intermediate_combs.size()), 1);
    const auto steps = ctpwa::buildChainSteps(
        ident2.particles(), chain_cfg, ci.intermediate_combs[0], ident2.globalMaxL());
    CHECK_INT(static_cast<int>(steps.size()), 2);
    CHECK_STR(steps[0].node.mother, "Jpsi");
    CHECK_STR(steps[0].node.daug1, "pi01");
    CHECK_STR(steps[0].node.daug2, "R");
    CHECK_BOOL(steps[0].identical_daughters, false);
    CHECK_STR(steps[1].node.mother, "R");
    CHECK_STR(steps[1].node.daug1, "pi02");
    CHECK_STR(steps[1].node.daug2, "eta");
    // JP 覆盖：R 的 J/P 来自 intermediates [J:1,P:-1]
    CHECK_INT(steps[1].spins[0], 3);
    CHECK_INT(steps[1].parities[0], -1);
    CHECK_INT(steps[1].spins[1], 1);
    CHECK_INT(steps[1].parities[1], -1);
    CHECK_INT(steps[1].spins[2], 1);
    CHECK_INT(steps[1].parities[2], -1);
    const auto nodes = ctpwa::buildChainNodes(
        ident2.particles(), chain_cfg, ci.intermediate_combs[0], ident2.globalMaxL());
    CHECK_INT(static_cast<int>(nodes.size()), 2);
    CHECK_STR(nodes[1].mother, "R");
    CHECK_INT(static_cast<int>(slCombinations(nodes).size()), ci.slcombs_per_jp[0]);
    const auto identical = ctpwa::collectIdenticalGroups(ident2.particles(), chain_cfg);
    CHECK_INT(static_cast<int>(identical.size()), 1);
    if (!identical.empty()) {
        CHECK_STRLIST(identical[0].first, (std::vector<std::string>{"pi01", "pi02"}));
        CHECK_BOOL(identical[0].second, true);
    }
    CHECK_INT(ctpwa::computeChainNSigma(chain_cfg, identical), 2);
    CHECK_INT(ci.nsigma_per_jp[0], 2);
    CHECK_INT(ident2.profile().n_sigma_total, 2);

    // chainInfo 已展开字段（INV-01）：nodes / SL 表 / 共振组合 / 全同组均已保存
    CHECK_INT(static_cast<int>(ci.nodes_per_jp.size()), 1);
    CHECK_INT(static_cast<int>(ci.nodes_per_jp[0].size()), 2);
    CHECK_STR(ci.nodes_per_jp[0][0].mother, "Jpsi");
    CHECK_STR(ci.nodes_per_jp[0][1].mother, "R");
    CHECK_INT(static_cast<int>(ci.sl_combinations_per_jp.size()), 1);
    CHECK_INT(static_cast<int>(ci.sl_combinations_per_jp[0].size()),
              ci.slcombs_per_jp[0]);
    CHECK_INT(static_cast<int>(ci.identical_groups.size()), 1);
    CHECK_STRLIST(ci.identical_groups[0].first,
                  (std::vector<std::string>{"pi01", "pi02"}));
    CHECK_BOOL(ci.identical_groups[0].second, true);
    CHECK_INT(static_cast<int>(ci.resonance_combos_per_jp.size()), 1);
    CHECK_INT(static_cast<int>(ci.resonance_combos_per_jp[0].size()), 1);
    CHECK_INT(static_cast<int>(ci.resonance_combos_per_jp[0][0].size()), 1);
    CHECK_STR(ci.resonance_combos_per_jp[0][0][0].first, "R");
    CHECK_STR(ci.resonance_combos_per_jp[0][0][0].second, "res1");
    const auto resolved = ci.resolvedResonanceCombos(0);
    CHECK_INT(static_cast<int>(resolved.size()), 1);
    CHECK_INT(static_cast<int>(resolved[0].size()), 1);
    CHECK_STR(resolved[0][0]->getTag(), "R");
    CHECK_STR(resolved[0][0]->getName(), "res1");
    checkChainInfoExpanded(ident2, "ident2");
}

// ---------------------------------------------------------------------------
// 2) simple：字段、ParameterPlan、默认 print 兼容性
// ---------------------------------------------------------------------------
static void test_simple_model_and_prints()
{
    std::printf("[case] simple DecayInfo + plans + print output\n");
    DecayInfo info(configPath("simple"));
    CHECK_BOOL(info.isValid(), true);
    CHECK(info.errors().empty());
    CHECK_INT(static_cast<int>(info.particles().size()), 4);
    CHECK_INT(info.nAmplitudes(), 1);
    CHECK_STR(info.amplitudeNames()[0],
              "Jpsi→eta+phi1680_LS(1,1)_phi1680→Kp+Km_LS(1,0)");
    CHECK_STRLIST(info.paramNames(),
                  (std::vector<std::string>{"Jpsi→eta+phi1680_phi1680→Kp+Km"}));
    CHECK_STRLIST(info.resonanceParamNames(),
                  (std::vector<std::string>{"phi1680_mass", "phi1680_width"}));
    CHECK_STRLIST(info.exactchains(),
                  (std::vector<std::string>{"[Jpsi->eta+phi1680, phi1680->Kp+Km]"}));
    CHECK_INT(static_cast<int>(info.resonanceNames().size()), 1);
    CHECK_INT(static_cast<int>(info.chainInfos().size()), 1);
    CHECK_STR(info.chainInfos()[0].name, "chain1");
    CHECK_INTLIST(info.chainInfos()[0].slcombs_per_jp, (std::vector<int>{1}));
    CHECK_INTLIST(info.chainInfos()[0].nsigma_per_jp, (std::vector<int>{1}));
    CHECK_INTLIST(info.nSLvectors(), (std::vector<int>{1}));
    CHECK_BOOL(info.hasCouplingMatrix(), true);
    CHECK_INT(info.profile().n_chains, 1);
    CHECK_INT(info.profile().n_waves, 1);
    CHECK_INT(info.profile().n_blocks, 1);
    CHECK_INT(info.profile().n_amplitudes, 1);
    CHECK_INT(info.profile().n_sl_groups, 1);
    CHECK_INT(info.profile().n_sl_total, 1);
    CHECK_INT(info.profile().n_sigma_total, 1);
    CHECK_INT(info.profile().n_theta, 2);
    CHECK_INTLIST(info.profile().slcombs_per_jp, (std::vector<int>{1}));
    CHECK_INTLIST(info.profile().nsigma_per_jp, (std::vector<int>{1}));

    // ---- FREEPARAMS plan ----
    const auto& p0 = info.parameterPlan(0);
    const auto& p0s = info.parameterPlan(ctpwa::ParameterizationSpec::FREEPARAMS);
    CHECK(&p0 == &p0s);
    CHECK(&p0 == &info.defaultParameterPlan());
    CHECK(p0.spec == ctpwa::ParameterizationSpec::FREEPARAMS);
    CHECK_INT(p0.nVector(), 1);
    CHECK_INT(p0.nTheta(), 2);
    CHECK_INT(p0.nParams(), 4);
    CHECK_BOOL(p0.coupling.isComplexLinear(), true);
    CHECK_STR(p0.coupling.kind(), "complex_linear");
    CHECK_INT(p0.coupling.nAmps(), 1);
    CHECK_INT(p0.coupling.nFree(), 1);
    CHECK_INT(p0.coupling.matrix.n_chain_free, 1);
    CHECK_INT(p0.coupling.matrix.n_step_free, 0);
    CHECK_STRLIST(p0.coupling.matrix.chain_names,
                  (std::vector<std::string>{"chain1_R_KK[phi1680]"}));
    CHECK_INTLIST(p0.coupling.matrix.amp_chain, (std::vector<int>{0}));
    CHECK_DBLLIST(p0.coupling.matrix.amp_chain_ratio,
                  (std::vector<double>{1.0}));
    CHECK_INT(static_cast<int>(p0.coupling.matrix.amp_step_params.size()), 1);
    CHECK(p0.coupling.matrix.amp_step_params[0].empty());
    CHECK_STRLIST(p0.coupling.param_names, info.paramNames());
    {
        std::vector<std::string> want = info.paramNames();
        const auto& theta = info.resonanceParamNames();
        want.insert(want.end(), theta.begin(), theta.end());
        CHECK_STRLIST(p0.paramNames(), want);
    }
    CHECK_STRLIST(p0.theta.names(), info.resonanceParamNames());
    CHECK_INT(static_cast<int>(p0.theta.slots.size()), 2);
    CHECK_STR(p0.theta.slots[0].name, "phi1680_mass");
    CHECK_STR(p0.theta.slots[1].name, "phi1680_width");
    CHECK_INT(p0.theta.slots[0].block_index, 0);
    CHECK_INT(p0.theta.slots[0].resonance_index, 0);
    CHECK_INT(p0.theta.slots[0].param_index, 0);
    CHECK_INT(p0.theta.slots[1].param_index, 1);
    CHECK_DBL(p0.theta.slots[0].init_value, 1.66);
    CHECK_DBL(p0.theta.slots[1].init_value, 0.125);
    CHECK_DBL(p0.theta.slots[0].lower, 0.83);
    CHECK_DBL(p0.theta.slots[0].upper, 2.49);
    CHECK_DBL(p0.theta.slots[1].lower, 0.0625);
    CHECK_DBL(p0.theta.slots[1].upper, 0.1875);
    CHECK_INT(static_cast<int>(p0.theta.var_equal_ghosts.size()), 0);
    CHECK_INT(static_cast<int>(p0.theta.conjugate_broadcasts.size()), 0);
    CHECK_INT(static_cast<int>(p0.blocks.size()), 1);
    CHECK_INT(p0.blocks[0].chain_index, 0);
    CHECK_STR(p0.blocks[0].chain_name, "chain1");
    CHECK_INT(p0.blocks[0].block_index_in_chain, 0);
    CHECK_INT(p0.blocks[0].site, 0);
    CHECK_INT(p0.blocks[0].n_slcombs, 1);
    CHECK_INT(static_cast<int>(p0.blocks[0].resonances.size()), 1);
    CHECK_STR(p0.blocks[0].resonances[0].name, "phi1680");
    CHECK_STR(p0.blocks[0].resonances[0].tag, "R_KK");
    CHECK_INTLIST(p0.blocks[0].resonances[0].free_params,
                  (std::vector<int>{0, 1}));
    CHECK_BOOL(p0.blocks[0].resonances[0].skip_slot, false);
    CHECK(p0.blocks[0].resonances[0].conjugate_to.empty());

    // ---- VSPACE plan：只改变 coupling 映射 ----
    const auto& p1 = info.parameterPlan(1);
    const auto& p1s = info.parameterPlan(ctpwa::ParameterizationSpec::VSPACE);
    CHECK(&p1 == &p1s);
    CHECK(p1.spec == ctpwa::ParameterizationSpec::VSPACE);
    CHECK_INT(p1.nVector(), 1);
    CHECK_INT(p1.nTheta(), 2);
    CHECK_STRLIST(p1.paramNames(),
                  (std::vector<std::string>{
                      "Jpsi→eta+phi1680_LS(1,1)_phi1680→Kp+Km_LS(1,0)",
                      "phi1680_mass", "phi1680_width"}));
    CHECK_STRLIST(p1.theta.names(), p0.theta.names());
    CHECK_INT(static_cast<int>(p1.blocks.size()), static_cast<int>(p0.blocks.size()));
    CHECK_STR(p1.blocks[0].chain_name, p0.blocks[0].chain_name);
    CHECK_INT(p1.blocks[0].n_slcombs, p0.blocks[0].n_slcombs);
    CHECK_BOOL(p1.coupling.isComplexLinear(), true);

    // 非法 mode / spec 显式失败
    bool threw = false;
    try {
        (void)info.parameterPlan(2);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK_BOOL(threw, true);

    // ---- 默认打印兼容（FREEPARAMS；输出与旧实现逐字一致） ----
    const std::string out0 = captureStdout([&] { info.print(0); });
    const std::string out_sum = captureStdout([&] { info.summary(); });
    CHECK_BOOL(out0 == out_sum, true);
    CHECK(out0.find("=== DecayInfo ===\n") != std::string::npos);
    CHECK(out0.find("Particles: 4") != std::string::npos);
    CHECK(out0.find("Chains: 1 | Amplitudes: 1 | Exact chains: 1") != std::string::npos);
    CHECK(out0.find("Constraints: 0 | Param names: 1 | Resonance theta: 2 (unique 2)")
          != std::string::npos);
    CHECK(out0.find("Chains (") == std::string::npos);

    const std::string out1 = captureStdout([&] { info.print(1); });
    CHECK(out1.find("Chains (1):") != std::string::npos);
    CHECK(out1.find("Exact chains (1):") == std::string::npos);
    CHECK(out1.find("  [0] chain1: Jpsi→eta+R_KK_R_KK→Kp+Km  (ints=1 res=1 chains=1 waves=1)")
          != std::string::npos);

    const std::string out2 = captureStdout([&] { info.print(2); });
    CHECK(out2.find("Exact chains (1):") != std::string::npos);
    CHECK(out2.find("[Jpsi->eta+phi1680, phi1680->Kp+Km]") != std::string::npos);
    CHECK(out2.find("Constraints (0):") != std::string::npos);
    CHECK(out2.find("Amplitudes (1):") == std::string::npos);

    const std::string out3 = captureStdout([&] { info.print(3); });
    CHECK(out3.find("Amplitudes (1):") != std::string::npos);
    CHECK(out3.find("  [0] Jpsi→eta+phi1680_LS(1,1)_phi1680→Kp+Km_LS(1,0)")
          != std::string::npos);
    CHECK(out3.find("Param names (1):") != std::string::npos);
    CHECK(out3.find("Theta params (2):") != std::string::npos);

    const std::string out_exact = captureStdout([&] { info.printExactChains(); });
    CHECK(out_exact.find("# exact chains: 1\n[Jpsi->eta+phi1680, phi1680->Kp+Km]\n")
          != std::string::npos);

    const std::string out_params = captureStdout([&] { info.printParamNames(); });
    CHECK(out_params.find(
              "# param names: 1 (chain×step: 1 chain + 0 step) | waves: 1 | theta: 2")
          != std::string::npos);
    CHECK(out_params.find("  [ 0] (chain) Jpsi→eta+phi1680_phi1680→Kp+Km")
          != std::string::npos);
    CHECK(out_params.find("  [ 1] (theta) phi1680_mass") != std::string::npos);
    CHECK(out_params.find("  [ 2] (theta) phi1680_width") != std::string::npos);

    // CouplingMatrixResult::print（纯 host TU 实现）
    std::ostringstream cm_out;
    info.couplingMatrix().print(cm_out);
    const std::string cm_str = cm_out.str();
    CHECK(cm_str.find("=== Coupling params ===") != std::string::npos);
    CHECK(cm_str.find("total: 1 free (1 chain + 0 step)") != std::string::npos);
    CHECK(cm_str.find("chain[0] chain1_R_KK[phi1680]") != std::string::npos);
}

// ---------------------------------------------------------------------------
// 3) with_trans / constraints_fix / constraints_equal / ident / deep / step
// ---------------------------------------------------------------------------
static void test_trans_constraints_and_edge_models()
{
    std::printf("[case] with_trans / constraints / identical / deep / step models\n");

    // ---- with_trans：trans 折叠 ----
    {
        DecayInfo info(configPath("with_trans"));
        CHECK_BOOL(info.isValid(), true);
        CHECK_INT(static_cast<int>(info.chainInfos().size()), 3);
        CHECK_INT(info.nAmplitudes(), 6);
        CHECK_INT(static_cast<int>(info.resonanceNames().size()), 6);
        CHECK_INT(static_cast<int>(info.exactchains().size()), 6);
        CHECK_STRLIST(info.resonanceParamNames(),
                      (std::vector<std::string>{"phi1680_mass", "phi1680_width",
                                                "K1_1410_mass", "K1_1410_width"}));
        const auto& pr = info.profile();
        CHECK_INT(pr.n_chains, 3);
        CHECK_INT(pr.n_waves, 6);
        CHECK_INT(pr.n_amplitudes, 6);
        CHECK_INT(pr.n_sl_groups, 6);
        CHECK_INT(pr.n_sl_total, 3);
        CHECK_INT(pr.n_sigma_total, 3);
        CHECK_INTLIST(pr.slcombs_per_jp, (std::vector<int>{1, 1, 1}));
        CHECK_INTLIST(pr.nsigma_per_jp, (std::vector<int>{1, 1, 1}));

        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 4);
        CHECK_INT(p0.nTheta(), 4);
        CHECK_INT(p0.nParams(), 12);
        CHECK_INT(p0.nVector(), info.nFreeParams());
        CHECK_INT(p0.coupling.nAmps(), 6);
        CHECK_INT(p0.coupling.matrix.n_step_free, 0);
        CHECK_INT(p0.coupling.matrix.n_chain_free, 4);
        CHECK_INT(p0.coupling.nFree(), 4);
        CHECK_STRLIST(p0.coupling.matrix.chain_names,
                      (std::vector<std::string>{
                          "decay1_R_KK_R_KK[phi1020]",
                          "decay1_R_KK_R_KK[phi1680]",
                          "decay1_R_Keta_0_R_Keta[K1_1410]",
                          "decay1_R_Keta_0_R_Keta[K1_1680]"}));
        CHECK_INTLIST(p0.coupling.matrix.amp_chain,
                      (std::vector<int>{0, 1, 2, 3, 2, 3}));
        CHECK_DBLLIST(p0.coupling.matrix.amp_chain_ratio,
                      (std::vector<double>{1.0, 1.0, 1.0, 1.0, -1.0, -1.0}));
        CHECK_INT(static_cast<int>(p0.blocks.size()), 6);
        CHECK_INT(static_cast<int>(p0.theta.slots.size()), 4);
        CHECK_INT(static_cast<int>(p0.theta.conjugate_broadcasts.size()), 1);
        if (!p0.theta.conjugate_broadcasts.empty()) {
            const auto& cb = p0.theta.conjugate_broadcasts[0];
            CHECK_INT(cb.member_block, 4);
            CHECK_INT(cb.member_resonance, 0);
            CHECK_INT(cb.owner_block, 2);
            CHECK_INT(cb.owner_resonance, 0);
        }
        // 全部 block site 连续且 nSlcomb 合计 = nAmplitudes
        int site = 0;
        for (const auto& b : p0.blocks) {
            CHECK_INT(b.site, site);
            site += b.n_slcombs;
        }
        CHECK_INT(site, info.nAmplitudes());

        const auto& p1 = info.parameterPlan(1);
        CHECK_INT(p1.nVector(), 4);
        CHECK_INT(p1.nTheta(), 4);
        CHECK_STRLIST(p1.paramNames(),
                      (std::vector<std::string>{
                          "Jpsi→eta+phi1020_LS(1,1)_phi1020→Kp+Km_LS(1,0)",
                          "Jpsi→eta+phi1680_LS(1,1)_phi1680→Kp+Km_LS(1,0)",
                          "Jpsi→Kp+K1_1410_LS(1,1)_K1_1410→Km+eta_LS(1,0)",
                          "Jpsi→Kp+K1_1680_LS(1,1)_K1_1680→Km+eta_LS(1,0)",
                          "phi1680_mass", "phi1680_width",
                          "K1_1410_mass", "K1_1410_width"}));
    }

    // ---- constraints_fix：fix_var 从 theta 与 block free 中移除 ----
    {
        DecayInfo info(configPath("constraints_fix"));
        CHECK_BOOL(info.isValid(), true);
        CHECK_INT(info.nAmplitudes(), 2);
        CHECK_STRLIST(info.resonanceParamNames(),
                      (std::vector<std::string>{"r1_width", "r2_mass", "r2_width"}));
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 2);
        CHECK_INT(p0.nTheta(), 3);
        CHECK_INT(static_cast<int>(p0.blocks.size()), 2);
        CHECK_INTLIST(p0.blocks[0].resonances[0].free_params,
                      (std::vector<int>{1}));
        CHECK_INTLIST(p0.blocks[1].resonances[0].free_params,
                      (std::vector<int>{0, 1}));
        CHECK_STRLIST(p0.theta.names(),
                      (std::vector<std::string>{"r1_width", "r2_mass", "r2_width"}));
        std::vector<double> inits;
        for (const auto& slot : p0.theta.slots) inits.push_back(slot.init_value);
        CHECK_DBLLIST(inits, (std::vector<double>{0.125, 1.55, 0.15}));
    }

    // ---- constraints_equal：var_equal ghost ----
    {
        DecayInfo info(configPath("constraints_equal"));
        CHECK_BOOL(info.isValid(), true);
        CHECK_STRLIST(info.resonanceParamNames(),
                      (std::vector<std::string>{"r1_mass", "r1_width", "r2_width"}));
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(static_cast<int>(p0.theta.slots.size()), 3);
        CHECK_INT(static_cast<int>(p0.theta.var_equal_ghosts.size()), 1);
        if (!p0.theta.var_equal_ghosts.empty()) {
            const auto& g = p0.theta.var_equal_ghosts[0];
            CHECK_INT(g.member_block, 1);
            CHECK_INT(g.member_resonance, 0);
            CHECK_INT(g.member_param, 0);
            CHECK_INT(g.owner_slot, 0);
        }
    }

    // ---- ident4：chain×step 乘法耦合 + nSigma=2 ----
    {
        DecayInfo info(configPath("ident4"));
        CHECK_BOOL(info.isValid(), true);
        const auto& pr = info.profile();
        CHECK_INT(pr.n_chains, 2);
        CHECK_INT(pr.n_waves, 2);
        CHECK_INT(pr.n_amplitudes, 6);
        CHECK_INT(pr.n_sl_total, 6);
        CHECK_INT(pr.n_sigma_total, 4);
        CHECK_INTLIST(pr.slcombs_per_jp, (std::vector<int>{2, 4}));
        CHECK_INTLIST(pr.nsigma_per_jp, (std::vector<int>{2, 2}));
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 5);
        CHECK_INT(p0.nTheta(), 4);
        CHECK_INT(p0.coupling.nAmps(), 6);
        CHECK_INT(p0.coupling.matrix.n_chain_free, 2);
        CHECK_INT(p0.coupling.matrix.n_step_free, 3);
        CHECK_BOOL(p0.coupling.isComplexLinear(), false);
        CHECK_STR(p0.coupling.kind(), "multiplicative_chain_x_step");
        CHECK_STRLIST(p0.coupling.matrix.chain_names,
                      (std::vector<std::string>{
                          "decay1_R_KK_R_KK[f0_1710]",
                          "decay1_R_Komega_R_Komega[K1_1270]"}));
        CHECK_INTLIST(p0.coupling.matrix.amp_chain,
                      (std::vector<int>{0, 0, 1, 1, 1, 1}));
        const auto& p1 = info.parameterPlan(1);
        CHECK_INT(p1.nVector(), 6);
        CHECK_BOOL(p1.coupling.isComplexLinear(), true);
        CHECK_STR(p1.coupling.kind(), "complex_linear");
    }

    // ---- deep_4pi0：存在零 SL 组合的 chain×JP（nSL=0） ----
    {
        DecayInfo info(configPath("deep_4pi0"));
        CHECK_BOOL(info.isValid(), true);
        const auto& pr = info.profile();
        CHECK_INT(pr.n_chains, 2);
        CHECK_INT(pr.n_waves, 5);
        CHECK_INT(pr.n_amplitudes, 8);
        CHECK_INT(pr.n_sl_total, 2);
        CHECK_INTLIST(pr.slcombs_per_jp, (std::vector<int>{2, 0}));
        CHECK_INT(pr.n_theta, 0);
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 2);
        CHECK_INT(p0.nTheta(), 0);
        CHECK_INT(p0.nParams(), 4);
        CHECK_INT(p0.coupling.matrix.n_chain_free, 1);
        CHECK_INT(p0.coupling.matrix.n_step_free, 1);
        CHECK_BOOL(p0.coupling.isComplexLinear(), false);
        CHECK_INT(static_cast<int>(p0.blocks.size()), 5);
        int sum_cols = 0;
        for (const auto& b : p0.blocks) sum_cols += b.n_slcombs;
        CHECK_INT(sum_cols, info.nAmplitudes());
    }

    // ---- hess_mult：单链多 SL + step 参数 ----
    {
        DecayInfo info(configPath("hess_mult"));
        CHECK_BOOL(info.isValid(), true);
        CHECK_INT(info.nAmplitudes(), 10);
        CHECK_INTLIST(info.profile().slcombs_per_jp, (std::vector<int>{10}));
        CHECK_INT(info.profile().n_sl_total, 10);
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 6);
        CHECK_INT(p0.coupling.matrix.n_chain_free, 1);
        CHECK_INT(p0.coupling.matrix.n_step_free, 5);
        CHECK_BOOL(p0.coupling.isComplexLinear(), false);
        const auto& p1 = info.parameterPlan(1);
        CHECK_INT(p1.nVector(), 10);
        CHECK_BOOL(p1.coupling.isComplexLinear(), true);
    }

    // ---- ls_filter：SL 列表/振幅顺序（Info 与 slCombinations 对齐） ----
    {
        DecayInfo info(configPath("ls_filter"));
        CHECK_BOOL(info.isValid(), true);
        CHECK_INT(info.nAmplitudes(), 4);
        CHECK_INTLIST(info.profile().slcombs_per_jp, (std::vector<int>{4}));
        CHECK_STRLIST(info.amplitudeNames(),
                      (std::vector<std::string>{
                          "Jpsi→rho+res_rho_LS(1,0)_res_rho→pip+pim_LS(1,0)",
                          "Jpsi→rho+res_rho_LS(1,1)_res_rho→pip+pim_LS(1,0)",
                          "Jpsi→rho+res_rho_LS(1,2)_res_rho→pip+pim_LS(1,0)",
                          "Jpsi→rho+res_rho_LS(3,2)_res_rho→pip+pim_LS(1,0)"}));
        // 该链第一步的 4 个 SL 与直构 Amp2BD 的顺序一致
        const auto& chain_cfg = info.configParser().getDecayChains()[0];
        const auto& ci = info.chainInfos()[0];
        const auto nodes = ctpwa::buildChainNodes(
            info.particles(), chain_cfg, ci.intermediate_combs[0],
            info.globalMaxL());
        const auto combos = slCombinations(nodes);
        CHECK_INT(static_cast<int>(combos.size()), 4);
        CHECK_INT(static_cast<int>(combos[0].size()), 2);
        CHECK_INT(combos[0][0].S, 1);
        CHECK_INT(combos[0][0].L, 1);
        CHECK_INT(combos[1][0].S, 3);
        CHECK_INT(combos[1][0].L, 1);
        CHECK_INT(combos[2][0].S, 5);
        CHECK_INT(combos[2][0].L, 1);
        CHECK_INT(combos[3][0].S, 5);
        CHECK_INT(combos[3][0].L, 3);
        // 第二步 res_rho -> pip+pim 只有 (S=1,L=1)
        CHECK_INT(combos[0][1].S, 1);
        CHECK_INT(combos[0][1].L, 1);

        // ls_filter_constrained：只保留 (2S+1=1, L=1)
        DecayInfo constrained(configPath("ls_filter_constrained"));
        CHECK_BOOL(constrained.isValid(), true);
        CHECK_INT(constrained.nAmplitudes(), 1);
        CHECK_STRLIST(constrained.amplitudeNames(),
                      (std::vector<std::string>{
                          "Jpsi→rho+res_rho_LS(1,1)_res_rho→pip+pim_LS(1,0)"}));
    }
}

// ---------------------------------------------------------------------------
// 4) custom + example
// ---------------------------------------------------------------------------
static void test_custom_and_example()
{
    std::printf("[case] custom DSL model + example config\n");
    {
        DecayInfo info(configPath("custom"));
        CHECK_BOOL(info.isValid(), true);
        CHECK_INT(info.nAmplitudes(), 1);
        CHECK_STRLIST(info.amplitudeNames(),
                      (std::vector<std::string>{
                          "Jpsi→eta+custom_res_LS(1,1)_custom_res→Kp+Km_LS(1,0)"}));
        CHECK_STRLIST(info.paramNames(),
                      (std::vector<std::string>{"Jpsi→eta+custom_res_custom_res→Kp+Km"}));
        CHECK_STRLIST(info.resonanceParamNames(),
                      (std::vector<std::string>{"custom_res_m0", "custom_res_w0",
                                                "custom_res_g0", "custom_res_phi"}));
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 1);
        CHECK_INT(p0.nTheta(), 4);
        CHECK_INT(p0.nParams(), 6);
        std::vector<double> inits;
        for (const auto& slot : p0.theta.slots) inits.push_back(slot.init_value);
        CHECK_DBLLIST(inits, (std::vector<double>{1.66, 0.125, 1.0, 0.5}));
        CHECK_INTLIST(p0.blocks[0].resonances[0].free_params,
                      (std::vector<int>{0, 1, 2, 3}));
        const auto& p1 = info.parameterPlan(1);
        CHECK_STRLIST(p1.paramNames(),
                      (std::vector<std::string>{
                          "Jpsi→eta+custom_res_LS(1,1)_custom_res→Kp+Km_LS(1,0)",
                          "custom_res_m0", "custom_res_w0",
                          "custom_res_g0", "custom_res_phi"}));
    }
    {
        DecayInfo info(g_root + "/example/config.yml");
        CHECK_BOOL(info.isValid(), true);
        CHECK(info.errors().empty());
        CHECK_INT(static_cast<int>(info.chainInfos().size()), 4);
        CHECK_INT(static_cast<int>(info.exactchains().size()), 6);
        CHECK_INT(info.nAmplitudes(), 5);
        CHECK_INT(static_cast<int>(info.paramNames().size()), 4);
        CHECK_INT(static_cast<int>(info.resonanceParamNames().size()), 9);
        CHECK_STRLIST(info.paramNames(),
                      (std::vector<std::string>{
                          "Jpsi→eta+phi1020_phi1020→Kp+Km",
                          "Jpsi→eta+rho1700_rho1700→Kp+Km",
                          "Jpsi→Kp+K1_1410_K1_1410→Km+eta",
                          "Jpsi→eta+rho_770_rho_770→pip+pim"}));
        const auto& pr = info.profile();
        CHECK_INT(pr.n_chains, 4);
        CHECK_INT(pr.n_waves, 6);
        CHECK_INT(pr.n_amplitudes, 5);
        CHECK_INT(pr.n_sl_groups, 6);
        CHECK_INT(pr.n_sl_total, 4);
        CHECK_INT(pr.n_sigma_total, 5);
        CHECK_INT(pr.n_theta, 9);
        CHECK_INTLIST(pr.slcombs_per_jp, (std::vector<int>{1, 0, 1, 1, 1}));
        CHECK_INTLIST(pr.nsigma_per_jp, (std::vector<int>{1, 1, 1, 1, 1}));
        const auto& ec = info.exactchains();
        CHECK(std::find(ec.begin(), ec.end(),
                        "[Jpsi->Kp+K1_1410, K1_1410->Km+eta]") != ec.end());
        CHECK(std::find(ec.begin(), ec.end(),
                        "[Jpsi->Km+K1_1410, K1_1410->Kp+eta]") != ec.end());
        const auto& p0 = info.parameterPlan(0);
        CHECK_INT(p0.nVector(), 4);
        CHECK_INT(p0.nTheta(), 9);
        CHECK_STRLIST(p0.theta.names(),
                      (std::vector<std::string>{
                          "rho1700_mass", "rho1700_width",
                          "f0_980_mass", "f0_980_g1", "f0_980_g2",
                          "K1_1410_mass", "K1_1410_width",
                          "rho_770_mass", "rho_770_width"}));
        CHECK_DBL(p0.theta.slots[5].init_value, 1.414);
        CHECK_DBL(p0.theta.slots[6].init_value, 0.232);
        CHECK_INT(static_cast<int>(p0.blocks.size()), 6);
    }
}

// ---------------------------------------------------------------------------
// 4b) AmpProgram 纯 host 构建（验证 AmpProgram 只消费 ChainInfo 已展开结果）
// ---------------------------------------------------------------------------
static void checkAmpProgramModel(const DecayInfo& info, int mode,
                                 const std::string& label)
{
    const auto& plan = info.parameterPlan(mode);
    std::shared_ptr<const ctpwa::AmpProgram> prog;
    // AmpProgram::build 内部 initializePolarization 会 printf 一行；静默捕获。
    captureStdout([&] { prog = ctpwa::AmpProgram::build(info, plan); });
    CHECK_L(prog != nullptr, label);
    if (!prog) return;

    const auto pol = ctpwa::initializePolarization(info.particles());
    CHECK_INT_L(prog->nVector(), plan.nVector(), label);
    CHECK_INT_L(prog->nTheta(), plan.nTheta(), label);
    CHECK_INT_L(prog->nAmplitudes(), info.nAmplitudes(), label);
    CHECK_INT_L(prog->nPolarizations(), pol.n_polar, label);
    CHECK_INT_L(prog->nPolarizationsTotal(), pol.n_polar_total, label);
    CHECK_L(prog->polarizationMap() == pol.map, label);
    CHECK_L(prog->finalStateOrder() == info.dataOrder(), label);
    CHECK_STRLIST_L(prog->parameterPlan().paramNames(), plan.paramNames(), label);

    // 预期 chain×JP 程序顺序与 nodes/nSL/全同组/共振组合
    // （INV-01：AmpProgram 直接消费 ChainInfo 已展开结果，不重新展开）
    std::size_t cp_i = 0;
    for (std::size_t ci = 0; ci < info.chainInfos().size(); ++ci) {
        const auto& c_info = info.chainInfos()[ci];
        const auto& chain_cfg = info.configParser().getDecayChains()[ci];
        for (std::size_t jp = 0; jp < c_info.intermediate_combs.size(); ++jp) {
            CHECK_L(cp_i < prog->chains().size(), label);
            if (cp_i >= prog->chains().size()) break;
            const auto& cp = prog->chains()[cp_i];
            CHECK_INT_L(cp.chain_index, static_cast<int>(ci), label);
            CHECK_INT_L(cp.jp_index, static_cast<int>(jp), label);
            CHECK_L(cp.chain_name == c_info.name, label);
            const int want_nsl = jp < c_info.slcombs_per_jp.size()
                ? c_info.slcombs_per_jp[jp] : -1;
            CHECK_INT_L(cp.n_slcombs, want_nsl, label);
            CHECK_INT_L(cp.n_slcombs,
                        static_cast<int>(c_info.sl_combinations_per_jp[jp].size()),
                        label);

            // 1) AmpProgramChain::nodes 直接消费 ChainInfo::nodes_per_jp；
            //    并用 ModelHost 独立重建结果交叉校验保存值。
            const auto& saved_nodes = c_info.nodes_per_jp[jp];
            CHECK_INT_L(cp.nodes.size(), saved_nodes.size(), label);
            for (std::size_t ni = 0; ni < cp.nodes.size() &&
                                      ni < saved_nodes.size(); ++ni) {
                CHECK_L(cp.nodes[ni].mother == saved_nodes[ni].mother, label);
                CHECK_L(cp.nodes[ni].daug1 == saved_nodes[ni].daug1, label);
                CHECK_L(cp.nodes[ni].daug2 == saved_nodes[ni].daug2, label);
                CHECK_L(pairsOf(cp.nodes[ni].amp.getSL()) ==
                            pairsOf(saved_nodes[ni].amp.getSL()), label);
            }
            const auto want_nodes = ctpwa::buildChainNodes(
                info.particles(), chain_cfg, c_info.intermediate_combs[jp],
                info.globalMaxL());
            CHECK_INT_L(saved_nodes.size(), want_nodes.size(), label);
            for (std::size_t ni = 0; ni < saved_nodes.size() &&
                                      ni < want_nodes.size(); ++ni) {
                CHECK_L(saved_nodes[ni].mother == want_nodes[ni].mother, label);
                CHECK_L(saved_nodes[ni].daug1 == want_nodes[ni].daug1, label);
                CHECK_L(saved_nodes[ni].daug2 == want_nodes[ni].daug2, label);
                CHECK_L(pairsOf(saved_nodes[ni].amp.getSL()) ==
                            pairsOf(want_nodes[ni].amp.getSL()), label);
            }
            CHECK_INT_L(static_cast<int>(slCombinations(want_nodes).size()),
                        cp.n_slcombs, label);

            // 2) SL 组合直接消费 ChainInfo::sl_combinations_per_jp（== 旧笛卡尔积）。
            const auto& saved_sl = c_info.sl_combinations_per_jp[jp];
            const auto want_sl = slCombinations(saved_nodes);
            CHECK_INT_L(static_cast<int>(cp.sl_combinations.size()),
                        cp.n_slcombs, label);
            CHECK_INT_L(static_cast<int>(cp.sl_combinations.size()),
                        static_cast<int>(saved_sl.size()), label);
            CHECK_INT_L(static_cast<int>(cp.sl_combinations.size()),
                        static_cast<int>(want_sl.size()), label);
            for (std::size_t si = 0; si < cp.sl_combinations.size() &&
                                      si < want_sl.size(); ++si) {
                CHECK_L(pairsOfComb(cp.sl_combinations[si]) ==
                            pairsOfComb(want_sl[si]), label);
                if (si < saved_sl.size())
                    CHECK_L(pairsOfComb(cp.sl_combinations[si]) ==
                                pairsOfComb(saved_sl[si]), label);
            }

            // 3) 预计算置换拓扑：与旧 AmpCasDecay::buildPermTopologies 的
            //    buildPermTopology 输出逐项一致；索引空间 = 链节点粒子 ∪
            //    finalStateOrder 字母序（与 prepareModelIndices 相同）。
            std::map<std::string, int> want_index;
            {
                std::set<std::string> all;
                for (const auto& nd : saved_nodes) {
                    all.insert(nd.mother);
                    all.insert(nd.daug1);
                    all.insert(nd.daug2);
                }
                for (const auto& nm : info.dataOrder()) all.insert(nm);
                int idx = 0;
                for (const auto& nm : all) want_index[nm] = idx++;
            }
            const ctpwa::PermTopology want_topo = ctpwa::buildPermTopology(
                ctpwa::PermTopologyInputs{saved_nodes, want_index,
                                          c_info.identical_groups, c_info.name});
            CHECK_L(cp.perm_index_space == want_index, label);
            CHECK_L(cp.perm_maps == want_topo.maps, label);
            CHECK_L(cp.perm_signs == want_topo.signs, label);
            CHECK_INT_L(static_cast<int>(cp.perm_signs.size()),
                        c_info.nsigma_per_jp[jp], label);

            // 4) identical_groups 直接消费 ChainInfo::identical_groups。
            CHECK_L(cp.identical_groups == c_info.identical_groups, label);
            const auto want_ident =
                ctpwa::collectIdenticalGroups(info.particles(), chain_cfg);
            CHECK_INT_L(cp.identical_groups.size(), want_ident.size(), label);
            for (std::size_t gi = 0; gi < cp.identical_groups.size() &&
                                      gi < want_ident.size(); ++gi) {
                CHECK_L(cp.identical_groups[gi].first == want_ident[gi].first,
                        label);
                CHECK_L(cp.identical_groups[gi].second == want_ident[gi].second,
                        label);
            }

            // 5) 共振组合顺序/内容：block_indices 逐项对应
            //    ChainInfo::resonance_combos_per_jp（tag/name 一致，顺序一致）。
            const auto& saved_combos = c_info.resonance_combos_per_jp[jp];
            CHECK_INT_L(cp.block_indices.size(), saved_combos.size(), label);
            for (std::size_t rci = 0; rci < cp.block_indices.size() &&
                                       rci < saved_combos.size(); ++rci) {
                const int bi = cp.block_indices[rci];
                CHECK_L(bi >= 0 &&
                            bi < static_cast<int>(prog->blocks().size()), label);
                if (bi < 0 || bi >= static_cast<int>(prog->blocks().size()))
                    continue;
                const auto& ab = prog->blocks()[bi];
                CHECK_INT_L(ab.chain_program_index, static_cast<int>(cp_i), label);
                CHECK_INT_L(static_cast<int>(ab.resonances.size()),
                            static_cast<int>(saved_combos[rci].size()), label);
                for (std::size_t ri = 0; ri < ab.resonances.size() &&
                                         ri < saved_combos[rci].size(); ++ri) {
                    CHECK_L(ab.resonances[ri].getTag() ==
                                saved_combos[rci][ri].first, label);
                    CHECK_L(ab.resonances[ri].getName() ==
                                saved_combos[rci][ri].second, label);
                }
            }
            ++cp_i;
        }
    }
    CHECK_INT_L(cp_i, static_cast<int>(prog->chains().size()), label);
    CHECK_INT_L(prog->blocks().size(), plan.blocks.size(), label);
    for (std::size_t bi = 0; bi < prog->blocks().size() &&
                             bi < plan.blocks.size(); ++bi) {
        const auto& ab = prog->blocks()[bi];
        const auto& pb = plan.blocks[bi];
        CHECK_INT_L(ab.site, pb.site, label);
        CHECK_INT_L(ab.n_slcombs, pb.n_slcombs, label);
        CHECK_INT_L(ab.plan.chain_index, pb.chain_index, label);
        CHECK_L(ab.plan.chain_name == pb.chain_name, label);
        CHECK_INT_L(ab.plan.block_index_in_chain, pb.block_index_in_chain, label);
        CHECK_INT_L(ab.resonances.size(), pb.resonances.size(), label);
        CHECK_INT_L(ab.free_indices.size(), pb.resonances.size(), label);
        CHECK_INT_L(ab.free_ranges.size(), pb.resonances.size(), label);
        for (std::size_t ri = 0; ri < ab.resonances.size() &&
                                 ri < pb.resonances.size(); ++ri) {
            CHECK_L(ab.resonances[ri].getName() == pb.resonances[ri].name, label);
            CHECK_INTLIST_L(ab.free_indices[ri], pb.resonances[ri].free_params,
                            label);
            CHECK_L(ab.free_ranges[ri] == pb.resonances[ri].free_ranges, label);
        }
    }
}

static void test_ampprogram_host_only_build()
{
    std::printf("[case] AmpProgram pure-host build (consumes ChainInfo expanded model)\n");
    const std::vector<std::string> names = {
        "simple", "with_trans", "custom", "constraints_fix", "constraints_equal",
        "ident2", "ident2_swap", "ident3", "ident3_swap", "ident4",
        "ident4_swap", "ident4_phsp_swap",
        "deep_4pi0", "hess_mult", "ls_filter", "no_trans",
        "trans_multi", "trans_multi_step", "with_deep_trans",
    };
    for (const auto& name : names) {
        DecayInfo info(configPath(name));
        for (int mode = 0; mode <= 1; ++mode) {
            checkAmpProgramModel(info, mode,
                                 name + "/" + (mode == 0 ? "FREEPARAMS" : "VSPACE"));
        }
    }
    DecayInfo example(g_root + "/example/config.yml");
    for (int mode = 0; mode <= 1; ++mode) {
        checkAmpProgramModel(example, mode,
                             "example/" + std::string(mode == 0 ? "FREEPARAMS" : "VSPACE"));
    }
}

// ---------------------------------------------------------------------------
// 4c) ChainInfo 已展开字段的 fail-fast（查表解析/形状不一致显式报错）
// ---------------------------------------------------------------------------
static void test_chaininfo_expansion_fail_fast()
{
    std::printf("[case] ChainInfo expanded-field fail-fast checks\n");
    DecayInfo info(configPath("ident2"));
    const ChainInfo& ci = info.chainInfos()[0];
    CHECK_INT(static_cast<int>(ci.resonance_combos_per_jp.size()), 1);
    CHECK_INT(static_cast<int>(ci.intermediate_combs.size()), 1);

    auto expectThrow = [](const std::function<void()>& fn, const char* what) {
        ++g_checks;
        bool threw = false;
        std::string msg;
        try {
            fn();
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        if (!threw)
            failAt(__FILE__, __LINE__, "", what, "expected exception");
        else if (msg.empty())
            failAt(__FILE__, __LINE__, "", what, "empty error message");
    };

    // 1) jp_index 越界
    expectThrow(
        [&] { (void)ci.resolvedResonanceCombos(ci.intermediate_combs.size()); },
        "resolvedResonanceCombos out-of-range jp");

    // 2) 保存的 {tag,name} 无法在 intermediate_resonance_map 中解析
    {
        ChainInfo broken = ci;
        broken.resonance_combos_per_jp[0][0][0].second = "no_such_resonance";
        expectThrow([&] { (void)broken.resolvedResonanceCombos(0); },
                    "resolvedResonanceCombos unresolvable ref");
    }

    // 3) combo 长度与 intermediate_combs 不一致
    {
        ChainInfo broken = ci;
        broken.resonance_combos_per_jp[0][0].clear();
        expectThrow([&] { (void)broken.resolvedResonanceCombos(0); },
                    "resolvedResonanceCombos combo length mismatch");
    }
}

// ---------------------------------------------------------------------------
// 5) 34 个 golden 配置的通用不变量
// ---------------------------------------------------------------------------
static void checkModelInvariants(const DecayInfo& info, const std::string& label)
{
    CHECK_L(info.isValid(), label);
    CHECK_L(info.errors().empty(), label);
    // INV-01：Info 保存的已展开结果（nodes/SL/共振组合/全同组/nSigma）与独立推导一致
    checkChainInfoExpanded(info, label);
    const auto& p0 = info.parameterPlan(ctpwa::ParameterizationSpec::FREEPARAMS);
    const auto& p1 = info.parameterPlan(ctpwa::ParameterizationSpec::VSPACE);
    const auto& pr = info.profile();
    const auto& chains = info.chainInfos();
    const int n_amp = info.nAmplitudes();

    CHECK_L(&info.parameterPlan(0) == &p0, label);
    CHECK_L(&info.parameterPlan(1) == &p1, label);
    CHECK_L(&info.defaultParameterPlan() == &p0, label);
    CHECK_L(p0.spec == ctpwa::ParameterizationSpec::FREEPARAMS, label);
    CHECK_L(p1.spec == ctpwa::ParameterizationSpec::VSPACE, label);

    CHECK_INT_L(pr.n_chains, static_cast<int>(chains.size()), label);
    CHECK_INT_L(pr.n_waves, static_cast<int>(p0.blocks.size()), label);
    CHECK_INT_L(pr.n_blocks, pr.n_waves, label);
    CHECK_INT_L(pr.n_amplitudes, n_amp, label);
    CHECK_INT_L(static_cast<int>(info.amplitudeNames().size()), n_amp, label);
    CHECK_INT_L(pr.n_sl_groups, static_cast<int>(info.nSLvectors().size()), label);
    CHECK_INT_L(pr.n_sl_groups, pr.n_waves, label);
    CHECK_INT_L(pr.n_partial_waves, pr.n_sl_groups, label);
    CHECK_INT_L(pr.n_theta, p0.theta.nFree(), label);
    CHECK_INT_L(static_cast<int>(info.resonanceParamNames().size()), pr.n_theta, label);
    CHECK_STRLIST_L(info.resonanceParamNames(), p0.theta.names(), label);
    CHECK_STRLIST_L(info.paramNames(), p0.coupling.param_names, label);
    CHECK_INT_L(info.nFreeParams(), static_cast<int>(info.paramNames().size()), label);
    CHECK_INT_L(info.nFreeParams(), p0.nVector(), label);
    CHECK_INT_L(p0.nVector(), p0.coupling.nFree(), label);
    CHECK_INT_L(p0.nTheta(), p0.theta.nFree(), label);
    CHECK_INT_L(p0.nParams(), 2 * p0.nVector() + p0.nTheta(), label);
    CHECK_INT_L(static_cast<int>(p0.paramNames().size()),
                p0.nVector() + p0.nTheta(), label);
    CHECK_INT_L(static_cast<int>(p0.coupling.param_names.size()),
                p0.nVector(), label);
    CHECK_INT_L(p0.coupling.nAmps(), n_amp, label);
    CHECK_INT_L(p0.coupling.nFree(),
                p0.coupling.matrix.n_chain_free +
                    p0.coupling.matrix.n_step_free, label);
    CHECK_INT_L(static_cast<int>(p0.coupling.matrix.amp_chain.size()), n_amp, label);
    CHECK_INT_L(static_cast<int>(p0.coupling.matrix.amp_chain_ratio.size()),
                n_amp, label);
    CHECK_INT_L(static_cast<int>(p0.coupling.matrix.amp_step_params.size()),
                n_amp, label);
    CHECK_BOOL(p0.coupling.isComplexLinear(),
               p0.coupling.matrix.n_step_free == 0);
    CHECK_STR(p0.coupling.kind(), p0.coupling.isComplexLinear()
                                      ? "complex_linear"
                                      : "multiplicative_chain_x_step");
    CHECK_L(info.hasCouplingMatrix() == (n_amp > 0), label);

    // profile 的 chain×JP 计数与 ChainInfo 逐项一致
    std::vector<int> flat_sl, flat_ns;
    int chain_amp_sum = 0;
    for (const auto& ci : chains) {
        CHECK_INT_L(static_cast<int>(ci.slcombs_per_jp.size()),
                    static_cast<int>(ci.intermediate_combs.size()), label);
        CHECK_INT_L(static_cast<int>(ci.nsigma_per_jp.size()),
                    static_cast<int>(ci.intermediate_combs.size()), label);
        flat_sl.insert(flat_sl.end(), ci.slcombs_per_jp.begin(),
                       ci.slcombs_per_jp.end());
        flat_ns.insert(flat_ns.end(), ci.nsigma_per_jp.begin(),
                       ci.nsigma_per_jp.end());
        chain_amp_sum += static_cast<int>(ci.amplitude_names.size());
    }
    CHECK_INTLIST_L(pr.slcombs_per_jp, flat_sl, label);
    CHECK_INTLIST_L(pr.nsigma_per_jp, flat_ns, label);
    int sum_sl = 0, sum_ns = 0;
    for (int n : flat_sl) sum_sl += n;
    for (int n : flat_ns) sum_ns += n;
    CHECK_INT_L(pr.n_sl_total, sum_sl, label);
    CHECK_INT_L(pr.n_sigma_total, sum_ns, label);
    CHECK_INT_L(chain_amp_sum, n_amp, label);

    // block/site/nSL 与 nSLvectors 对齐
    int site = 0;
    std::vector<int> block_sl;
    std::map<int, int> next_block_in_chain;
    for (const auto& b : p0.blocks) {
        CHECK_L(b.chain_index >= 0 &&
                    b.chain_index < static_cast<int>(chains.size()), label);
        if (b.chain_index >= 0 &&
            b.chain_index < static_cast<int>(chains.size()))
            CHECK_STR(b.chain_name, chains[b.chain_index].name);
        CHECK_INT_L(b.site, site, label);
        CHECK_INT_L(next_block_in_chain[b.chain_index],
                    b.block_index_in_chain, label);
        next_block_in_chain[b.chain_index]++;
        CHECK_L(b.n_slcombs >= 0, label);
        block_sl.push_back(b.n_slcombs);
        site += b.n_slcombs;
        for (const auto& rb : b.resonances) {
            CHECK_L(!rb.name.empty(), label);
            for (int fp : rb.free_params) CHECK_L(fp >= 0, label);
        }
    }
    CHECK_INTLIST_L(info.nSLvectors(), block_sl, label);
    CHECK_INT_L(site, n_amp, label);

    // VSPACE 不重展开物理模型：theta/blocks/profile 与 FREEPARAMS 相同
    CHECK_INT_L(p1.nTheta(), p0.nTheta(), label);
    CHECK_STRLIST_L(p1.theta.names(), p0.theta.names(), label);
    CHECK_INT_L(static_cast<int>(p1.blocks.size()),
                static_cast<int>(p0.blocks.size()), label);
    CHECK_INT_L(static_cast<int>(p1.coupling.param_names.size()),
                p1.nVector(), label);
    CHECK_INT_L(p1.nParams(), 2 * p1.nVector() + p1.nTheta(), label);
    CHECK_INT_L(p1.profile.n_chains, pr.n_chains, label);
    CHECK_INT_L(p1.profile.n_waves, pr.n_waves, label);
    CHECK_INT_L(p1.profile.n_amplitudes, pr.n_amplitudes, label);
    CHECK_INTLIST_L(p1.profile.slcombs_per_jp, pr.slcombs_per_jp, label);
    CHECK_INTLIST_L(p1.profile.nsigma_per_jp, pr.nsigma_per_jp, label);
    for (std::size_t bi = 0; bi < p1.blocks.size() && bi < p0.blocks.size(); ++bi) {
        CHECK_INT_L(p1.blocks[bi].site, p0.blocks[bi].site, label);
        CHECK_INT_L(p1.blocks[bi].n_slcombs, p0.blocks[bi].n_slcombs, label);
        CHECK_INT_L(p1.blocks[bi].chain_index, p0.blocks[bi].chain_index, label);
        CHECK_INT_L(static_cast<int>(p1.blocks[bi].resonances.size()),
                    static_cast<int>(p0.blocks[bi].resonances.size()), label);
    }
    for (std::size_t si = 0; si < p1.theta.slots.size() &&
                              si < p0.theta.slots.size(); ++si) {
        CHECK_STR(p1.theta.slots[si].name, p0.theta.slots[si].name);
        CHECK_INT_L(p1.theta.slots[si].block_index,
                    p0.theta.slots[si].block_index, label);
        CHECK_INT_L(p1.theta.slots[si].resonance_index,
                    p0.theta.slots[si].resonance_index, label);
        CHECK_INT_L(p1.theta.slots[si].param_index,
                    p0.theta.slots[si].param_index, label);
        CHECK_DBL(p1.theta.slots[si].init_value, p0.theta.slots[si].init_value);
        CHECK_DBL(p1.theta.slots[si].lower, p0.theta.slots[si].lower);
        CHECK_DBL(p1.theta.slots[si].upper, p0.theta.slots[si].upper);
    }
}

static void test_golden_configs()
{
    std::printf("[case] 34 golden configs: generic model/plan invariants\n");
    const std::vector<std::string> golden = {
        "simple", "custom", "custom_q0", "custom_bw", "constraints",
        "constraints_fix", "constraints_free", "constraints_range",
        "constraints_equal", "constraints_gauss", "simple_ext", "dupjp",
        "ls_filter", "ls_filter_constrained", "simple_filtered", "ident2",
        "ident3", "ident4", "deep_4pi0", "eff", "eff2", "flatte", "interp",
        "ppbar_2pi0", "free_phsp", "hess_mult", "static_nodes", "no_trans",
        "with_trans", "with_deep_trans", "trans_multi", "trans_multi_none",
        "trans_multi_step", "trans_multi_step_none",
    };
    CHECK_INT(static_cast<int>(golden.size()), 34);
    for (const auto& name : golden) {
        DecayInfo info(configPath(name));
        checkModelInvariants(info, name);
    }
}

// ---------------------------------------------------------------------------
// 6) 无效配置：isValid=false + errors 非空（不崩、不读数据）
// ---------------------------------------------------------------------------
static void test_invalid_configs()
{
    std::printf("[case] invalid configs keep host-only errors\n");
    {
        DecayInfo info(configPath("resonance_simple"));  // 缺 Particles
        CHECK_BOOL(info.isValid(), false);
        CHECK(!info.errors().empty());
        CHECK_INT(info.nAmplitudes(), 0);
        const std::string out0 = captureStdout([&] { info.print(0); });
        CHECK(out0.find("VALID: false") != std::string::npos);
    }
    {
        DecayInfo info(configPath("custom_p33"));  // Custom >32 参数，构造期报错
        CHECK_BOOL(info.isValid(), false);
        CHECK(!info.errors().empty());
    }
}

int main(int argc, char** argv)
{
    if (argc > 1) {
        g_root = argv[1];
    } else {
        // 从 __FILE__ 推 repo root（build_and_run.sh 通常以绝对路径传入）
        std::string f = __FILE__;
        auto pos = f.find("tests/cpu_backend/");
        if (pos != std::string::npos)
            g_root = f.substr(0, pos);
        if (g_root.empty()) g_root = ".";
        if (!g_root.empty() && g_root.back() == '/') g_root.pop_back();
    }
    std::printf("[test_model_host_only] pure host model/plan tests "
                "(no torch/CUDA/Backend); root=%s\n", g_root.c_str());

    try {
        test_sl_and_model_host_helpers();
        test_simple_model_and_prints();
        test_trans_constraints_and_edge_models();
        test_custom_and_example();
        test_ampprogram_host_only_build();
        test_chaininfo_expansion_fail_fast();
        test_golden_configs();
        test_invalid_configs();
    } catch (const std::exception& e) {
        std::printf("  EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    std::printf("[test_model_host_only] checks=%d failures=%d\n", g_checks, g_fail);
    if (g_fail) {
        std::printf("[test_model_host_only] FAILED\n");
        return EXIT_FAILURE;
    }
    std::printf("[test_model_host_only] all checks passed\n");
    return EXIT_SUCCESS;
}
