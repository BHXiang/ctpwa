// tests/cpu_backend/test_precheck_plan.cpp — M1 底座修复③：显存预检改为消费 ParameterPlan
//
// 验收目标（task-18）：
//   1) early static SL release 下 keep 集来自 ParameterPlan（plan.blocks / theta
//      slots / var_equal ghosts / conjugate broadcasts），不再读原始 config 的
//      Resonances.free；
//   2) 无 fix_var 的现有配置：sl_peak_count 与旧 config-free 规则一致（不低估）；
//   3) fix_var 把所有自由参数固定后，对应 chain×JP 的静态 SL 表释放 →
//      sl_peak_count 按 plan 减少，slTableBytes 随之下降（MemoryLayout 公式不变）；
//   4) fix_var + free_var 取消固定 / 只固定部分参数：仍保留（不低估）；
//   5) plan.blocks 与 chain×JP 映射不一致时显式抛 std::runtime_error（绝不静默
//      低估保留量）；
//   6) trans / var_equal 配置（真实运行期 early=false）：全表累计不变；传入
//      early=true 时 keep 规则仍为保守 superset。
//   7) per-JP 共振组合数直接消费 ChainInfo::resonance_combos_per_jp[jp].size()
//      （INV-01：不再用 intermediate_combs × intermediate_resonance_map 乘积重算）；
//      新字段与 JP 组合数不一致或少一个组合时显式抛错。
//
// 仅需 CPU 后端可编译（host 源 + CPU shims；不读数据文件、不初始化 GPU）。
// 注意：`FitAllocationAdapter.h` 传递 include `AnalysisState.h`（torch 头），因此编译
// 需要 torch include 路径与 yaml-cpp，但**不需要链接 torch/CUDA 库**；链接需要
// EventCounts.cu + AllocLedger.cu + Backend.cpp。
// 构建/运行入口（已接入，与其它 host 单测同门禁）：
//   bash tests/cpu_backend/build_and_run.sh
// 或只跑本 target（命令见 build_and_run.sh 中 `[build] ... test_precheck_plan` 段）。

#include <FitAllocationAdapter.h>
#include <Info.cuh>
#include <MemoryLayout.h>
#include <ParameterPlan.cuh>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;

#define PRECHECK_CHECK(cond)                                               \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

#define PRECHECK_CHECK_MSG(cond, msg)                                      \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAIL %s:%d  %s\n    %s\n", __FILE__, __LINE__,  \
                        #cond, std::string(msg).c_str());                  \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

// 定位 tests/configs：优先 argv[1]，其次按 __FILE__（build_and_run 传绝对路径）、
// 再从 cwd 逐级向上找 tests/configs。
static std::filesystem::path locate_configs(int argc, char** argv)
{
    std::vector<std::filesystem::path> candidates;
    if (argc > 1) candidates.emplace_back(argv[1]);
    std::error_code ec;
    const auto src = std::filesystem::absolute(__FILE__, ec);
    if (!ec) candidates.push_back(src.parent_path() / ".." / "configs");
    auto cwd = std::filesystem::current_path(ec);
    for (int i = 0; i < 6 && !ec; ++i) {
        candidates.push_back(cwd / "tests" / "configs");
        candidates.push_back(cwd / "configs");
        if (cwd.has_parent_path()) cwd = cwd.parent_path();
        else break;
    }
    for (const auto& c : candidates) {
        const auto norm = c.lexically_normal();
        if (std::filesystem::exists(norm / "simple.yml")) return norm;
    }
    std::fprintf(stderr, "test_precheck_plan: cannot locate tests/configs\n");
    std::exit(2);
}

static ctpwa::MemoryLayout build_layout(
    const DecayInfo& info,
    const ctpwa::ParameterPlan& plan,
    bool early_sl_release,
    const std::vector<std::vector<int>>& events = {{10, 20, 0}},
    bool phsp_streamed = false)
{
    ctpwa::AmplitudeLayout geometry;
    geometry.n_amplitudes = info.nAmplitudes();
    geometry.n_polar = 1;
    geometry.float_amps = false;
    geometry.phsp_freed = phsp_streamed;
    return ctpwa::FitAllocationAdapter::buildMemoryLayout(
        geometry, info.chainInfos(), plan, events, phsp_streamed,
        early_sl_release, sizeof(ctComplex), sizeof(ctComplex),
        /*n_particles=*/3);
}

static bool throws_runtime_error(
    const std::vector<ChainInfo>& chains,
    const ctpwa::ParameterPlan& plan)
{
    try {
        (void)ctpwa::FitAllocationAdapter::planCasKeep(chains, plan);
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// 生成一个双链（chain×JP 各 1 个）测试配置：
//   decay1_R_KK   : Jpsi→eta+r1, r1→Kp+Km  （r1 的 free 参数可被 fix_var 全固定）
//   decay1_R_Keta : Jpsi→Kp+r2, r2→Km+eta  （r2 保持自由 → 最后一个 JP 被保留）
// 这样 plan 保留第一 JP 与否会直接反映在 sl_peak_count（旧 config-free 规则总是 2）。
static std::string fix_config_text(const std::string& constraints)
{
    std::string y = R"YAML(Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}

Data:
  order: [Kp, Km, eta]
  data: [dat, "/__ctpwa_precheck_missing__/data.dat"]
  phsp: [dat, "/__ctpwa_precheck_missing__/phsp.dat"]

DecayChains:
  decay1:
    Jpsi:
      - [eta, R_KK]
      - [Kp, R_Keta]
    R_KK: [Kp, Km]
    R_Keta: [Km, eta]
    intermediates:
      R_KK:
        - [J: 1, P: -1]: [r1]
      R_Keta:
        - [J: 1, P: -1]: [r2]
)YAML";
    if (!constraints.empty()) y += "\n" + constraints + "\n";
    y += R"YAML(
Resonances:
  r1:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
  r2:
    J: 1
    P: -1
    model: BWR
    parameters: [1.55, 0.15]
    free: [0, 1]
)YAML";
    return y;
}

static std::string write_text(const std::filesystem::path& dir,
                              const std::string& name,
                              const std::string& text)
{
    const auto p = dir / name;
    std::ofstream out(p);
    out << text;
    out.close();
    return p.string();
}

// ---------------------------------------------------------------------------
// 1) 无 fix_var 的现有配置：plan keep 与旧 config-free 规则一致（不低估）
// ---------------------------------------------------------------------------
static void test_no_fix_var_matches_full(const std::filesystem::path& configs)
{
    std::printf("[1] no-fix_var configs keep full SL count (plan == old config free rule)\n");
    for (const char* name : {"simple.yml", "no_trans.yml", "constraints_fix.yml",
                             "constraints_range.yml", "dupjp.yml"}) {
        DecayInfo info((configs / name).string());
        PRECHECK_CHECK_MSG(info.isValid(), std::string(name) + ": " + info.errors().front());
        if (!info.isValid()) continue;
        const auto& plan = info.parameterPlan(0);
        const auto early = build_layout(info, plan, /*early=*/true);
        const auto full = build_layout(info, plan, /*early=*/false);
        PRECHECK_CHECK_MSG(early.slPeakCount() == full.slPeakCount(),
                  std::string(name) + ": early peak " +
                      std::to_string(early.slPeakCount()) + " != full " +
                      std::to_string(full.slPeakCount()));
        PRECHECK_CHECK_MSG(early.slFullCount() == full.slFullCount(),
                  std::string(name) + ": slFullCount changed");
        PRECHECK_CHECK_MSG(early.slcombs_per_jp == info.profile().slcombs_per_jp,
                  std::string(name) + ": slcombs_per_jp != profile");
        PRECHECK_CHECK_MSG(early.nsigma_per_jp == info.profile().nsigma_per_jp,
                  std::string(name) + ": nsigma_per_jp != profile");
        PRECHECK_CHECK_MSG(early.slPeakCount() == info.profile().n_sl_total,
                  std::string(name) + ": peak != profile.n_sl_total");
    }
}

// ---------------------------------------------------------------------------
// 2) fix_var 全固定 → 对应 chain×JP 释放（旧 config-free 规则会保留）
// ---------------------------------------------------------------------------
static void test_fix_var_full_vs_partial(const std::filesystem::path& tmpdir)
{
    std::printf("[2] fix_var/free_var: keep decision comes from ParameterPlan\n");
    const auto p_fix = write_text(
        tmpdir, "fix_all.yml",
        fix_config_text("Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}"));
    const auto p_partial = write_text(
        tmpdir, "fix_partial.yml",
        fix_config_text("Constraints:\n  fix_var: {r1_mass: 1.66}"));
    const auto p_freevar = write_text(
        tmpdir, "fix_freevar.yml",
        fix_config_text("Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}\n"
                        "  free_var: [r1_mass]"));
    const auto p_nofix = write_text(tmpdir, "no_fix.yml", fix_config_text(""));

    // ---- fix_var 全固定 r1：两个 chain×JP 中只有第二个保留 ----
    {
        DecayInfo info(p_fix);
        PRECHECK_CHECK_MSG(info.isValid(), "fix_all invalid: " + info.errors().front());
        const auto& chains = info.chainInfos();
        PRECHECK_CHECK(chains.size() == 2);
        if (chains.size() == 2) {
            PRECHECK_CHECK(chains[0].name.find("R_KK") != std::string::npos);
            PRECHECK_CHECK(chains[1].name.find("R_Keta") != std::string::npos);
        }
        const auto& plan = info.parameterPlan(0);
        // r1 的 mass/width 均被 fix_var 固定 → plan 只保留 r2 两个槽。
        PRECHECK_CHECK(plan.theta.names() ==
              (std::vector<std::string>{"r2_mass", "r2_width"}));

        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(chains, plan);
        PRECHECK_CHECK_MSG(keep == std::vector<bool>({false, true}),
                  "fix_all keep 应为 {false,true}（r1 已无自由参数，不低估也不多留）");

        const auto early = build_layout(info, plan, /*early=*/true);
        const auto full = build_layout(info, plan, /*early=*/false);
        PRECHECK_CHECK(early.slcombs_per_jp == std::vector<int>({1, 1}));
        PRECHECK_CHECK(early.nsigma_per_jp == std::vector<int>({1, 1}));
        PRECHECK_CHECK(full.slFullCount() == 2);
        PRECHECK_CHECK(full.slPeakCount() == 2);
        // 旧 config-free 规则：r1/r2 都在 config 声明 free → 两个 JP 都保留，peak=2。
        // 新 plan 规则：JP0 不保留、JP1 保留 → peak = max(rows0, rows1) = 1。
        PRECHECK_CHECK_MSG(early.slPeakCount() == 1,
                  "fix_all early peak 应为 1（旧 config-free 规则为 2），实际 " +
                      std::to_string(early.slPeakCount()));
        PRECHECK_CHECK(early.slPeakCount() < full.slPeakCount());
        // MemoryLayout 公式未变：A 表字节数与 peak 无关；SL 表按 slPeakCount 线性缩放。
        PRECHECK_CHECK(early.residentEvents(0) == 30);
        PRECHECK_CHECK(early.amplitudeBytes(0) == full.amplitudeBytes(0));
        PRECHECK_CHECK(early.slTableBytes(0) == (std::size_t)30 * 1 * 1 * 16);
        PRECHECK_CHECK(full.slTableBytes(0) == (std::size_t)30 * 1 * 2 * 16);
        PRECHECK_CHECK(early.slTableBytes(0) < full.slTableBytes(0));
    }

    // ---- 仅固定 r1_mass：r1_width 仍自由 → 不低估，两个 JP 都保留 ----
    {
        DecayInfo info(p_partial);
        PRECHECK_CHECK_MSG(info.isValid(), "fix_partial invalid: " + info.errors().front());
        const auto& plan = info.parameterPlan(0);
        PRECHECK_CHECK(plan.theta.names() ==
              (std::vector<std::string>{"r1_width", "r2_mass", "r2_width"}));
        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
        PRECHECK_CHECK_MSG(keep == std::vector<bool>({true, true}),
                  "fix_partial keep 应为 {true,true}（r1_width 仍自由）");
        const auto early = build_layout(info, plan, true);
        PRECHECK_CHECK(early.slPeakCount() == 2);
    }

    // ---- fix_var 全固定 + free_var 取消 r1_mass：r1_mass 仍自由 → 保留 ----
    {
        DecayInfo info(p_freevar);
        PRECHECK_CHECK_MSG(info.isValid(), "fix_freevar invalid: " + info.errors().front());
        const auto& plan = info.parameterPlan(0);
        PRECHECK_CHECK(plan.theta.names() ==
              (std::vector<std::string>{"r1_mass", "r2_mass", "r2_width"}));
        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
        PRECHECK_CHECK_MSG(keep == std::vector<bool>({true, true}),
                  "fix_freevar keep 应为 {true,true}（free_var 取消固定后仍自由）");
        const auto early = build_layout(info, plan, true);
        PRECHECK_CHECK(early.slPeakCount() == 2);
    }

    // ---- 无 fix_var：与旧 config-free 规则一致（peak=2）----
    {
        DecayInfo info(p_nofix);
        PRECHECK_CHECK_MSG(info.isValid(), "no_fix invalid: " + info.errors().front());
        const auto& plan = info.parameterPlan(0);
        PRECHECK_CHECK(plan.theta.names() ==
              (std::vector<std::string>{"r1_mass", "r1_width", "r2_mass", "r2_width"}));
        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
        PRECHECK_CHECK_MSG(keep == std::vector<bool>({true, true}),
                  "no_fix keep 应为 {true,true}");
        const auto early = build_layout(info, plan, true);
        PRECHECK_CHECK(early.slPeakCount() == 2);
    }
}

// ---------------------------------------------------------------------------
// 3) plan / chain×JP 映射不一致：显式失败（不静默低估）
// ---------------------------------------------------------------------------
static void test_plan_mapping_fail_fast(const std::filesystem::path& configs,
                                        const std::filesystem::path& tmpdir)
{
    std::printf("[3] plan/chain mapping mismatch fails fast\n");
    DecayInfo no_trans((configs / "no_trans.yml").string());
    PRECHECK_CHECK(no_trans.isValid());
    const auto& chains = no_trans.chainInfos();
    const auto& plan = no_trans.parameterPlan(0);

    // 空 plan：expected_blocks=3 vs plan.blocks=0 → 抛错。
    {
        ctpwa::ParameterPlan empty;
        PRECHECK_CHECK(throws_runtime_error(chains, empty));
        // early=false 时不需要 plan（保持原全表累计路径，不因 plan 缺失失败）。
        const auto full = build_layout(no_trans, empty, /*early=*/false);
        PRECHECK_CHECK(full.slPeakCount() == full.slFullCount());
    }

    // 另一配置的 plan：blocks 数/内容不匹配 → 抛错。
    {
        DecayInfo simple((configs / "simple.yml").string());
        PRECHECK_CHECK(simple.isValid());
        PRECHECK_CHECK(throws_runtime_error(chains, simple.parameterPlan(0)));
    }

    // block.site 与 chain×JP 遍历不一致 → 抛错。
    {
        ctpwa::ParameterPlan bad = plan;
        PRECHECK_CHECK(!bad.blocks.empty());
        if (!bad.blocks.empty()) {
            bad.blocks[0].site += 1;
            PRECHECK_CHECK(throws_runtime_error(chains, bad));
        }
    }

    // 生成的 fix 配置（2 blocks）配 no_trans 的 plan（6 blocks）→ 抛错。
    {
        const auto p = write_text(
            tmpdir, "mismatch.yml",
            fix_config_text("Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}"));
        DecayInfo fix_info(p);
        PRECHECK_CHECK(fix_info.isValid());
        PRECHECK_CHECK(throws_runtime_error(fix_info.chainInfos(), plan));
    }

    // ChainInfo::resonance_combos_per_jp 与 intermediate_combs 不对齐 → 抛错
    // （不再回退到 intermediate_combs × intermediate_resonance_map 乘积重算）。
    {
        auto bad_chains = chains;
        PRECHECK_CHECK(!bad_chains.empty());
        if (!bad_chains.empty()) {
            bad_chains[0].resonance_combos_per_jp.clear();
            PRECHECK_CHECK(throws_runtime_error(bad_chains, plan));
        }
    }
    // 少一个已展开共振组合 → expected_blocks 与 plan.blocks 不一致 → 抛错；
    // 证明 planCasKeep 的 per-JP block 数来自 resonance_combos_per_jp 而非重算。
    {
        auto bad_chains = chains;
        if (!bad_chains.empty() &&
            !bad_chains[0].resonance_combos_per_jp.empty() &&
            !bad_chains[0].resonance_combos_per_jp[0].empty()) {
            bad_chains[0].resonance_combos_per_jp[0].pop_back();
            PRECHECK_CHECK(throws_runtime_error(bad_chains, plan));
        }
    }
}

// ---------------------------------------------------------------------------
// 4) trans / var_equal：真实运行期 early=false 全表不变；early=true 为保守 superset
// ---------------------------------------------------------------------------
static void test_trans_and_var_equal(const std::filesystem::path& configs)
{
    std::printf("[4] trans/var_equal configs: early=false unchanged; keep is conservative superset\n");
    // with_trans / constraints_equal 的 keep 集可逐项预期。
    {
        DecayInfo info((configs / "with_trans.yml").string());
        PRECHECK_CHECK(info.isValid());
        const auto& plan = info.parameterPlan(0);
        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
        PRECHECK_CHECK_MSG(keep == std::vector<bool>({true, true, true}),
                  "with_trans: R_KK(phi1680 自由)+两条 R_Keta(K1_1410 自由) 都应保留");
        const auto early = build_layout(info, plan, true);
        const auto full = build_layout(info, plan, false);
        PRECHECK_CHECK(full.slFullCount() == 3 && full.slPeakCount() == 3);
        PRECHECK_CHECK(early.slPeakCount() == 3);
    }
    {
        DecayInfo info((configs / "constraints_equal.yml").string());
        PRECHECK_CHECK(info.isValid());
        const auto& plan = info.parameterPlan(0);
        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
        PRECHECK_CHECK_MSG(keep == std::vector<bool>({true}),
                  "constraints_equal: r1/r2 共享参数（var_equal ghost）→ 保留");
        const auto early = build_layout(info, plan, true);
        const auto full = build_layout(info, plan, false);
        PRECHECK_CHECK(full.slFullCount() == 1 && full.slPeakCount() == 1);
        PRECHECK_CHECK(early.slPeakCount() == 1);
    }
    // 多 JP / 多链 trans 配置：只断言运行期路径（early=false）全表不变，且
    // early=true 不抛错、keep 数与 chain×JP 数一致。
    for (const char* name : {"trans_multi.yml", "with_deep_trans.yml"}) {
        DecayInfo info((configs / name).string());
        PRECHECK_CHECK_MSG(info.isValid(), std::string(name) + ": invalid");
        if (!info.isValid()) continue;
        const auto& plan = info.parameterPlan(0);
        const auto full = build_layout(info, plan, /*early=*/false);
        PRECHECK_CHECK_MSG(full.slFullCount() == full.slPeakCount(),
                  std::string(name) + ": early=false 应保持全表累计");
        PRECHECK_CHECK_MSG(full.slFullCount() == info.profile().n_sl_total,
                  std::string(name) + ": full != profile.n_sl_total");
        const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
        PRECHECK_CHECK_MSG(static_cast<int>(keep.size()) ==
                      static_cast<int>(info.profile().slcombs_per_jp.size()),
                  std::string(name) + ": keep 数应等于 chain×JP 数");
        const auto early = build_layout(info, plan, /*early=*/true);
        // 保守 superset：early peak 不得小于按同一 formula 由 plan keep 推导的峰值，
        // 且不得超过全表（sum kept rows ≤ full）。
        const auto& sl = info.profile().slcombs_per_jp;
        const auto& ns = info.profile().nsigma_per_jp;
        int total = 0, retained = 0;
        for (std::size_t i = 0; i < sl.size(); ++i) {
            const int rows = sl[i] * ns[i];
            total = std::max(total, retained + rows);
            if (keep[i]) retained += rows;
        }
        PRECHECK_CHECK_MSG(early.slPeakCount() == total,
                  std::string(name) + ": early peak != plan keep formula");
        PRECHECK_CHECK(early.slPeakCount() <= full.slPeakCount());
    }
}

// ---------------------------------------------------------------------------
// 5) example/config.yml（K1_1410 / R_Keta 物理恢复）：keep 集与 full 一致
// ---------------------------------------------------------------------------
static void test_example_config(const std::filesystem::path& configs)
{
    std::printf("[5] example/config.yml: R_Keta (K1_1410) chains retained\n");
    const auto tests_dir = configs.parent_path();
    std::filesystem::path example = tests_dir.parent_path() / "example" / "config.yml";
    if (!std::filesystem::exists(example))
        example = tests_dir / "example" / "config.yml";
    if (!std::filesystem::exists(example)) {
        std::printf("  (skip: example/config.yml not found)\n");
        return;
    }
    DecayInfo info(example.string());
    PRECHECK_CHECK_MSG(info.isValid(), "example/config.yml 应有效");
    if (!info.isValid()) return;
    const auto& plan = info.parameterPlan(0);
    const auto keep = ctpwa::FitAllocationAdapter::planCasKeep(info.chainInfos(), plan);
    // R_KK[1-]（rho1700 自由）、R_KK[0+]（f0_980 自由）、R_Keta_0/_1
    // （K1_1410 自由：owner 槽 + trans 伙伴广播）、R_pipi（rho_770 自由）→ 全保留。
    PRECHECK_CHECK_MSG(keep == std::vector<bool>({true, true, true, true, true}),
              "example: 所有 chain×JP 应保留（含 R_Keta 两条链）");
    const auto early = build_layout(info, plan, true);
    const auto full = build_layout(info, plan, false);
    PRECHECK_CHECK(early.slcombs_per_jp == info.profile().slcombs_per_jp);
    PRECHECK_CHECK(early.nsigma_per_jp == info.profile().nsigma_per_jp);
    PRECHECK_CHECK(early.slFullCount() == 4);   // 1 + 0 + 1 + 1 + 1（f0_980 JP 无 SL 组合）
    PRECHECK_CHECK(early.slPeakCount() == 4);
    PRECHECK_CHECK(full.slPeakCount() == 4);
}

int main(int argc, char** argv)
{
    const auto configs = locate_configs(argc, argv);
    const auto tmpdir = std::filesystem::temp_directory_path() /
        ("ctpwa_precheck_plan_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(tmpdir);
    std::printf("configs: %s\ntmpdir: %s\n", configs.string().c_str(),
                tmpdir.string().c_str());

    test_no_fix_var_matches_full(configs);
    test_fix_var_full_vs_partial(tmpdir);
    test_plan_mapping_fail_fast(configs, tmpdir);
    test_trans_and_var_equal(configs);
    test_example_config(configs);

    std::error_code ec;
    std::filesystem::remove_all(tmpdir, ec);

    if (g_fail == 0) {
        std::printf("all precheck plan tests passed\n");
        return 0;
    }
    std::printf("%d check(s) failed\n", g_fail);
    return 1;
}
