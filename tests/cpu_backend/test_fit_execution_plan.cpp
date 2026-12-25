// tests/cpu_backend/test_fit_execution_plan.cpp — Phase 2C / G2C 纯 host 计划层测试
//
// 覆盖（不依赖 torch / CUDA / GPU / 数据文件；只链接纯 host 源 + CPU Backend）：
//   1) RuntimeSpec v2：mode/streaming/event_layout、resolveRuntimeSpec（Batch/ToyMC
//      单设备限制、FitResident 多设备/精度映射、非法组合 fail-fast）；
//   2) Batch/ToyMC 计划独立构建（buildBatchExecutionPlan）与 Fit 计划互斥 fail-fast；
//   3) Fit 计划公式：resident A（exact）、SL 峰值、Gram（placement 到 primary）、
//      runtime cache、NLL/Hessian 持久+瞬态/Output 分块+全量 workspace、batch A、
//      单 scan 上下文 runtime cache breakdown、Gram 构建工作区、weights/theta、
//      v2.2 batch API 缓存（懒建/仅 device0/事件分块 cap）、offset cache 始终计入、
//      冻结 ExecutionPolicy、分块策略与 env 覆盖、19 regions 顺序/exact、总字节自洽；
//   4) 2 卡 / 3 卡 fake layout 的事件拆分与放置（primary/gram 不在 0 号卡）；
//   5) SL keep 规则（等价旧 planCasKeep）：no-fix_var=全表、fix_var 全固定/部分固定/
//      free_var、with_trans/constraints_equal/trans_multi/with_deep_trans/example；
//   6) 非法 layout / mode / n_gpus 不一致 / event_layout 不一致 / CTPWA_JIT=1 fail-fast；
//   7) MemoryLedger：exact 必须相等、budget 不得超、未记录 exact 抛错、未知 region 抛错；
//   8) B3/DeviceManager：evaluate_plan_capacity 的 OK/WARN/FAIL、free_memory_known=false
//      或 free==0 必须显式 FAIL 且回退 total_memory 永不发生；旧 checkCapacity 不回退；
//      CTPWA_SKIP_MEM_CHECK 语义：只有已知容量不足 skip_allowed=true，未知/查询失败
//      /缺设备一律 skip_allowed=false 且 capacity_skip_allowed()=false。
//
// 构建/运行：bash tests/cpu_backend/build_and_run.sh --pure-host-only 或全量
//（target: test_fit_execution_plan）。

#include <Backend.h>
#include <DeviceManager.cuh>
#include <Info.cuh>
#include <runtime/AmpProgram.h>
#include <runtime/ExecutionPlan.h>
#include <runtime/MemoryLedger.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

static int g_fail = 0;

#define PLAN_CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);  \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

#define PLAN_CHECK_MSG(cond, msg)                                               \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAIL %s:%d  %s\n    %s\n", __FILE__, __LINE__,  \
                        #cond, std::string(msg).c_str());                  \
            ++g_fail;                                                      \
        }                                                                  \
    } while (0)

namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------

bool throws_runtime_error(const std::function<void()>& fn)
{
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    } catch (...) {
    }
    return false;
}

fs::path locate_configs(int argc, char** argv)
{
    std::vector<fs::path> candidates;
    if (argc > 1) candidates.emplace_back(argv[1]);
    std::error_code ec;
    const auto src = fs::absolute(__FILE__, ec);
    if (!ec) candidates.push_back(src.parent_path() / ".." / "configs");
    auto cwd = fs::current_path(ec);
    for (int i = 0; i < 6 && !ec; ++i) {
        candidates.push_back(cwd / "tests" / "configs");
        candidates.push_back(cwd / "configs");
        if (cwd.has_parent_path()) cwd = cwd.parent_path();
        else break;
    }
    for (const auto& c : candidates) {
        const auto norm = c.lexically_normal();
        if (fs::exists(norm / "simple.yml")) return norm;
    }
    std::fprintf(stderr, "test_fit_execution_plan: cannot locate tests/configs\n");
    std::exit(2);
}

std::string write_text(const fs::path& dir, const std::string& name,
                       const std::string& text)
{
    const auto p = dir / name;
    std::ofstream out(p);
    out << text;
    out.close();
    return p.string();
}

std::shared_ptr<const ctpwa::AmpProgram> build_program(const std::string& cfg,
                                                       std::string* err = nullptr)
{
    try {
        DecayInfo info(cfg);
        if (!info.isValid()) {
            if (err) *err = info.errors().empty() ? "invalid DecayInfo" : info.errors()[0];
            return nullptr;
        }
        return ctpwa::AmpProgram::build(info, info.parameterPlan(0));
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return nullptr;
    }
}

ctpwa::RuntimePrecision parse_precision(const std::string& s)
{
    ctpwa::RuntimePrecision p = ctpwa::RuntimePrecision::AUTO;
    if (!ctpwa::runtimePrecisionFromString(s, &p))
        throw std::runtime_error("bad precision in test: " + s);
    return p;
}

ctpwa::RuntimeSpec make_fit_spec(int n_gpus = 1, int primary = 0,
                                 bool streaming = false,
                                 const std::string& precision = "auto")
{
    ctpwa::RuntimeSpec s;
    s.backend = ctpwa::RuntimeBackend::AUTO;
    s.precision = parse_precision(precision);
    s.device = primary;
    s.n_gpus = n_gpus;
    s.batch_size = 0;
    s.mode = ctpwa::RuntimeMode::FitResident;
    s.streaming = streaming;
    return s;
}

ctpwa::RuntimeEventLayout make_layout(const ctpwa::AmpProgram& prog,
                                      const std::vector<std::vector<int>>& events,
                                      bool streaming = false)
{
    return ctpwa::makeRuntimeEventLayout(events, prog.nPolarizations(),
                                         prog.nAmplitudes(), streaming);
}

const ctpwa::RegionBudget* find_region(const ctpwa::GpuMemoryPlan& gpu,
                                       const std::string& name)
{
    for (const auto& r : gpu.regions)
        if (r.name == name) return &r;
    return nullptr;
}

void check_plan_invariants(const ctpwa::FitExecutionPlan& p, const char* ctx)
{
    PLAN_CHECK_MSG(p.per_gpu.size() == static_cast<std::size_t>(p.n_gpus), ctx);
    PLAN_CHECK_MSG(p.primary_device == p.gram_device, ctx);
    PLAN_CHECK_MSG(p.primary_device >= 0 && p.primary_device < p.n_gpus, ctx);
    std::size_t sum = 0;
    for (int g = 0; g < p.n_gpus; ++g) {
        const auto& gpu = p.per_gpu[static_cast<std::size_t>(g)];
        PLAN_CHECK_MSG(gpu.device == g, ctx);
        std::size_t rsum = 0;
        for (const auto& r : gpu.regions) rsum += r.bytes;
        PLAN_CHECK_MSG(rsum == gpu.total_bytes(), ctx);
        PLAN_CHECK_MSG(find_region(gpu, "resident_a") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "sl_table_peak") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "runtime_cache") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "nll_workspace") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "hessian_workspace") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "hessian_transient") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "output_workspace") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "output_full") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "batch_a") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "scan_workspace") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "scan_runtime_cache") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "batch_api_cache") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "gram") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "gram_double") != nullptr, ctx);
        PLAN_CHECK_MSG(find_region(gpu, "gram_workspace") != nullptr, ctx);
        PLAN_CHECK_MSG(gpu.regions.size() == 19, ctx);
        {
            static const char* const kNames[19] = {
                "resident_a", "sl_table_peak", "sl_table_aux", "sl_scratch_peak",
                "runtime_cache", "nll_workspace", "hessian_workspace",
                "hessian_transient", "output_workspace", "output_full",
                "batch_a", "scan_workspace", "scan_runtime_cache",
                "batch_api_cache", "gram", "gram_double", "gram_workspace",
                "input_weights", "theta"};
            for (std::size_t ri = 0; ri < gpu.regions.size() && ri < 19; ++ri)
                PLAN_CHECK_MSG(gpu.regions[ri].name == kNames[ri], ctx);
        }
        PLAN_CHECK_MSG(gpu.batch_api_max_events == p.batch_api_max_events, ctx);
        const auto* ra = find_region(gpu, "resident_a");
        PLAN_CHECK_MSG(ra && ra->exact, ctx);
        for (const auto& r : gpu.regions) {
            if (r.name != "resident_a") PLAN_CHECK_MSG(!r.exact, ctx);
        }
        sum += gpu.total_bytes();
    }
    PLAN_CHECK_MSG(sum == p.total_bytes(), ctx);
}

// 与生产实现独立复算：batch_a 的每卡事件上限（max(ceil(scan/n_gpus),
// min(phsp_stream, nPhsp))）；scan_workspace 用 raw batch_scan_events。
int expected_scan_per_gpu(int batch_scan_events, int n_gpus)
{
    return batch_scan_events > 0
               ? std::max(1, (batch_scan_events + n_gpus - 1) / n_gpus)
               : 0;
}

std::size_t expected_hessian_bytes(int n_amp, int n_theta, std::size_t complex_elem)
{
    const std::size_t P = static_cast<std::size_t>(n_theta);
    const std::size_t na = static_cast<std::size_t>(n_amp);
    // 固定部分（vv 块）：quad_vec + quad_pr/pi + grad_vec；n_theta==0 时仍分配。
    std::size_t total = na * complex_elem + 16 + 2 * na * 8;
    if (n_theta <= 0) return total;
    total += P * P * 8 + 2 * na * P * 8 + 2 * na * P * 8 + 2 * na * 8 + 8 +
             P * 8 + P * P * 8 + 24 * na;
    return total;
}

// ---- v2.1 新 region 的独立复算（与 ExecutionPlan.cu 公式同口径；CPU double）----
struct OutputExpected {
    std::size_t result_final = 0, result_partial = 0, momenta = 0;
    std::size_t interf_total = 0, interf_partial = 0, interf_pairs = 0;
    std::size_t interf_upcast = 0, misc = 0, full = 0;
};

OutputExpected expected_output_full(const ctpwa::FitExecutionPlan& p,
                                    const ctpwa::GpuMemoryPlan& gpu,
                                    int n_total)
{
    const std::size_t ph = static_cast<std::size_t>(std::max(0, gpu.n_phsp));
    const std::size_t tot = static_cast<std::size_t>(std::max(0, n_total));
    const std::size_t np = static_cast<std::size_t>(std::max(0, p.n_polar));
    const std::size_t na = static_cast<std::size_t>(std::max(0, p.n_amplitudes));
    const std::size_t npart = static_cast<std::size_t>(std::max(1, p.n_partials));
    const std::size_t npairs = npart > 1 ? npart * (npart - 1) / 2 : 0;
    OutputExpected o;
    o.result_final = ph * 8;
    o.result_partial = ph * npart * 8;
    o.momenta = tot * static_cast<std::size_t>(p.n_config_particles) * 32;
    o.interf_total = ph * 8;
    o.interf_partial = ph * npart * 8;
    o.interf_pairs = ph * npairs * 8;
    o.interf_upcast = (p.resolved.float_amps && !ctIsFloatComplex)
                          ? ph * np * na * 16
                          : 0;
    o.misc = npart * 8 + npairs * 4 + na * 32 + 80;
    o.full = std::max(o.result_final + o.result_partial + o.momenta,
                      o.interf_total + o.interf_partial + o.interf_pairs +
                          o.interf_upcast) +
             o.misc;
    return o;
}

struct GramExpected {
    std::size_t resident = 0, stream = 0, total = 0;
};

GramExpected expected_gram_workspace(const ctpwa::FitExecutionPlan& p,
                                     const ctpwa::GpuMemoryPlan& gpu,
                                     bool is_gram_device)
{
    const std::size_t na = static_cast<std::size_t>(std::max(0, p.n_amplitudes));
    const std::size_t np = static_cast<std::size_t>(std::max(0, p.n_polar));
    const std::size_t matrix = na * na * 16;
    const int nph = std::max(0, gpu.n_phsp);
    const std::size_t chunk_res = static_cast<std::size_t>(
        std::min(p.phsp_gram_batch_events, nph));
    const std::size_t part = (na == 1) ? 2u * 256u * 8u : 0u;
    const std::size_t peer_res = is_gram_device ? matrix : 0u;
    const std::size_t peer_str = is_gram_device ? 2u * matrix : 0u;
    const std::size_t chunk_str = static_cast<std::size_t>(
        std::min(p.phsp_stream_batch_events, nph));
    GramExpected g;
    g.resident = chunk_res * np * na * 16 + matrix + part + peer_res;
    const std::size_t upcast =
        (p.resolved.float_amps && !ctIsFloatComplex) ? chunk_str * np * na * 16 : 0;
    g.stream = upcast + chunk_str * np * na * 16 + matrix +
               chunk_str * np * na * 16 + matrix + peer_str;
    g.total = std::max(g.resident, g.stream);
    return g;
}

struct HessTransientExpected {
    std::size_t segment = 0, unified = 0, total = 0;
};

HessTransientExpected expected_hessian_transient(
    const ctpwa::FitExecutionPlan& p, const ctpwa::GpuMemoryPlan& gpu,
    bool is_primary)
{
    const std::size_t a = static_cast<std::size_t>(std::max(0, p.n_amplitudes));
    const std::size_t pol = static_cast<std::size_t>(std::max(0, p.n_polar));
    const std::size_t P = static_cast<std::size_t>(std::max(0, p.n_theta));
    const std::size_t ext = a + P;
    const bool hybrid = p.resolved.float_amps && !ctIsFloatComplex;
    const std::size_t vv_hess = (2 * ext) * (2 * ext) * 8;
    const std::size_t vv_total = (is_primary ? 2u : 1u) * vv_hess;
    const std::size_t hess_out = (2 * a + P) * (2 * a + P) * 8;
    const int n_seg = std::max(0, std::max(gpu.n_data, gpu.n_bkg));
    const std::size_t sc = static_cast<std::size_t>(
        std::min(p.hessian_segment_chunk_events, n_seg));
    const std::size_t fast =
        2 * sc * pol * a * 16 + sc * pol * 16 + sc * 8 + 2 * a * a * 16;
    const std::size_t fallback = sc * a * a * 16 + sc * 4 * a * a * 8;
    const std::size_t seg_upcast = hybrid ? sc * pol * a * 16 : 0;
    const std::size_t seg_misc = 4096 + 2 * ext * 16 + hess_out;
    HessTransientExpected out;
    const bool fast_ok = p.policy.hess_fast && p.n_polar >= 2 && p.n_polar <= 10;
    out.segment = vv_total + seg_upcast + (fast_ok ? fast : fallback) +
                  static_cast<std::size_t>(n_seg) * 8 + seg_misc;
    if (p.n_theta > 0) {
        auto call = [&](int n_ev, bool db) -> std::size_t {
            const int ch_i =
                std::min(p.hessian_unified_chunk_events, std::max(0, n_ev));
            if (ch_i <= 0) return 0;
            const std::size_t ch = static_cast<std::size_t>(ch_i);
            std::size_t bytes = (hybrid ? ch * pol * a * 16 : 0) +
                                ch * (2 * pol + 1) * 8 +
                                ch * (p.hessian_uh_sum_nt * 8 +
                                      p.hessian_uh_sum_nt_pol * 16 +
                                      p.hessian_uh_sum_nsl_npr_nsigma * 16) +
                                4 * p.hessian_uh_sum_nt +
                                8 * p.hessian_uh_sum_nres;
            if (!is_primary)
                bytes += 2 * P * P * 8 + (2 * a * P * 2 + P + 2 * a) * 8 + 16;
            if (db)
                bytes += static_cast<std::size_t>(std::max(0, n_ev)) * 8;
            return bytes;
        };
        const std::size_t db_call = call(gpu.n_data + gpu.n_bkg, true);
        const std::size_t phsp_call = call(gpu.n_phsp, false);
        std::size_t peer = 0;
        if (is_primary && p.n_gpus > 1)
            peer = std::max({P * P, 2 * a * P, 2 * a, P, std::size_t{1}}) * 8;
        // uh_misc：4096 + ext*40 + hessian_output（返回 hessian/hess_fit）+
        // res_hess(P²*8) + peer_scratch（primary 多卡）。
        out.unified = std::max(db_call, phsp_call) + 4096 + ext * 40 + hess_out +
                      P * P * 8 + peer;
    }
    out.total = std::max(out.segment, out.unified);
    return out;
}

// ---- v2.2 batch API 缓存 / offset cache 独立复算（与 ExecutionPlan.cu 同口径）----
std::size_t align256_test(std::size_t bytes)
{
    return (bytes + 255u) & ~static_cast<std::size_t>(255u);
}

std::size_t expected_cas_aux_bytes(const ctpwa::AmpProgram& prog, int n_ev)
{
    const auto& final_order = prog.finalStateOrder();
    const std::size_t pol_map = prog.polarizationMap().size();
    const int n_polar_total = prog.nPolarizationsTotal();
    std::size_t aux = 0;
    for (const auto& c : prog.chains()) {
        std::set<std::string> parts(final_order.begin(), final_order.end());
        for (const auto& node : c.nodes) {
            parts.insert(node.mother);
            parts.insert(node.daug1);
            parts.insert(node.daug2);
        }
        const std::size_t n_particles = parts.size();
        std::size_t sl_slots = 0;
        for (const auto& combo : c.sl_combinations) sl_slots += combo.size();
        if (n_ev > 0) {
            aux += static_cast<std::size_t>(c.n_sigma) *
                   static_cast<std::size_t>(n_ev) * n_particles * 32u;
            aux += static_cast<std::size_t>(c.n_sigma) * 16u;
        }
        aux += static_cast<std::size_t>(c.nodes.size()) * 64u;
        aux += sl_slots * 8u;
        if (pol_map > 0)
            aux += pol_map * 4u;
        else if (n_polar_total > 1)
            aux += static_cast<std::size_t>(n_polar_total) * 4u;
        if (c.n_sigma > 1) {
            aux += static_cast<std::size_t>(c.n_sigma) * 8u;
            aux += static_cast<std::size_t>(c.n_sigma) * 16u;
        }
    }
    return aux;
}

std::size_t expected_scratch_per_sl(const ctpwa::AmpProgramChain& chain)
{
    std::vector<std::string> labels;
    std::vector<std::size_t> shapes;
    std::size_t scratch = 0;
    for (std::size_t ni = 0; ni < chain.nodes.size(); ++ni) {
        const auto& node = chain.nodes[ni];
        const auto& jv = node.amp.getJValues();
        const int dj = std::max(1, jv[0]);
        const int dj1 = std::max(1, jv[1]);
        const int dj2 = std::max(1, jv[2]);
        const std::size_t amp_size =
            static_cast<std::size_t>(dj) * dj1 * dj2;
        const int max_dim = std::max(dj1, dj2);
        const std::size_t transient =
            2 * amp_size + static_cast<std::size_t>(dj1) * dj1 +
            static_cast<std::size_t>(dj2) * dj2 +
            2 * static_cast<std::size_t>(max_dim) * max_dim;
        scratch += amp_size + transient;
        if (ni == 0) {
            labels = {node.mother, node.daug1, node.daug2};
            shapes = {static_cast<std::size_t>(dj),
                      static_cast<std::size_t>(dj1),
                      static_cast<std::size_t>(dj2)};
            continue;
        }
        std::size_t contract_index = labels.size();
        for (std::size_t j = 0; j < labels.size(); ++j)
            if (labels[j] == node.mother) {
                contract_index = j;
                break;
            }
        if (contract_index == labels.size()) return scratch;
        std::size_t out_shape = 1;
        for (std::size_t j = 0; j < shapes.size(); ++j)
            if (j != contract_index) out_shape *= shapes[j];
        out_shape *= static_cast<std::size_t>(dj1) * dj2;
        scratch += out_shape;
        labels.erase(labels.begin() + static_cast<std::ptrdiff_t>(contract_index));
        shapes.erase(shapes.begin() + static_cast<std::ptrdiff_t>(contract_index));
        labels.push_back(node.daug1);
        shapes.push_back(static_cast<std::size_t>(dj1));
        labels.push_back(node.daug2);
        shapes.push_back(static_cast<std::size_t>(dj2));
    }
    return scratch;
}

std::size_t expected_sl_scratch_bytes(const ctpwa::AmpProgram& prog, int n_ev,
                                      std::uint64_t sl_batch_bytes)
{
    if (n_ev <= 0) return 0;
    const std::size_t cap = static_cast<std::size_t>(sl_batch_bytes);
    std::size_t peak = 0;
    for (const auto& c : prog.chains()) {
        const std::size_t sps = expected_scratch_per_sl(c);
        int bs = 1000000;
        if (sps > 0) {
            const std::size_t per_batch = static_cast<std::size_t>(bs) * sps * 16u;
            if (per_batch > cap)
                bs = static_cast<int>(
                    std::max<std::size_t>(1, cap / (sps * 16u)));
        }
        const int nb = std::min(n_ev, bs);
        const std::size_t bytes =
            static_cast<std::size_t>(nb) * sps * 16u +
            3u * static_cast<std::size_t>(c.nodes.size()) * 4u;
        peak = std::max(peak, bytes);
    }
    return peak;
}

std::size_t expected_batch_api_workspace_bytes(const ctpwa::FitExecutionPlan& p,
                                                int n_ev)
{
    const std::size_t n = static_cast<std::size_t>(std::max(0, n_ev));
    const std::size_t cpx = ctIsFloatComplex ? 8u : 16u;
    const bool up = p.resolved.float_amps && !ctIsFloatComplex;
    const std::size_t theta =
        align256_test(static_cast<std::size_t>(std::max(0, p.n_theta)) * 8u);
    const std::size_t vec =
        align256_test(static_cast<std::size_t>(p.n_amplitudes) * cpx);
    const std::size_t upc =
        up ? align256_test(n * static_cast<std::size_t>(p.n_polar) *
                           static_cast<std::size_t>(p.n_amplitudes) * cpx)
           : 0u;
    return theta + vec + upc;
}

// 校验 batch API 计划字段：expect_max_events = max_g(batch_a_events_gpu)；
// expect_ampcalc = device0 batch_api_ampcalc_cache_bytes（由调用方按 scan 关系或公式给出）。
void check_batch_api_fields(const ctpwa::FitExecutionPlan& p,
                            const ctpwa::AmpProgram& prog,
                            const ctpwa::GpuMemoryPlan& gpu,
                            int expect_max_events,
                            std::size_t expect_ampcalc, const char* ctx)
{
    const std::size_t N = static_cast<std::size_t>(std::max(0, expect_max_events));
    const std::size_t cpx = ctIsFloatComplex ? 8u : 16u;
    const std::size_t elem = p.resolved.float_amps ? 8u : cpx;
    PLAN_CHECK_MSG(p.batch_api_max_events == expect_max_events, ctx);
    PLAN_CHECK_MSG(gpu.batch_api_max_events == expect_max_events, ctx);
    if (gpu.device == 0) {
        PLAN_CHECK_MSG(gpu.batch_api_ampcalc_cache_bytes == expect_ampcalc, ctx);
        PLAN_CHECK_MSG(
            gpu.batch_api_sl_peak_bytes ==
                N * static_cast<std::size_t>(p.n_polar) * p.n_sl_full_rows * 16u,
            ctx);
        PLAN_CHECK_MSG(gpu.batch_api_sl_aux_bytes ==
                           expected_cas_aux_bytes(prog, expect_max_events),
                       ctx);
        PLAN_CHECK_MSG(gpu.batch_api_sl_scratch_bytes ==
                           expected_sl_scratch_bytes(prog, expect_max_events,
                                                     p.policy.sl_batch_bytes),
                       ctx);
        PLAN_CHECK_MSG(gpu.batch_api_a_bytes ==
                           N * static_cast<std::size_t>(p.n_polar) *
                               static_cast<std::size_t>(p.n_amplitudes) * elem,
                       ctx);
        PLAN_CHECK_MSG(gpu.batch_api_workspace_bytes ==
                           expected_batch_api_workspace_bytes(p,
                                                              expect_max_events),
                       ctx);
        PLAN_CHECK_MSG(gpu.batch_api_output_bytes == N * 8u, ctx);
        PLAN_CHECK_MSG(
            gpu.batch_api_cache_bytes ==
                gpu.batch_api_ampcalc_cache_bytes +
                    gpu.batch_api_sl_peak_bytes + gpu.batch_api_sl_aux_bytes +
                    gpu.batch_api_sl_scratch_bytes + gpu.batch_api_a_bytes +
                    gpu.batch_api_workspace_bytes + gpu.batch_api_output_bytes,
            ctx);
    } else {
        PLAN_CHECK_MSG(gpu.batch_api_ampcalc_cache_bytes == 0 &&
                           gpu.batch_api_sl_peak_bytes == 0 &&
                           gpu.batch_api_sl_aux_bytes == 0 &&
                           gpu.batch_api_sl_scratch_bytes == 0 &&
                           gpu.batch_api_a_bytes == 0 &&
                           gpu.batch_api_workspace_bytes == 0 &&
                           gpu.batch_api_output_bytes == 0 &&
                           gpu.batch_api_cache_bytes == 0,
                       ctx);
    }
}

// ---------------------------------------------------------------------------
// 1) RuntimeSpec v2 / resolveRuntimeSpec
// ---------------------------------------------------------------------------
void test_runtime_spec_and_resolve()
{
    std::printf("[1] RuntimeSpec v2 fields / resolveRuntimeSpec\n");
    {
        ctpwa::RuntimeSpec s;
        PLAN_CHECK(s.mode == ctpwa::RuntimeMode::Batch);
        PLAN_CHECK(!s.streaming);
        PLAN_CHECK(!s.event_layout.has_value());
        PLAN_CHECK(std::string(ctpwa::runtimeModeName(s.mode)) == "batch");
    }
    {
        ctpwa::RuntimeSpec s("cpu", 0, "double", 32, 1);
        PLAN_CHECK(s.batch_size == 32 && s.n_gpus == 1 && s.device == 0);
        PLAN_CHECK(s.mode == ctpwa::RuntimeMode::Batch);
        PLAN_CHECK(!s.streaming);
    }
    {
        ctpwa::RuntimeSpec s("auto", 0, "auto", 0, 1, "toymc", true);
        PLAN_CHECK(s.mode == ctpwa::RuntimeMode::ToyMC);
        PLAN_CHECK(s.streaming);
        PLAN_CHECK(std::string(ctpwa::runtimeModeName(s.mode)) == "toymc");
    }
    {
        ctpwa::RuntimeSpec s;
        ctpwa::RuntimeMode m = ctpwa::RuntimeMode::Batch;
        PLAN_CHECK(ctpwa::runtimeModeFromString("fit_resident", &m));
        PLAN_CHECK(m == ctpwa::RuntimeMode::FitResident);
        PLAN_CHECK(!ctpwa::runtimeModeFromString("bogus", &m));
    }
    PLAN_CHECK(throws_runtime_error([] {
        ctpwa::RuntimeSpec s("cpu", 0, "auto", 0, 1, "bogus");
        (void)s;
    }));
    PLAN_CHECK(throws_runtime_error([] {
        ctpwa::RuntimeSpec s("cpu", -1, "auto", 0, 1);
        (void)s;
    }));

    // Batch/ToyMC 保持单设备限制。
    for (auto mode : {ctpwa::RuntimeMode::Batch, ctpwa::RuntimeMode::ToyMC}) {
        ctpwa::RuntimeSpec s = make_fit_spec(1, 0);
        s.mode = mode;
        const ctpwa::ResolvedRuntimeSpec r = ctpwa::resolveRuntimeSpec(s);
        PLAN_CHECK(r.n_gpus == 1 && r.device == 0);
        s.n_gpus = 2;
        PLAN_CHECK(throws_runtime_error([&] { (void)ctpwa::resolveRuntimeSpec(s); }));
        s.n_gpus = 1;
        s.device = 1;
        PLAN_CHECK(throws_runtime_error([&] { (void)ctpwa::resolveRuntimeSpec(s); }));
    }
    // FitResident 允许 n_gpus>=1、device∈[0,n_gpus)，CPU 构建映射 double。
    {
        ctpwa::RuntimeSpec s = make_fit_spec(3, 2);
        const auto r = ctpwa::resolveRuntimeSpec(s);
        PLAN_CHECK(r.n_gpus == 3 && r.device == 2);
        PLAN_CHECK(r.precision == "double" && !r.float_amps && !r.d_f_float);
        PLAN_CHECK(!r.is_cuda);
        s.device = 3;
        PLAN_CHECK(throws_runtime_error([&] { (void)ctpwa::resolveRuntimeSpec(s); }));
        s.device = -1;
        PLAN_CHECK(throws_runtime_error([&] { (void)ctpwa::resolveRuntimeSpec(s); }));
    }
    // 非法精度/后端仍显式失败。
    {
        ctpwa::RuntimeSpec s = make_fit_spec(1, 0);
        s.backend = static_cast<ctpwa::RuntimeBackend>(99);
        PLAN_CHECK(throws_runtime_error([&] { (void)ctpwa::resolveRuntimeSpec(s); }));
        s = make_fit_spec(1, 0);
        s.precision = static_cast<ctpwa::RuntimePrecision>(99);
        PLAN_CHECK(throws_runtime_error([&] { (void)ctpwa::resolveRuntimeSpec(s); }));
    }
}

// ---------------------------------------------------------------------------
// 2) Batch/ToyMC 计划独立构建；Fit 计划互斥
// ---------------------------------------------------------------------------
void test_batch_and_toymc_plan(const fs::path& configs)
{
    std::printf("[2] Batch/ToyMC plan independent build (mode checks)\n");
    const auto prog = build_program((configs / "simple.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    const auto& profile = prog->profile();
    const int n_polar = prog->nPolarizations();
    const int n_amp = prog->nAmplitudes();
    const int n_theta = prog->nTheta();

    ctpwa::RuntimeSpec batch;
    batch.mode = ctpwa::RuntimeMode::Batch;
    const auto bp = ctpwa::buildBatchExecutionPlan(batch, profile, n_polar, 17);
    PLAN_CHECK(bp.spec.mode == ctpwa::RuntimeMode::Batch);
    PLAN_CHECK(bp.n_events == 17 && bp.n_gpus == 1);
    PLAN_CHECK(bp.events_per_gpu == std::vector<int>({17}));
    PLAN_CHECK(bp.amp_elem_bytes == 16);  // CPU double
    PLAN_CHECK(bp.amp_table_bytes == (std::size_t)17 * n_polar * n_amp * 16);
    PLAN_CHECK(bp.intensity_bytes == (std::size_t)17 * 8);
    PLAN_CHECK(bp.workspace_bytes == bp.workspace_layouts_per_gpu[0].total);
    PLAN_CHECK(bp.workspace_bytes > 0);

    ctpwa::RuntimeSpec toy;
    toy.mode = ctpwa::RuntimeMode::ToyMC;
    toy.streaming = true;
    const auto tp = ctpwa::buildBatchExecutionPlan(toy, profile, n_polar, 17);
    PLAN_CHECK(tp.spec.mode == ctpwa::RuntimeMode::ToyMC);
    PLAN_CHECK(tp.n_events == 17 && tp.n_gpus == 1);
    PLAN_CHECK(tp.amp_table_bytes == bp.amp_table_bytes);
    PLAN_CHECK(tp.workspace_bytes == bp.workspace_bytes);
    // 与 ToyMC 状态同序的 spec 也被计划保留（不修改 mode/streaming）。
    PLAN_CHECK(tp.spec.mode == ctpwa::RuntimeMode::ToyMC);
    PLAN_CHECK(tp.spec.streaming);

    // Batch 计划拒绝 FitResident；Fit 计划拒绝 Batch/ToyMC。
    ctpwa::RuntimeSpec fit = make_fit_spec(1, 0);
    PLAN_CHECK(throws_runtime_error([&] {
        (void)ctpwa::buildBatchExecutionPlan(fit, profile, n_polar, 17);
    }));
    const auto layout = make_layout(*prog, {{10, 20, 0}});
    PLAN_CHECK(throws_runtime_error([&] {
        (void)ctpwa::buildFitExecutionPlan(batch, *prog, layout);
    }));
    PLAN_CHECK(throws_runtime_error([&] {
        (void)ctpwa::buildFitExecutionPlan(toy, *prog, layout);
    }));

    // Batch 计划带 event_layout：事件总数必须一致且单卡。
    {
        ctpwa::RuntimeSpec s = batch;
        s.event_layout = layout;
        const auto p = ctpwa::buildBatchExecutionPlan(s, profile, n_polar, 30);
        PLAN_CHECK(p.n_events == 30);
        PLAN_CHECK(throws_runtime_error([&] {
            (void)ctpwa::buildBatchExecutionPlan(s, profile, n_polar, 31);
        }));
        auto bad_layout = layout;
        bad_layout.n_gpus = 2;
        bad_layout.events.push_back({1, 0, 0});
        bad_layout.events_offsets.push_back({0, 1, 1, 1});
        bad_layout.amp_offsets.push_back({0, n_polar * n_amp, n_polar * n_amp,
                                          n_polar * n_amp});
        s.event_layout = bad_layout;
        PLAN_CHECK(throws_runtime_error([&] {
            (void)ctpwa::buildBatchExecutionPlan(s, profile, n_polar, 30);
        }));
    }
    (void)n_theta;
}

// ---------------------------------------------------------------------------
// 3) Fit 计划公式与账本（1 GPU）
// ---------------------------------------------------------------------------
void test_fit_plan_single_gpu(const fs::path& configs)
{
    std::printf("[3] FitExecutionPlan formulas / regions / chunks (1 GPU)\n");
    const auto prog = build_program((configs / "simple.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    const auto& profile = prog->profile();
    const int n_polar = prog->nPolarizations();
    const int n_amp = prog->nAmplitudes();
    const int n_theta = prog->nTheta();
    const int n_partials = profile.n_sl_groups > 0 ? profile.n_sl_groups
                                                   : std::max(1, profile.n_waves);

    ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
    const auto layout = make_layout(*prog, {{10, 20, 0}});
    spec.event_layout = layout;
    const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
    plan.validate();
    check_plan_invariants(plan, "simple 1gpu");

    PLAN_CHECK(plan.n_gpus == 1 && plan.primary_device == 0 && plan.gram_device == 0);
    PLAN_CHECK(plan.n_amplitudes == n_amp && plan.n_polar == n_polar &&
          plan.n_theta == n_theta);
    PLAN_CHECK(plan.n_particles >= 4);  // 节点粒子 ∪ 末态（Kp/Km/eta/Jpsi/R_KK/...）
    PLAN_CHECK(plan.n_config_particles == (int)prog->particles().size());
    PLAN_CHECK(plan.n_partials == n_partials);
    PLAN_CHECK(plan.n_config_particles < plan.n_particles ||
               prog->particles().size() >= (std::size_t)plan.n_particles);
    PLAN_CHECK(!plan.phsp_freed);
    PLAN_CHECK(plan.early_sl_release);  // simple 无 trans/var_equal 且未设 CTPWA_KEEP_SLAMP
    PLAN_CHECK(plan.n_sl_peak == profile.n_sl_total);
    PLAN_CHECK(plan.n_sl_full_rows ==
               (std::size_t)profile.n_sl_total);  // 无 fix_var 时全表=峰值行
    PLAN_CHECK(plan.write_result_batch_events == 100000);  // env 已清空
    // 默认 scan chunk = min(100000, max(已知样本总事件数)); simple 布局 10/20/0 → 20.
    PLAN_CHECK(plan.batch_scan_events == 20);
    // v2.1 冻结 policy：Hessian chunks 未由 env 覆盖时按已知样本总事件数封顶。
    PLAN_CHECK(plan.policy.hessian_segment_chunk_events == 20);
    PLAN_CHECK(plan.policy.hessian_unified_chunk_events == 20);
    PLAN_CHECK(plan.hessian_segment_chunk_events == 20);
    PLAN_CHECK(plan.hessian_unified_chunk_events == 20);
    // keep_slamp 仅取 env CTPWA_KEEP_SLAMP；simple 未设置 → false，且 early=true。
    PLAN_CHECK(!plan.policy.keep_slamp && plan.early_sl_release);

    const auto& gpu = plan.per_gpu[0];
    PLAN_CHECK(gpu.device == 0);
    PLAN_CHECK(gpu.n_phsp == 10 && gpu.n_data == 20 && gpu.n_bkg == 0 &&
          gpu.n_resident == 30);
    const std::size_t pa = static_cast<std::size_t>(n_polar) *
                           static_cast<std::size_t>(n_amp);
    PLAN_CHECK(gpu.resident_a_bytes == 30 * pa * 16);
    PLAN_CHECK(gpu.sl_table_peak_bytes ==
          (std::size_t)30 * n_polar * plan.n_sl_peak * 16);
    PLAN_CHECK(gpu.gram_bytes == (std::size_t)n_amp * n_amp * 16);
    PLAN_CHECK(gpu.gram_double_bytes == 0);
    PLAN_CHECK(gpu.theta_bytes == (std::size_t)n_theta * 8);
    PLAN_CHECK(gpu.input_weights_bytes == 30 * 8);
    PLAN_CHECK(gpu.runtime_cache_bytes > 0);
    PLAN_CHECK(gpu.sl_table_aux_bytes > 0);
    PLAN_CHECK(gpu.sl_scratch_peak_bytes > 0);
    PLAN_CHECK(gpu.nll_workspace_bytes > 0);
    PLAN_CHECK(gpu.hessian_workspace_bytes ==
          expected_hessian_bytes(n_amp, n_theta, 16));
    PLAN_CHECK(gpu.hessian_segment_chunk_events == 20);
    PLAN_CHECK(gpu.hessian_unified_chunk_events == 20);
    // ---- v2.1 output_full ----
    {
        const auto eo = expected_output_full(plan, gpu, 30);
        PLAN_CHECK(gpu.output_particles == plan.n_config_particles);
        PLAN_CHECK(gpu.output_result_final_bytes == eo.result_final);
        PLAN_CHECK(gpu.output_result_partial_bytes == eo.result_partial);
        PLAN_CHECK(gpu.output_momenta_bytes == eo.momenta);
        PLAN_CHECK(gpu.output_momenta_bytes ==
                   (std::size_t)30 * prog->particles().size() * 32);
        PLAN_CHECK(gpu.output_interf_total_bytes == eo.interf_total);
        PLAN_CHECK(gpu.output_interf_partial_bytes == eo.interf_partial);
        PLAN_CHECK(gpu.output_interf_pairs_bytes == eo.interf_pairs);
        PLAN_CHECK(gpu.output_interf_upcast_bytes == 0);  // CPU double
        PLAN_CHECK(gpu.output_misc_bytes == eo.misc);
        PLAN_CHECK(gpu.output_full_bytes == eo.full);
    }
    // ---- v2.1 gram_workspace ----
    {
        const auto eg = expected_gram_workspace(plan, gpu, true);
        PLAN_CHECK(gpu.gram_resident_workspace_bytes == eg.resident);
        PLAN_CHECK(gpu.gram_stream_workspace_bytes == eg.stream);
        PLAN_CHECK(gpu.gram_workspace_bytes == eg.total);
        PLAN_CHECK(gpu.gram_workspace_bytes >= gpu.gram_resident_workspace_bytes);
        PLAN_CHECK(gpu.gram_workspace_bytes >= gpu.gram_stream_workspace_bytes);
    }
    // ---- v2.1 hessian_transient ----
    {
        const auto eh = expected_hessian_transient(plan, gpu, true);
        PLAN_CHECK(plan.hessian_uh_sum_nt_pol ==
                   plan.hessian_uh_sum_nt * (std::size_t)n_polar);
        PLAN_CHECK(plan.hessian_uh_sum_nt >= (std::size_t)n_theta);
        PLAN_CHECK(plan.hessian_uh_sum_nsl_npr_nsigma > 0);
        PLAN_CHECK(plan.hessian_uh_sum_nres > 0);
        PLAN_CHECK(gpu.hessian_segment_transient_bytes == eh.segment);
        PLAN_CHECK(gpu.hessian_unified_transient_bytes == eh.unified);
        PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
        PLAN_CHECK(gpu.hessian_transient_bytes ==
                   std::max(gpu.hessian_segment_transient_bytes,
                            gpu.hessian_unified_transient_bytes));
    }

    // 分块公式（独立复算）
    {
        const long long per_ev = (long long)n_polar * n_amp * 8 +
                                 (long long)n_partials * 8 + 8;
        long long n = 200LL * 1024 * 1024 / per_ev;
        if (n < 2000) n = 2000;
        if (n > 100000) n = 100000;
        PLAN_CHECK(plan.write_result_batch_events == (int)n);
    }
    {
        const long long per_event = (long long)n_polar * n_amp * 16;
        long long n = 512LL * 1024 * 1024 / per_event;
        n = std::min<long long>(150000, std::max<long long>(1, n));
        PLAN_CHECK(plan.phsp_gram_batch_events == (int)n);
    }
    {
        long long cap = 200LL * 1024 * 1024 / ((long long)n_polar * n_amp * 8);
        if (cap < 2000) cap = 2000;
        if (cap > 100000) cap = 100000;
        PLAN_CHECK(plan.phsp_stream_batch_events == (int)cap);
    }
    // Output workspace：chunk=min(write_result, nPhsp)；CPU double 无 upcast。
    {
        const int chunk = std::min(plan.write_result_batch_events, 10);
        const std::size_t pairs =
            n_partials > 1
                ? (std::size_t)n_partials * (n_partials - 1) / 2
                : 0;
        const std::size_t expect =
            (std::size_t)chunk * 8 +
            (std::size_t)chunk * (std::size_t)std::max(1, n_partials) * 8 +
            (std::size_t)chunk * pairs * 8;
        PLAN_CHECK(gpu.output_workspace_bytes == expect);
    }
    // batch A / scan workspace
    {
        const int scan_gpu = expected_scan_per_gpu(plan.batch_scan_events, 1);
        const int stream_gpu =
            std::min(plan.phsp_stream_batch_events, gpu.n_phsp);
        const int a_ev = std::max({scan_gpu, stream_gpu, 1});
        PLAN_CHECK(gpu.batch_a_bytes == (std::size_t)a_ev * pa * 16);
        const std::size_t expect_ws =
            (std::size_t)plan.batch_scan_events * n_polar * 16 +
            (std::size_t)plan.batch_scan_events * n_polar * n_amp * 16 +
            (std::size_t)plan.batch_scan_events * 8 +
            (std::size_t)n_theta * 8;  // primary 的 theta_dev
        PLAN_CHECK(gpu.scan_workspace_bytes == expect_ws);
        // 单 scan 上下文 breakdown：四项之和 == scan_runtime_cache；reduce 子集为 0。
        PLAN_CHECK(gpu.scan_reduce_scratch_bytes == 0);
        PLAN_CHECK(gpu.scan_runtime_cache_bytes ==
                   gpu.scan_ampcalc_cache_bytes + gpu.scan_sl_peak_bytes +
                       gpu.scan_sl_aux_bytes + gpu.scan_sl_scratch_bytes);
        PLAN_CHECK(gpu.scan_sl_peak_bytes ==
                   (std::size_t)a_ev * n_polar * plan.n_sl_full_rows * 16);
        PLAN_CHECK(gpu.scan_sl_scratch_bytes > 0);
        PLAN_CHECK(gpu.scan_ampcalc_cache_bytes > 0);
        PLAN_CHECK(gpu.scan_sl_aux_bytes > 0);
        // v2.2：batch API 缓存（单卡 N=a_ev；n_gpus=1 → ampcalc 与 scan 相同）。
        check_batch_api_fields(plan, *prog, gpu, a_ev,
                               gpu.scan_ampcalc_cache_bytes,
                               "simple 1gpu batch_api");
    }
    // v2.2：offset cache 始终计入——追加一个 0 事件样本使 offsets size 各 +1，
    // runtime_cache/scan_ampcalc/batch_api_ampcalc/cache 各 +8B（其余不变）。
    {
        const auto layout4 = make_layout(*prog, {{10, 20, 0, 0}});
        ctpwa::RuntimeSpec s4 = spec;
        s4.event_layout = layout4;
        const auto plan4 = ctpwa::buildFitExecutionPlan(s4, *prog, layout4);
        plan4.validate();
        const auto& g4 = plan4.per_gpu[0];
        PLAN_CHECK(g4.runtime_cache_bytes == gpu.runtime_cache_bytes + 8);
        PLAN_CHECK(g4.scan_ampcalc_cache_bytes ==
                   gpu.scan_ampcalc_cache_bytes + 8);
        PLAN_CHECK(g4.batch_api_ampcalc_cache_bytes ==
                   gpu.batch_api_ampcalc_cache_bytes + 8);
        PLAN_CHECK(g4.batch_api_cache_bytes == gpu.batch_api_cache_bytes + 8);
        PLAN_CHECK(g4.resident_a_bytes == gpu.resident_a_bytes);
        PLAN_CHECK(g4.sl_table_peak_bytes == gpu.sl_table_peak_bytes);
        PLAN_CHECK(g4.batch_a_bytes == gpu.batch_a_bytes);
        PLAN_CHECK(g4.batch_api_a_bytes == gpu.batch_api_a_bytes);
    }
    // regions 完整 + exact 语义
    {
        const char* names[] = {
            "resident_a", "sl_table_peak", "sl_table_aux", "sl_scratch_peak",
            "runtime_cache", "nll_workspace", "hessian_workspace",
            "hessian_transient", "output_workspace", "output_full", "batch_a",
            "scan_workspace", "scan_runtime_cache", "batch_api_cache", "gram",
            "gram_double", "gram_workspace", "input_weights", "theta"};
        PLAN_CHECK(gpu.regions.size() == sizeof(names) / sizeof(names[0]));
        for (std::size_t ri = 0; ri < sizeof(names) / sizeof(names[0]); ++ri) {
            const char* nm = names[ri];
            PLAN_CHECK_MSG(gpu.regions[ri].name == nm,
                           std::string("region order mismatch at ") + std::to_string(ri));
            const auto* r = find_region(gpu, nm);
            PLAN_CHECK_MSG(r != nullptr, std::string("missing region ") + nm);
            if (r) {
                PLAN_CHECK_MSG(r->exact == (std::string(nm) == "resident_a"),
                          std::string("exact flag wrong for ") + nm);
            }
        }
    }

    // MemoryLedger：exact 必须记录且相等；budget 记录 ≤ planned；未知 region 抛错。
    {
        ctpwa::MemoryLedger ledger(plan);
        PLAN_CHECK(ledger.plannedTotal() == plan.total_bytes());
        PLAN_CHECK(!ledger.allRecorded());
        PLAN_CHECK(throws_runtime_error([&] { ledger.verify(); }));  // exact 未记录
        PLAN_CHECK(throws_runtime_error(
            [&] { ledger.record("no_such_region", 0, 1); }));
        ledger.record("resident_a", 0, gpu.resident_a_bytes);
        ledger.verify();  // 其余 budget 未记录 → 跳过
        PLAN_CHECK(ledger.actualTotal() == gpu.resident_a_bytes);
        PLAN_CHECK(ledger.hasActual("resident_a", 0));
        // budget 记录超预算 → verify 抛
        ledger.record("sl_table_peak", 0, gpu.sl_table_peak_bytes + 1);
        PLAN_CHECK(throws_runtime_error([&] { ledger.verify(); }));
        ledger.record("sl_table_peak", 0, gpu.sl_table_peak_bytes);
        ledger.verify();
        // exact 记录不等 → verify 抛
        ledger.record("resident_a", 0, gpu.resident_a_bytes + 1);
        PLAN_CHECK(throws_runtime_error([&] { ledger.verify(); }));
        ledger.record("resident_a", 0, gpu.resident_a_bytes);
        ledger.verify();
        PLAN_CHECK(ledger.to_rows().size() == gpu.regions.size());
        // 默认构造/赋值/拷贝可用
        ctpwa::MemoryLedger ledger2;
        ledger2.reset(plan);
        ctpwa::MemoryLedger ledger3 = ledger2;
        ledger3.record("theta", 0, gpu.theta_bytes);
        ledger3.record("resident_a", 0, gpu.resident_a_bytes);
        ledger3.verify();
        PLAN_CHECK(throws_runtime_error([&] { ledger2.verify(); }));
        ledger2.record("resident_a", 0, gpu.resident_a_bytes);
        ledger2.verify();
    }

    // event_layout 与 arg 不一致 → fail-fast；匹配则成功。
    {
        auto mismatch = layout;
        mismatch.events[0][1] += 1;
        mismatch.events_offsets[0][2] += 1;
        mismatch.events_offsets[0][3] += 1;
        mismatch.amp_offsets[0][2] += (int)pa;
        mismatch.amp_offsets[0][3] += (int)pa;
        ctpwa::RuntimeSpec s = spec;
        s.event_layout = mismatch;
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(s, *prog, layout); }));
    }
}

// ---------------------------------------------------------------------------
// 4) 多卡 fake layout：事件拆分、放置（primary/gram != 0）、公式
// ---------------------------------------------------------------------------
void test_fit_plan_multi_gpu(const fs::path& configs)
{
    std::printf("[4] FitExecutionPlan 2-GPU / 3-GPU fake layout & placement\n");
    const auto prog = build_program((configs / "simple.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    const int n_polar = prog->nPolarizations();
    const int n_amp = prog->nAmplitudes();
    const int n_theta = prog->nTheta();
    const std::size_t pa = (std::size_t)n_polar * n_amp;

    // ---- 2 卡，primary/gram 放 1 号卡 ----
    {
        const std::vector<std::vector<int>> events = {{10, 20, 0}, {30, 40, 5}};
        const auto layout = make_layout(*prog, events);
        ctpwa::RuntimeSpec spec = make_fit_spec(2, 1);
        const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        plan.validate();
        check_plan_invariants(plan, "2gpu");
        PLAN_CHECK(plan.n_gpus == 2 && plan.primary_device == 1 &&
              plan.gram_device == 1);
        PLAN_CHECK(plan.event_layout.events == events);
        const std::vector<int> expect_res = {30, 75};
        for (int g = 0; g < 2; ++g) {
            const auto& gpu = plan.per_gpu[static_cast<std::size_t>(g)];
            PLAN_CHECK(gpu.n_phsp == events[g][0]);
            PLAN_CHECK(gpu.n_data == events[g][1]);
            PLAN_CHECK(gpu.n_bkg == events[g][2]);
            PLAN_CHECK(gpu.n_resident == expect_res[g]);
            PLAN_CHECK(gpu.resident_a_bytes == (std::size_t)expect_res[g] * pa * 16);
            PLAN_CHECK(gpu.sl_table_peak_bytes ==
                  (std::size_t)expect_res[g] * n_polar * plan.n_sl_peak * 16);
            PLAN_CHECK(gpu.gram_bytes == (g == 1 ? (std::size_t)n_amp * n_amp * 16 : 0));
            PLAN_CHECK(gpu.gram_double_bytes == 0);
            PLAN_CHECK(gpu.theta_bytes == (g == 1 ? (std::size_t)n_theta * 8 : 0));
            PLAN_CHECK(gpu.hessian_workspace_bytes ==
                  (g == 1 ? expected_hessian_bytes(n_amp, n_theta, 16) : 0));
            PLAN_CHECK(gpu.input_weights_bytes ==
                  (std::size_t)(events[g][0] + events[g][1] + events[g][2]) * 8);
        }
        // 已知样本总事件数 = max(40 phsp, 60 data, 5 bkg) = 60 → batch_scan_events=60；
        // batch_a 每卡 ceil(60/2)=30（流式 chunk 仅 10/30）。
        PLAN_CHECK(plan.batch_scan_events == 60);
        PLAN_CHECK(plan.hessian_segment_chunk_events == 60);
        PLAN_CHECK(plan.hessian_unified_chunk_events == 60);
        PLAN_CHECK(plan.per_gpu[0].batch_a_bytes == (std::size_t)30 * pa * 16);
        PLAN_CHECK(plan.per_gpu[1].batch_a_bytes == (std::size_t)30 * pa * 16);
        // scan workspace 每卡都按 raw batch_scan_events 全批；primary 另加 theta_dev。
        for (int g = 0; g < 2; ++g) {
            const std::size_t expect_ws =
                (std::size_t)plan.batch_scan_events * n_polar * 16 +
                (std::size_t)plan.batch_scan_events * n_polar * n_amp * 16 +
                (std::size_t)plan.batch_scan_events * 8 +
                (g == 1 ? (std::size_t)n_theta * 8 : 0u);
            PLAN_CHECK(plan.per_gpu[static_cast<std::size_t>(g)].scan_workspace_bytes ==
                  expect_ws);
            const auto& gpu = plan.per_gpu[static_cast<std::size_t>(g)];
            PLAN_CHECK(gpu.scan_reduce_scratch_bytes ==
                       (g == 1 ? (std::size_t)n_theta * 8 : 0u));
            PLAN_CHECK(gpu.scan_runtime_cache_bytes ==
                       gpu.scan_ampcalc_cache_bytes + gpu.scan_sl_peak_bytes +
                           gpu.scan_sl_aux_bytes + gpu.scan_sl_scratch_bytes);
            const auto eh = expected_hessian_transient(plan, gpu, g == 1);
            PLAN_CHECK(gpu.hessian_segment_transient_bytes == eh.segment);
            PLAN_CHECK(gpu.hessian_unified_transient_bytes == eh.unified);
            PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
            const auto eg = expected_gram_workspace(plan, gpu, g == 1);
            PLAN_CHECK(gpu.gram_resident_workspace_bytes == eg.resident);
            PLAN_CHECK(gpu.gram_stream_workspace_bytes == eg.stream);
            PLAN_CHECK(gpu.gram_workspace_bytes == eg.total);
        }
        // v2.2 batch API cache：仅 device 0 非零；primary=1 时 g0 无 reduce scratch，
        // 故 batch_api_ampcalc == scan g0 ampcalc。
        {
            int expect_max = 0;
            for (int g = 0; g < 2; ++g) {
                const auto& gpu = plan.per_gpu[static_cast<std::size_t>(g)];
                const int stream_g =
                    std::min(plan.phsp_stream_batch_events, gpu.n_phsp);
                const int ev_g = std::max(
                    {expected_scan_per_gpu(plan.batch_scan_events, 2), stream_g, 1});
                expect_max = std::max(expect_max, ev_g);
            }
            PLAN_CHECK(expect_max == 30);
            for (int g = 0; g < 2; ++g) {
                const auto& gpu = plan.per_gpu[static_cast<std::size_t>(g)];
                check_batch_api_fields(
                    plan, *prog, gpu, expect_max,
                    g == 0 ? plan.per_gpu[0].scan_ampcalc_cache_bytes : 0u,
                    "2gpu batch_api");
            }
            // validate 自洽：batch_api_cache 仅 device0；batch_api_max_events 必须
            // 等于 max_g(batch_a_events_gpu)。
            {
                ctpwa::FitExecutionPlan bad = plan;
                bad.per_gpu[1].batch_api_cache_bytes = 1;
                PLAN_CHECK(throws_runtime_error([&] { bad.validate(); }));
                ctpwa::FitExecutionPlan bad2 = plan;
                bad2.batch_api_max_events += 1;
                PLAN_CHECK(throws_runtime_error([&] { bad2.validate(); }));
                ctpwa::FitExecutionPlan bad3 = plan;
                bad3.per_gpu[0].batch_api_a_bytes += 1;
                PLAN_CHECK(throws_runtime_error([&] { bad3.validate(); }));
            }
        }
    }

    // ---- 2 卡等事件布局：隔离多卡 reduce scratch / Gram peer 放置差异 ----
    {
        const std::vector<std::vector<int>> eq = {{10, 20, 0}, {10, 20, 0}};
        const auto layout = make_layout(*prog, eq);
        const auto plan_p1 = ctpwa::buildFitExecutionPlan(
            make_fit_spec(2, 1), *prog, layout);
        const auto plan_p0 = ctpwa::buildFitExecutionPlan(
            make_fit_spec(2, 0), *prog, layout);
        plan_p1.validate();
        plan_p0.validate();
        // runtime_cache：primary 多 n_theta*8（d_grad_per_gpu_ reduce scratch）。
        PLAN_CHECK(plan_p1.per_gpu[1].runtime_cache_bytes -
                       plan_p1.per_gpu[0].runtime_cache_bytes ==
                   (std::size_t)n_theta * 8);
        PLAN_CHECK(plan_p0.per_gpu[0].runtime_cache_bytes -
                       plan_p0.per_gpu[1].runtime_cache_bytes ==
                   (std::size_t)n_theta * 8);
        // nll_workspace：primary 多 5*na*cpx + 16*na + 16 + n_theta*8
        // （d_grad_global/d_P_vec + 3 个 MultiGpuStorage reduce scratch + 专属标量）。
        const std::size_t extra_nll =
            5 * (std::size_t)n_amp * 16 + 16 * (std::size_t)n_amp + 16 +
            (std::size_t)n_theta * 8;
        PLAN_CHECK(plan_p1.per_gpu[1].nll_workspace_bytes -
                       plan_p1.per_gpu[0].nll_workspace_bytes == extra_nll);
        PLAN_CHECK(plan_p0.per_gpu[0].nll_workspace_bytes -
                       plan_p0.per_gpu[1].nll_workspace_bytes == extra_nll);
        // scan：primary 的 ampcalc cache 多 reduce n_theta*8；breakdown 正确。
        PLAN_CHECK(plan_p1.per_gpu[1].scan_ampcalc_cache_bytes -
                       plan_p1.per_gpu[0].scan_ampcalc_cache_bytes ==
                   (std::size_t)n_theta * 8);
        PLAN_CHECK(plan_p1.per_gpu[1].scan_reduce_scratch_bytes ==
                   (std::size_t)n_theta * 8);
        PLAN_CHECK(plan_p1.per_gpu[0].scan_reduce_scratch_bytes == 0);
        PLAN_CHECK(plan_p1.per_gpu[1].scan_runtime_cache_bytes -
                       plan_p1.per_gpu[0].scan_runtime_cache_bytes ==
                   (std::size_t)n_theta * 8);
        // Gram peer 只落在 gram_device（primary=1）：resident +matrix，stream +2*matrix。
        const std::size_t matrix = (std::size_t)n_amp * n_amp * 16;
        PLAN_CHECK(plan_p1.per_gpu[1].gram_resident_workspace_bytes ==
                   plan_p1.per_gpu[0].gram_resident_workspace_bytes + matrix);
        PLAN_CHECK(plan_p1.per_gpu[1].gram_stream_workspace_bytes ==
                   plan_p1.per_gpu[0].gram_stream_workspace_bytes + 2 * matrix);
        // hessian_transient：primary 含 peer_scratch；remote 含 remote 缓冲项。
        for (int g = 0; g < 2; ++g) {
            const auto& gpu = plan_p1.per_gpu[static_cast<std::size_t>(g)];
            const auto eh = expected_hessian_transient(plan_p1, gpu, g == 1);
            PLAN_CHECK(gpu.hessian_segment_transient_bytes == eh.segment);
            PLAN_CHECK(gpu.hessian_unified_transient_bytes == eh.unified);
            PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
        }
        // v2.2 batch API cache：N=20；primary=1 → batch ampcalc == scan g0 ampcalc；
        // primary=0 → plan_p0 的 batch ampcalc == scan g0 ampcalc - reduce(ntheta*8)。
        {
            const int expect_max = 20;
            const std::size_t g0_amp_p1 =
                plan_p1.per_gpu[0].scan_ampcalc_cache_bytes;
            for (int g = 0; g < 2; ++g)
                check_batch_api_fields(plan_p1, *prog,
                                       plan_p1.per_gpu[static_cast<std::size_t>(g)],
                                       expect_max, g == 0 ? g0_amp_p1 : 0u,
                                       "2gpu-eq p1 batch_api");
            const std::size_t g0_amp_p0 =
                plan_p0.per_gpu[0].scan_ampcalc_cache_bytes -
                static_cast<std::size_t>(n_theta) * 8;
            for (int g = 0; g < 2; ++g)
                check_batch_api_fields(plan_p0, *prog,
                                       plan_p0.per_gpu[static_cast<std::size_t>(g)],
                                       expect_max, g == 0 ? g0_amp_p0 : 0u,
                                       "2gpu-eq p0 batch_api");
        }
    }

    // ---- 3 卡：splitEventsAcrossGpus + makeRuntimeEventLayout ----
    {
        const std::vector<int> init = {100, 50, 20};
        const auto split = ctpwa::splitEventsAcrossGpus(init, 3);
        PLAN_CHECK(split.size() == 3);
        for (const auto& row : split) PLAN_CHECK(row.size() == 3);
        PLAN_CHECK(split[0] == std::vector<int>({34, 17, 7}));
        PLAN_CHECK(split[1] == std::vector<int>({33, 17, 7}));
        PLAN_CHECK(split[2] == std::vector<int>({33, 16, 6}));
        // 每类样本 Σ 还原
        for (std::size_t j = 0; j < init.size(); ++j) {
            int s = 0;
            for (int g = 0; g < 3; ++g) s += split[static_cast<std::size_t>(g)][j];
            PLAN_CHECK(s == init[j]);
        }
        auto layout = make_layout(*prog, split);
        PLAN_CHECK(layout.n_gpus == 3);
        PLAN_CHECK(layout.events_offsets[0] == std::vector<int>({0, 34, 51, 58}));
        PLAN_CHECK(layout.amp_offsets[0][1] == (int)(34 * pa));
        PLAN_CHECK(layout.amp_offsets[0].back() == (int)(58 * pa));

        ctpwa::RuntimeSpec spec = make_fit_spec(3, 2);
        const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        plan.validate();
        check_plan_invariants(plan, "3gpu");
        PLAN_CHECK(plan.n_gpus == 3 && plan.primary_device == 2 &&
              plan.gram_device == 2);
        const std::vector<int> expect_res = {58, 57, 55};
        for (int g = 0; g < 3; ++g) {
            const auto& gpu = plan.per_gpu[static_cast<std::size_t>(g)];
            PLAN_CHECK(gpu.n_resident == expect_res[g]);
            PLAN_CHECK(gpu.resident_a_bytes ==
                  (std::size_t)expect_res[g] * pa * 16);
            PLAN_CHECK(gpu.gram_bytes == (g == 2 ? (std::size_t)n_amp * n_amp * 16 : 0));
            PLAN_CHECK(gpu.theta_bytes == (g == 2 ? (std::size_t)n_theta * 8 : 0));
            // 3 卡：仅 primary(2) 有 reduce scratch；hessian/gram 公式逐卡复核。
            PLAN_CHECK(gpu.scan_reduce_scratch_bytes ==
                       (g == 2 ? (std::size_t)n_theta * 8 : 0u));
            const auto eh = expected_hessian_transient(plan, gpu, g == 2);
            PLAN_CHECK(gpu.hessian_segment_transient_bytes == eh.segment);
            PLAN_CHECK(gpu.hessian_unified_transient_bytes == eh.unified);
            PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
            const auto eg = expected_gram_workspace(plan, gpu, g == 2);
            PLAN_CHECK(gpu.gram_resident_workspace_bytes == eg.resident);
            PLAN_CHECK(gpu.gram_stream_workspace_bytes == eg.stream);
            PLAN_CHECK(gpu.gram_workspace_bytes == eg.total);
        }
        // v2.2 batch API cache：N=34；primary=2 → batch ampcalc == scan g0 ampcalc。
        {
            int expect_max = 0;
            for (int g = 0; g < 3; ++g) {
                const auto& gpu = plan.per_gpu[static_cast<std::size_t>(g)];
                const int stream_g =
                    std::min(plan.phsp_stream_batch_events, gpu.n_phsp);
                const int ev_g = std::max(
                    {expected_scan_per_gpu(plan.batch_scan_events, 3), stream_g, 1});
                expect_max = std::max(expect_max, ev_g);
            }
            PLAN_CHECK(expect_max == 34);
            for (int g = 0; g < 3; ++g)
                check_batch_api_fields(
                    plan, *prog, plan.per_gpu[static_cast<std::size_t>(g)],
                    expect_max,
                    g == 0 ? plan.per_gpu[0].scan_ampcalc_cache_bytes : 0u,
                    "3gpu batch_api");
        }
        // 已知样本总事件数 = max(100 phsp, 50 data, 20 bkg) = 100 → batch_scan_events=100；
        // batch_a 每卡 ceil(100/3)=34。
        PLAN_CHECK(plan.batch_scan_events == 100);
        PLAN_CHECK(plan.hessian_segment_chunk_events == 100);
        PLAN_CHECK(plan.hessian_unified_chunk_events == 100);
        PLAN_CHECK(plan.per_gpu[0].batch_a_bytes == (std::size_t)34 * pa * 16);
    }

    // placement 错误：spec.n_gpus != layout.n_gpus
    {
        const auto layout = make_layout(*prog, {{10, 20, 0}, {5, 5, 0}});
        ctpwa::RuntimeSpec spec = make_fit_spec(3, 0);
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, layout); }));
    }
    // 空 GPU 分片（n_resident==0）显式 fail-fast：runtime 不支持空 shard，且
    // 0 长度 DevBuffer 的占位会让按事件公式低估账本。
    {
        const auto layout = make_layout(*prog, {{10, 0, 0}, {0, 0, 0}});
        ctpwa::RuntimeSpec spec = make_fit_spec(2, 0);
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, layout); }));
        // 流式下 phsp 不驻留：只有 phsp 的卡 resident==0 同样拒绝
        const auto layout_s = make_layout(*prog, {{10, 0, 0}, {10, 0, 0}},
                                          /*streaming=*/true);
        ctpwa::RuntimeSpec spec_s = make_fit_spec(2, 0, /*streaming=*/true);
        PLAN_CHECK(throws_runtime_error([&] {
            (void)ctpwa::buildFitExecutionPlan(spec_s, *prog, layout_s);
        }));
    }
}

// ---------------------------------------------------------------------------
// 5) streaming 布局 / 非法 layout fail-fast
// ---------------------------------------------------------------------------
void test_streaming_and_invalid_layouts(const fs::path& configs)
{
    std::printf("[5] streaming layout + invalid layout fail-fast\n");
    const auto prog = build_program((configs / "simple.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    const int n_polar = prog->nPolarizations();
    const int n_amp = prog->nAmplitudes();
    const std::size_t pa = (std::size_t)n_polar * n_amp;

    // 流式：phsp 不驻留；amp_offsets = {0, 0, N_data*PA, (N_data+N_bkg)*PA}
    {
        const std::vector<std::vector<int>> events = {{10, 20, 5}};
        const auto layout = make_layout(*prog, events, /*streaming=*/true);
        PLAN_CHECK(layout.amp_offsets[0] == std::vector<int>({0, 0, (int)(20 * pa),
                                                        (int)(25 * pa)}));
        ctpwa::RuntimeSpec spec = make_fit_spec(1, 0, /*streaming=*/true);
        const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        plan.validate();
        check_plan_invariants(plan, "streaming");
        PLAN_CHECK(plan.phsp_freed);
        const auto& gpu = plan.per_gpu[0];
        PLAN_CHECK(gpu.n_phsp == 10 && gpu.n_data == 20 && gpu.n_bkg == 5);
        PLAN_CHECK(gpu.n_resident == 25);
        PLAN_CHECK(gpu.resident_a_bytes == 25 * pa * 16);
        PLAN_CHECK(gpu.gram_bytes == (std::size_t)n_amp * n_amp * 16);
        PLAN_CHECK(gpu.gram_double_bytes == (std::size_t)n_amp * n_amp * 16);
        PLAN_CHECK(gpu.output_workspace_bytes > 0);  // chunk=min(wr,10)
        // v2.1：流式 Gram 工作区、写出全量、Hessian 瞬态均按公式计入预算。
        const auto eg = expected_gram_workspace(plan, gpu, true);
        PLAN_CHECK(gpu.gram_resident_workspace_bytes == eg.resident);
        PLAN_CHECK(gpu.gram_stream_workspace_bytes == eg.stream);
        PLAN_CHECK(gpu.gram_workspace_bytes == eg.total);
        const auto eo = expected_output_full(plan, gpu, 35);
        PLAN_CHECK(gpu.output_momenta_bytes ==
                   (std::size_t)35 * prog->particles().size() * 32);
        PLAN_CHECK(gpu.output_full_bytes == eo.full);
        const auto eh = expected_hessian_transient(plan, gpu, true);
        PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
        PLAN_CHECK(plan.hessian_segment_chunk_events == 20);
        // v2.2 batch API cache：N = max(ceil(20/1), min(stream,10),1) = 20；
        // 单卡 → batch ampcalc == scan ampcalc；streaming offsets size=4+4（32B）。
        {
            const int stream_gpu =
                std::min(plan.phsp_stream_batch_events, gpu.n_phsp);
            const int ev_g = std::max(
                {expected_scan_per_gpu(plan.batch_scan_events, 1), stream_gpu, 1});
            check_batch_api_fields(plan, *prog, gpu, ev_g,
                                   gpu.scan_ampcalc_cache_bytes,
                                   "streaming batch_api");
        }

        // streaming 标志与 layout 约定不符 → 显式失败
        ctpwa::RuntimeSpec non_stream = make_fit_spec(1, 0, false);
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(non_stream, *prog, layout); }));
        const auto non_stream_layout = make_layout(*prog, events, false);
        PLAN_CHECK(throws_runtime_error([&] {
            (void)ctpwa::buildFitExecutionPlan(spec, *prog, non_stream_layout);
        }));
    }

    // 非法 layout 族
    {
        const auto good = make_layout(*prog, {{10, 20, 0}});
        ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
        auto bad = good;
        bad.events_offsets[0][2] += 1;  // 累积偏移错
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, bad); }));
        bad = good;
        bad.amp_offsets[0][2] += 1;
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, bad); }));
        bad = good;
        bad.events[0][1] = -1;
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, bad); }));
        bad = good;
        bad.events_offsets.clear();
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, bad); }));
        bad = good;
        bad.n_gpus = 2;
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, bad); }));
        bad = good;
        bad.events.clear();
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, bad); }));
        PLAN_CHECK(throws_runtime_error([&] {
            (void)ctpwa::makeRuntimeEventLayout({}, n_polar, n_amp, false);
        }));
        PLAN_CHECK(throws_runtime_error([&] {
            (void)ctpwa::makeRuntimeEventLayout({{1, -1}}, n_polar, n_amp, false);
        }));
        PLAN_CHECK(ctpwa::splitEventsAcrossGpus({1, 2}, 0).empty());
    }

    // CTPWA_JIT=1：JIT 缓存未入账 → buildFitExecutionPlan 显式抛错。
    {
        const auto layout = make_layout(*prog, {{10, 20, 0}});
        ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
        const char* old = std::getenv("CTPWA_JIT");
        const std::string old_val = old ? old : "";
        setenv("CTPWA_JIT", "1", 1);
        PLAN_CHECK(throws_runtime_error(
            [&] { (void)ctpwa::buildFitExecutionPlan(spec, *prog, layout); }));
        if (old) setenv("CTPWA_JIT", old_val.c_str(), 1);
        else unsetenv("CTPWA_JIT");
        const auto ok = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        PLAN_CHECK(ok.n_gpus == 1);
    }
}

// ---------------------------------------------------------------------------
// 6) 分块 env 覆盖 / runtime cache 开关
// ---------------------------------------------------------------------------
void test_chunks_and_env(const fs::path& configs)
{
    std::printf("[6] chunk env overrides / cache budget env switches\n");
    const auto prog = build_program((configs / "simple.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    const auto layout = make_layout(*prog, {{10, 20, 0}});
    ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);

    const auto base = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
    // 冻结 policy 默认值：chunk 按已知样本总事件数（20）封顶。
    PLAN_CHECK(base.policy.hessian_segment_chunk_events == 20);
    PLAN_CHECK(base.policy.hessian_unified_chunk_events == 20);
    PLAN_CHECK(base.policy.prop6 && base.policy.kin && base.policy.static_factors);
    PLAN_CHECK(base.policy.ad && base.policy.lift && !base.policy.lift_grad);
    PLAN_CHECK(base.policy.bwr_spec && base.policy.hess_fast);
    PLAN_CHECK(!base.policy.jit);
    PLAN_CHECK(base.policy.sl_batch_bytes == (2ULL << 30));
    PLAN_CHECK(!base.policy.keep_slamp);
    setenv("CTPWA_WR_BATCH", "1234", 1);
    setenv("CTPWA_TRUTH_BATCH", "777", 1);
    const auto over = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
    unsetenv("CTPWA_WR_BATCH");
    unsetenv("CTPWA_TRUTH_BATCH");
    PLAN_CHECK(over.write_result_batch_events == 1234);
    PLAN_CHECK(over.batch_scan_events == 777);
    PLAN_CHECK(over.per_gpu[0].batch_a_bytes ==
          (std::size_t)777 * prog->nPolarizations() * prog->nAmplitudes() * 16);
    // v2.2：batch_api_max_events = max_g(batch_a_events_gpu) = max(777, stream=10, 1)
    // = 777；batch API cache 按 N=777 重算（ampcalc 仍等于同 N 的 scan ampcalc）。
    PLAN_CHECK(base.batch_api_max_events == 20);
    PLAN_CHECK(over.batch_api_max_events == 777);
    check_batch_api_fields(over, *prog, over.per_gpu[0], 777,
                           over.per_gpu[0].scan_ampcalc_cache_bytes,
                           "truth_batch=777 batch_api");
    {
        // 反例：CTPWA_TRUTH_BATCH=1 时 stream_events_gpu(10) 主导 cap。
        setenv("CTPWA_TRUTH_BATCH", "1", 1);
        const auto stream_dom = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        unsetenv("CTPWA_TRUTH_BATCH");
        const int expect_stream_ev =
            std::min(stream_dom.phsp_stream_batch_events,
                     stream_dom.per_gpu[0].n_phsp);
        PLAN_CHECK(stream_dom.batch_api_max_events ==
                   std::max({1, expect_stream_ev}));
        check_batch_api_fields(
            stream_dom, *prog, stream_dom.per_gpu[0],
            stream_dom.batch_api_max_events,
            stream_dom.per_gpu[0].scan_ampcalc_cache_bytes,
            "truth_batch=1 stream-dominant batch_api");
    }
    PLAN_CHECK(over.total_bytes() != base.total_bytes());

    // v2.1：Hessian chunk env 覆盖（CTPWA_HESS_CHUNK/CTPWA_UH_CHUNK）；
    // CTPWA_SL_BATCH_MB 改变 sl_scratch 预算；policy 反映冻结值。
    {
        setenv("CTPWA_HESS_CHUNK", "7", 1);
        setenv("CTPWA_UH_CHUNK", "9", 1);
        setenv("CTPWA_SL_BATCH_MB", "1", 1);
        const auto hess_over = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        unsetenv("CTPWA_HESS_CHUNK");
        unsetenv("CTPWA_UH_CHUNK");
        unsetenv("CTPWA_SL_BATCH_MB");
        PLAN_CHECK(hess_over.policy.hessian_segment_chunk_events == 7);
        PLAN_CHECK(hess_over.policy.hessian_unified_chunk_events == 9);
        PLAN_CHECK(hess_over.hessian_segment_chunk_events == 7);
        PLAN_CHECK(hess_over.hessian_unified_chunk_events == 9);
        PLAN_CHECK(hess_over.per_gpu[0].hessian_segment_chunk_events == 7);
        PLAN_CHECK(hess_over.per_gpu[0].hessian_unified_chunk_events == 9);
        PLAN_CHECK(hess_over.policy.sl_batch_bytes == (1ULL << 20));
        // 极小的 SL batch 上限使 computeSLAmps scratch 收窄（不超过计划）。
        const auto eh = expected_hessian_transient(hess_over,
                                                   hess_over.per_gpu[0], true);
        PLAN_CHECK(hess_over.per_gpu[0].hessian_transient_bytes == eh.total);
        PLAN_CHECK(hess_over.per_gpu[0].sl_scratch_peak_bytes > 0);
        // 默认值（无 env）受已知样本事件数封顶。
        PLAN_CHECK(base.per_gpu[0].sl_scratch_peak_bytes > 0);
    }
    // v2.1：policy 字段 env 映射（直接测 executionPolicyFromEnv）。
    {
        const auto def = ctpwa::executionPolicyFromEnv();
        PLAN_CHECK(def.prop6 && def.kin && def.static_factors && def.ad &&
                   def.lift && !def.lift_grad && def.bwr_spec && def.hess_fast);
        PLAN_CHECK(!def.jit);
        PLAN_CHECK(def.hessian_segment_chunk_events == 50000);
        PLAN_CHECK(def.hessian_unified_chunk_events == 150000);
        setenv("CTPWA_NO_PROP6", "1", 1);
        setenv("CTPWA_NO_KIN", "1", 1);
        setenv("CTPWA_NO_STATIC", "1", 1);
        setenv("CTPWA_AD", "0", 1);
        setenv("CTPWA_NO_LIFT", "1", 1);
        setenv("CTPWA_LIFT_GRAD", "1", 1);
        setenv("CTPWA_NO_BWR_SPEC", "1", 1);
        const auto off = ctpwa::executionPolicyFromEnv(123);
        unsetenv("CTPWA_NO_PROP6");
        unsetenv("CTPWA_NO_KIN");
        unsetenv("CTPWA_NO_STATIC");
        unsetenv("CTPWA_AD");
        unsetenv("CTPWA_NO_LIFT");
        unsetenv("CTPWA_LIFT_GRAD");
        unsetenv("CTPWA_NO_BWR_SPEC");
        PLAN_CHECK(!off.prop6 && !off.kin && !off.static_factors && !off.ad);
        PLAN_CHECK(!off.lift && off.lift_grad && !off.bwr_spec);
        PLAN_CHECK(off.hessian_segment_chunk_events == 123);
        PLAN_CHECK(off.hessian_unified_chunk_events == 123);
        PLAN_CHECK(off.hess_fast);  // CPU 恒 true
    }

    // CTPWA_NO_PROP6 / CTPWA_NO_KIN 关闭对应 cache 项 → runtime_cache 下降；
    // CTPWA_KEEP_SLAMP → early_sl_release=false（全表）。
    {
        setenv("CTPWA_NO_PROP6", "1", 1);
        setenv("CTPWA_NO_KIN", "1", 1);
        const auto off = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        unsetenv("CTPWA_NO_PROP6");
        unsetenv("CTPWA_NO_KIN");
        PLAN_CHECK(off.per_gpu[0].runtime_cache_bytes <
              base.per_gpu[0].runtime_cache_bytes);
        PLAN_CHECK(off.early_sl_release == base.early_sl_release);
    }
    {
        setenv("CTPWA_KEEP_SLAMP", "1", 1);
        const auto keep = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
        unsetenv("CTPWA_KEEP_SLAMP");
        PLAN_CHECK(!keep.early_sl_release);
        PLAN_CHECK(keep.policy.keep_slamp);
        PLAN_CHECK(keep.n_sl_peak == prog->profile().n_sl_total);
    }
}

// ---------------------------------------------------------------------------
// 6b) 固定 θ（n_theta==0）预算：Hessian vv 固定部分 + NLL 固定-θ phsp scratch
//     （p2c-cache 实测校准：free_phsp_off nPhsp=10000 nPol=3 nAmp=2 时
//      HessianWorkspace=80B、NLL=528112B；计划须覆盖且与公式一致）
// ---------------------------------------------------------------------------
void test_fixed_theta_budgets(const fs::path& configs)
{
    std::printf("[6b] fixed-theta (n_theta==0) Hessian/NLL budget\n");
    const auto prog = build_program((configs / "free_phsp.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    PLAN_CHECK(prog->nTheta() == 0);
    const int n_polar = prog->nPolarizations();
    const int n_amp = prog->nAmplitudes();
    const auto layout = make_layout(*prog, {{200, 50, 0}});
    ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
    const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
    plan.validate();
    const auto& gpu = plan.per_gpu[0];
    // Hessian vv 固定部分：quad_vec(nAmp)+quad_r/i+grad_vec(2*nAmp) 即使 n_theta=0 也分配
    const std::size_t expect_hess = expected_hessian_bytes(n_amp, 0, 16);
    PLAN_CHECK(expect_hess == (std::size_t)n_amp * 16 + 16 + 2 * (std::size_t)n_amp * 8);
    PLAN_CHECK_MSG(gpu.hessian_workspace_bytes == expect_hess,
                   "n_theta=0 hessian budget must include vv fixed part");
    // NLL 非流式固定 θ 仍分配 phsp scratch：n_phsp*nPolar*ctComplex + 8
    const std::size_t phsp_scratch =
        (std::size_t)200 * static_cast<std::size_t>(n_polar) * 16 + 8;
    PLAN_CHECK_MSG(gpu.nll_workspace_bytes >= phsp_scratch,
                   "n_theta=0 non-streaming NLL budget must include phsp scratch");
    // v2.1：n_theta==0 时 hessian_transient 只含 segment 项（unified=0）。
    PLAN_CHECK(plan.hessian_segment_chunk_events == 200);
    PLAN_CHECK(plan.hessian_unified_chunk_events == 200);
    PLAN_CHECK(gpu.hessian_unified_transient_bytes == 0);
    PLAN_CHECK(gpu.hessian_transient_bytes == gpu.hessian_segment_transient_bytes);
    {
        const auto eh = expected_hessian_transient(plan, gpu, true);
        PLAN_CHECK(gpu.hessian_segment_transient_bytes == eh.segment);
        PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
        const auto eo = expected_output_full(plan, gpu, 250);
        PLAN_CHECK(gpu.output_momenta_bytes ==
                   (std::size_t)250 * prog->particles().size() * 32);
        PLAN_CHECK(gpu.output_full_bytes == eo.full);
        const auto eg = expected_gram_workspace(plan, gpu, true);
        PLAN_CHECK(gpu.gram_workspace_bytes == eg.total);
        // v2.2 batch API cache（N=max(200, stream,1)）+ n_theta==0 的 offset cache。
        const int stream_gpu =
            std::min(plan.phsp_stream_batch_events, gpu.n_phsp);
        const int ev_g = std::max(
            {expected_scan_per_gpu(plan.batch_scan_events, 1), stream_gpu, 1});
        check_batch_api_fields(plan, *prog, gpu, ev_g,
                               gpu.scan_ampcalc_cache_bytes,
                               "fixed-theta batch_api");
    }
    // v2.2：n_theta==0 也始终计入 offset cache——追加 0 事件样本使 offsets 各 +1
    // 行 → runtime_cache / scan_ampcalc / batch_api_ampcalc / cache 各 +8B。
    {
        const auto layout4 = make_layout(*prog, {{200, 50, 0, 0}});
        ctpwa::RuntimeSpec s4 = spec;
        s4.event_layout = layout4;
        const auto plan4 = ctpwa::buildFitExecutionPlan(s4, *prog, layout4);
        plan4.validate();
        const auto& g4 = plan4.per_gpu[0];
        PLAN_CHECK(g4.runtime_cache_bytes == gpu.runtime_cache_bytes + 8);
        PLAN_CHECK(g4.scan_ampcalc_cache_bytes ==
                   gpu.scan_ampcalc_cache_bytes + 8);
        PLAN_CHECK(g4.batch_api_ampcalc_cache_bytes ==
                   gpu.batch_api_ampcalc_cache_bytes + 8);
        PLAN_CHECK(g4.batch_api_cache_bytes == gpu.batch_api_cache_bytes + 8);
        PLAN_CHECK(g4.sl_table_peak_bytes == gpu.sl_table_peak_bytes);
        PLAN_CHECK(g4.sl_scratch_peak_bytes == gpu.sl_scratch_peak_bytes);
        PLAN_CHECK(g4.batch_api_sl_scratch_bytes ==
                   gpu.batch_api_sl_scratch_bytes);
    }
    // 流式固定 θ 不分配 phsp scratch（走 double_* 小项），预算仍 >0。
    const auto layout_s = make_layout(*prog, {{200, 50, 0}}, /*streaming=*/true);
    ctpwa::RuntimeSpec spec_s = make_fit_spec(1, 0, /*streaming=*/true);
    const auto plan_s = ctpwa::buildFitExecutionPlan(spec_s, *prog, layout_s);
    plan_s.validate();
    PLAN_CHECK(plan_s.per_gpu[0].hessian_workspace_bytes == expect_hess);
    PLAN_CHECK(plan_s.per_gpu[0].nll_workspace_bytes > 0);
    PLAN_CHECK_MSG(plan_s.per_gpu[0].nll_workspace_bytes <
                       plan.per_gpu[0].nll_workspace_bytes,
                   "streaming fixed-theta NLL should not reserve resident phsp scratch");
}

// ---------------------------------------------------------------------------
// 7) SL keep 规则（等价旧 planCasKeep，经 FitExecutionPlan.n_sl_peak /
//    sl_table_peak_bytes 验证）+ 合成 fix_var 配置
// ---------------------------------------------------------------------------
struct PlanKeepView {
    int n_sl_peak = 0;
    bool early = false;
    bool keep_slamp = false;
    std::size_t full_rows = 0;
    std::size_t sl_peak_bytes_0 = 0;
    std::size_t sl_bytes_full_0 = 0;
    bool ok = false;
};

PlanKeepView plan_keep_view(const ctpwa::AmpProgram& prog)
{
    PlanKeepView v;
    std::vector<std::vector<int>> events = {{30, 0, 0}};
    const auto layout = make_layout(prog, events);
    const ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
    const auto plan = ctpwa::buildFitExecutionPlan(spec, prog, layout);
    v.ok = true;
    v.n_sl_peak = plan.n_sl_peak;
    v.early = plan.early_sl_release;
    v.keep_slamp = plan.policy.keep_slamp;
    for (const auto& c : prog.chains())
        v.full_rows += (std::size_t)c.n_slcombs * (std::size_t)c.n_sigma;
    v.sl_peak_bytes_0 = plan.per_gpu[0].sl_table_peak_bytes;
    v.sl_bytes_full_0 = (std::size_t)30 * prog.nPolarizations() * v.full_rows * 16;
    return v;
}

// 生成双链（chain×JP 各 1 个）合成配置（与旧 test_precheck_plan 相同）：
//   R_KK: Jpsi→eta+r1, r1→Kp+Km；R_Keta: Jpsi→Kp+r2, r2→Km+eta
static std::string fix_config_text(const std::string& constraints)
{
    std::string y = R"YAML(Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}

Data:
  order: [Kp, Km, eta]
  data: [dat, "/__ctpwa_plan_missing__/data.dat"]
  phsp: [dat, "/__ctpwa_plan_missing__/phsp.dat"]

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

void test_sl_keep_rules(const fs::path& configs, const fs::path& tmpdir)
{
    std::printf("[7] SL keep rules (no-fix_var / fix_var / free_var / trans / var_equal)\n");

    // 7a) 无 fix_var 的现有配置：early peak == full == profile.n_sl_total
    for (const char* name : {"simple.yml", "no_trans.yml", "constraints_fix.yml",
                             "constraints_range.yml", "dupjp.yml"}) {
        const auto prog = build_program((configs / name).string());
        PLAN_CHECK_MSG(prog != nullptr, name);
        if (!prog) continue;
        const auto v = plan_keep_view(*prog);
        PLAN_CHECK_MSG(v.n_sl_peak == prog->profile().n_sl_total,
                  std::string(name) + ": peak " + std::to_string(v.n_sl_peak) +
                      " != profile.n_sl_total " +
                      std::to_string(prog->profile().n_sl_total));
        PLAN_CHECK_MSG(v.n_sl_peak == static_cast<int>(v.full_rows),
                  std::string(name) + ": peak != full rows");
        PLAN_CHECK_MSG(v.sl_peak_bytes_0 == v.sl_bytes_full_0,
                  std::string(name) + ": sl bytes != full formula");
        PLAN_CHECK_MSG(v.early, std::string(name) + ": expected early=true");
        PLAN_CHECK_MSG(!v.keep_slamp,
                  std::string(name) + ": keep_slamp must be env-only (false)");
    }

    // 7b) 合成 fix_var/free_var：keep 由 ParameterPlan 推导（sl_peak = 1/2/2/2）
    struct Case {
        const char* name;
        std::string constraints;
        int expect_peak;
        bool expect_early;
    };
    const std::vector<Case> cases = {
        {"fix_all.yml",
         "Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}", 1, true},
        {"fix_partial.yml",
         "Constraints:\n  fix_var: {r1_mass: 1.66}", 2, true},
        {"fix_freevar.yml",
         "Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}\n"
         "  free_var: [r1_mass]", 2, true},
        {"no_fix.yml", "", 2, true},
    };
    for (const Case& c : cases) {
        const auto path = write_text(tmpdir, c.name, fix_config_text(c.constraints));
        const auto prog = build_program(path);
        PLAN_CHECK_MSG(prog != nullptr, c.name);
        if (!prog) continue;
        const auto v = plan_keep_view(*prog);
        PLAN_CHECK_MSG(v.full_rows == 2, std::string(c.name) + ": full rows != 2");
        PLAN_CHECK_MSG(v.n_sl_peak == c.expect_peak,
                  std::string(c.name) + ": n_sl_peak " +
                      std::to_string(v.n_sl_peak) + " != " +
                      std::to_string(c.expect_peak));
        PLAN_CHECK_MSG(v.early == c.expect_early,
                  std::string(c.name) + ": early_sl_release mismatch");
        PLAN_CHECK_MSG(!v.keep_slamp,
                  std::string(c.name) + ": keep_slamp must be env-only (false)");
        const std::size_t exp_bytes =
            (std::size_t)30 * prog->nPolarizations() * (std::size_t)c.expect_peak * 16;
        PLAN_CHECK_MSG(v.sl_peak_bytes_0 == exp_bytes,
                  std::string(c.name) + ": sl_table_peak_bytes mismatch");
    }
    // 7b-2) CTPWA_KEEP_SLAMP 强制全表：fix_all 的 peak 应回到 2
    {
        const auto path = write_text(
            tmpdir, "keep_all.yml",
            fix_config_text("Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}"));
        const auto prog = build_program(path);
        PLAN_CHECK(prog != nullptr);
        if (prog) {
            setenv("CTPWA_KEEP_SLAMP", "1", 1);
            const auto v = plan_keep_view(*prog);
            unsetenv("CTPWA_KEEP_SLAMP");
            PLAN_CHECK(!v.early);
            PLAN_CHECK(v.keep_slamp);
            PLAN_CHECK(v.n_sl_peak == 2);
            PLAN_CHECK(v.sl_peak_bytes_0 == v.sl_bytes_full_0);
        }
    }

    // 7c) trans / var_equal：keep 为保守 superset；early=false 时全表
    {
        const auto prog = build_program((configs / "with_trans.yml").string());
        PLAN_CHECK(prog != nullptr);
        if (prog) {
            const auto v = plan_keep_view(*prog);
            PLAN_CHECK(v.full_rows == 3);
            PLAN_CHECK(v.n_sl_peak == 3);
            PLAN_CHECK(v.n_sl_peak <= static_cast<int>(v.full_rows));
            // trans 只关闭逐 JP 早释放；keep_slamp 仍为 env-only（false）。
            PLAN_CHECK(!v.early && !v.keep_slamp);
        }
    }
    {
        const auto prog = build_program((configs / "constraints_equal.yml").string());
        PLAN_CHECK(prog != nullptr);
        if (prog) {
            const auto v = plan_keep_view(*prog);
            PLAN_CHECK(v.full_rows == 1);
            PLAN_CHECK(v.n_sl_peak == 1);
            // 注：AmpProgram 当前仅以 trans 判定 early=false（var_equal 存在独立
            // 字段、未进 getConstraints）；此处 full_rows==n_sl_peak==1，early 与否
            // 不影响峰值；keep_slamp 必须保持 env-only（false）。
            PLAN_CHECK(!v.keep_slamp);
        }
    }
    for (const char* name : {"trans_multi.yml", "with_deep_trans.yml"}) {
        const auto prog = build_program((configs / name).string());
        PLAN_CHECK_MSG(prog != nullptr, name);
        if (!prog) continue;
        const auto v = plan_keep_view(*prog);
        PLAN_CHECK_MSG(v.full_rows > 0, std::string(name) + ": full rows 0");
        PLAN_CHECK_MSG(v.n_sl_peak > 0 &&
                      v.n_sl_peak <= static_cast<int>(v.full_rows),
                  std::string(name) + ": peak out of range");
        PLAN_CHECK_MSG(v.sl_peak_bytes_0 ==
                      (std::size_t)30 * prog->nPolarizations() *
                          (std::size_t)v.n_sl_peak * 16,
                  std::string(name) + ": sl bytes != n_sl_peak formula");
        PLAN_CHECK_MSG(!v.keep_slamp,
                  std::string(name) + ": keep_slamp must be env-only (false)");
        if (!v.early)
            PLAN_CHECK_MSG(v.n_sl_peak == static_cast<int>(v.full_rows),
                      std::string(name) + ": early=false must keep full table");
    }

    // 7d) example/config.yml（R_Keta / K1_1410 物理恢复，全保留）
    {
        fs::path example = configs.parent_path().parent_path() / "example" / "config.yml";
        if (!fs::exists(example)) example = configs / "example" / "config.yml";
        if (!fs::exists(example)) {
            std::printf("  (skip: example/config.yml not found)\n");
        } else {
            const auto prog = build_program(example.string());
            PLAN_CHECK_MSG(prog != nullptr, "example/config.yml");
            if (prog) {
                const auto v = plan_keep_view(*prog);
                PLAN_CHECK_MSG(v.full_rows == 4, "example: full rows " +
                                                std::to_string(v.full_rows) + " != 4");
                PLAN_CHECK_MSG(v.n_sl_peak == 4,
                          "example: n_sl_peak " + std::to_string(v.n_sl_peak) +
                              " != 4");
                PLAN_CHECK(v.n_sl_peak <= static_cast<int>(v.full_rows));
                PLAN_CHECK(!v.keep_slamp);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8) B3 / DeviceManager capacity（fake free 查询失败绝不回退 total_memory）
// ---------------------------------------------------------------------------
DeviceInfo fake_device(int index, std::size_t total, std::size_t free_b,
                       bool available = true, bool free_known = true)
{
    DeviceInfo d;
    d.index = index;
    d.name = "fake" + std::to_string(index);
    d.cc_major = 0;
    d.cc_minor = 0;
    d.total_memory = total;
    d.free_memory = free_b;
    d.available = available;
    d.type = DeviceType::GPU;
    d.free_memory_known = free_known;
    return d;
}

// ---------------------------------------------------------------------------
// 8b) precheck_peak_bytes：阶段峰值口径（含 writeResult result 分支与 Hessian 路径）
// ---------------------------------------------------------------------------
void test_precheck_peak_and_hessian_path_ranges(const fs::path& configs)
{
    std::printf("[8b] precheck_peak_bytes phase envelope & Hessian path ranges\n");

    // ---- 合成 GpuMemoryPlan：覆盖常驻、Hessian 第二份 runtime cache、各阶段峰 ----
    {
        ctpwa::GpuMemoryPlan g;
        g.resident_a_bytes = 100;
        g.sl_table_peak_bytes = 200;
        g.sl_table_aux_bytes = 300;
        g.runtime_cache_bytes = 400;
        g.nll_workspace_bytes = 50;
        g.hessian_workspace_bytes = 60;
        g.gram_bytes = 70;
        g.gram_double_bytes = 80;
        g.input_weights_bytes = 90;
        g.theta_bytes = 10;
        g.sl_scratch_peak_bytes = 11;
        g.gram_workspace_bytes = 12;
        g.hessian_transient_bytes = 13;
        g.scan_workspace_bytes = 14;
        g.scan_runtime_cache_bytes = 15;
        g.batch_a_bytes = 16;
        g.output_workspace_bytes = 20;
        g.output_result_final_bytes = 21;
        g.output_result_partial_bytes = 22;
        g.output_momenta_bytes = 23;
        g.output_misc_bytes = 24;
        g.output_full_bytes = 1000;   // writeInterf 分支（远大于 writeResult result）
        g.batch_api_cache_bytes = 17;
        const std::size_t persistent =
            100 + 200 + 300 + 400 + 50 + 60 + 70 + 80 + 90 + 10;
        const std::size_t hessian_rc = 400;
        // writeResult：output_workspace + batch_a + result branch
        const std::size_t write_result = 20 + 16 + (21 + 22 + 23 + 24);
        const std::size_t write_interf = 20 + 16 + 1000;
        PLAN_CHECK(g.precheck_peak_bytes(false) ==
                   persistent + hessian_rc + write_result);
        PLAN_CHECK(g.precheck_peak_bytes(true) ==
                   persistent + hessian_rc + write_interf);
        PLAN_CHECK(g.precheck_peak_bytes(true) > g.precheck_peak_bytes(false));
        // total_bytes() 只对 buildFitExecutionPlan 填充的 regions 求和；
        // 合成 plan 未填 regions → 0，确认预检峰值不依赖 total_bytes。
        PLAN_CHECK(g.total_bytes() == 0);
    }

    // ---- n_polar 不在 [2,10] 时：即使 hess_fast=true 也必须按 fallback 预估 ----
    {
        const auto prog = build_program((configs / "pol81.yml").string());
        PLAN_CHECK(prog != nullptr);
        if (prog) {
            const auto layout = make_layout(*prog, {{10, 10, 0}});
            ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
            const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
            plan.validate();
            check_plan_invariants(plan, "pol81-precheck");
            PLAN_CHECK(plan.n_polar == 81);
            PLAN_CHECK(plan.policy.hess_fast);   // 默认 fast 开关为 true
            const auto& gpu = plan.per_gpu[0];
            const auto eh = expected_hessian_transient(plan, gpu, true);
            PLAN_CHECK(gpu.hessian_segment_transient_bytes == eh.segment);
            PLAN_CHECK(gpu.hessian_transient_bytes == eh.total);
        }
    }
}

void test_device_manager_b3(const fs::path& configs)
{
    std::printf("[8] B3 / DeviceManager evaluate_plan_capacity & checkCapacity\n");
    const auto prog = build_program((configs / "simple.yml").string());
    PLAN_CHECK(prog != nullptr);
    if (!prog) return;
    const auto layout = make_layout(*prog, {{10, 20, 0}});
    ctpwa::RuntimeSpec spec = make_fit_spec(1, 0);
    const auto plan = ctpwa::buildFitExecutionPlan(spec, *prog, layout);
    const std::size_t need = plan.per_gpu[0].precheck_peak_bytes();
    PLAN_CHECK(need > 0);
    // 预检额外计入 Hessian 阶段的第二份 runtime cache；它不在 region 明细
    // 的 total_bytes 里，因此这里只检查单卡区块账本仍为正值。
    PLAN_CHECK(plan.per_gpu[0].total_bytes() > 0);
    // 仅 writeInterfResult 使用的 output_full 不计入默认预检；显式打开后
    // 峰值不得下降（用于确认可选写出路径没有被静默并入普通 fit 准入）。
    PLAN_CHECK(plan.per_gpu[0].precheck_peak_bytes(true) >= need);

    // 正常：free 充足 → OK；80% 阈值 → WARN；不足 → FAIL
    {
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, 10ULL << 30)};
        const auto ok = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(ok.overall == DeviceManager::CapacityStatus::OK);
        PLAN_CHECK(ok.capacity_known && !ok.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(ok));
    }
    {
        // free 恰为 need*1.1（>need 但 >80% 占用）→ WARN
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, need + need / 10)};
        const auto warn = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(warn.overall == DeviceManager::CapacityStatus::WARN);
        PLAN_CHECK(warn.capacity_known && !warn.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(warn));
    }
    {
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, need - 1)};
        const auto fail = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(fail.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(fail.failing_device == 0);
        PLAN_CHECK(fail.required_bytes == static_cast<double>(need));
        PLAN_CHECK(fail.available_bytes == static_cast<double>(need - 1));
        PLAN_CHECK(!fail.failing_buffer.empty());
        PLAN_CHECK(fail.breakdown.size() == plan.per_gpu[0].regions.size());
        // v2.2：预检 breakdown 覆盖 19 region（含 batch_api_cache），且总和 ==
        // total_bytes；need 是阶段并发峰值，不是 region 明细总和。
        {
            bool found_batch_api = false;
            double bsum = 0.0;
            for (const auto& [name, bytes] : fail.breakdown) {
                bsum += bytes;
                if (name == "batch_api_cache") {
                    found_batch_api = true;
                    PLAN_CHECK(bytes == static_cast<double>(
                                           plan.per_gpu[0].batch_api_cache_bytes));
                }
            }
            PLAN_CHECK(found_batch_api);
            PLAN_CHECK(plan.per_gpu[0].batch_api_cache_bytes > 0);
            PLAN_CHECK(bsum ==
                       static_cast<double>(plan.per_gpu[0].total_bytes()));
        }
        // 最大 region 作为 failing_buffer
        const ctpwa::RegionBudget* worst = nullptr;
        for (const auto& r : plan.per_gpu[0].regions)
            if (!worst || r.bytes > worst->bytes) worst = &r;
        PLAN_CHECK(worst && fail.failing_buffer == worst->name);
        // v2.1：已知容量不足 → 允许 CTPWA_SKIP_MEM_CHECK 跳过（skip_allowed=true）。
        PLAN_CHECK(fail.capacity_known && fail.skip_allowed);
        PLAN_CHECK(capacity_skip_allowed(fail));
    }
    // v2.2：容量只差 batch_api_cache 这一块也必须 FAIL（证明预检已覆盖 19th region）。
    {
        const std::size_t ba = plan.per_gpu[0].batch_api_cache_bytes;
        PLAN_CHECK(ba > 0 && need > ba + 1);
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, need - ba - 1)};
        const auto only_ba_fail = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(only_ba_fail.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(only_ba_fail.required_bytes == static_cast<double>(need));
        PLAN_CHECK(only_ba_fail.capacity_known && only_ba_fail.skip_allowed);
    }
    // B3 核心：free 查询失败（known=false）即使 free 数值看似足够也必须 FAIL，
    // 且不得回退 total_memory（total 很大）。
    {
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, 10ULL << 30, /*available=*/true,
                        /*free_known=*/false)};
        const auto fail = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(fail.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(fail.failing_device == 0);
        PLAN_CHECK(fail.failing_buffer == "(free memory query failed)");
        PLAN_CHECK(fail.available_bytes == 0.0);
        // v2.1：查询失败 → capacity_known=false；即使设置 CTPWA_SKIP_MEM_CHECK
        // 也不得跳过（skip_allowed=false / helper=false）。
        PLAN_CHECK(!fail.capacity_known && !fail.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(fail));
    }
    // B3：free==0（即使 total 很大）也显式 FAIL，绝不使用 total_memory。
    {
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, 0, /*available=*/true,
                        /*free_known=*/true)};
        const auto fail = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(fail.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(fail.failing_buffer == "(free memory query failed)");
        PLAN_CHECK(fail.available_bytes == 0.0);
        PLAN_CHECK(!fail.capacity_known && !fail.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(fail));
    }
    // 不可用设备 / 缺设备 / 空设备列表
    {
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, 10ULL << 30, /*available=*/false)};
        const auto fail = evaluate_plan_capacity(plan, devs, 0.8);
        PLAN_CHECK(fail.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(fail.failing_buffer == "(device unavailable)");
        PLAN_CHECK(!fail.capacity_known && !fail.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(fail));
    }
    {
        const auto empty = evaluate_plan_capacity(plan, {}, 0.8);
        PLAN_CHECK(empty.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(empty.failing_buffer == "(no devices)");
        PLAN_CHECK(!empty.capacity_known && !empty.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(empty));
    }
    {
        // 2 卡计划（primary=1）只有 1 个设备 → FAIL 缺设备 1
        const auto layout2 = make_layout(*prog, {{10, 20, 0}, {5, 5, 0}});
        ctpwa::RuntimeSpec s2 = make_fit_spec(2, 1);
        const auto plan2 = ctpwa::buildFitExecutionPlan(s2, *prog, layout2);
        std::vector<DeviceInfo> devs = {
            fake_device(0, 100ULL << 30, 10ULL << 30)};
        const auto miss = evaluate_plan_capacity(plan2, devs, 0.8);
        PLAN_CHECK(miss.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(miss.failing_device == 1);
        PLAN_CHECK(miss.failing_buffer == "(device missing)");
        PLAN_CHECK(!miss.capacity_known && !miss.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(miss));
        // 补上 device 1（free 足够）→ OK
        devs.push_back(fake_device(1, 100ULL << 30, 10ULL << 30));
        const auto ok2 = evaluate_plan_capacity(plan2, devs, 0.8);
        PLAN_CHECK(ok2.overall == DeviceManager::CapacityStatus::OK);
        PLAN_CHECK(ok2.capacity_known && !ok2.skip_allowed);
        // device 1 查询失败 → FAIL 1（device 0 正常也不掩盖）
        devs[1] = fake_device(1, 100ULL << 30, 10ULL << 30, true, false);
        const auto fail1 = evaluate_plan_capacity(plan2, devs, 0.8);
        PLAN_CHECK(fail1.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(fail1.failing_device == 1);
        PLAN_CHECK(fail1.failing_buffer == "(free memory query failed)");
        PLAN_CHECK(!fail1.capacity_known && !fail1.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(fail1));
        // 2 卡都已知不足 → 允许 skip；一卡已知不足 + 另一卡查询失败 → 不得 skip。
        std::vector<DeviceInfo> oom = {
            fake_device(0, 100ULL << 30, 1),
            fake_device(1, 100ULL << 30, 1)};
        const auto oom_r = evaluate_plan_capacity(plan2, oom, 0.8);
        PLAN_CHECK(oom_r.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(oom_r.capacity_known && oom_r.skip_allowed);
        PLAN_CHECK(capacity_skip_allowed(oom_r));
        oom[1] = fake_device(1, 100ULL << 30, 10ULL << 30, true, false);
        const auto mixed = evaluate_plan_capacity(plan2, oom, 0.8);
        PLAN_CHECK(mixed.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(!mixed.capacity_known && !mixed.skip_allowed);
        PLAN_CHECK(!capacity_skip_allowed(mixed));
    }
    // 旧标量 checkCapacity(events_per_gpu,...) 在 CPU 真设备上仍 OK / 超大 FAIL，
    // 且 DeviceManager::detect() 的 CPU 伪设备 free_memory_known=true。
    {
        DeviceManager dm;
        dm.detect();
        PLAN_CHECK(dm.numDevices() >= 1);
        if (dm.numDevices() >= 1) {
            PLAN_CHECK(dm.device(0).free_memory_known);
            PLAN_CHECK(dm.device(0).free_memory > 0);
        }
        const auto small = dm.checkCapacity(std::vector<int>{1000}, 4, 3, 1, 3,
                                            true);
        PLAN_CHECK(small.overall == DeviceManager::CapacityStatus::OK);
        PLAN_CHECK(small.capacity_known && !small.skip_allowed);
        const auto huge = dm.checkCapacity(std::vector<int>{1000000000}, 28, 3,
                                           2, 3, true);
        PLAN_CHECK(huge.overall == DeviceManager::CapacityStatus::FAIL);
        PLAN_CHECK(huge.capacity_known && huge.skip_allowed);
        PLAN_CHECK(capacity_skip_allowed(huge));
        // 新入口：合法 plan → OK
        const auto cap = dm.checkCapacity(plan, 0.8);
        PLAN_CHECK(cap.overall == DeviceManager::CapacityStatus::OK);
        PLAN_CHECK(cap.capacity_known && !cap.skip_allowed);
        // 非法 plan（篡改 region 外字段）→ checkCapacity(plan) 先 validate 抛错
        ctpwa::FitExecutionPlan bad = plan;
        bad.per_gpu[0].resident_a_bytes += 1;
        PLAN_CHECK(throws_runtime_error([&] { (void)dm.checkCapacity(bad, 0.8); }));
    }
}

}  // namespace

int main(int argc, char** argv)
{
    // 测试默认 chunk 公式前清掉可能影响的外部 env（测试内部会显式 set/unset）。
    unsetenv("CTPWA_WR_BATCH");
    unsetenv("CTPWA_TRUTH_BATCH");
    unsetenv("CTPWA_NO_PROP6");
    unsetenv("CTPWA_NO_KIN");
    unsetenv("CTPWA_NO_STATIC");
    unsetenv("CTPWA_KEEP_SLAMP");
    unsetenv("CTPWA_JIT");
    unsetenv("CTPWA_NO_JIT");
    unsetenv("CTPWA_SL_BATCH_MB");
    unsetenv("CTPWA_HESS_CHUNK");
    unsetenv("CTPWA_UH_CHUNK");
    unsetenv("CTPWA_AD");
    unsetenv("CTPWA_NO_LIFT");
    unsetenv("CTPWA_LIFT_GRAD");
    unsetenv("CTPWA_NO_BWR_SPEC");
    unsetenv("CTPWA_HESS_FAST");

    const fs::path configs = locate_configs(argc, argv);
    const fs::path tmpdir = fs::temp_directory_path() /
        ("ctpwa_fit_plan_" + std::to_string(std::random_device{}()));
    fs::create_directories(tmpdir);
    std::printf("configs: %s\ntmpdir: %s\n", configs.string().c_str(),
                tmpdir.string().c_str());

    try {
        test_runtime_spec_and_resolve();
        test_batch_and_toymc_plan(configs);
        test_fit_plan_single_gpu(configs);
        test_fit_plan_multi_gpu(configs);
        test_streaming_and_invalid_layouts(configs);
        test_chunks_and_env(configs);
        test_fixed_theta_budgets(configs);
        test_sl_keep_rules(configs, tmpdir);
        test_precheck_peak_and_hessian_path_ranges(configs);
        test_device_manager_b3(configs);
    } catch (const std::exception& e) {
        std::printf("  FAIL unexpected exception: %s\n", e.what());
        ++g_fail;
    }

    std::error_code ec;
    fs::remove_all(tmpdir, ec);

    if (g_fail == 0) {
        std::printf("all fit execution plan tests passed\n");
        return 0;
    }
    std::printf("%d check(s) failed\n", g_fail);
    return 1;
}
