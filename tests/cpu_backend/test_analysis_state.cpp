// tests/cpu_backend/test_analysis_state.cpp — EventData / AnalysisState / FitSnapshot
// host/CPU 单测（M2 / Phase 2B；设计 §3.2–§3.4、§4.2、§4.3、§4.6）。
//
// 覆盖：
//   * EventData：不可变访问器、resident offsets（含 phsp_freed 主表相对约定）、
//     权重所有权/Σw/release 幂等、builder 校验与失败清理、move/析构安全；
//   * AnalysisState：adopt 初始版本/ready、ensureAmplitudes/ensureGram 两级同步、
//     版本/epoch 规则、输入校验失败不改状态、ops 异常失效与恢复、NLL-like 不重建
//     Gram、nθ==0 路径、phsp_freed 不可重建 Gram、invalidateAll/release；
//   * FitSnapshot：版本/epoch 检查、不可拷贝/移动、accessor 失效、弱令牌（state
//     销毁后报错而非 UAF）、EventData 生命周期令牌（EventData 先析构 / release /
//     move 后 events() 抛 logic_error 而非 UAF）、EventData release 检查、两 state
//     实例隔离与多 snapshot 隔离。
//
/* 构建/运行（可复现命令；不修改 build_and_run.sh）：
   ROOT=$PWD
   TORCH_INC="$(python3 -c 'import torch.utils.cpp_extension as c; print(" ".join("-I"+p for p in c.include_paths()))' 2>/dev/null)"
   TORCH_LIB="$(python3 -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"lib"))')"
   CONDA="${CONDA_PREFIX:-/usr/local}"
   mkdir -p build/cpu_backend
   g++ -std=c++17 -O2 -fopenmp -DCTPWA_BACKEND_CPU -DCTPWA_DOUBLE_COMPLEX \
       -Wall -Wextra -Wno-unused-parameter \
       -Iinclude/cpu_shims -Iinclude -Iinclude/config -Iinclude/model -Iinclude/device \
       -Iinclude/amplitude -Iinclude/parameters -Iinclude/fit -Iinclude/io \
       -Iinclude/output -Iinclude/app -I"$CONDA/include" $TORCH_INC \
       -x c++ src/app/EventData.cu -x none \
       -x c++ src/app/AnalysisState.cu -x none \
       -x c++ src/fit/EventCounts.cu -x none \
       -x c++ src/device/AllocLedger.cu -x none \
       -x c++ src/config/Config.cu -x none \
       src/device/Backend.cpp tests/cpu_backend/test_analysis_state.cpp \
       -L"$TORCH_LIB" -L"$CONDA/lib" -ltorch -ltorch_cpu -lc10 -lyaml-cpp \
       -Wl,-rpath,"$TORCH_LIB" -Wl,-rpath,"$CONDA/lib" \
       -o build/cpu_backend/test_analysis_state
   ./build/cpu_backend/test_analysis_state
*/
//
// 说明：Config.cu / yaml-cpp 仅用于验证 EventDataBuilder 从真实 ConfigParser 复制
// data order/particles/data files（以及 metadata 缺失时的校验）；若环境无 yaml-cpp，
// 可删去 test_event_data_config_metadata() 并去掉 Config.cu/-lyaml-cpp。
#include <AnalysisState.h>
#include <EventData.h>
#include <FitSnapshot.h>

#include <AllocLedger.h>
#include <ComplexType.h>
#include <EventCounts.h>

#include <cuda_runtime.h>

#include <type_traits>
#include <utility>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

#define EXPECT(cond)                                                          \
    do {                                                                      \
        ++g_checks;                                                           \
        if (!(cond)) {                                                        \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);     \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

void section(const char* name) { std::printf("[case] %s\n", name); }

template <class Fn>
bool throws_invalid_argument(Fn&& fn)
{
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

template <class Fn>
bool throws_logic_error(Fn&& fn)
{
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return false;   // invalid_argument 也派生自 logic_error；这里要求严格 logic_error
    } catch (const std::logic_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

template <class Fn>
bool throws_runtime_error(Fn&& fn)
{
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// 捕获纯 std::logic_error（不含 invalid_argument）的 what()；未抛/类型不符返回空串。
template <class Fn>
std::string logic_error_what(Fn&& fn)
{
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return {};
    } catch (const std::logic_error& e) {
        return e.what();
    } catch (...) {
        return {};
    }
    return {};
}

bool text_contains(const std::string& text, const char* needle)
{
    return text.find(needle) != std::string::npos;
}

struct Versions {
    uint64_t theta = 0;
    uint64_t amp = 0;
    uint64_t gram = 0;
    uint64_t epoch = 0;
};

Versions versions(const ctpwa::AnalysisState& s)
{
    return Versions{s.thetaVersion(), s.amplitudeVersion(), s.gramVersion(), s.epoch()};
}

bool same_versions(const Versions& a, const Versions& b)
{
    return a.theta == b.theta && a.amp == b.amp && a.gram == b.gram && a.epoch == b.epoch;
}

// 所有公开访问器都因 epoch/token 失效而抛 std::logic_error（valid() 为 false）。
bool snapshot_stale_and_all_throw(const ctpwa::FitSnapshot& snap)
{
    if (snap.valid()) return false;
    return throws_logic_error([&] { (void)snap.events(); }) &&
           throws_logic_error([&] { (void)snap.thetaVersion(); }) &&
           throws_logic_error([&] { (void)snap.amplitudeVersion(); }) &&
           throws_logic_error([&] { (void)snap.gramVersion(); }) &&
           throws_logic_error([&] { (void)snap.epoch(); }) &&
           throws_logic_error([&] { (void)snap.theta(); }) &&
           throws_logic_error([&] { (void)snap.thetaHost(); }) &&
           throws_logic_error([&] { (void)snap.amplitudes(); }) &&
           throws_logic_error([&] { (void)snap.gram(); });
}

torch::Tensor make_theta(std::initializer_list<double> vals)
{
    std::vector<double> v(vals);
    return torch::tensor(v, torch::TensorOptions().dtype(torch::kFloat64)
                                .device(torch::kCPU));
}

torch::Tensor make_theta_f32(std::initializer_list<double> vals)
{
    std::vector<float> v(vals.begin(), vals.end());
    return torch::tensor(v, torch::TensorOptions().dtype(torch::kFloat32)
                                .device(torch::kCPU));
}

torch::Tensor make_empty_theta()
{
    return torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64)
                                 .device(torch::kCPU));
}

torch::Tensor make_empty_theta_f32()
{
    return torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32)
                                 .device(torch::kCPU));
}

std::vector<double> host_values(const torch::Tensor& t)
{
    std::vector<double> out;
    if (!t.defined() || t.numel() == 0) return out;
    auto cpu = t.detach().to(torch::kCPU).contiguous();
    const double* p = cpu.data_ptr<double>();
    out.assign(p, p + t.numel());
    return out;
}

// ---------------------------------------------------------------------------
// 测试夹具：最小 EventData（零事件，仅用于 snapshot(events) 绑定）
// ---------------------------------------------------------------------------

ctpwa::EventData make_minimal_event_data()
{
    ConfigParser cfg;   // 默认构造：空 metadata；builder 不要求 Data 存在
    ctpwa::AmplitudeLayout g;
    g.n_amplitudes = 2;
    g.n_polar = 1;
    g.n_polar_total = 1;
    g.nSLvectors = {2};
    return ctpwa::EventDataBuilder(cfg)
        .setLayout(g, {{0, 0}})
        .setMomenta(ctpwa::EventData::Vp4All(1))
        .build();
}

struct CacheBundle {
    ctpwa::AmplitudeCache amps;
    ctpwa::GramCache gram;
};

CacheBundle make_caches(bool phsp_freed = false)
{
    CacheBundle b;
    b.amps.n_amplitudes = 2;
    b.amps.n_polar = 1;
    b.amps.float_amps = false;
    b.amps.phsp_freed = phsp_freed;
    b.amps.d_all_amplitudes.resize(1);
    b.amps.d_all_amplitudes.at(0).allocate(0, 8);
    b.gram.d_phsp_matrix.allocate_bytes(0, 2 * 2 * sizeof(ctComplex));
    if (phsp_freed) {
        b.gram.d_phsp_matrix_double.allocate_bytes(
            0, 2 * 2 * sizeof(cuDoubleComplex));
    }
    return b;
}

// 假 ops：不碰真实 CUDA/kernel，只记录调用、输入 θ 与缓存对象身份，可注入异常。
struct FakeOps {
    int n_theta = 0;
    int recompute_calls = 0;
    int rebuild_calls = 0;
    bool throw_recompute = false;
    bool throw_rebuild = false;

    // recompute 观测
    bool recompute_theta_defined = false;
    bool recompute_theta_float64 = false;
    int recompute_theta_numel = -1;
    std::vector<double> recompute_theta;
    void* recompute_amp0 = nullptr;

    // rebuild 观测
    int rebuild_amp_n = -1;
    void* rebuild_amp0 = nullptr;
    void* rebuild_gram = nullptr;

    ctpwa::FitAmplitudeOps ops()
    {
        ctpwa::FitAmplitudeOps o;
        o.n_theta = n_theta;
        o.recompute_resident = [this](const torch::Tensor& theta,
                                      ctpwa::AmplitudeCache& out) {
            ++recompute_calls;
            if (throw_recompute)
                throw std::runtime_error("fake recompute_resident failure");
            recompute_theta_defined = theta.defined();
            recompute_theta_float64 =
                theta.defined() && theta.scalar_type() == torch::kFloat64;
            recompute_theta_numel =
                theta.defined() ? static_cast<int>(theta.numel()) : -1;
            recompute_theta = host_values(theta);
            recompute_amp0 = out.d_all_amplitudes.empty()
                ? nullptr
                : static_cast<void*>(out.d_all_amplitudes[0]);
        };
        o.rebuild_gram = [this](const ctpwa::AmplitudeCache& amps,
                                ctpwa::GramCache& out) {
            ++rebuild_calls;
            if (throw_rebuild)
                throw std::runtime_error("fake rebuild_gram failure");
            rebuild_amp_n = amps.n_amplitudes;
            rebuild_amp0 = amps.d_all_amplitudes.empty()
                ? nullptr
                : static_cast<void*>(amps.d_all_amplitudes[0]);
            rebuild_gram = static_cast<void*>(out.d_phsp_matrix.data());
        };
        return o;
    }
};

void adopt_ready(ctpwa::AnalysisState& state, FakeOps& fake, bool phsp_freed,
                 const torch::Tensor& initial_theta)
{
    fake.n_theta = initial_theta.defined()
        ? static_cast<int>(initial_theta.numel())
        : 0;
    CacheBundle c = make_caches(phsp_freed);
    state.adoptCaches(std::move(c.amps), std::move(c.gram), initial_theta,
                      fake.ops());
}

// ===========================================================================
// 0) 类型属性（static_assert）
// ===========================================================================
void test_static_type_properties()
{
    section("static type properties");
    static_assert(!std::is_copy_constructible_v<ctpwa::EventData>);
    static_assert(!std::is_copy_assignable_v<ctpwa::EventData>);
    static_assert(std::is_move_constructible_v<ctpwa::EventData>);
    static_assert(std::is_move_assignable_v<ctpwa::EventData>);

    static_assert(!std::is_copy_constructible_v<ctpwa::AnalysisState>);
    static_assert(!std::is_copy_assignable_v<ctpwa::AnalysisState>);
    static_assert(!std::is_move_constructible_v<ctpwa::AnalysisState>);
    static_assert(!std::is_move_assignable_v<ctpwa::AnalysisState>);

    static_assert(!std::is_default_constructible_v<ctpwa::FitSnapshot>);
    static_assert(!std::is_copy_constructible_v<ctpwa::FitSnapshot>);
    static_assert(!std::is_copy_assignable_v<ctpwa::FitSnapshot>);
    static_assert(!std::is_move_constructible_v<ctpwa::FitSnapshot>);
    static_assert(!std::is_move_assignable_v<ctpwa::FitSnapshot>);
    static_assert(!std::is_constructible_v<ctpwa::FitSnapshot,
                                           const ctpwa::AnalysisState&,
                                           const ctpwa::EventData&>);
    EXPECT(true);
}

// ===========================================================================
// 1) EventData：只读访问器 / offsets / Σw / 所有权 / release
// ===========================================================================
void test_event_data_resident_layout()
{
    section("EventData resident layout & read-only accessors");
    ConfigParser cfg;
    ctpwa::AmplitudeLayout g;
    g.n_amplitudes = 3;
    g.n_polar = 2;
    g.n_polar_total = 2;
    g.nSLvectors = {2, 1};
    g.float_amps = false;
    g.phsp_freed = false;

    const std::vector<std::vector<int>> events = {{2, 3}, {1, 2}};
    ctpwa::EventData::Vp4All mom(2);
    mom[0]["pi0"] = std::vector<LorentzVector>(5);
    mom[1]["pi0"] = std::vector<LorentzVector>(3);

    ctpwa::EventData data = ctpwa::EventDataBuilder(cfg)
                                .setLayout(g, events)
                                .setMomenta(mom)
                                .build();

    EXPECT(data.nGpus() == 2);
    EXPECT(data.events() == events);
    EXPECT(data.layout().n_gpus == 2);
    EXPECT(data.layout().events == events);
    EXPECT(data.eventsOffsets().size() == 2);
    EXPECT(data.eventsOffsets()[0] == (std::vector<int>{0, 2, 5}));
    EXPECT(data.eventsOffsets()[1] == (std::vector<int>{0, 1, 3}));
    EXPECT(data.ampOffsets().size() == 2);
    // PA = n_polar * n_amplitudes = 2 * 3 = 6
    EXPECT(data.ampOffsets()[0] == (std::vector<int>{0, 12, 30}));
    EXPECT(data.ampOffsets()[1] == (std::vector<int>{0, 6, 18}));

    const ctpwa::EventCounts c = data.counts();
    EXPECT(c.phsp == 3 && c.data == 5 && c.bkg == 0);
    EXPECT(c.n_gpus == 2 && c.total() == 8);

    EXPECT(data.momenta().size() == 2);
    EXPECT(data.momenta()[0].at("pi0").size() == 5);
    EXPECT(data.momenta()[1].at("pi0").size() == 3);

    EXPECT(data.amplitudeLayout().n_amplitudes == 3);
    EXPECT(data.amplitudeLayout().n_polar == 2);
    EXPECT(data.amplitudeLayout().n_polar_total == 2);
    EXPECT(data.amplitudeLayout().nSLvectors == (std::vector<int>{2, 1}));
    EXPECT(data.amplitudeLayout().float_amps == false);
    EXPECT(data.amplitudeLayout().phsp_freed == false);

    // 无权重：Σw 按事件数计；权重向量规范化为 n_gpus 个 nullptr。
    EXPECT(data.dataWeights().size() == 2 && data.dataWeights()[0] == nullptr &&
          data.dataWeights()[1] == nullptr);
    EXPECT(data.phspWeights().size() == 2 && data.phspWeights()[0] == nullptr);
    EXPECT(data.bkgWeights().size() == 2 && data.bkgWeights()[1] == nullptr);
    EXPECT(data.dataTotalWeight() == 5.0);
    EXPECT(data.phspTotalWeight() == 3.0);
    EXPECT(data.bkgIntegral() == 0.0);
    EXPECT(!data.released());

    // 默认 ConfigParser 无 metadata → 副本为空（非空 metadata 见下方真实 config 用例）。
    EXPECT(data.dataOrder().empty());
    EXPECT(data.particles().empty());
    EXPECT(data.dataFiles().empty());
}

void test_event_data_freed_layout()
{
    section("EventData phsp_freed main-table-relative offsets");
    ConfigParser cfg;
    ctpwa::AmplitudeLayout g;
    g.n_amplitudes = 2;
    g.n_polar = 1;
    g.n_polar_total = 1;
    g.nSLvectors = {2};
    g.phsp_freed = true;

    const std::vector<std::vector<int>> events = {{5, 4, 2}, {3, 1, 0}};
    ctpwa::EventData::Vp4All mom(2);
    mom[0]["pi0"] = std::vector<LorentzVector>(11);
    mom[1]["pi0"] = std::vector<LorentzVector>(4);

    ctpwa::EventData data = ctpwa::EventDataBuilder(cfg)
                                .setLayout(g, events)
                                .setMomenta(mom)
                                .build();
    // events_offsets 仍是全样本累积（四动量索引）
    EXPECT(data.eventsOffsets()[0] == (std::vector<int>{0, 5, 9, 11}));
    EXPECT(data.eventsOffsets()[1] == (std::vector<int>{0, 3, 4, 4}));
    // amp_offsets 为主表相对约定（data=0）：{0, 0, N_data·PA, (N_data+N_bkg)·PA}
    EXPECT(data.ampOffsets()[0] == (std::vector<int>{0, 0, 8, 12}));
    EXPECT(data.ampOffsets()[1] == (std::vector<int>{0, 0, 2, 2}));
    EXPECT(data.amplitudeLayout().phsp_freed);
    EXPECT(data.phspTotalWeight() == 8.0);
    EXPECT(data.dataTotalWeight() == 5.0);
    EXPECT(data.bkgIntegral() == 2.0);
}

void test_event_data_weights_ownership()
{
    section("EventData weight ownership, Σw & release (ledger-checked)");
    ctpwa::ledger::setEnabled(true);
    ctpwa::ledger::reset();

    ConfigParser cfg;
    ctpwa::AmplitudeLayout g;
    g.n_amplitudes = 2;
    g.n_polar = 1;
    g.n_polar_total = 1;
    g.nSLvectors = {2};
    ctpwa::EventData::Vp4All mom(1);
    mom[0]["pi0"] = std::vector<LorentzVector>(7);

    // --- 8a) 权重接管、Σw、release 释放、幂等 ---
    double* d_w = nullptr;
    double* p_w = nullptr;
    double* b_w = nullptr;
    EXPECT(cudaMalloc(&d_w, 2 * sizeof(double)) == cudaSuccess);
    EXPECT(cudaMalloc(&p_w, 3 * sizeof(double)) == cudaSuccess);
    EXPECT(cudaMalloc(&b_w, 2 * sizeof(double)) == cudaSuccess);
    const double d_h[2] = {2.0, 3.5};
    const double p_h[3] = {1.0, 2.0, 4.0};
    const double b_h[2] = {0.5, 1.5};
    EXPECT(cudaMemcpy(d_w, d_h, sizeof(d_h), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT(cudaMemcpy(p_w, p_h, sizeof(p_h), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT(cudaMemcpy(b_w, b_h, sizeof(b_h), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT(ctpwa::ledger::snapshot().live_count == 3);
    {
        ctpwa::EventData data = ctpwa::EventDataBuilder(cfg)
                                    .setLayout(g, {{3, 2, 2}})
                                    .setMomenta(mom)
                                    .setWeights({d_w}, {p_w}, {b_w})
                                    .build();
        EXPECT(data.dataWeights().size() == 1 && data.dataWeights()[0] == d_w);
        EXPECT(data.phspWeights().size() == 1 && data.phspWeights()[0] == p_w);
        EXPECT(data.bkgWeights().size() == 1 && data.bkgWeights()[0] == b_w);
        EXPECT(std::fabs(data.dataTotalWeight() - 5.5) < 1e-15);
        EXPECT(std::fabs(data.phspTotalWeight() - 7.0) < 1e-15);
        EXPECT(std::fabs(data.bkgIntegral() - 2.0) < 1e-15);
        EXPECT(ctpwa::ledger::snapshot().live_count == 3);

        data.release();
        EXPECT(data.released());
        EXPECT(data.dataWeights().empty());
        EXPECT(data.phspWeights().empty());
        EXPECT(data.bkgWeights().empty());
        EXPECT(data.nGpus() == 0);
        EXPECT(data.events().empty());
        EXPECT(data.momenta().empty());
        EXPECT(data.dataTotalWeight() == 0.0);
        EXPECT(data.phspTotalWeight() == 0.0);
        EXPECT(data.bkgIntegral() == 0.0);
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
        data.release();   // 幂等
        EXPECT(data.released());
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }
    EXPECT(ctpwa::ledger::snapshot().live_count == 0);

    // --- 8b) builder 接管后未 build 即析构：必须释放权重 ---
    {
        double* w = nullptr;
        EXPECT(cudaMalloc(&w, 2 * sizeof(double)) == cudaSuccess);
        EXPECT(ctpwa::ledger::snapshot().live_count == 1);
        {
            ctpwa::EventDataBuilder b(cfg);
            b.setLayout(g, {{3, 2, 2}}).setMomenta(mom).setWeights({w}, {}, {});
            EXPECT(ctpwa::ledger::snapshot().live_count == 1);
        }
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }

    // --- 8c) build 失败（权重长度错误 / 布局错误）：builder 析构清理已接管权重 ---
    {
        double* w = nullptr;
        EXPECT(cudaMalloc(&w, 2 * sizeof(double)) == cudaSuccess);
        EXPECT(ctpwa::ledger::snapshot().live_count == 1);
        ctpwa::EventData::Vp4All mom2(2);
        mom2[0]["pi0"] = std::vector<LorentzVector>(7);
        mom2[1]["pi0"] = std::vector<LorentzVector>(2);
        {
            ctpwa::EventDataBuilder b(cfg);
            // 2 卡事件但只提供 1 卡权重 → build() 抛 invalid_argument
            b.setLayout(g, {{3, 2, 2}, {1, 1, 0}})
                .setMomenta(mom2)
                .setWeights({w}, {}, {});
            EXPECT(throws_invalid_argument([&] { (void)b.build(); }));
        }
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }
    {
        double* w = nullptr;
        EXPECT(cudaMalloc(&w, 2 * sizeof(double)) == cudaSuccess);
        {
            ctpwa::AmplitudeLayout bad = g;
            bad.n_amplitudes = 5;   // sum(nSLvectors)=2 != 5
            ctpwa::EventDataBuilder b(cfg);
            b.setLayout(bad, {{3, 2, 2}}).setMomenta(mom).setWeights({w}, {}, {});
            EXPECT(throws_invalid_argument([&] { (void)b.build(); }));
        }
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }

    // --- 8d) setWeights 覆盖：旧指针释放，新指针保留（同一指针不二次释放）---
    {
        double* w1 = nullptr;
        double* w2 = nullptr;
        EXPECT(cudaMalloc(&w1, 2 * sizeof(double)) == cudaSuccess);
        EXPECT(cudaMalloc(&w2, 2 * sizeof(double)) == cudaSuccess);
        EXPECT(ctpwa::ledger::snapshot().live_count == 2);
        ctpwa::EventData retained = [&] {
            ctpwa::EventDataBuilder b(cfg);
            b.setLayout(g, {{3, 2, 2}}).setMomenta(mom).setWeights({w1}, {}, {});
            b.setWeights({w2}, {}, {});   // w1 应被释放
            EXPECT(ctpwa::ledger::snapshot().live_count == 1);
            b.setWeights({w2}, {}, {});   // 重复传入同一指针：不得二次释放
            EXPECT(ctpwa::ledger::snapshot().live_count == 1);
            return b.build();
        }();
        EXPECT(retained.dataWeights().size() == 1 && retained.dataWeights()[0] == w2);
        EXPECT(ctpwa::ledger::snapshot().live_count == 1);
        retained.release();
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }

    // --- 8e) builder move 转移权重所有权：源对象不再释放 ---
    {
        double* w = nullptr;
        EXPECT(cudaMalloc(&w, 2 * sizeof(double)) == cudaSuccess);
        ctpwa::EventData moved = [&] {
            ctpwa::EventDataBuilder b(cfg);
            b.setLayout(g, {{3, 2, 2}}).setMomenta(mom).setWeights({w}, {}, {});
            ctpwa::EventDataBuilder b2(std::move(b));
            EXPECT(ctpwa::ledger::snapshot().live_count == 1);
            return b2.build();
        }();
        EXPECT(moved.dataWeights().size() == 1 && moved.dataWeights()[0] == w);
        EXPECT(ctpwa::ledger::snapshot().live_count == 1);
        moved.release();
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }

    // --- 8f) 带权重的 EventData move 赋值：旧所有者权重被释放，不泄漏/不双释放 ---
    {
        double* wa = nullptr;
        double* wb = nullptr;
        EXPECT(cudaMalloc(&wa, 2 * sizeof(double)) == cudaSuccess);
        EXPECT(cudaMalloc(&wb, 2 * sizeof(double)) == cudaSuccess);
        ctpwa::EventData a = ctpwa::EventDataBuilder(cfg)
                                 .setLayout(g, {{3, 2, 2}})
                                 .setMomenta(mom)
                                 .setWeights({wa}, {}, {})
                                 .build();
        ctpwa::EventData b = ctpwa::EventDataBuilder(cfg)
                                 .setLayout(g, {{3, 2, 2}})
                                 .setMomenta(mom)
                                 .setWeights({wb}, {}, {})
                                 .build();
        EXPECT(ctpwa::ledger::snapshot().live_count == 2);
        a = std::move(b);
        EXPECT(ctpwa::ledger::snapshot().live_count == 1);
        EXPECT(a.dataWeights().size() == 1 && a.dataWeights()[0] == wb);
        EXPECT(b.released());
        a.release();
        EXPECT(ctpwa::ledger::snapshot().live_count == 0);
    }

    ctpwa::ledger::reset();
    ctpwa::ledger::setEnabled(false);
}

void test_event_data_config_metadata()
{
    section("EventDataBuilder copies ConfigParser metadata");
    namespace fs = std::filesystem;
    const fs::path cfg_path =
        fs::temp_directory_path() / "ctpwa_test_analysis_state_config.yml";
    {
        std::ofstream out(cfg_path);
        out << "Particles:\n"
               "  pi0:\n"
               "    J: 0\n"
               "    P: -1\n"
               "    mass: 0.135\n"
               "  eta:\n"
               "    J: 0\n"
               "    P: -1\n"
               "    mass: 0.548\n"
               "Data:\n"
               "  order: [pi0, eta]\n"
               "  data: [dat, \"/tmp/ctpwa_missing_data.dat\"]\n"
               "  phsp: [dat, \"/tmp/ctpwa_missing_phsp.dat\"]\n"
               "  data_weights: [dat, \"/tmp/ctpwa_missing_w.dat\"]\n";
    }
    ConfigParser cfg(cfg_path.string());
    EXPECT(cfg.isValid());

    ctpwa::AmplitudeLayout g;
    g.n_amplitudes = 2;
    g.n_polar = 1;
    g.n_polar_total = 1;
    g.nSLvectors = {2};
    ctpwa::EventData::Vp4All mom(1);
    mom[0]["pi0"] = std::vector<LorentzVector>(3);
    mom[0]["eta"] = std::vector<LorentzVector>(3);

    ctpwa::EventData data = ctpwa::EventDataBuilder(cfg)
                                .setLayout(g, {{2, 1}})
                                .setMomenta(mom)
                                .build();
    EXPECT(data.dataOrder() == (std::vector<std::string>{"pi0", "eta"}));
    EXPECT(data.particles().size() == 2);
    EXPECT(data.particles()[0].name == "pi0");
    EXPECT(data.particles()[1].name == "eta");
    EXPECT(data.dataFiles().count("data") == 1);
    EXPECT(data.dataFiles().count("phsp") == 1);
    EXPECT(data.dataFiles().count("data_weights") == 1);
    EXPECT(data.dataFiles().at("data").at(0) == "dat");

    // 缺 Data.order 粒子 → build 失败
    ctpwa::EventData::Vp4All missing(1);
    missing[0]["pi0"] = std::vector<LorentzVector>(3);
    EXPECT(throws_invalid_argument([&] {
        ctpwa::EventDataBuilder b(cfg);
        b.setLayout(g, {{2, 1}}).setMomenta(missing);
        (void)b.build();
    }));
    // 事件数不匹配 → build 失败
    EXPECT(throws_invalid_argument([&] {
        ctpwa::EventData::Vp4All wrong(1);
        wrong[0]["pi0"] = std::vector<LorentzVector>(2);
        wrong[0]["eta"] = std::vector<LorentzVector>(3);
        ctpwa::EventDataBuilder b(cfg);
        b.setLayout(g, {{2, 1}}).setMomenta(wrong);
        (void)b.build();
    }));
    // 事件行宽不一致 → build 失败
    EXPECT(throws_invalid_argument([&] {
        ctpwa::EventDataBuilder b(cfg);
        b.setLayout(g, {{2, 1}, {1}}).setMomenta(ctpwa::EventData::Vp4All(2));
        (void)b.build();
    }));

    std::error_code ec;
    fs::remove(cfg_path, ec);
}

void test_event_data_builder_and_move()
{
    section("EventDataBuilder move/second-build and EventData move");
    ConfigParser cfg;
    ctpwa::AmplitudeLayout g;
    g.n_amplitudes = 2;
    g.n_polar = 1;
    g.n_polar_total = 1;
    g.nSLvectors = {2};
    ctpwa::EventData::Vp4All mom(1);
    mom[0]["pi0"] = std::vector<LorentzVector>(3);

    // 链式 build 后 builder 不能再次 build
    ctpwa::EventDataBuilder b(cfg);
    b.setLayout(g, {{2, 1}}).setMomenta(mom);
    ctpwa::EventData d1 = b.build();
    EXPECT(throws_logic_error([&] { (void)b.build(); }));
    EXPECT(d1.nGpus() == 1);

    // EventData move 构造/赋值：源对象安全（视为已释放），目标保留数据。
    ctpwa::EventData d2 = std::move(d1);
    EXPECT(d2.nGpus() == 1);
    EXPECT(d2.released() == false);
    EXPECT(d1.released() == true);   // moved-from
    EXPECT(d1.nGpus() == 0);
    EXPECT(d1.dataWeights().empty());

    ctpwa::EventData d3;
    EXPECT(d3.released() == false);   // 默认构造：空但未 release
    EXPECT(d3.nGpus() == 0);
    d3 = std::move(d2);
    EXPECT(d3.nGpus() == 1);
    EXPECT(d2.released() == true);

    // 显式 release 后再 move：目标为空。
    d3.release();
    ctpwa::EventData d4 = std::move(d3);
    EXPECT(d4.released());
    EXPECT(d4.nGpus() == 0);
}

// ===========================================================================
// 2) AnalysisState：adopt/ensure/版本/异常/失效/nθ==0/phsp_freed
// ===========================================================================
void test_state_adopt_and_ensure_happy_path()
{
    section("AnalysisState adopt + two-level sync happy path");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    const torch::Tensor init_theta = make_theta({0.25, 0.5});
    adopt_ready(state, fake, false, init_theta);

    EXPECT(state.initialized());
    EXPECT(state.hasFreeTheta());
    EXPECT(state.nTheta() == 2);
    EXPECT(state.thetaValid());
    EXPECT(state.amplitudesValid());
    EXPECT(state.derivativesValid() == false);   // 构造期只物化 A，dF 未就绪
    EXPECT(state.gramValid());
    EXPECT(same_versions(versions(state), Versions{1, 1, 1, 1}));
    EXPECT(fake.recompute_calls == 0 && fake.rebuild_calls == 0);

    EXPECT(host_values(state.theta()) == (std::vector<double>{0.25, 0.5}));
    EXPECT(state.thetaHost() == (std::vector<double>{0.25, 0.5}));
    const void* amp0 = state.amplitudes().d_all_amplitudes[0];
    EXPECT(amp0 != nullptr);
    EXPECT(state.amplitudes().n_amplitudes == 2);
    const void* gram_ptr = state.gram().d_phsp_matrix.data();
    EXPECT(gram_ptr != nullptr);

    // ---- snapshot 初值 ----
    auto snap1 = state.snapshot(data);
    EXPECT(snap1.valid());
    EXPECT(&snap1.events() == &data);
    EXPECT(snap1.epoch() == 1);
    EXPECT(snap1.thetaVersion() == 1);
    EXPECT(snap1.amplitudeVersion() == 1);
    EXPECT(snap1.gramVersion() == 1);
    EXPECT(snap1.thetaHost() == (std::vector<double>{0.25, 0.5}));
    EXPECT(host_values(snap1.theta()) == (std::vector<double>{0.25, 0.5}));
    EXPECT(&snap1.amplitudes() == &state.amplitudes());
    EXPECT(&snap1.gram() == &state.gram());
    EXPECT(snap1.gram().d_phsp_matrix.data() == gram_ptr);

    // ensureGram 已就绪 → no-op，不重建、不推进版本/epoch
    state.ensureGram();
    EXPECT(fake.rebuild_calls == 0);
    EXPECT(same_versions(versions(state), Versions{1, 1, 1, 1}));
    EXPECT(snap1.valid());

    // ---- NLL-like：仅 ensureAmplitudes（nθ>0 保守重算）----
    const Versions before_amp = versions(state);
    EXPECT(state.ensureAmplitudes(init_theta) == true);
    EXPECT(fake.recompute_calls == 1);
    EXPECT(fake.rebuild_calls == 0);   // NLL 热路径不触发 Gram 重建
    EXPECT(fake.recompute_amp0 == amp0);   // 复用 state 拥有的缓存对象
    EXPECT(fake.recompute_theta == (std::vector<double>{0.25, 0.5}));
    EXPECT(fake.recompute_theta_defined && fake.recompute_theta_float64 &&
          fake.recompute_theta_numel == 2);

    const Versions after_amp = versions(state);
    EXPECT(after_amp.theta == before_amp.theta + 1);
    EXPECT(after_amp.amp == before_amp.amp + 1);
    EXPECT(after_amp.gram == before_amp.gram);   // Gram 内容未写
    EXPECT(after_amp.epoch == before_amp.epoch + 1);
    EXPECT(state.thetaValid() && state.amplitudesValid());
    EXPECT(state.derivativesValid());
    EXPECT(!state.gramValid());
    EXPECT(host_values(state.theta()) == (std::vector<double>{0.25, 0.5}));
    EXPECT(state.thetaHost() == (std::vector<double>{0.25, 0.5}));

    // 旧 snapshot 全部 accessor 失效
    EXPECT(snapshot_stale_and_all_throw(snap1));

    // Gram 尚未 ready 时仍可建 snapshot（带显式 Hessian 的份额快速路径）；
    // theta/amplitudes 可用，gram() 报错。
    auto snap2 = state.snapshot(data);
    EXPECT(snap2.valid());
    EXPECT(snap2.thetaHost() == (std::vector<double>{0.25, 0.5}));
    EXPECT(&snap2.amplitudes() == &state.amplitudes());
    EXPECT(throws_logic_error([&] { (void)snap2.gram(); }));
    EXPECT(snap2.gramVersion() == before_amp.gram);
    EXPECT(snap2.events().nGpus() == 1);

    // ---- ensureGram：唯一重建入口 ----
    state.ensureGram();
    EXPECT(fake.rebuild_calls == 1);
    EXPECT(fake.rebuild_amp_n == 2);
    EXPECT(fake.rebuild_amp0 == amp0);
    EXPECT(fake.rebuild_gram == state.gram().d_phsp_matrix.data());
    const Versions after_gram = versions(state);
    EXPECT(after_gram.theta == after_amp.theta);
    EXPECT(after_gram.amp == after_amp.amp);
    EXPECT(after_gram.gram == after_amp.gram + 1);
    EXPECT(after_gram.epoch == after_amp.epoch + 1);
    EXPECT(state.gramValid());
    EXPECT(snapshot_stale_and_all_throw(snap2));

    auto snap3 = state.snapshot(data);
    EXPECT(snap3.valid());
    EXPECT(snap3.gramVersion() == after_gram.gram);
    EXPECT(snap3.gram().d_phsp_matrix.data() == gram_ptr);
    EXPECT(snap3.thetaHost() == (std::vector<double>{0.25, 0.5}));

    // ---- 新 θ 点：更新记录 θ、A、Gram ----
    const torch::Tensor theta2 = make_theta({1.5, -0.75});
    EXPECT(state.ensureAmplitudes(theta2) == true);
    EXPECT(fake.recompute_calls == 2);
    EXPECT(fake.recompute_theta == (std::vector<double>{1.5, -0.75}));
    EXPECT(state.thetaHost() == (std::vector<double>{1.5, -0.75}));
    EXPECT(state.thetaVersion() == after_gram.theta + 1);
    EXPECT(state.amplitudeVersion() == after_gram.amp + 1);
    EXPECT(state.gramVersion() == after_gram.gram);
    EXPECT(state.epoch() == after_gram.epoch + 1);
    EXPECT(!state.gramValid());
    EXPECT(snapshot_stale_and_all_throw(snap3));

    state.ensureGram();
    EXPECT(fake.rebuild_calls == 2);
    EXPECT(state.gramValid());
    EXPECT(state.gramVersion() == after_gram.gram + 1);
    EXPECT(state.epoch() == after_gram.epoch + 2);

    // 同一 θ 再次 ensureAmplitudes：保守重算（不做 host 比较），版本/epoch 仍推进
    const Versions before_same = versions(state);
    EXPECT(state.ensureAmplitudes(theta2) == true);
    EXPECT(fake.recompute_calls == 3);
    const Versions after_same = versions(state);
    EXPECT(after_same.theta == before_same.theta + 1);
    EXPECT(after_same.amp == before_same.amp + 1);
    EXPECT(after_same.gram == before_same.gram);
    EXPECT(after_same.epoch == before_same.epoch + 1);
    EXPECT(!state.gramValid());

    // state 持有 θ 的独立副本：调用方 ensure 后改写传入张量不影响记录 θ / ops 入参
    torch::Tensor scratch = make_theta({2.5, -3.5});
    EXPECT(state.ensureAmplitudes(scratch) == true);
    scratch[0] = 999.0;
    EXPECT(state.thetaHost() == (std::vector<double>{2.5, -3.5}));
    EXPECT(fake.recompute_theta == (std::vector<double>{2.5, -3.5}));
    state.ensureGram();
    EXPECT(state.gramValid());
}

void test_state_input_validation_keeps_state()
{
    section("AnalysisState input validation failure leaves state untouched");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));
    auto snap = state.snapshot(data);
    const Versions v0 = versions(state);
    const std::vector<double> host0 = state.thetaHost();

    // dtype 错误
    EXPECT(throws_invalid_argument(
        [&] { (void)state.ensureAmplitudes(make_theta_f32({1.0, 2.0})); }));
    // numel 错误
    EXPECT(throws_invalid_argument(
        [&] { (void)state.ensureAmplitudes(make_theta({1.0})); }));
    // 2-D 张量
    EXPECT(throws_invalid_argument([&] {
        auto t = torch::empty({1, 2},
                              torch::TensorOptions().dtype(torch::kFloat64));
        (void)state.ensureAmplitudes(t);
    }));
    // undefined
    EXPECT(throws_invalid_argument([&] {
        torch::Tensor t;
        (void)state.ensureAmplitudes(t);
    }));

    EXPECT(same_versions(versions(state), v0));
    EXPECT(state.thetaHost() == host0);
    EXPECT(state.thetaValid() && state.amplitudesValid() && state.gramValid());
    EXPECT(fake.recompute_calls == 0 && fake.rebuild_calls == 0);
    EXPECT(snap.valid());   // epoch 未变，旧 snapshot 仍有效
    EXPECT(snap.thetaHost() == host0);

    // ensureGram 已就绪时是 no-op，版本/epoch/snapshot 均不变
    state.ensureGram();
    EXPECT(fake.rebuild_calls == 0);
    EXPECT(same_versions(versions(state), v0));
    EXPECT(snap.valid());
}

void test_state_amp_failure_and_recovery()
{
    section("AnalysisState recompute failure invalidates and recovers");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));
    state.ensureAmplitudes(make_theta({0.4, 0.6}));
    state.ensureGram();   // 让 A/Gram 均为新状态
    auto snap = state.snapshot(data);
    EXPECT(snap.valid());
    const Versions before = versions(state);
    const void* amp0 = state.amplitudes().d_all_amplitudes[0];
    const int rebuild_before = fake.rebuild_calls;

    // ops 抛错：不保留半新半旧状态
    fake.throw_recompute = true;
    EXPECT(throws_runtime_error([&] {
        (void)state.ensureAmplitudes(make_theta({9.0, 9.0}));
    }));
    EXPECT(fake.recompute_calls == 2);
    EXPECT(fake.rebuild_calls == rebuild_before);   // 失败不触发 Gram 重建
    const Versions after_fail = versions(state);
    EXPECT(after_fail.theta == before.theta);       // θ 不再可信但版本不变
    EXPECT(after_fail.amp == before.amp + 1);       // A 可能部分写
    EXPECT(after_fail.gram == before.gram + 1);     // Gram 依赖 A，不可信
    EXPECT(after_fail.epoch == before.epoch + 1);
    EXPECT(!state.thetaValid());
    EXPECT(!state.amplitudesValid());
    EXPECT(!state.derivativesValid());
    EXPECT(!state.gramValid());
    EXPECT(throws_logic_error([&] { (void)state.theta(); }));
    EXPECT(throws_logic_error([&] { (void)state.thetaHost(); }));
    EXPECT(throws_logic_error([&] { (void)state.amplitudes(); }));
    EXPECT(throws_logic_error([&] { (void)state.gram(); }));
    EXPECT(snapshot_stale_and_all_throw(snap));
    // 失效后无法建新 snapshot（无有效 θ）
    EXPECT(throws_logic_error([&] { (void)state.snapshot(data); }));

    // ensureGram 前置 A 无效：清全部 + gram_version/epoch++，A 版本不变
    const Versions before_gram_fail = versions(state);
    EXPECT(throws_logic_error([&] { state.ensureGram(); }));
    const Versions after_gram_fail = versions(state);
    EXPECT(after_gram_fail.theta == before_gram_fail.theta);
    EXPECT(after_gram_fail.amp == before_gram_fail.amp);
    EXPECT(after_gram_fail.gram == before_gram_fail.gram + 1);
    EXPECT(after_gram_fail.epoch == before_gram_fail.epoch + 1);
    EXPECT(!state.thetaValid() && !state.amplitudesValid() && !state.gramValid());
    EXPECT(fake.rebuild_calls == rebuild_before);

    // 下一次 ensure 在原缓存上恢复（A 存储对象不变）
    fake.throw_recompute = false;
    const torch::Tensor theta_ok = make_theta({0.7, -0.2});
    EXPECT(state.ensureAmplitudes(theta_ok) == true);
    EXPECT(fake.recompute_calls == 3);
    EXPECT(fake.recompute_amp0 == amp0);   // 原地恢复，不重建存储
    EXPECT(state.thetaValid() && state.amplitudesValid() && state.derivativesValid());
    EXPECT(!state.gramValid());
    EXPECT(state.amplitudeVersion() == after_fail.amp + 1);
    EXPECT(state.gramVersion() == after_fail.gram + 1);   // 失败后本次未重建
    EXPECT(state.thetaHost() == (std::vector<double>{0.7, -0.2}));

    state.ensureGram();
    EXPECT(fake.rebuild_calls == rebuild_before + 1);
    EXPECT(state.gramValid());
    EXPECT(fake.rebuild_amp0 == amp0);
    auto snap_recovered = state.snapshot(data);
    EXPECT(snap_recovered.valid());
    EXPECT(snap_recovered.thetaHost() == (std::vector<double>{0.7, -0.2}));
    EXPECT(&snap_recovered.amplitudes() == &state.amplitudes());
    EXPECT(&snap_recovered.gram() == &state.gram());
}

void test_state_gram_failure_keeps_amps()
{
    section("AnalysisState rebuild_gram failure keeps A, invalidates Gram/snapshot");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));
    const void* gram_ptr = state.gram().d_phsp_matrix.data();
    state.ensureAmplitudes(make_theta({0.6, 0.3}));   // gram 变脏
    auto snap = state.snapshot(data);
    EXPECT(snap.valid());
    EXPECT(throws_logic_error([&] { (void)snap.gram(); }));

    const Versions before = versions(state);
    const void* amp0 = state.amplitudes().d_all_amplitudes[0];

    fake.throw_rebuild = true;
    EXPECT(throws_runtime_error([&] { state.ensureGram(); }));
    EXPECT(fake.rebuild_calls == 1);
    const Versions after_fail = versions(state);
    EXPECT(after_fail.theta == before.theta);
    EXPECT(after_fail.amp == before.amp);
    EXPECT(after_fail.gram == before.gram + 1);
    EXPECT(after_fail.epoch == before.epoch + 1);
    // A 保留有效（缓存与 θ 仍一致），Gram 无效，旧 snapshot 失效
    EXPECT(state.thetaValid());
    EXPECT(state.amplitudesValid());
    EXPECT(state.derivativesValid());
    EXPECT(!state.gramValid());
    EXPECT(state.amplitudes().d_all_amplitudes[0] == amp0);
    EXPECT(host_values(state.theta()) == (std::vector<double>{0.6, 0.3}));
    EXPECT(throws_logic_error([&] { (void)state.gram(); }));
    EXPECT(snapshot_stale_and_all_throw(snap));

    // A 有效、Gram 未就绪时可建新 snapshot；amplitudes()/theta() 可用，gram() 报错
    auto snap_mid = state.snapshot(data);
    EXPECT(snap_mid.valid());
    EXPECT(snap_mid.thetaHost() == (std::vector<double>{0.6, 0.3}));
    EXPECT(&snap_mid.amplitudes() == &state.amplitudes());
    EXPECT(throws_logic_error([&] { (void)snap_mid.gram(); }));

    // 恢复：重建成功
    fake.throw_rebuild = false;
    state.ensureGram();
    EXPECT(fake.rebuild_calls == 2);
    EXPECT(state.gramValid());
    EXPECT(state.gram().d_phsp_matrix.data() == gram_ptr);   // 复用 Gram 缓冲
    EXPECT(state.gramVersion() == after_fail.gram + 1);
    EXPECT(state.epoch() == after_fail.epoch + 1);
    EXPECT(snapshot_stale_and_all_throw(snap_mid));
    auto snap_ok = state.snapshot(data);
    EXPECT(snap_ok.valid());
    EXPECT(&snap_ok.gram() == &state.gram());
    EXPECT(snap_ok.amplitudeVersion() == after_fail.amp);
}

void test_state_no_free_theta_path()
{
    section("AnalysisState n_theta==0 path");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, false, torch::Tensor());   // undefined initial θ 允许

    EXPECT(state.initialized());
    EXPECT(!state.hasFreeTheta());
    EXPECT(state.nTheta() == 0);
    EXPECT(state.thetaValid());
    EXPECT(state.amplitudesValid());
    EXPECT(state.derivativesValid());   // nθ==0 → df_ready 初始 true
    EXPECT(state.gramValid());
    EXPECT(same_versions(versions(state), Versions{1, 1, 1, 1}));
    EXPECT(state.theta().defined());
    EXPECT(state.theta().numel() == 0);
    EXPECT(state.thetaHost().empty());

    auto snap1 = state.snapshot(data);
    EXPECT(snap1.valid());
    EXPECT(snap1.thetaHost().empty());
    EXPECT(snap1.theta().numel() == 0);
    EXPECT(&snap1.amplitudes() == &state.amplitudes());
    EXPECT(&snap1.gram() == &state.gram());

    // 已就绪：undefined 或空张量输入都是 no-op（不推进版本/epoch/snapshot 保持有效）
    EXPECT(state.ensureAmplitudes(torch::Tensor()) == false);
    EXPECT(state.ensureAmplitudes(make_empty_theta()) == false);
    EXPECT(fake.recompute_calls == 0);
    EXPECT(same_versions(versions(state), Versions{1, 1, 1, 1}));
    EXPECT(snap1.valid());

    // 输入校验失败：旧状态不变
    EXPECT(throws_invalid_argument(
        [&] { (void)state.ensureAmplitudes(make_theta({1.0})); }));
    EXPECT(throws_invalid_argument(
        [&] { (void)state.ensureAmplitudes(make_empty_theta_f32()); }));
    EXPECT(fake.recompute_calls == 0);
    EXPECT(same_versions(versions(state), Versions{1, 1, 1, 1}));
    EXPECT(snap1.valid());

    // 显式失效 → 全部标志 false、θ 缓存清空；snapshot 不可再建
    state.invalidateAll();
    EXPECT(same_versions(versions(state), Versions{2, 2, 2, 2}));
    EXPECT(!state.thetaValid() && !state.amplitudesValid() &&
          !state.derivativesValid() && !state.gramValid());
    EXPECT(snapshot_stale_and_all_throw(snap1));
    EXPECT(throws_logic_error([&] { (void)state.snapshot(data); }));

    // ensureGram 前置 A 无效 → 清全部；A 版本不变
    EXPECT(throws_logic_error([&] { state.ensureGram(); }));
    EXPECT(state.thetaVersion() == 2);
    EXPECT(state.amplitudeVersion() == 2);
    EXPECT(state.gramVersion() == 3);
    EXPECT(state.epoch() == 3);
    EXPECT(!state.thetaValid() && !state.amplitudesValid() && !state.gramValid());

    // 失效恢复：以规范化空 θ 张量调用 ops；theta_version 不推进、amp_version 推进
    const void* amp_ptr = nullptr;
    EXPECT(state.ensureAmplitudes(torch::Tensor()) == true);
    EXPECT(fake.recompute_calls == 1);
    EXPECT(fake.recompute_amp0 != nullptr);
    amp_ptr = fake.recompute_amp0;
    EXPECT(fake.recompute_theta_defined);
    EXPECT(fake.recompute_theta_float64);
    EXPECT(fake.recompute_theta_numel == 0);
    EXPECT(state.thetaVersion() == 2);       // nθ==0：theta_version 不变
    EXPECT(state.amplitudeVersion() == 3);
    EXPECT(state.gramVersion() == 3);
    EXPECT(state.epoch() == 4);
    EXPECT(state.thetaValid() && state.amplitudesValid() && state.derivativesValid());
    EXPECT(!state.gramValid());
    EXPECT(state.theta().defined() && state.theta().numel() == 0);

    auto snap2 = state.snapshot(data);   // gram 尚未就绪也可建，gram() 报错
    EXPECT(snap2.valid());
    EXPECT(snap2.theta().numel() == 0);
    EXPECT(&snap2.amplitudes() == &state.amplitudes());
    EXPECT(throws_logic_error([&] { (void)snap2.gram(); }));

    state.ensureGram();
    EXPECT(fake.rebuild_calls == 1);
    EXPECT(fake.rebuild_amp0 == amp_ptr);
    EXPECT(state.gramValid());
    EXPECT(state.gramVersion() == 4);
    EXPECT(state.epoch() == 5);
    EXPECT(snapshot_stale_and_all_throw(snap2));
    auto snap3 = state.snapshot(data);
    EXPECT(snap3.valid());
    EXPECT(&snap3.gram() == &state.gram());

    // nθ==0 下 ops 抛错：全部失效、theta_version 不变、amp/gram/epoch 推进；可恢复
    state.invalidateAll();
    const Versions inv = versions(state);
    fake.throw_recompute = true;
    EXPECT(throws_runtime_error([&] {
        (void)state.ensureAmplitudes(torch::Tensor());
    }));
    EXPECT(fake.recompute_calls == 2);
    EXPECT(state.thetaVersion() == inv.theta);
    EXPECT(state.amplitudeVersion() == inv.amp + 1);
    EXPECT(state.gramVersion() == inv.gram + 1);
    EXPECT(state.epoch() == inv.epoch + 1);
    EXPECT(!state.thetaValid() && !state.amplitudesValid() &&
          !state.derivativesValid() && !state.gramValid());
    EXPECT(throws_logic_error([&] { (void)state.thetaHost(); }));
    EXPECT(snapshot_stale_and_all_throw(snap3));

    fake.throw_recompute = false;
    EXPECT(state.ensureAmplitudes(make_empty_theta()) == true);
    EXPECT(fake.recompute_calls == 3);
    EXPECT(state.thetaVersion() == inv.theta);
    EXPECT(state.amplitudeVersion() == inv.amp + 2);
    EXPECT(state.gramVersion() == inv.gram + 1);
    EXPECT(state.epoch() == inv.epoch + 2);
    state.ensureGram();
    EXPECT(state.gramValid());

    // nθ==0 + 已定义空张量作为初始 θ 也接受
    ctpwa::AnalysisState state2;
    FakeOps fake2;
    adopt_ready(state2, fake2, false, make_empty_theta());
    EXPECT(state2.nTheta() == 0);
    EXPECT(state2.theta().defined() && state2.theta().numel() == 0);
    EXPECT(state2.thetaHost().empty());
    EXPECT(state2.derivativesValid());
}

void test_state_invalidate_and_release()
{
    section("AnalysisState invalidateAll & release");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));
    auto snap1 = state.snapshot(data);
    EXPECT(snap1.valid());
    const Versions v0 = versions(state);

    // invalidateAll：全部版本/epoch 推进、清标志与 θ 缓存；ops/缓存保留可原地恢复
    state.invalidateAll();
    const Versions v1 = versions(state);
    EXPECT(v1.theta == v0.theta + 1);
    EXPECT(v1.amp == v0.amp + 1);
    EXPECT(v1.gram == v0.gram + 1);
    EXPECT(v1.epoch == v0.epoch + 1);
    EXPECT(state.initialized());   // adopted 仍为 true（可 ensure 恢复）
    EXPECT(!state.thetaValid() && !state.amplitudesValid() &&
          !state.derivativesValid() && !state.gramValid());
    EXPECT(throws_logic_error([&] { (void)state.theta(); }));
    EXPECT(throws_logic_error([&] { (void)state.thetaHost(); }));
    EXPECT(throws_logic_error([&] { (void)state.amplitudes(); }));
    EXPECT(throws_logic_error([&] { (void)state.gram(); }));
    EXPECT(throws_logic_error([&] { (void)state.snapshot(data); }));
    EXPECT(snapshot_stale_and_all_throw(snap1));

    // 原地恢复：ensureAmplitudes + ensureGram
    EXPECT(state.ensureAmplitudes(make_theta({0.9, 0.1})) == true);
    EXPECT(fake.recompute_calls == 1);
    EXPECT(state.thetaHost() == (std::vector<double>{0.9, 0.1}));
    EXPECT(!state.gramValid());
    state.ensureGram();
    EXPECT(fake.rebuild_calls == 1);
    EXPECT(state.thetaValid() && state.amplitudesValid() &&
          state.derivativesValid() && state.gramValid());
    auto snap2 = state.snapshot(data);
    EXPECT(snap2.valid());
    EXPECT(snap2.thetaHost() == (std::vector<double>{0.9, 0.1}));

    // release：推进版本/epoch、清全部标志、释放缓存与 ops；旧 snapshot 失效
    const Versions before_rel = versions(state);
    state.release();
    const Versions after_rel = versions(state);
    EXPECT(!state.initialized());
    EXPECT(after_rel.theta == before_rel.theta + 1);
    EXPECT(after_rel.amp == before_rel.amp + 1);
    EXPECT(after_rel.gram == before_rel.gram + 1);
    EXPECT(after_rel.epoch == before_rel.epoch + 1);
    EXPECT(!state.thetaValid() && !state.amplitudesValid() &&
          !state.derivativesValid() && !state.gramValid());
    EXPECT(throws_logic_error([&] { (void)state.theta(); }));
    EXPECT(throws_logic_error([&] { (void)state.thetaHost(); }));
    EXPECT(throws_logic_error([&] { (void)state.amplitudes(); }));
    EXPECT(throws_logic_error([&] { (void)state.gram(); }));
    EXPECT(throws_logic_error([&] { (void)state.snapshot(data); }));
    EXPECT(throws_logic_error([&] {
        (void)state.ensureAmplitudes(make_theta({1.0, 2.0}));
    }));
    EXPECT(throws_logic_error([&] { state.ensureGram(); }));
    EXPECT(throws_logic_error([&] {
        CacheBundle c = make_caches();
        state.adoptCaches(std::move(c.amps), std::move(c.gram),
                          make_theta({1.0, 2.0}), fake.ops());
    }));
    EXPECT(snapshot_stale_and_all_throw(snap2));

    // release 幂等：再次调用不改变任何版本/epoch
    state.release();
    EXPECT(same_versions(versions(state), after_rel));
    EXPECT(!state.initialized());

    // 默认构造的 fresh state：未 adopt；release 幂等、adopt 被拒
    {
        ctpwa::AnalysisState fresh;
        EXPECT(!fresh.initialized());
        EXPECT(!fresh.hasFreeTheta() && fresh.nTheta() == 0);
        EXPECT(same_versions(versions(fresh), Versions{0, 0, 0, 0}));
        EXPECT(throws_logic_error([&] { (void)fresh.theta(); }));
        EXPECT(throws_logic_error([&] { (void)fresh.thetaHost(); }));
        EXPECT(throws_logic_error([&] { (void)fresh.amplitudes(); }));
        EXPECT(throws_logic_error([&] { (void)fresh.gram(); }));
        EXPECT(throws_logic_error([&] { (void)fresh.snapshot(data); }));
        EXPECT(throws_logic_error([&] {
            (void)fresh.ensureAmplitudes(make_theta({1.0, 2.0}));
        }));
        EXPECT(throws_logic_error([&] { fresh.ensureGram(); }));
        EXPECT(same_versions(versions(fresh), Versions{0, 0, 0, 0}));

        fresh.release();
        const Versions vr = versions(fresh);
        EXPECT(vr.theta == 1 && vr.amp == 1 && vr.gram == 1 && vr.epoch == 1);
        fresh.release();
        EXPECT(same_versions(versions(fresh), vr));
        FakeOps f;
        f.n_theta = 2;
        EXPECT(throws_logic_error([&] {
            CacheBundle c = make_caches();
            fresh.adoptCaches(std::move(c.amps), std::move(c.gram),
                              make_theta({1.0, 2.0}), f.ops());
        }));
        EXPECT(!fresh.initialized());
    }
}

void test_state_adopt_validation()
{
    section("AnalysisState adoptCaches validation");
    ctpwa::EventData data = make_minimal_event_data();
    FakeOps fake;
    fake.n_theta = 2;

    // 空 recompute_resident / rebuild_gram / 负 n_theta
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        auto ops = fake.ops();
        ops.recompute_resident = nullptr;
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0, 2.0}), ops);
        }));
        EXPECT(!st.initialized());
        EXPECT(same_versions(versions(st), Versions{0, 0, 0, 0}));
    }
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        auto ops = fake.ops();
        ops.rebuild_gram = nullptr;
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0, 2.0}), ops);
        }));
        EXPECT(!st.initialized());
    }
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        auto ops = fake.ops();
        ops.n_theta = -1;
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0, 2.0}), ops);
        }));
        EXPECT(!st.initialized());
    }

    // 初始 θ 与 n_theta 不一致
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           torch::Tensor(), fake.ops());
        }));
        EXPECT(!st.initialized());
    }
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0}), fake.ops());
        }));
        EXPECT(!st.initialized());
    }
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta_f32({1.0, 2.0}), fake.ops());
        }));
        EXPECT(!st.initialized());
    }

    // nθ==0 但给了非空初始 θ → 拒绝
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        FakeOps f0;
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0}), f0.ops());
        }));
        EXPECT(!st.initialized());
    }

    // GramCache 未分配 / phsp_freed 缺 double 缓冲 → 拒绝
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        c.gram.d_phsp_matrix.reset();
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0, 2.0}), fake.ops());
        }));
        EXPECT(!st.initialized());
    }
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches(false);
        c.amps.phsp_freed = true;
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0, 2.0}), fake.ops());
        }));
        EXPECT(!st.initialized());
    }

    // 失败后同一 state 仍可成功 adopt；成功后再 adopt 抛 logic_error 且旧状态完好
    {
        ctpwa::AnalysisState st;
        CacheBundle c = make_caches();
        auto bad_ops = fake.ops();
        bad_ops.recompute_resident = nullptr;
        EXPECT(throws_invalid_argument([&] {
            st.adoptCaches(std::move(c.amps), std::move(c.gram),
                           make_theta({1.0, 2.0}), bad_ops);
        }));
        EXPECT(!st.initialized());
        torch::Tensor init_t = make_theta({1.0, 2.0});
        CacheBundle ok = make_caches();
        st.adoptCaches(std::move(ok.amps), std::move(ok.gram),
                       init_t, fake.ops());
        EXPECT(st.initialized());
        init_t[0] = 7.0;   // adopt 后改写调用方张量不得影响 state 记录 θ
        const Versions v0 = versions(st);
        CacheBundle extra = make_caches();
        EXPECT(throws_logic_error([&] {
            st.adoptCaches(std::move(extra.amps), std::move(extra.gram),
                           make_theta({3.0, 4.0}), fake.ops());
        }));
        EXPECT(st.initialized());
        EXPECT(same_versions(versions(st), v0));
        EXPECT(st.thetaHost() == (std::vector<double>{1.0, 2.0}));
        EXPECT(st.amplitudesValid() && st.gramValid());
        auto snap = st.snapshot(data);
        EXPECT(snap.valid());
        EXPECT(snap.thetaHost() == (std::vector<double>{1.0, 2.0}));
    }
}

void test_state_phsp_freed()
{
    section("AnalysisState phsp_freed: Gram cannot be rebuilt from resident A");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, true, make_theta({0.2, 0.3}));
    EXPECT(state.initialized());
    EXPECT(state.gramValid());
    EXPECT(state.gram().d_phsp_matrix.data() != nullptr);
    EXPECT(state.gram().d_phsp_matrix_double.data() != nullptr);
    auto snap1 = state.snapshot(data);
    EXPECT(snap1.valid());
    EXPECT(snap1.gram().d_phsp_matrix_double.data() != nullptr);

    // 新 θ：A 可重算，但 Gram 变脏且无法从常驻 A 重建
    EXPECT(state.ensureAmplitudes(make_theta({0.4, 0.5})) == true);
    EXPECT(fake.recompute_calls == 1);
    EXPECT(!state.gramValid());
    EXPECT(state.thetaValid() && state.amplitudesValid() && state.derivativesValid());
    auto snap2 = state.snapshot(data);
    EXPECT(snap2.valid());
    EXPECT(snapshot_stale_and_all_throw(snap1));

    const Versions before = versions(state);
    EXPECT(throws_logic_error([&] { state.ensureGram(); }));
    const Versions after = versions(state);
    EXPECT(after.theta == before.theta);
    EXPECT(after.amp == before.amp);
    EXPECT(after.gram == before.gram + 1);
    EXPECT(after.epoch == before.epoch + 1);
    EXPECT(fake.rebuild_calls == 0);   // 未调用 rebuild_gram
    EXPECT(state.thetaValid() && state.amplitudesValid() && state.derivativesValid());
    EXPECT(!state.gramValid());
    EXPECT(state.thetaHost() == (std::vector<double>{0.4, 0.5}));
    EXPECT(throws_logic_error([&] { (void)state.gram(); }));
    EXPECT(snapshot_stale_and_all_throw(snap2));

    // A/θ 仍可通过新 snapshot 使用；gram() 不可用
    auto snap3 = state.snapshot(data);
    EXPECT(snap3.valid());
    EXPECT(snap3.thetaHost() == (std::vector<double>{0.4, 0.5}));
    EXPECT(&snap3.amplitudes() == &state.amplitudes());
    EXPECT(throws_logic_error([&] { (void)snap3.gram(); }));

    // 再次 ensureGram：仍报错并推进 gram_version/epoch（前置失败语义）
    const Versions b2 = versions(state);
    EXPECT(throws_logic_error([&] { state.ensureGram(); }));
    EXPECT(state.gramVersion() == b2.gram + 1);
    EXPECT(state.epoch() == b2.epoch + 1);
    EXPECT(state.thetaValid() && state.amplitudesValid());

    // invalidateAll 后 ensureGram：A 无效 → 清全部，A 版本不变
    state.invalidateAll();
    const Versions inv = versions(state);
    EXPECT(throws_logic_error([&] { state.ensureGram(); }));
    EXPECT(state.thetaVersion() == inv.theta);
    EXPECT(state.amplitudeVersion() == inv.amp);
    EXPECT(state.gramVersion() == inv.gram + 1);
    EXPECT(state.epoch() == inv.epoch + 1);
    EXPECT(!state.thetaValid() && !state.amplitudesValid() &&
          !state.derivativesValid() && !state.gramValid());

    // phsp_freed 模式允许不提供 rebuild_gram（运行期不可从常驻 A 重建 Gram）
    {
        ctpwa::AnalysisState st2;
        FakeOps f2;
        f2.n_theta = 2;
        CacheBundle c = make_caches(true);
        auto ops = f2.ops();
        ops.rebuild_gram = nullptr;
        bool adopted = false;
        try {
            st2.adoptCaches(std::move(c.amps), std::move(c.gram),
                            make_theta({0.2, 0.3}), ops);
            adopted = true;
        } catch (...) {
        }
        EXPECT(adopted);
        EXPECT(st2.initialized());
        EXPECT(st2.gramValid());
        EXPECT(st2.ensureAmplitudes(make_theta({0.4, 0.5})) == true);
        EXPECT(throws_logic_error([&] { st2.ensureGram(); }));
        EXPECT(st2.thetaValid() && st2.amplitudesValid() && !st2.gramValid());
        EXPECT(f2.rebuild_calls == 0);
    }
}

// ===========================================================================
// 3) FitSnapshot：弱令牌 / EventData release / 两实例隔离
// ===========================================================================
void test_snapshot_weak_token_after_state_destroyed()
{
    section("FitSnapshot weak token: state destroyed -> accessors throw, no UAF");
    ctpwa::EventData data = make_minimal_event_data();
    FakeOps fake;
    auto state = std::make_unique<ctpwa::AnalysisState>();
    adopt_ready(*state, fake, false, make_theta({0.25, 0.5}));
    auto snap = state->snapshot(data);
    EXPECT(snap.valid());
    EXPECT(snap.thetaHost() == (std::vector<double>{0.25, 0.5}));
    EXPECT(&snap.events() == &data);

    state.reset();   // AnalysisState 先销毁；EventData 仍存活
    EXPECT(!snap.valid());
    EXPECT(snapshot_stale_and_all_throw(snap));
    // 析构 snapshot 安全（weak_ptr 过期）
}

void test_snapshot_event_data_release()
{
    section("FitSnapshot events() after EventData release");
    ctpwa::EventData data = make_minimal_event_data();
    ctpwa::AnalysisState state;
    FakeOps fake;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));
    auto snap = state.snapshot(data);
    EXPECT(snap.valid());
    EXPECT(&snap.gram() == &state.gram());   // 初始 ready

    data.release();
    // state/epoch 未变 → snapshot 仍有效；但 events() 必须报错而不是返回空数据
    EXPECT(snap.valid());
    EXPECT(throws_logic_error([&] { (void)snap.events(); }));
    EXPECT(snap.thetaHost() == (std::vector<double>{0.25, 0.5}));
    EXPECT(&snap.amplitudes() == &state.amplitudes());
    EXPECT(&snap.gram() == &state.gram());
    // 用已 release 的 EventData 创建新 snapshot 被拒
    EXPECT(throws_invalid_argument([&] { (void)state.snapshot(data); }));
}

void test_state_instance_isolation()
{
    section("two AnalysisState instances are isolated");
    ctpwa::EventData data = make_minimal_event_data();
    FakeOps fa, fb;
    ctpwa::AnalysisState a, b;
    adopt_ready(a, fa, false, make_theta({0.1, 0.2}));
    adopt_ready(b, fb, false, make_theta({0.3, 0.4}));

    auto sa = a.snapshot(data);
    auto sb = b.snapshot(data);
    EXPECT(sa.valid() && sb.valid());
    EXPECT(sa.thetaHost() == (std::vector<double>{0.1, 0.2}));
    EXPECT(sb.thetaHost() == (std::vector<double>{0.3, 0.4}));
    EXPECT(&sa.amplitudes() != &sb.amplitudes());
    EXPECT(sa.amplitudes().d_all_amplitudes[0] != sb.amplitudes().d_all_amplitudes[0]);
    EXPECT(sa.gram().d_phsp_matrix.data() != sb.gram().d_phsp_matrix.data());

    // 只改 a：b 的状态与旧 snapshot 不受影响
    a.ensureAmplitudes(make_theta({0.9, 0.8}));
    a.ensureGram();
    EXPECT(fa.recompute_calls == 1 && fa.rebuild_calls == 1);
    EXPECT(fb.recompute_calls == 0 && fb.rebuild_calls == 0);
    EXPECT(!sa.valid());
    EXPECT(sb.valid());
    EXPECT(sb.thetaHost() == (std::vector<double>{0.3, 0.4}));
    EXPECT(same_versions(versions(b), Versions{1, 1, 1, 1}));
    EXPECT(a.thetaVersion() == 2 && a.amplitudeVersion() == 2 &&
          a.gramVersion() == 2 && a.epoch() == 3);
    auto sa2 = a.snapshot(data);
    EXPECT(sa2.valid());
    EXPECT(sa2.thetaHost() == (std::vector<double>{0.9, 0.8}));
    EXPECT(sb.thetaHost() == (std::vector<double>{0.3, 0.4}));

    // 再改 b：a 的 snapshot 不受影响
    b.ensureAmplitudes(make_theta({-0.1, -0.2}));
    EXPECT(fb.recompute_calls == 1 && fb.rebuild_calls == 0);
    EXPECT(fa.recompute_calls == 1 && fa.rebuild_calls == 1);
    EXPECT(!sb.valid());
    EXPECT(sa2.valid());
    EXPECT(b.thetaHost() == (std::vector<double>{-0.1, -0.2}));
    EXPECT(a.thetaHost() == (std::vector<double>{0.9, 0.8}));
    EXPECT(&sa2.events() == &data);
    EXPECT(&sa2.amplitudes() == &a.amplitudes());
}

// ===========================================================================
// 4) FitSnapshot EventData 生命周期令牌：析构 / release / move / 隔离
// ===========================================================================
void test_snapshot_event_data_destroyed_while_state_alive()
{
    section("FitSnapshot events(): EventData destroyed while state alive -> throw, no UAF");
    FakeOps fake;
    ctpwa::AnalysisState state;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));

    auto data = std::make_unique<ctpwa::EventData>(make_minimal_event_data());
    const ctpwa::EventData* raw = data.get();
    auto snap = state.snapshot(*data);
    EXPECT(snap.valid());
    EXPECT(&snap.events() == raw);            // 正常访问：绑定对象身份不变
    EXPECT(snap.events().nGpus() == 1);
    EXPECT(snap.thetaHost() == (std::vector<double>{0.25, 0.5}));

    data.reset();   // EventData 先析构；AnalysisState 仍存活
    // valid() 保持既有语义：只反映 state token/epoch（noexcept，不解引用 EventData）
    EXPECT(snap.valid());
    // events() 必须抛 logic_error 且消息明确指出 EventData 已析构（不是 UAF）
    EXPECT(throws_logic_error([&] { (void)snap.events(); }));
    const std::string destroyed_msg = logic_error_what([&] { (void)snap.events(); });
    EXPECT(text_contains(destroyed_msg, "EventData has been destroyed"));
    // 其余访问器不依赖 EventData：仍按 state 版本可读，不因事件销毁而失效
    EXPECT(snap.thetaHost() == (std::vector<double>{0.25, 0.5}));
    EXPECT(&snap.amplitudes() == &state.amplitudes());
    EXPECT(&snap.gram() == &state.gram());
    EXPECT(snap.epoch() == 1);

    // state epoch 推进（EventData 仍存活）：events() 仍按 stale 报错（不回归）
    ctpwa::EventData live = make_minimal_event_data();
    auto stale_snap = state.snapshot(live);
    EXPECT(&stale_snap.events() == &live);
    const bool recomputed = state.ensureAmplitudes(make_theta({0.9, 0.8}));
    EXPECT(recomputed);
    EXPECT(!stale_snap.valid());
    const std::string stale_msg = logic_error_what([&] { (void)stale_snap.events(); });
    EXPECT(text_contains(stale_msg, "stale snapshot"));
    auto fresh_snap = state.snapshot(live);
    EXPECT(&fresh_snap.events() == &live);
    EXPECT(fresh_snap.thetaHost() == (std::vector<double>{0.9, 0.8}));

    // state 与 EventData 均销毁：requireEpoch 先报 state destroyed（不触碰悬空 events_）
    auto state2 = std::make_unique<ctpwa::AnalysisState>();
    FakeOps fake2;
    adopt_ready(*state2, fake2, false, make_theta({0.4, 0.6}));
    auto data2 = std::make_unique<ctpwa::EventData>(make_minimal_event_data());
    auto snap2 = state2->snapshot(*data2);
    EXPECT(snap2.valid());
    data2.reset();
    state2.reset();
    EXPECT(!snap2.valid());
    const std::string both_msg = logic_error_what([&] { (void)snap2.events(); });
    EXPECT(text_contains(both_msg, "AnalysisState has been destroyed"));
}

void test_snapshot_event_data_move_token()
{
    section("FitSnapshot event token across EventData move (construct/assign)");
    FakeOps fake;
    ctpwa::AnalysisState state;
    adopt_ready(state, fake, false, make_theta({0.25, 0.5}));

    // --- move 构造：绑定 moved-from 对象的旧 snapshot 立即失效（不 UAF）---
    std::optional<ctpwa::EventData> src;
    src.emplace(make_minimal_event_data());
    auto snap_src = state.snapshot(*src);
    EXPECT(&snap_src.events() == &*src);
    ctpwa::EventData moved = std::move(*src);
    EXPECT(moved.released() == false);
    EXPECT(src->released());   // moved-from
    EXPECT(throws_logic_error([&] { (void)snap_src.events(); }));
    const std::string moved_msg = logic_error_what([&] { (void)snap_src.events(); });
    EXPECT(text_contains(moved_msg, "moved from"));
    // 目标对象持有效令牌：新 snapshot 正常（move 后 token 仍有效）
    auto snap_moved = state.snapshot(moved);
    EXPECT(&snap_moved.events() == &moved);
    EXPECT(snap_moved.events().nGpus() == 1);
    EXPECT(snap_moved.valid());

    // 销毁 moved-from 源对象后，旧 snapshot 仍安全报错（不因源对象析构而 UAF）
    src.reset();
    EXPECT(throws_logic_error([&] { (void)snap_src.events(); }));

    // --- 连续 move 构造，再 release ---
    ctpwa::EventData moved2 = std::move(moved);
    EXPECT(throws_logic_error([&] { (void)snap_moved.events(); }));
    auto snap_moved2 = state.snapshot(moved2);
    EXPECT(&snap_moved2.events() == &moved2);
    EXPECT(snap_moved2.events().nGpus() == 1);
    moved2.release();
    EXPECT(throws_logic_error([&] { (void)snap_moved2.events(); }));
    const std::string rel_msg = logic_error_what([&] { (void)snap_moved2.events(); });
    EXPECT(text_contains(rel_msg, "EventData has been released"));

    // --- move 赋值：目标旧数据与 donor 的旧 snapshot 均失效；不得误读新数据 ---
    std::optional<ctpwa::EventData> target;
    target.emplace(make_minimal_event_data());
    auto snap_target = state.snapshot(*target);
    ctpwa::EventData donor = make_minimal_event_data();
    auto snap_donor = state.snapshot(donor);
    EXPECT(&snap_target.events() == &*target);
    EXPECT(&snap_donor.events() == &donor);
    *target = std::move(donor);
    EXPECT(throws_logic_error([&] { (void)snap_target.events(); }));
    const std::string target_msg = logic_error_what([&] { (void)snap_target.events(); });
    EXPECT(text_contains(target_msg, "EventData has been destroyed"));
    EXPECT(throws_logic_error([&] { (void)snap_donor.events(); }));
    const std::string donor_msg = logic_error_what([&] { (void)snap_donor.events(); });
    EXPECT(text_contains(donor_msg, "moved from"));
    // 目标对象已绑定新数据：新 snapshot 正常；旧 snapshot 再访问仍报错（不误读新数据）
    auto snap_target2 = state.snapshot(*target);
    EXPECT(&snap_target2.events() == &*target);
    EXPECT(snap_target2.events().nGpus() == 1);
    EXPECT(throws_logic_error([&] { (void)snap_target.events(); }));

    // 目标对象析构 → 新 snapshot 报 destroyed；donor 旧 snapshot 仍安全报错
    target.reset();
    EXPECT(throws_logic_error([&] { (void)snap_target2.events(); }));
    const std::string target2_msg = logic_error_what([&] { (void)snap_target2.events(); });
    EXPECT(text_contains(target2_msg, "EventData has been destroyed"));
    EXPECT(throws_logic_error([&] { (void)snap_donor.events(); }));
}

void test_snapshot_event_isolation_and_multi_snapshot()
{
    section("FitSnapshot event token: multi-snapshot & instance isolation");
    FakeOps fa, fb;
    ctpwa::AnalysisState a, b;
    adopt_ready(a, fa, false, make_theta({0.1, 0.2}));
    adopt_ready(b, fb, false, make_theta({0.3, 0.4}));

    auto data_a = std::make_unique<ctpwa::EventData>(make_minimal_event_data());
    ctpwa::EventData data_b = make_minimal_event_data();
    auto sa1 = a.snapshot(*data_a);
    auto sa2 = a.snapshot(*data_a);
    auto sb = b.snapshot(data_b);
    EXPECT(&sa1.events() == data_a.get());
    EXPECT(&sa2.events() == data_a.get());
    EXPECT(&sb.events() == &data_b);

    // 只销毁 A 的 EventData：A 的两个 snapshot 报 destroyed；B 的 snapshot 不受影响
    data_a.reset();
    EXPECT(sa1.valid() && sa2.valid() && sb.valid());   // valid() 仅 state token/epoch
    EXPECT(throws_logic_error([&] { (void)sa1.events(); }));
    EXPECT(throws_logic_error([&] { (void)sa2.events(); }));
    EXPECT(&sb.events() == &data_b);
    EXPECT(sb.events().nGpus() == 1);
    EXPECT(sb.thetaHost() == (std::vector<double>{0.3, 0.4}));

    // 只 release B 的 EventData：B 的 snapshot 报 released；A 的旧 snapshot 仍报 destroyed
    data_b.release();
    EXPECT(throws_logic_error([&] { (void)sb.events(); }));
    const std::string b_msg = logic_error_what([&] { (void)sb.events(); });
    EXPECT(text_contains(b_msg, "EventData has been released"));
    EXPECT(throws_logic_error([&] { (void)sa1.events(); }));
    EXPECT(throws_invalid_argument([&] { (void)b.snapshot(data_b); }));
    EXPECT(sb.thetaHost() == (std::vector<double>{0.3, 0.4}));

    // 同一 state 上绑定不同 EventData 的多个 snapshot 互不影响
    ctpwa::EventData d1 = make_minimal_event_data();
    ctpwa::EventData d2 = make_minimal_event_data();
    ctpwa::EventData d3;   // 默认构造（空但未 release）：令牌有效
    auto s1 = a.snapshot(d1);
    auto s2 = a.snapshot(d2);
    auto s3 = a.snapshot(d3);
    EXPECT(&s1.events() == &d1);
    EXPECT(&s2.events() == &d2);
    EXPECT(&s3.events() == &d3);
    EXPECT(s3.events().nGpus() == 0);
    d1.release();
    EXPECT(throws_logic_error([&] { (void)s1.events(); }));
    EXPECT(&s2.events() == &d2);
    EXPECT(&s3.events() == &d3);
    auto s2b = a.snapshot(d2);   // 同一对象多 snapshot
    EXPECT(&s2b.events() == &d2);
    d2.release();
    EXPECT(throws_logic_error([&] { (void)s2.events(); }));
    EXPECT(throws_logic_error([&] { (void)s2b.events(); }));
    // d3 显式 release 后 snapshot 报 released；重复 release 幂等
    d3.release();
    d3.release();
    EXPECT(throws_logic_error([&] { (void)s3.events(); }));
    const std::string d3_msg = logic_error_what([&] { (void)s3.events(); });
    EXPECT(text_contains(d3_msg, "EventData has been released"));
}

}  // namespace

int main()
{
    std::printf("[test_analysis_state]\n");
    test_static_type_properties();
    test_event_data_resident_layout();
    test_event_data_freed_layout();
    test_event_data_weights_ownership();
    test_event_data_config_metadata();
    test_event_data_builder_and_move();
    test_state_adopt_and_ensure_happy_path();
    test_state_input_validation_keeps_state();
    test_state_amp_failure_and_recovery();
    test_state_gram_failure_keeps_amps();
    test_state_no_free_theta_path();
    test_state_invalidate_and_release();
    test_state_adopt_validation();
    test_state_phsp_freed();
    test_snapshot_weak_token_after_state_destroyed();
    test_snapshot_event_data_release();
    test_state_instance_isolation();
    test_snapshot_event_data_destroyed_while_state_alive();
    test_snapshot_event_data_move_token();
    test_snapshot_event_isolation_and_multi_snapshot();

    if (g_fail) {
        std::printf("[test_analysis_state] %d/%d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    std::printf("[test_analysis_state] all %d checks passed\n", g_checks);
    return 0;
}
