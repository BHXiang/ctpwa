// src/runtime/ExecutionPlan.cu — 运行期策略解析与 batch 执行计划（M2 / Phase 2A）
//
// 本文件是 Phase 2A 运行期尺寸/偏移/字节预算/workspace 布局的**唯一来源**：
//   * resolveRuntimeSpec：把 RuntimeSpec 映射到当前 .so 实际可执行的档位；
//     不可执行组合显式抛 std::runtime_error（不静默 fallback）；
//   * buildBatchExecutionPlan：由 Profile（静态模型计数）+ n_polar + n_events
//     派生 events_per_gpu / offsets / A 表字节 / 强度输出字节 / workspace 布局
//     （workspace_layouts_per_gpu 的 offsets 与 total）。AmplitudeRuntime 的 A 表、
//     强度输出与 workspace 分配/偏移直接使用这里给出的字段，不在别处另算尺寸或
//     布局公式。
//
// 口径说明（与 M2/2A 交接及 analysis 旧路径对齐）：
//   * 偏移表与旧 `getIntensity` / `EventLayout` 一致：
//       events_offsets[g] = {0, n_g}
//       amp_offsets[g]    = {0, n_g * n_polar * n_amplitudes}   （元素数）
//   * amp_elem_bytes = resolved.float_amps ? sizeof(float2) : sizeof(ctComplex)：
//       CPU 构建恒 double → 16B；CUDA double .so + hybrid → float2(8B)；
//       CUDA double .so + double → ctComplex(16B)；CUDA float .so → 8B。
//   * 强度输出恒为 double[n_g]（公共接口返回 CPU float64 [N]），作为独立输出预算
//     记在 intensity_bytes_per_gpu / intensity_bytes；runtime 单独分配 intensity
//     输出缓冲（intensity_outs），不计入 workspace。
//   * workspace = theta + v_ext + upcast 三区，每区 256B 对齐，由
//     workspace_layouts_per_gpu[g] = {theta_off, v_ext_off, upcast_off, total}
//     唯一给出布局（不再包含未使用的 intensity/offsets 尾部区域）：
//       [0] theta 参数缓冲        align256(n_theta * sizeof(double))
//       [1] 耦合向量 v_ext        align256(n_amplitudes * sizeof(ctComplex))
//       [2] A float->double 上转   align256((float_amps && !ctIsFloatComplex)
//                                          ? n_g * n_polar * n_amplitudes * sizeof(ctComplex)
//                                          : 0)
//     其中 [2] 只在 double .so 的 hybrid/auto（A 存 float2、计算用 double）时需要；
//     原生 float .so 不需要上转。offsets 依次为 theta_off=0、v_ext_off=theta 区末、
//     upcast_off=v_ext 区末、total=upcast 区末；workspace_bytes_per_gpu[g] ==
//     total，workspace_bytes == Σ total。
//   * N=0（空 batch）合法：保留 n_gpus/n_amplitudes/n_polar/n_theta 与偏移结构，
//     A/强度字节为 0；workspace 仍含 theta/v_ext 区（>0，若 n_theta/n_amps>0），
//     upcast 区长度为 0（offset 单调不越界）。
//   * `batch_size > 0` 表示调用方声明的固定 batch 上限：计划仍按实际 N 构建并校验
//     N <= batch_size；Phase 2A 不在内部把超限 batch 分块，超限显式抛错。

#include <runtime/ExecutionPlan.h>

#include <ComplexType.h>  // ctComplex / float2 / ctIsFloatComplex（含 CudaCompat.h）
#include <CudaCompat.h>   // CTPWA_HAS_CUDA

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ctpwa {

namespace {

// 编译期实际后端/精度：CPU 构建固定 double（与 Initialize.cu 的 CPU 分支一致）；
// CUDA 构建由 ComplexType.h 的 ctIsFloatComplex 判断原生 double/float .so。
#if defined(CTPWA_HAS_CUDA)
constexpr bool kCompiledCuda = true;
constexpr bool kCompiledFloatSo = ctIsFloatComplex;
#else
constexpr bool kCompiledCuda = false;
constexpr bool kCompiledFloatSo = false;
#endif

std::string normalizedToken(const std::string& s)
{
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    std::string out;
    out.reserve(e - b);
    for (std::size_t i = b; i < e; ++i)
        out.push_back(static_cast<char>(
            std::tolower(static_cast<unsigned char>(s[i]))));
    return out;
}

std::size_t align256(std::size_t bytes)
{
    return (bytes + 255u) & ~static_cast<std::size_t>(255u);
}

}  // namespace

const char* runtimeBackendName(RuntimeBackend backend)
{
    switch (backend) {
        case RuntimeBackend::AUTO: return "auto";
        case RuntimeBackend::CPU: return "cpu";
        case RuntimeBackend::CUDA: return "cuda";
    }
    return "unknown";
}

const char* runtimePrecisionName(RuntimePrecision precision)
{
    switch (precision) {
        case RuntimePrecision::AUTO: return "auto";
        case RuntimePrecision::FLOAT: return "float";
        case RuntimePrecision::DOUBLE: return "double";
        case RuntimePrecision::HYBRID: return "hybrid";
    }
    return "unknown";
}

bool runtimeBackendFromString(const std::string& s, RuntimeBackend* out)
{
    if (out == nullptr) return false;
    const std::string t = normalizedToken(s);
    if (t == "auto") { *out = RuntimeBackend::AUTO; return true; }
    if (t == "cpu") { *out = RuntimeBackend::CPU; return true; }
    if (t == "cuda") { *out = RuntimeBackend::CUDA; return true; }
    return false;
}

bool runtimePrecisionFromString(const std::string& s, RuntimePrecision* out)
{
    if (out == nullptr) return false;
    const std::string t = normalizedToken(s);
    if (t == "auto") { *out = RuntimePrecision::AUTO; return true; }
    if (t == "float") { *out = RuntimePrecision::FLOAT; return true; }
    if (t == "double") { *out = RuntimePrecision::DOUBLE; return true; }
    if (t == "hybrid") { *out = RuntimePrecision::HYBRID; return true; }
    return false;
}

RuntimeSpec::RuntimeSpec(const std::string& backend_name, int device_,
                         const std::string& precision_name,
                         int64_t batch_size_, int n_gpus_)
{
    if (!runtimeBackendFromString(backend_name, &backend))
        throw std::invalid_argument(
            "RuntimeSpec: invalid backend '" + backend_name +
            "' (auto|cpu|cuda)");
    if (!runtimePrecisionFromString(precision_name, &precision))
        throw std::invalid_argument(
            "RuntimeSpec: invalid precision '" + precision_name +
            "' (auto|float|double|hybrid)");
    if (device_ < 0)
        throw std::invalid_argument("RuntimeSpec: device must be >= 0");
    if (n_gpus_ < 1)
        throw std::invalid_argument("RuntimeSpec: n_gpus must be >= 1");
    if (batch_size_ < 0)
        throw std::invalid_argument("RuntimeSpec: batch_size must be >= 0");
    device = device_;
    n_gpus = n_gpus_;
    batch_size = batch_size_;
    batch_mode = true;
}

ResolvedRuntimeSpec resolveRuntimeSpec(const RuntimeSpec& spec)
{
    // ---- 1) 后端：AUTO → 当前编译后端；显式请求与编译后端不符 → 显式失败 ----
    RuntimeBackend backend = spec.backend;
    if (backend == RuntimeBackend::AUTO)
        backend = kCompiledCuda ? RuntimeBackend::CUDA : RuntimeBackend::CPU;
    if (backend != RuntimeBackend::CPU && backend != RuntimeBackend::CUDA) {
        throw std::runtime_error(
            "resolveRuntimeSpec: unknown backend enum value " +
            std::to_string(static_cast<int>(spec.backend)));
    }
    if (backend == RuntimeBackend::CUDA && !kCompiledCuda) {
        throw std::runtime_error(
            "resolveRuntimeSpec: backend=cuda requested but this build is "
            "CPU-only (CTPWA_BACKEND_CPU); rebuild with CUDA backend or use "
            "backend=auto/cpu");
    }
    if (backend == RuntimeBackend::CPU && kCompiledCuda) {
        throw std::runtime_error(
            "resolveRuntimeSpec: backend=cpu requested but this build only "
            "contains the CUDA backend (CTPWA_BACKEND_CUDA); use backend=auto/cuda");
    }

    // ---- 2) Phase 2A 执行范围：仅单设备（device=0, n_gpus=1）batch 模式 ----
    if (spec.device != 0) {
        throw std::runtime_error(
            "resolveRuntimeSpec: Phase 2A supports only device=0 (got device=" +
            std::to_string(spec.device) + ")");
    }
    if (spec.n_gpus != 1) {
        throw std::runtime_error(
            "resolveRuntimeSpec: Phase 2A supports only n_gpus=1 (got n_gpus=" +
            std::to_string(spec.n_gpus) + "); multi-GPU plans are Phase 2C");
    }
    if (!spec.batch_mode) {
        throw std::runtime_error(
            "resolveRuntimeSpec: Phase 2A supports only batch_mode=true "
            "(Fit/Resident execution plans are Phase 2C)");
    }
    if (spec.batch_size < 0) {
        throw std::runtime_error(
            "resolveRuntimeSpec: batch_size must be >= 0 (0 = per-call batch, "
            ">0 = fixed batch cap; got " + std::to_string(spec.batch_size) + ")");
    }

    // ---- 3) 精度：与 analysis 的 Initialize.cu 解析逐项对齐 ----
    const RuntimePrecision req = spec.precision;
    if (req != RuntimePrecision::AUTO && req != RuntimePrecision::FLOAT &&
        req != RuntimePrecision::DOUBLE && req != RuntimePrecision::HYBRID) {
        throw std::runtime_error(
            "resolveRuntimeSpec: unknown precision enum value " +
            std::to_string(static_cast<int>(spec.precision)));
    }

    ResolvedRuntimeSpec out;
    out.is_cuda = (backend == RuntimeBackend::CUDA);
    out.device = 0;
    out.n_gpus = 1;

    if (!out.is_cuda) {
        // CPU 后端固定全 double：float 档位只为省显存，CPU 不需要；
        // 配置里的 auto/hybrid/float/double 都照收并映射到 double（同 Initialize.cu）。
        out.float_amps = false;
        out.d_f_float = false;
        out.precision = "double";
        return out;
    }

    if (!kCompiledFloatSo) {
        // CUDA double .so（默认产物）
        if (req == RuntimePrecision::DOUBLE) {
            out.float_amps = false;
            out.d_f_float = false;
            out.precision = "double";
        } else if (req == RuntimePrecision::FLOAT) {
            // 全 float 档需要模板化双实例的完整接线（dF float2 + float 核心），
            // Phase 2A 尚未接入；显式失败，不静默降级成 hybrid。
            throw std::runtime_error(
                "resolveRuntimeSpec: precision=float (full-float mode) is not "
                "supported on a double build in Phase 2A; use precision=auto, "
                "hybrid or double (or build a native float .so)");
        } else {
            // auto / hybrid：A 存 float2(8B) + 核心/dF double（混合精度）
            out.float_amps = true;
            out.d_f_float = false;
            out.precision = "hybrid";
        }
        return out;
    }

    // CUDA 原生 float .so：auto/hybrid/float 均原生 float；double 无法提精度
    if (req == RuntimePrecision::DOUBLE) {
        throw std::runtime_error(
            "resolveRuntimeSpec: precision=double requested but this build is a "
            "native float build (CTPWA_COMPLEX=float); rebuild the default double "
            ".so to use double precision");
    }
    out.float_amps = true;
    out.d_f_float = true;
    out.precision = "float";
    return out;
}

BatchExecutionPlan buildBatchExecutionPlan(const RuntimeSpec& spec,
                                           const Profile& profile,
                                           int n_polar,
                                           int n_events)
{
    if (n_events < 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: n_events must be >= 0 (got " +
            std::to_string(n_events) + ")");
    }
    if (n_polar <= 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: n_polar must be >= 1 (got " +
            std::to_string(n_polar) + ")");
    }
    if (profile.n_amplitudes <= 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: Profile.n_amplitudes must be > 0 (got " +
            std::to_string(profile.n_amplitudes) + "); build the model/AmpProgram first");
    }
    if (profile.n_theta < 0 || profile.n_blocks < 0 || profile.n_chains < 0) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: invalid Profile counts (n_theta=" +
            std::to_string(profile.n_theta) + ", n_blocks=" +
            std::to_string(profile.n_blocks) + ", n_chains=" +
            std::to_string(profile.n_chains) + ")");
    }

    BatchExecutionPlan plan;
    plan.spec = spec;
    plan.resolved = resolveRuntimeSpec(spec);

    if (spec.batch_size > 0 &&
        static_cast<std::int64_t>(n_events) > spec.batch_size) {
        throw std::runtime_error(
            "buildBatchExecutionPlan: n_events (" + std::to_string(n_events) +
            ") exceeds RuntimeSpec.batch_size (" + std::to_string(spec.batch_size) +
            "); Phase 2A builds one plan per call and does not chunk internally");
    }

    plan.n_events = n_events;
    plan.n_gpus = plan.resolved.n_gpus;  // Phase 2A 恒为 1
    plan.n_amplitudes = profile.n_amplitudes;
    plan.n_polar = n_polar;
    plan.n_theta = profile.n_theta;

    // A 元素存储宽度：hybrid/原生 float 为 float2(8B)；全 double 为 ctComplex。
    plan.amp_elem_bytes = static_cast<int>(
        plan.resolved.float_amps ? sizeof(float2) : sizeof(ctComplex));

    const int n_gpus = plan.n_gpus;
    plan.events_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);
    plan.events_offsets.resize(static_cast<std::size_t>(n_gpus));
    plan.amp_offsets.resize(static_cast<std::size_t>(n_gpus));
    plan.amp_bytes_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);
    plan.intensity_bytes_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);
    plan.workspace_layouts_per_gpu.assign(static_cast<std::size_t>(n_gpus),
                                          WorkspaceLayout{});
    plan.workspace_bytes_per_gpu.assign(static_cast<std::size_t>(n_gpus), 0);

    // 每卡事件数：Phase 2A 只有 1 张卡（全部事件落在 GPU 0）；按余数分配写法
    // 保持 2C 扩展多卡时口径不变（n_gpus=1 时 events_per_gpu[0] == n_events）。
    const int base_events = n_events / n_gpus;
    const int remainder = n_events % n_gpus;

    const bool needs_amp_upcast =
        plan.resolved.float_amps && !ctIsFloatComplex;  // double .so 的 hybrid/auto

    // workspace 仅含 theta + v_ext + upcast 三区（各 256B 对齐）；theta/v_ext 与
    // 每卡事件数无关，这里先算好。intensity 输出是独立预算，不进入 workspace。
    const std::size_t theta_region = align256(
        static_cast<std::size_t>(plan.n_theta) * sizeof(double));
    const std::size_t vector_region = align256(
        static_cast<std::size_t>(plan.n_amplitudes) * sizeof(ctComplex));

    for (int g = 0; g < n_gpus; ++g) {
        const int n_g = base_events + (g < remainder ? 1 : 0);
        plan.events_per_gpu[static_cast<std::size_t>(g)] = n_g;

        // 单样本偏移表：与旧 Analysis::getIntensity 的临时布局逐项一致。
        plan.events_offsets[static_cast<std::size_t>(g)] = {0, n_g};

        const std::int64_t amp_elems_64 =
            static_cast<std::int64_t>(n_g) *
            static_cast<std::int64_t>(plan.n_polar) *
            static_cast<std::int64_t>(plan.n_amplitudes);
        if (amp_elems_64 > std::numeric_limits<int>::max()) {
            throw std::runtime_error(
                "buildBatchExecutionPlan: amplitude table elements (" +
                std::to_string(amp_elems_64) + ") overflow int offsets; "
                "reduce n_events / n_polar / n_amplitudes");
        }
        const int amp_elems = static_cast<int>(amp_elems_64);
        plan.amp_offsets[static_cast<std::size_t>(g)] = {0, amp_elems};
        plan.amp_bytes_per_gpu[static_cast<std::size_t>(g)] =
            static_cast<std::size_t>(amp_elems) *
            static_cast<std::size_t>(plan.amp_elem_bytes);
        plan.intensity_bytes_per_gpu[static_cast<std::size_t>(g)] =
            static_cast<std::size_t>(n_g) * sizeof(double);

        // workspace 布局（每区 256B 对齐，口径见文件头注释）：offsets 与 total 是
        // AmplitudeRuntime 分配/消费 workspace 的唯一依据。
        const std::size_t upcast_region = needs_amp_upcast
            ? align256(static_cast<std::size_t>(n_g) *
                       static_cast<std::size_t>(plan.n_polar) *
                       static_cast<std::size_t>(plan.n_amplitudes) *
                       sizeof(ctComplex))
            : 0u;
        WorkspaceLayout layout;
        layout.theta_off = 0;
        layout.v_ext_off = layout.theta_off + theta_region;
        layout.upcast_off = layout.v_ext_off + vector_region;
        layout.total = layout.upcast_off + upcast_region;
        plan.workspace_layouts_per_gpu[static_cast<std::size_t>(g)] = layout;
        plan.workspace_bytes_per_gpu[static_cast<std::size_t>(g)] = layout.total;
        plan.amp_table_bytes += plan.amp_bytes_per_gpu[static_cast<std::size_t>(g)];
        plan.intensity_bytes += plan.intensity_bytes_per_gpu[static_cast<std::size_t>(g)];
        plan.workspace_bytes += layout.total;
    }

    return plan;
}

}  // namespace ctpwa
