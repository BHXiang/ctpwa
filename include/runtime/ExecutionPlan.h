// include/runtime/ExecutionPlan.h — 运行期执行计划（M2 / Phase 2A + Phase 2C）
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §1.2/§3.3.4/§5 Phase 2A/2C、INV-05）：
//   * RuntimeSpec 是运行期唯一可变策略入口（backend/device/n_gpus/precision/
//     batch_size/mode/streaming/event_layout）；
//   * resolveRuntimeSpec 把用户请求映射到当前 .so 实际可执行的档位；不可执行时
//     显式抛 std::runtime_error，不静默 fallback；
//   * BatchExecutionPlan 由 Profile（静态模型计数）+ n_polar + n_events 派生，
//     runtime 的振幅表 / 强度输出 / workspace 分配只使用该计划里的字节数/偏移
//     （workspace 区域布局由 plan.workspace_layouts_per_gpu 唯一给出），
//     不在别处另算尺寸/布局公式；
//   * Phase 2C 新增 FitExecutionPlan：由 RuntimeSpec + AmpProgram + RuntimeEventLayout
//     派生 Fit/Resident 的完整内存账本（resident A / SL 峰值 / runtime cache /
//     NLL / Hessian / Output workspace / 批扫描 A 与 workspace / Gram / 分块 /
//     放置）；公式只在 ExecutionPlan.cu 计算，MemoryLedger 按 region 对账实际分配；
//   * 本头是纯 host 计划元数据：不得 include torch/CUDA/app/EventLayout/AmpGen/
//     DevBuffer；只依赖标准库与 ParameterPlan（AmpProgram 仅前向声明）。
//
// 接口定位：本文件的计划层类型（RuntimeSpec / ResolvedRuntimeSpec /
// BatchExecutionPlan / WorkspaceLayout / FitExecutionPlan / GpuMemoryPlan /
// RuntimeEventLayout）是 runtime 内部计划元数据，供 AmplitudeRuntime 分配、
// DeviceManager 预检与测试观测；可能随 M2 后续演进调整。稳定的公共窄接口是
// AmpEvaluator.intensity。AmpProgram 只在前向声明中用于 buildFitExecutionPlan
// 的参数类型，本头不依赖 AmpProgram.h。
#pragma once

#include <ParameterPlan.cuh>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ctpwa {

class AmpProgram;  // include/runtime/AmpProgram.h（仅 buildFitExecutionPlan 参数类型）

enum class RuntimeBackend : int {
    AUTO = 0,
    CPU = 1,
    CUDA = 2,
};

enum class RuntimePrecision : int {
    AUTO = 0,
    FLOAT = 1,
    DOUBLE = 2,
    HYBRID = 3,
};

// 运行场景：Batch（单次/按调用 batch，Phase 2A 公共窄接口）、
// FitResident（Fit/Resident 计划，Phase 2C）、ToyMC（独立 ToyMC 批量求值，Phase 3 预留）。
enum class RuntimeMode : int {
    Batch = 0,
    FitResident = 1,
    ToyMC = 2,
};

const char* runtimeBackendName(RuntimeBackend backend);
const char* runtimePrecisionName(RuntimePrecision precision);
const char* runtimeModeName(RuntimeMode mode);
bool runtimeBackendFromString(const std::string& s, RuntimeBackend* out);
bool runtimePrecisionFromString(const std::string& s, RuntimePrecision* out);
bool runtimeModeFromString(const std::string& s, RuntimeMode* out);

// 事件布局（纯 host；命名刻意不引入独立 EventLayout 类型，runtime 源码边界测试
// 禁止该 token）。字段语义与 app 侧 resident 布局一致：
//   events[g]         = {nPhsp, nData, nBkg, ...}（每卡各样本事件数）
//   events_offsets[g] = {0, N_phsp, N_phsp+N_data, ...}（全样本累积偏移）
//   amp_offsets[g]    = 元素数偏移；非流式 {0, N_phsp*PA, ...}；
//                       流式（streaming/phsp_freed）{0, 0, N_data*PA, ...}
//                       （PA = n_polar * n_amplitudes；只对常驻表计数）
//   n_gpus            = GPU 张数（= events.size()）
struct RuntimeEventLayout {
    std::vector<std::vector<int>> events;
    std::vector<std::vector<int>> events_offsets;
    std::vector<std::vector<int>> amp_offsets;
    int n_gpus = 1;
};

// 运行期策略。默认 = 当前编译后端 + 默认精度 + 单设备 + 按调用方 batch 大小 + Batch。
struct RuntimeSpec {
    RuntimeBackend backend = RuntimeBackend::AUTO;
    RuntimePrecision precision = RuntimePrecision::AUTO;
    int device = 0;
    int n_gpus = 1;
    // 0 = 每次 intensity 调用按实际事件数建立 BatchExecutionPlan；
    // >0 = 固定 batch 上限（Phase 2A 允许调用方声明，计划仍按实际 N 构建并校验 <=）。
    int64_t batch_size = 0;
    // Phase 2C：运行场景 / phsp 流式 / Fit 事件布局（Batch/ToyMC 不使用 event_layout）。
    RuntimeMode mode = RuntimeMode::Batch;
    bool streaming = false;
    std::optional<RuntimeEventLayout> event_layout;

    // 字符串构造（Python 绑定用；非法字符串/负数抛 std::invalid_argument）。
    // 前 5 个位置参数与 Phase 2A 兼容；mode_name 缺省 "batch"、streaming 缺省 false。
    // 默认构造仍可用；该构造不校验后端/精度是否与当前 .so 匹配（由 resolveRuntimeSpec 做）。
    RuntimeSpec() = default;
    RuntimeSpec(const std::string& backend_name, int device_ = 0,
                const std::string& precision_name = "auto",
                int64_t batch_size_ = 0, int n_gpus_ = 1,
                const std::string& mode_name = "batch",
                bool streaming_ = false);
};

// 解析后的实际执行档位。
struct ResolvedRuntimeSpec {
    bool is_cuda = false;
    int device = 0;
    int n_gpus = 1;
    bool float_amps = false;  // A 存 float2（double .so 的 hybrid/auto/float，或 float .so）
    bool d_f_float = false;   // dF 存 float2（double .so 的 precision=float，或原生 float .so）
    std::string precision;    // 生效档位名："double" | "hybrid" | "float"
};

// 对齐编译后端/精度/模式并校验支持范围；不支持时抛 std::runtime_error。
//   * Batch/ToyMC：保持 Phase 2A 限制（device=0, n_gpus=1），precision=float 在
//     double .so 上仍显式拒绝（由 native float .so 承担）；
//   * FitResident：允许 n_gpus>=1、device∈[0,n_gpus)；精度映射与旧
//     resolve_fit_runtime_spec 一致（double .so 允许 precision=float 全 float 档）。
ResolvedRuntimeSpec resolveRuntimeSpec(const RuntimeSpec& spec);

// 每卡 batch workspace 的内部布局（纯 host 元数据，不含设备句柄/指针）。
// buildBatchExecutionPlan 计算并填入 BatchExecutionPlan::workspace_layouts_per_gpu，
// 是 AmplitudeRuntime 分配/消费 workspace 的唯一布局来源：
//   * theta_off  → θ 参数缓冲（double[n_theta]，256B 对齐）
//   * v_ext_off  → 扩展耦合向量 v_ext（ctComplex[n_amplitudes]，256B 对齐）
//   * upcast_off → hybrid/auto 档 A 表 float2→double 上转临时（256B 对齐；
//                 原生 float .so 或 n_g=0 时该区长度为 0，offset 仍单调不越界）
//   * total      → 三区总字节数（= BatchExecutionPlan::workspace_bytes_per_gpu[g]）
// 说明：workspace 仅含 theta / v_ext / upcast 三区；强度输出 double[n_g] 是独立
// 输出预算（intensity_bytes_per_gpu），由 runtime 单独分配，不计入 workspace。
struct WorkspaceLayout {
    std::size_t theta_off = 0;
    std::size_t v_ext_off = 0;
    std::size_t upcast_off = 0;
    std::size_t total = 0;
};

// 一次 batch 求值的执行计划：所有字节数/偏移由这里派生，runtime 实际分配使用它。
// 本结构是内部计划层（非稳定公共接口；稳定公共窄接口是 AmpEvaluator.intensity），
// 字段可能随 M2 后续演进调整。
struct BatchExecutionPlan {
    RuntimeSpec spec;
    ResolvedRuntimeSpec resolved;

    int n_events = 0;
    int n_gpus = 0;
    int n_amplitudes = 0;
    int n_polar = 0;
    int n_theta = 0;
    int amp_elem_bytes = 0;  // A 元素字节数（float2=8 / ctComplex=16 或 8）

    // 每卡事件数；Phase 2A 只有 1 张卡，但字段按 per-GPU 组织便于多卡扩展。
    std::vector<int> events_per_gpu;
    // 传给 AmpCasDecay::getAmps / reComputeAmps 的偏移表：单样本 [0, n_g]。
    std::vector<std::vector<int>> events_offsets;
    std::vector<std::vector<int>> amp_offsets;
    // 每卡 A 表字节数；Σ = amp_table_bytes。
    std::vector<std::size_t> amp_bytes_per_gpu;
    std::size_t amp_table_bytes = 0;
    // 每卡强度输出字节数（double[n_g]）与总字节数；独立于 workspace 的输出预算
    // （runtime 单独分配 intensity 输出缓冲，不计入 workspace_bytes*）。
    std::vector<std::size_t> intensity_bytes_per_gpu;
    std::size_t intensity_bytes = 0;
    // 每卡 workspace 布局（theta | v_ext | upcast 三区，256B 对齐）；唯一布局来源。
    // workspace_bytes_per_gpu[g] == workspace_layouts_per_gpu[g].total；
    // workspace_bytes == Σ total。runtime 直接消费该布局的 offsets 与字节预算，
    // 不再另算区域公式；workspace 句柄/指针不暴露给公共 API。
    std::vector<WorkspaceLayout> workspace_layouts_per_gpu;
    std::vector<std::size_t> workspace_bytes_per_gpu;
    std::size_t workspace_bytes = 0;
};

BatchExecutionPlan buildBatchExecutionPlan(const RuntimeSpec& spec,
                                           const Profile& profile,
                                           int n_polar,
                                           int n_events);

// ---------------------------------------------------------------------------
// Phase 2C：Fit/Resident 执行计划与完整内存账本
// ---------------------------------------------------------------------------

// 计划账本的一条区域预算：exact=true 表示实际分配字节必须严格等于 bytes；
// exact=false 表示 bytes 是上界预算（实际 ≤ bytes，MemoryLedger 按此对账）。
struct RegionBudget {
    std::string name;
    std::size_t bytes = 0;
    bool exact = false;
};

// 单张卡的 Fit/Resident 内存计划（全部字节由 ExecutionPlan.cu 计算）。
// 字段口径（详见 ExecutionPlan.cu 文件头公式）：
//   resident_a_bytes        常驻 A 表（amp_offsets[g].back() * amp_elem_bytes，exact）
//   sl_table_peak_bytes     静态 SL 表峰值（n_resident*n_polar*sl_peak_count*16）
//   sl_table_aux_bytes      cas 辅助缓冲上界（σ 动量数组/decayNodes/slComb/polMap 等）
//   sl_scratch_peak_bytes   computeSLAmps 瞬时 d_amp_buffer 峰值上界（与 nEv 同阶）
//   runtime_cache_bytes     AmpCalc 持久缓存上界（dF/prop6/kin/static/d_T/metadata/aux）
//   nll_workspace_bytes     NLL 持久+scratch workspace 上界（含 primary 专属缓冲）
//   hessian_workspace_bytes HessianWorkspace 上界（P=n_theta/nAmp 公式；仅 primary）
//   output_workspace_bytes  写出分块缓冲上界（amp upcast/total/partial/interf）
//   batch_a_bytes           内部 batch scan A 表（每卡上限）
//   scan_workspace_bytes    BatchIntegrals/MatrixErrors 瞬态 workspace（与 chunk 对齐）
//   scan_runtime_cache_bytes 懒建 batch-scan 上下文（AmpCalc+cas）上界（保守）
//   gram_bytes              phsp Gram ctComplex 版（nAmp²*16；仅 gram_device）
//   gram_double_bytes       phsp 流式模式 double Gram（nAmp²*16；仅 gram_device）
//   input_weights_bytes     EventData 原始每事件权重 double[n_events]（保守全样本）
//   theta_bytes             primary 上的 θ 缓冲 double[n_theta]（仅 primary）
// regions 汇总上述每一项（name/bytes/exact）；total_bytes() = Σ regions。
struct GpuMemoryPlan {
    int device = -1;
    int n_phsp = 0;
    int n_data = 0;
    int n_bkg = 0;
    int n_resident = 0;

    std::size_t resident_a_bytes = 0;
    std::size_t sl_table_peak_bytes = 0;
    std::size_t sl_table_aux_bytes = 0;
    std::size_t sl_scratch_peak_bytes = 0;
    std::size_t runtime_cache_bytes = 0;
    std::size_t nll_workspace_bytes = 0;
    std::size_t hessian_workspace_bytes = 0;
    std::size_t output_workspace_bytes = 0;
    std::size_t batch_a_bytes = 0;
    std::size_t scan_workspace_bytes = 0;
    std::size_t scan_runtime_cache_bytes = 0;
    std::size_t gram_bytes = 0;
    std::size_t gram_double_bytes = 0;
    std::size_t input_weights_bytes = 0;
    std::size_t theta_bytes = 0;

    std::vector<RegionBudget> regions;
    std::size_t total_bytes() const;
};

// Fit/Resident 执行计划：由 RuntimeSpec + AmpProgram + RuntimeEventLayout 派生。
// 分块策略（不查空闲显存；env 覆盖保留）：
//   write_result_batch_events  CTPWA_WR_BATCH 优先，否则 100000 / 200MB-per-ev（下限 2000）
//   phsp_gram_batch_events     min(150000, 512MB / per_event)，下限 1
//   phsp_stream_batch_events   min(100000, 200MB / (nPolar*nAmp*8))，下限 2000
//   batch_scan_events          CTPWA_TRUTH_BATCH 优先，否则 min(100000,
//                              max(已知样本总事件数))
struct FitExecutionPlan {
    RuntimeSpec spec;
    ResolvedRuntimeSpec resolved;
    RuntimeEventLayout event_layout;

    int n_gpus = 0;
    int n_amplitudes = 0;
    int n_polar = 0;
    int n_theta = 0;
    int n_particles = 0;   // cas 索引空间粒子数（节点粒子 ∪ 末态）
    int n_sl_peak = 0;     // 静态 SL 保留峰值行数（= 旧 MemoryLayout::slPeakCount）
    bool phsp_freed = false;
    bool early_sl_release = false;
    int primary_device = 0;
    int gram_device = 0;   // Gram 放置卡（= primary_device）

    int batch_scan_events = 0;
    int phsp_gram_batch_events = 0;
    int phsp_stream_batch_events = 0;
    int write_result_batch_events = 0;

    std::vector<GpuMemoryPlan> per_gpu;
    std::size_t total_bytes() const;
    // 结构/放置/账本自洽校验；不满足抛 std::runtime_error。
    void validate() const;
};

// 由程序与事件布局构建 Fit/Resident 计划（spec.mode 必须为 FitResident）。
// 若 spec.event_layout 有值，必须与 layout 完全一致（否则抛 std::runtime_error）；
// layout 不合法 / mode 不支持 / 某张卡 n_resident==0（runtime 不支持空 GPU 分片，
// 且 0 长度 DevBuffer 的 1 元素占位会使账本失真）/ CTPWA_JIT=1（JIT 缓存未入账）
// 均显式抛错。
FitExecutionPlan buildFitExecutionPlan(const RuntimeSpec& spec,
                                       const AmpProgram& program,
                                       const RuntimeEventLayout& layout);

// Phase 2C 迁移辅助（原 FitAllocationAdapter 中迁入计划层）：
//   * splitEventsAcrossGpus：按旧 initializeMultiGPUs 均分规则把每类样本事件数
//     拆到 n_gpus 张卡（前 remainder 张各多 1）；返回 [gpu][sample]。
//   * makeRuntimeEventLayout：由 events[g]={nPhsp,nData,nBkg,...} 按 EventData 规则
//     构造完整 RuntimeEventLayout（含 events_offsets / amp_offsets）。
std::vector<std::vector<int>> splitEventsAcrossGpus(
    const std::vector<int>& init_events, int n_gpus);

RuntimeEventLayout makeRuntimeEventLayout(
    const std::vector<std::vector<int>>& events, int n_polar, int n_amplitudes,
    bool streaming);

}  // namespace ctpwa
