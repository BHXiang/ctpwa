// include/runtime/ExecutionPlan.h — 运行期执行计划（M2 / Phase 2A 最小契约）
//
// 契约（ARCHITECTURE_REFACTOR_PLAN.md §1.2/§3.3.4/§5 Phase 2A）：
//   * RuntimeSpec 是运行期唯一可变策略入口（backend/device/n_gpus/precision/batch）；
//   * resolveRuntimeSpec 把用户请求映射到当前 .so 实际可执行的档位；不可执行时
//     显式抛 std::runtime_error，不静默 fallback；
//   * BatchExecutionPlan 由 Profile（静态模型计数）+ n_polar + n_events 派生，
//     runtime 的振幅表 / 强度输出 / workspace 分配只使用该计划里的字节数/偏移
//     （workspace 区域布局由 plan.workspace_layouts_per_gpu 唯一给出），
//     不在别处另算尺寸/布局公式；
//   * Phase 2A 仅支持单设备（device=0, n_gpus=1）batch 模式；多卡/Fit/Resident
//     计划由 Phase 2C 扩展。
//
// 接口定位：本文件的计划层类型（RuntimeSpec / ResolvedRuntimeSpec /
// BatchExecutionPlan / WorkspaceLayout）是 runtime 内部计划元数据，供
// AmplitudeRuntime 分配与测试观测；可能随 M2 Phase 2C 及后续演进调整。稳定的
// 公共窄接口是 AmpEvaluator.intensity。
#pragma once

#include <ParameterPlan.cuh>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ctpwa {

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

const char* runtimeBackendName(RuntimeBackend backend);
const char* runtimePrecisionName(RuntimePrecision precision);
bool runtimeBackendFromString(const std::string& s, RuntimeBackend* out);
bool runtimePrecisionFromString(const std::string& s, RuntimePrecision* out);

// 运行期策略。默认 = 当前编译后端 + 默认精度 + 单设备 + 按调用方 batch 大小。
struct RuntimeSpec {
    RuntimeBackend backend = RuntimeBackend::AUTO;
    RuntimePrecision precision = RuntimePrecision::AUTO;
    int device = 0;
    int n_gpus = 1;
    // 0 = 每次 intensity 调用按实际事件数建立 BatchExecutionPlan；
    // >0 = 固定 batch 上限（Phase 2A 允许调用方声明，计划仍按实际 N 构建并校验 <=）。
    int64_t batch_size = 0;
    // Phase 2A 只支持 batch 模式；Fit/Resident 模式在 Phase 2C 接入。
    bool batch_mode = true;

    // 字符串构造（Python 绑定用；非法字符串/负数抛 std::invalid_argument）。
    // 默认构造仍可用；该构造不校验后端/精度是否与当前 .so 匹配（由 resolveRuntimeSpec 做）。
    RuntimeSpec() = default;
    RuntimeSpec(const std::string& backend_name, int device_ = 0,
                const std::string& precision_name = "auto",
                int64_t batch_size_ = 0, int n_gpus_ = 1);
};

// 解析后的实际执行档位。
struct ResolvedRuntimeSpec {
    bool is_cuda = false;
    int device = 0;
    int n_gpus = 1;
    bool float_amps = false;  // A 存 float2（double .so 的 hybrid/auto，或 float .so）
    bool d_f_float = false;   // dF 存 float2（仅全 float .so）
    std::string precision;    // 生效档位名："double" | "hybrid" | "float"
};

// 对齐编译后端/精度并校验 Phase 2A 支持范围；不支持时抛 std::runtime_error。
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
// 字段可能随 M2 Phase 2C 及后续演进调整。
struct BatchExecutionPlan {
    RuntimeSpec spec;
    ResolvedRuntimeSpec resolved;

    int n_events = 0;
    int n_gpus = 0;
    int n_amplitudes = 0;
    int n_polar = 0;
    int n_theta = 0;
    int amp_elem_bytes = 0;  // A 元素字节数（float2=8 / ctComplex=16 或 8）

    // 每卡事件数；Phase 2A 只有 1 张卡，但字段按 per-GPU 组织便于 2C 扩展。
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

}  // namespace ctpwa
