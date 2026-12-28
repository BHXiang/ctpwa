// DeviceManager.cuh — 统一设备管理：GPU 枚举、属性、内存估算与容量预检
//
// 设计目标:
//   1. 集中管理 GPU 个数、型号、算力、显存信息（避免散落的 cudaGetDeviceCount）
//   2. 根据事件数/振幅数等估算各 GPU 缓冲区内存，预检输入数据能否被设备承载
//   3. 预留 CPU 后端（DeviceType::CPU）与双精度 complex（ComplexPrecision::Double）
//      的扩展点，当前不实现
//
// 用法:
//   DeviceManager devmgr;
//   devmgr.detect();                    // 初始化时枚举设备
//   devmgr.print();                     // 打印设备列表
//   auto result = devmgr.checkCapacity(events_per_gpu, n_amps, n_pol, ...);
//   if (result.overall == DeviceManager::CapacityStatus::FAIL) {
//       // 已知容量不足：提醒并可继续（precheck_peak 是保守上界）；
//       // 容量未知/查询失败/设备缺失：调用方必须显式失败。
//   }

#pragma once

#include <string>
#include <vector>
#include <utility>
#include <cstddef>

namespace ctpwa {
struct FitExecutionPlan;  // include/runtime/ExecutionPlan.h（仅 Capacity 预检参数）
}

// 设备类型
//   GPU: CUDA 设备（CTPWA_BACKEND_CUDA 构建）
//   CPU: 伪设备（CTPWA_BACKEND_CPU 构建）。只有一个，index==0，
//        "显存"用可用 RAM 替代，容量检查语义不变。
enum class DeviceType {
    GPU = 0,
    CPU = 1
};

// Complex 精度模式（预留 double 精度，当前仅 float）
enum class ComplexPrecision {
    Float = 0,   // ctComplex (float2), 8 bytes — 当前行为
    Double = 1   // cuDoubleComplex (double2), 16 bytes — 预留
};

// 单个设备的静态信息
struct DeviceInfo {
    int    index;              // 设备索引
    std::string name;          // 型号名，如 "NVIDIA GeForce RTX 3060" / "CPU (16 threads)"
    int    cc_major;           // 算力主版本 (sm_86 → 8)；CPU 为 0
    int    cc_minor;           // 算力次版本 (sm_86 → 6)；CPU 为 0
    size_t total_memory;       // 总显存 (bytes)；CPU 为总 RAM
    size_t free_memory;        // detect() 时的空闲显存快照 (bytes)；CPU 为可用 RAM
    bool   available;          // 是否可达
    DeviceType type = DeviceType::GPU;  // 设备类型（CPU 后端为 CPU）
    // B3 修复（Phase 2C）：free_memory 是否来自成功的内存查询。detect() 查询
    // 失败（cudaMemGetInfo/query_device_memory 返回 false）时置 false 且
    // free_memory=0；checkCapacity 必须显式 FAIL，**不得**回退到 total_memory。
    bool   free_memory_known = true;
};

class DeviceManager {
public:
    // ============================================================
    // 设备检测
    // ============================================================

    // 枚举设备。
    //   CTPWA_BACKEND_CUDA: 枚举 GPU（GPU 为 0 时 devices_ 为空）
    //   CTPWA_BACKEND_CPU:  固定一个 CPU 伪设备（index 0）
    void detect();

    // 当前构建的后端类型（由构建宏决定，与是否有卡无关）
    DeviceType backend() const;
    bool isCpu() const { return backend() == DeviceType::CPU; }

    int numDevices() const { return static_cast<int>(devices_.size()); }
    bool hasDevices() const { return !devices_.empty(); }
    const DeviceInfo& device(int i) const;
    const DeviceInfo& primary() const;   // 主设备 = 设备 0

    // ============================================================
    // 设备切换（带错误检查的 cudaSetDevice 包装）
    // ============================================================

    bool setDevice(int i) const;
    int  currentDevice() const;

    // ============================================================
    // Complex 精度模式（预留 double 精度切换）
    // ============================================================

    void setComplexPrecision(ComplexPrecision p) { complex_precision_ = p; }
    ComplexPrecision complexPrecision() const { return complex_precision_; }
    // 单个 complex 值的内存占用: Float→8B, Double→16B
    size_t complexSize() const;

    // 运行时驻留振幅 A 的每元素字节数（8=float2，16=double2）。
    // 缺省 0 = 回退到编译期 complexSize(); 调用方在 precision 解析后设置。
    void setAmplitudeBytes(size_t bytes) { amplitude_bytes_ = bytes; }
    size_t amplitudeBytes() const {
        return amplitude_bytes_ ? amplitude_bytes_ : complexSize();
    }

    // 运行时存储档位说明（由 analysis 初始化时注入; print() 展示）:
    // 例: "A float2(8B) | dF double2(16B) | 核心 double (precision: auto)"
    void setStorageNote(const std::string& n) { storage_note_ = n; }
    const std::string& storageNote() const { return storage_note_; }

    // ============================================================
    // 显示
    // ============================================================

    void print() const;

    // ============================================================
    // 内存估算与容量预检
    // ============================================================

    struct MemEstimate {
        double total_bytes_gpu;   // 单 GPU 峰值总内存（事件相关部分 + 固定部分）
        double total_bytes_other; // 跨 GPU 分配（仅主 GPU 等，不乘事件数）
        std::vector<std::pair<std::string, double>> breakdown;  // 明细
    };

    // 估算单个 GPU 的内存需求（旧式标量估算；公式与旧 MemoryLayout 预检口径
    // 保持一致，供 Python estimateMemory / 兼容调用使用；Fit/Resident 预检请用
    // FitExecutionPlan + evaluate_plan_capacity / checkCapacity(plan)）。
    //   n_events_per_gpu: 该 GPU 的事件数（data + phsp 分开后按 GPU 分到的最大者）
    //   n_amplitudes: 振幅总数
    //   n_polar: 极化数
    //   n_slcombs: 所有独立 chain×JP 级联组合的 SL 表计数之和（共享表不重复）
    //   n_particles: 末态粒子数（d_momenta 用）
    //   has_bkg: 是否有背景样本
    //   n_theta: 自由共振态参数数（d_grad_res 用）
    MemEstimate estimate(int n_events_per_gpu, int n_amplitudes,
                         int n_polar, int n_slcombs, int n_particles,
                         bool has_bkg, int n_theta = 0) const;

    enum class CapacityStatus { OK = 0, WARN = 1, FAIL = 2 };

    struct CapacityResult {
        CapacityStatus overall = CapacityStatus::OK;
        int    failing_device = -1;      // FAIL 时第一个失败的 GPU
        std::string failing_buffer;      // FAIL 时具体的 buffer 名
        double required_bytes = 0.0;     // FAIL 时该 GPU 需要的字节
        double available_bytes = 0.0;    // FAIL 时该 GPU 的可用显存
        // FAIL 时该 GPU 的估算明细（便于定位到底是 A、SL 表还是临时 buffer）
        std::vector<std::pair<std::string, double>> breakdown;
        // Phase 2C 复审加固（v2.1）：B3 / 容量预检语义。
        //   * capacity_known=false：任何所需设备的容量未知（查询失败/free==0/
        //     不可用/设备缺失/无设备）→ 调用方必须显式失败，不能用提醒/跳过
        //     掩盖设备或查询异常；
        //   * skip_allowed=true：仅当容量**已知**且不足（overall==FAIL 且失败原因
        //     为 need>free，free 来自成功查询且 >0）时成立；OK/WARN 时为 false。
        //     调用方对已知容量不足默认打印提醒后继续（保留 CTPWA_SKIP_MEM_CHECK
        //     仅为旧脚本兼容）。
        bool capacity_known = true;
        bool skip_allowed = false;
    };

    // 预检：给定的每-GPU 事件分布能否被设备集承载。
    //   events_per_gpu: 每个 GPU 的事件数（data + phsp 分开后的最大值）
    //   warn_fraction: 占用率超过该比例 → WARN（默认 80%）
    //   任一 GPU 需求超过可用显存 → FAIL
    CapacityResult checkCapacity(const std::vector<int>& events_per_gpu,
                                  int n_amplitudes, int n_polar, int n_slcombs,
                                  int n_particles, bool has_bkg, int n_theta = 0,
                                  double warn_fraction = 0.8) const;

    // Phase 2C / B3：用 FitExecutionPlan 的 per-GPU 预检峰值（常驻区 + 阶段
    // 瞬态 max；gram 已在 gram_device）对比 detect() 的空闲显存快照。要求每张涉及设备
    // free_memory_known=true 且 free_memory>0；否则显式 FAIL（failing_buffer
    // 为 "(free memory query failed)"），绝不回退 total_memory。
    CapacityResult checkCapacity(const ctpwa::FitExecutionPlan& plan,
                                  double warn_fraction = 0.8) const;

private:
    std::vector<DeviceInfo> devices_;
    // 最近一次 checkCapacity 得到的每 GPU 预计占用（bytes, 与 devices_ 同下标;
    // 为空表示还没估算过——print() 此时回退显示空闲量）。checkCapacity 是
    // const 接口, 故为 mutable。
    mutable std::vector<double> estimated_usage_;
    size_t amplitude_bytes_ = 0;   // 0 = 使用 complexSize()
    ComplexPrecision complex_precision_ = ComplexPrecision::Float;
    std::string storage_note_;   // 运行时存储档位（analysis 注入; 空则不打印）
};

// 纯 host 可测的容量预检入口（Phase 2C / B3）：
//   * 输入 plan 来自 buildFitExecutionPlan，devices 可来自 DeviceManager::detect()
//     或测试构造的 fake DeviceInfo 向量（含 free_memory_known=false / free=0）；
//   * 每张卡 need = plan.per_gpu[g].precheck_peak_bytes()（常驻区 + Hessian
//     阶段额外 runtime cache + 各阶段瞬态峰值的 max；gram 已归到 gram_device；
//     不是 19-region 总和；写出阶段默认按 writeResult 的 result 分支计，
//     writeInterfResult 的完整 output_full 通过 precheck_peak_bytes(true) 查看）；
//   * 设备缺失 / 不可用 / free_memory_known=false / free_memory==0 → FAIL
//     （failing_buffer 分别为 "(device missing)" / "(device unavailable)" /
//      "(free memory query failed)"），任何情况下都不使用 total_memory 兜底；
//   * need > free → FAIL（failing_buffer 为最大 region 名）；need > warn_fraction*free
//     → WARN（overall 仍为 OK 时升级）。
DeviceManager::CapacityResult evaluate_plan_capacity(
    const ctpwa::FitExecutionPlan& plan,
    const std::vector<DeviceInfo>& devices,
    double warn_fraction = 0.8);

// Phase 2C 复审加固（v2.1）：已知容量不足的判定 helper。
//   true  仅当 result.overall==FAIL 且 result.skip_allowed（容量已知且 need>free）；
//   false 当 OK/WARN、查询失败/free==0/不可用/缺设备（capacity_known=false）。
// 调用方用它把“已知容量不足（默认提醒继续）”与“设备/查询异常（必须报错）”分开。
bool capacity_skip_allowed(const DeviceManager::CapacityResult& result);
