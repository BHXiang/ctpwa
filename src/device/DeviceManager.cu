// DeviceManager.cu — 设备管理实现
//
// 注意（多 GPU 常见 bug）:
//   遍历每个 GPU 执行操作（cudaSetDevice(i)）后，必须恢复主设备
//   （cudaSetDevice(primary)），否则后续操作会在错误的设备上执行。
//   DeviceManager::detect() 已处理该问题；调用方也应通过 setDevice()
//   包装而非直接调用 cudaSetDevice。

#include <DeviceManager.cuh>
#include <Backend.h>
#include <runtime/ExecutionPlan.h>

#if defined(CTPWA_HAS_CUDA)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

namespace {

// 格式化字节数: 123456789 → "117.7 MiB"
std::string formatBytes(double bytes)
{
    char buf[64];
    if (bytes >= 1e9)
        snprintf(buf, sizeof(buf), "%.2f GiB", bytes / 1e9);
    else if (bytes >= 1e6)
        snprintf(buf, sizeof(buf), "%.2f MiB", bytes / 1e6);
    else if (bytes >= 1e3)
        snprintf(buf, sizeof(buf), "%.2f KiB", bytes / 1e3);
    else
        snprintf(buf, sizeof(buf), "%.0f B", bytes);
    return buf;
}

// 一条设备需求（供旧 checkCapacity 与 evaluate_plan_capacity 共用）。
struct DeviceDemand {
    int device = -1;
    double bytes = 0.0;
    std::vector<std::pair<std::string, double>> breakdown;
};

// 容量判据公共实现（B3：free 查询未知/free==0/设备不可用/缺失一律显式 FAIL，
// 不回退 total_memory）。只检查 demands 涉及的设备；其余设备 usage 记 0。
// Phase 2C v2.1（CTPWA_SKIP_MEM_CHECK 语义）：
//   * capacity_known=false：任一所需设备容量未知（缺失/不可用/free 查询失败/
//     free==0/无设备）；此时 skip_allowed=false（不得被 CTPWA_SKIP_MEM_CHECK 绕过）；
//   * skip_allowed=true：仅当全部所需设备容量已知且 overall==FAIL（need>free）时；
//   * OK/WARN：capacity_known=true、skip_allowed=false。
DeviceManager::CapacityResult evaluate_demands(
    const std::vector<DeviceDemand>& demands,
    const std::vector<DeviceInfo>& devices,
    double warn_fraction,
    std::vector<double>* usage_out)
{
    DeviceManager::CapacityResult result;
    if (usage_out) usage_out->assign(devices.size(), 0.0);
    if (devices.empty()) {
        result.overall = DeviceManager::CapacityStatus::FAIL;
        result.failing_device = -1;
        result.failing_buffer = "(no devices)";
        result.capacity_known = false;
        result.skip_allowed = false;
        return result;
    }
    // 任一所需设备容量未知 → 整体不可安全跳过（即使另一张卡是已知 OOM）。
    bool any_unknown = false;

    auto record_fail = [&result](int dev, const std::string& buffer, double need,
                                 double avail,
                                 const std::vector<std::pair<std::string, double>>& bd) {
        if (result.overall == DeviceManager::CapacityStatus::FAIL) return;
        result.overall = DeviceManager::CapacityStatus::FAIL;
        result.failing_device = dev;
        result.failing_buffer = buffer;
        result.required_bytes = need;
        result.available_bytes = avail;
        result.breakdown = bd;
    };

    for (const DeviceDemand& demand : demands) {
        const int i = demand.device;
        if (i < 0 || i >= static_cast<int>(devices.size())) {
            record_fail(i, "(device missing)", demand.bytes, 0.0, demand.breakdown);
            any_unknown = true;
            continue;
        }
        if (usage_out) (*usage_out)[static_cast<std::size_t>(i)] = demand.bytes;

        const DeviceInfo& d = devices[static_cast<std::size_t>(i)];
        if (!d.available) {
            record_fail(i, "(device unavailable)", demand.bytes, 0.0,
                        demand.breakdown);
            any_unknown = true;
            continue;
        }
        // B3：查询失败（unknown）或 free==0 都是显式失败，不再用 total_memory 兜底。
        if (!d.free_memory_known || d.free_memory == 0) {
            record_fail(i, "(free memory query failed)", demand.bytes, 0.0,
                        demand.breakdown);
            any_unknown = true;
            continue;
        }
        const double avail = static_cast<double>(d.free_memory);
        if (demand.bytes > avail) {
            const char* worst = "(unknown)";
            double worst_need = 0.0;
            for (const auto& [name, bytes] : demand.breakdown) {
                if (bytes > worst_need) {
                    worst_need = bytes;
                    worst = name.c_str();
                }
            }
            record_fail(i, worst, demand.bytes, avail, demand.breakdown);
        } else if (demand.bytes > avail * warn_fraction &&
                   result.overall == DeviceManager::CapacityStatus::OK) {
            result.overall = DeviceManager::CapacityStatus::WARN;
        }
    }
    if (any_unknown) {
        result.capacity_known = false;
        result.skip_allowed = false;
    } else {
        result.capacity_known = true;
        result.skip_allowed = (result.overall == DeviceManager::CapacityStatus::FAIL);
    }
    return result;
}

std::vector<std::pair<std::string, double>> plan_breakdown(
    const ctpwa::GpuMemoryPlan& gpu)
{
    std::vector<std::pair<std::string, double>> out;
    out.reserve(gpu.regions.size());
    for (const ctpwa::RegionBudget& r : gpu.regions)
        out.emplace_back(r.name, static_cast<double>(r.bytes));
    return out;
}

}  // namespace

bool capacity_skip_allowed(const DeviceManager::CapacityResult& result)
{
    return result.overall == DeviceManager::CapacityStatus::FAIL &&
           result.capacity_known && result.skip_allowed;
}

// ============================================================
// 设备检测
// ============================================================

DeviceType DeviceManager::backend() const
{
#if defined(CTPWA_BACKEND_CPU)
    return DeviceType::CPU;
#else
    return DeviceType::GPU;
#endif
}

void DeviceManager::detect()
{
    devices_.clear();

#if defined(CTPWA_BACKEND_CPU)
    // ---- CPU 后端：一个伪设备。"显存"用 RAM 替代，容量检查语义不变 ----
    DeviceInfo d;
    d.index = 0;
    d.type = DeviceType::CPU;
    d.available = true;
    {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        d.name = "CPU (" + std::to_string(hw) + " threads)";
    }
    d.cc_major = 0;
    d.cc_minor = 0;
    {
        std::size_t free_b = 0, total_b = 0;
        const bool ok = ctpwa::query_device_memory(0, &free_b, &total_b);
        d.total_memory = ok ? total_b : 0;
        d.free_memory = ok ? free_b : 0;
        d.free_memory_known = ok;
    }
    devices_.push_back(d);
    return;
#else
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        std::fprintf(stderr,
            "DeviceManager: no CUDA devices detected (%s).\n"
            "  当前 .so 是 CUDA 后端，无法在无卡机器上运行；请安装 CPU 版"
            "（CTPWA_BACKEND=cpu 构建）。\n",
            cudaGetErrorString(err));
        return;  // devices_ 为空
    }

    int primary = 0;
    cudaGetDevice(&primary);

    devices_.reserve(count);
    for (int i = 0; i < count; ++i) {
        // 切到目标设备读取属性 + 空闲显存
        if (cudaSetDevice(i) != cudaSuccess) {
            DeviceInfo d;
            d.index = i;
            d.name = "(unavailable)";
            d.available = false;
            d.total_memory = 0;
            d.free_memory = 0;
            d.free_memory_known = false;
            d.type = DeviceType::GPU;
            devices_.push_back(d);
            continue;
        }

        cudaDeviceProp prop;
        std::memset(&prop, 0, sizeof(prop));
        cudaError_t perr = cudaGetDeviceProperties(&prop, i);

        DeviceInfo d;
        d.index = i;
        d.available = (perr == cudaSuccess);
        if (perr == cudaSuccess) {
            d.name = prop.name;
            d.cc_major = prop.major;
            d.cc_minor = prop.minor;
            d.total_memory = prop.totalGlobalMem;
        } else {
            d.name = "(props unavailable)";
        }

        size_t free_mem = 0, total_mem = 0;
        const bool mem_ok = ctpwa::query_device_memory(i, &free_mem, &total_mem);
        if (mem_ok) {
            d.free_memory = free_mem;
            if (perr != cudaSuccess && d.total_memory == 0)
                d.total_memory = total_mem;
            d.free_memory_known = true;
        } else {
            d.free_memory = 0;
            d.free_memory_known = false;
        }

        devices_.push_back(d);
    }

    // ⚠️ 关键：遍历后恢复主设备，避免后续操作跑错设备
    cudaSetDevice(primary);
#endif  // CTPWA_BACKEND_CPU
}

const DeviceInfo& DeviceManager::device(int i) const
{
    static const DeviceInfo empty = {-1, "", 0, 0, 0, 0, false};
    if (i < 0 || i >= (int)devices_.size())
        return empty;
    return devices_[i];
}

const DeviceInfo& DeviceManager::primary() const
{
    return device(0);
}

// ============================================================
// 设备切换
// ============================================================

bool DeviceManager::setDevice(int i) const
{
    if (i < 0 || i >= (int)devices_.size()) {
        std::fprintf(stderr, "DeviceManager: device index %d out of range (%d devices)\n",
                     i, (int)devices_.size());
        return false;
    }
#if defined(CTPWA_BACKEND_CPU)
    return i == 0;   // CPU 后端只有设备 0
#else
    cudaError_t err = cudaSetDevice(i);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "DeviceManager: cudaSetDevice(%d) failed: %s\n",
                     i, cudaGetErrorString(err));
        return false;
    }
    return true;
#endif
}

int DeviceManager::currentDevice() const
{
#if defined(CTPWA_BACKEND_CPU)
    return 0;
#else
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
#endif
}

// ============================================================
// Complex 精度模式
// ============================================================

size_t DeviceManager::complexSize() const
{
    // 编译时精度决定（ctComplex = cuComplex 8B / cuDoubleComplex 16B）。
    // 与 ComplexType.h 的 ctIsFloatComplex 同口径；不 include ComplexType.h，
    // 以保持本 TU 可纯 host 编译（容量预检/账本测试不依赖 torch）。
#if defined(CTPWA_HAS_CUDA) && !defined(CTPWA_DOUBLE_COMPLEX)
    return 8;
#else
    return 16;
#endif
}

// ============================================================
// 显示
// ============================================================

void DeviceManager::print() const
{
    std::printf("DeviceManager: %d device(s)\n", (int)devices_.size());
    for (const auto& d : devices_) {
        // 显示"预计占用/总量"; 未估算过时回退显示空闲量（detect 快照）
        double used = (size_t)d.index < estimated_usage_.size()
                          ? estimated_usage_[d.index]
                          : (double)d.free_memory;
        if (d.type == DeviceType::CPU) {
            std::printf("  [%d] %s, memory %s / %s%s\n",
                        d.index, d.name.c_str(), formatBytes(used).c_str(),
                        formatBytes((double)d.total_memory).c_str(),
                        d.available ? "" : " [unavailable]");
        } else {
            std::printf("  [%d] %s (sm_%d%d), memory %s / %s%s\n",
                        d.index, d.name.c_str(), d.cc_major, d.cc_minor,
                        formatBytes(used).c_str(),
                        formatBytes((double)d.total_memory).c_str(),
                        d.available ? "" : " [unavailable]");
        }
    }
    // complex_precision_ 是预留枚举(默认 Float, 从未接线)——直接打印会误导
    // (double .so 下显示 "float (16 B/value)")。这里只报告编译事实;
    // 运行时存储档位(A/dF 几字节)由 analysis 经 setStorageNote 注入后打印。
    // std::printf("  complex 编译精度: %s (%zu B/value)\n",
    //             (sizeof(ctComplex) == 16) ? "double2" : "float2",
    //             complexSize());
    // if (!storage_note_.empty())
    //     std::printf("  运行时存储: %s\n", storage_note_.c_str());
}

// ============================================================
// 内存估算
// ============================================================

DeviceManager::MemEstimate DeviceManager::estimate(
    int n_events_per_gpu, int n_amplitudes,
    int n_polar, int n_slcombs, int n_particles,
    bool has_bkg, int n_theta) const
{
    // 旧式标量估算（公式与旧 MemoryLayout 预检口径逐项一致；不依赖已删除的
    // MemoryLayout.h）。注意：这是 Phase 2A/2B 的预检口径，不含 runtime cache /
    // NLL / Hessian / Output workspace 等 Phase 2C 项；Fit/Resident 预检请用
    // FitExecutionPlan + evaluate_plan_capacity/checkCapacity(plan)。
    MemEstimate m;
    m.total_bytes_gpu = 0.0;
    m.total_bytes_other = 0.0;

    auto add = [&](const char* name, double bytes) { m.breakdown.emplace_back(name, bytes); };

    const double n_ev = static_cast<double>(n_events_per_gpu);
    const double amp = n_ev * static_cast<double>(n_amplitudes) *
                       static_cast<double>(n_polar) *
                       static_cast<double>(amplitudeBytes());
    const double slamp = n_ev * static_cast<double>(n_polar) *
                         static_cast<double>(n_slcombs) * 16.0;
    const double mom = n_ev * static_cast<double>(n_particles) * 4.0 * 8.0;
    const double T = n_ev * static_cast<double>(n_polar) *
                     static_cast<double>(complexSize());
    const double w_data = n_ev * static_cast<double>(n_polar) *
                          static_cast<double>(complexSize());
    const double w_bkg = has_bkg ? w_data : 0.0;
    const double weights = n_ev * 3.0 * 8.0;
    const double grad = static_cast<double>(n_amplitudes) *
                            static_cast<double>(complexSize()) +
                        static_cast<double>(n_theta) * 8.0;
    const double workspace = mom + T + w_data + w_bkg + weights + grad;

    add("d_all_amplitudes", amp);
    add("d_slamps", slamp);
    add("d_momenta", mom);
    add("d_T", T);
    add("data w buffer", w_data);
    if (has_bkg) add("bkg w buffer", w_bkg);
    add("weights x3", weights);
    m.total_bytes_gpu = amp + slamp + workspace;

    add("grad buffers", grad);

    const double phsp_mat = static_cast<double>(n_amplitudes) *
                            static_cast<double>(n_amplitudes) *
                            static_cast<double>(complexSize());
    add("d_phsp_matrix (主 GPU)", phsp_mat);
    m.total_bytes_other = phsp_mat;
    return m;
}

DeviceManager::CapacityResult DeviceManager::checkCapacity(
    const std::vector<int>& events_per_gpu,
    int n_amplitudes, int n_polar, int n_slcombs, int n_particles,
    bool has_bkg, int n_theta, double warn_fraction) const
{
    std::vector<DeviceDemand> demands;
    demands.reserve(events_per_gpu.size());
    for (std::size_t i = 0; i < events_per_gpu.size(); ++i) {
        // 每个 GPU 的事件数用 data/phsp 的最大者估算峰值内存
        // （调用方传入的是"该 GPU 分配到的最大样本事件数"）。
        MemEstimate m = estimate(events_per_gpu[i], n_amplitudes, n_polar,
                                 n_slcombs, n_particles, has_bkg, n_theta);
        DeviceDemand d;
        d.device = static_cast<int>(i);
        d.bytes = m.total_bytes_gpu + m.total_bytes_other;
        d.breakdown = std::move(m.breakdown);
        demands.push_back(std::move(d));
    }
    return evaluate_demands(demands, devices_, warn_fraction, &estimated_usage_);
}

DeviceManager::CapacityResult DeviceManager::checkCapacity(
    const ctpwa::FitExecutionPlan& plan, double warn_fraction) const
{
    // plan 的放置/账本自洽先校验；不合法直接抛（而不是静默按坏计划预检）。
    plan.validate();
    std::vector<DeviceDemand> demands;
    demands.reserve(plan.per_gpu.size());
    for (const ctpwa::GpuMemoryPlan& gpu : plan.per_gpu) {
        DeviceDemand d;
        d.device = gpu.device;
        d.bytes = static_cast<double>(gpu.precheck_peak_bytes());
        d.breakdown = plan_breakdown(gpu);
        demands.push_back(std::move(d));
    }
    return evaluate_demands(demands, devices_, warn_fraction, &estimated_usage_);
}

DeviceManager::CapacityResult evaluate_plan_capacity(
    const ctpwa::FitExecutionPlan& plan,
    const std::vector<DeviceInfo>& devices,
    double warn_fraction)
{
    // plan.validate() 已由调用方按需执行；这里直接按 plan.per_gpu 的放置生成需求
    // （gram 已在 gram_device 的 total 中）。
    std::vector<DeviceDemand> demands;
    demands.reserve(plan.per_gpu.size());
    for (const ctpwa::GpuMemoryPlan& gpu : plan.per_gpu) {
        DeviceDemand d;
        d.device = gpu.device;
        d.bytes = static_cast<double>(gpu.precheck_peak_bytes());
        d.breakdown = plan_breakdown(gpu);
        demands.push_back(std::move(d));
    }
    return evaluate_demands(demands, devices, warn_fraction, nullptr);
}
