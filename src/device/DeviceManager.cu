// DeviceManager.cu — 设备管理实现
//
// 注意（多 GPU 常见 bug）:
//   遍历每个 GPU 执行操作（cudaSetDevice(i)）后，必须恢复主设备
//   （cudaSetDevice(primary)），否则后续操作会在错误的设备上执行。
//   DeviceManager::detect() 已处理该问题；调用方也应通过 setDevice()
//   包装而非直接调用 cudaSetDevice。

#include <DeviceManager.cuh>
#include <ComplexType.h>
#include <Backend.h>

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

}  // namespace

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
    d.total_memory = ctpwa::total_memory();
    d.free_memory = ctpwa::available_memory();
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
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess)
            d.free_memory = free_mem;
        else
            d.free_memory = 0;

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
    // 编译时精度决定（ctComplex = cuComplex 8B / cuDoubleComplex 16B），
    // ComplexPrecision 枚举保留为运行时查询接口
    return sizeof(ctComplex);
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
    MemEstimate m;
    m.total_bytes_gpu = 0.0;
    m.total_bytes_other = 0.0;

    const double ne = (double)n_events_per_gpu;
    const double cs = (double)complexSize();       // complex 值大小 (8/16)
    const double amp_cs = (double)amplitudeBytes(); // A 的运行时存储大小
    const double sl = 16.0;                        // thrust::complex<double> 固定 16B
    const double db = 8.0;                         // double

    auto add = [&](const char* name, double bytes) {
        m.breakdown.emplace_back(name, bytes);
    };

    // ---- 事件相关（per GPU）：A 用本卡全部常驻事件，其他临时缓冲以此作保守上界 ----
    double amp = ne * n_amplitudes * n_polar * amp_cs;   // d_all_amplitudes（运行时档位）
    double slamp = ne * n_polar * n_slcombs * sl;        // d_slamps
    double mom = ne * n_particles * 32.0;                // d_momenta (LorentzVector = 4×double)
    double T = ne * n_polar * cs;                        // d_T
    double w_data = ne * n_polar * cs;                   // data w buffer
    double w_bkg = has_bkg ? ne * n_polar * cs : 0.0;    // bkg w buffer
    double weights = ne * db * 3.0;                      // data/phsp/bkg 权重

    add("d_all_amplitudes", amp);
    add("d_slamps", slamp);
    add("d_momenta", mom);
    add("d_T", T);
    add("data w buffer", w_data);
    if (has_bkg) add("bkg w buffer", w_bkg);
    add("weights x3", weights);

    m.total_bytes_gpu = amp + slamp + mom + T + w_data + w_bkg + weights;

    // ---- 固定部分（每 GPU 一份的小 buffer + 主 GPU 独有）----
    double grad_buf = n_amplitudes * cs;                 // d_grad_global / d_grad_buf
    double grad_res = n_theta * db;                      // d_grad_res
    add("grad buffers", grad_buf + grad_res);
    m.total_bytes_gpu += grad_buf + grad_res;

    // ---- 仅主 GPU（跨 GPU 分配）----
    double phsp_mat = (double)n_amplitudes * n_amplitudes * cs;  // d_phsp_matrix
    add("d_phsp_matrix (主 GPU)", phsp_mat);
    m.total_bytes_other = phsp_mat;

    return m;
}

DeviceManager::MemEstimate DeviceManager::estimate(
    const ctpwa::MemoryLayout& layout, int gpu, bool has_bkg, int n_theta) const
{
    MemEstimate m;
    m.total_bytes_gpu = 0.0;
    m.total_bytes_other = 0.0;

    const double ne = (double)layout.residentEvents((std::size_t)gpu);
    const double cs = (double)layout.complex_element_bytes;
    const double db = 8.0;
    auto add = [&](const char* name, double bytes) { m.breakdown.emplace_back(name, bytes); };

    // A/SL 来自统一布局，其他临时 buffer 保持旧预检的保守上界。
    const double amp = (double)layout.amplitudeBytes((std::size_t)gpu);
    const double slamp = (double)layout.slTableBytes((std::size_t)gpu);
    const double mom = ne * layout.n_particles * 32.0;
    const double T = ne * layout.n_polar * cs;
    const double w_data = ne * layout.n_polar * cs;
    const double w_bkg = has_bkg ? ne * layout.n_polar * cs : 0.0;
    const double weights = ne * db * 3.0;

    add("d_all_amplitudes", amp);
    add("d_slamps", slamp);
    add("d_momenta", mom);
    add("d_T", T);
    add("data w buffer", w_data);
    if (has_bkg) add("bkg w buffer", w_bkg);
    add("weights x3", weights);
    m.total_bytes_gpu = amp + slamp + mom + T + w_data + w_bkg + weights;

    const double grad_buf = layout.n_amplitudes * cs;
    const double grad_res = n_theta * db;
    add("grad buffers", grad_buf + grad_res);
    m.total_bytes_gpu += grad_buf + grad_res;

    const double phsp_mat = (double)layout.n_amplitudes * layout.n_amplitudes * cs;
    add("d_phsp_matrix (主 GPU)", phsp_mat);
    m.total_bytes_other = phsp_mat;
    return m;
}

DeviceManager::CapacityResult DeviceManager::checkCapacity(
    const std::vector<int>& events_per_gpu,
    int n_amplitudes, int n_polar, int n_slcombs, int n_particles,
    bool has_bkg, int n_theta, double warn_fraction) const
{
    CapacityResult result;

    if (devices_.empty()) {
        result.overall = CapacityStatus::FAIL;
        result.failing_device = -1;
        result.failing_buffer = "(no devices)";
        return result;
    }

    // 记录每 GPU 预计占用（与 devices_ 同下标; 无事件分布信息时记 0）。
    // 注意: 连同 unavailable 设备一起找平, 保证 print() 下标对应。
    estimated_usage_.assign(devices_.size(), 0.0);

    // 每个 GPU 的事件数用 data/phsp 的最大者估算峰值内存
    // （调用方传入的是"该 GPU 分配到的最大样本事件数"）
    for (size_t i = 0; i < devices_.size() && i < events_per_gpu.size(); ++i) {
        const DeviceInfo& d = devices_[i];
        if (!d.available) continue;

        MemEstimate m = estimate(events_per_gpu[i], n_amplitudes, n_polar,
                                 n_slcombs, n_particles, has_bkg, n_theta);
        double need = m.total_bytes_gpu + m.total_bytes_other;
        estimated_usage_[i] = need;

        // 可用显存：detect 时的空闲快照。若快照为 0（未知），用总显存兜底
        double avail = (d.free_memory > 0) ? (double)d.free_memory
                                           : (double)d.total_memory;

        if (need > avail) {
            // 记录第一张失败卡，但继续估算其余 GPU：
            // 否则 print() 会把后续 GPU 显示成 0 B，看起来像没有被使用。
            if (result.overall != CapacityStatus::FAIL) {
                const char* worst = "";
                double worst_need = 0.0;
                for (const auto& [name, bytes] : m.breakdown) {
                    if (bytes > worst_need) { worst_need = bytes; worst = name.c_str(); }
                }
                result.overall = CapacityStatus::FAIL;
                result.failing_device = (int)i;
                result.failing_buffer = worst;
                result.required_bytes = need;
                result.available_bytes = avail;
                result.breakdown = m.breakdown;
            }
        } else if (need > avail * warn_fraction &&
                   result.overall == CapacityStatus::OK) {
            result.overall = CapacityStatus::WARN;
        }
    }

    return result;
}

DeviceManager::CapacityResult DeviceManager::checkCapacity(
    const ctpwa::MemoryLayout& layout, bool has_bkg, int n_theta, double warn_fraction) const
{
    CapacityResult result;
    if (devices_.empty()) {
        result.overall = CapacityStatus::FAIL;
        result.failing_device = -1;
        result.failing_buffer = "(no devices)";
        return result;
    }

    estimated_usage_.assign(devices_.size(), 0.0);
    for (size_t i = 0; i < devices_.size() && i < layout.gpuCount(); ++i) {
        const DeviceInfo& d = devices_[i];
        if (!d.available) continue;
        MemEstimate m = estimate(layout, (int)i, has_bkg, n_theta);
        const double need = m.total_bytes_gpu + m.total_bytes_other;
        estimated_usage_[i] = need;
        const double avail = (d.free_memory > 0) ? (double)d.free_memory
                                                 : (double)d.total_memory;
        if (need > avail) {
            if (result.overall != CapacityStatus::FAIL) {
                const char* worst = "";
                double worst_need = 0.0;
                for (const auto& [name, bytes] : m.breakdown) {
                    if (bytes > worst_need) { worst_need = bytes; worst = name.c_str(); }
                }
                result.overall = CapacityStatus::FAIL;
                result.failing_device = (int)i;
                result.failing_buffer = worst;
                result.required_bytes = need;
                result.available_bytes = avail;
                result.breakdown = m.breakdown;
            }
        } else if (need > avail * warn_fraction && result.overall == CapacityStatus::OK) {
            result.overall = CapacityStatus::WARN;
        }
    }
    return result;
}
