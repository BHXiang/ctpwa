// include/fit/PhspGramBuild.h — 构造期的 B̄ 构建（阶段 4.3 收尾）
//
// `analysis::initialize` 里有两段几乎重复的代码：phsp 流式模式下按块重建、以及
// phsp 常驻模式下按块重建。两者都是"每卡取一段振幅 → 上转/缩放 → CGEMM → 跨卡
// axpy 到主卡的 B̄"，只是数据来源不同。
//
// 把它们收进本模块之后：`analysis` 只负责准备输入并调用，per-GPU 循环不再出现在 app 层。
//
// Phase 2C 复审加固（task-31）：
//   * chunk 全部来自 FitExecutionPlan（phsp_gram_batch_events / phsp_stream_batch_events），
//     不查询空闲显存、不做运行期收窄；
//   * 设备临时缓冲全部 DevBuffer/RAII 持有，异常路径自动释放；
//   * 三个入口均可选报告每卡 Gram 工作区峰值（`workspace_peak_bytes_per_gpu`；口径见
//     include/fit/PhspChunk.h），供 analysis 记入 MemoryLedger region `gram_workspace`。
//
// ⚠ **仅单卡验证**：本机只有 1 张卡，P2P 归并（gpu != primary 的分支）在这里跑不到。
#pragma once

#include <Amplitude.cuh>   // LorentzVector
#include <ComplexType.h>
#include <EventLayout.h>
#include <DevBuffer.h>
#include <MultiGpuStorage.h>

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ctpwa {

struct PhspGramBuildCtx {
    // 每卡的 phsp 事件数（= layout.events[gpu][0]）与维度
    const std::vector<std::vector<int>>* events = nullptr;
    int n_amplitudes = 0;
    int n_polar = 0;
    int primary_dev = 0;
    bool float_amps = false;
    double W_total = 1.0;

    const std::vector<double*>* phsp_weights = nullptr;

    // 驻留模式：常驻振幅表（每卡一块）；流式模式：留空
    const MultiGpuStorage<ctComplex>* d_all_amplitudes = nullptr;

    // 输出：B̄（ctComplex 版）在主卡累加
    DevBuffer<ctComplex>* d_phsp_matrix = nullptr;

    // 每卡每批事件数：来自 FitExecutionPlan::phsp_gram_batch_events（计划唯一来源；
    // 必须 > 0，不再查询空闲显存，也不在运行期收窄）
    std::function<int()> batch_events;
};

// 常驻模式：从 d_all_amplitudes 的 phsp 段按块重建 B̄。
//   workspace_peak_bytes_per_gpu: 可选输出；按 GPU 记录本次构建的工作区峰值字节
//   （resident 口径：scaled+matrix+part+peer，见 PhspChunk.h）。若向量为空/过短则
//   扩展补 0，已有值逐卡取 max。
void buildPhspGramResident(
    const PhspGramBuildCtx& ctx,
    std::vector<std::size_t>* workspace_peak_bytes_per_gpu = nullptr);

// 流式模式（phsp 振幅不驻留）：每批现算振幅 → 同时累加 ctComplex 版与 double 版 B̄。
//   * 分块靠临时改写 layout 的 offsets 驱动 calculateAmplitudes，末尾恢复；
//   * double 版 B̄ 供 phsp_sum 使用（与 ctComplex 版同一归一化）。
struct PhspGramStreamCtx {
    ctpwa::EventLayout* layout = nullptr;                 // 会被临时改写 offsets（函数内保存/恢复）
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>* Vp4_all = nullptr;
    int n_amplitudes = 0;
    int n_polar = 0;
    int primary_dev = 0;
    bool float_amps = false;
    double W_total = 1.0;
    const std::vector<double*>* phsp_weights = nullptr;
    DevBuffer<ctComplex>* d_phsp_matrix = nullptr;
    DevBuffer<cuDoubleComplex>* d_phsp_matrix_double = nullptr;

    // 一批事件的振幅表（由 analysis 提供，内部走 MultiGpuStorage）
    std::function<MultiGpuStorage<ctComplex>(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>&)> calculate_amplitudes;
};

//   batch_cap: 每批事件数上限，来自 FitExecutionPlan::phsp_stream_batch_events
//              （必须 > 0；不查询空闲显存）
//   workspace_peak_bytes_per_gpu: 可选输出；streaming 口径
//              （upcast+scaled+m_c+batch_d+m_d+peer，见 PhspChunk.h）
void buildPhspGramStreaming(
    const PhspGramStreamCtx& ctx,
    int batch_cap, const std::vector<double*>& phsp_weights_vec,
    std::vector<std::size_t>* workspace_peak_bytes_per_gpu = nullptr);

}  // namespace ctpwa
