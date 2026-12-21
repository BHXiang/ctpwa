// src/PhspGram.cu — 见 include/PhspGram.h
#include <PhspGram.h>
#include <PhspChunk.h>

#include <chrono>
#include <cstdio>

#include "ComplexType.h"
#include "PrecCpx.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "Backend.h"        // CTPWA_KERNEL / CTPWA_LAUNCH
#include "BackendHelpers.h"
#include "DevBuffer.h"
#include "DeviceGuard.h"
#include "MixedPrecision.h"
#include <MultiGpuStorage.h>

#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

// phsp Gram 的逐元素计算，两段式（双后端都能跑，且结果可复现）：
//   1) phspGramPartKernel: 每个 (工作项 = pair×chunk) 先算一段部分和；
//   2) phspGramSumKernel : 单工作项按固定顺序把部分和加起来。
// 为什么不用 CTPWA_TID 一线程算全部：nA=1 时只有 1 个工作项，30k 次乘加跑在
// 单线程上要 4.8 ms；两段式把行按 256 路切开，快一个量级。
// 为什么不用 blockIdx/shared mem：CPU 垫片没有 block 概念，只有扁平 tid。
// 行切分数 kPhspGramThreads 定义在 PhspChunk.h（与峰值报告口径共享）。

template <typename AmpT>
CTPWA_KERNEL void phspGramPartKernel(const AmpT* __restrict__ A,
                                     int n_rows, int nA, int n_polar,
                                     const double* __restrict__ d_w,
                                     double inv_W_total, int nThreads,
                                     double* __restrict__ part_r,
                                     double* __restrict__ part_i)
{
    // 工作项 = pair × nThreads + lane
    const int item = CTPWA_TID();
    const int nPair = nA * nA;
    if (item >= nPair * nThreads) return;
    const int pair = item / nThreads;
    const int lane = item - pair * nThreads;
    const int i = pair / nA;
    const int j = pair % nA;
    double sr = 0.0, si = 0.0;
    for (int r = lane; r < n_rows; r += nThreads) {
        const AmpT a = A[(size_t)r * nA + i];
        const AmpT b = A[(size_t)r * nA + j];
        // 权重直接在这里乘：省掉"拷到 scratch + 逐元素 scale"两遍搬运。
        // 原来对两个因子各乘 sqrt(w/W)，乘积就是 w/W —— 这里等价地只乘一次。
        const int evt = (n_polar > 0) ? (r / n_polar) : 0;
        const double wt = (d_w != nullptr) ? (d_w[evt] * inv_W_total) : inv_W_total;
        sr += wt * ((double)a.x * (double)b.x + (double)a.y * (double)b.y);
        si += wt * ((double)a.y * (double)b.x - (double)a.x * (double)b.y);
    }
    part_r[item] = sr;
    part_i[item] = si;
}

CTPWA_KERNEL void phspGramSumKernel(int nThreads, double* __restrict__ part_r,
                                    double* __restrict__ part_i, int nA,
                                    ctComplex* __restrict__ out)
{
    const int pair = CTPWA_TID();
    const int nPair = nA * nA;
    if (pair >= nPair) return;
    double sr = 0.0, si = 0.0;
    for (int l = 0; l < nThreads; ++l) {   // 固定顺序
        sr += part_r[pair * nThreads + l];
        si += part_i[pair * nThreads + l];
    }
    out[pair] = ctMake(sr, si);
}

namespace {

// cuBLAS handle 的 RAII 所有者：异常/提前返回时也确保 destroy；create 失败显式抛错。
struct GramCublasHandle {
    cublasHandle_t handle = nullptr;

    explicit GramCublasHandle(const char* what)
    {
        cublasStatus_t st = cublasCreate(&handle);
        if (st != CUBLAS_STATUS_SUCCESS || handle == nullptr) {
            handle = nullptr;
            throw std::runtime_error(std::string("cublasCreate failed in ") + what +
                                     " (status=" + std::to_string((int)st) + ")");
        }
    }

    ~GramCublasHandle()
    {
        if (handle != nullptr) (void)cublasDestroy(handle);
    }

    GramCublasHandle(const GramCublasHandle&) = delete;
    GramCublasHandle& operator=(const GramCublasHandle&) = delete;
};

inline void gramCheckCublas(cublasStatus_t st, const char* what)
{
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) +
                                 " failed (cublas status=" +
                                 std::to_string((int)st) + ")");
    }
}

inline void gramCheckCuda(cudaError_t e, const char* what)
{
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: " +
                                 cudaGetErrorString(e));
    }
}

// 分配 + 失败检查的 Gram 设备临时缓冲（RAII 所有者；失败显式抛错，不静默 nullptr）。
template <class T>
ctpwa::DevBuffer<T> allocGramTemp(int dev, std::size_t n_elems, const char* what)
{
    ctpwa::DevBuffer<T> buf(dev, n_elems);
    if (!buf) {
        throw std::runtime_error(std::string("Gram allocation failed: ") + what +
                                 " (gpu=" + std::to_string(dev) + ", elems=" +
                                 std::to_string(n_elems) + ")");
    }
    return buf;
}

}  // namespace


namespace ctpwa {

void rebuildPhspGram(const std::vector<ctComplex*>& d_all_amplitudes,
                     const std::vector<std::vector<int>>& events,
                     const std::vector<double*>& phsp_weights,
                     bool float_amps, int n_amplitudes, int n_polar, int primary_dev,
                     ctComplex* d_matrix_io,
                     std::function<int()> batch_events,
                     std::vector<std::size_t>* workspace_peak_bytes_per_gpu)
{
    if (d_matrix_io == nullptr)
        throw std::invalid_argument("rebuildPhspGram: d_matrix_io is null");
    if (!batch_events)
        throw std::invalid_argument(
            "rebuildPhspGram: batch_events callback is required "
            "(FitExecutionPlan::phsp_gram_batch_events)");
    if (n_amplitudes <= 0 || n_polar <= 0)
        throw std::invalid_argument(
            "rebuildPhspGram: n_amplitudes/n_polar must be > 0");
    const std::size_t n_gpus = d_all_amplitudes.size();
    if (events.size() != n_gpus)
        throw std::invalid_argument(
            "rebuildPhspGram: events/d_all_amplitudes size mismatch");
    if (n_gpus == 0 || primary_dev < 0 ||
        static_cast<std::size_t>(primary_dev) >= n_gpus) {
        throw std::invalid_argument(
            "rebuildPhspGram: invalid n_gpus/primary_dev");
    }
    // 计划 chunk：唯一来源 = batch_events()（FitExecutionPlan::phsp_gram_batch_events）。
    // Phase 2C 复审加固：删除按空闲显存收窄的旧逻辑；计划值必须 > 0，
    // 运行期不再有第二套 chunk 决策。
    const int kPhspBatch =
        validatePhspGramChunkEvents(batch_events(), "rebuildPhspGram");
    const bool pgprof = getenv("CTPWA_PROF") != nullptr;
    if (pgprof)
        std::printf("[PROF] phspGram chunk: %d events (plan)\n", kPhspBatch);

    // 每次调用只恢复一次（不是逐批/逐事件操作），避免 reCalcAmp 后
    // raw current device 停在最后一张卡；异常路径也同样恢复。
    // 入口设备固定为 primary_dev；退出时还原（等价于原来的 makeScopeExit）
    auto device_guard = makeScopeExit([primary_dev]() {
        ctpwa::ensure_device(primary_dev);
    });
    // Pre-compute total phsp weight for correct global normalization
    double W_total = 0.0;
    for (std::size_t gpu = 0; gpu < n_gpus; ++gpu) {
        const int nP = events[gpu].empty() ? 0 : events[gpu][0];
        if (nP == 0) continue;
        if (gpu < phsp_weights.size() && phsp_weights[gpu] != nullptr) {
            ctpwa::ensure_device(static_cast<int>(gpu));
            thrust::device_ptr<double> dp(phsp_weights[gpu]);
            W_total += thrust::reduce(dp, dp + nP);
        } else {
            W_total += (double)nP;
        }
    }
    if (W_total <= 0.0) W_total = 1.0;

    ctpwa::ensure_device(primary_dev);
    gramCheckCuda(cudaMemset(d_matrix_io, 0,
                             (std::size_t)n_amplitudes * n_amplitudes *
                                 sizeof(ctComplex)),
                  "rebuildPhspGram cudaMemset");
    // peer scratch 分配在 primary/gram 设备；工作区峰值计入该卡。
    auto peer_scratch = allocGramTemp<ctComplex>(
        primary_dev, (std::size_t)n_amplitudes * n_amplitudes,
        "rebuildPhspGram peer scratch");
    // 每卡工作区峰值（计划口径包络；见 include/fit/PhspChunk.h 注释）。
    // 先记 peer scratch（常驻 primary/gram 设备）；再在逐块循环里按实际 nch 取 max。
    std::vector<std::size_t> local_peak(n_gpus, 0u);
    local_peak[static_cast<std::size_t>(primary_dev)] =
        phspGramPeerScratchBytes(n_amplitudes, false);

    // B̄ = Σ_ev,p (w/W)·A·A^H：分块构建（峰值 = 单块 scaled，而非整段 6.7GB 拷贝）。
    // 与构造期流式模式同法：scalePhspAmpsKernel 的 evt 从 0 计 → 权重指针偏移 d_w+c0。
    for (std::size_t gpu = 0; gpu < n_gpus; ++gpu) {
        const int nPhsp = events[gpu].empty() ? 0 : events[gpu][0];
        if (nPhsp == 0) continue;
        if (d_all_amplitudes[gpu] == nullptr)
            throw std::runtime_error(
                "rebuildPhspGram: null resident amplitude pointer on GPU " +
                std::to_string(gpu));
        ctpwa::ensure_device(static_cast<int>(gpu));
        const double* d_w = (gpu < phsp_weights.size()) ? phsp_weights[gpu] : nullptr;
        GramCublasHandle cublas("rebuildPhspGram");
        ctComplex alpha = ctMake(1.0f, 0.0f);
        // CTPWA_PROF: 逐段计时（copy/scale/gemm），仅诊断不参与任何 chunk 决策。
        double t_copy = 0, t_scale = 0, t_gemm = 0;
        auto pgTick = [] { cudaDeviceSynchronize();
                           return std::chrono::high_resolution_clock::now(); };
        auto pgMs = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count(); };
        for (int c0 = 0; c0 < nPhsp; c0 += kPhspBatch) {
            const int nch = std::min(kPhspBatch, nPhsp - c0);
            const int nTot = nch * n_polar * n_amplitudes;
            // 自建 Gram 路径（nA==1）不需要 scratch：权重直接在累加时乘，
            // 省掉"拷一份 + 逐元素 scale"两遍搬运。hybrid 下 A 是 float2，
            // 由模板 kernel 直接读 float2（不再先上转再 CGEMM）。
            const bool hybrid_float_input = float_amps && !ctIsFloatComplex;
            const bool fused_gram = (n_amplitudes == 1);
            // 峰值报告：按实际块大小 nch 计算包络（与计划公式同口径；rebuild 的
            // nA==1 融合路径按计划含 scaled 项，故报告 = 计划 budget，实际物理
            // 分配 ≤ 该包络）。
            const std::size_t chunk_peak = phspGramResidentPeakBytes(
                nch, n_polar, n_amplitudes,
                static_cast<int>(gpu) == primary_dev);
            if (local_peak[gpu] < chunk_peak) local_peak[gpu] = chunk_peak;

            ctpwa::DevBuffer<ctComplex> d_phsp_scaled;
            auto pc0 = pgTick();
            const ctComplex* d_amp_src = d_all_amplitudes[gpu] +
                                         (std::size_t)c0 * n_polar * n_amplitudes;
            if (!fused_gram) {
                d_phsp_scaled = allocGramTemp<ctComplex>(
                    static_cast<int>(gpu), (std::size_t)nTot,
                    "rebuildPhspGram scaled batch");
                // phsp 段在 d_all_amplitudes[gpu] 基址，块起点 = c0 事件 × nPolar×nA
                if (hybrid_float_input) {
                    const float2* srcF =
                        reinterpret_cast<const float2*>(d_all_amplitudes[gpu]) +
                        (std::size_t)c0 * n_polar * n_amplitudes;
                    CTPWA_LAUNCH(castF2ToDouble2Kernel, (nTot + 255) / 256, 256, 0,
                                 srcF,
                                 reinterpret_cast<cuDoubleComplex*>(
                                     d_phsp_scaled.data()),
                                 nTot);
                } else {
                    gramCheckCuda(
                        cudaMemcpy(d_phsp_scaled.data(), d_amp_src,
                                   (std::size_t)nTot * sizeof(ctComplex),
                                   cudaMemcpyDeviceToDevice),
                        "rebuildPhspGram cudaMemcpy(scaled)");
                }
                const int grid = (nTot + 255) / 256;
                auto p0 = pgTick();
                if (pgprof) { t_copy += pgMs(pc0, p0); }
                CTPWA_LAUNCH(scalePhspAmpsKernel, grid, 256, 0,
                             d_phsp_scaled.data(), d_w ? d_w + c0 : nullptr,
                             nch, n_polar, n_amplitudes, 1.0 / W_total, 0);
                auto p1 = pgTick();
                if (pgprof) { t_scale += pgMs(p0, p1); }
            } else {
                auto p0 = pgTick();
                if (pgprof) { t_copy += pgMs(pc0, p0); }
            }

            auto d_phsp_gpu = allocGramTemp<ctComplex>(
                static_cast<int>(gpu),
                (std::size_t)n_amplitudes * n_amplitudes,
                "rebuildPhspGram batch matrix");
            ctComplex beta = ctMake(0.0f, 0.0f);
            auto p2 = pgTick();
            // 小 nA 的 Gram 用自家 kernel：这套形状下 cuBLAS 的启发式会选到病态
            // 实现（实测 nA=1,K=30000 的 cgemm 要 24.5 ms，而 K=300000 只要
            // 0.035 ms）。自家内核按事件顺序累加，结果还可复现。
            const int nPairGram = n_amplitudes * n_amplitudes;
            // 只对 nA == 1 走自家内核：nA>1 时 trans 折叠后的布局与这里假设的
            // 不一致（with_trans 的 Hessian 会差 1e-1 量级，已实测），
            // 在弄清布局前不碰那条路径。
            if (fused_gram) {
                // 两段式部分和：part_r/part_i 各 nPair×kPhspGramThreads
                const int nPart = nPairGram * kPhspGramThreads;
                auto part_r = allocGramTemp<double>(
                    static_cast<int>(gpu), (std::size_t)nPart,
                    "rebuildPhspGram part_r");
                auto part_i = allocGramTemp<double>(
                    static_cast<int>(gpu), (std::size_t)nPart,
                    "rebuildPhspGram part_i");
                if (hybrid_float_input) {
                    const float2* d_ampF =
                        reinterpret_cast<const float2*>(d_all_amplitudes[gpu]) +
                        (std::size_t)c0 * n_polar * n_amplitudes;
                    CTPWA_LAUNCH(phspGramPartKernel<float2>, nPart, 1, 0,
                                 d_ampF, nch * n_polar, n_amplitudes, n_polar,
                                 d_w ? d_w + c0 : nullptr, 1.0 / W_total,
                                 kPhspGramThreads, part_r.data(), part_i.data());
                } else {
                    CTPWA_LAUNCH(phspGramPartKernel<ctComplex>, nPart, 1, 0,
                                 d_amp_src, nch * n_polar, n_amplitudes,
                                 n_polar, d_w ? d_w + c0 : nullptr,
                                 1.0 / W_total, kPhspGramThreads, part_r.data(),
                                 part_i.data());
                }
                CTPWA_LAUNCH(phspGramSumKernel, nPairGram, 1, 0,
                             kPhspGramThreads, part_r.data(), part_i.data(),
                             n_amplitudes, d_phsp_gpu.data());
            } else {
                gramCheckCublas(
                    CUBLAS_CGEMM(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C,
                                 n_amplitudes, n_amplitudes, nch * n_polar,
                                 &alpha, d_phsp_scaled.data(), n_amplitudes,
                                 d_phsp_scaled.data(), n_amplitudes, &beta,
                                 d_phsp_gpu.data(), n_amplitudes),
                    "rebuildPhspGram CGEMM");
            }
            auto p3 = pgTick();
            // 与旧实现保持释放时机一致：scaled 在跨卡累加前释放（RAII 析构兜底）。
            if (!fused_gram) d_phsp_scaled.reset();
            if (pgprof) { t_gemm += pgMs(p2, p3); }

            ctpwa::multi_gpu_add_peer<ctComplex>(
                static_cast<int>(gpu), d_phsp_gpu.data(), primary_dev,
                d_matrix_io, (std::size_t)n_amplitudes * n_amplitudes,
                ctMake(1.0f, 0.0f), peer_scratch);
            // d_phsp_gpu 由 RAII 在块末释放（与旧显式释放时机一致）。
        }
        if (pgprof) {
            std::printf("[PROF] phspGram gpu%zu: copy %.2f, scale %.2f, gemm %.2f ms (nPhsp=%d)\n",
                        gpu, t_copy, t_scale, t_gemm, nPhsp);
            std::fflush(stdout);
        }
    }
    // 多卡循环会把 current device 留在最后一张卡；调用方（reCalcAmp/
    // writeResult/getHessian）随后用 torch 默认 device 建张量，必须回来。
    ctpwa::ensure_device(primary_dev);
    mergePhspGramWorkspacePeak(workspace_peak_bytes_per_gpu, local_peak);
}

torch::Tensor phspMatrixFromGram(const PhspGramInputs& in,
                                 const torch::Tensor& vector,
                                 double* W_out, double* Wtotal_out)
{
        ctpwa::ensure_device(in.primary_dev);
        const int np = in.n_amplitudes;      // B̄ 是 in.n_amplitudes × in.n_amplitudes
        auto opts2d = torch::TensorOptions().dtype(torch::kFloat64);
        TORCH_CHECK((int)vector.numel() == np,
            "phspMatrixFromGram 需要扩展后的振幅向量（in.n_amplitudes=", np,
            "），收到 ", vector.numel());
        TORCH_CHECK(in.d_matrix != nullptr || in.d_matrix_double != nullptr,
            "phsp Gram 未就绪（无 phsp 样本或尚未构建）");

        double W_total = 0.0;
        for (size_t g = 0; g < (*in.events).size(); ++g) {
            int nP = (*in.events)[g][0];
            if (nP == 0) continue;
            if (g < (*in.phsp_weights).size() && (*in.phsp_weights)[g] != nullptr) {
                ctpwa::DeviceGuard dev_guard((int)g);
                std::vector<double> hw(nP);
                cudaMemcpy(hw.data(), (*in.phsp_weights)[g], nP * sizeof(double),
                           cudaMemcpyDeviceToHost);
                for (double x : hw) W_total += x;
            } else {
                W_total += (double)nP;
            }
        }
        if (W_total <= 0.0) W_total = 1.0;

        std::vector<double> Br((size_t)np * np), Bi((size_t)np * np);
        if (in.d_matrix_double != nullptr) {
            std::vector<cuDoubleComplex> tmp((size_t)np * np);
            cudaMemcpy(tmp.data(), in.d_matrix_double,
                       tmp.size() * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
            for (size_t k = 0; k < tmp.size(); ++k) { Br[k] = tmp[k].x; Bi[k] = tmp[k].y; }
        } else {
            std::vector<ctComplex> tmp((size_t)np * np);
            cudaMemcpy(tmp.data(), in.d_matrix, tmp.size() * sizeof(ctComplex),
                       cudaMemcpyDeviceToHost);
            for (size_t k = 0; k < tmp.size(); ++k) { Br[k] = (double)tmp[k].x; Bi[k] = (double)tmp[k].y; }
        }

        auto vcpu = vector.detach().to(torch::kCPU).contiguous();
        // vector 的复数精度随 .so：double 构建是 complex128，原生 float 构建是
        // complex64。这里不能用 std::complex<double>* 硬读（会按 16B 跨步读 8B
        // 数据，得到错误的 v，W_rec=0 → interference_rec 不写）。
        TORCH_CHECK(vcpu.scalar_type() == TORCH_COMPLEX,
            "phspMatrixFromGram: vector dtype 与 .so 复数精度不一致");
        const ctC10Complex* v =
            reinterpret_cast<const ctC10Complex*>(vcpu.data_ptr());

        // 行/列 = 分波 = (链 × 共振态组合)，同一条分波内的多个 LS 组合**相干求和**：
        //   S_p = Σ_{k∈p} v_k A_k
        //   M_pq = W_total · [p==q ? 1 : 2] · Re Σ_{k∈p,l∈q} v_k conj(v_l) conj(B̄_kl)
        // (*in.nSLvectors) 给出的正是每条分波包含几个 SL 振幅（ls_filter: [4] → 1 行）。
        const int npart = (int)(*in.nSLvectors).size();
        std::vector<int> pstart(npart + 1, 0);
        for (int p = 0; p < npart; ++p) pstart[p + 1] = pstart[p] + (*in.nSLvectors)[p];
        TORCH_CHECK(pstart[npart] == np,
            "(*in.nSLvectors) 之和 (", pstart[npart], ") 与 in.n_amplitudes (", np, ") 不一致");

        torch::Tensor M = torch::zeros({ npart, npart }, opts2d);
        double W = 0.0;
        for (int p = 0; p < npart; ++p)
            for (int q = 0; q < npart; ++q) {
                std::complex<double> acc(0.0, 0.0);
                for (int k = pstart[p]; k < pstart[p + 1]; ++k)
                    for (int l = pstart[q]; l < pstart[q + 1]; ++l) {
                        std::complex<double> b(Br[(size_t)k * np + l], Bi[(size_t)k * np + l]);
                        const std::complex<double> vk(v[k].real(), v[k].imag());
                        const std::complex<double> vl(v[l].real(), v[l].imag());
                        acc += vk * std::conj(vl) * std::conj(b);
                    }
                double val = (p == q ? 1.0 : 2.0) * acc.real() * W_total;
                M[p][q] = val;
                if (p == q || q > p) W += val;
            }
        if (W_out) *W_out = W;
        if (Wtotal_out) *Wtotal_out = W_total;
        return M;
    }

}  // namespace ctpwa
