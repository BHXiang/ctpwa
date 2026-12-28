// include/fit/FastGram.cuh — CUDA 融合 Gram 累积核（矩阵误差 Gram 模式用）
//
// 本轮从 tmp/math_innovation/agents/gram_bench 的 fused_opt_det 接入：
//   * 输入 A 按行主序 [K][nA]（K = nEvents * nPolar，row = event*nPolar + pol），
//     K 行按 event 权重 sqrt(w_event)（可选；无权重为 1）缩放；
//   * 只计算 Hermitian 上三角，per-block partial 写回后由固定顺序 reduce 补全，
//     逐位可复现；
//   * 输出布局与现有 cublasZgemm(N,C) 路径一致：G[i + j*nA] = Σ_row w A[row,i] conj(A[row,j])；
//   * partial 缓冲复用调用方的 ws_matrix 尾部（不新增设备分配；不跳过批末释放）。
//
// 仅 CUDA 后端、double .so、nA ≤ 31 时启用；其余情况调用方回退现有 upcast+cuBLAS 路径。
// 注意：不做 /W_total 归一化（Gram 模式输入权重恒为原权重；invW 参数保留为 1.0）。
#pragma once

#if defined(CTPWA_HAS_CUDA)

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace ctpwa {
namespace fastgram {

struct Cplx {
    double x, y;
};

__host__ __device__ __forceinline__ void pair_ij_opt(int idx, int nA, int& i, int& j)
{
    if (idx < nA) {
        i = idx;
        j = idx;
        return;
    }
    int t = idx - nA;
    for (int a = 0; a < nA; ++a) {
        const int cnt = nA - 1 - a;
        if (t < cnt) {
            i = a;
            j = a + 1 + t;
            return;
        }
        t -= cnt;
    }
    i = 0;
    j = 0;
}

template <typename InT>
__device__ __forceinline__ Cplx load_scaled_row_elem(const InT* __restrict__ A,
                                                     long long gr, int c, int nA,
                                                     double s)
{
    if constexpr (std::is_same_v<InT, float2>) {
        const float2 a = A[gr * nA + c];
        return {s * (double)a.x, s * (double)a.y};
    } else {
        const double2 a = A[gr * nA + c];
        return {s * a.x, s * a.y};
    }
}

__device__ __forceinline__ double fast_gram_scaled_weight(const double* __restrict__ w,
                                                          long long gr, int npolar,
                                                          double invW)
{
    const double wv = (w != nullptr) ? w[gr / npolar] : 1.0;
    return (wv > 0.0) ? sqrt(wv * invW) : 0.0;
}

// Row-tiled fused kernel: one Hermitian pair per thread; deterministic partials.
template <typename InT, int NA>
__global__ void __launch_bounds__(512) fused_rowtile_kernel(
    const InT* __restrict__ A, const double* __restrict__ w, long long K,
    int npolar, int nblocks, int tile_rows, double invW, int nA_runtime,
    Cplx* __restrict__ partial)
{
    const int nA = (NA > 0) ? NA : nA_runtime;
    const int pairs = nA * (nA + 1) / 2;
    extern __shared__ unsigned char smem[];
    Cplx* sA = reinterpret_cast<Cplx*>(smem);
    double* sScale = reinterpret_cast<double*>(sA + (long long)tile_rows * nA);

    const long long rows_per_block = (K + nblocks - 1) / nblocks;
    const long long r_begin = (long long)blockIdx.x * rows_per_block;
    const long long r_end = min(K, r_begin + rows_per_block);
    const int tid = threadIdx.x;
    if (r_begin >= r_end) {
        if (tid < pairs)
            partial[(long long)blockIdx.x * pairs + tid] = {0.0, 0.0};
        return;
    }

    const bool active = (tid < pairs);
    int i = 0, j = 0;
    if (active) pair_ij_opt(tid, nA, i, j);
    Cplx acc = {0.0, 0.0};
    for (long long base = r_begin; base < r_end; base += tile_rows) {
        for (int r = tid; r < tile_rows; r += blockDim.x) {
            const long long gr = base + r;
            sScale[r] = (gr < r_end) ? fast_gram_scaled_weight(w, gr, npolar, invW) : 0.0;
        }
        __syncthreads();
        const int total = tile_rows * nA;
        for (int idx = tid; idx < total; idx += blockDim.x) {
            const int r = idx / nA;
            const int c = idx - r * nA;
            const long long gr = base + r;
            Cplx v = {0.0, 0.0};
            if (gr < r_end) v = load_scaled_row_elem<InT>(A, gr, c, nA, sScale[r]);
            sA[(long long)r * nA + c] = v;
        }
        __syncthreads();
        if (active) {
            const Cplx* pi = sA + i;
            const Cplx* pj = sA + j;
            double ax = acc.x, ay = acc.y;
            #pragma unroll 4
            for (int r = 0; r < tile_rows; ++r) {
                const Cplx a = pi[(long long)r * nA];
                const Cplx b = pj[(long long)r * nA];
                ax = fma(a.x, b.x, ax);
                ax = fma(a.y, b.y, ax);
                ay = fma(a.y, b.x, ay);
                ay = fma(-a.x, b.y, ay);
            }
            acc.x = ax;
            acc.y = ay;
        }
        __syncthreads();
    }
    if (active) {
        if (i == j) acc.y = 0.0;
        partial[(long long)blockIdx.x * pairs + tid] = acc;
    }
}

// Lane-split fused kernel: each pair is owned by L lanes (groups within a warp);
// shared memory is column-major to avoid bank conflicts. Deterministic partials.
template <typename InT, int NA, int L>
__global__ void __launch_bounds__(1024) fused_lanesplit_kernel(
    const InT* __restrict__ A, const double* __restrict__ w, long long K,
    int npolar, int nblocks, int tile_rows, double invW, int nA_runtime,
    Cplx* __restrict__ partial, bool diag_opt)
{
    const int nA = (NA > 0) ? NA : nA_runtime;
    const int pairs = nA * (nA + 1) / 2;
    const int SH = tile_rows + ((tile_rows & 1) ? 0 : 1);
    extern __shared__ unsigned char smem[];
    Cplx* sA = reinterpret_cast<Cplx*>(smem);
    double* sScale = reinterpret_cast<double*>(sA + (long long)nA * SH);

    const long long rows_per_block = (K + nblocks - 1) / nblocks;
    const long long r_begin = (long long)blockIdx.x * rows_per_block;
    const long long r_end = min(K, r_begin + rows_per_block);

    const int tid = threadIdx.x;
    const int g = tid / L;
    const int lane = tid % L;
    const bool active_pair = (g < pairs);
    int i = 0, j = 0;
    bool is_diag = false;
    if (active_pair) {
        pair_ij_opt(g, nA, i, j);
        is_diag = (i == j);
    }
    Cplx acc = {0.0, 0.0};

    if (r_begin < r_end) {
        for (long long base = r_begin; base < r_end; base += tile_rows) {
            for (int r = tid; r < tile_rows; r += blockDim.x) {
                const long long gr = base + r;
                sScale[r] = (gr < r_end) ? fast_gram_scaled_weight(w, gr, npolar, invW) : 0.0;
            }
            __syncthreads();
            const int total = tile_rows * nA;
            for (int idx = tid; idx < total; idx += blockDim.x) {
                const int r = idx / nA;
                const int c = idx - r * nA;
                const long long gr = base + r;
                Cplx v = {0.0, 0.0};
                if (gr < r_end) v = load_scaled_row_elem<InT>(A, gr, c, nA, sScale[r]);
                sA[(long long)c * SH + r] = v;
            }
            __syncthreads();
            if (active_pair) {
                if (diag_opt && is_diag) {
                    const Cplx* pi = sA + (long long)i * SH;
                    double re = acc.x;
                    #pragma unroll 4
                    for (int r = lane; r < tile_rows; r += L) {
                        const Cplx a = pi[r];
                        re = fma(a.x, a.x, re);
                        re = fma(a.y, a.y, re);
                    }
                    acc.x = re;
                    acc.y = 0.0;
                } else {
                    const Cplx* pi = sA + (long long)i * SH;
                    const Cplx* pj = sA + (long long)j * SH;
                    double ax = acc.x, ay = acc.y;
                    #pragma unroll 4
                    for (int r = lane; r < tile_rows; r += L) {
                        const Cplx a = pi[r];
                        const Cplx b = pj[r];
                        ax = fma(a.x, b.x, ax);
                        ax = fma(a.y, b.y, ax);
                        ay = fma(a.y, b.x, ay);
                        ay = fma(-a.x, b.y, ay);
                    }
                    acc.x = ax;
                    acc.y = ay;
                }
            }
            __syncthreads();
        }
    }
    if (L > 1) {
        #pragma unroll
        for (int off = L / 2; off > 0; off >>= 1) {
            acc.x += __shfl_down_sync(0xffffffffu, acc.x, off, L);
            acc.y += __shfl_down_sync(0xffffffffu, acc.y, off, L);
        }
    }
    if (active_pair && lane == 0) {
        if (i == j) acc.y = 0.0;
        partial[(long long)blockIdx.x * pairs + g] = acc;
    }
}

// Fixed-order reduction of per-block upper-triangle partials; writes full Hermitian out.
__global__ void fast_gram_reduce_kernel(const Cplx* __restrict__ partial,
                                        int nblocks, int nA, int pairs, int T,
                                        cuDoubleComplex* __restrict__ out)
{
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = gtid / T;
    const int lane = gtid % T;
    const bool active = (p < pairs);
    double sx = 0.0, sy = 0.0;
    if (active) {
        const Cplx* base = partial + p;
        int b = lane;
        #pragma unroll 4
        for (; b + 3 * T < nblocks; b += 4 * T) {
            const Cplx v0 = base[(long long)b * pairs];
            const Cplx v1 = base[(long long)(b + T) * pairs];
            const Cplx v2 = base[(long long)(b + 2 * T) * pairs];
            const Cplx v3 = base[(long long)(b + 3 * T) * pairs];
            sx += (v0.x + v1.x) + (v2.x + v3.x);
            sy += (v0.y + v1.y) + (v2.y + v3.y);
        }
        for (; b < nblocks; b += T) {
            const Cplx v = base[(long long)b * pairs];
            sx += v.x;
            sy += v.y;
        }
    }
    if (T > 1) {
        #pragma unroll
        for (int off = T / 2; off > 0; off >>= 1) {
            sx += __shfl_down_sync(0xffffffffu, sx, off, T);
            sy += __shfl_down_sync(0xffffffffu, sy, off, T);
        }
    }
    if (active && lane == 0) {
        int i, j;
        pair_ij_opt(p, nA, i, j);
        if (i == j) sy = 0.0;
        cuDoubleComplex* b0 = out + (long long)i + (long long)j * nA;
        b0->x = sx;
        b0->y = sy;
        if (i != j) {
            cuDoubleComplex* b1 = out + (long long)j + (long long)i * nA;
            b1->x = sx;
            b1->y = -sy;
        }
    }
}

struct Plan {
    bool valid = false;
    bool lanesplit = false;
    int L = 1;
    int blockDim = 32;
    int tileRows = 64;
    int nblocks = 1;
    int pairs = 0;
    int diagOpt = 0;
    size_t shmem = 0;
};

inline int round_up32(int x) { return ((x + 31) / 32) * 32; }

inline int auto_lpa_for_na(int nA)
{
    switch (nA) {
        case 2: return 32;
        case 4: return 32;
        case 8: return 8;
        case 12: return 8;
        default: return 1;
    }
}

inline bool fast_gram_supported(int nA)
{
    return nA >= 1 && nA <= 31;
}

inline Plan make_plan(int nA, long long K, size_t scratch_elems,
                      const cudaDeviceProp& prop)
{
    Plan c;
    c.pairs = nA * (nA + 1) / 2;
    if (c.pairs <= 0 || !fast_gram_supported(nA)) return c;
    if (scratch_elems < (size_t)c.pairs) return c;  // need at least one block partial
    if (K <= 0) return c;

    if (nA == 2 || nA == 4 || nA == 8 || nA == 12) {
        c.lanesplit = true;
        c.L = auto_lpa_for_na(nA);
        c.blockDim = round_up32(c.pairs * c.L);
        if (c.blockDim > 1024) return c;
    } else {
        c.lanesplit = false;
        c.L = 1;
        c.blockDim = round_up32(c.pairs);
        if (c.blockDim > 512) return c;
    }
    if (c.lanesplit) {
        const int groups_per_warp = 32 / c.L;
        c.diagOpt = (nA % groups_per_warp == 0) ? 1 : 0;
    }

    const int warps = (c.blockDim + 31) / 32;
    const int target_warps = (nA == 2) ? 12 : 32;
    int bps = (target_warps + warps - 1) / warps;
    const int max_bps_threads = std::max(1, prop.maxThreadsPerMultiProcessor / c.blockDim);
    const int max_bps = std::min(std::max(1, prop.maxBlocksPerMultiProcessor),
                                 max_bps_threads);
    bps = std::max(1, std::min(bps, max_bps));

    const size_t smem_block = (size_t)prop.sharedMemPerBlock;
    const size_t smem_sm = (size_t)prop.sharedMemPerMultiprocessor;
    const size_t budget = std::min(smem_block, smem_sm / (size_t)bps);
    const size_t margin = 512;
    const int bytes_per_row = nA * 16 + 8;
    const int fixed = c.lanesplit ? nA * 32 : 0;
    int tr = 16;
    if (budget > margin + (size_t)fixed + (size_t)bytes_per_row * 8)
        tr = (int)((budget - margin - (size_t)fixed) / (size_t)bytes_per_row);
    tr = std::max(16, std::min(tr, 256));
    c.tileRows = tr;

    const int SMs = std::max(1, prop.multiProcessorCount);
    int waves = 2;
    if (nA <= 4) waves = 1;
    else if (nA == 31) waves = 4;
    long long nb = (long long)bps * SMs * waves;
    const long long base_cap = (nA <= 4) ? 120 : 60;
    const long long cap_rows = std::max<long long>(base_cap, (K + 499) / 500);
    nb = std::min(nb, cap_rows);
    nb = std::min(nb, 2048LL);
    const long long max_by_scratch = (long long)(scratch_elems / (size_t)c.pairs);
    nb = std::min(nb, max_by_scratch);
    nb = std::min(nb, K);
    nb = std::max(1LL, nb);
    c.nblocks = (int)nb;

    // Balance tile rows so the last tile is not mostly padding.
    const long long rows_per_block = (K + c.nblocks - 1) / c.nblocks;
    const long long nt = std::max(1LL, (rows_per_block + c.tileRows - 1) / c.tileRows);
    const long long tr_bal = (rows_per_block + nt - 1) / nt;
    c.tileRows = (int)std::max(8LL, std::min<long long>(tr_bal, c.tileRows));

    size_t bytes = 0;
    if (!c.lanesplit) {
        bytes = (size_t)c.tileRows * (size_t)nA * 16 + (size_t)c.tileRows * 8;
    } else {
        const int SH = c.tileRows + ((c.tileRows & 1) ? 0 : 1);
        bytes = (size_t)nA * (size_t)SH * 16 + (size_t)c.tileRows * 8;
    }
    if (bytes > smem_block) {
        // Shrink tile rows until it fits the default per-block shared limit.
        while (c.tileRows > 8) {
            c.tileRows = std::max(8, c.tileRows / 2);
            if (!c.lanesplit)
                bytes = (size_t)c.tileRows * (size_t)nA * 16 + (size_t)c.tileRows * 8;
            else {
                const int SH = c.tileRows + ((c.tileRows & 1) ? 0 : 1);
                bytes = (size_t)nA * (size_t)SH * 16 + (size_t)c.tileRows * 8;
            }
            if (bytes <= smem_block) break;
        }
    }
    if (bytes > smem_block) return c;
    c.shmem = bytes;
    c.valid = true;
    return c;
}

inline int reduce_threads_per_pair(int pairs)
{
    if (pairs <= 4) return 32;
    if (pairs <= 8) return 16;
    if (pairs <= 16) return 8;
    if (pairs <= 128) return 4;
    return 2;
}

template <typename InT>
inline bool dispatch_inT(const InT* A, const double* w, long long K, int npolar,
                         int nA, const Plan& p, double invW,
                         cuDoubleComplex* out, Cplx* partial)
{
    cudaError_t err = cudaSuccess;
    bool ok = false;
    auto rt = [&](auto na_tag) {
        constexpr int NA = decltype(na_tag)::value;
        fused_rowtile_kernel<InT, NA><<<p.nblocks, p.blockDim, p.shmem>>>(
            A, w, K, npolar, p.nblocks, p.tileRows, invW, nA, partial);
        err = cudaGetLastError();
        ok = (err == cudaSuccess);
    };
    if (!p.lanesplit) {
        if (nA == 2) rt(std::integral_constant<int, 2>{});
        else if (nA == 4) rt(std::integral_constant<int, 4>{});
        else if (nA == 8) rt(std::integral_constant<int, 8>{});
        else if (nA == 12) rt(std::integral_constant<int, 12>{});
        else if (nA == 19) rt(std::integral_constant<int, 19>{});
        else if (nA == 31) rt(std::integral_constant<int, 31>{});
        else rt(std::integral_constant<int, 0>{});
    } else {
        auto ls = [&](auto x_tag, auto l_tag) {
            constexpr int NA = decltype(x_tag)::value;
            constexpr int L = decltype(l_tag)::value;
            fused_lanesplit_kernel<InT, NA, L><<<p.nblocks, p.blockDim, p.shmem>>>(
                A, w, K, npolar, p.nblocks, p.tileRows, invW, nA, partial,
                p.diagOpt != 0);
            err = cudaGetLastError();
            ok = (err == cudaSuccess);
        };
        if (nA == 2) ls(std::integral_constant<int, 2>{}, std::integral_constant<int, 32>{});
        else if (nA == 4) ls(std::integral_constant<int, 4>{}, std::integral_constant<int, 32>{});
        else if (nA == 8) ls(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{});
        else if (nA == 12) ls(std::integral_constant<int, 12>{}, std::integral_constant<int, 8>{});
        else return false;
    }
    if (!ok) return false;
    const int T = reduce_threads_per_pair(p.pairs);
    const int total = p.pairs * T;
    const int block = 128;
    const int grid = (total + block - 1) / block;
    fast_gram_reduce_kernel<<<grid, block>>>(partial, p.nblocks, nA, p.pairs, T, out);
    err = cudaGetLastError();
    return err == cudaSuccess;
}

// Launch fused Gram for one GPU. A points to [K][nA] row-major amplitudes
// (float2 if input_float2, else double2/cuDoubleComplex); out must have nA²
// cuDoubleComplex and scratch must have at least pairs Cplx entries. Returns
// false when the shape/plan is unsupported so the caller can fall back to cuBLAS.
inline bool fast_gram_launch(int gpu, const void* A, bool input_float2,
                             const double* d_weights, long long K, int npolar,
                             int nA, double invW, void* out,
                             void* scratch, size_t scratch_elems)
{
    if (!fast_gram_supported(nA) || A == nullptr || out == nullptr ||
        scratch == nullptr || K <= 0 || npolar <= 0)
        return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const Plan p = make_plan(nA, K, scratch_elems, prop);
    if (!p.valid) return false;
    auto* out_c = reinterpret_cast<cuDoubleComplex*>(out);
    auto* partial = reinterpret_cast<Cplx*>(scratch);
    if (input_float2) {
        return dispatch_inT<float2>(reinterpret_cast<const float2*>(A),
                                    d_weights, K, npolar, nA, p, invW,
                                    out_c, partial);
    }
    return dispatch_inT<double2>(reinterpret_cast<const double2*>(A),
                                 d_weights, K, npolar, nA, p, invW,
                                 out_c, partial);
}

}  // namespace fastgram
}  // namespace ctpwa

#endif  // CTPWA_HAS_CUDA
