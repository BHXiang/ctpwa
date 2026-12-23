#include <Figure.cuh>
#include "Backend.h"     // CTPWA_KERNEL / CTPWA_LAUNCH(_SERIAL) / 双后端
#include <cuda_runtime.h>  // CPU 后端由 include/cpu_shims 接手
#include <cublas_v2.h>

#include <iostream>

// CUDA核函数：填充直方图（有权重）
CTPWA_KERNEL void fillHistogramKernel(const double *values, const double *weights,
                                    int n_events, double *hist_bins, int n_bins,
                                    double min_bin, double max_bin,
                                    double bin_width)
{
    const int event_idx = CTPWA_TID();

    if (event_idx < n_events) {
        double value = values[event_idx];
        double weight = 1.0;
        if (weights != nullptr)
            weight = weights[event_idx];

        if (value >= min_bin && value < max_bin) {
            int bin_idx = static_cast<int>((value - min_bin) / bin_width);
            if (bin_idx < 0)
                bin_idx = 0;
            if (bin_idx >= n_bins)
                bin_idx = n_bins - 1;

            // 使用原子操作确保线程安全
            atomicAdd(&hist_bins[bin_idx], weight);
        }
    }
}

// ============================================================================
// 统一观测 (expr 形式): 一个通用 kernel 按函数枚举逐事件求值
//   M/M2: args 求和后 M()/M2()   P/E/Perp/Pt: 单粒子标量
//   Theta/Phi/CosTheta: boost 系内的球坐标/极角（boost 子系缺省 = 帧不变）
//   Angle/CosAngle: 与顶层母粒子动量的夹角(余弦) —— 等价旧 cosbeta 公式
// ============================================================================
CTPWA_KERNEL void ObservableKernel(
    const LorentzVector* __restrict__ momenta, int n_particles,
    const int* __restrict__ d_idx, int nargs, int nboost, int naxis, int func,
    int mother_idx, int n_events, double* __restrict__ out)
{
    const int ev = CTPWA_TID();
    if (ev >= n_events) return;
    const LorentzVector* p = momenta + (size_t)ev * n_particles;

    LorentzVector a;
    for (int i = 0; i < nargs; ++i)
        a = a + p[d_idx[i]];

    bool do_boost = (nboost > 0);
    LorentzVector boost_sys;
    if (do_boost)
        for (int i = 0; i < nboost; ++i)
            boost_sys = boost_sys + p[d_idx[nargs + i]];
    if (do_boost)
        a.BoostToRest(boost_sys);

    double val = 0.0;
    switch (func) {
        case OBS_M:    val = a.M(); break;
        case OBS_M2:   val = a.M2(); break;
        case OBS_P:    val = a.P(); break;
        case OBS_E:    val = a.E; break;
        case OBS_PERP:
        case OBS_PT:   val = a.Perp(); break;
        case OBS_THETA:    val = a.Theta(); break;
        case OBS_PHI:      val = a.Phi(); break;
        case OBS_COSTHETA: val = a.CosTheta(); break;
        case OBS_ANGLE:
        case OBS_COSANGLE: {
            // 轴: 显式 axis 组 > 顶层母粒子; 无则退化为帧系固定轴球坐标
            LorentzVector axis_v;
            bool have_axis = (naxis > 0) || (mother_idx >= 0);
            if (naxis > 0)
                for (int i = 0; i < naxis; ++i)
                    axis_v = axis_v + p[d_idx[nargs + nboost + i]];
            else if (mother_idx >= 0)
                axis_v = p[mother_idx];
            if (have_axis) {
                if (do_boost) axis_v.BoostToRest(boost_sys);
                val = (func == OBS_ANGLE) ? a.Angle(axis_v) : a.CosAngle(axis_v);
            } else {
                val = (func == OBS_ANGLE) ? a.Theta() : a.CosTheta();
            }
            break;
        }
        default: val = a.M(); break;
    }
    out[ev] = val;
}

// 通用 2d 分箱（value 数组版）
CTPWA_KERNEL void fill2DValuesKernel(
    const double* __restrict__ vx, const double* __restrict__ vy,
    const double* __restrict__ weights, int n_events,
    double* __restrict__ hist_bins, int x_bins, int y_bins,
    double x_min, double x_max, double y_min, double y_max,
    double x_bin_width, double y_bin_width)
{
    const int ev = CTPWA_TID();
    if (ev >= n_events) return;
    double weight = (weights != nullptr) ? weights[ev] : 1.0;
    double x = vx[ev], y = vy[ev];
    if (x < x_min || x >= x_max || y < y_min || y >= y_max) return;
    int xb = (int)((x - x_min) / x_bin_width);
    int yb = (int)((y - y_min) / y_bin_width);
    if (xb < 0) xb = 0; if (xb >= x_bins) xb = x_bins - 1;
    if (yb < 0) yb = 0; if (yb >= y_bins) yb = y_bins - 1;
    atomicAdd(&hist_bins[yb * x_bins + xb], weight);
}

void CalculateObsHist(LorentzVector* device_momenta,
                      const std::map<std::string, int>& particleToIndex,
                      const std::vector<PlotConfig>& obsConfigs,
                      double* weights, std::vector<std::vector<double>>& out1d,
                      std::vector<std::vector<double>>& out2d,
                      int nEvents, int nParticles, int motherIdx)
{
    if (nEvents == 0) return;
    int blockSize = 256;
    int gridSize = (nEvents + blockSize - 1) / blockSize;

    // 输出与 obsConfigs 同序；调用方通常已按配置数预分配，这里兜底补齐。
    if (out1d.size() < obsConfigs.size()) out1d.resize(obsConfigs.size());
    if (out2d.size() < obsConfigs.size()) out2d.resize(obsConfigs.size());

    for (size_t ci = 0; ci < obsConfigs.size(); ++ci) {
        const auto& cfg = obsConfigs[ci];
        const bool is2d = (cfg.obs.size() == 2);
        // 旧实现每卡先 Reset 直方图：这里用清空对应输出向量达到相同语义；
        // 配置/粒子校验失败时该向量保持为空（由调用方跳过累加）。
        if (is2d) out2d[ci].clear(); else out1d[ci].clear();

        bool ok = true;
        int idx_flat[2][64];
        int dims[2] = {0, 0};
        for (int d = 0; d < (int)cfg.obs.size(); ++d) {
            int n = 0;
            for (const auto& nm : cfg.obs[d].args) {
                auto it = particleToIndex.find(nm);
                if (it == particleToIndex.end()) {
                    std::cerr << "Warning: 观测粒子 '" << nm << "' 未找到, 跳过 " << ci << std::endl;
                    ok = false; break;
                }
                idx_flat[d][n++] = it->second;
            }
            if (!ok) break;
            for (const auto& nm : cfg.obs[d].boost) {
                auto it = particleToIndex.find(nm);
                if (it == particleToIndex.end()) {
                    std::cerr << "Warning: boost 粒子 '" << nm << "' 未找到, 跳过 " << ci << std::endl;
                    ok = false; break;
                }
                idx_flat[d][n++] = it->second;
            }
            if (!ok) break;
            for (const auto& nm : cfg.obs[d].axis) {
                auto it = particleToIndex.find(nm);
                if (it == particleToIndex.end()) {
                    std::cerr << "Warning: axis 粒子 '" << nm << "' 未找到, 跳过 " << ci << std::endl;
                    ok = false; break;
                }
                idx_flat[d][n++] = it->second;
            }
            if (!ok) break;
            dims[d] = n;
        }
        if (!ok) continue;

        double* vals[2] = {nullptr, nullptr};
        int* d_idx[2] = {nullptr, nullptr};
        for (int d = 0; d < (int)cfg.obs.size(); ++d) {
            cudaMalloc(&vals[d], nEvents * sizeof(double));
            cudaMalloc(&d_idx[d], dims[d] * sizeof(int));
            cudaMemcpy(d_idx[d], idx_flat[d], dims[d] * sizeof(int),
                       cudaMemcpyHostToDevice);
            int nargs = (int)cfg.obs[d].args.size();
            int nboost = (int)cfg.obs[d].boost.size();
            int naxis = (int)cfg.obs[d].axis.size();
            CTPWA_LAUNCH(ObservableKernel, gridSize, blockSize, 0, 
                device_momenta, nParticles, d_idx[d], nargs, nboost, naxis,
                cfg.obs[d].func, motherIdx, nEvents, vals[d]);
        }
        cudaDeviceSynchronize();

        // 直接把设备分箱结果拷成 host bin 数组（x 最快/1D 顺序与 kernel 完全一致）：
        // 不再经过中间 TH1F/TH2F，float 量化与累加顺序由调用方 ResultBuilder 保留。
        if (!is2d) {
            double x_min = cfg.ranges[0][0], x_max = cfg.ranges[0][1];
            int x_bins = cfg.bins[0];
            double* d_hist;
            cudaMalloc(&d_hist, x_bins * sizeof(double));
            cudaMemset(d_hist, 0, x_bins * sizeof(double));
            CTPWA_LAUNCH(fillHistogramKernel, gridSize, blockSize, 0, vals[0], weights,
                nEvents, d_hist, x_bins, x_min, x_max,
                (x_max - x_min) / x_bins);
            cudaDeviceSynchronize();
            std::vector<double> hb(x_bins, 0.0);
            cudaMemcpy(hb.data(), d_hist, x_bins * sizeof(double),
                       cudaMemcpyDeviceToHost);
            out1d[ci].resize((size_t)x_bins);
            for (int b = 0; b < x_bins; ++b)
                out1d[ci][(size_t)b] = hb[(size_t)b];
            cudaFree(d_hist);
        } else {
            double x_min = cfg.ranges[0][0], x_max = cfg.ranges[0][1];
            double y_min = cfg.ranges[1][0], y_max = cfg.ranges[1][1];
            int x_bins = cfg.bins[0], y_bins = cfg.bins[1];
            double* d_hist;
            cudaMalloc(&d_hist, (size_t)x_bins * y_bins * sizeof(double));
            cudaMemset(d_hist, 0, (size_t)x_bins * y_bins * sizeof(double));
            CTPWA_LAUNCH(fill2DValuesKernel, gridSize, blockSize, 0, 
                vals[0], vals[1], weights, nEvents, d_hist,
                x_bins, y_bins, x_min, x_max, y_min, y_max,
                (x_max - x_min) / x_bins, (y_max - y_min) / y_bins);
            cudaDeviceSynchronize();
            std::vector<double> hb((size_t)x_bins * y_bins, 0.0);
            cudaMemcpy(hb.data(), d_hist, (size_t)x_bins * y_bins * sizeof(double),
                       cudaMemcpyDeviceToHost);
            // 输出保持 kernel 的 x 最快布局：[yb*x_bins + xb]（FitPlot 是 y 最快，
            // 由 ResultBuilder 负责映射到 bx*nb_y+by）。
            out2d[ci].resize((size_t)x_bins * (size_t)y_bins);
            for (int yb = 0; yb < y_bins; ++yb)
                for (int xb = 0; xb < x_bins; ++xb)
                    out2d[ci][(size_t)yb * (size_t)x_bins + (size_t)xb] =
                        hb[(size_t)yb * (size_t)x_bins + (size_t)xb];
            cudaFree(d_hist);
        }
        for (int d = 0; d < (int)cfg.obs.size(); ++d) {
            if (vals[d]) cudaFree(vals[d]);
            if (d_idx[d]) cudaFree(d_idx[d]);
        }
    }
}
