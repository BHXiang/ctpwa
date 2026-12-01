// include/io/IntensityEvaluator.h — 给定一批四动量，算逐事件强度（阶段 6）
//
// 这是 ToyMC 的核心原语，也是 `analysis::getIntensity` 的实现。与 analysis 的
// 唯一耦合是"怎么把四动量变成振幅表"——那件事由调用方以回调提供：
//
//   * `analysis` 传进来的是它自己的 `calculateAmplitudes`（含临时 AmpCalc、偏移设置）；
//   * 单测/独立 ToyMC 可以传一个假的振幅提供者，完全不构造 analysis。
//
// 于是"从模型+参数生成 ToyMC"与"analysis 的成员函数"解耦。
#pragma once

#include <Amplitude.cuh>   // LorentzVector
#include <ComplexType.h>

#include <Parameters.cuh>

#include <torch/extension.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ctpwa {

struct IntensityCtx {
    // 末态粒子顺序（= config 的 Data.order），用于把 [N, n_final, 4] 组装成
    // 每事件的 {粒子名 → 四动量}
    std::vector<std::string> data_order;

    const Parameters* params = nullptr;   // splitParams / extendVector
    int n_amplitudes = 0;
    int n_polar = 0;
    int primary_dev = 0;
    bool float_amps = false;
    int n_gpus = 1;

    // 把 per-GPU 的 {粒子名 → 四动量} 变成 per-GPU 振幅表。
    using Vp4Tables = std::vector<std::map<std::string, std::vector<LorentzVector>>>;
    std::function<std::vector<ctComplex*>(const Vp4Tables&, int n_gpu)> build_amplitudes;

    // 用 θ 重算振幅（有自由共振态参数时必需）；n_free_res == 0 可以不设。
    std::function<void(const double* d_theta)> recompute_amplitudes;
    int n_free_res = 0;
};

// momenta: [N, n_final, 4] float64 CPU（E, px, py, pz），顺序 = data_order
// params : [2*nFreeVector + nFreeTheta] float64，位于主设备
// 返回 [N] float64（CPU）
torch::Tensor evaluateIntensity(const IntensityCtx& ctx,
                                const torch::Tensor& momenta,
                                const torch::Tensor& params);

}  // namespace ctpwa
