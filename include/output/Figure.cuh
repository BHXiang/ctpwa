#ifndef FIGURE_CUH
#define FIGURE_CUH

#include <Amplitude.cuh>   // LorentzVector（纯 host/device 结构体）
#include <Config.cuh>      // PlotConfig

#include <map>
#include <string>
#include <vector>

// 统一观测直方图 (type=="obs"): 1d → out1d[ci], 2d → out2d[ci]（与 obsConfigs 同序）
//   * 1d: out1d[ci] 长度为 bins[0]，内容 = 设备分箱后的 bin 累加值（double，尚未做
//         float 量化；由调用方 ResultBuilder 按旧 TH1F 语义逐卡量化后累加进 FitPlot）；
//   * 2d: out2d[ci] 长度为 bins[0]*bins[1]，布局 x 最快：out2d[ci][yb*x_bins + xb]
//         （与 fill2DValuesKernel 的 hist_bins[yb*x_bins+xb] 原样同序）；
//   * weights 可为空（按 1 处理）；motherIdx = 顶层母粒子 index（角度轴, -1 禁用）；
//   * nEvents == 0 时直接返回（输出向量保持为空/不变）；缺失粒子的配置打印 warning
//     并跳过，对应输出向量保持为空。
void CalculateObsHist(LorentzVector *device_momenta,
                      const std::map<std::string, int> &particleToIndex,
                      const std::vector<PlotConfig> &obsConfigs,
                      double *weights, std::vector<std::vector<double>> &out1d,
                      std::vector<std::vector<double>> &out2d,
                      int nEvents, int nParticles, int motherIdx);

#endif // FIGURE_CUH
