// include/io/ToyMC.h — DIYMC 生成器（与 analysis 解耦）
//
// PhaseSpaceGenerator + RejectionSampler 已独立；这里把 analysis 里原本内联的
// generateMC / writeMC 编排也搬出来。模型侧只通过两个输入接入：
//   * ConfigParser（决定末态与相空间）；
//   * intensity 回调（对给定四动量返回逐事件强度）。
// 这样 ToyMC 不再依赖 analysis 类，analysis 只保留一层兼容包装。
#pragma once

#include <Config.cuh>
#include <torch/extension.h>

#include <cstdint>
#include <functional>
#include <string>

namespace ctpwa {

struct ToyMCContext {
    const ConfigParser* config = nullptr;
    int n_params = 0;
    bool initialized = false;
    std::function<torch::Tensor(const torch::Tensor&)> intensity;
};

pybind11::dict generateMC(const ToyMCContext& ctx, int64_t n,
    torch::Tensor params, uint64_t seed = 0, std::string mode = "unweighted",
    int64_t batch = 100000, pybind11::object max_weight = pybind11::none(),
    pybind11::object max_trials = pybind11::none());

void writeMC(const ConfigParser& config, torch::Tensor events,
    const std::string& filename, pybind11::object weights = pybind11::none());

}  // namespace ctpwa
