// include/app/ResultBuilder.h — 结果构建（逐事件强度/分波、归一化、观测直方图）
//
// 从 writeResult 的 600 行编排中抽出：输入是 analysis 的上下文和两个回调
// （分块缓冲、流式 phsp 的振幅重建），输出是 FitResult。ROOT 文件写出仍在
// writeResult / RootResultWriter，结果构建不直接碰 ROOT 文件。
#pragma once

#include <AnalysisContext.h>
#include <FitResult.h>
#include <MultiGpuStorage.h>
#include <OutputWorkspace.h>

#include <torch/extension.h>

#include <functional>
#include <map>
#include <string>
#include <vector>

namespace ctpwa {

struct ResultBuilderOps {
    using Vp4All = std::vector<std::map<std::string, std::vector<LorentzVector>>>;
    std::function<OutputWorkspace&(int)> output_workspace;
    std::function<MultiGpuStorage<ctComplex>(const Vp4All&)> calculate_amplitudes;
};

FitResult buildFitResult(const AnalysisContext& ctx,
                         const ResultBuilderOps& ops,
                         const torch::Tensor& extended_vector,
                         const std::vector<int>& wave_mask,
                         bool has_waves);

}  // namespace ctpwa
