// include/io/EventWriter.h — Phase 3 / P3.4：只依赖末态信息的 MC 事件写出
//
// 从 PhaseSpaceGenerator::write 抽取；不依赖分析/模型/数据文件：
//   * .dat：每事件 n_final 行，每行 "E px py pz"（17 位有效数字），末态顺序由
//     final_state_order 显式给出；DAT 不支持逐事件 weights（显式报错）；
//   * .root：经 rootio::write_mc_events 写 ROOT 树 "mc"（title "ctpwa DIYMC
//     phase-space sample"）：每个末态一个四动量分支（分支名 = final_state_order，
//     布局 (E, px, py, pz)），有 weights 时追加 "weight" 分支（weight/D）；
//     与旧 PhaseSpaceGenerator::write 输出格式一致；
//   * 模块级 writeMC/ToyMC.write 只依赖最终态信息与本 writer。
#pragma once

#include <torch/extension.h>

#include <string>
#include <vector>

namespace ctpwa {

// 写出事件。events: CPU/任意设备 float64 [n, n_final, 4]，列序 = final_state_order；
// weights: 空/未定义或 [n] float64；DAT + 非空 weights 显式抛错。
void writeEventFile(const std::vector<std::string>& final_state_order,
                    const torch::Tensor& events,
                    const std::string& filename,
                    const torch::Tensor& weights = torch::Tensor());

}  // namespace ctpwa
