// include/app/AnalysisContext.h — 分析对象核心状态的只读/可写视图
//
// 阶段 4 的收尾：`analysis` 仍持有全部状态，但新模块（ResultBuilder /
// MatrixIntegrator 等）不再各自写 10+ 个回调，而是接收一个统一的上下文。
// 上下文只保存指针，不拥有任何数据；生命周期仍由 analysis 保证。
//
// M2 / Phase 2B（P2B.4/P2B.5）兼容边界：
//   * analysis 不再把真实成员塞进 AnalysisContext；writeResult 用**局部副本**
//     （EventLayout 副本 + 非 owning AmplitudeStore 视图 + 局部权重/粒子副本 +
//     EventData 只读四动量视图）临时装配本上下文交给 ResultBuilder；
//     ResultBuilder 流式分支对 `event_layout->events_offsets/amp_offsets` 的改写
//     只落在局部副本上，EventData 保持不可变。
//   * `Vp4_all` 是只读视图（EventData::momenta()）；任何代码不得通过它改写数据。
//   * 本结构不成为第二真相：θ/A/Gram/EventData 的真实所有者仍是
//     AnalysisState / EventData；2C 清理时随兼容层一起删除。
#pragma once

#include <Amplitude.cuh>      // LorentzVector
#include <Config.cuh>         // ConfigParser / Particle

#include <map>
#include <string>
#include <vector>

class Parameters;
class DeviceManager;
class AmpCalc;

namespace ctpwa {

struct AmplitudeStore;
struct EventLayout;
struct FitState;

struct AnalysisContext {
    ConfigParser* config = nullptr;
    Parameters* params = nullptr;
    DeviceManager* device_mgr = nullptr;
    AmpCalc* amp_calc = nullptr;
    AmplitudeStore* amplitudes = nullptr;
    EventLayout* event_layout = nullptr;   // writeResult 传入局部副本（可改 offsets）
    FitState* fit_state = nullptr;
    int primary_dev = 0;

    std::vector<std::string>* legends = nullptr;
    std::vector<std::string>* resonance_names = nullptr;
    std::vector<double*>* data_weights = nullptr;
    std::vector<double*>* phsp_weights = nullptr;
    std::vector<double*>* bkg_weights = nullptr;
    double* data_total_weight = nullptr;
    double* bkg_integral = nullptr;
    std::vector<Particle>* particles = nullptr;
    // 只读四动量视图（EventData::momenta()）；ResultBuilder 只读取，不改写。
    const std::vector<std::map<std::string, std::vector<LorentzVector>>>* Vp4_all = nullptr;
};

}  // namespace ctpwa
