// include/app/AnalysisContext.h — 分析对象核心状态的只读/可写视图
//
// 阶段 4 的收尾：`analysis` 仍持有全部状态，但新模块（ResultBuilder /
// MatrixIntegrator 等）不再各自写 10+ 个回调，而是接收一个统一的上下文。
// 上下文只保存指针，不拥有任何数据；生命周期仍由 analysis 保证。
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
    EventLayout* event_layout = nullptr;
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
    std::vector<std::map<std::string, std::vector<LorentzVector>>>* Vp4_all = nullptr;
};

}  // namespace ctpwa
