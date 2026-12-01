// include/output/RootResultWriter.h — ROOT 结果写入器（阶段 4.4）
//
// 目标（方案 §7.3）：`output/` 里不允许出现 `analysis`。做法是把"算"与"写"分开：
// `analysis` 把结果填进 `FitResult`，本类只吃 `FitResult const&` + 少量写所需输入
// （动量表、观测量配置），**不持有任何 analysis 状态**。
//
// 目前迁入：legends 树、saved_weight 树。后续按同样的方式逐段搬入
// （obs 直方图、干涉矩阵、integrals），每搬一段跑一次 write_result 相关用例。
#pragma once

#include <FitResult.h>

#include <Amplitude.cuh>   // LorentzVector（纯 host 结构体）

#include <string>
#include <vector>

class TFile;   // 前向声明：头文件不引入 ROOT

namespace ctpwa {

// saved_weight 树需要的动量表（按 phsp 事件展开）
struct SavedWeightInputs {
    std::vector<std::string> mom_names;
    // mom_host[i * n_mom + m]：第 i 个 phsp 事件、第 m 个末态粒子的四动量
    std::vector<LorentzVector> mom_host;
    int n_mom = 0;
};

class RootResultWriter {
public:
    // 打开（或新建）ROOT 文件；失败抛 std::runtime_error
    explicit RootResultWriter(const std::string& filename);
    ~RootResultWriter();

    RootResultWriter(const RootResultWriter&) = delete;
    RootResultWriter& operator=(const RootResultWriter&) = delete;

    TFile* file() const { return file_; }

    // 分波名清单（legends 树）
    void writeLegends(const std::vector<std::string>& legends);

    // 逐事件的 total/partial 权重（saved_weight 树）
    void writeSavedWeight(const FitResult& result, const SavedWeightInputs& in);

    // 显式关闭（幂等）：正常路径在析构里调用；需要"写完立刻落盘"时也可主动调
    void close();

private:
    TFile* file_ = nullptr;
};

}  // namespace ctpwa
