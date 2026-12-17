// include/config/CouplingMatrix.h — 耦合矩阵宿主侧数据结构与构造器（纯标准库）
//
// M1 底座修复：从 include/parameters/Parameters.cuh 拆出 SLKey /
// StepCouplingDef / AmpStepSLMap / CouplingMatrixResult / CouplingMatrixBuilder。
// 这些类型只依赖 C++ 标准库，不携带 torch/ComplexType/CUDA 依赖；因此
//   * ParameterPlan.cuh（静态模型参数计划）可直接 include 本头；
//   * Info.cu（纯 host 静态模型构建）可构造耦合矩阵而无需拉入 Parameters.cuh；
//   * Parameters.cuh 仍 include 本头，所有既有调用者可见性不变。
//
// 实现（CouplingMatrixBuilder::buildWithTrans / CouplingMatrixResult::print）
// 位于 src/config/CouplingMatrix.cu，同样是纯 host TU。
#ifndef CTPWA_COUPLING_MATRIX_H
#define CTPWA_COUPLING_MATRIX_H

#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

// ============================================================
// Coupling matrix data structures (must precede Parameters)
// ============================================================

struct SLKey { int S; int L; };

struct StepCouplingDef {
    std::string label;
    std::string key;
    std::vector<SLKey> sl_list;
    int first_free_idx = -1;
    int n_sl() const { return static_cast<int>(sl_list.size()); }
};

struct AmpStepSLMap {
    int amp_idx;
    std::string chain_key;
    std::vector<std::pair<int,int>> step_sl;
};

struct CouplingMatrixResult {
    int n_amps;
    int n_step_free;
    int n_chain_free;
    int n_free;
    std::vector<StepCouplingDef> steps;
    std::vector<std::string> chain_names;
    std::vector<AmpStepSLMap> amp_map;
    std::vector<int> amp_chain;
    std::vector<std::vector<int>> amp_step_params;
    std::vector<double> amp_chain_ratio;  // 1.0 or trans ratio for folded chains

    void print(std::ostream& os = std::cout) const;
};

// ============================================================
// CouplingMatrixBuilder: chain-level × step-level SL coupling params
// ============================================================

class CouplingMatrixBuilder {
public:
    int addStep(const std::string& key, const std::string& label,
                const std::vector<SLKey>& sl_list) {
        for (size_t si = 0; si < steps_.size(); ++si)
            if (steps_[si].key == key) return static_cast<int>(si);
        StepCouplingDef s;
        s.key = key; s.label = label; s.sl_list = sl_list;
        steps_.push_back(s);
        // Track per-chain step ordering for position-based trans folding
        auto pos = key.find("___");
        if (pos != std::string::npos)
            chain_step_order_[key.substr(0, pos)].push_back(
                static_cast<int>(steps_.size() - 1));
        return static_cast<int>(steps_.size() - 1);
    }

    void addAmplitude(int amp_idx, const std::string& chain_key,
                      const std::vector<std::pair<int,int>>& step_sl) {
        AmpStepSLMap m;
        m.amp_idx = amp_idx; m.chain_key = chain_key; m.step_sl = step_sl;
        amp_map_.push_back(m);
    }

    const std::vector<StepCouplingDef>& getSteps() const { return steps_; }

    CouplingMatrixResult build() const { return buildWithTrans({}, {}); }

    // trans 约束: trans_names[i] = {name0, name1, ...}（name0 为基准），
    // trans_ratios[i][j-1] = name_j 相对 name0 的实数比值（缺省 1.0）。
    // name_j 匹配到的每条链折叠进 name0 中"同一共振组合"的链；"同一组合"
    // 指除 name0/name_j 所指中间态之外，各层共振态逐一相同（实现注释详述）。
    // 支持 N 个名字（B/C/... 各自带比值折向 A），也支持跨约束链式折叠
    // （[A,B] + [B,C] → C 折到 A，比值相乘）。
    CouplingMatrixResult buildWithTrans(
        const std::vector<std::vector<std::string>>& trans_names,
        const std::vector<std::vector<double>>& trans_ratios) const;

private:
    std::vector<StepCouplingDef> steps_;
    std::map<std::string, std::vector<int>> chain_step_order_;
    std::vector<AmpStepSLMap> amp_map_;
};

#endif  // CTPWA_COUPLING_MATRIX_H
