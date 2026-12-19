// src/io/EventWriter.cu — 见 include/io/EventWriter.h
//
// 从 PhaseSpaceGenerator::write 原样抽取：.dat（每事件 n_final 行 E px py pz，17 位
// 有效数字）与 .root（TTree "mc"：每个末态一个 TLorentzVector 分支 + 可选 weight/D）。
// 只依赖 final_state_order 与事件张量，不依赖 analysis/模型/数据文件。
#include <EventWriter.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

#include <TFile.h>
#include <TLorentzVector.h>
#include <TTree.h>

namespace {

std::string lower_ext(const std::string& s)
{
    std::string t = s;
    std::transform(t.begin(), t.end(), t.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return t;
}

}  // namespace

namespace ctpwa {

void writeEventFile(const std::vector<std::string>& final_state_order,
    const torch::Tensor& events, const std::string& filename,
    const torch::Tensor& weights)
{
    TORCH_CHECK(!final_state_order.empty(),
        "writeEventFile: final_state_order must not be empty");
    {
        std::vector<std::string> seen;
        for (const auto& name : final_state_order) {
            TORCH_CHECK(!name.empty(),
                "writeEventFile: empty final-state name in final_state_order");
            TORCH_CHECK(std::find(seen.begin(), seen.end(), name) == seen.end(),
                "writeEventFile: duplicate final-state name in final_state_order: ",
                name);
            seen.push_back(name);
        }
    }

    const int nf = static_cast<int>(final_state_order.size());

    TORCH_CHECK(events.defined(), "writeEventFile: events is undefined");
    torch::Tensor ev = events.detach().to(torch::kCPU).contiguous();
    TORCH_CHECK(ev.scalar_type() == torch::kFloat64,
        "writeEventFile: events must be float64");
    TORCH_CHECK(ev.dim() == 3 && ev.size(1) == nf && ev.size(2) == 4,
        "writeEventFile: events must have shape [n, ", nf,
        ", 4] (E, px, py, pz)");

    torch::Tensor w;
    bool has_w = false;
    if (weights.defined() && weights.numel() > 0) {
        w = weights.detach().to(torch::kCPU).contiguous();
        TORCH_CHECK(w.scalar_type() == torch::kFloat64 && w.dim() == 1 &&
                w.numel() == ev.size(0),
            "writeEventFile: weights must be float64 [n]");
        has_w = true;
    }

    auto acc = ev.accessor<double, 3>();
    const int64_t n = ev.size(0);

    const std::string lower = lower_ext(filename);
    const bool is_root =
        lower.size() >= 5 && lower.substr(lower.size() - 5) == ".root";

    if (!is_root) {
        TORCH_CHECK(!has_w,
            "writeEventFile: DAT output does not support "
            "per-event weights; use a .root filename or drop weights");
        std::ofstream out(filename);
        if (!out)
            throw std::runtime_error(
                "writeEventFile: cannot open " + filename);
        out << std::setprecision(17);
        for (int64_t i = 0; i < n; ++i)
            for (int a = 0; a < nf; ++a)
                out << acc[i][a][0] << ' ' << acc[i][a][1] << ' '
                    << acc[i][a][2] << ' ' << acc[i][a][3] << '\n';
        out.close();
        return;
    }

    TFile file(filename.c_str(), "RECREATE");
    if (file.IsZombie())
        throw std::runtime_error(
            "writeEventFile: cannot create ROOT file " + filename);

    TTree tree("mc", "ctpwa DIYMC phase-space sample");
    std::vector<TLorentzVector> lv(nf);
    std::vector<TLorentzVector*> lvp(nf);
    for (int a = 0; a < nf; ++a) {
        lvp[a] = &lv[a];
        tree.Branch(final_state_order[a].c_str(), "TLorentzVector", &lvp[a]);
    }

    double weight = 1.0;
    if (has_w) tree.Branch("weight", &weight, "weight/D");

    if (has_w) {
        auto wacc = w.accessor<double, 1>();
        for (int64_t i = 0; i < n; ++i) {
            for (int a = 0; a < nf; ++a)
                lv[a].SetPxPyPzE(acc[i][a][1], acc[i][a][2], acc[i][a][3],
                    acc[i][a][0]);
            weight = wacc[i];
            tree.Fill();
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            for (int a = 0; a < nf; ++a)
                lv[a].SetPxPyPzE(acc[i][a][1], acc[i][a][2], acc[i][a][3],
                    acc[i][a][0]);
            tree.Fill();
        }
    }

    tree.Write();
    file.Close();
}

}  // namespace ctpwa
