// tests/cpu_backend/test_result_writer.cpp — RootResultWriter 的独立写出/读回（阶段 5）
//
// 方案 §7.3 的验收："固定结果可独立写出并读回比较"。
// 这里**不构造 analysis、不碰 GPU**，只喂一个手工构造的 FitResult，验证：
//   * ROOT 对象名与类型（legends / saved_weight / interference_* / integrals / <obs>/hdata…）
//   * 写出的数值与输入逐项一致
#include <FitResult.h>
#include <RootResultWriter.h>

#include <TFile.h>
#include <TH1F.h>
#include <TMatrixD.h>
#include <TTree.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what)
{
    if (!ok) { std::printf("  ❌ %s\n", what.c_str()); ++failures; }
    else     { std::printf("  ✅ %s\n", what.c_str()); }
}

int main(int argc, char** argv)
{
    const std::string path = (argc > 1) ? argv[1] : "test_result_writer.root";
    std::printf("[test_result_writer] %s\n", path.c_str());

    // ---- 构造一个三条分波、两个事件的假结果 ----
    ctpwa::FitResult r;
    r.resize(2, 3);
    r.total = {10.0, 20.0};
    r.partials = {1.0, 2.0,   3.0, 4.0,   5.0, 6.0};   // [p][e]
    r.norm_factor = 0.5;
    r.data_integral = 100.0;
    r.phsp_integral = 40.0;
    r.legends = {"wave_A", "wave_B", "wave_C"};

    ctpwa::FitResult::FitPlot plot;
    plot.name = "m_KK";
    plot.nbins = 4;
    plot.lo = 0.0; plot.hi = 4.0;
    plot.data = {1.0, 2.0, 3.0, 4.0};
    plot.bkg  = {0.5, 1.0, 1.5, 2.0};
    plot.fit  = {2.0, 4.0, 6.0, 8.0};
    plot.partial_names = {"wave_A", "wave_B", "wave_C"};
    plot.partials = {{1.0, 1.0, 1.0, 1.0}, {2.0, 2.0, 2.0, 2.0}, {0.0, 0.0, 0.0, 0.0}};
    r.plots.push_back(plot);

    ctpwa::SavedWeightInputs sw;
    sw.mom_names = {"Kp"};
    sw.n_mom = 1;
    sw.mom_host = {{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}};

    // ---- 写出 ----
    {
        ctpwa::RootResultWriter w(path);
        w.writePlotTitles("m_KK", {"M(K+K-)", "Events"});
        w.writeLegends(r.legends);
        w.writeSavedWeight(r, sw);
        w.writePlotData(plot);
        w.writePlotBkg(plot);
        w.writePlotFit(plot);
        w.writeInterferenceMatrix("interference_rec", {1.0, 2.0, 3.0},
                                  {0.0, 0.5, 0.0, 0.0, 0.7, 0.0}, 3, 10.0);
        w.writeIntegrals({100.0, 10.0, 200.0, 20.0, 3});
    }

    // ---- 读回并逐项比较 ----
    TFile* f = TFile::Open(path.c_str(), "READ");
    check(f != nullptr && !f->IsZombie(), "文件可打开");

    auto* legends = dynamic_cast<TTree*>(f->Get("legends"));
    check(legends != nullptr, "legends 树存在");
    check(f->Get("saved_weight") != nullptr, "saved_weight 树存在");
    check(f->Get("interference_rec") != nullptr, "interference_rec 存在");
    check(f->Get("integrals") != nullptr, "integrals 树存在");

    auto* hd = dynamic_cast<TH1F*>(f->Get("m_KK/hdata"));
    auto* hb = dynamic_cast<TH1F*>(f->Get("m_KK/hbkg"));
    auto* hf = dynamic_cast<TH1F*>(f->Get("m_KK/hfit"));
    check(hd != nullptr && hb != nullptr && hf != nullptr, "m_KK 下 hdata/hbkg/hfit 都在");
    if (hd && hb && hf) {
        check(hd->GetNbinsX() == 4, "hdata bin 数 = 4");
        check(std::abs(hd->GetBinContent(2) - 2.0) < 1e-12, "hdata[1] = 2.0");
        check(std::abs(hb->GetBinContent(4) - 2.0) < 1e-12, "hbkg[3] = 2.0");
        check(std::abs(hf->GetBinContent(3) - 6.0) < 1e-12, "hfit[2] = 6.0");
    }
    auto* hw = dynamic_cast<TH1F*>(f->Get("m_KK/h_wave_B"));
    check(hw != nullptr && std::abs(hw->GetBinContent(1) - 2.0) < 1e-12,
          "分波形状 h_wave_B[0] = 2.0");

    auto* m = dynamic_cast<TMatrixD*>(f->Get("interference_rec"));
    check(m != nullptr, "interference_rec 是 TMatrixD");
    if (m) {
        check(std::abs((*m)[0][0] - 0.1) < 1e-12, "矩阵对角 = 1.0/10");
        check(std::abs((*m)[0][1] - 0.05) < 1e-12, "矩阵非对角 = 0.5/10（对称）");
        check(std::abs((*m)[1][0] - 0.05) < 1e-12, "矩阵另一侧也填了");
    }

    // integrals 的分支值
    auto* it = dynamic_cast<TTree*>(f->Get("integrals"));
    if (it) {
        double n_rec = 0, w_rec = 0, n_gen = 0, w_gen = 0;
        int np = 0;
        it->SetBranchAddress("N_rec", &n_rec);
        it->SetBranchAddress("W_rec", &w_rec);
        it->SetBranchAddress("N_gen", &n_gen);
        it->SetBranchAddress("W_gen", &w_gen);
        it->SetBranchAddress("npartials", &np);
        it->GetEntry(0);
        check(std::abs(n_rec - 100.0) < 1e-12 && std::abs(w_rec - 10.0) < 1e-12,
              "integrals N_rec/W_rec");
        check(std::abs(n_gen - 200.0) < 1e-12 && std::abs(w_gen - 20.0) < 1e-12,
              "integrals N_gen/W_gen");
        check(np == 3, "integrals npartials = 3");
    }

    f->Close();
    delete f;

    if (failures) { std::printf("[test_result_writer] %d 项失败\n", failures); return 1; }
    std::printf("[test_result_writer] all checks passed\n");
    return 0;
}
