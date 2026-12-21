// tests/cpu_backend/test_result_writer.cpp — RootResultWriter 的独立写出/读回（阶段 5）
//
// 方案 §7.3 的验收："固定结果可独立写出并读回比较"。
// 这里**不构造 analysis、不碰 GPU**，只喂一个手工构造的 host FitResult，验证：
//   * ROOT 对象名与类型（legends / saved_weight / interference_* / *_err / integrals / <obs>）
//   * writeDerivedResults 消费 FitResult 内的矩阵/误差矩阵/integrals，数值逐项一致
//   * writeInterfWeights 消费 FitResult.interf_weights（逐事件干涉权重树）
//   * FitResult 的参数/元信息字段（host-only 载体）可承载完整结果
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

static bool near(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) < tol;
}

int main(int argc, char** argv)
{
    const std::string path = (argc > 1) ? argv[1] : "test_result_writer.root";
    const std::string interf_path = path + ".interf.root";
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

    // 参数与元信息（完整统一参数向量 [Re, Im, θ] + names）
    r.parameters.values = {0.5, 0.25, 1.0195, 0.0045, 1.66, 0.125, 0.0, 0.0};
    r.parameters.names = {"c0", "c1", "theta0", "theta1", "theta2", "theta3"};
    r.parameters.n_vector = 2;
    r.parameters.n_theta = 4;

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

    // 干涉矩阵（原始积分；writer 按 W 归一化）
    r.have_rec = true;
    r.interference_rec.n_partials = 3;
    r.interference_rec.diag = {1.0, 2.0, 3.0};
    r.interference_rec.off = {0.0, 0.5, 0.0,  0.0, 0.0, 0.7,  0.0, 0.0, 0.0};
    r.interference_rec.N = 100.0;
    r.interference_rec.W = 10.0;

    r.have_truth = true;
    r.interference_gen.n_partials = 3;
    r.interference_gen.diag = {4.0, 5.0, 6.0};
    r.interference_gen.off = {0.0, 0.3, 0.0,  0.0, 0.0, 0.4,  0.0, 0.0, 0.0};
    r.interference_gen.N = 200.0;
    r.interference_gen.W = 20.0;

    // 误差矩阵（行主序 n×n；两个块都应写出）
    ctpwa::FitResult::FitMatrixBlock rec_err;
    rec_err.name = "interference_rec_err";
    rec_err.n = 3;
    rec_err.values = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    r.error_matrices.push_back(rec_err);
    ctpwa::FitResult::FitMatrixBlock gen_err;
    gen_err.name = "interference_gen_err";
    gen_err.n = 3;
    gen_err.values = {9, 8, 7, 6, 5, 4, 3, 2, 1};
    r.error_matrices.push_back(gen_err);

    // integrals 树
    r.integrals.N_rec = 100.0;
    r.integrals.W_rec = 10.0;
    r.integrals.N_gen = 200.0;
    r.integrals.W_gen = 20.0;
    r.integrals.n_partials = 3;
    r.integrals.present = true;

    // writeInterfResult 的逐事件干涉权重（pair-major：weights[q*n_phsp + e]）
    r.interf_weights.partial_names = {"wave_A", "wave_B", "wave_C"};
    r.interf_weights.pair_names = {"interf_0_1", "interf_1_2"};
    r.interf_weights.weights = {0.1, 0.2,  0.3, 0.4};

    ctpwa::SavedWeightInputs sw;
    sw.mom_names = {"Kp"};
    sw.n_mom = 1;
    sw.mom_host = {{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}};

    // ---- 写出：writeResult 路径（legends / saved_weight / plots / 派生结果）----
    {
        ctpwa::RootResultWriter w(path);
        w.writePlotTitles("m_KK", {"M(K+K-)", "Events"});
        w.writeLegends(r.legends);
        w.writeSavedWeight(r, sw);
        w.writePlotData(plot);
        w.writePlotBkg(plot);
        w.writePlotFit(plot);
        w.writeDerivedResults(r);
    }

    // ---- 写出：writeInterfResult 路径（saved_weight + 干涉对）----
    {
        ctpwa::RootResultWriter w(interf_path);
        w.writeInterfWeights(r, sw);
    }

    // ---- 读回并逐项比较（writeDerivedResults）----
    TFile* f = TFile::Open(path.c_str(), "READ");
    check(f != nullptr && !f->IsZombie(), "文件可打开");

    auto* legends = dynamic_cast<TTree*>(f->Get("legends"));
    check(legends != nullptr, "legends 树存在");
    check(f->Get("saved_weight") != nullptr, "saved_weight 树存在");
    check(f->Get("interference_rec") != nullptr, "interference_rec 存在");
    check(f->Get("interference_gen") != nullptr, "interference_gen 存在");
    check(f->Get("interference_rec_err") != nullptr, "interference_rec_err 存在");
    check(f->Get("interference_gen_err") != nullptr, "interference_gen_err 存在");
    check(f->Get("integrals") != nullptr, "integrals 树存在");

    auto* hd = dynamic_cast<TH1F*>(f->Get("m_KK/hdata"));
    auto* hb = dynamic_cast<TH1F*>(f->Get("m_KK/hbkg"));
    auto* hf = dynamic_cast<TH1F*>(f->Get("m_KK/hfit"));
    check(hd != nullptr && hb != nullptr && hf != nullptr, "m_KK 下 hdata/hbkg/hfit 都在");
    if (hd && hb && hf) {
        check(hd->GetNbinsX() == 4, "hdata bin 数 = 4");
        check(near(hd->GetBinContent(2), 2.0), "hdata[1] = 2.0");
        check(near(hb->GetBinContent(4), 2.0), "hbkg[3] = 2.0");
        check(near(hf->GetBinContent(3), 6.0), "hfit[2] = 6.0");
    }
    auto* hw = dynamic_cast<TH1F*>(f->Get("m_KK/h_wave_B"));
    check(hw != nullptr && near(hw->GetBinContent(1), 2.0),
          "分波形状 h_wave_B[0] = 2.0");

    auto* m = dynamic_cast<TMatrixD*>(f->Get("interference_rec"));
    check(m != nullptr, "interference_rec 是 TMatrixD");
    if (m) {
        check(near((*m)[0][0], 0.1), "矩阵对角 = 1.0/10");
        check(near((*m)[0][1], 0.05), "矩阵非对角 = 0.5/10（对称）");
        check(near((*m)[1][0], 0.05), "矩阵另一侧也填了");
    }
    auto* mg = dynamic_cast<TMatrixD*>(f->Get("interference_gen"));
    check(mg != nullptr, "interference_gen 是 TMatrixD");
    if (mg) {
        check(near((*mg)[0][0], 4.0 / 20.0), "gen 矩阵对角 = 4.0/20");
        check(near((*mg)[0][1], 0.3 / 20.0), "gen 矩阵非对角 = 0.3/20");
    }
    auto* er = dynamic_cast<TMatrixD*>(f->Get("interference_rec_err"));
    check(er != nullptr, "interference_rec_err 是 TMatrixD");
    if (er) {
        check(near((*er)[0][0], 1.0) && near((*er)[1][2], 6.0) && near((*er)[2][2], 9.0),
              "rec 误差矩阵按行主序写出");
    }
    auto* eg = dynamic_cast<TMatrixD*>(f->Get("interference_gen_err"));
    check(eg != nullptr, "interference_gen_err 是 TMatrixD");
    if (eg) {
        check(near((*eg)[0][0], 9.0) && near((*eg)[1][2], 4.0) && near((*eg)[2][2], 1.0),
              "gen 误差矩阵按行主序写出");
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
        check(near(n_rec, 100.0) && near(w_rec, 10.0), "integrals N_rec/W_rec");
        check(near(n_gen, 200.0) && near(w_gen, 20.0), "integrals N_gen/W_gen");
        check(np == 3, "integrals npartials = 3");
    }

    f->Close();
    delete f;

    // ---- 读回并逐项比较（writeInterfWeights 使用 FitResult.interf_weights）----
    TFile* fi = TFile::Open(interf_path.c_str(), "READ");
    check(fi != nullptr && !fi->IsZombie(), "interf 文件可打开");
    if (fi) {
        auto* tree = dynamic_cast<TTree*>(fi->Get("saved_weight"));
        check(tree != nullptr, "interf saved_weight 树存在");
        if (tree) {
            double tw = 0.0;
            double wA = 0.0, wB = 0.0, wC = 0.0, i01 = 0.0, i12 = 0.0;
            double px = 0.0, py = 0.0, pz = 0.0, en = 0.0;
            tree->SetBranchAddress("totalweight", &tw);
            tree->SetBranchAddress("weight_wave_A", &wA);
            tree->SetBranchAddress("weight_wave_B", &wB);
            tree->SetBranchAddress("weight_wave_C", &wC);
            tree->SetBranchAddress("interf_0_1", &i01);
            tree->SetBranchAddress("interf_1_2", &i12);
            tree->SetBranchAddress("Kp_px", &px);
            tree->SetBranchAddress("Kp_py", &py);
            tree->SetBranchAddress("Kp_pz", &pz);
            tree->SetBranchAddress("Kp_E", &en);
            check(tree->GetEntries() == 2, "interf saved_weight 有 2 个事件");
            tree->GetEntry(0);
            check(near(tw, 5.0), "interf totalweight[0] = 10*0.5");
            check(near(wA, 0.5) && near(wB, 1.5) && near(wC, 2.5),
                  "interf per-partial weights[0] 带 normFactor");
            check(near(i01, 0.05) && near(i12, 0.15),
                  "interf 对权重[0] = interf_weights * normFactor");
            // LorentzVector 顺序为 (E, Px, Py, Pz)：{1,2,3,4} → E=1,Px=2,Py=3,Pz=4
            check(near(px, 2.0) && near(py, 3.0) && near(pz, 4.0) && near(en, 1.0),
                  "interf 动量分支[0]");
            tree->GetEntry(1);
            check(near(tw, 10.0), "interf totalweight[1] = 20*0.5");
            check(near(wA, 1.0) && near(wB, 2.0) && near(wC, 3.0),
                  "interf per-partial weights[1] 带 normFactor");
            check(near(i01, 0.1) && near(i12, 0.2),
                  "interf 对权重[1] = interf_weights * normFactor");
        }
        fi->Close();
        delete fi;
    }

    if (failures) { std::printf("[test_result_writer] %d 项失败\n", failures); return 1; }
    std::printf("[test_result_writer] all checks passed\n");
    return 0;
}
