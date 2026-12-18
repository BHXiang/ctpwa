// src/output/RootResultWriter.cu — 见 include/output/RootResultWriter.h
#include <RootResultWriter.h>

#include <TFile.h>
#include <TDirectory.h>
#include <TH1F.h>
#include <TH2F.h>
#include <TMatrixD.h>
#include <TObjString.h>
#include <TTree.h>
#include <TTree.h>

#include <stdexcept>

namespace ctpwa {

RootResultWriter::RootResultWriter(const std::string& filename)
{
    file_ = new TFile(filename.c_str(), "RECREATE");
    if (file_ == nullptr || file_->IsZombie()) {
        delete file_;
        file_ = nullptr;
        throw std::runtime_error("RootResultWriter: 无法创建 ROOT 文件 " + filename);
    }
}

RootResultWriter::~RootResultWriter() { close(); }

void RootResultWriter::close()
{
    // 幂等：正常写出与异常路径都会调到这里
    if (file_ != nullptr) {
        file_->Close();
        delete file_;
        file_ = nullptr;
    }
}

void RootResultWriter::writeLegends(const std::vector<std::string>& legends)
{
    // Branch 需要一个稳定地址：TTree::Branch(name, &vector) 会保存指针，
    // 所以载体必须活得比 Fill/Write 久 —— 参数是 const 引用，调用方保证。
    std::vector<std::string>* branch_src =
        const_cast<std::vector<std::string>*>(&legends);
    TTree* legend = new TTree("legends", "Amplitude Legends");
    legend->Branch("legend", branch_src);
    legend->Fill();
    legend->Write();
    delete legend;
}

void RootResultWriter::writeSavedWeight(const FitResult& result, const SavedWeightInputs& in)
{
    const long n_ev = result.n_phsp;
    const int n_partials = result.n_partials;
    const int n_mom = in.n_mom;

    TTree* phspTree = new TTree("saved_weight", "fitting result weights");
    double total_weight = 0.0;
    phspTree->Branch("totalweight", &total_weight);

    // ⚠ 分量名与 kernel 输出的 p-major 布局一致：weight_<p>
    std::vector<double> partial_weights(static_cast<size_t>(n_partials), 0.0);
    std::vector<std::string> branch_names;
    branch_names.reserve(static_cast<size_t>(n_partials));
    for (int p = 0; p < n_partials; ++p) {
        const std::string branch_name = "weight_" + std::to_string(p);
        branch_names.push_back(branch_name);
        phspTree->Branch(branch_name.c_str(), &partial_weights[static_cast<size_t>(p)]);
    }
    std::vector<double> mom_vals(static_cast<size_t>(std::max(1, n_mom)) * 4, 0.0);
    for (int m = 0; m < n_mom; ++m) {
        const std::string& nm = in.mom_names[static_cast<size_t>(m)];
        phspTree->Branch((nm + "_px").c_str(), &mom_vals[m * 4 + 0]);
        phspTree->Branch((nm + "_py").c_str(), &mom_vals[m * 4 + 1]);
        phspTree->Branch((nm + "_pz").c_str(), &mom_vals[m * 4 + 2]);
        phspTree->Branch((nm + "_E").c_str(),  &mom_vals[m * 4 + 3]);
    }

    // 填充：kernel 缓冲是 [分量][事件]（p-major），读取必须同布局
    for (long i = 0; i < n_ev; ++i) {
        if (result.phsp_integral > 0.0) {
            total_weight = result.total[static_cast<size_t>(i)]
                         / result.phsp_integral * result.data_integral;
        }
        for (int j = 0; j < n_partials; ++j) {
            partial_weights[static_cast<size_t>(j)] =
                result.partials[static_cast<size_t>(j) * static_cast<size_t>(n_ev)
                                + static_cast<size_t>(i)] * result.norm_factor;
        }
        for (int m = 0; m < n_mom; ++m) {
            const LorentzVector& mv =
                in.mom_host[static_cast<size_t>(i) * static_cast<size_t>(n_mom)
                            + static_cast<size_t>(m)];
            mom_vals[m * 4 + 0] = mv.Px;
            mom_vals[m * 4 + 1] = mv.Py;
            mom_vals[m * 4 + 2] = mv.Pz;
            mom_vals[m * 4 + 3] = mv.E;
        }
        phspTree->Fill();
    }

    phspTree->Write();
    delete phspTree;
}

namespace {

// 建 1D/2D 直方图并按 bin 内容填充。contents 顺序与 FitPlot 一致：
//   1D: [bin]
//   2D: [bin_x][bin_y]（y 变化最快）
TH1* makePlotHist(const std::string& name, const ctpwa::FitResult::FitPlot& p,
                 const std::vector<double>& contents, double scale)
{
    if (p.is2d) {
        TH2F* h = new TH2F(name.c_str(), "", p.nbins, p.lo, p.hi,
                           p.nbins_y, p.lo_y, p.hi_y);
        for (int bx = 0; bx < p.nbins; ++bx)
            for (int by = 0; by < p.nbins_y; ++by) {
                const std::size_t k = (std::size_t)bx * (std::size_t)p.nbins_y + (std::size_t)by;
                const double v = (k < contents.size()) ? contents[k] : 0.0;
                h->SetBinContent(bx + 1, by + 1, v * scale);
            }
        return h;
    }
    TH1F* h = new TH1F(name.c_str(), "", p.nbins, p.lo, p.hi);
    for (int b = 0; b < p.nbins; ++b) {
        const double v = ((std::size_t)b < contents.size()) ? contents[(std::size_t)b] : 0.0;
        h->SetBinContent(b + 1, v * scale);
    }
    return h;
}

TDirectory* ensureDir(TFile* f, const std::string& name)
{
    TDirectory* dir = f->GetDirectory(name.c_str());
    if (dir == nullptr) dir = f->mkdir(name.c_str());
    return dir;
}

void writeOne(TFile* f, const std::string& dir_name, const std::string& hname,
              const ctpwa::FitResult::FitPlot& p, const std::vector<double>& contents,
              double scale)
{
    if (f == nullptr || p.nbins <= 0) return;
    TDirectory* dir = ensureDir(f, dir_name);
    dir->cd();
    TH1* h = makePlotHist(hname, p, contents, scale);
    h->Write(hname.c_str(), TObject::kOverwrite);
    delete h;
    f->cd();
}

}  // namespace

void RootResultWriter::writeInterfWeights(const FitResult& result,
                                          const SavedWeightInputs& in)
{
    if (file_ == nullptr) return;
    const auto& iw = result.interf_weights;
    const long n_ev = result.n_phsp;
    const int n_partials = result.n_partials;
    const int npairs = (int)iw.pair_names.size();
    const int n_mom = in.n_mom;

    file_->cd();
    TTree* tree = new TTree("saved_weight", "interference shapes per event");
    double total_weight = 0.0;
    tree->Branch("totalweight", &total_weight);
    std::vector<double> partial_weights((size_t)std::max(1, n_partials), 0.0);
    for (int i = 0; i < n_partials; ++i)
        tree->Branch(("weight_" + iw.partial_names[(size_t)i]).c_str(),
                     &partial_weights[(size_t)i]);
    std::vector<double> interf_vals((size_t)std::max(1, npairs), 0.0);
    for (int q = 0; q < npairs; ++q)
        tree->Branch(iw.pair_names[(size_t)q].c_str(), &interf_vals[(size_t)q]);

    std::vector<double> mom_vals((size_t)std::max(1, n_mom) * 4, 0.0);
    for (int m = 0; m < n_mom; ++m) {
        const std::string& nm = in.mom_names[(size_t)m];
        tree->Branch((nm + "_px").c_str(), &mom_vals[m * 4 + 0]);
        tree->Branch((nm + "_py").c_str(), &mom_vals[m * 4 + 1]);
        tree->Branch((nm + "_pz").c_str(), &mom_vals[m * 4 + 2]);
        tree->Branch((nm + "_E").c_str(),  &mom_vals[m * 4 + 3]);
    }

    for (long i = 0; i < n_ev; ++i) {
        total_weight = result.total[(size_t)i] * result.norm_factor;
        for (int j = 0; j < n_partials; ++j)
            partial_weights[(size_t)j] =
                result.partials[(size_t)j * (size_t)n_ev + (size_t)i] * result.norm_factor;
        for (int q = 0; q < npairs; ++q)
            interf_vals[(size_t)q] =
                iw.weights[(size_t)q * (size_t)n_ev + (size_t)i] * result.norm_factor;
        for (int m = 0; m < n_mom; ++m) {
            const LorentzVector& mv =
                in.mom_host[(size_t)i * (size_t)n_mom + (size_t)m];
            mom_vals[m * 4 + 0] = mv.Px;
            mom_vals[m * 4 + 1] = mv.Py;
            mom_vals[m * 4 + 2] = mv.Pz;
            mom_vals[m * 4 + 3] = mv.E;
        }
        tree->Fill();
    }
    tree->Write();
    delete tree;
}

void RootResultWriter::writeDerivedResults(const FitResult& result)
{
    if (file_ == nullptr) return;

    // ---- 两张干涉矩阵（各自除以本样本的相干总额 W，元素是 O(1) 份额）----
    //   interference_rec : P_ij / W_rec（重建侧，带效率 MC）
    //   interference_gen : T_ij / W_gen（产生侧 truth / 无效率 MC）
    // 旧 writeResult 的条件：rec 需 P_diag 非空且 W_rec>0；gen 需 have_truth 且 W_gen>0。
    if (result.have_rec && result.interference_rec.W > 0.0 &&
        result.interference_rec.n_partials > 0) {
        writeInterferenceMatrix("interference_rec",
                                result.interference_rec.diag,
                                result.interference_rec.off,
                                result.interference_rec.n_partials,
                                result.interference_rec.W);
    }
    if (result.have_truth && result.interference_gen.W > 0.0 &&
        result.interference_gen.n_partials > 0) {
        writeInterferenceMatrix("interference_gen",
                                result.interference_gen.diag,
                                result.interference_gen.off,
                                result.interference_gen.n_partials,
                                result.interference_gen.W);
    }

    // ---- 参数误差矩阵（线性化传播；空 = 不写）----
    for (const auto& block : result.error_matrices) {
        if (block.n > 0)
            writeMatrix(block.name, block.values, block.n);
    }

    // ---- integrals 树（N/W 与 npartials）----
    if (result.integrals.present) {
        IntegralsSummary s;
        s.N_rec = result.integrals.N_rec;
        s.W_rec = result.integrals.W_rec;
        s.N_gen = result.integrals.N_gen;
        s.W_gen = result.integrals.W_gen;
        s.npartials = result.integrals.n_partials;
        writeIntegrals(s);
    }
}

void RootResultWriter::writePlotTitles(const std::string& dir_name,
                                       const std::vector<std::string>& display)
{
    if (file_ == nullptr) return;
    TDirectory* dir = ensureDir(file_, dir_name);
    dir->cd();
    if (display.size() >= 2) {
        TObjString xl(display[0].c_str());
        TObjString yl(display[1].c_str());
        xl.Write("xlabel", TObject::kOverwrite);
        yl.Write("ylabel", TObject::kOverwrite);
    }
    file_->cd();
}

void RootResultWriter::writePlotData(const FitResult::FitPlot& p)
{
    writeOne(file_, p.name, "hdata", p, p.data, 1.0);
}

void RootResultWriter::writePlotBkg(const FitResult::FitPlot& p)
{
    writeOne(file_, p.name, "hbkg", p, p.bkg, 1.0);
}

void RootResultWriter::writePlotFit(const FitResult::FitPlot& p)
{
    writeOne(file_, p.name, "hfit", p, p.fit, 1.0);
    // 每个分波的形状写在 <dir>/h_<name>
    for (std::size_t q = 0; q < p.partials.size(); ++q) {
        if (p.partials[q].empty()) continue;
        writeOne(file_, p.name, "h_" + p.partial_names[q], p, p.partials[q], 1.0);
    }
}

void RootResultWriter::writeMatrix(const std::string& name,
                                   const std::vector<double>& m, int n)
{
    if (file_ == nullptr || n <= 0 ||
        m.size() < (std::size_t)n * (std::size_t)n) return;
    file_->cd();
    TMatrixD mat(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            mat[i][j] = m[(std::size_t)i * (std::size_t)n + (std::size_t)j];
    mat.Write(name.c_str());
}

void RootResultWriter::writeInterferenceMatrix(const std::string& name,
                                              const std::vector<double>& diag,
                                              const std::vector<double>& off,
                                              int npartials, double scale)
{
    if (file_ == nullptr || npartials <= 0 || scale <= 0.0) return;
    file_->cd();
    TMatrixD m(npartials, npartials);
    for (int i = 0; i < npartials; ++i) m[i][i] = diag[(size_t)i] / scale;
    for (int i = 0; i < npartials; ++i) {
        for (int j = i + 1; j < npartials; ++j) {
            const double v = off[(size_t)i * npartials + j] / scale;
            m[i][j] = v;
            m[j][i] = v;
        }
    }
    m.Write(name.c_str());
}

void RootResultWriter::writeIntegrals(const IntegralsSummary& s)
{
    if (file_ == nullptr) return;
    file_->cd();
    TTree* t = new TTree("integrals",
        "sum of weights and coherent totals of the interference matrices");
    double n_rec = s.N_rec, w_rec = s.W_rec, n_gen = s.N_gen, w_gen = s.W_gen;
    int npartials = s.npartials;
    t->Branch("N_rec", &n_rec, "N_rec/D");
    t->Branch("W_rec", &w_rec, "W_rec/D");
    t->Branch("N_gen", &n_gen, "N_gen/D");
    t->Branch("W_gen", &w_gen, "W_gen/D");
    t->Branch("npartials", &npartials, "npartials/I");
    t->Fill();
    t->Write();
    delete t;
}

}  // namespace ctpwa
