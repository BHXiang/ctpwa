// src/output/RootResultWriter.cu — 见 include/output/RootResultWriter.h
#include <RootResultWriter.h>

#include <TFile.h>
#include <TDirectory.h>
#include <TH1F.h>
#include <TMatrixD.h>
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

// 建一个 1D 直方图并填 bin 内容（contents 长度 = nbins）
TH1F* make1D(const std::string& name, const ctpwa::FitResult::FitPlot& p,
             const std::vector<double>& contents, double scale)
{
    TH1F* h = new TH1F(name.c_str(), "", p.nbins, p.lo, p.hi);
    for (int b = 0; b < p.nbins; ++b) {
        const double v = (b < (int)contents.size()) ? contents[(size_t)b] : 0.0;
        h->SetBinContent(b + 1, v * scale);   // ROOT bin 从 1 开始
    }
    return h;
}

}  // namespace

void RootResultWriter::writePlot1DData(const FitResult::FitPlot& p)
{
    if (file_ == nullptr || p.nbins <= 0) return;
    TDirectory* dir = file_->GetDirectory(p.name.c_str());
    if (dir == nullptr) dir = file_->mkdir(p.name.c_str());
    dir->cd();
    TH1F* h = make1D("hdata", p, p.data, 1.0);
    h->Write("hdata", TObject::kOverwrite);
    delete h;
    file_->cd();
}

void RootResultWriter::writePlot1DBkg(const FitResult::FitPlot& p)
{
    if (file_ == nullptr || p.nbins <= 0) return;
    TDirectory* dir = file_->GetDirectory(p.name.c_str());
    if (dir == nullptr) dir = file_->mkdir(p.name.c_str());
    dir->cd();
    TH1F* h = make1D("hbkg", p, p.bkg, 1.0);
    h->Write("hbkg", TObject::kOverwrite);
    delete h;
    file_->cd();
}

void RootResultWriter::writePlot1DFit(const FitResult::FitPlot& p)
{
    if (file_ == nullptr || p.nbins <= 0) return;
    TDirectory* dir = file_->GetDirectory(p.name.c_str());
    if (dir == nullptr) dir = file_->mkdir(p.name.c_str());
    dir->cd();
    TH1F* h = make1D("hfit", p, p.fit, 1.0);
    h->Write("hfit", TObject::kOverwrite);
    delete h;

    // 每个分波的形状写在 <dir>/h_<name>
    for (size_t q = 0; q < p.partials.size(); ++q) {
        if (p.partials[q].empty()) continue;
        TH1F* hp = make1D("h_" + p.partial_names[q], p, p.partials[q], 1.0);
        hp->Write(("h_" + p.partial_names[q]).c_str(), TObject::kOverwrite);
        delete hp;
    }
    file_->cd();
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
