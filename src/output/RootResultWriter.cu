// src/output/RootResultWriter.cu — 见 include/output/RootResultWriter.h
//
// host 编码层：把 FitResult / SavedWeightInputs 按 v1.0 输出 schema 组装成
// ctpwa::rootio 请求（分支命名、归一化、布局映射、对称矩阵展开），写盘由
// rootio facade/backend 完成。本文件不 include 任何 ROOT 头。
#include <RootResultWriter.h>

#include <rootio/RootIO.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace ctpwa {

namespace {

// 旧实现的分支数量与动量循环由 SavedWeightInputs.n_mom 决定，而 rootio 的
// n_mom 由 mom_names.size() 推导：这里统一截断/补齐到 n_mom，保持旧语义并
// 保证 facade 收到一致的 momenta 尺寸（n_mom==0 时不写动量分支）。
std::vector<std::string> momNamesFor(const SavedWeightInputs& in, int n_mom)
{
    std::vector<std::string> names((std::size_t)std::max(0, n_mom));
    for (int m = 0; m < n_mom && m < (int)in.mom_names.size(); ++m)
        names[(std::size_t)m] = in.mom_names[(std::size_t)m];
    return names;
}

}  // namespace

RootResultWriter::RootResultWriter(const std::string& filename)
    : rootio_scope_(), writer_()
{
    try {
        writer_.open(filename, "RECREATE");
    } catch (const std::exception& e) {
        throw ctpwa::rootio::RootIOError(
            "RootResultWriter: 无法创建 ROOT 文件 " + filename + ": " + e.what());
    }
}

RootResultWriter::~RootResultWriter()
{
    // 析构仅作异常路径/忘记显式 close 的兜底：绝不向栈展开抛异常。
    try {
        close();
    } catch (...) {
    }
}

void RootResultWriter::close()
{
    // 幂等：facade 的 close 可重复调用，已关闭时直接成功。
    // 正常路径必须显式调用本函数以感知写盘/flush 失败；失败附上下文后抛出。
    try {
        writer_.close();
    } catch (const std::exception& e) {
        throw ctpwa::rootio::RootIOError(
            std::string("RootResultWriter: 关闭 ROOT 文件失败: ") + e.what());
    }
}

void RootResultWriter::writeLegends(const std::vector<std::string>& legends)
{
    // rootio 在调用期间持有 legends 的临时拷贝，写完即释放；不依赖调用方生命周期。
    writer_.write_legends(legends);
}

void RootResultWriter::writeSavedWeight(const FitResult& result,
                                        const SavedWeightInputs& in)
{
    const long n_ev = result.n_phsp;
    const int n_partials = result.n_partials;
    const int n_mom = in.n_mom;
    const std::size_t n_ev_sz = (std::size_t)std::max(0L, n_ev);
    const std::size_t n_partials_sz = (std::size_t)std::max(0, n_partials);
    const std::size_t n_mom_sz = (std::size_t)std::max(0, n_mom);

    ctpwa::rootio::SavedWeightData sw;
    sw.tree_title = "fitting result weights";
    sw.n_events = (int64_t)n_ev_sz;
    sw.total_weight.assign(n_ev_sz, 0.0);
    // ⚠ 分量名与 kernel 输出的 p-major 布局一致：weight_<p>
    sw.partial_branch_names.reserve(n_partials_sz);
    for (int p = 0; p < n_partials; ++p)
        sw.partial_branch_names.push_back("weight_" + std::to_string(p));
    sw.partials.assign(n_partials_sz * n_ev_sz, 0.0);
    // 无 pair 分支（writeSavedWeight 变体 A）
    sw.mom_names = momNamesFor(in, n_mom);
    // 布局 [event][mom][4] (E, px, py, pz)
    sw.momenta.assign(n_ev_sz * n_mom_sz * 4u, 0.0);

    for (long i = 0; i < n_ev; ++i) {
        const std::size_t ei = (std::size_t)i;
        if (result.phsp_integral > 0.0) {
            sw.total_weight[ei] = result.total[ei]
                / result.phsp_integral * result.data_integral;
        }
        for (int j = 0; j < n_partials; ++j) {
            sw.partials[(std::size_t)j * n_ev_sz + ei] =
                result.partials[(std::size_t)j * n_ev_sz + ei] * result.norm_factor;
        }
        for (int m = 0; m < n_mom; ++m) {
            const LorentzVector& mv =
                in.mom_host[ei * n_mom_sz + (std::size_t)m];
            const std::size_t base = (ei * n_mom_sz + (std::size_t)m) * 4u;
            sw.momenta[base + 0] = mv.E;
            sw.momenta[base + 1] = mv.Px;
            sw.momenta[base + 2] = mv.Py;
            sw.momenta[base + 3] = mv.Pz;
        }
    }

    writer_.write_saved_weight(sw);
}

namespace {

// 把 FitPlot 的 host bin 数组编码成一次 rootio 直方图请求：
//   * 1D: contents[bin]，长度 nbins；不足零填充（旧 makePlotHist 语义）；
//   * 2D: FitPlot 已是 y 最快 [bx*nb_y + by]，与 rootio write_hist2 的
//         contents_y_fast（[ix*ny + iy]）同布局，直接传给 rootio；不足零填充。
// 旧 makePlotHist 的 scale 恒为 1.0（*1.0 对 double 无位变化），这里不再携带。
void writePlotHist(ctpwa::rootio::ResultWriter& writer,
                   const std::string& dir_name, const std::string& hname,
                   const ctpwa::FitResult::FitPlot& p,
                   const std::vector<double>& contents)
{
    if (p.nbins <= 0) return;
    if (p.is2d) {
        if (p.nbins_y <= 0) return;
        const std::size_t ncell =
            (std::size_t)p.nbins * (std::size_t)p.nbins_y;
        if (contents.size() >= ncell) {
            writer.write_hist2(dir_name, hname, p.nbins, p.lo, p.hi,
                               p.nbins_y, p.lo_y, p.hi_y, contents.data());
        } else {
            std::vector<double> padded(ncell, 0.0);
            std::copy(contents.begin(), contents.end(), padded.begin());
            writer.write_hist2(dir_name, hname, p.nbins, p.lo, p.hi,
                               p.nbins_y, p.lo_y, p.hi_y, padded.data());
        }
    } else {
        const std::size_t ncell = (std::size_t)p.nbins;
        if (contents.size() >= ncell) {
            writer.write_hist1(dir_name, hname, p.nbins, p.lo, p.hi,
                               contents.data());
        } else {
            std::vector<double> padded(ncell, 0.0);
            std::copy(contents.begin(), contents.end(), padded.begin());
            writer.write_hist1(dir_name, hname, p.nbins, p.lo, p.hi,
                               padded.data());
        }
    }
}

}  // namespace

void RootResultWriter::writeInterfWeights(const FitResult& result,
                                          const SavedWeightInputs& in)
{
    const auto& iw = result.interf_weights;
    const long n_ev = result.n_phsp;
    const int n_partials = result.n_partials;
    const int npairs = (int)iw.pair_names.size();
    const int n_mom = in.n_mom;
    const std::size_t n_ev_sz = (std::size_t)std::max(0L, n_ev);
    const std::size_t n_partials_sz = (std::size_t)std::max(0, n_partials);
    const std::size_t npairs_sz = (std::size_t)std::max(0, npairs);
    const std::size_t n_mom_sz = (std::size_t)std::max(0, n_mom);

    ctpwa::rootio::SavedWeightData sw;
    sw.tree_title = "interference shapes per event";
    sw.n_events = (int64_t)n_ev_sz;
    sw.total_weight.assign(n_ev_sz, 0.0);
    // 分波分支名 = "weight_" + partial_names[i]（不 sanitize：保留既有 schema）
    sw.partial_branch_names.reserve(n_partials_sz);
    for (int i = 0; i < n_partials; ++i)
        sw.partial_branch_names.push_back(
            "weight_" + iw.partial_names[(std::size_t)i]);
    sw.partials.assign(n_partials_sz * n_ev_sz, 0.0);
    sw.pair_branch_names = iw.pair_names;
    sw.pair_weights.assign(npairs_sz * n_ev_sz, 0.0);
    sw.mom_names = momNamesFor(in, n_mom);
    sw.momenta.assign(n_ev_sz * n_mom_sz * 4u, 0.0);

    for (long i = 0; i < n_ev; ++i) {
        const std::size_t ei = (std::size_t)i;
        sw.total_weight[ei] = result.total[ei] * result.norm_factor;
        for (int j = 0; j < n_partials; ++j)
            sw.partials[(std::size_t)j * n_ev_sz + ei] =
                result.partials[(std::size_t)j * n_ev_sz + ei] * result.norm_factor;
        for (int q = 0; q < npairs; ++q)
            sw.pair_weights[(std::size_t)q * n_ev_sz + ei] =
                iw.weights[(std::size_t)q * n_ev_sz + ei] * result.norm_factor;
        for (int m = 0; m < n_mom; ++m) {
            const LorentzVector& mv =
                in.mom_host[ei * n_mom_sz + (std::size_t)m];
            const std::size_t base = (ei * n_mom_sz + (std::size_t)m) * 4u;
            sw.momenta[base + 0] = mv.E;
            sw.momenta[base + 1] = mv.Px;
            sw.momenta[base + 2] = mv.Py;
            sw.momenta[base + 3] = mv.Pz;
        }
    }

    writer_.write_saved_weight(sw);
}

void RootResultWriter::writeDerivedResults(const FitResult& result)
{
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
    // 仅 display.size() >= 2 时写 xlabel/ylabel；plot 目录由直方图写入创建。
    if (display.size() < 2) return;
    writer_.write_axis_labels(dir_name, display[0], display[1]);
}

void RootResultWriter::writePlotData(const FitResult::FitPlot& p)
{
    writePlotHist(writer_, p.name, "hdata", p, p.data);
}

void RootResultWriter::writePlotBkg(const FitResult::FitPlot& p)
{
    writePlotHist(writer_, p.name, "hbkg", p, p.bkg);
}

void RootResultWriter::writePlotFit(const FitResult::FitPlot& p)
{
    writePlotHist(writer_, p.name, "hfit", p, p.fit);
    // 每个分波的形状写在 <dir>/h_<name>（partial_names 已在 ResultBuilder sanitize）
    for (std::size_t q = 0; q < p.partials.size(); ++q) {
        if (p.partials[q].empty()) continue;
        if (q >= p.partial_names.size()) continue;
        writePlotHist(writer_, p.name, "h_" + p.partial_names[q], p, p.partials[q]);
    }
}

void RootResultWriter::writeMatrix(const std::string& name,
                                   const std::vector<double>& m, int n)
{
    if (n <= 0 || m.size() < (std::size_t)n * (std::size_t)n) return;
    writer_.write_matrix(name, n, m.data());
}

void RootResultWriter::writeInterferenceMatrix(const std::string& name,
                                              const std::vector<double>& diag,
                                              const std::vector<double>& off,
                                              int npartials, double scale)
{
    if (npartials <= 0 || scale <= 0.0) return;
    const std::size_t n = (std::size_t)npartials;
    if (diag.size() < n || off.size() < n * n) return;
    // host 侧展开完整 n×n 行主序：对角 = diag/scale，上三角 off/scale，
    // 下三角对称填入；其余为 0（与 TMatrixD(n,n) 默认零矩阵一致）。
    std::vector<double> full(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) full[i * n + i] = diag[i] / scale;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double v = off[i * n + j] / scale;
            full[i * n + j] = v;
            full[j * n + i] = v;
        }
    }
    writer_.write_matrix(name, npartials, full.data());
}

void RootResultWriter::writeIntegrals(const IntegralsSummary& s)
{
    writer_.write_integrals(s.N_rec, s.W_rec, s.N_gen, s.W_gen, s.npartials);
}

}  // namespace ctpwa
