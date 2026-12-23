// src/io/EventWriter.cu — 见 include/io/EventWriter.h
//
// 从 PhaseSpaceGenerator::write 原样抽取：.dat（每事件 n_final 行 E px py pz，17 位
// 有效数字）与 .root（经 rootio::write_mc_events 写树 "mc"：每个末态一个四动量
// 分支 + 可选 weight/D）。只依赖 final_state_order 与事件张量，不依赖
// analysis/模型/数据文件。
#include <EventWriter.h>

#include <rootio/RootIO.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string lower_ext(const std::string& s)
{
    std::string t = s;
    std::transform(t.begin(), t.end(), t.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return t;
}

// rootio 写文件失败文本区分“创建文件失败”与“写入失败”（用于保留旧错误文案）。
// rootio_write_mc_events 统一返回 ROOTIO_EWRITE，文案形如：
//   "failed writing ROOT file '<path>': cannot create ROOT file '<path>'"（打开失败）
//   "failed writing ROOT file '<path>': TTree::Fill failed ..."（写入失败）
// 不能用裸 "create"/"open" 判断（路径/操作名里可能出现），只认明确短语。
bool rootioErrorLooksLikeOpenFailure(const std::string& msg)
{
    return msg.find("cannot create ROOT file") != std::string::npos ||
           msg.find("cannot cd to newly created ROOT file") !=
               std::string::npos ||
           msg.find("cannot open") != std::string::npos ||
           msg.find("failed to open") != std::string::npos;
}

}  // namespace

namespace ctpwa {

void writeEventFile(const std::vector<std::string>& final_state_order,
    const torch::Tensor& events, const std::string& filename,
    const torch::Tensor& weights)
{
    ctpwa::rootio::RootIOOperationScope rootio_scope;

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

    // .root：委托 rootio 写 TTree "mc"（分支顺序 = final_state_order；
    // momenta 布局 [event][branch][4] = E,px,py,pz；weights 非空才写 weight 分支）。
    // 空样本（n==0）时 ev.data_ptr 可能为 nullptr；rootio 仍要创建空树/文件，
    // 传一个非空占位指针避免被过严的指针校验拒绝（n==0 时不会解引用）。
    double empty_momenta_placeholder = 0.0;
    const double* momenta_ptr =
        n > 0 ? ev.data_ptr<double>() : &empty_momenta_placeholder;
    try {
        ctpwa::rootio::write_mc_events(filename, "mc",
            "ctpwa DIYMC phase-space sample", final_state_order, n,
            momenta_ptr, has_w ? w.data_ptr<double>() : nullptr);
    } catch (const ctpwa::rootio::RootIOError& e) {
        const std::string what = e.what();
        if (rootioErrorLooksLikeOpenFailure(what)) {
            throw std::runtime_error(
                "writeEventFile: cannot create ROOT file " + filename + ": " +
                what);
        }
        throw std::runtime_error(
            "writeEventFile: cannot write ROOT file " + filename + ": " + what);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            "writeEventFile: cannot write ROOT file " + filename + ": " +
            e.what());
    }
}

}  // namespace ctpwa
