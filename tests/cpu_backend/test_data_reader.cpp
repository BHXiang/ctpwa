// tests/cpu_backend/test_data_reader.cpp — DataReader 的 ROOT 输入回归（rootio v2）
//
// 纯 host C++ 测试（不 include / 不链接 ROOT、Python、torch）：通过 rootio_test_harness.h
// 启动 runtime CLI + helper 并 bind(desc)，再用 rootio::write_mc_events 生成带
// 自定义分支名/weight 分支的输入 ROOT 文件，直接调用 C++ `readMomentaFromDat` /
// `readWeightValuesFromFile` 验证：
//   * 默认分支读取（Data.order 粒子名）与数值；
//   * 合法 fileinfo 分支覆盖（`[ROOT, file, tree, b0..bN-1]`，size=3+N）；
//   * 畸形短列表（size=3+N-1，旧 off-by-one 条件）不崩溃且回退默认分支；
//   * 缺分支 / 缺树 / 缺文件：不抛异常，返回空/部分结果（保留旧错误约定）；
//   * offset/nEvents 分块范围；初态（不在 particleNames 的名字）四动量合成；
//   * readWeightValuesFromFile：ROOT weight 分支 / 缺分支 / 常量权重。
//
// 构建/运行（tests/cpu_backend/build_and_run.sh 的 build_test_data_reader）：
//   test_data_reader <out_dir> [repo_root]
#include <DataReader.h>

#include <rootio/RootIO.h>

#include "rootio_test_harness.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what)
{
    if (!ok) {
        std::printf("  ❌ %s\n", what.c_str());
        ++failures;
    } else {
        std::printf("  ✅ %s\n", what.c_str());
    }
}

bool near(double a, double b, double tol = 1e-12)
{
    return std::abs(a - b) < tol;
}

using VecMap = std::map<std::string, std::vector<LorentzVector>>;

bool check_vec(const LorentzVector& v, double e, double px, double py, double pz)
{
    return near(v.E, e) && near(v.Px, px) && near(v.Py, py) && near(v.Pz, pz);
}

// 检查 map 中每个键都有 expected 个事件。
bool all_sizes(const VecMap& m, size_t expected)
{
    for (const auto& kv : m) {
        if (kv.second.size() != expected) return false;
    }
    return !m.empty();
}

// 检查 map 中每个键都为空。
bool all_empty(const VecMap& m)
{
    for (const auto& kv : m) {
        if (!kv.second.empty()) return false;
    }
    return true;
}

struct Event {
    LorentzVector kp;
    LorentzVector km;
    LorentzVector eta;
    LorentzVector b0;
    LorentzVector b1;
    LorentzVector b2;
};

constexpr int kNEvents = 3;

Event make_event(int i)
{
    const double a = static_cast<double>(i);
    Event ev;
    // 默认分支名（Kp/Km/eta）的值
    ev.kp  = LorentzVector(1.0 + a,       0.1 + a,  0.2 + a,  0.3 + a);
    ev.km  = LorentzVector(2.0 + a,       0.4 + a,  0.5 + a,  0.6 + a);
    ev.eta = LorentzVector(3.0 + a,       0.7 + a,  0.8 + a,  0.9 + a);
    // 自定义覆盖分支名（b0/b1/b2）的值：与默认值明显不同，用于证明覆盖生效
    ev.b0 = LorentzVector(11.0 + a, 10.1 + a, 10.2 + a, 10.3 + a);
    ev.b1 = LorentzVector(22.0 + a, 20.4 + a, 20.5 + a, 20.6 + a);
    ev.b2 = LorentzVector(33.0 + a, 30.7 + a, 30.8 + a, 30.9 + a);
    return ev;
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string out_dir = (argc > 1) ? argv[1] : ".";
    const std::string repo_root = (argc > 2) ? argv[2] : "";
    const std::string input_path = out_dir + "/test_data_reader_input.root";
    ctpwa::rootio::test::mkdir_p(out_dir);
    ::unlink(input_path.c_str());
    std::printf("[test_data_reader] input=%s\n", input_path.c_str());

    ctpwa::rootio::test::HarnessOptions hopt;
    hopt.repo_root = repo_root;
    ctpwa::rootio::test::RootIOHarness harness(hopt);
    try {
        harness.start();
    } catch (const std::exception& e) {
        std::printf("  ❌ harness start failed: %s\n", e.what());
        return 2;
    }

    // ---- 生成输入 ROOT 文件：6 个 TLorentzVector 分支 + weight/D ----
    const std::vector<std::string> branches = {"Kp", "Km", "eta", "b0", "b1", "b2"};
    std::vector<double> momenta(static_cast<size_t>(kNEvents) * branches.size() * 4, 0.0);
    std::vector<double> weights;
    for (int i = 0; i < kNEvents; ++i) {
        const Event ev = make_event(i);
        const LorentzVector vals[6] = {ev.kp, ev.km, ev.eta, ev.b0, ev.b1, ev.b2};
        for (size_t b = 0; b < branches.size(); ++b) {
            const size_t base = (static_cast<size_t>(i) * branches.size() + b) * 4;
            momenta[base + 0] = vals[b].E;
            momenta[base + 1] = vals[b].Px;
            momenta[base + 2] = vals[b].Py;
            momenta[base + 3] = vals[b].Pz;
        }
        weights.push_back(1.5 + static_cast<double>(i));
    }
    bool wrote = true;
    std::string werr;
    try {
        ctpwa::rootio::write_mc_events(input_path, "mc", "input", branches, kNEvents,
                                       momenta.data(), weights.data());
    } catch (const std::exception& e) {
        wrote = false;
        werr = e.what();
    }
    check(wrote, "rootio::write_mc_events wrote input ROOT file" +
                     (wrote ? std::string() : ": " + werr));
    if (!wrote) {
        harness.stop();
        return 1;
    }

    const std::vector<std::string> names = {"Kp", "Km", "eta"};

    // ---- 1) 默认分支读取：值 = 默认分支值 ----
    {
        VecMap m = readMomentaFromDat({"ROOT", input_path, "mc"}, names, names);
        bool ok = all_sizes(m, kNEvents);
        for (int i = 0; i < kNEvents && ok; ++i) {
            const Event ev = make_event(i);
            ok = check_vec(m["Kp"][i], ev.kp.E, ev.kp.Px, ev.kp.Py, ev.kp.Pz) &&
                 check_vec(m["Km"][i], ev.km.E, ev.km.Px, ev.km.Py, ev.km.Pz) &&
                 check_vec(m["eta"][i], ev.eta.E, ev.eta.Px, ev.eta.Py, ev.eta.Pz);
        }
        check(ok, "default branches: 3 events with default Kp/Km/eta momenta");
    }

    // ---- 2) 合法分支覆盖（size=3+N）：读 b0/b1/b2 ----
    {
        VecMap m = readMomentaFromDat(
            {"ROOT", input_path, "mc", "b0", "b1", "b2"}, names, names);
        bool ok = all_sizes(m, kNEvents);
        for (int i = 0; i < kNEvents && ok; ++i) {
            const Event ev = make_event(i);
            ok = check_vec(m["Kp"][i], ev.b0.E, ev.b0.Px, ev.b0.Py, ev.b0.Pz) &&
                 check_vec(m["Km"][i], ev.b1.E, ev.b1.Px, ev.b1.Py, ev.b1.Pz) &&
                 check_vec(m["eta"][i], ev.b2.E, ev.b2.Px, ev.b2.Py, ev.b2.Pz);
        }
        check(ok, "valid fileinfo override (3+N): reads b0/b1/b2 into Kp/Km/eta");
    }

    // ---- 3) 畸形 fileinfo（size=3+N-1）：不崩溃 + 回退默认分支 ----
    {
        bool threw = false;
        VecMap m;
        try {
            // 旧实现判断 size>=2+N 后访问 fileinfo[3+i]：N=3, size=5 → 越界访问 index 5。
            m = readMomentaFromDat({"ROOT", input_path, "mc", "b0", "b1"}, names, names);
        } catch (...) {
            threw = true;
        }
        check(!threw, "malformed fileinfo (3+N-1) does not throw/crash");
        bool ok = all_sizes(m, kNEvents);
        for (int i = 0; i < kNEvents && ok; ++i) {
            const Event ev = make_event(i);
            ok = check_vec(m["Kp"][i], ev.kp.E, ev.kp.Px, ev.kp.Py, ev.kp.Pz) &&
                 check_vec(m["Km"][i], ev.km.E, ev.km.Px, ev.km.Py, ev.km.Pz) &&
                 check_vec(m["eta"][i], ev.eta.E, ev.eta.Px, ev.eta.Py, ev.eta.Pz);
        }
        check(ok, "malformed fileinfo falls back to default particle-name branches");
    }

    // ---- 4) 缺分支 / 缺树 / 缺文件：不抛异常，返回空结果 ----
    {
        bool threw = false;
        VecMap m;
        try {
            m = readMomentaFromDat(
                {"ROOT", input_path, "mc", "b0", "nope", "b2"}, names, names);
        } catch (...) {
            threw = true;
        }
        check(!threw && all_empty(m),
              "missing branch: no exception, returns empty vectors (error path)");

        threw = false;
        try {
            m = readMomentaFromDat({"ROOT", input_path, "no_such_tree"}, names, names);
        } catch (...) {
            threw = true;
        }
        check(!threw && all_empty(m),
              "missing TTree: no exception, returns empty vectors");

        threw = false;
        try {
            m = readMomentaFromDat(
                {"ROOT", out_dir + "/__no_such_input__.root", "mc"}, names, names);
        } catch (...) {
            threw = true;
        }
        check(!threw && all_empty(m),
              "missing ROOT file: no exception, returns empty vectors");
    }

    // ---- 5) offset / nEvents 范围读取 ----
    {
        VecMap m = readMomentaFromDat({"ROOT", input_path, "mc"}, names, names,
                                       2 /*nEvents*/, 1 /*offset*/);
        bool ok = all_sizes(m, 2);
        if (ok) {
            const Event ev1 = make_event(1);
            const Event ev2 = make_event(2);
            ok = check_vec(m["Kp"][0], ev1.kp.E, ev1.kp.Px, ev1.kp.Py, ev1.kp.Pz) &&
                 check_vec(m["Km"][1], ev2.km.E, ev2.km.Px, ev2.km.Py, ev2.km.Pz);
        }
        check(ok, "offset=1, nEvents=2 reads events [1,2]");
    }

    // ---- 6) 初态四动量合成：particlelists 中不在 particleNames 的名字 = Σ末态 ----
    {
        const std::vector<std::string> lists = {"Jpsi", "Kp", "Km", "eta"};
        VecMap m = readMomentaFromDat({"ROOT", input_path, "mc"}, names, lists);
        bool ok = all_sizes(m, kNEvents);
        for (int i = 0; i < kNEvents && ok; ++i) {
            const Event ev = make_event(i);
            ok = check_vec(m["Jpsi"][i],
                           ev.kp.E + ev.km.E + ev.eta.E,
                           ev.kp.Px + ev.km.Px + ev.eta.Px,
                           ev.kp.Py + ev.km.Py + ev.eta.Py,
                           ev.kp.Pz + ev.km.Pz + ev.eta.Pz);
        }
        check(ok, "initial-state particle (Jpsi) = sum of final-state momenta");
    }

    // ---- 7) readWeightValuesFromFile ----
    {
        std::vector<double> w = readWeightValuesFromFile(
            {"ROOT", input_path, "mc", "weight"}, kNEvents);
        bool ok = w.size() == static_cast<size_t>(kNEvents);
        for (int i = 0; i < kNEvents && ok; ++i)
            ok = near(w[static_cast<size_t>(i)], 1.5 + i);
        check(ok, "ROOT weight branch returns all entries' weights");
    }
    {
        bool threw = false;
        std::vector<double> w;
        try {
            w = readWeightValuesFromFile(
                {"ROOT", input_path, "mc", "no_such_weight"}, kNEvents);
        } catch (...) {
            threw = true;
        }
        check(!threw && w.empty(),
              "missing weight branch: no exception, empty weights");
    }
    {
        bool threw = false;
        std::vector<double> w;
        try {
            w = readWeightValuesFromFile(
                {"ROOT", input_path, "no_such_tree", "weight"}, kNEvents);
        } catch (...) {
            threw = true;
        }
        check(!threw && w.empty(), "missing tree weights: no exception, empty");
    }
    {
        std::vector<double> w = readWeightValuesFromFile({"2.5"}, 4);
        bool ok = w.size() == 4;
        for (double v : w) ok = ok && near(v, 2.5);
        check(ok, "constant weight fileinfo {value} expands to expected events");
    }

    harness.stop();

    if (failures) {
        std::printf("[test_data_reader] %d 项失败\n", failures);
        return 1;
    }
    std::printf("[test_data_reader] all checks passed\n");
    return 0;
}
