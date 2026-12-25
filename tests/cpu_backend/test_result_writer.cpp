// tests/cpu_backend/test_result_writer.cpp — RootResultWriter 的纯 host 独立单测（rootio v2）
//
// 设计要求（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §6.4 / §9.1）：
//   * 本二进制**不 include / 不链接任何 ROOT、Python、torch**；只链接纯 host 的
//     RootResultWriter + rootio facade（RootIO.cpp/RootIOBackendHelper.cpp/
//     RootIOBackendInprocess.cpp）+ 本测试；
//   * 默认 helper 模式：由 `rootio_test_harness.h` 先调独立 runtime CLI
//     （ctpwa/rootio_runtime.py --ensure --format tsv）构建/定位 rootio.so，再启动最小
//     C++ helper（UDS 端点 + 干净环境），最后显式 `ctpwa::rootio::bind(desc)`；
//   * 二进制本身无法读 ROOT 文件：schema/数值读回校验由
//     `tests/cpu_backend/verify_result_writer.py`（uproot）在 build_and_run.sh 里完成；
//   * 仍然覆盖：writeResult 路径（legends / saved_weight / 1D+2D plots / 矩阵 / 误差 /
//     integrals）、writeInterfWeights 路径、显式 close() 幂等、写失败负向路径，以及
//     “无 bind()/未 opt-in 时明确报错（不自动改走 in-process）”。
//
// 构建/运行（由 tests/cpu_backend/build_and_run.sh 调用）：
//   test_result_writer <out.root> [repo_root]
#include <FitResult.h>
#include <RootResultWriter.h>

#include <rootio/RootIO.h>

#include "rootio_test_harness.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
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

std::string parent_dir(const std::string& path)
{
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

bool main_process_maps_has(const std::string& needle)
{
    std::ifstream in("/proc/self/maps");
    if (!in) return false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find(needle) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string path = (argc > 1) ? argv[1] : "test_result_writer.root";
    const std::string interf_path = path + ".interf.root";
    const std::string repo_root = (argc > 2) ? argv[2] : "";
    const std::string out_dir = parent_dir(path);
    std::printf("[test_result_writer] root=%s interf=%s\n",
                path.c_str(), interf_path.c_str());
    ::unlink(path.c_str());
    ::unlink(interf_path.c_str());

    // ------------------------------------------------------------------
    // 0) 无 bind() 且未显式 opt-in：默认 helper 路径必须明确报错（不自动 inprocess）
    // ------------------------------------------------------------------
    {
        char old_mode_buf[256];
        const char* old_mode = std::getenv("CTPWA_ROOTIO_MODE");
        bool had_mode = old_mode != nullptr;
        if (had_mode) {
            std::snprintf(old_mode_buf, sizeof(old_mode_buf), "%s", old_mode);
            ::unsetenv("CTPWA_ROOTIO_MODE");
        }
        check(!ctpwa::rootio::is_bound(),
              "pure C++ binary starts with rootio unbound");
        const std::string probe_path = path + ".unbound_probe.root";
        ::unlink(probe_path.c_str());
        bool threw = false;
        std::string msg;
        try {
            ctpwa::RootResultWriter w(probe_path);
            w.writeLegends({"x"});
            w.close();
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        check(threw,
              "unbound RootResultWriter without bind() throws (default helper never "
              "silently falls back to in-process)");
        const bool guidance = msg.find("bind(desc)") != std::string::npos ||
                              msg.find("CTPWA_ROOTIO_MODE=inprocess") != std::string::npos ||
                              msg.find("plain C++") != std::string::npos;
        check(guidance,
              "unbound error explains harness bind()/explicit inprocess opt-in");
        check(!ctpwa::rootio::test::path_is_file(probe_path),
              "unbound failure produces no output file");
        ::unlink(probe_path.c_str());
        if (had_mode) ::setenv("CTPWA_ROOTIO_MODE", old_mode_buf, 1);
    }

    // ------------------------------------------------------------------
    // 1) 启动 harness：runtime CLI --ensure → helper (UDS, clean env) → bind(desc)
    // ------------------------------------------------------------------
    ctpwa::rootio::test::HarnessOptions hopt;
    hopt.repo_root = repo_root;
    ctpwa::rootio::test::RootIOHarness harness(hopt);
    try {
        harness.start();
    } catch (const std::exception& e) {
        std::printf("  ❌ harness start failed: %s\n", e.what());
        std::printf("[test_result_writer] harness startup failed\n");
        return 2;
    }
    check(ctpwa::rootio::is_bound(), "harness brought facade to Bound state");
    {
        const auto st = ctpwa::rootio::rootio_status(false);
        check(st.backend == "helper", "bound backend is 'helper'");
        check(st.endpoint.rfind("uds:", 0) == 0, "bound endpoint is uds:<path>");
        check(!st.so_path.empty() && !st.root_version.empty(),
              "bound descriptor reports so_path/root_version");
        check(ctpwa::rootio::test::path_is_file(harness.helper_log()),
              "helper log file exists");
        check(!main_process_maps_has("libCore"),
              "main process /proc/self/maps has no libCore (ROOT only in helper)");
    }

    // ------------------------------------------------------------------
    // 2) 构造 host FitResult/SavedWeightInputs fixture（与旧 ROOT-linked 测试同值）
    // ------------------------------------------------------------------
    ctpwa::FitResult r;
    r.resize(2, 3);
    r.total = {10.0, 20.0};
    r.partials = {1.0, 2.0,   3.0, 4.0,   5.0, 6.0};   // [p][e]
    r.norm_factor = 0.5;
    r.data_integral = 100.0;
    r.phsp_integral = 40.0;
    r.legends = {"wave_A", "wave_B", "wave_C"};

    r.parameters.values = {0.5, 0.25, 1.0195, 0.0045, 1.66, 0.125, 0.0, 0.0};
    r.parameters.names = {"c0", "c1", "theta0", "theta1", "theta2", "theta3"};
    r.parameters.n_vector = 2;
    r.parameters.n_theta = 4;

    // 1D plot：m_KK（带 xlabel/ylabel）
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

    // 2D plot：m2d（x 快慢布局 y-fast：index = bx*nb_y + by；不写轴标签）
    ctpwa::FitResult::FitPlot plot2d;
    plot2d.name = "m2d";
    plot2d.is2d = true;
    plot2d.nbins = 2;
    plot2d.nbins_y = 3;
    plot2d.lo = 0.0; plot2d.hi = 2.0;
    plot2d.lo_y = 0.0; plot2d.hi_y = 3.0;
    // bx=0: by=0,1,2 -> 1,2,3 ; bx=1: by=0,1,2 -> 4,5,6
    plot2d.data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    plot2d.bkg  = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0};
    plot2d.fit  = {2.0, 4.0, 6.0, 8.0, 10.0, 12.0};
    plot2d.partial_names = {"wave_A"};
    plot2d.partials = {{1.0, 1.0, 1.0, 2.0, 2.0, 2.0}};
    r.plots.push_back(plot2d);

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

    // ------------------------------------------------------------------
    // 3) writeResult 路径（legends / saved_weight / plots / 派生结果）+ 显式 close()
    // ------------------------------------------------------------------
    bool result_ok = true;
    std::string result_err;
    try {
        ctpwa::RootResultWriter w(path);
        w.writePlotTitles("m_KK", {"M(K+K-)", "Events"});
        w.writeLegends(r.legends);
        w.writeSavedWeight(r, sw);
        w.writePlotData(plot);
        w.writePlotBkg(plot);
        w.writePlotFit(plot);
        // 2D plot：display.size()<2 → 不写 axis labels（只写直方图）
        w.writePlotTitles("m2d", {});
        w.writePlotData(plot2d);
        w.writePlotBkg(plot2d);
        w.writePlotFit(plot2d);
        w.writeDerivedResults(r);
        w.close();
        // 幂等：显式 close 后再次 close 必须成功且不重复关闭句柄。
        w.close();
    } catch (const std::exception& e) {
        result_ok = false;
        result_err = e.what();
    }
    check(result_ok,
          "writeResult path writes + explicit close() (idempotent)" +
              (result_ok ? std::string() : ": " + result_err));
    check(ctpwa::rootio::test::path_is_file(path), "writeResult output file exists");

    // ------------------------------------------------------------------
    // 4) writeInterfWeights 路径（saved_weight + 干涉对）+ 显式 close()
    // ------------------------------------------------------------------
    bool interf_ok = true;
    std::string interf_err;
    try {
        ctpwa::RootResultWriter w(interf_path);
        w.writeInterfWeights(r, sw);
        w.close();
        w.close();
    } catch (const std::exception& e) {
        interf_ok = false;
        interf_err = e.what();
    }
    check(interf_ok,
          "writeInterfWeights path writes + explicit close() (idempotent)" +
              (interf_ok ? std::string() : ": " + interf_err));
    check(ctpwa::rootio::test::path_is_file(interf_path),
          "writeInterfWeights output file exists");

    // ------------------------------------------------------------------
    // 5) 负向：写失败必须抛异常、不得静默成功 / 不得留下部分文件
    // ------------------------------------------------------------------
    {
        const std::string bad_path = out_dir + "/__ctpwa_no_such_dir__/bad.root";
        ::unlink(bad_path.c_str());
        bool threw = false;
        std::string msg;
        try {
            ctpwa::RootResultWriter w(bad_path);
            w.writeLegends({"x"});
            w.close();
        } catch (const std::exception& e) {
            threw = true;
            msg = e.what();
        }
        check(threw, "write to nonexistent directory throws (no silent success)");
        check(!ctpwa::rootio::test::path_is_file(bad_path),
              "failed open leaves no partial output file");
        if (!threw) std::printf("    (unexpected success)\n");
    }
    {
        // /dev/full：若环境允许打开，则写/close 阶段必须报错（ROOTIO_EWRITE 等）。
        if (::access("/dev/full", W_OK) == 0) {
            bool threw = false;
            std::string msg;
            try {
                ctpwa::RootResultWriter w("/dev/full");
                w.writeLegends({"x"});
                w.close();
            } catch (const std::exception& e) {
                threw = true;
                msg = e.what();
            }
            check(threw, "/dev/full write/close fails loudly (no silent success)");
        } else {
            std::printf("  (skip) /dev/full not writable in this environment\n");
        }
    }
    {
        // 失败后 facade 仍可继续工作（错误不被缓存成永久 Failed，或恰好由 helper 错误恢复）。
        const std::string recover_path = path + ".recover.root";
        ::unlink(recover_path.c_str());
        bool ok = false;
        std::string err;
        try {
            ctpwa::RootResultWriter w(recover_path);
            w.writeLegends({"recover"});
            w.close();
            ok = true;
        } catch (const std::exception& e) {
            err = e.what();
        }
        check(ok, "facade remains usable after a writer open failure" +
                      (ok ? std::string() : ": " + err));
        ::unlink(recover_path.c_str());
    }

    // 显式关闭 harness（kill/wait helper、unlink socket）。析构还会再兜底一次。
    harness.stop();

    if (failures) {
        std::printf("[test_result_writer] %d 项失败\n", failures);
        return 1;
    }
    std::printf("[test_result_writer] all checks passed\n");
    return 0;
}
