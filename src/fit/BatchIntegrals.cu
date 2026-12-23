// src/BatchIntegrals.cu — 见 include/BatchIntegrals.h
#include <BatchIntegrals.h>

#include "Backend.h"
#include "BackendHelpers.h"
#include "DataReader.h"
#include "DeviceGuard.h"
#include "DevBuffer.h"
#include "MixedPrecision.h"
#include "TruthIntegrals.h"

#include <rootio/RootIO.h>

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace ctpwa {

namespace {

// 从 rootio 错误文本区分“找不到 TTree”与“打不开文件”（与 DataReader.cu 同口径；
// 优先匹配 rootio 明确文案，避免路径里偶然出现 "tree"/"TTree" 造成误判）。
bool rootioErrorIsMissingTree(const std::string& msg)
{
    if (msg.find("TTree '") != std::string::npos &&
        msg.find("not found") != std::string::npos)
        return true;
    if (msg.find("tree name is null or empty") != std::string::npos)
        return true;
    if (msg.find("is not a TTree") != std::string::npos)
        return false;
    if (msg.find("cannot open") != std::string::npos ||
        msg.find("Cannot open") != std::string::npos ||
        msg.find("failed to open") != std::string::npos ||
        msg.find("Failed to open") != std::string::npos)
        return false;
    if (msg.find("TTree") != std::string::npos)
        return true;
    if (msg.find("tree") == std::string::npos)
        return false;
    return msg.find("not found") != std::string::npos ||
           msg.find("Not found") != std::string::npos ||
           msg.find("no such") != std::string::npos ||
           msg.find("No such") != std::string::npos ||
           msg.find("does not exist") != std::string::npos ||
           msg.find("missing") != std::string::npos ||
           msg.find("Missing") != std::string::npos;
}

}  // namespace

double computeFileBatchIntegrals(
    const BatchIntegralCtx& ctx,
    const std::string& file_key,
    const torch::Tensor& ev_center,
    const std::vector<torch::Tensor>& ev_perturbed_p,
    const std::vector<torch::Tensor>& ev_perturbed_m,
    double* out_partial,
    double* out_scattering,
    double* out_square,
    double* out_p_partial,
    double* out_p_scattering,
    double* out_m_partial,
    double* out_m_scattering,
    int npartials)
{
        ctpwa::rootio::RootIOOperationScope rootio_scope;
        const auto& data_files = (*ctx.data_files);
        TORCH_CHECK(data_files.count(file_key) > 0,
            std::string("No data file '") + file_key + "' in config");

        std::vector<std::string> particles_names;
        for (const auto& p : (*ctx.particles)) particles_names.push_back(p.name);

        // 每事件行数必须与读取器 readMomentaFromDat 一致：那边用
        // particleNames.size()（= 传进去的 data_order 大小）作为"每事件行数"。
        // 旧实现用 lines / (*ctx.particles).size()——Particles 含初态时口径不一致
        // （本例 4 vs 3），只会覆盖 data_order/Particles 比例的行，静默少算
        // （issue #3 ②）。
        const auto& data_order = (*ctx.data_order);
        const int ev_lines = data_order.empty() ? (int)(*ctx.particles).size()
                                               : (int)data_order.size();
        const auto& fileinfo = data_files.at(file_key);
        TORCH_CHECK(fileinfo.size() >= 2, "[", file_key, "] 需要 [类型, 文件] 两项");
        const std::string file_type = fileinfo[0];
        const std::string file = fileinfo[1];
        const bool is_root_input = (file_type == "ROOT" || file_type == "root");
        // ROOT 输入：reader 在本函数栈上存活（RAII 关闭），供 entries/分块四动量/
        // 同一文件树的权重读取复用；不跨顶层调用缓存（见 rootio 设计 §5.3）。
        ctpwa::rootio::Reader root_reader;
        int total_events = 0;
        if (is_root_input) {
            // ROOT 输入: 事例数 = TTree 的 entries（变量分支约定与
            // readMomentaFromDat 一致: [ROOT, 文件, TTree, (分支名...)]）
            TORCH_CHECK(fileinfo.size() >= 3,
                "[", file_key, "] ROOT 输入需要 TTree 名: [ROOT, 文件, TTree]");
            try {
                root_reader.open(file, fileinfo[2]);
            } catch (const std::exception& e) {
                const std::string what = e.what();
                if (rootioErrorIsMissingTree(what)) {
                    TORCH_CHECK(false, "[", file_key, "] ROOT 文件 ", file,
                        " 里找不到 TTree ", fileinfo[2], ": ", what);
                }
                TORCH_CHECK(false, "[", file_key, "] 打不开 ROOT 文件 ", file,
                    ": ", what);
            }
            try {
                total_events = (int)root_reader.entries();
            } catch (const std::exception& e) {
                TORCH_CHECK(false, "[", file_key, "] 读取 ROOT 文件 ", file,
                    " 的 TTree ", fileinfo[2], " entries 失败: ", e.what());
            }
        } else {
            std::ifstream f(file);
            std::string line;
            int lines = 0;
            while (std::getline(f, line)) if (!line.empty()) ++lines;
            TORCH_CHECK(ev_lines > 0 && lines % ev_lines == 0,
                "[", file_key, "] 行数 ", lines, " 不是每事件行数 ", ev_lines,
                " 的整数倍（config 的 Data.order / Particles 与文件不匹配）");
            total_events = lines / ev_lines;
        }
        if (std::getenv("CTPWA_VERBOSE"))
            std::cout << file_key << ": " << total_events << " events" << std::endl;
        // 调用方按接口约定预零所有输出。空样本直接返回，避免为 0 个事件
        // 分配整套 batch workspace，也避免常数权重展开后被误判为 Σw=0。
        if (total_events == 0) return 0.0;

        // 逐事件权重（可选）: <file_key>_weights
        std::vector<double> h_weights;
        double weight_sum = static_cast<double>(total_events);
        const std::string weights_key = file_key + "_weights";
        if (data_files.count(weights_key) > 0) {
            const auto& weights_info = data_files.at(weights_key);
            // 权重与数据是同一 ROOT 文件/树时复用已打开的 reader；否则由
            // readWeightValuesFromFile 自行本地打开（如 .dat 数据 + ROOT 权重，
            // 或不同文件/树）。字符串比较未规范化路径，不等时只损失一次打开开销。
            const bool reuse_reader =
                is_root_input && weights_info.size() >= 4 &&
                (weights_info[0] == "ROOT" || weights_info[0] == "root") &&
                weights_info[1] == fileinfo[1] &&
                weights_info[2] == fileinfo[2];
            h_weights = readWeightValuesFromFile(weights_info, total_events,
                reuse_reader ? &root_reader : nullptr);
            TORCH_CHECK(h_weights.size() == static_cast<size_t>(total_events),
                "[", weights_key, "] 权重数 ", h_weights.size(),
                " 与 [", file_key, "] 事件数 ", total_events, " 不一致");
            weight_sum = 0.0;
            int n_neg = 0;
            for (double w : h_weights) {
                TORCH_CHECK(std::isfinite(w), "[", weights_key, "] 含非有限权重");
                if (w < 0.0) ++n_neg;
                weight_sum += w;
            }
            TORCH_CHECK(weight_sum > 0.0,
                "[", weights_key, "] Σw = ", weight_sum, " ≤ 0, 无法归一化");
            std::cout << "[" << weights_key << "] Σw = " << weight_sum
                      << " (N = " << total_events << ")" << std::endl;
            if (n_neg > 0)
                std::cerr << "Warning: [" << weights_key << "] 含 " << n_neg
                          << " 个负权重（计入 Σw = " << weight_sum << "）" << std::endl;
        }

        // 真值积分的 θ：本路径重建振幅用的是配置粒子对象（m0/Γ0 = 配置初值），
        // 所以必须把当前自由参数显式带进去（见 calculateAmplitudes 的 theta_override）。
        const std::vector<double> h_theta = ctx.current_theta_host();
        const double* d_theta = h_theta.empty() ? nullptr : h_theta.data();
        if (!h_theta.empty() && std::getenv("CTPWA_DEBUG_THETA") != nullptr)
            std::cout << "[" << file_key << "] theta override (n_free="
                      << h_theta.size() << ")" << std::endl;

        // Batched accumulation：chunk 大小来自 FitExecutionPlan::batch_scan_events
        // （由 analysis 经 ctx.batch_size 传入；CTPWA_TRUTH_BATCH 已在
        // buildFitExecutionPlan 构造期读取，本层不再读 env / 查空闲显存）。
        // ctx.batch_size==0（非 analysis 调用方）回退 100000（原静态默认值）。
        const int batch_size = ctx.batch_size > 0 ? ctx.batch_size : 100000;
        if (std::getenv("CTPWA_VERBOSE"))
            std::cout << "[" << file_key << "] batch_size = " << batch_size
                      << " (plan batch_scan_events)" << std::endl;
        auto saved_ev = (*ctx.events_offsets), saved_amp = (*ctx.amp_offsets);
        // 批扫描会临时改写 (*ctx.events_offsets)/(*ctx.amp_offsets)；任何异常（文件缺失、
        // cudaMalloc 失败、kernel 报错）都必须还原，否则 analysis 对象后续的
        // getNLL/writeResult 会拿批偏移去索引驻留表。
        auto offset_guard = makeScopeExit([&]() {
            (*ctx.events_offsets) = saved_ev;
            (*ctx.amp_offsets) = saved_amp;
            ctpwa::ensure_device(ctx.primary_dev);
        });
        // 旧实现在 computeBranchingFractions 内每次调用都 cudaMalloc/cudaFree
        // 两个大缓冲（ngls×1e5×npolar×16B ≈ 139 MB）：15M 事件的 truth = 150 batch
        // × (1+2·n_free) 次调用 → 上千次大块 alloc/free → 碎片化 → 分配失败
        // → nullptr 进 kernel → illegal memory access（issue #3 ①）。
        auto memprobe = [&](const char* tag, int start) {
            if (std::getenv("CTPWA_MEMPROBE") == nullptr) return;
            size_t mf = 0, mt = 0;
            // Phase 2C（P2C.3）：统一走后端查询原语；仅 memprobe 诊断打印，查询
            // 失败时标注"未知"（不参与分配/分块决策，也不回退 total）。
            if (ctpwa::query_device_memory(ctx.primary_dev, &mf, &mt))
                printf("[memprobe] %-22s start=%7d free=%.1f MiB\n", tag, start,
                       (double)mf / 1048576.0);
            else
                printf("[memprobe] %-22s start=%7d free=未知(query_device_memory 失败)\n",
                       tag, start);
        };
        memprobe("enter", -1);
        const size_t ws_cplx = (size_t)batch_size * (size_t)std::max(1, ctx.n_polar);
        const size_t ws_mat  = (size_t)std::max(1, ctx.n_amplitudes) * ws_cplx;
        // Phase 2C 复审加固：workspace 由 DevBuffer 统一 RAII 持有（构造即分配、
        // 析构即释放）；分配到一半失败（OOM）/后续 kernel 抛异常时，已分配的缓冲
        // 由 vector 析构自动回收，不再依赖手写 ws_guard。数值/尺寸不变。
        std::vector<ctpwa::DevBuffer<ctComplex>> ws_complex_buf(ctx.n_gpus);
        std::vector<ctpwa::DevBuffer<ctComplex>> ws_matrix_buf(ctx.n_gpus);
        std::vector<ctpwa::DevBuffer<ctComplex>> ws_upcast_buf(ctx.n_gpus);
        std::vector<ctpwa::DevBuffer<double>> ws_weights_buf(ctx.n_gpus);
        // 传给 computeTruthIntegrals 的裸指针视图（不含所有权）。
        std::vector<ctComplex*> ws_complex(ctx.n_gpus, nullptr);
        std::vector<ctComplex*> ws_matrix(ctx.n_gpus, nullptr);
        std::vector<ctComplex*> ws_upcast(ctx.n_gpus, nullptr);
        std::vector<double*> ws_weights(ctx.n_gpus, nullptr);   // 仅加权时分配
        const bool need_upcast = ctx.float_amps && !ctIsFloatComplex;
        const bool need_weights = !h_weights.empty();
        // 当前批的 A 表；异常（kernel 报错等）时也要释放。
        MultiGpuStorage<ctComplex> d_batch_amps;
        auto batch_guard = makeScopeExit([&]() {
            d_batch_amps.clear();
            ctpwa::ensure_device(ctx.primary_dev);
        });
        for (int g = 0; g < ctx.n_gpus; ++g) {
            ws_complex_buf[g].allocate(g, ws_cplx);
            TORCH_CHECK(static_cast<bool>(ws_complex_buf[g]),
                "[", file_key, "] workspace 分配失败 (", ws_cplx * sizeof(ctComplex), " B)");
            ws_matrix_buf[g].allocate(g, ws_mat);
            TORCH_CHECK(static_cast<bool>(ws_matrix_buf[g]),
                "[", file_key, "] workspace 分配失败 (", ws_mat * sizeof(ctComplex), " B)");
            if (need_upcast) {
                ws_upcast_buf[g].allocate(g, ws_mat);
                TORCH_CHECK(static_cast<bool>(ws_upcast_buf[g]),
                    "[", file_key, "] upcast workspace 分配失败 (",
                    ws_mat * sizeof(ctComplex), " B)");
            }
            if (need_weights) {
                ws_weights_buf[g].allocate(g, (size_t)batch_size);
                TORCH_CHECK(static_cast<bool>(ws_weights_buf[g]),
                    "[", file_key, "_weights] workspace 分配失败 (",
                    batch_size * sizeof(double), " B)");
            }
            ws_complex[g] = ws_complex_buf[g].data();
            ws_matrix[g] = ws_matrix_buf[g].data();
            ws_upcast[g] = need_upcast ? ws_upcast_buf[g].data() : nullptr;
            ws_weights[g] = need_weights ? ws_weights_buf[g].data() : nullptr;
        }
        // Phase 2C 复审加固：按 GPU 记录本次实际 workspace 峰值（给 analysis 的
        // ledger region scan_workspace 对账；取历次 max；不参与分配/分块决策）。
        // 口径 = ws_complex + ws_matrix + (upcast?) + (weights?) 同时存活字节，
        // 与 FitExecutionPlan 的 scan_workspace 公式逐项对应（weights 按实际有无
        // 计入，<= 计划的保守上界）。theta_dev 由调用方 computeFileBatchIntegralsAtTheta
        // 单独加到 primary 峰值（计划 primary scan_workspace 含 n_theta*8）。
        if (ctx.workspace_peak_bytes != nullptr) {
            std::vector<std::size_t>& peak = *ctx.workspace_peak_bytes;
            if (peak.size() < static_cast<std::size_t>(ctx.n_gpus))
                peak.resize(static_cast<std::size_t>(ctx.n_gpus), 0);
            for (int g = 0; g < ctx.n_gpus; ++g) {
                const std::size_t bytes =
                    ws_complex_buf[g].bytes() + ws_matrix_buf[g].bytes() +
                    ws_upcast_buf[g].bytes() + ws_weights_buf[g].bytes();
                if (bytes > peak[static_cast<std::size_t>(g)])
                    peak[static_cast<std::size_t>(g)] = bytes;
            }
        }

        for (int start = 0; start < total_events; start += batch_size) {
            int n_batch = std::min(batch_size, total_events - start);

            auto Vp4_batch = readMomentaFromDat(data_files.at(file_key),
                data_order, particles_names, n_batch, start,
                is_root_input ? &root_reader : nullptr);

            // Split across GPUs. 尾批/小样本可能少于 GPU 数：只给有事件的
            // GPU 建 map，AmpCasDecay::computeSLAmps 不允许空 map。正常大批次
            // active_gpus==ctx.n_gpus，数据划分、workspace 和热循环完全不变。
            const int active_gpus = std::min(ctx.n_gpus, n_batch);
            std::vector<int> batch_ev_per_gpu(active_gpus, 0);
            int base_b = n_batch / active_gpus, rem_b = n_batch % active_gpus;
            for (int g = 0; g < active_gpus; ++g)
                batch_ev_per_gpu[g] = base_b + (g < rem_b ? 1 : 0);

            std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_tpg(active_gpus);
            int ev_off = 0;
            for (int g = 0; g < active_gpus; ++g) {
                int nev = batch_ev_per_gpu[g];
                for (const auto& [k, v] : Vp4_batch)
                    Vp4_tpg[g][k].assign(v.begin() + ev_off, v.begin() + ev_off + nev);
                ev_off += nev;
            }

            std::vector<std::vector<int>> t_ev_off(active_gpus), t_amp_off(active_gpus);
            for (int g = 0; g < active_gpus; ++g) {
                int nev = batch_ev_per_gpu[g];
                t_ev_off[g] = {0, nev};
                t_amp_off[g] = {0, nev * ctx.n_polar * ctx.n_amplitudes};
            }
            // 每 GPU 一段连续权重，切分口径与 batch_ev_per_gpu / Vp4_tpg 一致
            if (!h_weights.empty()) {
                int ev_off_w = 0;
                for (int g = 0; g < active_gpus; ++g) {
                    int nev = batch_ev_per_gpu[g];
                    ctpwa::ensure_device(g);
                    TORCH_CHECK(cudaMemcpy(ws_weights[g],
                            h_weights.data() + start + ev_off_w,
                            nev * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess,
                        "[", weights_key, "] cudaMemcpy 失败 (start=", start,
                        ", gpu=", g, ", n=", nev, ")");
                    ev_off_w += nev;
                }
            }

            (*ctx.events_offsets) = t_ev_off; (*ctx.amp_offsets) = t_amp_off;
            d_batch_amps = ctx.calculate_amplitudes(Vp4_tpg, active_gpus, d_theta);
            memprobe("after-amps", start);

            // Center (+ square)
            computeTruthIntegrals(ev_center, d_batch_amps.data(), batch_ev_per_gpu,
                out_partial, out_scattering, out_square, npartials,
                ws_complex, ws_matrix, ws_upcast, ws_weights,
                (*ctx.n_slvectors), ctx.float_amps, ctx.n_polar, ctx.n_amplitudes,
                ctx.primary_dev);

            // Jacobian perturbations (reuse same batch amplitudes)
            if (out_p_partial != nullptr) {
                for (int j = 0; j < (int)ev_perturbed_p.size(); ++j) {
                    computeTruthIntegrals(ev_perturbed_p[j], d_batch_amps.data(), batch_ev_per_gpu,
                        out_p_partial + j * npartials,
                        out_p_scattering + j * npartials * npartials, nullptr, npartials,
                        ws_complex, ws_matrix, ws_upcast, ws_weights,
                (*ctx.n_slvectors), ctx.float_amps, ctx.n_polar, ctx.n_amplitudes,
                ctx.primary_dev);
                    computeTruthIntegrals(ev_perturbed_m[j], d_batch_amps.data(), batch_ev_per_gpu,
                        out_m_partial + j * npartials,
                        out_m_scattering + j * npartials * npartials, nullptr, npartials,
                        ws_complex, ws_matrix, ws_upcast, ws_weights,
                (*ctx.n_slvectors), ctx.float_amps, ctx.n_polar, ctx.n_amplitudes,
                ctx.primary_dev);
                }
            }

            memprobe("after-integrals", start);
            // Free batch amplitudes
            d_batch_amps.clear();
            memprobe("after-amp-free", start);
        }
        // 统一释放 workspace（单次分配 → 单次释放；DevBuffer 析构也会兜底）。
        // 显式 reset 以保持 memprobe 的 "after ws free" 观测点语义。
        for (int g = 0; g < ctx.n_gpus; ++g) {
            ws_complex_buf[g].reset();
            ws_matrix_buf[g].reset();
            ws_upcast_buf[g].reset();
            ws_weights_buf[g].reset();
        }
        ctpwa::ensure_device(ctx.primary_dev);
        memprobe("exit(after ws free)", -1);
        (*ctx.events_offsets) = saved_ev; (*ctx.amp_offsets) = saved_amp;
        ctpwa::ensure_device(ctx.primary_dev);   // 恢复主设备（内部多 GPU 循环后 raw 停在最后卡）
        return weight_sum;
    
}

}  // namespace ctpwa
