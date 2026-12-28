// src/Initialize.cu — analysis 的初始化与强度原语（M2 / Phase 2B 状态与 Phase 2C 计划接入）
//
// Phase 2B（P2B.1–P2B.3/P2B.7）后：
//   * 数据侧（四动量/权重/Σw/resident 布局/几何）归不可变 EventData（EventDataBuilder）；
//   * 常驻 A / phsp Gram / θ 归 AnalysisState（ensureAmplitudes/ensureGram 唯一入口）；
//   * 模型只在 analysis 独占的 fit runtime（makeFitRuntime）里展开一次；
//   * getIntensity 改走 fit runtime 的独立 batch 上下文（不碰 state/EventData layout）。
//
// Phase 2C（P2C.2/P2C.4；INV-05）后：
//   * 初始化顺序：事件分卡（splitEventsAcrossGpus）→ 先建 EventData → 由 EventData
//     构造 RuntimeEventLayout → RuntimeBuilder(program) → buildFitExecutionPlan →
//     DeviceManager 预检（checkCapacity(plan)）→ makeFitRuntime(plan) → 按计划分配
//     resident A / Gram（ExecutionPlanApply）→ 物化/构建 → AnalysisState::adoptCaches；
//     预检中“已知容量不足”仅提示并继续（预算为保守上界，真不足会在分配处报错）；
//     容量未知/查询失败/设备不可用或缺失仍显式报错；
//   * 所有尺寸/分块/放置/预算来自 FitExecutionPlan（ExecutionPlan.cu 唯一派生）；
//     analysis 不另算布局公式、不查空闲显存；MemoryLedger 记录实际分配并 verify；
//   * Phase 2B TEMPORARY 的 FitAllocationAdapter / MemoryLayout 已删除。
#include <Analysis.h>
#include <EventCounts.h>
#include <PhspGramBuild.h>

#include <cmath>
#include <cstring>
#include <fstream>

namespace {

// 必需动量文件的显式存在性检查（ConfigParser 阶段只解析路径，不读数据文件；
// 这里在运行期读取前 fail-fast，避免缺失文件被当成 0 事例继续跑）。
void requireMomentaFile(const std::vector<std::string>& spec, const char* what)
{
    if (spec.size() < 2 || spec[1].empty()) {
        throw std::runtime_error(
            std::string("analysis: Data.") + what + " file spec is missing or invalid");
    }
    std::ifstream probe(spec[1]);
    if (!probe.is_open()) {
        throw std::runtime_error(
            std::string("analysis: cannot open ") + what + " file \"" + spec[1] + "\"");
    }
}

}  // namespace

void analysis::initialize(std::string config_file)
{

        // 读取配置文件
        std::cout << "Reading config file: " << config_file << std::endl;
        std::cout << "Particles: " << config_parser_.getParticles().size()
            << std::endl;
        std::cout << "Decay chains: " << config_parser_.getDecayChains().size()
            << std::endl;
        std::cout << "Resonances: " << config_parser_.getResonances().size()
            << std::endl;
        std::cout << "Constraints: " << config_parser_.getConstraints().size()
            << std::endl;

        // 主设备统一固定为 cuda:0。phsp Gram、耦合表和统一参数向量都先放在主卡，
        // 再显式复制到其他卡；不能继承前一个多卡调用残留的 current device=1，
        // 否则后续 make_params(cuda:0) 与主卡定义冲突。
        primary_dev_ = 0;
        ctpwa::ensure_device(primary_dev_);
        params_.setPrimaryDevice(primary_dev_);

        // 初始化粒子信息
        initializeParticles();
        // 初始化极化状态 → 只读几何（AmplitudeLayout）
        ctpwa::AmplitudeLayout geometry;
        initializePolarization(geometry);
        // 初始化衰变链（静态模型/参数计划；模型展开在 runtime 内唯一）
        initializeDecayChains(geometry);

        // 获取配置信息
        const auto& data_files = config_parser_.getDataFiles();
        const auto& data_order = config_parser_.getDataOrder();
        if (data_order.empty()) {
            throw std::runtime_error("analysis: Data.order is empty (required)");
        }
        if (data_files.find("data") == data_files.end()) {
            throw std::runtime_error("analysis: Data.data is required");
        }
        if (data_files.find("phsp") == data_files.end()) {
            throw std::runtime_error("analysis: Data.phsp is required");
        }
        requireMomentaFile(data_files.at("data"), "data");
        requireMomentaFile(data_files.at("phsp"), "phsp");
        if (data_files.count("bkg") > 0)
            requireMomentaFile(data_files.at("bkg"), "bkg");

        legends_ = config_parser_.getLegends();

        std::vector<std::string> particles_names;
        for (const auto& particle : particles_)
        {
            particles_names.push_back(particle.name);
        }
        std::vector<int> init_events;
        init_events.clear();

        std::vector<std::map<std::string, std::vector<LorentzVector>>> Vp4_to_merge;

        // 计算相空间振幅
        std::cout << "Reading phase space samples..." << std::endl;
        auto Vp4_phsp = readMomentaFromDat(data_files.at("phsp"), data_order, particles_names);
        std::cout << "events: " << Vp4_phsp.begin()->second.size() << std::endl;
        init_events.push_back(Vp4_phsp.begin()->second.size());
        Vp4_to_merge.push_back(Vp4_phsp);

        // 计算数据振幅
        std::cout << "Reading data samples..." << std::endl;
        auto Vp4_data = readMomentaFromDat(data_files.at("data"), data_order, particles_names);
        std::cout << "events: " << Vp4_data.begin()->second.size() << std::endl;
        init_events.push_back(Vp4_data.begin()->second.size());
        Vp4_to_merge.push_back(Vp4_data);

        // 计算本底振幅
        if (data_files.count("bkg") > 0)
        {
            std::cout << "Reading background samples..." << std::endl;
            auto Vp4_bkg = readMomentaFromDat(data_files.at("bkg"), data_order, particles_names);
            std::cout << "events: " << Vp4_bkg.begin()->second.size() << std::endl;
            init_events.push_back(Vp4_bkg.begin()->second.size());
            Vp4_to_merge.push_back(Vp4_bkg);
        }

        // 设备检测：枚举 GPU 属性/显存，替换散落的 cudaGetDeviceCount
        device_mgr_.detect();
        const int n_gpus = device_mgr_.numDevices();
        if (n_gpus == 0) {
            std::cerr << "ERROR: 无可用 CUDA 设备。ctpwa 当前仅支持 GPU 计算"
                         "（CPU 后端尚未实现），无法继续。" << std::endl;
            throw std::runtime_error("no CUDA devices available");
        }

        // 精度解析（运行期档位; .so 编译 double 为默认产物）:
        //   precision:double → PrecMode::Double 全 double（16B 全表 + double 计算）
        //   precision:hybrid / auto（缺省）→ float-A 混合: A 存 float2(8B),
        //     核心计算仍 double（NLL 相对 double 漂移 ~1e-8）——大统计量默认省显存
        //   precision:float   → PrecMode::Float 全 float 档（double .so 上 A/dF 均
        //     float2；原生 float .so 上同档）
        //   .so 编译 float:  precision:float/hybrid/auto → 原生 float 行为;
        //                    precision:double → 报错（float .so 无法提精度）
        //
        // M2/2B：同一套映射写入 geometry.float_amps / d_f_float；M2/2C 起由
        // buildFitExecutionPlan 用同一 resolveRuntimeSpec 解析并回填 plan.resolved，
        // 随后与这里的期望逐项校验。
        std::string req = config_parser_.getPrecision();
        bool float_amps = false;
        bool d_f_float = false;
        {
            if (req != "auto" && req != "hybrid" && req != "float" && req != "double") {
                std::cerr << "ERROR: 配置 precision=\"" << req
                          << "\" 无效（仅支持 auto | hybrid | float | double）" << std::endl;
                throw std::runtime_error("invalid precision in config");
            }
            const bool double_so = std::string(PRECISION_NAME) == "double";
            fit_state_.prec_mode = PrecMode::Double;
#if defined(CTPWA_BACKEND_CPU)
            // CPU 后端固定全 double：float2 档位的意义是省显存，RAM 上不需要，
            // 而且能直接砍掉 9 个 float2 专用 kernel（见 doc/cpu-backend-plan.md §1.3）。
            // 配置里的 precision 仍照收，只是全部映射到 double。
            if (req != "double") {
                std::cerr << "[ctpwa] CPU 后端：precision=" << req
                          << " 已按 double 运行（float 档位仅用于省显存）" << std::endl;
            }
            fit_state_.prec_mode = PrecMode::Double;
            float_amps = false;
            d_f_float = false;
#else
            if (req == "double") {
                if (!double_so) {
                    std::cerr << "ERROR: 配置文件请求 precision=double，但当前 .so 编译为 float；"
                                 "请用默认编译（double）重新 build_ext。float .so 仅供大统计量省显存。"
                              << std::endl;
                    throw std::runtime_error("double requested on float build");
                }
                // 全 double：A 16B / dF double
            } else if (!double_so) {
                // float .so: float/hybrid/auto 均原生 float（编译期已定），档位记 Float
                fit_state_.prec_mode = PrecMode::Float;
                float_amps = true;
                d_f_float = true;
            } else if (req == "float") {
                // double .so 上的"全 float 档"：A 存 float2、dF 也存 float2
                fit_state_.prec_mode = PrecMode::Float;
                float_amps = true;
                d_f_float = true;
            } else {
                // double .so 上 hybrid / auto: A float2 + double 核心（默认体验）
                fit_state_.prec_mode = PrecMode::Double;
                float_amps = true;
                d_f_float = false;
            }
#endif  // CTPWA_BACKEND_CPU
            geometry.float_amps = float_amps;
        }
        // 运行时存储档位（打印在 DeviceManager 的 complex 编译精度行之后）:
        //   auto/hybrid: A float2(8B) + dF double2(16B) + double 核心
        //   float:       A/dF float2(8B) + float 核心（Hessian 走 double 上转）
        //   double:      全 double2(16B)
        {
            const char* a_st = float_amps ? "float2 (8B)" : "double2 (16B)";
            const char* d_st = d_f_float ? "float2 (8B)" : "double2 (16B)";
            const char* core =
                (fit_state_.prec_mode == PrecMode::Float) ? "float" : "double";
            std::string note = std::string("A ") + a_st + " | dF " + d_st +
                               " | 核心 " + core + " (precision: " + req + ")";
            device_mgr_.setStorageNote(note);
        }

        // ---- 冻结的参数计划（模型只展开一次；FREEPARAMS/VSPACE 已由 DecayInfo 派生）----
        const auto& plan = decay_info_.parameterPlan(fit_state_.frozen_fit_mode);

        // ---- Constraints.free_phsp_amplitudes: phsp 流式（不驻留）模式判定 ----
        // 仅当所有共振态都没有 free 参数（质量/宽度全固定）时生效；
        // fix_var 只会移除、不会新增自由参数，故 config 层判定是保守且安全的。
        // 必须在 EventData 之前确定：EventData 按 streaming 计算 resident amp_offsets。
        bool phsp_streamed = config_parser_.getFreePhspAmplitudes();
        if (phsp_streamed) {
            bool any_free_declared = false;
            for (const auto& [rname, rc] : config_parser_.getResonances()) {
                (void)rname;
                if (!rc.free.empty()) { any_free_declared = true; break; }
            }
            if (any_free_declared) {
                std::cerr << "WARNING: Constraints.free_phsp_amplitudes 需要所有共振态"
                             "质量/宽度固定（free 为空）；检测到 free 参数，开关被忽略"
                             "（phsp 保持驻留）。" << std::endl;
                phsp_streamed = false;
            }
        }
        geometry.phsp_freed = phsp_streamed;
        if (phsp_streamed && plan.nTheta() > 0) {
            throw std::runtime_error(
                "free_phsp_amplitudes 与自由共振态参数检测不一致"
                "（不应发生：free 参数只来自 Resonances.free）");
        }

        // ---- 事件分卡（均分规则集中在 ExecutionPlan.cu::splitEventsAcrossGpus）----
        std::vector<std::vector<int>> events = initializeMultiGPUs(init_events);
        if (static_cast<int>(events.size()) != n_gpus) {
            throw std::runtime_error(
                "analysis: event split produced " + std::to_string(events.size()) +
                " GPU rows, expected " + std::to_string(n_gpus));
        }

        // ---- 构造不可变 EventData（四动量 + 权重所有权 + Σw + resident 布局）----
        // 权重在 A 物化前读取；EventDataBuilder 接管所有权（build 失败时 builder
        // 析构负责释放，避免异常路径泄漏）。
        {
            std::vector<double*> w_data;
            std::vector<double*> w_phsp;
            std::vector<double*> w_bkg;
            try {
                if (data_files.count("data_weights") > 0) {
                    std::vector<int> data_events_per_gpu;
                    for (size_t i = 0; i < events.size(); ++i)
                        data_events_per_gpu.push_back(events[i][1]);
                    w_data = readWeightsFromFile(data_files.at("data_weights"),
                                                 data_events_per_gpu);
                } else {
                    w_data = ctpwa::absentWeights(events.size());
                }
                if (data_files.count("phsp_weights") > 0) {
                    std::vector<int> phsp_events_per_gpu;
                    for (size_t i = 0; i < events.size(); ++i)
                        phsp_events_per_gpu.push_back(events[i][0]);
                    w_phsp = readWeightsFromFile(data_files.at("phsp_weights"),
                                                 phsp_events_per_gpu);
                } else {
                    for (size_t i = 0; i < events.size(); ++i) w_phsp.push_back(nullptr);
                }
                if (data_files.count("bkg_weights") > 0 && data_files.count("bkg") > 0) {
                    std::vector<int> bkg_events_per_gpu;
                    for (size_t i = 0; i < events.size(); ++i)
                        bkg_events_per_gpu.push_back(events[i][2]);
                    w_bkg = readWeightsFromFile(data_files.at("bkg_weights"),
                                                bkg_events_per_gpu);
                } else {
                    w_bkg = ctpwa::absentWeights(events.size());
                }
            } catch (...) {
                auto free_ptrs = [](std::vector<double*>& v) {
                    for (size_t g = 0; g < v.size(); ++g) {
                        if (!v[g]) continue;
                        ctpwa::ensure_device(static_cast<int>(g));
                        ctpwa::dealloc(v[g]);
                    }
                    v.clear();
                };
                free_ptrs(w_data);
                free_ptrs(w_phsp);
                free_ptrs(w_bkg);
                throw;
            }
            // 合并各类样本 → 每卡全量四动量（含 phsp 全样本；流式模式也保留）。
            auto Vp4_all = mergeMaps(Vp4_to_merge, events);
            Vp4_to_merge.clear();
            ctpwa::EventDataBuilder ed_builder(config_parser_);
            ed_builder.setLayout(geometry, events);
            ed_builder.setWeights(std::move(w_data), std::move(w_phsp), std::move(w_bkg));
            ed_builder.setMomenta(std::move(Vp4_all));
            event_data_ = ed_builder.build();
        }

        // ---- RuntimeEventLayout：由 EventData 的 resident 布局构造（唯一来源）----
        ctpwa::RuntimeEventLayout layout;
        layout.events = event_data_.events();
        layout.events_offsets = event_data_.eventsOffsets();
        layout.amp_offsets = event_data_.ampOffsets();
        layout.n_gpus = event_data_.nGpus();
        if (layout.n_gpus != n_gpus || static_cast<int>(layout.events.size()) != n_gpus) {
            throw std::runtime_error(
                "analysis: EventData layout GPU count mismatch (event_data=" +
                std::to_string(layout.n_gpus) + ", expected=" +
                std::to_string(n_gpus) + ")");
        }

        // ---- Fit/Resident ExecutionPlan（唯一尺寸/布局来源）----
        // 模型在此构建一次（AmpProgram 不可变；runtime 随后从同一 builder 创建）。
        {
            ctpwa::RuntimeBuilder builder(decay_info_, plan);
            const ctpwa::AmpProgram& prog = builder.program();

            ctpwa::RuntimePrecision req_precision = ctpwa::RuntimePrecision::AUTO;
            if (!ctpwa::runtimePrecisionFromString(req, &req_precision)) {
                throw std::runtime_error(
                    "analysis: invalid precision in config (internal): " + req);
            }
            ctpwa::RuntimeSpec fit_spec;
            fit_spec.backend = ctpwa::RuntimeBackend::AUTO;
            fit_spec.precision = req_precision;
            fit_spec.device = primary_dev_;
            fit_spec.n_gpus = n_gpus;
            fit_spec.mode = ctpwa::RuntimeMode::FitResident;
            fit_spec.streaming = phsp_streamed;
            fit_spec.event_layout = layout;

            fit_plan_ = ctpwa::buildFitExecutionPlan(fit_spec, prog, layout);
            TORCH_CHECK(fit_plan_.n_gpus == n_gpus &&
                            fit_plan_.n_amplitudes == geometry.n_amplitudes &&
                            fit_plan_.n_polar == geometry.n_polar &&
                            fit_plan_.n_theta == plan.nTheta(),
                "analysis: FitExecutionPlan geometry mismatch (n_gpus=",
                fit_plan_.n_gpus, ", n_amplitudes=", fit_plan_.n_amplitudes,
                ", n_polar=", fit_plan_.n_polar, ", n_theta=", fit_plan_.n_theta,
                ")");
            TORCH_CHECK(fit_plan_.phsp_freed == phsp_streamed,
                "analysis: FitExecutionPlan streaming mismatch (plan=",
                fit_plan_.phsp_freed, ", expected=", phsp_streamed, ")");
            TORCH_CHECK(fit_plan_.resolved.float_amps == float_amps &&
                            fit_plan_.resolved.d_f_float == d_f_float,
                "analysis: FitExecutionPlan resolved precision mismatch (resolved "
                "float_amps=", fit_plan_.resolved.float_amps, ", d_f_float=",
                fit_plan_.resolved.d_f_float, ", expected float_amps=", float_amps,
                ", d_f_float=", d_f_float, ", precision=", req, ")");
            memory_ledger_.reset(fit_plan_);
            // Phase 2C 复审加固：各路径实际工作区峰值记账向量按 GPU 初始化为 0
            // （随后由 Gram 构建 / Hessian / 写出 / 批扫描写入者取 max 更新；
            // release 时清空）。未执行路径保持 0 → ledger region 记录 0 且
            // verify 0 <= budget。
            const std::size_t n_plan_gpus = static_cast<std::size_t>(fit_plan_.n_gpus);
            output_full_peak_bytes_.assign(n_plan_gpus, 0);
            gram_workspace_peak_bytes_.assign(n_plan_gpus, 0);
            hessian_transient_peak_bytes_.assign(n_plan_gpus, 0);
            scan_workspace_peak_bytes_.assign(n_plan_gpus, 0);
            batch_a_peak_bytes_.assign(n_plan_gpus, 0);

            // ---- 内存预检（B3）：用 plan per-GPU total 对比空闲显存；查询失败显式 FAIL ----
            {
                auto cap = device_mgr_.checkCapacity(fit_plan_);
                // 预检后打印设备列表（含每 GPU 预计占用）
                device_mgr_.print();
                if (cap.overall == DeviceManager::CapacityStatus::FAIL) {
                    // 已知容量不足（free 查询成功且 need > free）：默认按提醒继续。
                    // 预算是保守上界，实际可能装得下；若实际显存不足，后续分配会
                    // 显式失败。容量未知/查询失败/设备不可用或缺失仍为致命错误。
                    const bool skip_requested =
                        std::getenv("CTPWA_SKIP_MEM_CHECK") != nullptr;
                    const bool known_insufficient =
                        cap.capacity_known && cap.skip_allowed &&
                        capacity_skip_allowed(cap);
                    const int fd = cap.failing_device;
                    const ctpwa::GpuMemoryPlan* fd_plan =
                        (fd >= 0 && static_cast<std::size_t>(fd) < fit_plan_.per_gpu.size())
                            ? &fit_plan_.per_gpu[static_cast<std::size_t>(fd)]
                            : nullptr;
                    const std::size_t fd_total =
                        fd_plan ? fd_plan->precheck_peak_bytes() : 0u;
                    const int fd_events = fd_plan ? fd_plan->n_resident : 0;
                    std::cerr << (known_insufficient ? "WARNING" : "ERROR")
                              << ": 内存预检未通过——GPU " << fd
                              << " 无法承载数据: " << cap.failing_buffer
                              << " 预检峰值 " << fd_total / 1048576.0
                              << " MiB，可用 " << cap.available_bytes / 1048576.0
                              << " MiB（事件数 " << fd_events
                              << "）。请减少事件数或使用多 GPU。"
                              << (known_insufficient
                                      ? " 已知容量不足，按提醒继续运行；"
                                        "若实际显存不足会在后续分配处报错。"
                                      : " 容量状态未知/设备不可用，无法继续。")
                              << "（下列 region 为预算明细，预检取阶段并发峰值，"
                                 "不是明细总和）" << std::endl;
                    for (const auto& [name, bytes] : cap.breakdown) {
                        std::cerr << "    - " << name << ": "
                                  << bytes / 1048576.0 << " MiB" << std::endl;
                    }
                    // 兼容旧作业脚本：CTPWA_SKIP_MEM_CHECK 不再必要；仅当显式
                    // 设置时提示其已冗余。放行范围仍限定于已知容量不足。
                    if (known_insufficient && skip_requested) {
                        std::cerr << "WARNING: CTPWA_SKIP_MEM_CHECK 已设置；已知容量"
                                     "不足现在默认即按提醒继续（该开关仅为兼容保留）。"
                                  << std::endl;
                    } else if (!known_insufficient) {
                        throw std::runtime_error(
                            "memory precheck failed for an unknown/unavailable capacity "
                            "condition (" + cap.failing_buffer +
                            "): cannot bypass a failed/unknown device-memory query, "
                            "unavailable or missing device");
                    } else {
                        std::cerr << "WARNING: 已知容量不足，按提醒继续（若实际显存"
                                     "不足会在 cudaMalloc 处报错）。" << std::endl;
                    }
                } else if (cap.overall == DeviceManager::CapacityStatus::WARN) {
                    std::cerr << "WARNING: 内存占用超过可用显存的 80%，"
                                 "建议减少事件数或增加 GPU。" << std::endl;
                } else {
                    std::cout << "Memory check passed." << std::endl;
                }
            }

            // ---- 本 analysis 唯一的 fit runtime（用同一 plan 构建；不重读 env/chunk）----
            runtime_ = builder.makeFitRuntime(fit_plan_);
            TORCH_CHECK(runtime_ != nullptr, "analysis: makeFitRuntime returned null");
            TORCH_CHECK(runtime_->fitMode() && runtime_->fitNGpus() == n_gpus,
                "analysis: fit runtime topology mismatch (fitMode=",
                runtime_->fitMode(), ", fitNGpus=", runtime_->fitNGpus(),
                ", expected n_gpus=", n_gpus, ")");
            TORCH_CHECK(runtime_->hasFitPlan(),
                "analysis: fit runtime did not retain FitExecutionPlan");
            {
                const auto& rp = runtime_->fitPlan();
                TORCH_CHECK(rp.n_gpus == fit_plan_.n_gpus &&
                                rp.n_amplitudes == fit_plan_.n_amplitudes &&
                                rp.n_polar == fit_plan_.n_polar &&
                                rp.n_theta == fit_plan_.n_theta &&
                                rp.phsp_freed == fit_plan_.phsp_freed &&
                                rp.total_bytes() == fit_plan_.total_bytes(),
                    "analysis: runtime FitExecutionPlan mismatch (runtime n_gpus=",
                    rp.n_gpus, ", total_bytes=", rp.total_bytes(), ", plan n_gpus=",
                    fit_plan_.n_gpus, ", total_bytes=", fit_plan_.total_bytes(), ")");
            }
            const auto& resolved = runtime_->resolvedSpec();
            TORCH_CHECK(resolved.float_amps == float_amps && resolved.d_f_float == d_f_float,
                "analysis: runtime resolved precision mismatch (resolved float_amps=",
                resolved.float_amps, ", d_f_float=", resolved.d_f_float,
                ", expected float_amps=", float_amps, ", d_f_float=", d_f_float,
                ", precision=", req, ")");
            TORCH_CHECK(runtime_->nTheta() == plan.nTheta(),
                "analysis: runtime nTheta mismatch (runtime=", runtime_->nTheta(),
                ", plan=", plan.nTheta(), ")");
        }

        // ---- resident A 分配（ExecutionPlanApply::allocateResidentAmplitudes，exact）----
        // 分配字节严格取 plan.per_gpu[g].resident_a_bytes；A 缓存由 state 拥有。
        std::cout << "Calculating amplitudes..." << std::endl;
        ctpwa::AmplitudeCache amps_cache;
        ctpwa::ExecutionPlanApply::allocateResidentAmplitudes(
            amps_cache, event_data_, fit_plan_);
        ctpwa::ledgerRecordPerGpu(
            memory_ledger_, "resident_a",
            ctpwa::ExecutionPlanApply::residentAmpBytes(amps_cache, fit_plan_),
            fit_plan_.n_gpus);
        {
            std::vector<ctComplex*> a_ptrs = amps_cache.d_all_amplitudes.data();
            if (geometry.phsp_freed) {
                // 流式：常驻表只含 data+bkg；momentum/offsets 用相对布局（与旧
                // Initialize 的 Vp4_db 口径逐项一致）。
                auto storage = makeFreedResidentBatch();
                ctpwa::ResidentMomentaBatchView view{
                    &storage.momenta, &storage.events_offsets, &storage.amp_offsets};
                runtime_->evaluateResidentAmplitudes(view, a_ptrs);
            } else {
                // 非流式：零拷贝 view 直接指向 EventData 的不可变四动量与 resident 偏移。
                const auto& ed_layout = event_data_.layout();
                ctpwa::ResidentMomentaBatchView view{
                    &event_data_.momenta(), &ed_layout.events_offsets,
                    &ed_layout.amp_offsets};
                runtime_->evaluateResidentAmplitudes(view, a_ptrs);
            }
            runtime_resident_ok_ = true;
        }

        // ---- 物化后刷新账本：runtime 报告 SL 表/aux/cache/scratch 峰值 + 权重 ----
        // （Gram/θ 尚未分配 → 对应 budget 尚未记录，verify 跳过未记录 budget；exact
        // resident_a 已记录并校验相等。）
        refreshMemoryLedger();

#if defined(CTPWA_BACKEND_CPU)
        // 诊断：CPU 后端振幅表填充检查（CTPWA_CPU_DEBUG=1）
        if (getenv("CTPWA_CPU_DEBUG")) {
            for (size_t g = 0; g < event_data_.nGpus(); ++g) {
                const long long n = event_data_.ampOffsets().empty() ||
                                            event_data_.ampOffsets()[g].empty()
                                        ? 0
                                        : (long long)event_data_.ampOffsets()[g].back();
                if (n <= 0 || amps_cache.d_all_amplitudes[g] == nullptr) continue;
                std::vector<ctComplex> h((size_t)n);
                cudaMemcpy(h.data(), amps_cache.d_all_amplitudes[g],
                           (size_t)n * sizeof(ctComplex), cudaMemcpyDeviceToHost);
                long long n_nan = 0, n_zero = 0;
                double vmin = 1e300, vmax = -1e300, amax = 0.0;
                for (long long i = 0; i < n; ++i) {
                    const double re = (double)h[(size_t)i].x, im = (double)h[(size_t)i].y;
                    if (std::isnan(re) || std::isnan(im)) { ++n_nan; continue; }
                    if (re == 0.0 && im == 0.0) ++n_zero;
                    vmin = std::min(vmin, std::min(re, im));
                    vmax = std::max(vmax, std::max(re, im));
                    amax = std::max(amax, std::sqrt(re * re + im * im));
                }
                std::printf("[CPU-DBG] gpu %zu: n=%lld nan=%lld zero=%lld "
                            "min=%.6g max=%.6g |A|max=%.6g | first8:",
                            g, n, n_nan, n_zero, vmin, vmax, amax);
                for (int i = 0; i < 8 && i < n; ++i)
                    std::printf(" (%.4g,%.4g)", (double)h[(size_t)i].x,
                                (double)h[(size_t)i].y);
                std::printf("\n");
            }
        }
#endif

        // ---- phsp Gram：按计划分配（ExecutionPlanApply::allocateGram）→ 从 phsp 段构建 ----
        // 常驻 B̄ = Σ (w/W_total) A A^H，分块构建以压峰值显存；流式模式下按批重算
        // phsp 振幅并同时累加 float32 + double 两份矩阵（与旧 Initialize 同序）。
        // 分块大小来自 plan.phsp_stream_batch_events / phsp_gram_batch_events
        // （不再查空闲显存）。
        ctpwa::GramCache gram_cache;
        ctpwa::ExecutionPlanApply::allocateGram(gram_cache, fit_plan_);
        ctpwa::ledgerRecordIfPresent(memory_ledger_, "gram", fit_plan_.gram_device,
                                     gram_cache.d_phsp_matrix.bytes());
        ctpwa::ledgerRecordIfPresent(memory_ledger_, "gram_double",
                                     fit_plan_.gram_device,
                                     gram_cache.d_phsp_matrix_double.bytes());
        ctpwa::ensure_device(primary_dev_);
        cudaMemset(gram_cache.d_phsp_matrix.data(), 0,
            (size_t)geometry.n_amplitudes * geometry.n_amplitudes * sizeof(ctComplex));
        if (geometry.phsp_freed) {
            cudaMemset(gram_cache.d_phsp_matrix_double.data(), 0,
                (size_t)geometry.n_amplitudes * geometry.n_amplitudes * sizeof(cuDoubleComplex));
        }
        double W_total = event_data_.phspTotalWeight();
        if (W_total <= 0.0) W_total = 1.0;

        if (geometry.phsp_freed) {
            const int batch_cap = fit_plan_.phsp_stream_batch_events;
            TORCH_CHECK(batch_cap > 0,
                "analysis: phsp_stream_batch_events must be > 0 (FitExecutionPlan)");
            std::cout << "[ctpwa] phsp 流式模式: 分块构建 phsp 矩阵 (batch="
                      << batch_cap << " 事件/批)..." << std::endl;
            // 局部 EventLayout 副本：buildPhspGramStreaming 会临时改写其 offsets；
            // 回调读取同一份局部副本，EventData 的 resident 布局保持不可变。
            ctpwa::EventLayout local_layout = event_data_.layout();
            ctpwa::PhspGramStreamCtx sg_ctx;
            sg_ctx.layout = &local_layout;
            sg_ctx.Vp4_all = &event_data_.momenta();
            sg_ctx.n_amplitudes = geometry.n_amplitudes;
            sg_ctx.n_polar = geometry.n_polar;
            sg_ctx.primary_dev = primary_dev_;
            sg_ctx.float_amps = geometry.float_amps;
            sg_ctx.W_total = W_total;
            sg_ctx.phsp_weights = &event_data_.phspWeights();
            sg_ctx.d_phsp_matrix = &gram_cache.d_phsp_matrix;
            sg_ctx.d_phsp_matrix_double = &gram_cache.d_phsp_matrix_double;
            sg_ctx.calculate_amplitudes =
                [this, &local_layout](
                    const std::vector<std::map<std::string, std::vector<LorentzVector>>>& v) {
                    return evaluateBatchStorage(
                        v, local_layout.events_offsets, local_layout.amp_offsets, nullptr);
                };
            ctpwa::buildPhspGramStreaming(
                sg_ctx, batch_cap, event_data_.phspWeights(),
                &gram_workspace_peak_bytes_);
            std::cout << "[ctpwa] phsp 矩阵（float32+double）构建完成，phsp 振幅不驻留。"
                      << std::endl;
        } else {
            ctpwa::PhspGramBuildCtx pg_ctx;
            pg_ctx.events = &event_data_.events();
            pg_ctx.n_amplitudes = geometry.n_amplitudes;
            pg_ctx.n_polar = geometry.n_polar;
            pg_ctx.primary_dev = primary_dev_;
            pg_ctx.float_amps = geometry.float_amps;
            pg_ctx.W_total = W_total;
            pg_ctx.phsp_weights = &event_data_.phspWeights();
            pg_ctx.d_all_amplitudes = &amps_cache.d_all_amplitudes;
            pg_ctx.d_phsp_matrix = &gram_cache.d_phsp_matrix;
            pg_ctx.batch_events = [this]() { return phspGramBatchEvents(); };
            ctpwa::buildPhspGramResident(pg_ctx, &gram_workspace_peak_bytes_);
        }

        // ---- 初始 θ（= 参数计划初值；A 已按配置初值物化，二者严格同一点）----
        const auto& init_plan = decay_info_.parameterPlan(fit_state_.frozen_fit_mode);
        const int n_theta_init = init_plan.nTheta();
        torch::Tensor initial_theta_dev;
        if (n_theta_init > 0) {
            std::vector<double> h_theta((size_t)n_theta_init);
            for (int i = 0; i < n_theta_init; ++i)
                h_theta[(size_t)i] = init_plan.theta.slots[(size_t)i].init_value;
            initial_theta_dev = torch::tensor(
                h_theta, torch::TensorOptions().dtype(torch::kFloat64)
                             .device(ctpwa_dev(primary_dev_)));
        }

        // ---- 把 A/Gram 缓存与初始 θ 交给 AnalysisState（统一同步协议）----
        ctpwa::FitAmplitudeOps ops;
        ops.n_theta = runtime_->nTheta();
        ops.recompute_resident =
            [this, n_theta_init](const torch::Tensor& theta_dev,
                                 ctpwa::AmplitudeCache& out) {
                TORCH_CHECK(runtime_ != nullptr,
                            "analysis: runtime unavailable in recompute_resident");
                const auto& layout = event_data_.amplitudeLayout();
                const auto& edl = event_data_.layout();
                std::vector<ctComplex*> a_ptrs = out.d_all_amplitudes.data();
                auto rematerialize = [&]() {
                    if (layout.phsp_freed) {
                        auto storage = makeFreedResidentBatch();
                        ctpwa::ResidentMomentaBatchView view{
                            &storage.momenta, &storage.events_offsets,
                            &storage.amp_offsets};
                        runtime_->evaluateResidentAmplitudes(view, a_ptrs);
                    } else {
                        ctpwa::ResidentMomentaBatchView view{
                            &event_data_.momenta(), &edl.events_offsets,
                            &edl.amp_offsets};
                        runtime_->evaluateResidentAmplitudes(view, a_ptrs);
                    }
                };
                if (layout.phsp_freed || n_theta_init == 0) {
                    // 无自由 θ：A 失效恢复 = 重新物化 resident A（不建 ∂A/∂θ 表）。
                    try {
                        rematerialize();
                        runtime_resident_ok_ = true;
                    } catch (...) {
                        runtime_resident_ok_ = false;
                        throw;
                    }
                    return;
                }
                TORCH_CHECK(theta_dev.defined() && theta_dev.scalar_type() == torch::kFloat64 &&
                                theta_dev.numel() == n_theta_init,
                            "analysis: recompute_resident expects float64 theta[", n_theta_init, "]");
                TORCH_CHECK(ctpwa_on_primary(theta_dev, primary_dev_),
                            "analysis: recompute_resident theta must be on primary device");
                try {
                    if (!runtime_resident_ok_) {
                        rematerialize();
                        runtime_resident_ok_ = true;
                    }
                    // 只按当前 θ 重算 A 与 fit 上下文 ∂A/∂θ 表；不重建 SL 表。
                    runtime_->recomputeResidentTheta(
                        theta_dev.data_ptr<double>(), a_ptrs, edl.events_offsets,
                        edl.amp_offsets);
                } catch (...) {
                    runtime_resident_ok_ = false;
                    throw;
                }
            };
        ops.rebuild_gram =
            [this](const ctpwa::AmplitudeCache& amps, ctpwa::GramCache& gram) {
                rebuildResidentGram(amps, gram);
            };
        state_.adoptCaches(std::move(amps_cache), std::move(gram_cache),
                           initial_theta_dev, std::move(ops));

        // 计划/运行期一致性（runtime 构造期已校验 slots；这里再做顶层计数核对）。
        {
            const auto& slots = runtime_->ampCalc().slots();
            if (!runtime_->ampCalc().empty()) {
                if (static_cast<int>(slots.size()) != init_plan.nTheta()) {
                    throw std::runtime_error(
                        "analysis: parameter plan mismatch: runtime AmpCalc has " +
                        std::to_string(slots.size()) + " theta slots, ParameterPlan has " +
                        std::to_string(init_plan.nTheta()));
                }
            }
        }

        // Constraints.gauss_constr: name → theta 下标映射（μ 默认取 slot 初值）
        if (!config_parser_.getGaussConstr().empty()) {
            const auto& gc = config_parser_.getGaussConstr();
            const auto& slots = init_plan.theta.slots;
            std::map<std::string, int> name_to_idx;
            std::map<std::string, double> sigma, mu;
            for (size_t s = 0; s < slots.size(); ++s) {
                auto git = gc.find(slots[s].name);
                if (git != gc.end()) {
                    name_to_idx[slots[s].name] = static_cast<int>(s);
                    sigma[slots[s].name] = git->second;
                    mu[slots[s].name] = slots[s].init_value;
                }
            }
            params_.setGaussConstr(name_to_idx, sigma, mu);
        }

        // ---- 最终账本对账：全部已记录 exact/budget 必须满足计划 ----
        refreshMemoryLedger();
        memory_ledger_.verify();

        // 静态 SL 缩减：固定链组合的 SL 表已在 evaluateResidentAmplitudes 结束时
        // 统一释放（含 trans/var_equal 的保留规则；CTPWA_KEEP_SLAMP=1 可关闭）。
        std::cout << "Number of GPUs available: " << event_data_.nGpus() << std::endl;
        // n_gls_ 是 SL 振幅条数（= 进入 cublas 的列数），不是分波数：多 SL 的链上
        // 两者差别很大（如 51 个分波 → 105 条 SL 振幅），而 writeResult 的模板桶/
        // 局部内存是按**分波数** geometry.nSLvectors.size() 选的。
        std::cout << "Number of partial waves: " << geometry.nSLvectors.size()
                  << " (SL amplitudes: " << geometry.n_amplitudes << ")" << std::endl;
        std::cout << "Number of res parameters: " << params_.nFreeTheta() << std::endl;
        std::cout << "Initialization complete." << std::endl;

        // 恢复主设备为当前设备（构造期 per-GPU 循环会把 raw current device 留在
        // 最后一张卡；torch 的 current-device 缓存懒初始化，漏掉恢复会让随后
        // torch.device('cuda')/tensor 落到非主 GPU，测试套件双卡必现）。
        ctpwa::ensure_device(primary_dev_);
}

void analysis::initializeDecayChains(ctpwa::AmplitudeLayout& geometry)
{
        // 静态模型（DecayInfo）只展开一次；这里只取模型视图与参数计划。
        amplitude_names_ = decay_info_.amplitudeNames();
        resonance_names_ = decay_info_.resonanceNames();
        chains_info_ = decay_info_.chainInfos();
        geometry.n_amplitudes = decay_info_.nAmplitudes();
        geometry.nSLvectors = decay_info_.nSLvectors();

        const auto& plan =
            decay_info_.parameterPlan(fit_state_.frozen_fit_mode);
        if (!decay_info_.hasCouplingMatrix()) {
            throw std::runtime_error(
                "analysis: static model has no coupling map (no amplitudes?)");
        }
        // 参数向量布局（耦合映射 + 名字 + theta 数）全部来自 ParameterPlan；
        // FREEPARAMS/VSPACE 的差异已在 DecayInfo 内派生完成，analysis 不再重算。
        params_.setCouplingMatrix(plan.coupling.matrix);
        params_.setParamNames(plan.paramNames());
        params_.setNFreeTheta(plan.nTheta());
}

std::vector<std::vector<int>> analysis::initializeMultiGPUs(std::vector<int> init_events)
{
        // 根据 GPU 个数均分事件（前 remainder 张卡各多 1 个）；规则集中在
        // ExecutionPlan.cu::splitEventsAcrossGpus（FitAllocationAdapter 已删除）。
        if (device_mgr_.numDevices() > 0)
            return ctpwa::splitEventsAcrossGpus(
                init_events, device_mgr_.numDevices());
        std::cerr << "No GPUs available. Running on CPU." << std::endl;
        return {};
}

torch::Tensor analysis::getIntensity(torch::Tensor momenta, torch::Tensor params)
{
    TORCH_CHECK(fit_state_.initialized, "analysis not initialized");
    TORCH_CHECK(ctpwa_on_primary(params, primary_dev_),
        "getIntensity: params 必须位于主设备 (primary=" +
        std::to_string(primary_dev_) + ")");
    TORCH_CHECK(params.dtype() == torch::kFloat64,
        "getIntensity: params must be float64");
    TORCH_CHECK(params.dim() == 1 && params.numel() == getNParams(),
        "getIntensity: params size mismatch: got ", params.numel(),
        ", expected ", getNParams());
    TORCH_CHECK(runtime_ != nullptr, "getIntensity: runtime not initialized");

    // 输入契约：momenta CPU float64 [N, n_final, 4]，末态顺序 = Data.order。
    TORCH_CHECK(momenta.defined() && momenta.dim() == 3 && momenta.size(2) == 4,
        "getIntensity: momenta 必须是 [N, n_final, 4]");
    TORCH_CHECK(momenta.scalar_type() == torch::kFloat64,
        "getIntensity: momenta 必须是 float64");
    TORCH_CHECK(momenta.device().is_cpu(),
        "getIntensity: momenta 必须在 CPU 上（组装后按卡分发）");
    const auto& data_order = event_data_.dataOrder();
    TORCH_CHECK(static_cast<int64_t>(data_order.size()) == momenta.size(1),
        "getIntensity: 末态粒子数 ", momenta.size(1),
        " 与 Data.order 长度 ", data_order.size(), " 不一致");

    const int64_t N = momenta.size(0);
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    if (N == 0) return torch::empty({0}, opts);

    // [N, n_final, 4] 行主序 == MomentaBatch 的（事件 × 末态 × 4）连续布局。
    torch::Tensor m_cpu = momenta.detach().to(torch::kCPU).contiguous();
    ctpwa::MomentaBatch batch;
    batch.n_events = static_cast<int>(N);
    batch.n_final = static_cast<int>(data_order.size());
    batch.data.resize(static_cast<size_t>(N) * data_order.size() * 4);
    std::memcpy(batch.data.data(), m_cpu.data_ptr<double>(),
                batch.data.size() * sizeof(double));

    torch::Tensor p_cpu = params.detach().to(torch::kCPU).contiguous();
    std::vector<double> p_vec(p_cpu.data_ptr<double>(),
                              p_cpu.data_ptr<double>() + p_cpu.numel());

    // 走 fit runtime 的独立 batch 上下文（不碰 resident A / ∂A/∂θ / state / EventData
    // layout；不创建第二套模型）。输出 CPU float64 [N]。
    std::vector<double> out = runtime_->intensity(batch, p_vec);
    ctpwa::ensure_device(primary_dev_);
    // Phase 2C v2.2：fit runtime 的 batch API 上下文懒建（首次调用）；刷新账本把
    // batch_api_cache 峰值入账并 verify（构造后未调用前为 0）。
    refreshMemoryLedger();
    return torch::tensor(out, opts);
}
