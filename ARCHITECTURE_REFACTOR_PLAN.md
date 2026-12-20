# CTPWA 模型-运行期架构演进计划

> 状态：Draft v0.3（按 2026-12-17 第二轮架构评审修订；面向后续实现与 DSH 多智能体协作）
> 日期：2026-12-17（2026-12-18 更新 M1 复核/底座修复；2026-12-18 晚更新 M2 hotfix 与最新
> 独立评审核验状态；2026-12-19 更新 Phase 2C 实现与 CPU/纯 host/单卡 GPU/A-B/benchmark
> 门禁记录；2026-12-19 晚追加 Phase 2C 复审加固 v2.1 与 turn-12 阻断修复 v2.2 实现/证据
> 状态；2026-12-20 追加 2×A100-40GB 真实多卡/集群验证（job 1216779/1231296，e67e767+c2a761a）
> 与残余收口；正式签收待维护者）
> 起点代码基线：`627bb24`（`modularization/workspace-ownership`）  
> **实施状态（代码/测试）**：M1（Phase 0 + Phase 1）与 M2（Phase 2A + Phase 2B）已实施于
> 分支 `refactor/model-runtime-m1`（M1 收口提交 `364aaaf`/`50b00aa`；M2 hotfix 代码/测试提交
> `42a9921`，文档/门禁脚本提交紧随其后）；**Phase 2C（G2C）已实现于同一分支（初版 `ae56cd1`；v2.1 复审加固源码/测试 `6526b85`、文档 `b1d3f1a`；v2.2 turn-12 阻断修复源码/测试 `c807d73`；文档由 lead 做 docs commit；状态见下段）**。M1 复核确认的底座修复（纯 host 模型层、
> `setFitMode`/显存预检/K1_1410 小修、clean-parent A/B 与证据归档）已并入本轮，见
> [doc/architecture-m1-ab.md](doc/architecture-m1-ab.md) 与
> [doc/architecture-m1-notes.md](doc/architecture-m1-notes.md) §7。
> **M2 hotfix 状态（2026-12-18）**：session-69ecb 在 `50b00aa` 上最新评审指出的问题已修并提交
> `42a9921`——G2A INV-01（Info 唯一展开、AmpProgram 只消费并预计算置换拓扑）、G2A INV-05
> （`WorkspaceLayout` 唯一计划来源，intensity 独立输出预算）、G2B 写结果异常路径 RAII、
> FitSnapshot 内层作用域、FitResult 统一 host 载体、FitSnapshot EventData 生命周期令牌、
> API 定位（稳定公共窄接口 `AmpEvaluator.intensity`；`AmplitudeRuntime`/`makeRuntime` 标为
> 内部/不稳定测试 API）。**G2A/G2B 阻断项已修、最终门禁通过**（CPU 全量 794/63/1、纯 host
> 11975 checks、state 611、golden 34、单卡 GPU 775/10/1、post-hotfix M1 A/B PASS；详见 M2 notes
> §3.6/§4.3）；**正式签收由维护者确认**；M2 时点 Phase 2C 未完成（Fit/Resident ExecutionPlan、
> 完整内存账本、删除 FitAllocationAdapter、DeviceManager 查询失败回退 total_memory、多卡/
> 大样本等）——**Phase 2C 随后已实现并 CPU 门禁通过，见下段与 2C notes**，**仍不得把
> Phase 2 说成全部完成**。详见 M2 notes §4/§3.6 与 §5。
> **Phase 2C 状态（2026-12-19；实现 + CPU/纯 host + 单卡 GPU 门禁 + A-B + benchmark 已
> 通过/归档；正式签收待维护者）**：Phase 2C
> （P2C.1–P2C.5）代码/测试已落盘于分支（提交 `ae56cd1`，文档/benchmark 提交紧随其后）——`RuntimeSpec`
> v2（Batch/FitResident/ToyMC、streaming、event_layout、`batchMode` 兼容）、`FitExecutionPlan`
> / `GpuMemoryPlan` / `RegionBudget`（初版 15 regions；v2.1 复审加固扩展为 18 regions）、`MemoryLedger`、`ExecutionPlanApply`、
> analysis 迁移（删除 `FitAllocationAdapter`/`MemoryLayout` 及旧测试）、B3（`free_memory_known`
> / `query_device_memory` / 无 total 回退）、Backend `peer_copy`/`peer_reduce_sum` 与
> AmpCalc/AmpCasDecay/NLL/Hessian/Output 实际内存报告。**CPU/纯 host 门禁已通过**：CPU 最终
> 全量 **813 passed / 0 failed / 63 skipped / 0 errors** + 既有 1 xfailed
> （`test_nll_finite_with_deep_trans`，不计入 passed；`build/p2c_cpu_full6.log`，全部测试
> 改动定稿、host 空闲；`full5` 新增静态测试前为 812/0/63/0）；`test_p2c_execution_plan.py`
> CPU row 15 passed / 29 s；纯 host **11975 checks**、state **611 checks**、计划层测试 all
> passed、fit workspace **90 checks**、golden **34 configs**、`build_and_run.sh` 全量 rc=0。
> **单卡 GPU 门禁已通过**：CUDA `_cuda.so` `06402a7-dirty / 2026-12-18T18:13:47Z`；12 批
> 合计 **794 passed / 10 skipped / 1 xfailed**（约 45.8 min）；GPU golden 4 配置、GPU
> fingerprint 7/7 一致、GPU benchmark 重跑写回（simple/with_trans/eff2/ident4 17.38/34.20/
> 25.01/19.66 s；单卡小样本）；**M1-M2 A/B（CPU）PASS**（fingerprint 7/7、静态 17 配置
> expected=57/unexpected=0、ROOT 4/4 逐位一致）。详见
> [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md) §3。
> **真实多卡/集群验证（2026-12-20 已归档；2×A100-40GB，job 1216779/1231296；`e67e767`+`c2a761a`）**：
> 全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed（1:37:27，B_RC=0；总 954）**；
> `multigpu_parity.py`/`multigpu_results.py` PASS；详见下方“真实多卡验证”块与
> [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md) 顶部注。
> **PENDING（仅真正未跑项）**：G0 大样本性能基线 / GPU benchmark / GPU A-B（本次仅全量 pytest +
> parity/results，未做 G0 大样本 benchmark/GPU A/B）、原生 float `.so`、CUDA alloc ledger
> 构建、`test_memory_monitor`（~40 GB）、统一 `job_validate_all.sh` 新资源参数与
> `run_tests_gpu.sh` 新接入的集群端到端复验；另有 GPU 覆盖边界（`test_cpu_*` CPU-only、GPU
> 脚本外个别文件未在 GPU 跑，CPU 已覆盖，不宣称 GPU 全仓无遗漏）。
> **正式签收由维护者确认（本计划不代签）**。
>
> **Phase 2C 复审加固（v2.1）归档状态（2026-12-19；历史；18 regions；当前 v2.2 见下段）**：
> 复审指出的 G2B helper 内部 RAII 残余与 G2C 3.1–3.4 阻断项已实现并附证据——
> `ExecutionPolicy` 构造期一次冻结（JIT/NO_KIN/NO_STATIC/NO_PROP6/KEEP_SLAMP/SL_BATCH_MB/
> AD/NO_LIFT/LIFT_GRAD/NO_BWR_SPEC/HESS/UH chunk；keep_slamp 仅 env-only、var_equal-only
> early 保持旧行为）；**18 regions**（新增 `output_full`/`gram_workspace`/
> `hessian_transient`，并补齐 `scan_workspace`/`scan_runtime_cache` 实际峰值入账；仍仅
> `resident_a` 为 exact）；写出全量缓冲（`WriteMemoryPlan`）、Gram（去 free-memory 收窄 +
> `DevBuffer` RAII + peak 报告）、Hessian chunk 计划化与瞬态峰值报告（`computeUnifiedHessian`
> 裸 cudaMalloc 保留但 chunk/峰值已入计划与报告；极端 P 由 `P²*8` 封口）；Runtime 唯一
> scan context + 6 个 `fitScan*` 报告；多卡 reduce scratch 入计划
> （AmpCalc `n_theta*8`、NLL `3*na*cpx` reduce + primary 专属项、Gram/Hessian peer）；
> `SKIP_MEM_CHECK` 仅放行已知容量不足（`capacity_known`/`skip_allowed`/
> `capacity_skip_allowed`；查询失败/未知不可跳过）；6 类专项测试。
> **验证（v2.1）**：build6（`_cpu.so` `b769b71-dirty / 2026-12-19T03:04:09Z`）与 build5 CPU
> 全量均为 **830 passed / 0 failed / 63 skipped / 0 errors**（build6 最终
> `p2c_cpu_full_final.log`，`CPU_FULL_RC=0`；build5 `p2c_cpu_full_after_hardening.log`）；
> build6 定向 **27 passed / 60.93 s**
> （`p2c_final_run3.log`）；C++ 纯 host `p2c_cpp_host_final.log` rc=0
> （`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 109 checks、
> `test_phsp_chunk` 26 checks、`test_model_host_only` 11975/0 含 34 golden）；
> CPU A/B **PASS（expected differences only）**（`p2c_ab_final.log`，parent `b901672` vs
> head `b769b71-dirty`，82.6 s；fresh 产物 `build/ab_m1_artifacts/`；`tests/baselines/ab_m1/`
> tracked 旧基线未改）；CUDA build6 **RC=0**（`p2c_cuda_build6.log`，`_cuda.so`
> `b769b71-dirty / 2026-12-19T03:04:53Z`，11:15）。**GPU 12 批合计 810 passed / 10 skipped /
> 1 xfailed**（初版 794/10/1；批次 1–8 见 `p2c_gpu_full_final.log`；`run_tests_gpu.sh` 单次
> 30min 上限在 Phase 2C 批开始后 SIGTERM，剩余 4 批单独重跑：Phase 2C `p2c_gpu_phase2c.log`
> **27 passed / 172.24 s**、M1 基线/状态 92+1skip、M2 运行期 135、M2 状态/写结果 58，见
> `p2c_gpu_remaining_final.log`）；**GPU golden** 4 配置 CHECK OK、**GPU fingerprint** 7/7
> 一致 0 坏点（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤2.037e-10）；**GPU hybrid 实际峰值**
> 4 配置 actual≤planned（`p2c_gpu_peak_evidence2.log`/`p2c_gpu_peak_evidence.log`，见 2C notes
> §9.4.5）；**本轮未重跑 GPU benchmark**（旧 baseline 保持旧 captured 值，不写成已更新）；
> **GPU A/B 未单独跑**（A/B 为 CPU clean-parent）。**G2C 状态：复审意见已实现并附证据，
> 正式签收待维护者/剩余硬件门禁**；不写成“已签收”或“Phase 2 全部完成”。详见
> [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md) §9 与
> [doc/architecture-m2-phase2c-hardening.md](doc/architecture-m2-phase2c-hardening.md)（v2.1 归档）。
>
> **Phase 2C v2.2 turn-12 阻断修复状态（2026-12-19 晚；当前；源码/测试提交 `c807d73`）**：
> 最新复审（session-69ecb397 turn 12）指出 2 项阻断，已实现并附**独立 AllocLedger 审计**：
> ① Fit runtime `batch_ctx` 改为**懒建**（首次 batch API 才建；非 fit 仍立即建）+ fit batch API
> 按计划 `batch_api_max_events`（=`max_g(batch_a_events_gpu)`；eff2=10000）分块
> （`intensity`/`evaluate`；`lastPlan`/amp_ptrs 为最后一块；非 fit 不变）+ 新报告
> `fitBatchApiCachePeakBytesPerGpu()` + 第 19 region **`batch_api_cache`**（仅 device0 非零；
> 8 项 breakdown + `batch_api_max_events`，共 9 个 `batch_api_*` 字段）；② `AmpCasDecay::getAmps` 改为**纯 kernel 发射**
> （无 `cudaMalloc/cudaFree/cudaMemcpy`；旧 Resonance 重载删除），复用持久 block metadata +
> 持久 offset cache（`AmpCalc::computeBlockAmplitudes`/`ensureAmpOffsets`；Runtime fit/scan/
> batch 入口统一）；offset cache 在 `ampcalc_cache_for_gpu` **始终计入**（`n_theta==0` 也计入；
> free_phsp 3→2 样本每个上下文精确差 8B）。**19 regions**（v2.1 18 项 + `batch_api_cache`；
> 仅 `resident_a` exact；init 后 19 项全记录；`batch_api_cache` 懒建前 0、device>0 恒 0）。
> **独立审计（CPU 真实逐指针台账；`live_bytes`/`peak_live_bytes`）**：`test_p2c_allocation_audit`
> 5 passed；init eff2 peak=16,999,980 ≤ plan.totalBytes=75,059,080（release live=0）；
> getHessian 3,440,128 ≤ 3,445,008（allocs 67/67）；getFitFractions 15,840,216 ≤ 22,321,620
> （allocs 63→55）；getIntensity(20000) 14,480,184 ≤ 20,882,100（ledger actual=18,697,096；
> allocs 36/34）；custom_p17+truth tail777 1,156,496 ≤ 18,137,192（allocs ~484→419）。
> **CPU build7 证据**：`_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`；定向 plan 16、
> hardening 17、allocation audit 5、m2_boundaries 19、device_leak 9、m2_write_interf 14、
> cpu_numerics 15/15、runtime 5 文件 135、MC/amp 等 32 passed/9 skipped、free_phsp/write/
> efficiency/matrix 等通过；C++ 纯 host `p2c_v22_cpp_host.log` **rc=0**（`test_backend` ALL
> PASSED 含 `[11] AllocLedger`、`test_fit_execution_plan` all passed、`test_fit_workspace_bytes`
> **142 checks**、`test_phsp_chunk` 26、`test_model_host_only` 11975/0 含 34 golden、
> `test_analysis_state` 611）。**CPU 全量 v2.2 最终 `p2c_v22_cpu_full.log` → 841 passed /
> 0 failed / 63 skipped / 0 errors（`CPU_FULL_RC=0`；较 v2.1 830 +11）**。**GPU v2.2 门禁
> （最终）**：CUDA build7 **RC=0**（24/24，13:30；`_cuda.so` `b1d3f1a-dirty /
> 2026-12-19T05:20:06Z`，`p2c_cuda_build7.log`）；**唯一 12 批等效 816 passed / 15 skipped /
> 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；**实际执行累计 844 passed /
> 19 skipped / 1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，均通过）；GPU golden
> 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess
> ≤5.311e-10）；hybrid 实际峰值 4 配置 actual≤planned（eff2 `batch_api_cache` 19,177,096≤
> 21,362,100；free_phsp 15,976,216≤16,880,676；chunk maxdiff 0.0；ledger verify 全过；
> `batch_api_cache` 仅 device0 非零），见 `p2c_v22_gpu_part1.log`–`part4.log`、
> `p2c_v22_gpu_evidence.log`、`p2c_v22_gpu_fp.json`。**CPU A/B v2.2**：`p2c_v22_ab.log`
> overall PASS（expected differences only），45.9 s（parent `b901672` vs head
> `b1d3f1a-dirty`）；fresh 捕获/指纹在 `build/ab_m1_artifacts/`；tracked
> `tests/baselines/ab_m1/` 旧基线未改。**状态：复审 2 阻断点已实现并附独立审计（待重审/签收）；正式
> 签收待维护者/剩余硬件门禁**；不写成“已签收”或“Phase 2 全部完成”。详见 2C notes §10 与 hardening
> 附录 v2.2 节（§8–§13）。
>
> **Phase 3/4 状态（2026-12-19，最终归档；正式签收待维护者）**：**Phase 3（P3.1–P3.6，Gate G3）
> 与 Phase 4（P4.1–P4.5，Gate G4）已实现**（初版代码/测试提交 **`739340e`**，30 files，
> +6669 / -213；初版文档提交 **`0dc4a4c`**；turn-17 复审修复见下段）。最终 CPU 构建 15:19
> `_cpu.so`（`p34_cpu_build5.log` RC=0，
> `build_time=2026-12-19T07:18:32Z`，构建时工作树=`739340e` 内容）与 CUDA 构建 15:17
> `_cuda.so`（`p34_cuda_build1.log` **RC=0**，`build_time=2026-12-19T07:13:27Z`）均已含全部
> 实现/绑定。**Phase 3**：`PhaseSpaceSource`/`PhaseSpaceBatch`（`momenta`/
> `base_weights`/`final_state_order`/`frame`/`trials`）、`GenbodPhaseSpaceSource`（flat /
> `weighted_proposal`，stateful RNG，同 seed 与 legacy `PhaseSpaceGenerator` 逐位一致）、
> `TGenPhaseSpaceSource`（`Generate()` 权重→`base_weights`、`GetWtMax`、≤18、`gRandom` RAII
> 交换/恢复、`seed=0` 固定非零映射）、`RejectionSampler` 扩展（`generate_next`、统一
> `w_eff=base_weight×intensity`、`base_weights`/`trials`、Imax 抬高精确重判、legacy 逐位保留）、
> 独立 `ToyMC`（PImpl/move-only、owning `AmpEvaluator` 独占 runtime；不构造 analysis/不读
> data/phsp/bkg/不建 Gram；`intensity`/`generate`/`write`；FREEPARAMS/VSPACE 参数化一致）、
> `analysis.generateMC` 兼容包装走同一编排并与独立 ToyMC 同 plan/seed/batch/source 一致（CPU
> 逐事件；GPU 同事件率 >0.99）、`EventWriter` 与 `ToyMC.write`/模块级 `writeMC`、`bind_toymc`。
> **Phase 4**：`Objective`/`LikelihoodTerm`/`ModelObjectiveBackend`/`NLLTerm`/
> `QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation`（参数布局
> `[model(2*nVector+nTheta)|nuisance]`、完整 `paramNames`、term 增删/替换、可微 value、解析项、
> 无 term 报错）、`AnalysisModelBackend`（直接 `getNLL`/autograd/`getHessian`、不重建
> runtime/model、不缓存全局 Objective、`Analysis.h` 未改）、`example/fit.py` 的
> `UnifiedPWAOptimizer(objective=None)` 统一经 `self.objective`（默认 `getObjective()`/可注入/
> legacy adapter；nuisance 构造期报错留 F1；`amp_lambda` 等拟合层项保留）、`∂A/∂θ` 归 runtime
> 的内部 API 分层。**已验证**：Phase 3 专项 **19 passed / 88.72 s**（`p34_phase3_test2.log`，
> 编辑前构建归档；最终 CPU 全量含 19 tests 全过、GPU 新批 19 passed/269.39 s）；Phase 4 专项
> **23 passed / 8.62 s**（`p34_phase4_test2.log`；测试修复后 CPU 23/8.42 s、GPU 重跑
> 23/34.35 s）；**最终 CPU 全量（最终测试文件）`p34_cpu_full_final2.log` → 883 passed /
> 0 failed / 63 skipped / 1 xfailed（709.90 s / 11:49；`CPU_FULL_RC=0`；较 Phase 2C v2.2
> +42 passed，skip/xfail 不变）**；首次干净全量 `p34_cpu_full_final.log`（781.52 s，含修复前
> Phase 4 测试）亦 883/0/63/1；15:07 并发环境 3 个 `test_cpu_numerics` F 的日志已废弃；**C++ host
> `build_and_run.sh` RC=0**（`build/p34_cpp_host.log`：`test_rejection_sampler` 扩展 6–9 组
> 通过、`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 142 checks、
> `test_model_host_only` 11975/0、`test_phsp_chunk` 26 等）；**CUDA 构建 RC=0**；**GPU 13 批
> 等效 858 passed / 10 skipped / 1 xfailed**（实际执行累计 881/10/1；新批 Phase 3 19 + Phase 4
> 23 = 42；`p34_gpu_part1/2/3.log`、`p34_phase3_gpu.log`）；**GPU golden 4 配置 CHECK OK、
> GPU fingerprint 7/7 一致 0 坏点**（nll ≤6.821e-13、grad ≤3.638e-12、hess ≤8.768e-10；
> `p34_gpu_evidence2.log`/`p34_gpu_fp2.json`）；**CPU A/B PASS（expected differences only，
> 42.4 s）**（`p34_ab.log`；fresh 产物 `build/ab_m1_artifacts/`；tracked
> `tests/baselines/ab_m1/` 已恢复旧基线）；**Phase 4 兼容 49 passed / 7 skipped（92.32 s）、
> 扩展 185 passed / 1 skipped / 1 xfailed（155.54 s）**；**fit 默认路径 NLL 逐位相同、Hessian
> 逐位相同、grad 最大差 6.4e-12**（另一次 7.96e-13）；C++ `Objective.gradient` vs Python AD
> 最大差 1.73e-11；ROOT `writeResult` 键/干涉矩阵/`integrals` 前后一致。**GPU 新批**
> “Phase 3/4 ToyMC/Objective”整批单会话重跑 **42 passed / 285.56 s（4:45），rc=0**
> （`p34_gpu_p34_batch.log`）；`test_p2c_allocation_audit.py` GPU 5 skipped（CPU-only 审计；
> 计入则 GPU 13 批为 858/15/1，与 v2.2 12 批 816/15/1 口径可比）。**残余**：Python
> 自定义 source/term 子类不支持；TGen 全局 `gRandom` 单线程、≤18；**Phase 3 参考系仅
> `mother_rest`**；GENBOD flat 高末态显式报错；C++ `AnalysisModelBackend` 非 owning（Python
> 由 `keep_alive` 持住 analysis）；
> nuisance/profile 拟合留 F1；`analysis.generateMC` 候选 seed 派生改为 source 连续推进（旧签名/
> stats 键/语义/可复现保留，不保证与旧实现逐事件逐位相同）。**G3/G4 正式签收待维护者**（本计划
> 不代签；不写成“已签收”或“Phase 3/4 全部完成”；G0/G1/G2A/G2B/G2C 既有结论与签收边界不变）。
> 详见 [doc/architecture-m2-phase3-4-notes.md](doc/architecture-m2-phase3-4-notes.md)。
>
> **Phase 3/4 复审修复（turn-17；2026-12-19 晚；审查 session-69ecb397 turn 17；基线 HEAD
> `0dc4a4c`）**：**4 项修复已实现并完成最终门禁归档（代码/测试提交 `458fa2c`，14 files，
> +760 / -81；文档提交紧随代码 `458fa2c`）；正式签收待维护者**（不改写上段初版归档结论；
> 与本节冲突处以本节为准）：
> ① **`Objective.paramNames` 顺序（必修，task-43）**：真实布局 `[全部 Re | 全部 Im | θ]`；
> `AnalysisModelBackend::paramNames()` 改为 `Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[n..]`
> （修正初版逐耦合交错 bug）；`Objective.paramNames` 长度 == `nParams`；`analysis.getParamNames()`
> 不变；新增 with_trans(nVector=4)/eff2/constraints_free 顺序+坐标映射回归（合成项全局下标
> 1/nVector+1/2nVector）。② **Python Objective 生命周期（建议，task-43）**：
> `analysis.getObjective` 绑 `keep_alive<0,1>`、`ctpwa.Objective(ana,...)` 构造 `keep_alive<1,2>`；
> Python Objective 持住 analysis（refcount/weakref 测试）；C++ `AnalysisModelBackend` 仍非
> owning（C++ 调用方保证）。③ **Phase 2C 建议修复（task-45）**：`RuntimeContext` 构造中途异常
> guard（`release_amp_calc_if_context_ok` + `RuntimeContextConstructionGuard`；异常显式 release
> AmpCalc 持久缓冲，成功 disarm；析构复用 helper）；仅测试故障注入钩子
> `CTPWA_TEST_FAIL_RUNTIME_CTX`（`test_runtime_boundaries.py` 静态白名单仅允许该钩子）；
> `test_p2c_allocation_audit.py` 6 tests，新测试失败构造台账 **peak=507,880B、live=0、
> allocs=3/frees=3**，正常 evaluator 后 live=0。④ **Phase 3 元数据校验加固（建议，task-44）**：
> 共享 `kMotherRestFrameName`/`formatFinalStateOrder`/`validatePhaseSpaceReferenceFrame`/
> `validatePhaseSpaceSourceMetadata`（仅 `mother_rest`，拒绝非 `mother_rest`/空 frame/order
> 不匹配/nFinal/weightMax 非法）；`RejectionSamplerCtx` 新增 `expected_final_state_order`/
> `expected_frame` 每批校验；ToyMC 构造与 generate 共用；C++ `test_rejection_sampler.cpp`
> 第 10–11 组；`test_phase3_toymc.py` 修 TGen `setSeed` 自比较（`b4` vs `b`，实现未改）+ 新增
> metadata wiring static；Phase 3 **20 tests**。新测试数：Phase 3 **20**、Phase 4 **27**
> （objective 16 + fit_driver 11）、audit **6**、`test_runtime_boundaries` 33、总收集 **953**；
> 本地定向证据：Phase 3 **20 passed/83.45 s**（`p34_t44_phase3_cpu.log`）、Phase 4
> **27 passed/10.58 s**（`tmp/phase4_task43_cpu_tests.log`）、audit 6 + boundaries 33 =
> **39 passed/16.60 s**（`rev_lead_cpu1.log`）、构造异常台账 **1 passed/1.26 s**
> （`rev_runtime_guard_test.log`）、`p34_t44_boundaries_cpu.log` **62 passed/12.71 s**；
> CPU 17:20 重建 RC=0（`rev_cpu_build1.log`；`git_revision=0dc4a4c-dirty`、
> `build_time=2026-12-19T09:19:58Z`，构建时工作树=`458fa2c` 内容）、CUDA 17:25 重建 RC=0
> （`rev_cuda_build1.log`；`_cuda.so` 27,640,800 B，`build_time=2026-12-19T09:22:26Z`）；GPU
> 确认 Phase 3 **20 passed/253.66 s**（`rev_phase3_gpu.log`）、Phase 4 **27 passed/41.82 s**
> （`rev_phase4_gpu.log`）、GPU 兼容 37 passed/4 skipped 与 2 passed；**CPU 全量首轮并发
> 2 failed/887 passed/63 skipped/1 xfailed（717.33 s，RC=1；两例 Hessian FD 容差失败：`test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]`、
> `test_numerical.py::test_hessian_fd_report_mult_factor`；空闲单跑 2 passed/3.66 s，已弃用）**，
> 无并发干净全量 `rev_cpu_full_final2.log` **889 passed / 0 failed / 63 skipped / 1 xfailed
> （685.16 s / 11:25，`CPU_FULL_RC=0`）**；**C++ host RC=0**（`rev_cpp_host.log`）；**GPU 13 批
> 等效 863 passed / 10 skipped / 1 xfailed**（新批 47/266.90 s；计入 GPU 上 CPU-only audit
> 6 skipped 则 863/16/1）；**golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点、CPU A/B PASS
> （42.6 s）**。详见 [Phase 3/4 notes §10](doc/architecture-m2-phase3-4-notes.md)。
>
> **公共 Python API 精简（2026-12-19 晚；用户要求；2026-12-20 `devicemanager`→`dev` 更名）**：
> **顶层公共 API 收敛为 4 个小写类 + 2 个必要函数**：`ctpwa.decayinfo`、`ctpwa.dev`、
> `ctpwa.analysis`、`ctpwa.toymc` + `ctpwa.backend()`/`ctpwa.build_info()`；`ctpwa.__all__`
> 精确为 `["decayinfo","dev","analysis","toymc","backend","build_info"]`。其余实现/测试/
> 调试类型（`RuntimeBuilder`/`RuntimeSpec`/`AmpEvaluator`/`AmplitudeRuntime`/
> `ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/`ThetaBindings`/`ThetaSlot`/`Profile`/
> `PhaseSpaceGenerator`/`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/
> `PhaseSpaceBatch`/`Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/
> `ObjectiveEvaluation`/`writeMC`/`ChainView`/`AmplitudeDerivativeBlock`/`BACKEND`/
> `FALLBACK_REASON`）全部移入 `ctpwa._internal`（下划线命名空间、**非公共 API**，仅测试/高级/
> 调试；转发后端全部非下划线符号并保留 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`
> 别名指向同一 pybind 类型）。pybind 类名已注册为小写 `decayinfo`/`dev`/`toymc`（`analysis`
> 不变）；`ctpwa.diagnostics` 子模块保留。`toymc` 公共入口
> `toymc(decay_or_config, plan=None, source="genbod", seed=0, spec=None)`：`source` 接受
> `"genbod"`（默认平坦 GENBOD）、`"genbod-weighted"`（GENBOD proposal 权重作 base_weights）、
> `"tgen"`（ROOT TGenPhaseSpace，≤18 末态；大小写不敏感，另接受 `genbod-flat`/`flat`/
> `weighted`/`tgenphasespace`/`tgen-phase-space` 别名，未知值显式 `ValueError`）；高级/内部仍可
> 传 `ctpwa._internal.PhaseSpaceSource` 对象。`Objective` 不再顶层暴露：公共用户经
> `analysis.getObjective()` 使用，并新增便捷 `addQuadraticPenalty(indices, center, weight=1.0,
> name="")`（与 `addGaussianConstraint` 一样无需 term 类）；`Objective`/term 类仅 `_internal`
> 供测试/高级。`example/fit.py` 改用 `ctpwa.dev()`，`example/gen_phsp_mc.py` 改用
> `ctpwa._internal.PhaseSpaceGenerator`；`tests/scripts` 已迁移，公共面由 `test_cpu_api`（断言
> `__all__` 精确 6 名、旧名不在顶层）、`test_architecture_boundaries`/`test_runtime_boundaries`/
> `test_m2_boundaries`/`test_phase3_toymc`/`test_phase4_objective` 守护；`scripts/run_tests_gpu.sh`
> 用 `_internal.FALLBACK_REASON`，`tests/cpu_backend/dump_results.py` 用 `_internal.BACKEND`。
> **破坏性变更**：旧顶层 `ctpwa.DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/
> `PhaseSpaceGenerator`/`Objective`/`RuntimeBuilder` 等已移除（迁移表见 `CHANGELOG.md` 顶部条目
> 与 §3.6）；历史归档的“公共 API”描述以 §3.6 为准，历史数字与签收边界不变。**更名历史
> （2026-12-20 凌晨；用户要求）**：`f16697d` 初始公共简化时设备管理器公共名为
> `ctpwa.devicemanager`；随后 **`43da714`**（`refactor(api): rename public devicemanager to
> dev`；8 files，+26/-24）进一步更名 **`ctpwa.dev`**（`__all__` 更新；旧顶层
> `ctpwa.devicemanager` 移除；`_internal` 同时保留 `DeviceManager` 与 `devicemanager` 别名）。
> **代码/测试提交**：`f16697d`（`refactor(api): simplify public facade to
> decayinfo/devicemanager/analysis/toymc`——f16697d 原文提交标题，当时公共名含 `devicemanager`；
> 43 files，+650/-406；移除误入的备份二进制）+ `3df118b`（`fix(ab): keep ab_m1_capture compatible
> with pre-simplification parent`；仅 A/B 脚本动态解析 `decayinfo`/`DecayInfo`）+ `43da714`
> （更名）；文档提交紧随 `43da714`（上轮文档 `6ca7bc4` 为 f16697d 时代归档）。
> **f16697d 时代最终门禁（历史）**：CPU `_cpu.so` 20:22（`api_cpu_build3.log` RC=0）、CUDA
> `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；27,709,232 B）；`api_cpu_full_final.log` →
> 890 passed / 0 failed / 63 skipped / 1 xfailed，734.00 s，`API_CPU_FULL_RC=0`；C++ host RC=0；
> GPU 13 批 864 passed / 10 skipped / 1 xfailed（新批 48/307.40 s）；golden 4 配置 CHECK OK、
> fingerprint 7/7 一致 0 坏点、CPU A/B PASS（48.0 s；首跑 `api_ab.log` 失败由 `3df118b` 修复）。
> **43da714 更名轮已回填**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；**6,841,928 B**；
> `git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37
> （`dev_cuda_build1.log` RC=0；**27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；CPU 定向
> `dev_test1.log` **103 passed / 9 skipped / 110.86 s**（`test_cpu_api` 9 pass+1 skip、
> `test_runtime_boundaries`、`test_phase3_toymc`、`test_phase4_objective`、`test_structure`、
> `test_precision`；收集 954）；**CPU 最终全量 `build/dev_cpu_full_final.log` → 890 passed /
> 0 failed / 63 skipped / 1 xfailed in 785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；**GPU 13 批
> 唯一汇总 864 passed / 10 skipped / 1 xfailed**（新批 `dev_gpu_p34_batch.log` **48 passed/
> 303.37 s**；+audit 6 skipped → 864/16/1；part1/2/3 见 §3.6/notes §11.6）；**golden 4 配置
> CHECK OK、fingerprint 7/7 一致 0 坏点（hess ≤3.347e-10）、CPU A/B PASS 48.5 s**；**C++ host
> 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；文档提交紧随 `43da714`。
> **G3/G4（及既有 Gate）正式签收待维护者。**
> **真实多卡/集群验证（2026-12-20；2×A100-40GB；Slurm `gpupwa` 分区、`--gres=gpu:a100:2`、
> `--qos=pwadedicate`；CUDA sm_80；`backend=cuda`、`device_count=2`/`numDevices=2`）**：V100
> `gpu` 分区 100+ pending，改用空闲 A100。作业 **1216779**（`m1_mgpu_1216779.out`、
> `job_m1_mgpu.sh`）首轮：构建 + `multigpu_parity.py` + `multigpu_results.py` + 全量 pytest；
> 修复前全量 **887 passed / 65 skipped / 1 xfailed / 1 failed**，19 文件多卡相关子集
> **258 passed / 1 failed**。唯一失败为 `test_p2c_hardening.py::
> test_batch_api_chunking_equivalence_and_generate_mc` 硬编码 `batchApiMaxEvents=10000`；实际
> `cap=max_g(batch_a_events_gpu)`，2 卡 eff2 按卡切分 = **5000**。**`e67e767`** 改为从
> `batchScanEvents`/`nGpus`/每卡 streaming chunk 复算并与计划对齐（与 `ExecutionPlan.cu` 同
> 公式），分块/尾块（`cap+cap//2`）动态切；单卡仍断言 10000；lead review 通过；本地回归 CPU
> 33 passed/45.07 s（`build/mgpu_fix_cpu_targeted.log`）、单卡 GPU（RTX 5060，sm_120，HEAD
> `e67e767`+`c2a761a`）33 passed/138.25 s、multigpu 脚本单卡 skip rc=0
> （`build/mgpu_fix_gpu_targeted.log`）。作业 **1231296**（`m1_verify_1231296.out`、
> `job_m1_verify2.sh`）修复后：定向 `test_p2c_hardening.py + test_p2c_execution_plan.py`
> 33 passed（6:02）；全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed，1:37:27，
> B_RC=0**（总 954）。**`multigpu_parity.py` PASS**：static_nodes NLL rel=0/grad 1.67e-8、
> with_trans NLL 1.04e-15/grad 1.18e-7、ident4 NLL rel=0/grad 3.18e-8，worst rel 1.175e-7
> （阈值 nll 1e-8、grad 2e-7）；**`multigpu_results.py` PASS**：eff2_weighted 1.07e-11、
> free_phsp_weighted 2.61e-13、small_truth 0、auto_hessian 3.03e-15。双卡下原本 skip 的 3 个
> 用例实际执行并通过：`test_truth_batch_smaller_than_gpu_count`、
> `test_recalc_amp_restores_primary_device`、`test_sequential_analyses_restore_primary_device`。
> **`c2a761a`** 同步门禁：`scripts/run_tests_gpu.sh` 在 13 批后自动调用 parity/results（单卡
> skip rc=0；≥2 卡断言）；`scripts/cluster/job_validate_all.sh` 资源改
> `--cpus-per-task=16 --mem=50000` + `MAX_JOBS=8`、补 A100 override 说明（旧
> `--mem-per-cpu=50000 --ntasks=1` 在 `MaxMemPerCPU=40960` 下仅 2 CPU，CUDA 构建 9 min 才
> 8/62；新资源约 11 min 编完）；`scripts/cluster/README.md` 同步；文档提交紧随 `c2a761a`。
> **残余（仍待）**：G0 大样本性能基线 / GPU benchmark / GPU A-B（本次仅全量 pytest +
> parity/results，未做 G0 大样本 benchmark/GPU A/B）；原生 float `.so`；CUDA alloc ledger
> 构建；`test_memory_monitor`（40GB）；统一 `job_validate_all.sh` 新资源参数与
> `run_tests_gpu.sh` 新接入的集群端到端复验；正式签收待维护者。
> **G1 状态**：**阻断项已关闭、验收条件已具备**（M1 底座修复/hotfix 前历史）——纯 host
> 模型层/测试、clean-parent 静态/打印/ROOT A/B、CPU 全量（781 passed/63 skipped/1 xfailed）、C++ host 门禁（纯 host
> 5940 checks / state 539 checks、全量 rc=0，最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）、golden 34
> 配置 `--check` 与单卡 GPU 门禁（756 passed/10 skipped/1 xfailed，含 slow 1）全过。
> **G0 状态**：仍缺**大样本性能基线**（当前仅单卡小样本 GPU benchmark，已用 Phase 2C 构建
> 重跑；本次多卡验证仅全量 pytest + parity/results，未做 G0 大样本 benchmark/GPU A/B）；
> **真实多卡 GPU 门禁已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296，见上）**；
> **G0/G1 尚未正式签收，正式签收由维护者确认**。G2A/G2B 以 M2 notes §4/§3.6/§5 与最终门禁记录为准
> （M2 合并时历史记录保留在 M2 notes §3；M1 clean-parent A/B 证据不受 M2 hotfix/2C 影响，
> post-2C M1-M2 A/B 已 PASS）。
> M1 接口合同/基线/复核见 [doc/architecture-m1-notes.md](doc/architecture-m1-notes.md) /
> [doc/architecture-m1-baseline.md](doc/architecture-m1-baseline.md) /
> [doc/architecture-m1-ab.md](doc/architecture-m1-ab.md)；M2 运行期与状态协议实现、
> 验证结果与 2C 交接见 [doc/architecture-m2-notes.md](doc/architecture-m2-notes.md)；
> G2A/G2B 设计侦察见 [doc/architecture-m2-phase2b-design.md](doc/architecture-m2-phase2b-design.md)；
> **Phase 2C 实现、G2C 逐条对照、验证证据与残余风险见
> [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md)**。
> **Phase 3/4（G3/G4）实现、逐项对照、验证证据与残余见
> [doc/architecture-m2-phase3-4-notes.md](doc/architecture-m2-phase3-4-notes.md)**。
> Phase 2C 已实现，CPU/纯 host + 单卡 GPU 门禁 + A-B + benchmark 已完成；**真实多卡/集群已由
> 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296）；G0 大样本/GPU benchmark/GPU A-B
> 等仍未跑**（正式签收待维护者）；**Phase 3/4 初版已归档；turn-17 复审修复已实现并完成最终门禁
> 归档（提交 `458fa2c`；G3/G4 正式签收待维护者；F1–F5 后续 feature track 待续）**。
> 前置文档：[MODULARIZATION.md](MODULARIZATION.md)  
> 目标读者：CTPWA 维护者、后续重构开发者、协作智能体

本文是 [MODULARIZATION.md](MODULARIZATION.md) 的后续实施计划。它不推翻此前已经完成的
Resource/Workspace 模块化，而是把后续工作收敛到三条主线：

1. **模型只静态展开一次**：`ConfigParser -> DecayInfo`；
2. **振幅运行时独立于数据与拟合**：`DecayInfo + ParameterizationSpec -> ParameterPlan -> AmpProgram -> AmplitudeRuntime`；
3. **拟合、ToyMC、输出成为运行时的消费者**：`analysis`、`ToyMC`、`output`。

同时为四类明确需求预留接口：

- 条件似然 / 通用目标函数；
- CPU-GPU 混合执行和显存分级；
- 辐射衰变等具有更少参数或特殊振幅实现的扩展；
- 外部相空间生成器（如 `TGenPhaseSpace`）和独立 ToyMC。

本版相对 v0.2 的关键修订：

- 明确 `AmpEvaluator` 为公共、move-only、owning facade（PImpl/`unique_ptr` 独占一个
  `AmplitudeRuntime`），不是 non-owning view，也不用 `shared_ptr` 共享 runtime；
- 引入 `ParameterizationSpec`：`fit_mode`（FREEPARAMS/VSPACE/未来）由它选择，
  `parameterPlan(spec)` 派生不可变 `ParameterPlan`，不重新展开物理模型；
- `DecayInfo` 保留默认参数计划，默认 `print()/paramNames()` 行为不变；跨 fit/ToyMC
  共享参数时必须使用同一 `ParameterPlan`；
- Phase 2A 先定义最小 `RuntimeSpec`/`BatchExecutionPlan`，Phase 2C 再扩展 Fit/Resident 计划、完整 `RuntimeSpec` 和内存账本；
- 固定 `FitSnapshot` 为 analysis 内部、调用作用域内、非 owning、带版本检查的只读视图，
  不进入公共 API；
- `CouplingMap` 第一版只允许复线性映射；显式外部文件缺失/非法一律失败；
  `writeInterfResult` 重构期间保留并标记 deprecated；设备编译/JIT 缓存与 Runtime 资源归属明确；
  TGenPhaseSpace RNG 状态显式推进。
- 在 §3.4 补充国产 GPU 等新加速后端（主要是 Fit）的接入边界：以 `ExecutionBackend` + fit 主链路
  kernel 集接入，不在 `AmplitudeRuntime` 里新增 `xxFit` 分支或第二套模型/runtime。

---

## 1. 目标、非目标与已定设计决定

### 1.1 目标

- 一个物理模型只编译一次，所有消费者共享同一份静态模型。
- `DecayInfo` 作为纯静态模型，可脱离 `analysis`、数据文件和 GPU 使用。
- 静态模型可以共享；可变振幅运行时不能跨消费者共享。
- 振幅模型的构建与“对某批四动量求振幅”分离；模型可只构建一次，批量复用。
- `analysis` 只负责事件数据、拟合状态、目标函数和输出编排，不重复解释模型。
- ToyMC 只依赖振幅强度窄接口、相空间来源和舍选器，不依赖 `analysis`。
- 设备切换、分配、跨设备复制/归约和设备查询由统一 backend 原语提供；物理 kernel 留在各自数值模块。
- 拟合/模型状态有唯一所有者；θ、常驻 A、Gram 的同步分层且可测试。
- 配置解析/校验失败必须显式失败，不能生成“有效但空”的分析对象。
- 后续新增条件似然、CPU/GPU 内存分级、特殊振幅基时，不改动无关层。
- `fit_mode` 等参数化选择不会触发物理模型重展开，由 `ParameterizationSpec -> ParameterPlan` 显式处理。
- 保持公开 Python API、YAML 语义、ROOT 输出命名和当前物理结果不变，除非有明确评审的变更。

### 1.2 非目标

- 不做一次性大重写；不要求立即删除现有类。
- 第一阶段不引入完整插件框架；先提供少数稳定扩展点和静态/动态策略。
- 不为“文件更小”而拆开性能关键 kernel；先修语义、所有权和边界。
- 不把 ToyMC 变成新的拟合框架，也不要求它依赖任何数据样本。
- 不在本计划中顺便修改物理模型、默认精度策略或参数默认语义。
- 不承诺第一版支持 CPU 与 GPU **同时执行** kernel；第一阶段只做 host 存储 + 分块送 GPU 计算。
- 不立即把 helicity/multipole 等物理形式化作为公共一等接口；先保留扩展点，真实需求出现时单独立 ADR。
- 国产 GPU 等新加速器不在 M1–M4 的验收范围内；如要做，按 §3.4.1 单独立 ADR/feature track，先在
  目标平台上做最小 kernel 集和 parity/性能 spike。
- 不承诺在同一 `AmplitudeRuntime` 中动态切换参数化模式；不同 `ParameterizationSpec` 使用各自的
  `ParameterPlan`/runtime，跨模式切换需要新构建。
- 不用放宽测试容差、自动更新 golden 或跳过失败用例来替代根因分析。

### 1.3 已确定设计决定（2026-12-17 第二轮评审）

1. 公共静态模型统一叫 `DecayInfo`。内部用不可变 PImpl `Plan`；内部实现名可叫 `ModelPlan`，
   但不再作为第二个公共模型或另一套入口。`DecayInfo` 持有物理模型、模式无关参数元数据、
   默认 `ParameterPlan`（保持当前默认 FREEPARAMS 行为）和 `Profile`。物理链只展开一次。
   **M2 hotfix（INV-01）**：每 JP 的节点 `DecayNodeHost`/Amp2BD、SL 组合表、共振组合、全同组
   与 nSigma 也只在 `DecayInfo` 构造期展开一次并保存在 `ChainInfo`（`nodes_per_jp`/
   `sl_combinations_per_jp`/`resonance_combos_per_jp`/`identical_groups`）；`AmpProgram` 只
   消费这些结果并预计算置换拓扑，不重新推导；`ModelHost` 的 host 推导仅由 `Info.cu` 调用。
2. `ParameterizationSpec` 表示 `FREEPARAMS` / `VSPACE` / 未来其他参数化；
   `DecayInfo::parameterPlan(spec)` 返回不可变 `ParameterPlan`。VSPACE 不得重新展开
   JP/SL/共振组合；`ParameterizationSpec` 不属于 `RuntimeSpec`。使用同一参数向量跨
   fit/ToyMC 取数时必须使用同一个 `ParameterPlan`。默认 `DecayInfo.print()`/`paramNames()`
   保持现有默认模式行为。
3. `analysis` 与 `ToyMC` 共享 `DecayInfo`，以及同一参数计划下的内部不可变 `AmpProgram`
   （block/slot/模板）；**各自持有一份独立的 `AmplitudeRuntime` 和 workspace**。
   禁止共享可变 runtime。
4. `RuntimeBuilder` 持有一份不可变 `AmpProgram`；每次 `makeRuntime`/`makeEvaluator` 都创建
   新的独立 runtime；不设置进程级模型/runtime 单例，也不依赖全局缓存；独立创建的 builder
   可以各自构建 `AmpProgram`。
5. `AmpEvaluator` 是公共、move-only、owning facade：PImpl 的 `std::unique_ptr<Impl>`
   独占一个 `AmplitudeRuntime`；不是 non-owning view，也不通过 `shared_ptr<AmplitudeRuntime>`
   共享 runtime。它可以持有 `shared_ptr<const AmpProgram>` 维持不可变程序生命周期。
   对外只暴露 `intensity` 及必要只读元信息。
6. `AmplitudeRuntime` 的设备 buffer、batch offsets、振幅输出、求导临时区和异步状态属于单个
   消费者。runtime 第一版声明为不可重入/非线程安全；不同 runtime 实例之间不得共享函数级
   static buffer。**API 定位（M2 hotfix，2026-12-18 决定）**：稳定公共窄接口是
   `AmpEvaluator.intensity`；`AmplitudeRuntime`（含 `evaluateAmplitudes`/
   `amplitudeDerivatives`/batch/workspace 管理）与 `RuntimeBuilder.makeRuntime` 保留 Python
   绑定供内部隔离测试与 2C 接线，但明确标为**内部/不稳定测试 API（非稳定公共接口）**，
   接口可能随 2C 调整；`RuntimeSpec`/`BatchExecutionPlan`/`WorkspaceLayout` 属内部计划元数据；
   workspace 与内部设备 buffer 不进入稳定公共接口。
7. `∂A/∂θ` 属于 `AmplitudeRuntime`；NLL gradient/Hessian 属于 `Objective`/拟合内部层。
   两者不能混称为“梯度”。
8. `ParameterPlan` 分成两类映射：
   - `CouplingMap`：独立耦合参数 → 振幅系数。**M1 实施澄清**：现有 FREEPARAMS 的
     `chain×step` 是显式乘法因子结构（`amp_chain/amp_chain_ratio/amp_step_params`），
     `isComplexLinear()` 区分复线性（`n_step_free==0`/VSPACE）与乘积形式；不提供通用
     非线性映射，其它非线性（如特殊振幅基）仍另立 ADR。详见
     [doc/architecture-m1-notes.md](doc/architecture-m1-notes.md)；
   - `ThetaBindings`：自由 θ → 各共振态参数槽，含共享/owner/ghost、上下界。
   `trans` / `fix_var` / `free_var` / `var_equal` 的物理参数语义分别落在两类映射中。
   nuisance/profile 等统计参数由 `Objective`/拟合层扩展，不放入 `DecayInfo`。
9. `EventData` 拥有四动量、权重和数据侧积分常量（不可变）；`AnalysisState`/FitCache 只拥有
   当前参数/θ、常驻 A、Gram 和版本号。同步拆成 `ensureAmplitudes(theta)` 与 `ensureGram()`。
   `FitSnapshot` 是 analysis 内部、调用作用域内的只读版本视图：不拥有/复制 A/Gram，不进入
   公共 Python API，带 θ/A/Gram version 检查；长期对象/异步任务不得保存它，Writer 需要
   长期保存时使用 host `FitResult`。允许输出更新缓存，但不得让 θ、A、Gram 处于不同参数点。
10. `ExecutionPlan` 按运行场景构建：Fit 和 ToyMC 各自从
    `DecayInfo::Profile + ParameterPlan + RuntimeSpec` 生成。Phase 2A 先定义最小
    `RuntimeSpec`（batch/backend/precision/batch size）和 `BatchExecutionPlan`
    （batch offsets、A 表字节、intensity 独立输出预算、workspace 布局）；**M2 hotfix
    （INV-05）**：`BatchExecutionPlan` 新增 `WorkspaceLayout{theta_off,v_ext_off,upcast_off,
    total}` 与 `workspace_layouts_per_gpu`，由 `ExecutionPlan.cu` 唯一计算 workspace
    offsets/预算（theta|v_ext|upcast 三区，256B 对齐；intensity 输出为独立预算），runtime
    只校验并消费 plan 的 layouts/bytes/offsets，不再另算第二套布局公式。Phase 2C 再扩展
    完整 `RuntimeSpec`、Fit/Resident 计划、Gram/Hessian workspace、完整内存账本和实际分配
    对账。不承载唯一的全局布局。
11. Backend 统一提供 device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH` 等
    可移植原语以及 grid/batch/placement 策略；物理 kernel 保留在 amplitude/fit 等数值模块，
    不搬进 `src/device`，也不在逐事件热路径引入 virtual dispatch。
12. 第一版 CPU-GPU 只支持 host 存储 + 分块送 GPU；真正的 CPU/GPU 同时执行需要另立 ADR，
    解决当前单进程只加载一个后端 `.so` 的约束。
13. `AmpProgram` 只保存不可变 host block/slot/模板；设备 module、handle、workspace 归各
    runtime/backend，不放进 `AmpProgram`。不可变、内容寻址的磁盘编译缓存可以共享；
    同一可执行代码可以按缓存复用，但设备运行状态必须逐 runtime 独立。
14. 当前阶段只实现现有 LS 振幅基。保留 strategy/formalism 扩展点和复线性 `CouplingMap`；
    helicity/multipole 等不在本计划中承诺实现。
15. 对显式声明的外部文件（Resonances、Constraints 的外部链文件、Plot 外部文件等）缺失或
    非法一律失败；只有未声明的可选节点允许不存在。`writeInterfResult` 在重构期间保留并标记
    deprecated，删除另开兼容性 PR，不与 Runtime 重构混在一起。
16. TGenPhaseSpace/ROOT RNG：`PhaseSpaceSource` 自有 RNG 状态持续推进；接管 `gRandom` 时
    必须保存/恢复调用方状态，不能每批重设同一 seed。第一版 `PhaseSpaceSource` 与采样器明确
    非线程安全。
17. **公共 Python API 精简（2026-12-19 晚，用户要求；2026-12-20 设备管理器更名 `dev`）**：
    顶层公共只保留 4 个小写类 `ctpwa.decayinfo`/`dev`/`analysis`/`toymc` 与 `backend()`/
    `build_info()`（`__all__` 精确 6 名）；其余实现/测试/调试类型统一放 `ctpwa._internal`
    （下划线、非公共 API，保留 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 别名；C++
    `DeviceManager` 类型名不变）；`toymc` 用 `source="genbod"|"genbod-weighted"|"tgen"` 字符串
    （对象重载仅 `_internal` 高级用法）；`Objective` 不再顶层暴露，公共经
    `analysis.getObjective()` + `addGaussianConstraint`/`addQuadraticPenalty` 使用。**更名历史**：
    `f16697d` 初始公共名为 `devicemanager`，`43da714` 进一步更名 `dev`（旧顶层
    `ctpwa.devicemanager` 移除）。理由：顶层接口曾被历史 debug/实现类型淹没，需保持公共面小且
    稳定；内部/调试类型不承诺兼容。历史归档的“公共 API”描述以 §3.6 为补充，不改写历史数字。

---

## 2. 当前基线与问题摘要

以下为当前基线的已核对事实与风险。B4 目前按**静态可达风险**管理：开发验证中已有交错调用
不一致线索，Phase 0 会把它固化成回归后再升级为确定缺陷。

| 编号 | 当前事实 | 直接后果 |
|---|---|---|
| B1 | `DecayInfo` 独立展开 JP/SL/共振组合；`analysis::calculateAmplitudes` 又重新构造 AmpCasDecay、Amp2BD、全同组和共振组合 | 物理语义有两份实现，修改一处可能漏另一处 |
| B2 | `DecayInfo` 对 Custom 忽略 `free` 并列出全部 theta；fix_var/var_equal/trans 也会让 `DecayInfo.resonanceParamNames` 与实际 slots 不一致 | 诊断参数、AI/脚本参数索引与实际拟合向量不一致；最终 analysis 名字靠二次重建才正确 |
| B3 | A/phsp/SL 的实际分配仍各自算尺寸；`cudaMemGetInfo` 失败在 DeviceManager 被记成 0，容量检查又回退到总显存 | 预检不是唯一真相；设备查询错误被掩盖成正常容量 |
| B4 | θ/A/Gram 的同步规则散落在 `getNLL`、`getHessian`、`writeResult`、`writeInterfResult` 等处 | 静态可达状态一致性风险；常规单一路径不一定出错，但 API 组合可能返回混合参数点结果 |
| B5 | `ConfigParser` 捕获后段 YAML 异常后只打印 warning；`isValid()` 只检查粒子表非空 | 可以构造出 `isValid()==true` 但 0 条链、0 个振幅的半配置 |
| B6 | ToyMC 底层编排已与 `analysis` 解耦，但公开入口只有 `analysis.generateMC`；`ToyMC` 内部固定创建 `PhaseSpaceGenerator`；`getIntensity` 每批临时创建 AmpCalc | ToyMC 仍需初始化完整 analysis、读 data/phsp/bkg、建 Gram；无法直接注入 TGenPhaseSpace；模型可能每批重建 |
| B7 | `ResultBuilder`/`PhspGramBuild` 仍通过 include `Analysis.h` 获取 helper；`AmpGen.cu` 仍混合 host 资源、block 注册、重算、梯度、Hessian | 文件拆了，依赖方向和编译耦合没有真正收口 |
| B8 | 静态模型主要围绕 LS 链展开；没有可替换的振幅策略、参数映射分层和目标函数接口 | 辐射专用振幅、条件似然、内存分级等扩展容易重新侵入分析/拟合层 |
| B9 | `analysis(config, fit_mode)` 的 FREEPARAMS/VSPACE 会改变 CouplingMap、自由参数数量、参数名和顺序，但当前不是 `DecayInfo` 的静态输入；VSPACE 映射在分析初始化时另行派生 | 独立 runtime/ToyMC 复用同一组参数时容易使用不同参数化解释 |

这些问题的共同点是：**同一个语义或同一份状态有多个解释点/修改点**。本计划不是逐个打补丁，
而是为这些语义和状态建立唯一归属。

---

## 3. 目标架构

### 3.1 总数据流

```text
config.yml + 外部文件
        │
        ▼
ConfigParser + Validator
        │  fail-fast
        ▼
DecayInfo（唯一公共静态模型；内部不可变 PImpl Plan；物理链只展开一次）
  ├─ 链、共振态、JP/SL、全同组/nSigma
  ├─ default ParameterPlan（默认 FREEPARAMS，保持现有 print/paramNames 语义）
  ├─ Profile（nAmp、nSL、nSigma 等静态计数）
  └─ print()/ChainView/exactchains
        │
        ├── parameterPlan(ParameterizationSpec)
        │      → ParameterPlan（不可变；FREEPARAMS / VSPACE / 未来）
        │         ├─ CouplingMap（复线性映射）
        │         └─ ThetaBindings
        │
        └── RuntimeBuilder(DecayInfo, ParameterPlan)
               ├─ AmpProgram（内部不可变 host block/slot/模板）
               ├─ makeRuntime(RuntimeSpec{Fit})
               │      → AmplitudeRuntime@Fit（analysis 的独立 runtime）
               └─ makeEvaluator(RuntimeSpec{ToyMC})
                      → AmpEvaluator（owning facade，独占一个独立 runtime）

Analysis（own AmplitudeRuntime@Fit）
  ├─ EventData（不可变四动量/权重/积分常量）
  ├─ AnalysisState（可变 θ/A/Gram/version）+ FitSnapshot（内部调用作用域视图）
  ├─ Objective（NLL/Hessian；未来条件项）
  └─ ResultComputer/MatrixIntegrator → Writers

ToyMC（通过 AmpEvaluator own 独立 AmplitudeRuntime@ToyMC）
  ├─ PhaseSpaceSource → PhaseSpaceBatch（base_weights/order/frame）
  ├─ RejectionSampler
  └─ Writer

RuntimeSpec{Fit|ToyMC} + DecayInfo::Profile + ParameterPlan
  → BatchExecutionPlan（Phase 2A）/ ResidentExecutionPlan（Phase 2C）
  → 实际分配与 workspace
```

> `DecayInfo` 是唯一公共静态模型；`AmpProgram` 是内部不可变实现细节；`AmpEvaluator` 是
> 公共、move-only、owning 的窄强度 facade，内部独占一个 `AmplitudeRuntime`。

`DecayInfo` 内部 PImpl 形式示意：

```cpp
class DecayInfo {
    struct Plan;                       // 内部实现名可叫 Plan/ModelPlan；含默认参数计划/Profile
    std::shared_ptr<const Plan> plan_;
public:
    bool isValid() const;
    // 只读查看/打印接口
};
```

### 3.2 模块职责

| 模块 | 负责 | 不负责 |
|---|---|---|
| `ConfigParser` / `Validator` | 读取 YAML/外部文件、默认值、结构校验、错误报告 | 数据读取、GPU、振幅计算 |
| `DecayInfo` | 公共静态物理模型；内部持有模式无关参数元数据、默认 `ParameterPlan`、`Profile`、链/共振/JP/SL/全同组、振幅顺序/名字；通过 `parameterPlan(spec)` 派生其他参数计划 | 事件、设备、Gram、拟合状态、可变 runtime |
| `DecayInfo::ParameterizationSpec` | `FREEPARAMS` / `VSPACE` / 未来参数化模式；输入给 `parameterPlan(spec)` | 设备/内存计划、物理模型重展开 |
| `DecayInfo::ParameterPlan` | 由 `DecayInfo + ParameterizationSpec` 派生的不可变 `CouplingMap`（复线性）、`ThetaBindings`（θ→槽/共享/bounds）、free/fixed 与约束映射 | 统计 nuisance 参数、数据积分、设备分配 |
| `DecayInfo::Profile` | 由模型推导的静态资源计数（nAmp/nSL/nSigma 等） | 事件数/精度/设备/执行策略 |
| `RuntimeBuilder` | 持有/构建一份内部不可变 `AmpProgram`；按 `ParameterPlan` 与 `RuntimeSpec` 提供 `makeRuntime`/`makeEvaluator`；每次调用创建独立 runtime；Phase 2A 生成最小 `RuntimeSpec`/`BatchExecutionPlan` | 数据积分、拟合目标、输出文件、进程级单例 |
| `AmpProgram` | 针对一个 `ParameterPlan` 的不可变 host block/slot/模板；同一 builder 下可共享 | 可变设备 buffer、batch offset、workspace、异步状态、设备 module/handle/JIT 运行状态 |
| `AmplitudeRuntime` | 每个消费者独立持有一份：设备资源、batch/workspace、振幅/导数求值；拟合富接口内部使用 | 多消费者共享、解析配置、构建 Gram、定义 NLL |
| `AmpEvaluator` | 公共、move-only、owning facade；PImpl 用 `unique_ptr<Impl>` 独占一个 `AmplitudeRuntime`；对外只暴露 `intensity(momenta, params)` | non-owning view；通过 `shared_ptr` 共享 runtime；第二套模型；暴露 workspace |
| `ExecutionBackend` | device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH` 原语、grid/batch/placement 策略 | 物理解释、参数语义；不要求把所有物理 kernel 搬入 |
| `RuntimeSpec` + `ExecutionPlan` / `MemoryLedger` / `ExecutionPlanApply`（Phase 2C；`MemoryLayout` 已删除） | 按 Fit/ToyMC 场景描述 backend/device/precision、resident/batch、batch/streaming、EventLayout；Phase 2A 定义最小 `RuntimeSpec`/`BatchExecutionPlan`，Phase 2C 扩展完整 `RuntimeSpec`、Fit/Resident 计划（v2.2 为 19 regions；v2.1 为 18；初版 15）、完整账本与实际分配；app 层只经 `ExecutionPlanApply` 消费计划 | 全局唯一布局、物理模型展开、参数化模式选择、第二套尺寸公式 |
| `EventData` | 不可变四动量（data/phsp/bkg）、样本权重、样本侧积分常量 | 当前 θ/A/Gram 等可变拟合缓存 |
| `Analysis` | 组合根；加载事件、持有本对象的 `AmplitudeRuntime`、`AnalysisState`、装配 `Objective` 和输出 | 重复模型展开、直接管理低层设备细节 |
| `AnalysisState` / FitCache | 当前 params/θ、常驻 A、Gram、版本号；`ensureAmplitudes`/`ensureGram` | 权重、配置解析、物理模型定义 |
| `FitSnapshot` | analysis 内部、调用作用域内的只读版本视图；携带 θ/A/Gram version，访问器检查版本，不拥有/复制 A/Gram；仅同步 ResultComputer/MatrixIntegrator 作用域有效 | 公共 Python API、长期/异步持有、第二份大型缓存 |
| `Objective` / `LikelihoodTerm` | NLL、Hessian、约束项、未来的条件/ profile 项；拟合器调 value/grad/Hessian | 模型构建、设备切换；统计 nuisance 参数的正确归属在其扩展参数层 |
| `ToyMC` | 相空间源、强度窄接口、舍选/加权、统计和写出；持有本对象的 `AmpEvaluator`（从而独占 runtime） | 初始化 `analysis`、读 data/phsp/bkg/Gram、共享 runtime |
| `PhaseSpaceSource` | 返回 `PhaseSpaceBatch`；显式 base weight、末态顺序、参考系和 RNG 状态；第一版非线程安全 | 振幅、拟合、输出策略 |
| `ResultComputer` / `MatrixIntegrator` | 从一致的 `FitSnapshot` 计算派生结果 | 直接写文件、改变共享状态 |
| `RootResultWriter` / `MCWriter` | 只消费 host 结果（如 `FitResult`）并写文件 | 重算振幅、重新解释模型、长期持有 FitSnapshot |

### 3.3 关键接口约束

#### 3.3.1 静态模型唯一入口

- 对外只有一个静态模型对象 `DecayInfo`。
- 内部 Plan 用不可变 PImpl 共享；多个 `analysis`/`ToyMC` 可以共享同一个 `DecayInfo`。
- `DecayInfo` 持有物理模型、模式无关参数元数据、默认 `ParameterPlan`（当前默认 FREEPARAMS）
  和 `Profile`；其他参数化由 `parameterPlan(ParameterizationSpec)` 派生。默认
  `print()/paramNames()` 保持现有默认行为。
- `DecayInfo::print()`、`chains()`、`exactchains()` 等只读视图不再触发第二套展开。
- 如果代码中仍出现 `ModelPlan`，只能是 `DecayInfo::Plan` 的内部别名，不能新增公开类型/入口。

#### 3.3.2 共享静态模型，不共享可变 runtime

- 共享：`DecayInfo`、同一 `ParameterPlan` 下内部只读 `AmpProgram`。
- 不共享：`AmplitudeRuntime` 的设备 buffer、当前 batch offset、振幅表、求导临时区、workspace、异步状态。
- `RuntimeBuilder` 持有一份不可变 `AmpProgram`；每次 `makeRuntime`/`makeEvaluator` 都创建
  新的独立 runtime。不设置进程级模型/runtime 单例，不依赖全局缓存；独立创建的 builder
  可以各自构建 `AmpProgram`。
- 返回的 runtime/evaluator 可以持有 `shared_ptr<const AmpProgram>` 以延长不可变程序生命周期；
  但不得持有或共享 `shared_ptr<AmplitudeRuntime>`。
- `AmpProgram` 只包含不可变 host block/slot/模板，不包含设备 module/handle、workspace 或
  JIT 运行状态；设备编译缓存只有不可变、内容寻址的磁盘缓存可以共享。
- `analysis` 和 `ToyMC` 可以各自通过 `RuntimeBuilder` 从同一个 `DecayInfo`/`ParameterPlan`
  构建独立 runtime。
- 这样既避免重复模型构建，也避免重新引入 `getIntensity` 临时修改 `EventLayout` 的问题。
- Runtime 第一版明确声明“单实例不可重入、非线程安全”；不同实例之间不能共享函数级 static buffer。

典型所有权关系：

```cpp
RuntimeBuilder builder(decay_info, parameter_plan);   // 持有一份不可变 AmpProgram
auto fit_runtime = builder.makeRuntime(fit_spec);    // analysis 用的独立 runtime
auto toy_eval    = builder.makeEvaluator(toy_spec);  // owning facade，独占另一个 runtime
```

两个返回对象只共享不可变 `AmpProgram`，不共享 runtime/workspace。独立创建的两个 builder
可以各自构建 `AmpProgram`；不为了“只构建一次”引入进程级缓存。

#### 3.3.3 公共窄接口与拟合内部接口

对外（以及 ToyMC/简单模型查询）只暴露：

```text
AmpEvaluator::intensity(momenta, params) -> CPU float64 [N]
```

`AmpEvaluator` 是公共、move-only 的 owning facade，不是 non-owning view：

```cpp
class AmpEvaluator {
    struct Impl;                    // Impl 独占一个 AmplitudeRuntime
    std::unique_ptr<Impl> impl_;
public:
    std::vector<double> intensity(const MomentaBatch&, const std::vector<double>& params) const;
    // 必要的只读元信息；不暴露 workspace
};
```

它可以通过 `shared_ptr<const AmpProgram>` 保持不可变程序生命周期，但**不得**通过
`shared_ptr<AmplitudeRuntime>` 共享可变 runtime。

内部拟合接口：

```text
evaluateAmplitudes(...)
amplitudeDerivatives(...)        // ∂A/∂θ 等
batch / workspace management
```

- 公众 API 不暴露 workspace 和内部设备 buffer。
- `∂A/∂θ` 由 `AmplitudeRuntime` 提供；NLL gradient/Hessian 由 `Objective`/拟合层提供。
- 不为了“统一接口”把 workspace 或批次状态拿到 `DecayInfo` 上。
- **M2 hotfix API 定位（2026-12-18）**：稳定公共窄接口是 `AmpEvaluator.intensity`；
  `AmplitudeRuntime`（含 `evaluateAmplitudes`/`amplitudeDerivatives`）与
  `RuntimeBuilder.makeRuntime` 保留 Python 绑定供内部隔离测试与 2C 接线，但明确标为
  **内部/不稳定测试 API（非稳定公共接口）**；`FitSnapshot`/`FitResult` 不进入公共 API；
  `RuntimeSpec`/`BatchExecutionPlan`/`WorkspaceLayout` 为内部计划元数据。详见
  [doc/architecture-m2-notes.md](doc/architecture-m2-notes.md) §4。

#### 3.3.4 ExecutionPlan 按场景构建

`RuntimeSpec` 至少包括 backend/device、精度、resident 或 batch 模式、batch size/streaming 策略、
可选 `EventLayout`；参数化模式属于 `ParameterizationSpec/ParameterPlan`，不属于 `RuntimeSpec`。
Fit 和 ToyMC 各自创建自己的 `ExecutionPlan`：

- Fit：data/phsp/bkg + 常驻 A + Gram + Hessian workspace；
- ToyMC：当前 batch、局部 A、强度输出，不含 Gram。

实现顺序必须避免再制造临时布局：

- **Phase 2A** 先定义最小 `RuntimeSpec`（batch/backend/precision/batch size）和
  `BatchExecutionPlan`（batch offsets、A 表字节、intensity 独立输出预算、workspace 布局
  `WorkspaceLayout{theta_off,v_ext_off,upcast_off,total}` + `workspace_layouts_per_gpu`），
  供独立 `AmplitudeRuntime` 使用；**M2 hotfix（INV-05）**已把 workspace 布局与 offsets 的
  唯一计算点收口到 `ExecutionPlan.cu`，runtime 只校验并消费 plan 的 layouts/bytes/offsets，
  不再另算第二套公式；workspace 预算仅 theta+v_ext+upcast，intensity 输出独立预算；
- **Phase 2C** 再扩展完整 `RuntimeSpec`、Fit/Resident 计划、data/phsp/bkg、Gram/Hessian
  workspace、完整内存账本、host 流式/placement 和实际分配对账。

Phase 2B 在 Fit/Resident 计划接管前，只允许一个显式、临时的 Fit 分配适配器；它不得新增
尺寸公式，并在 Phase 2C 被 `ExecutionPlan` 取代后删除。

> **Phase 2C 已实现（初版 2026-12-19；v2.1/v2.2 复审加固见下，当前 19 regions）**：完整 `RuntimeSpec` v2、Fit/Resident `ExecutionPlan`
> （`FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`；初版 15 regions，v2.1 18 regions，v2.2 19 regions）、`MemoryLedger`、
> `ExecutionPlanApply`、分块/放置与 B3 已落地；Phase 2B 的 `FitAllocationAdapter` 与
> 第二套布局 `MemoryLayout` 已删除；CPU/纯 host 与单卡 GPU 门禁通过，A-B PASS、benchmark
> 已重跑（GPU 单卡）；**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/
> 1231296；全量 888/65/1/0、parity/results PASS，见顶部）**；大样本 G0/GPU benchmark/GPU A-B
> 等未跑（见 §5 与 2C notes §3.4–§3.5）。
> 详见 [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md)。

`DecayInfo::Profile` 只提供静态项（如 nAmp、nSL、nSigma），不能单独决定实际分配。

#### 3.3.5 EventData、AnalysisState 与 FitSnapshot

- `EventData`（不可变）：data/phsp/bkg 四动量、样本权重、数据侧积分常量。
- `AnalysisState` / FitCache（可变）：当前 params/θ、常驻 A、Gram、version/脏标记。
- 同步至少分两级：`ensureAmplitudes(theta)`、`ensureGram()`。不能因为“统一状态”就让每次
  `getNLL` 都重建 Gram；现有 free-θ NLL 热路径必须保留。
- 输出和 ResultComputer/MatrixIntegrator 使用 `FitSnapshot`；它不是公共 API，而是
  AnalysisState 产生的、调用作用域内的只读版本视图：
  - 不拥有/不复制 A、Gram 或大缓存；
  - 携带 `theta_version` / `amplitude_version` / `gram_version`，访问器检查版本；
    版本不一致必须报错；
  - 仅在下一次状态变更前的同步调用作用域内有效，不允许存入长期对象或异步任务；
  - Writer 若需要长期保存，使用持久化友好的 host `FitResult`，不持有 FitSnapshot。
- 允许输出通过 `ensureAmplitudes`/`ensureGram` 更新缓存；但输出完成后不得让 θ、A、Gram
  分别停留在不同参数点。

#### 3.3.6 PhaseSpaceSource / PhaseSpaceBatch

不要只定义 `generate_flat`。接口直接传批次：

```cpp
struct PhaseSpaceBatch {
    MomentaBatch momenta;              // [N, nFinal, 4]
    std::vector<double> base_weights;  // 空表示全部为 1
    FinalStateOrder final_state_order;
    ReferenceFrame frame;
};

class PhaseSpaceSource {
public:
    virtual PhaseSpaceBatch next(std::int64_t n) = 0;
};
```

- 统一权重语义：`weighted: w_eff = base_weight × intensity`；
  `unweighted: 接受概率 ∝ base_weight × intensity / max_weight`。
- 内建 GENBOD 如果已经产生等权平坦候选，`base_weights` 为空即可。
- TGenPhaseSpace 必须保留自己的 proposal/phase-space weight，不能隐式丢弃。
- 四动量约定固定为 `(E, px, py, pz)`，默认 CPU float64；末态顺序和参考系必须显式给出。
- `PhaseSpaceSource` 自己管理 RNG 状态；每个 batch 不能重设为同一 seed，否则候选会重复。
  TGenPhaseSpace 内部使用 `gRandom` 时，适配器必须管理或显式恢复/推进其状态。
- `PhaseSpaceSource` 与采样器分离；TGenPhaseSpace 与内建 GENBOD 只要求权重语义和统计分布一致，
  不要求逐事件相同。
- 第一版 `PhaseSpaceSource`/采样器明确非线程安全；不要在多线程中共享同一个 source。

#### 3.3.7 Backend 边界

- 保留物理 kernel 在 `amplitude`、`fit` 等数值模块中；不把它们搬进 `src/device`。
- 统一的是底层原语：device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH`、
  grid/batch/placement 策略。
- Backend 不解释物理模型，`ExecutionPlan` 不实现物理公式。
- 不在逐事件热路径引入 virtual dispatch；后端选择放在编译/构造期或批量入口。
- 当前单进程只加载一个后端 `.so`；真正 CPU/GPU 同时执行属于后续独立 ADR，不在第一阶段承诺。
  第一阶段只支持 host 存储 + 分块送 GPU。

#### 3.3.8 ParameterizationSpec 与 ParameterPlan

- `ParameterizationSpec` 显式表示 `FREEPARAMS` / `VSPACE` / 未来参数化模式；
  `DecayInfo::parameterPlan(spec)` 生成对应的不可变 `ParameterPlan`。
- 现有 `analysis(config, fit_mode)` 的整数 `fit_mode` 映射为 `ParameterizationSpec`
  （FREEPARAMS/VSPACE），保留旧 Python 调用的 API 兼容；新的独立入口显式接受 spec 或
  ParameterPlan。
- **VSPACE 等参数化只改变参数映射，不得重新展开 JP/SL/共振组合**；物理模型仍只由
  `DecayInfo` 展开一次。
- `DecayInfo` 默认持有一份默认参数计划（FREEPARAMS）；`DecayInfo.print()`/`paramNames()`
  保持现有默认模式语义。需要 VSPACE 时必须显式提供 spec 或对应 ParameterPlan。
- `RuntimeBuilder`、`AmpEvaluator` 和拟合内部 runtime 使用同一份 `ParameterPlan`；参数向量的
  长度、顺序、名字和解释都来自它。跨 fit/ToyMC 复用同一组最佳拟合参数时必须使用相同的
  ParameterizationSpec/ParameterPlan，不能假设默认模式。
- `AmpEvaluator` 在构造时固定自己的 `ParameterPlan`（或生成它的 `ParameterizationSpec`）；
  `intensity` 不得在调用时隐式猜测默认参数化。需要另一种参数化时，用相应 spec/plan 创建
  新的 evaluator/runtime。
- `CouplingMap`：独立耦合参数 → 全部振幅系数；第一版支持复线性（VSPACE / `n_step_free==0`）
  与现有 FREEPARAMS 的显式 `chain×step` 乘积因子结构（`isComplexLinear()` 区分）；
  其它非线性需求另立 ADR。
- `ThetaBindings`：自由 θ → 各共振态参数槽，含共享、owner/ghost、bounds。
- `trans` / `fix_var` / `free_var` / `var_equal` 的物理参数约束分别落在两类映射的语义处；
  不能用一个“通用线性映射”覆盖所有参数语义。
- nuisance/profile 参数由 `Objective`/拟合层扩展，不放进 `DecayInfo`。

### 3.4 未来扩展应落在哪里

| 未来变化 | 应修改/新增 | 不应修改 | 验证 |
|---|---|---|---|
| 条件似然、profile likelihood、nuisance 参数 | `Objective`/`LikelihoodTerm`、拟合参数层；必要的 `EventData` 特征列 | `DecayInfo` 的物理参数、`AmplitudeRuntime` 的模型语义 | 与参考公式/旧 NLL 对照、梯度/Hessian 检查 |
| 新的 fit_mode/参数化模式 | `ParameterizationSpec` + `DecayInfo::parameterPlan(spec)` 派生新 `ParameterPlan`；不重展开物理模型 | 物理链/共振/JP/SL、runtime 模型语义、设备计划 | FREEPARAMS/VSPACE 对照、参数数/名字/顺序/导数测试；跨模式需 ADR |
| CPU-GPU 内存分级/张量放置 | `ExecutionPlan`、`RuntimeSpec`、后续 ADR；第一阶段 host 存储 + 分块 GPU | `DecayInfo`、`Objective`、`ToyMC` 接口 | 数值 parity、内存峰值、放置/fake backend 测试 |
| 国产 GPU / 其他加速器（首版聚焦 Fit） | 新增 `ExecutionBackend` 实现（`XxBackend`）；移植 fit 主链路 kernel（amplitude、NLL/梯度、Hessian、Gram/归约等）；`RuntimeSpec.backend`/`ExecutionPlan` 按后端构建；通常独立 `_xx.so` | `DecayInfo`/`ParameterizationSpec`、`AmpEvaluator` 公共接口、`Objective`/fit 语义、输出 schema；不新增第二套模型/runtime，不在 `Analysis` 内按厂商分支 | CPU/vendor 的 amplitude/NLL/梯度/Hessian parity；小 config 全流程 fit；精度/确定性；设备/内存/失败路径；性能 benchmark |
| 辐射衰变等特殊振幅/较少独立参数 | `CouplingMap` 的线性参数映射、内部 `AmplitudeStrategy` 扩展；必要时新增 ADR | `AnalysisState`、fit 驱动、输出层 | 通用 LS 与专用策略对照、参数数/导数/性能测试 |
| 用 TGenPhaseSpace 或自定义生成器 | `PhaseSpaceSource` 适配器 | 模型、runtime、analysis | 无 data 文件、无 analysis、权重/分布测试 |
| 新数据格式/权重列 | `DataSource`/reader；`EventData` 扩展 | 模型、拟合目标、ToyMC 采样 | reader 单测、集成回归 |
| 新输出格式 | `ResultComputer` 之外的 writer | 模型、runtime、ToyMC | 既有 ROOT 对象名/内容兼容 |

### 3.4.1 新加速后端（如国产 GPU）的接入边界

- **不是“在 runtime 里加一个 `xxFit`”**。若 `xxFit` 指厂商 fit kernel 包，可以作为内部
  backend-specific 实现；它不应该是 `AmplitudeRuntime` 的公共分支、第二套模型或第二套 runtime。
  fit 语义仍由 `Objective`/拟合驱动层定义，振幅语义仍由 `AmplitudeRuntime`/`AmpProgram` 定义。
- 推荐结构：
  - `XxBackend` 实现 `ExecutionBackend` 原语：device guard、alloc/copy/query、launch/sync、
    reduction/scan、peer transfer、placement；显式声明 FP64/混合精度/多卡能力。
  - fit 主链路的设备 kernel 放在 `amplitude`/`fit` 模块或其 `backend_xx` 子目录，经统一
    backend primitives 启动；`Objective`/`Analysis` 不写 `#if XX` 分支；设备 module/handle/
    workspace 归 runtime/backend，`AmpProgram` 仍只保存 host 不可变 block/slot/模板。
  - `RuntimeSpec.backend = "xx"`；`RuntimeBuilder`/`ExecutionPlan` 生成该后端的分配、workspace
    和 launch 策略；现有 `AmpEvaluator`/`ParameterizationSpec`/输出接口不变。
- **Fit 不是孤立的一类 kernel**：按当前 fit 路径至少涉及 amplitude 与振幅导数、NLL+梯度、
  Gram/phsp/积分、Hessian/fit fraction、归约以及设备内存/同步。若只移植其中几个 kernel
  而 amplitude 留在 CPU/CUDA，需要跨后端复制/布局转换，建议另立 ADR，不作为第一版。
  第一版若做，推荐“fit 主链路在同一个后端上跑通”，ToyMC/输出可稍后再 port。
- 当前代码是 compile-time CPU/CUDA 宏，且 fit 路径仍有多处直接 cuBLAS/CUB/CUDA 调用；
  在 backend 原语和 kernel 边界真正建立前直接 fork 一套 `xx` 源码会变成长期维护分支。
  建议先在目标平台做小 config 的 spike/ADR（kernel 数量、FP64/归约/共享内存/多卡能力、
  性能与构建依赖），再决定是否进入正式 feature track。
- 现有 CPU/CUDA 双后端宏允许同一份 kernel 源码被 g++/nvcc 编译；国产 GPU 若使用不同
  programming model（如 Ascend C、HIP/ROCm、SYCL 等）可能需要独立的 kernel 源文件或
  vendor library 封装。不要把“所有后端共享同一份 kernel 源码”当成硬约束；硬约束是物理
  语义、公开接口和数值 parity。
- 当前 Python 门面一个进程只加载一个后端 `.so`；新后端通常构建独立 `_xx.so`，与 CUDA
  同进程共存需要另立 ADR。未验证能力不得默默 fallback；不接受只在 `Analysis` 中特判。
- 验收：小规模 CPU/vendor 的 amplitude/NLL/梯度/Hessian parity；一次全流程 fit；设备查询
  失败显式失败；内存、确定性和性能基准。

### 3.5 公共入口与静态模型共享约定

`DecayInfo`（C++ 静态模型类型；Python 公共名为 `ctpwa.decayinfo`，内部别名
`ctpwa._internal.DecayInfo`）是唯一静态模型/配置解析权威；`ConfigParser` 保持内部。
**Python 顶层公共入口仅 4 个小写类 + 2 个函数**（详见 §3.6）：`decayinfo`/`dev`/`analysis`/
`toymc` + `backend()`/`build_info()`（设备管理器 2026-12-20 起为 `dev`，此前短期为
`devicemanager`）。各入口都允许 `config path` 便捷构造，但内部
必须委托 `DecayInfo`/`decayinfo`，不各自实现第二套配置解析或模型展开：

```text
decayinfo(config)                          静态模型（不读 data/phsp/bkg）
analysis(config, fit_mode=0)               委托 decayinfo；另外读取 data/phsp/bkg
toymc(decay_or_config, plan=..., source=)  委托 decayinfo；不读 data/phsp/bkg
```

组合工作流推荐显式共享不可变模型（`analysis`/`toymc` 仍各自拥有独立 runtime/workspace）：

```python
info = ctpwa.decayinfo("config.yml")
ana  = ctpwa.analysis(info, fit_mode=0)     # 建议新增 overload
toy  = ctpwa.toymc(info, plan=0, source="genbod")   # 公共入口：source 字符串
toy_tgen = ctpwa.toymc(info, plan=0, source="tgen") # ROOT TGenPhaseSpace（≤18 末态）

# 已有 analysis 时，可直接把共享模型交给 toymc
toy = ctpwa.toymc(ana.getDecayInfo(), plan=ana.getFitMode(), source="genbod")
```

为补齐组合入口，建议增加 `analysis` 的 `DecayInfo` overload：

- C++：`analysis(const DecayInfo& info, int fit_mode = 0)`；与 `info` 共享不可变 PImpl；
  `config_parser_` 从 `info.configParser()` 复制（仅取 Data/paths 等配置视图），数据文件仍由
  `analysis` 读取，`DecayInfo` 本身不读数据；
- Python：`analysis(decay_info, fit_mode=0)`，旧 `analysis(config_file, fit_mode=0)` 保留；
- 约束：不设路径级全局模型缓存/单例；fit 与 ToyMC 复用参数时必须显式使用同一
  `ParameterizationSpec/ParameterPlan`（Python 经 `ctpwa._internal` 用于高级/测试，
  `decayinfo.parameterPlan(mode)` 返回计划对象）；`analysis` 与 `toymc` 不共享可变 runtime。

### 3.6 公共 Python API 精简（2026-12-19 晚；2026-12-20 `devicemanager`→`dev` 更名）

用户要求 main/顶层接口简化：公共面只保留 4 个小写类与 2 个必要函数；历史 debug/实现类型
全部移入 `ctpwa._internal`（**非公共 API**，仅测试/高级/调试；可能随重构调整）。
**更名历史（2026-12-20 凌晨；用户要求）**：`f16697d` 初始公共简化时设备管理器名为
`ctpwa.devicemanager`；`43da714`（`refactor(api): rename public devicemanager to dev`；8 files，
+26/-24）进一步更名 **`ctpwa.dev`**——pybind 类名 `"dev"`；`ctpwa.__all__` 现为
`["decayinfo","dev","analysis","toymc","backend","build_info"]`；旧顶层 `ctpwa.devicemanager`
移除；`ctpwa._internal` 同时保留 `DeviceManager` 与 `devicemanager` 两个别名（均指向
`ctpwa.dev`）；C++ `DeviceManager` 类型与 `src/device/DeviceManager.*` 名称不变。

**公共面（`ctpwa.__all__` 精确 6 名）**：

| 公共名字 | 用途 |
|---|---|
| `ctpwa.decayinfo(config)` | 静态模型/配置解析/参数视图（不读 data/phsp/bkg） |
| `ctpwa.dev()`（2026-12-20 前短期为 `devicemanager()`） | 设备探测、精度/显存查询与容量估算 |
| `ctpwa.analysis(config, fit_mode=0)` | 分析组合根：数据/NLL/Hessian/输出/兼容 MC；`getObjective()` 返回目标 |
| `ctpwa.toymc(decay_or_config, plan=None, source="genbod", seed=0, spec=None)` | 独立 ToyMC；`source` 选内建来源 |
| `ctpwa.backend()` / `ctpwa.build_info()` | 当前后端与构建信息 |

`ctpwa.diagnostics` 仍是独立子模块（纯 torch 的 Hessian 诊断），不在 4 类之列但保留为公开
子模块（`from ctpwa.diagnostics import analyze_hessian`）。

**`toymc` 来源字符串（公共简化入口）**：

| `source=` | 行为 |
|---|---|
| `"genbod"`（默认） | 内建 GENBOD 平坦候选（`GenbodPhaseSpaceSource`，flat） |
| `"genbod-weighted"` | GENBOD proposal 权重作 `base_weights`（`weighted_proposal=True`） |
| `"tgen"` | ROOT `TGenPhaseSpace`（≤18 末态；`Generate()` 权重保留到 `base_weights`） |

大小写不敏感；兼容别名 `genbod-flat`/`flat`/`weighted`/`tgenphasespace`/`tgen-phase-space`；
未知来源显式 `ValueError`（含支持列表）。内部/高级用法仍可经
`ctpwa._internal.PhaseSpaceSource` 对象重载传自定义来源（`toymc(info, source=obj)`）。

**Objective 公共面**：`Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/
`GaussianConstraintTerm`/`ObjectiveEvaluation` 不再顶层暴露；公共用户经
`ana.getObjective(...)` 获取目标（`value`/`gradient`/`hessian`/`valueAndGrad`/`evaluate`），
并用便捷方法追加合成项——`addGaussianConstraint(indices, mean, sigma, name="")` 与新增
`addQuadraticPenalty(indices, center, weight=1.0, name="")`（无需构造 term 类）。
`ctpwa._internal.Objective` 等仅供测试/高级；C++ `AnalysisModelBackend` 仍非 owning，
Python `getObjective` 的 `keep_alive` 语义不变（目标对象持住 analysis）。

**`ctpwa._internal` 命名空间**：转发选中后端模块的全部非下划线符号；并保留 `DecayInfo`/
`DeviceManager`/`devicemanager`/`ToyMC` 别名（`DecayInfo is decayinfo`、`DeviceManager is dev`、
`devicemanager is dev`、`ToyMC is toymc`，与公共小写类指向同一 pybind 类型）以及
`BACKEND`/`FALLBACK_REASON`。仅测试/高级/调试使用，**非公共 API**；不在 README 公共用法中
承诺兼容。`test_cpu_api.test_public_facade_is_minimal_and_internal_namespace_forwards_backend`
断言 `__all__` 精确 6 名、4 类均为小写、`devicemanager`/`DeviceManager` 等旧名不在顶层、
`_internal` 转发完整且两个设备别名均指向 `ctpwa.dev`。

**迁移表（破坏性变更）**：

| 旧顶层用法 | 新公共用法 | 内部/高级替代 |
|---|---|---|
| `ctpwa.DecayInfo(cfg)` | `ctpwa.decayinfo(cfg)` | `ctpwa._internal.DecayInfo`（别名） |
| `ctpwa.DeviceManager()` | `ctpwa.dev()` | `ctpwa._internal.DeviceManager`（别名） |
| `ctpwa.devicemanager()`（f16697d–6ca7bc4 期间公共名） | `ctpwa.dev()` | `ctpwa._internal.devicemanager`（别名） |
| `ctpwa.ToyMC(info, ...)` | `ctpwa.toymc(info, ...)` | `ctpwa._internal.ToyMC`（别名） |
| `ctpwa.ToyMC(info, source=ctpwa.TGenPhaseSpaceSource(...))` | `ctpwa.toymc(info, source="tgen")` | `ctpwa._internal.TGenPhaseSpaceSource` |
| `ctpwa.ToyMC(info, source=ctpwa.GenbodPhaseSpaceSource(..., weighted_proposal=True))` | `ctpwa.toymc(info, source="genbod-weighted")` | `ctpwa._internal.GenbodPhaseSpaceSource` |
| `ctpwa.PhaseSpaceGenerator(cfg)` | 公共不暴露（用 `toymc`/`analysis.generateMC`） | `ctpwa._internal.PhaseSpaceGenerator` |
| `ctpwa.Objective(ana, ...)` | `ana.getObjective(...)` | `ctpwa._internal.Objective` |
| `ctpwa.QuadraticPenaltyTerm` / `ctpwa.GaussianConstraintTerm` | `obj.addQuadraticPenalty(...)` / `obj.addGaussianConstraint(...)` | `ctpwa._internal.*` |
| `ctpwa.RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/`ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/`Theta*`/`Profile` | — | `ctpwa._internal.*` |
| `ctpwa.writeMC`（模块级） | `toy.write(...)` 或 `analysis.writeMC(...)` | `ctpwa._internal.writeMC` |
| `ctpwa.BACKEND` / `ctpwa.FALLBACK_REASON` | `ctpwa.backend()` / `ctpwa.build_info()` | `ctpwa._internal.BACKEND` / `_internal.FALLBACK_REASON` |

**证据与残余（f16697d 时代最终 + 43da714 更名轮）**：`test_cpu_api` 10 tests（含 `__all__`
精确 6 名/旧名不在顶层/`_internal` 转发与别名）；`test_phase3_toymc` 20 tests（公共面 `toymc`、
`source` 字符串/未知来源负例、对象重载仅 `_internal`）；`test_phase4_objective` 17 tests（新增
`test_public_objective_via_analysis_only`：`getObjective` + `addGaussianConstraint`/
`addQuadraticPenalty` 的 value/grad/Hessian）；`test_runtime_boundaries`/
`test_architecture_boundaries`/`test_m2_boundaries` 更新公共面与内部类型断言；`example/fit.py`
用 `ctpwa.dev()`、`example/gen_phsp_mc.py` 用 `_internal.PhaseSpaceGenerator`；
`scripts/run_tests_gpu.sh`/`dump_results.py` 改用 `_internal` 常量；`scripts/ab_m1_capture.py`
动态解析 `decayinfo`/`DecayInfo`（`3df118b`）。**f16697d 时代最终证据（历史）**：代码/测试提交
`f16697d`（43 files，+650/-406）+ `3df118b`、文档 `6ca7bc4`；CPU `_cpu.so` 20:22
（`api_cpu_build3.log` RC=0；`git_revision=f16697d-dirty`、`build_time=2026-12-19T12:22:06Z`）；
CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；**27,709,232 B**；`build_time=2026-12-19T12:22:57Z`）；
**CPU 干净全量 `api_cpu_full_final.log` → 890/0/63/1，734.00 s，`API_CPU_FULL_RC=0`**（`api_cpu_full2.log`
787.32 s 同结果旁证；`api_cpu_full1.log` 中途废弃）；定向 `api_test3.log` **79 passed/1 skipped/
104.52 s**；C++ host `api_cpp_host.log` **RC=0**；GPU 13 批 **864/10/1**（新批
`api_gpu_p34_batch.log` **48 passed/307.40 s**）；golden `api_gpu_evidence.log` **CHECK OK:
4 configs match**；fingerprint `api_gpu_fp.json` vs `rev_gpu_fp.json` **7/7 一致 0 坏点**
（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤2.692e-10）；CPU A/B `api_ab2.log` **overall PASS
（48.0 s；首跑 `api_ab.log` 失败由 `3df118b` 修复）**；tracked `tests/baselines/ab_m1/` 已恢复
旧基线。**43da714 更名轮（2026-12-20 凌晨）**：代码/测试提交 `43da714`
（`refactor(api): rename public devicemanager to dev`；8 files，+26/-24）；pybind 类名 `"dev"`；
`__all__` 更新；`devicemanager`/`DeviceManager` 不在顶层、`_internal.DeviceManager` 与
`_internal.devicemanager` 均指向 `ctpwa.dev`（`test_cpu_api` 断言）；`example/fit.py`、
`tests/test_structure.py`、`test_precision.py`、`test_runtime_boundaries.py`（旧路径；迁移后分别为
`tests/debug/test_structure.py`、`tests/functional/test_precision_modes.py`、`tests/contracts/test_runtime_boundaries.py`）、
`tests/baselines/benchmark_baseline.py` 改用 `ctpwa.dev()`。**更名轮已回填**：CPU `_cpu.so` 00:36
（`dev_cpu_build2.log` RC=0；**6,841,928 B**；`git_revision=43da714-dirty`、
`build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37（`dev_cuda_build1.log` RC=0；
**27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；定向 `dev_test1.log` **103 passed/
9 skipped/110.86 s**（`test_cpu_api` 9 pass+1 skip、runtime_boundaries、phase3、phase4_objective、
structure、precision；收集 954）。**CPU 最终全量（提交后 build，干净无并发）
`dev_cpu_full_final.log` → 890 passed / 0 failed / 63 skipped / 1 xfailed in 785.25 s（13:05），
`DEV_CPU_FULL_RC=0`**；**GPU 13 批（CUDA 00:37，RTX 5060）唯一汇总 = 864 passed / 10 skipped /
1 xfailed**（12 旧批 816 + 新批 `dev_gpu_p34_batch.log` **48 passed in 303.37 s** = Phase3 20 +
Phase4 17+11；`test_p2c_allocation_audit.py` 6 skipped 另计 → 864/16/1；`dev_gpu_part1.log`
M1 基线/状态 92+1skip 111.04 s、Phase2C 33 146.92 s、M2 运行期 135 273.37 s、M2 状态/写结果
58 285.06 s；`dev_gpu_part2.log` 数值核心 48+1xfail 79.55 s、精度档 12+2skip 47.65 s、份额/
矩阵/写出 45+3skip 236.44 s、模型/约束 38 57.28 s、插值/嵌套 5 28.29 s、phsp/干涉 22 170.48 s；
`dev_gpu_part3.log` 端到端/其它 99+4skip 171.43 s、M1 模型/计划 229 286.10 s）；golden
`dev_gpu_evidence.log` **CHECK OK: 4 configs match**（golden_rc=0）；fingerprint `dev_gpu_fp.json`
vs `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤3.347e-10；
cmp_rc=0）；CPU A/B `dev_ab.log` **overall PASS（expected differences only，unexpected none，
48.5 s）**；tracked `tests/baselines/ab_m1/` 已恢复旧基线；**C++ host 改名轮未重跑**（仅改 pybind
注册名/测试/示例，未改 C++ 逻辑），沿用上一轮 `api_cpp_host.log` RC=0；文档提交紧随 `43da714`；
`__version__` 仍 `0.3.30`（未 bump）。
C++/Python docstring 已同步：
`Runtime.h`/`ExecutionPlan.h`/`ExecutionPlanApply.h`/`main.cu` 把 `AmpEvaluator`/
`AmpEvaluator.intensity` 改为“内部稳定窄接口/内部稳定 move-only owning facade”，
`include/app/Analysis.h` 诊断注释改为“不进入公共 API”（`test_runtime_boundaries` 断言同步）。
**版本号**：仍 `0.3.30`（未 bump；发布时按既有流程）；**残余**：`_internal` 非公共、可能随重构
调整；C++ 侧 `DeviceManager` 类名/接口不变。

---

## 4. 必须固化的不变量

| 编号 | 不变量 | 执行/测试方式 |
|---|---|---|
| INV-01 | 公共静态模型只有 `DecayInfo`；内部不可变 Plan；模型只静态展开一次，所有消费者从它读取；默认参数计划与默认 print/paramNames 保持兼容 | 审计模型构造点；golden 摘要；禁止 runtime 重新推导 SL/共振组合；VSPACE 不得重展开物理模型 |
| INV-02 | 参数数量、名字、free/fixed 状态、θ slots、bounds、耦合映射在所有接口一致；`ParameterizationSpec/ParameterPlan` 显式决定 fit_mode；Custom、fix_var、var_equal、trans、chains_exact 都不例外 | 以实际 `AmpCalc` slots/拟合行为为参考；FREEPARAMS/VSPACE 参数计划对照；DecayInfo/analysis/ParameterPlan 对照测试 |
| INV-03 | `analysis` 与 `ToyMC` 共享不可变 `DecayInfo`/同一 ParameterPlan 下的 `AmpProgram`；各自持有独立 `AmplitudeRuntime` 与 workspace；`AmpEvaluator` 独占 runtime、RuntimeBuilder 不设全局单例；runtime 不依赖 data/phsp/bkg | runtime 能从 DecayInfo 无数据构建；两个 runtime/evaluator 实例隔离；无共享 static buffer；无共享 `shared_ptr<AmplitudeRuntime>` |
| INV-04 | `EventData` 拥有权重和样本积分；`AnalysisState` 只拥有 θ/A/Gram/version；同步按 `ensureAmplitudes`/`ensureGram`；`FitSnapshot` 为内部、调用作用域、非 owning、版本检查的只读视图，跨调用/异步不持有 | 权重归属测试；交错调用；异常路径恢复；版本不匹配报错；Writer 使用 host `FitResult` |
| INV-05 | 预检和实际分配使用同一份 per-runtime 计划（Phase 2A 最小 `RuntimeSpec`/`BatchExecutionPlan`，Phase 2C 扩展完整 `RuntimeSpec`/Fit/Resident 与完整账本）；设备查询失败必须显式失败 | 内存账本测试；失败路径注入/fake query；Fit/ToyMC 计划分别验证；无临时尺寸公式 |
| INV-06 | 配置解析/校验失败时构造失败；不允许 `isValid()==true` 的空/半配置 | 负例配置测试；检查链/振幅/粒子连续性 |
| INV-07 | Backend 只集中 device guard、alloc/copy/query、peer transfer/reduce、可移植 launch 原语和 placement 策略；物理 kernel 留在数值模块；无逐事件 virtual dispatch | backend 依赖审计；debug 设备断言；sanitizer；CPU/fake backend |
| INV-08 | 静态模型、ParameterPlan、amp runtime、Objective、ToyMC、执行计划边界清楚；统计 nuisance/profile 不进入 DecayInfo；当前只实现 LS basis | include/接口审查；独立构造测试；通用 LS 参考测试 |
| INV-09 | 拟合、输出、ToyMC 等上层 feature 不依赖 `Analysis.h` 的实现私有细节；下层模块不反向 include 上层 | 构建依赖检查/CI include 规则；新文件边界审查 |
| INV-10 | 公开 Python API、config 语义和物理结果保持兼容；行为变化必须有明确设计决定和回归基线更新 | 全量 suite、golden NLL/Hessian、`fit.py` 与 `gen_toy_mc.py` 冒烟 |

关键补充：

- `DecayInfo` 的内部 Plan 必须 truly immutable；共享给多个消费者时不能通过 const_cast 或
  共享可变缓存破坏只读性。
- `DecayInfo` 持有模式无关参数元数据、默认参数计划（FREEPARAMS）与 `Profile`；VSPACE 等
  模式只通过 `parameterPlan(spec)` 派生参数计划，不重新展开物理链/共振组合。
- `ParameterizationSpec` 独立于 `RuntimeSpec`；fit 与 ToyMC 共享同一组参数时必须使用同一
  `ParameterPlan`；`DecayInfo.print()/paramNames()` 默认语义不变。
- `AmpProgram` 只能包含不可变 host block/slot/模板；设备 module、handle、workspace 和
  JIT 运行状态属于 runtime/backend。不可变、内容寻址的磁盘缓存可共享，但不得成为
  共享可变状态。
- `RuntimeBuilder` 持有一份不可变 `AmpProgram`；每次 `makeRuntime`/`makeEvaluator` 创建
  独立 runtime；不设进程级模型/runtime 单例。只有不可变 `AmpProgram` 可以共享。
- `CouplingMap` 和 `ThetaBindings` 的职责分开；未来统计参数不要偷渡到物理静态模型。
- `AmplitudeRuntime` 的富接口是内部 API；workspace 不进入公开接口；`AmpEvaluator` 是
  公共、move-only、owning facade，只负责 `intensity`，内部独占一个 runtime，不是 view。
- `PhaseSpaceSource` 的权重、顺序、参考系和 RNG 状态必须显式；不能悄悄丢 TGenPhaseSpace
  proposal weight。
- `ExecutionPlan` 是每个 runtime 的分配事实，不是全局单例；`MemoryLayout` 只能由它派生。
  Phase 2A 先有最小 Batch 计划，Phase 2C 再扩展 Fit/Resident 计划，不得在 2A 临时另算布局。
- `FitSnapshot` 不进入公共 Python API；只用于同步 ResultComputer/MatrixIntegrator 作用域。
  Writer 需要持久化/异步时用 host `FitResult`，不得长期持有快照。

---

## 5. 分阶段迁移

每个阶段都必须可编译、可测试、可回退；阶段之间不得靠长期未合并的大分支衔接。

### Phase 0 — 行为基线、失败复现与性能基线（Gate G0）

目标：先固定当前行为，把已知问题变成可重复测试；生产代码原则上不动（除了测试所需 hook）。

任务：

- P0.1 建立以**实际 AmpCalc slots / 拟合参数向量 / ROOT 输出**为参考的静态摘要 golden：
  链数、完整链串、振幅名、耦合映射、参数数量、free θ slots、trans 分组、nSigma、SL 数。
  当前 `DecayInfo` 对 Custom/fix_var/var_equal 的错误 theta 列表要记录为“待修正差异”，
  不得作为正确 golden 锁定。
- P0.2 增加配置负例测试：合法 YAML 但后段类型错误、缺失/非法外部文件、空链等，明确
  `isValid` 和构造失败的期望。
- P0.3 增加参数一致性测试：Custom 未声明/部分声明 `free`、`fix_var`、`free_var`、
  `var_equal`、`chains_exact` + `trans`，对照实际 `AmpCalc` slots；同时记录
  FREEPARAMS/VSPACE 两种 fit_mode 的参数数量、名字、顺序和 CouplingMap 基线。
- P0.4 增加运行时交错状态测试：`getNLL -> getHessian -> getFitFractions`、
  `writeResult`/`reCalcAmp`/`getHessian` 不同 θ 点交错。B4 目前按静态风险记录，测试固化
  后再决定是否升级为确定缺陷。
- P0.5 为舍选数学建立测试：解析 intensity、外部相空间来源、无权/带权概率和加权模式；
  接口实现前可用测试 stub 明确 `base_weight × intensity` 语义。
- P0.6 记录大样本 benchmark 基线：代表 config 的事件数、nAmp、nPolar、kernel launch
  配置、初始化时间、NLL/梯度耗时和峰值内存；与快速单元测试分开。
- P0.7 记录多 GPU/单 GPU 测试边界；只有单卡的环境不得把多卡用例当作已验证。
  **（2026-12-20 补：2×A100-40GB 已完成真实多卡验证，见顶部多卡验证块。）**
- P0.8 按 §7.4 建立 xfail 规则和 issue 跟踪。

Gate G0：新增测试能捕获 B1–B6、B9 的当前行为；已知缺陷按 §7.4 用带 issue 的 strict xfail
跟踪；CPU/CUDA 基线和性能基线记录完成；未修复项不静默消失。

### Phase 1 — Config fail-fast、纯 host DecayInfo/ParameterPlan 与依赖清理（Gate G1）

目标：`DecayInfo` 成为唯一静态模型入口，参数语义从模型层直接得出；配置错误 fail-fast；
移除当前最明显的反向依赖。

任务：

- P1.1 把 ConfigParser 的“解析”和“验证”分开；后段异常/非法结构返回失败结果或抛异常，
  `isValid` 不得只看粒子表。显式声明的外部文件（Resonances、Constraints 的外部链文件、
  Plot 外部文件等）缺失/非法即失败；只有未声明的可选节点允许不存在。
- P1.2 统一静态模型为 `DecayInfo`（不可变 PImpl Plan）；包含物理链、共振态、JP/SL、
  全同组/nSigma、模式无关参数元数据、默认 `ParameterPlan`、振幅顺序/名字和 `Profile`。
  保留现有 `print()`、`chains()`、`exactchains()` 等入口和默认 print/paramNames 行为。
- P1.3 引入 `ParameterizationSpec`（至少 FREEPARAMS/VSPACE）与
  `DecayInfo::parameterPlan(spec)`；把参数计划拆成 `CouplingMap`（复线性）与
  `ThetaBindings`；修正 Custom 和 fix_var/var_equal/trans 下的 theta 列表偏差；
  VSPACE 不得重新展开物理模型；nuisance/profile 不进入 `DecayInfo`。
- P1.4 `DecayInfo`、预检、参数名生成统一从模型层读取；以实际 `AmpCalc` slots/拟合行为为
  参考 golden。`calculateAmplitudes` 在本阶段可通过显式兼容适配器继续使用旧 runtime 构造
  路径，但该适配器必须在 Phase 2A 移除。
- P1.5 移除 `ResultBuilder` 和 `PhspGramBuild` 对 `Analysis.h` 的反向 include；把所需 helper
  移到独立 support/小型 header，保持行为和公开 API 不变。
- P1.6 把已修复的 xfail 移除；新增对 `DecayInfo` 输出与旧错误输出的预期差异说明。

Gate G1：物理上等价的振幅名、耦合矩阵、参数数量、自由 θ slots 与基线一致；Custom/
fix_var/var_equal/trans 的 `DecayInfo` 输出与实际 slots 一致（这是有意的修正，不要求等于旧
错误输出）；FREEPARAMS/VSPACE 均有参数计划和参数向量对照，默认 `print()/paramNames()`
行为不变，VSPACE 不重展开物理模型；负例及显式外部文件缺失/非法在构造期失败；
未读取任何数据文件即可构造/打印模型信息；
`ResultBuilder`/`PhspGramBuild` 不再 include `Analysis.h`；旧公开 API 仍可用。

### Phase 2A — AmpProgram / AmplitudeRuntime 独立于数据与 analysis（Gate G2A）

目标：有一个完全不读 data/phsp/bkg、也不依赖 `analysis` 的振幅运行时；模型 block/slot
只构建一次，可对任意 momenta/params 求强度。

任务：

- P2A.1 `RuntimeBuilder` 从 `DecayInfo + ParameterPlan` 构建内部不可变 `AmpProgram`
  （block/slot/模板），不依赖数据样本或 `EventLayout` 内容；先定义最小 `RuntimeSpec`
  （batch/backend/precision/batch size）和 `BatchExecutionPlan`（batch offsets、A 表字节、
  intensity 独立输出预算、workspace 布局 `WorkspaceLayout{theta_off,v_ext_off,upcast_off,
  total}` 与 `workspace_layouts_per_gpu`），供 Phase 2A runtime 使用，不允许临时另算一套布局
  （M2 hotfix/INV-05 已把 workspace 布局与 offsets 的唯一计算点收口到 `ExecutionPlan.cu`）。
- P2A.2 拆分“模型 block/slot 注册”和“对一批四动量的 SL 振幅求值”；`AmplitudeRuntime`
  持有自己的设备 buffer、batch offset、振幅输出、求导临时区和 workspace；
  `makeRuntime`/`makeEvaluator` 每次创建独立 runtime，不设全局单例。
- P2A.3 定义公共 owning facade `AmpEvaluator`（move-only；PImpl/`unique_ptr` 独占一个
  `AmplitudeRuntime`）的 `intensity` 窄接口与内部拟合接口
  (`evaluateAmplitudes` / `amplitudeDerivatives` / batch/workspace 管理)；区分 ∂A/∂θ 与
  NLL gradient/Hessian；不暴露 workspace；不得用 `shared_ptr<AmplitudeRuntime>` 共享 runtime。
- P2A.4 把 `AmpGen.cu` 的 host 侧 runtime 模型/block 注册从 kernel/求值/梯度/Hessian 中
  拆出到足以支持上述接口的边界；这是为运行时边界服务，不是纯文件搬家。
- P2A.5 确保不同 `AmplitudeRuntime` 实例不共享可变缓冲；runtime 明确不可重入/非线程安全。

Gate G2A：可在没有 `analysis`、没有 data/phsp 文件的情况下从 `DecayInfo`/`ParameterPlan`
构建 runtime
并对任意四动量返回强度；同一模型/参数下与基线强度一致；两个 runtime 实例交替使用不互相
污染；`AmpEvaluator` 为 owning facade 且 workspace 不暴露出公开接口；最小
`RuntimeSpec`/`BatchExecutionPlan` 已用于实际分配。NLL 的集成留到 Phase 2B。

> **M2 hotfix 状态（2026-12-18）**：G2A 阻断项已修并提交 `42a9921`——INV-01（`Info` 唯一
> 展开、`AmpProgram` 消费 `ChainInfo` 并预计算置换拓扑；`ModelHost` 仅 `Info` 调用）、INV-05
> （`WorkspaceLayout` 唯一计划来源，runtime 无第二套 workspace 公式；intensity 独立输出预算）。
> API 定位：稳定公共窄接口 `AmpEvaluator.intensity`；`AmplitudeRuntime`/`makeRuntime` 为
> 内部/不稳定测试 API。**G2A 阻断项已修、最终门禁通过**（纯 host 11975 checks、CPU 全量
> 794/63/1、单卡 GPU 775/10/1；M2 notes §3.6/§4.3）；**正式签收由维护者确认**；
> `intensity()` 仍无条件 `reComputeAmps` 生成 dF（功能正确、非 G2A 硬阻断，2C/ToyMC 前
> 性能债）；AmpCalc 内部缓存账本与批扫描不建 dF 优化留 2C。**2C 后续更新（2026-12-19）**：
> AmpCalc/AmpCasDecay/NLL/Hessian/Output 的实际内存报告与 Fit/Resident 账本已落地；但
> `intensity()` 的 dF 性能债与“批扫描不建 dF”优化**仍未做**（见 2C notes §2.8/§6）。
> 详见 M2 notes §4/§3.6/§5 与 [2C notes](doc/architecture-m2-phase2c-notes.md)。

### Phase 2B — analysis 使用 Runtime；EventData/AnalysisState/FitSnapshot（Gate G2B）

目标：`analysis` 使用自己的 runtime，不再重复推导模型；θ/A/Gram 的状态协议统一但保留
NLL 热路径；权重归 `EventData`。

任务：

- P2B.1 `analysis` 拥有本对象的 `AmplitudeRuntime`（从共享 `DecayInfo/AmpProgram` 构建），
  使用与 fit_mode 对应的 `ParameterPlan`；移除内部重复的模型语义推导；
  `calculateAmplitudes` 只保留必要适配。
- P2B.2 拆分 `EventData`（不可变）与 `AnalysisState`/FitCache（可变）：权重、四动量、
  样本积分常量进入 `EventData`；`AnalysisState` 只保留当前 params/θ、常驻 A、Gram、
  version/脏标记。
- P2B.3 实现两级同步：`ensureAmplitudes(theta)`、`ensureGram()`。free-θ NLL 继续使用现有
  融合扫描，不要求每轮重建 Gram；不得为了统一状态拖慢 NLL 热路径。
- P2B.4 实现 `FitSnapshot`：analysis 内部、调用作用域内、非 owning、带 θ/A/Gram version
  检查的只读视图；仅同步 ResultComputer/MatrixIntegrator 使用，不进入公共 Python API，
  不存长期对象或异步任务；Writer 需要持久化时用 host `FitResult`。输出可先通过
  `ensureAmplitudes`/`ensureGram` 更新缓存，但输出前后不得出现 θ、A、Gram 处于不同参数点；
  不要为了“只读”强制恢复旧的大型缓存。
- `FitResult` 是 host 侧、可持久化的结果对象（参数、派生量和必要元信息），与 A/Gram 缓存
  解耦；Writer 消费它，不持有 FitSnapshot。
- P2B.5 `getNLL`、`getHessian`、`reCalcAmp`、`writeResult`、`getFitFractions`、
  `computeMatrixErrors` 等迁移到统一状态协议；`writeInterfResult` 等接口在重构期间保留并
  标记 deprecated，删除另开兼容性 PR。
- P2B.6 保留 `analysis` 公开 API；签名扩展只新增接口并适配旧接口。
- P2B.7 Phase 2C 尚未接管 Fit/Resident 分配前，analysis 侧可以保留一个**显式、临时的**
  A/Gram/workspace 分配适配器；不得新增第二套尺寸公式或隐藏布局逻辑，并必须在 Phase 2C
  被 `ExecutionPlan` 取代后移除。

Gate G2B：同一模型/参数下 NLL/梯度/Hessian/fit fraction 与基线一致；不同 θ 点的交错调用
不再混合状态；`EventData` 权重不可变、`AnalysisState` 无权重；`analysis` 只持有一份自己的
runtime；FitSnapshot 版本检查、调用作用域和“不进入公共 API”有测试；`writeInterfResult`
仍可用且标记 deprecated；临时 Fit 分配适配器有明确边界/移除计划；`ToyMC` 的正式独立入口
仍在 Phase 3，但模型共享规则已经固定。

> **M2 hotfix 状态（2026-12-18）**：G2B 确定问题已修并提交 `42a9921`——
> `writeInterfResult`/`writeResult` 设备缓冲异常路径 RAII（`DevBuffer`/`OutputWorkspace`/
> `MultiGpuStorage`；`ResultBuilder` 裸 `cudaMalloc` RAII 化；窄故障注入 env）；`FitSnapshot`
> 内层计算作用域（结束后才构造 `RootResultWriter`）；`FitResult` 统一 host 载体与
> `writeDerivedResults`/`writeInterfWeights(const FitResult&, SavedWeightInputs&)`；`FitSnapshot`
> 增加 `EventDataEpoch` 生命周期令牌（`events()` 解引用前校验；`valid()` 仍只查 state
> token/epoch）；C++ state 单测 539→611 checks（含 ASAN）。**G2B 阻断项已修、最终门禁通过**
> （CPU 全量 794/63/1、单卡 GPU 775/10/1、post-hotfix M1 A/B PASS；M2 notes §3.6/§4.3）；
> **正式签收由维护者确认**；M2 时点 **Phase 2C 未完成**（Fit/Resident ExecutionPlan、完整
> 内存账本、删除 FitAllocationAdapter、`DeviceManager` 查询失败回退 `total_memory`、多卡/
> 大样本等）；**2C 随后已实现并通过 CPU/纯 host + 单卡 GPU 门禁，A-B/benchmark 已归档（见下）；
> 真实多卡已由 2×A100-40GB 验证（2026-12-20，见顶部）**；仍不要把
> Phase 2 说成全部完成。详见 M2 notes §4/§3.6/§5。

### Phase 2C — Fit/Resident ExecutionPlan / RuntimeSpec / Backend 原语（Gate G2C）

目标：在 Phase 2A 最小 RuntimeSpec/BatchExecutionPlan 的基础上，给出 Fit/Resident 与完整
内存账本；接管 Phase 2B 的临时 Fit 分配适配器，实际分配、设备查询和内存对账有可验证的
唯一依据。

任务：

- P2C.1 扩展 Phase 2A 的最小 `RuntimeSpec` 到完整字段：backend/device/precision、
  resident/batch、batch size/streaming、可选 `EventLayout`；Fit 与 ToyMC 分别创建；
  `ParameterizationSpec` 不放进 `RuntimeSpec`。**（已实现：`RuntimeMode` + `streaming` +
  `event_layout`；见 2C notes §2.1）**
- P2C.2 扩展 Phase 2A 的 Batch 计划为 Fit/Resident 计划和完整内存账本：
  `RuntimeBuilder`/`ExecutionPlan` 从 `DecayInfo::Profile + ParameterPlan + RuntimeSpec`
  计算 A、SL、Gram、Hessian workspace、分块和放置；实际分配只使用该计划；
  `cudaMemGetInfo` 失败显式报错，不能再回退到“未知=总显存”；移除 Phase 2B 的临时
  Fit 分配适配器，不允许两套布局并存。**（已实现：`FitExecutionPlan`/19 regions（v2.2；v2.1 18；初版 15）/
  `MemoryLedger`/`ExecutionPlanApply`、B3；旧适配器与 `MemoryLayout` 已删除；见 2C notes
  §2.2–§2.5）**
- P2C.3 Backend 统一 device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH`
  和 placement 策略；物理 kernel 留在各自数值模块，不迁移到 backend；逐事件热路径不引入
  virtual dispatch。**（已实现：`query_device_memory`/`peer_copy`/`peer_reduce_sum`；
  `MultiGpuStorage` 用 `peer_copy`+持久 scratch，不逐次 malloc；见 2C notes §2.6）**
- P2C.4 加内存账本/失败路径/设备放置测试；真实多卡在集群补回归，单卡只验证接口和假设备
  逻辑。**（CPU/纯 host + 单卡 GPU 门禁已完成：GPU 12 批 794/10/1；fake 2/3 卡放置；
  M1-M2 A/B（CPU）PASS；GPU golden/fingerprint/benchmark 已归档；**真实多卡/集群已在
  2×A100-40GB 补跑并归档（2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results
  PASS）**；大样本未跑；
  **turn-17 补充（task-45）**：`RuntimeContext` 构造中途异常 guard（异常路径显式 release
  AmpCalc 持久缓冲，成功 disarm；析构复用 helper）+ 仅测试故障注入钩子
  `CTPWA_TEST_FAIL_RUNTIME_CTX` + `test_p2c_allocation_audit.py` 构造异常台账测试；见下段）**
- P2C.5 第一阶段只实现 host 存储 + 分块送 GPU；CPU/GPU 同时执行需要独立 ADR，不能在本
  阶段顺带引入双后端加载和类型注册方案。**（保持：未引入双后端加载/同时执行）**

Gate G2C：最小 Batch 计划被扩展而非另起一套 Fit 布局；Fit 与 batch/ToyMC 场景可以分别
构建 `ExecutionPlan` 和实际分配；分配字节与计划一致；设备查询失败显式失败；Phase 2B 的
临时 Fit 分配适配器已删除，无“唯一全局布局”；不承诺 CPU/GPU 同时执行。

> **Phase 2C 初版状态（`ae56cd1`，2026-12-19；实现 + CPU/纯 host + 单卡 GPU 门禁 + A-B +
> benchmark 已通过/归档；正式签收待维护者；v2.1 复审加固更新见下段）**：
> P2C.1–P2C.5 已实现于分支（代码/测试提交 `ae56cd1`）：`RuntimeSpec` v2；
> `FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`（15 regions）与 `MemoryLedger`；
> `ExecutionPlanApply` 与 analysis 全链路迁移（初始化顺序、写出/扫描 chunk、账本刷新）；
> `FitAllocationAdapter`/`MemoryLayout` 及旧测试删除；B3（`free_memory_known`/
> `query_device_memory`/无 total 回退）；Backend `peer_copy`/`peer_reduce_sum` 与迁移点；
> `AmpCasDecay`/`AmpCalc`/NLL/Hessian/Output 实际内存报告。**CPU/纯 host 门禁通过**：CPU
> 最终全量 **813 passed / 0 failed / 63 skipped / 0 errors** + 既有 1 xfailed（`full6`，
> 全部测试改动定稿；`full5` 新增静态测试前为 812/0/63/0；`test_p2c_execution_plan.py` CPU
> row 15 passed / 29 s）、CPU slow 1 passed、纯 host 11975 checks、state 611 checks、
> `test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 90 checks、golden 34、
> `build_and_run.sh` rc=0。
> **单卡 GPU 门禁通过**：CUDA 构建 RC=0（`_cuda.so` `06402a7-dirty / 2026-12-18T18:13:47Z`）；
> 12 批 **794 passed / 10 skipped / 1 xfailed**（约 45.8 min），含 `test_p2c_execution_plan.py`
> **15 passed / 84.79 s**（CPU full6 row 同样 15 passed / 29 s）；GPU golden 4 配置、GPU
> fingerprint 7/7 一致、GPU benchmark 重跑写回
> （simple/with_trans/eff2/ident4 17.38/34.20/25.01/19.66 s；单卡小样本，非 G0/多卡）。
> **M1-M2 A/B（CPU）PASS**（parent `b901672` vs head `06402a7-dirty`：fingerprint 7/7、
> 静态 17 配置 expected=57/unexpected=0、ROOT 4/4 逐位一致）。G2C 逐条对照见
> [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md) §4。
> **真实多卡/集群验证（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
> `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0；总 954）**、`multigpu_parity.py`/
> `multigpu_results.py` PASS；见顶部与 2C notes 顶部注。
> **PENDING（仅真正未跑项）**：G0 大样本性能基线/GPU benchmark/GPU A-B、原生 float `.so`、
> CUDA alloc ledger 构建、`test_memory_monitor`（~40 GB）、统一 `job_validate_all.sh` 新资源参数
> 与 `run_tests_gpu.sh` 新接入的集群端到端复验；GPU 覆盖边界（`test_cpu_*` CPU-only、GPU
> 脚本外个别文件未在 GPU 跑，CPU 已覆盖）。**正式签收由维护者确认**；G0/G1/G2A/G2B 签收边界
> 不变，Phase 2 不应说成全部完成。
>
> **Phase 2C v2.1 复审加固归档状态（2026-12-19；历史；18 regions；当前 v2.2 见下段）**：
> 复审意见已实现并附证据（G2B helper 内部 RAII；G2C 3.1 写出/Gram/Hessian 全量缓冲与
> chunk 计划化、3.2 单 scan context + `scan_workspace`/`scan_runtime_cache` 入账、
> 3.3 `ExecutionPolicy` 冻结、3.4 多卡 reduce scratch 入计划 + `SKIP_MEM_CHECK` 仅放行
> 已知容量不足；6 类专项测试）。**18 regions**（新增 `hessian_transient`/`output_full`/
> `gram_workspace`；仅 `resident_a` exact）；`keep_slamp` 仅 env-only、`var_equal`-only
> early 保持旧行为、trans 关闭逐 JP 早释放（`Initialize` 末尾仍释放固定链）；Hessian
> 极端 P 由 `P²*8` 封口（`computeUnifiedHessian` 裸 cudaMalloc 保留但 chunk/峰值已入计划/
> 报告）；`JITCustom` 静态自门控保留。**门禁（v2.1）**：build5 与 build6 CPU 全量均为
> **830 passed / 0 failed / 63 skipped / 0 errors**（build5 `p2c_cpu_full_after_hardening.log`；
> build6 最终 `p2c_cpu_full_final.log`，`CPU_FULL_RC=0`）；build6 定向
> **27 passed / 60.93 s**（`p2c_final_run3.log`）；C++ `p2c_cpp_host_final.log` rc=0
> （`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 109 checks、
> `test_phsp_chunk` 26 checks、`test_model_host_only` 11975/0 含 34 golden）；
> CPU A/B **PASS（expected differences only）**（`p2c_ab_final.log`；parent `b901672` vs head
> `b769b71-dirty`，82.6 s；fresh 产物 `build/ab_m1_artifacts/`；tracked 基线未改）；
> CUDA build6 **RC=0**（`p2c_cuda_build6.log`，`_cuda.so` `b769b71-dirty /
> 2026-12-19T03:04:53Z`，11:15）；**GPU 12 批合计 810 passed / 10 skipped / 1 xfailed**
> （初版 794/10/1；批次 1–8 `p2c_gpu_full_final.log`，单次 30min 上限在 Phase 2C 批开始后
> SIGTERM，剩余 4 批单独重跑：Phase 2C `p2c_gpu_phase2c.log` **27 passed / 172.24 s**、
> M1 基线/状态 92+1skip、M2 运行期 135、M2 状态/写结果 58，见 `p2c_gpu_remaining_final.log`）；
> **GPU golden** 4 配置 CHECK OK、**GPU fingerprint** 7/7 一致 0 坏点；**GPU hybrid 实际峰值**
> 4 配置 actual≤planned（2C notes §9.4.5）；**本轮未重跑 GPU benchmark**（旧 baseline 保持旧
> captured 值）、**GPU A/B 未单独跑**。
> **G2C 状态：复审意见已实现并附证据，正式签收
> 待维护者/剩余硬件门禁**；不写成“G2C 已签收”或“Phase 2 全部完成”。详见
> [2C notes §9](doc/architecture-m2-phase2c-notes.md) 与
> [review hardening 附录](doc/architecture-m2-phase2c-hardening.md)（v2.1 归档）。
>
> **Phase 2C v2.2 turn-12 阻断修复状态（2026-12-19 晚；当前）**：
> 最新复审（session-69ecb397 turn 12）2 项阻断已实现并附**独立 AllocLedger 审计**：
> ① Fit `batch_ctx` 懒建（首次 batch API 才建；非 fit 立即建）+ fit batch API 按计划
> `batch_api_max_events`（=`max_g(batch_a_events_gpu)`；eff2=10000）分块（20000/15000 等价；
> `lastPlan`/amp_ptrs=最后一块）+ `fitBatchApiCachePeakBytesPerGpu()` + 第 19 region
> **`batch_api_cache`**（仅 device0 非零；8 项 breakdown + `batch_api_max_events`，共 9 个
> `batch_api_*` 字段）；
> ② `getAmps` 纯 kernel 发射（无 cudaMalloc/cudaFree/cudaMemcpy；旧 Resonance 重载删除），
> 复用持久 block metadata + 持久 offset cache（`computeBlockAmplitudes`/`ensureAmpOffsets`）；
> offset cache 始终计入（`n_theta==0` 也计入；free_phsp 3→2 样本每上下文 +8B）。
> **19 regions**（v2.1 18 项 + `batch_api_cache`；仅 `resident_a` exact；init 后 19 项全记录；
> 懒建前/device>0 为 0）。**独立审计**（CPU 真实逐指针台账）：`test_p2c_allocation_audit`
> 5 passed——init eff2 peak=16,999,980 ≤ 75,059,080（release=0）；getHessian 3,440,128 ≤
> 3,445,008（allocs 67/67）；getFitFractions 15,840,216 ≤ 22,321,620（allocs 63→55）；
> getIntensity(20000) 14,480,184 ≤ 20,882,100（ledger actual=18,697,096；allocs 36/34）；
> custom_p17 tail777 1,156,496 ≤ 18,137,192（allocs ~484→419）。
> **CPU build7 证据**：`_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`；定向 plan 16、
> hardening 17、audit 5、m2_boundaries 19、device_leak 9、m2_write_interf 14、
> cpu_numerics 15/15、runtime 5 文件 135、MC/amp 等 32 passed/9 skipped、free_phsp/write/
> efficiency/matrix 等通过；C++ 纯 host `p2c_v22_cpp_host.log` **rc=0**（`test_backend` ALL
> PASSED 含 `[11] AllocLedger`、`test_fit_execution_plan` all passed、`test_fit_workspace_bytes`
> **142 checks**、`test_phsp_chunk` 26、`test_model_host_only` 11975/0 含 34 golden、state 611）。
> **CPU 全量 v2.2 最终 `p2c_v22_cpu_full.log` → 841 passed / 0 failed / 63 skipped / 0 errors
> （`CPU_FULL_RC=0`；较 v2.1 830 +11）**。**GPU v2.2 门禁（最终）**：CUDA build7 **RC=0**
> （24/24；`_cuda.so` `b1d3f1a-dirty / 2026-12-19T05:20:06Z`）；**唯一 12 批等效 816 passed /
> 15 skipped / 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；实际执行累计
> **844 passed / 19 skipped / 1 xfailed**（part3/part4 重复 MC/amp 28+4 均过）；golden 4
> 配置 CHECK OK；fingerprint 7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess
> ≤5.311e-10）；hybrid 实际峰值 4 配置 actual≤planned（eff2 `batch_api_cache` 19,177,096≤
> 21,362,100；free_phsp 15,976,216≤16,880,676；chunk maxdiff 0.0；ledger verify 全过）；
> **CPU A/B v2.2 PASS**（`p2c_v22_ab.log`，45.9 s，parent `b901672` vs head `b1d3f1a-dirty`；
> fresh `build/ab_m1_artifacts/`；tracked 旧基线未改）。
> **G2C 状态：复审 2 阻断点已实现并附独立审计；正式签收待维护者/剩余硬件门禁**；不写成
> “已签收”或“Phase 2 全部完成”。详见 [2C notes §10](doc/architecture-m2-phase2c-notes.md)
> 与 [hardening 附录 §8–§13](doc/architecture-m2-phase2c-hardening.md)。
>
> **turn-17 Phase 2C 补充（task-45；2026-12-19 晚；审查基线 `0dc4a4c`）**：复审建议修复
> `RuntimeContext` 构造中途异常时 `AmpCalc` 持久设备缓冲泄漏（C++ 构造异常不调析构、`AmpCalc`
> 析构按设计不释放设备内存）。已实现 `release_amp_calc_if_context_ok` +
> `RuntimeContextConstructionGuard`（构造异常显式 release、成功 `disarm`；析构复用同一 helper）；
> 仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`（在 blocks+varEqual 后、validate 前抛；
> `test_runtime_boundaries.py` 静态白名单仅允许该钩子，其余 getenv 仍禁）；
> `test_p2c_allocation_audit.py` 6 tests，新测试 `test_runtime_context_construction_failure_releases_ampcalc`：
> 失败构造台账 **peak=507,880B、live=0、allocs=3/frees=3**（`rev_runtime_guard_test.log` 1 passed/
> 1.26 s），正常 evaluator 后 live=0。**代码/测试提交 `458fa2c`；最终门禁：CPU 全量
> 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效（Phase 3/4 notes §10.6）；G2C 正式签收
> 边界不变（2C notes 未在本轮写域内，以本段与 Phase 3/4 notes §10.4 为准）。**

### Phase 3 — 独立 ToyMC + TGenPhaseSpace（Gate G3）

目标：ToyMC 不再初始化 analysis，也不依赖内建相空间生成器；外部生成器经显式批次接口接入。

任务：

- P3.1 实现 `PhaseSpaceSource`/`PhaseSpaceBatch`：`momenta`、`base_weights`、
  `final_state_order`、`frame`；统一权重公式和 RNG/seed 语义。
  **（已实现：`include/io/PhaseSpaceSource.h`（含 `trials`/`validate()`、`ReferenceFrame`）、
  `GenbodPhaseSpaceSource`、`RejectionSampler` 统一 `w_eff=base_weight×intensity`；
  见 Phase 3/4 notes §2.1/§2.2/§2.4）**
- P3.2 `AmplitudeRuntime` 可以在独立进程中由 `DecayInfo + ParameterPlan` 构建；ToyMC 持有
  自己的 `AmpEvaluator`（从而独占 runtime），只需 `intensity` 窄接口；复用最佳拟合参数
  时必须显式使用同一 `ParameterizationSpec/ParameterPlan`。
  **（已实现：`ToyMC` 持 `unique_ptr<AmpEvaluator>`；`intensity`/`generate` 校验
  `2*nVector+nTheta` 与所持 plan；FREEPARAMS/VSPACE 与 RuntimeBuilder/analysis 一致；
  见 Phase 3/4 notes §2.5）**
- P3.3 内建 `PhaseSpaceGenerator` 作为一个 `PhaseSpaceSource` 实现；TGenPhaseSpace 写适配器；
  `ToyMC` 不再内部固定构造生成器。
  **（已实现：`GenbodPhaseSpaceSource` flat/`weighted_proposal`；`TGenPhaseSpaceSource`
  （`Generate()`→`base_weights`、`GetWtMax`、≤18、`gRandom` RAII、seed=0 映射）；
  `ToyMC` 可注入任意 source；见 Phase 3/4 notes §2.2/§2.3）**
- P3.4 保留 `analysis.generateMC` 作为兼容包装；`writeMC` 仅依赖 event writer/最终态信息；
  提供独立 Python/C++ ToyMC 入口。
  **（已实现：`analysis.generateMC`→`ctpwa::generateMC(ToyMCContext)` 同一编排；`EventWriter`
  抽取；`ToyMC.write`/模块级 `writeMC`/`analysis.writeMC` 三入口一致；`bind_toymc`；
  见 Phase 3/4 notes §2.5/§2.6）**
- P3.5 测试不构造 analysis、不读 data/phsp/bkg：同一内建 generator/seed 可逐事件一致；
  TGenPhaseSpace 与内建 GENBOD 比较权重语义和统计分布，不要求逐事件相同。
  **（已实现：旧路径 `tests/test_phase3_toymc.py` 19 tests；C++ `test_rejection_sampler` 6–9 组；
  迁移后见 `tests/functional/test_toymc_contract.py`、`tests/scenarios/test_toymc_process.py`、
  `tests/contracts/test_toymc_static.py`；
  见 Phase 3/4 notes §4.2/§5）**
- P3.6 测试 RNG 状态推进：不同 batch 不能重复同一 seed；TGenPhaseSpace 的 `gRandom`
  状态由适配器管理或恢复。
  **（已实现：source 自有 RNG 连续推进、`setSeed` 重放；TGen swap/restore + 调用方 seed
  校验；`generate(seed=k)`/`seed=None` 语义；见 Phase 3/4 notes §2.3/§2.5）**

Gate G3：在没有 analysis、没有 data/phsp 文件的进程中可完成一次 ToyMC；`base_weights`
语义正确；同一个内建 generator/seed 与兼容包装一致；外部 generator 按统计/权重语义验证；
fit 与 ToyMC 的参数化一致性有测试；旧 `analysis.generateMC` 仍可用。

> **G3 状态（2026-12-19）**：实现已完成；Phase 3 专项 **19 passed / 88.72 s**
> （`build/p34_phase3_test2.log`，编辑前构建归档）、**C++ host
> `build_and_run.sh` RC=0**（`build/p34_cpp_host.log`；`test_rejection_sampler` 扩展通过）、
> **CUDA 构建 RC=0**（`p34_cuda_build1.log`）、**最终 CPU 全量（最终测试文件）883 passed /
> 0 failed / 63 skipped / 1 xfailed（709.90 s，`CPU_FULL_RC=0`）**
> （`p34_cpu_full_final2.log`，含 Phase 3 19 tests；`p34_cpu_full_final.log` 781.52 s 亦
> 883/0/63/1）、**GPU Phase 3
> 新批 19 passed / 269.39 s**（`p34_phase3_gpu.log`）；**GPU 13 批等效 858 passed /
> 10 skipped / 1 xfailed**（实际执行累计 881/10/1）、**GPU golden 4 配置 CHECK OK**、
> **GPU fingerprint 7/7 一致 0 坏点**、**CPU A/B PASS（42.4 s）**；新批整批重跑
> **42 passed/285.56 s**（`p34_gpu_p34_batch.log`）。**turn-17 复审修复（task-44）**：
> 元数据校验加固（仅 `mother_rest`；ToyMC/sampler 共用 helper；`RejectionSamplerCtx`
> `expected_final_state_order`/`expected_frame` 每批校验；C++ 第 10–11 组；Phase 3
> **20 tests**，CPU **20 passed/83.45 s**、GPU **20 passed/253.66 s**）与 TGen `setSeed`
> 自比较测试修正（实现未改）；最终 CPU 全量 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1
> 等效（新批 47/266.90 s）、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS
> （42.6 s）、提交 `458fa2c`；**正式签收待维护者**。逐项对照见 Phase 3/4 notes §5/§10。

### Phase 4 — Objective / LikelihoodTerm 接口抽取（Gate G4）

目标：固定外部拟合目标接口，使条件似然等统计模型将来可以独立扩展，不侵入振幅模型。

任务：

- P4.1 将现有 NLL 抽成 `Objective`/`LikelihoodTerm`；拟合器只依赖统一
  value/grad/Hessian 接口；保留 `getNLL/getHessian` 兼容 API。
  **（已实现：`include/fit/Objective.h`/`src/fit/Objective.cu`、`AnalysisModelBackend`、
  `fit.py` 全目标调用经 `self.objective`；**turn-17 修 `paramNames()` 为 `[全部 Re | 全部 Im | θ]`
  并加 Python `keep_alive`**；见 Phase 3/4 notes §3.1/§3.4/§3.5/§10.2/§10.3）**
- P4.2 明确 ∂A/∂θ 由 `AmplitudeRuntime` 提供，NLL gradient/Hessian 由 `Objective`/拟合
  层提供；不把两类导数混为一个接口。
  **（已实现：`Objective` 只定义目标参数导数、不依赖/不暴露振幅导数；`amplitudeDerivatives`
  仍在 `AmplitudeRuntime`（内部 API）；静态禁词/API 断言；见 Phase 3/4 notes §3.6）**
- P4.3 nuisance/profile 等统计参数只允许在 Objective/拟合参数层扩展，不放入 DecayInfo。
  **（已实现：`Objective(nuisance_names=...)` 只扩展目标参数布局；`NLLTerm` 补零；
  `QuadraticPenaltyTerm`/`GaussianConstraintTerm` 可作用 nuisance 全局下标；`DecayInfo`/
  `ParameterPlan`/`getParamNames` 不变；nuisance/profile 拟合留 F1；见 Phase 3/4 notes §3.2/§3.3）**
- P4.4 用合成项验证新增 term 不改变 runtime/model 构建；条件似然实际物理公式留到后续
  feature track。
  **（已实现：`QuadraticPenaltyTerm`/`GaussianConstraintTerm` 解析 value/grad/Hessian；
  `include_nll=false` 纯合成目标可微可优化；`_fit_plan()` 不变；`_GuardedAnalysis` 证明无
  直接 `getNLL`/`getHessian`；见 Phase 3/4 notes §3.5/§6）**
- P4.5 兼容现有 `fit.py` 与 `analysis` 输出。
  **（已实现/断言：默认 `getObjective()` 与旧目标同值；`getNLL`/`getHessian`/参数名/ROOT 输出
  不变；legacy adapter；Phase 4 兼容 49 passed/7 skipped、扩展 185 passed/1 skipped/1 xfailed；
  **turn-17：`Objective.paramNames` 顺序修正（`analysis.getParamNames()` 不变）+ Python
  `keep_alive` 生命周期**；见 Phase 3/4 notes §3.7/§4/§10）**

Gate G4：同一参数下 NLL/梯度/Hessian 与基线一致；拟合器驱动的目标接口可替换一个测试
term；现有公开 API/ROOT 输出不变；模型语义未因目标改动而重新侵入。

> **G4 状态（2026-12-19）**：实现已完成；Phase 4 专项 **23 passed / 8.62 s**
> （`build/p34_phase4_test2.log`）、**C++ host `build_and_run.sh` RC=0**、**CUDA 构建 RC=0**；
> **最终 CPU 全量（最终测试文件）883 passed / 0 failed / 63 skipped / 1 xfailed（709.90 s，
> `CPU_FULL_RC=0`）**（`p34_cpu_full_final2.log`，覆盖修复后的 Phase 4 23 tests；首次干净全量
> `p34_cpu_full_final.log` 781.52 s 亦 883/0/63/1）；GPU Phase 4 批首跑 2 failed
> （2 个测试侧问题；`test_phase4_objective.py` 15:32 已修复，CPU 复核 23/8.42 s、GPU part2
> 重跑 23/34.35 s）；Phase 4 兼容 **49 passed/7 skipped**、扩展 **185 passed/1 skipped/
> 1 xfailed**；**GPU 13 批等效 858/10/1**（实际执行 881/10/1）、**golden 4 配置 CHECK OK**、
> **fingerprint 7/7 一致**、**CPU A/B PASS（42.4 s）**；**NLL 逐位相同、Hessian 逐位相同、
> grad 最大差 6.4e-12**；新批整批重跑 **42 passed/285.56 s**。**turn-17 复审修复
> （task-43）**：`Objective.paramNames` 修正为 `[全部 Re | 全部 Im | θ]`（多耦合顺序/坐标
> 映射回归）；Python Objective 两入口 `keep_alive` 持住 analysis（C++ 仍非 owning）；
> Phase 4 测试 **27**（objective 16 + fit_driver 11；CPU **27 passed/10.58 s**、GPU
> **27 passed/41.82 s**）；最终 CPU 全量 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效
> （新批 47）、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS（42.6 s）、提交
> `458fa2c`；**正式签收待维护者**。逐项对照见 Phase 3/4 notes §6/§10。

### 后续 feature track（对应接口稳定后另行 ADR）

- **F1 条件似然**：在 G4 之后实现具体 `LikelihoodTerm`、条件变量/类别和 nuisance/
  profile 参数；不需要修改 `DecayInfo` 的物理模型语义。
- **F2 CPU-GPU 混合/显存分级**：在 G2C 之后先做 host 存储 + 分块 GPU 计算；真正 CPU/GPU
  同时执行需要独立 ADR，覆盖后端 `.so` 加载与类型注册问题。
- **F3 特殊振幅基/辐射衰变**：在 G2A 之后评估 `AmplitudeStrategy` 和 `CouplingMap` 的
  扩展；当前只实现 LS；helicity/multipole 等物理形式化必须另立 ADR。
- **F4 旧接口清理**：`writeInterfResult` 在重构期间保留并标记 deprecated，删除另开兼容性
  PR，不与 Runtime 重构混在一起；helper 清理和 AmpGen 拆分已分别并入 Phase 1/Phase 2A。
- **F5 新加速后端（如国产 GPU，首版聚焦 Fit）**：在 G2C/Objective 接口稳定后单独立 ADR；
  按 §3.4.1 以 `ExecutionBackend` + fit 主链路 kernel 接入，不新增第二套模型/runtime；
  不纳入 M1–M4 验收。

---

## 6. 智能体团队执行方式

### 6.1 工作流与依赖

| 工作流 | 阶段/Gate | 主要任务 | 依赖 | 主要文件/目录（示例） |
|---|---|---|---|---|
| W0 | Phase 0 / G0 | 基线、golden、负例、benchmark harness | 无 | `tests/`、测试记录 |
| W1 | Phase 1 / G1 | Config 校验 fail-fast | W0 | `src/config/Config.cu`、`include/config/Config.cuh` |
| W2 | Phase 1 / G1 | `DecayInfo` 统一静态模型/PImpl、`ParameterizationSpec`/`ParameterPlan`（FREEPARAMS/VSPACE） | W0 | `src/config/Info.cu`、`include/config/Info.cuh`、新 model 文件 |
| W3 | Phase 1 / G1 | helper 反向依赖清理 | W0 | `src/app/ResultBuilder.cu`、`src/fit/PhspGramBuild.cu`、support header |
| W4 | Phase 2A / G2A | `AmpProgram`、`AmplitudeRuntime`、owning `AmpEvaluator`、最小 `RuntimeSpec`/`BatchExecutionPlan`、AmpGen 边界拆分 | G1 | `src/amplitude/AmpGen.cu`、runtime builder、bindings |
| W5 | Phase 2B / G2B | `analysis` 接入 runtime；`EventData`/`AnalysisState`/`FitSnapshot` | G2A | `src/app/AnalysisMethods.cu`、`AnalysisWrite.cu`、fit/统计文件 |
| W6 | Phase 2C / G2C | `RuntimeSpec`、Fit/Resident `ExecutionPlan` 扩展、完整账本、memory/backend 原语（**初版 + v2.1 + v2.2 turn-12 阻断修复均已实现（v2.1 代码/测试 `6526b85`、文档 `b1d3f1a`；v2.2 代码/测试 `c807d73`）；19 regions（含 `batch_api_cache`）；CPU build7 全量 841/0/63/0、C++ host 142 checks/独立 AllocLedger 审计 5 passed；GPU v2.2 唯一 12 批等效 816/15/1（实际累计 844/19/1）+ golden/fingerprint/hybrid actual≤planned；CPU A/B v2.2 PASS；v2.1 归档 810/10/1+A/B 保留；GPU benchmark 未重跑；真实多卡已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296）；大样本/GPU benchmark/A-B 未跑；正式签收待维护者**） | G2B | `src/device/`、`include/device/`、分配点、`include/runtime/`、`src/runtime/`、`include/app/ExecutionPlanApply.h` |
| W7 | Phase 3 / G3 | 独立 ToyMC、`PhaseSpaceSource`、TGenPhaseSpace 适配器（**初版 `739340e` 已实现并归档：`PhaseSpaceSource`/`PhaseSpaceBatch`、`GenbodPhaseSpaceSource`、`TGenPhaseSpaceSource`、独立 `ToyMC`、`EventWriter`、`RejectionSampler` 扩展、`analysis.generateMC` 兼容包装、`bind_toymc`；初版 19 passed/88.72 s、CPU 全量 883/0/63/1、C++ host RC=0、CUDA 构建 RC=0、GPU 13 批 858/10/1 等效、golden 4 CHECK OK、fingerprint 7/7、CPU A/B PASS；turn-17 复审修复（task-44）：元数据校验加固（仅 `mother_rest`/每批 expected order/frame/共享 helper）+ TGen `setSeed` 自比较测试修正，Phase 3 20 tests（CPU 20/83.45 s、GPU 20/253.66 s）、C++ 10–11 组；最终 CPU 889/0/63/1、GPU 13 批 863/10/1 等效（新批 47）、golden/fingerprint/A-B 已重跑；提交 `458fa2c`；正式签收待维护者**） | G2A + G2C | `src/io/ToyMC.cu`、`PhaseSpace.cuh`、`RejectionSampler.*`、`PhaseSpaceSource.*`、`TGenPhaseSpaceSource.*`、`EventWriter.*`、`ToyMCBindings.*`、bindings |
| W8 | Phase 4 / G4 | `Objective`/`LikelihoodTerm` 抽取（**初版 `739340e` 已实现并归档：`Objective`/`LikelihoodTerm`/`ModelObjectiveBackend`/`NLLTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`；`AnalysisModelBackend`+`analysis.getObjective`；`fit.py` `UnifiedPWAOptimizer(objective=None)` 全目标经 `self.objective`；初版 23 passed/8.62 s、CPU 全量 883/0/63/1、C++ host RC=0、CUDA 构建 RC=0、GPU 13 批 858/10/1 等效、兼容 49/7、扩展 185/1/1、NLL/Hessian 逐位、grad 最大差 6.4e-12；turn-17 复审修复（task-43）：`paramNames` 改 `[全部 Re \| 全部 Im \| θ]` + Python `keep_alive` 持住 analysis，Phase 4 27 tests（16+11；CPU 27/10.58 s、GPU 27/41.82 s）；最终 CPU 889/0/63/1、GPU 13 批 863/10/1 等效、golden/fingerprint/A-B 已重跑；nuisance/profile 拟合留 F1；提交 `458fa2c`；正式签收待维护者**） | G2B + G2C | `include/fit/Objective.h`、`src/fit/Objective.cu`、`AnalysisObjective.*`、`ObjectiveBindings.*`、`example/fit.py`、fit/统计相关文件 |
| W9 | 后续 | F1–F5 ADR/feature track | 各自 gate | 按 feature 拆分 |

### 6.2 并行规则

- **先合同后并行**：`DecayInfo`、`ParameterizationSpec/ParameterPlan`、`AmpProgram`、`AmplitudeRuntime`、`AmpEvaluator`、`PhaseSpaceSource`、
  `Objective` 的接口先由接口 owner 写成 header/ADR，其他 agent 只针对固定接口实现。
- **关键路径串行**：`ParameterizationSpec/ParameterPlan -> AmpProgram ->
  AmpEvaluator/AmplitudeRuntime -> AnalysisState -> Objective` 是核心关键路径；不要同时让多个 agent 修改
  `Analysis.h`、`Initialize.cu`、`AmpGen.cu` 中的同一批函数。
- **热文件单 owner**：`include/app/Analysis.h`、`src/app/Initialize.cu`、
  `src/app/AnalysisMethods.cu`、`src/amplitude/AmpGen.cu`、`src/app/main.cu`、
  `example/fit.py` 在并行期间只能由集成 owner/接口 owner 合并修改。其他 agent
  优先新增文件、测试和独立 feature 模块，通过 PR 交给集成 owner 接线。
- **可并行任务**：W1/W2/W3 在接口冻结后可并行；W4→W5→W6 按 gate 串行推进，但它们新增的
  文件/测试可以在接口冻结后并行开发；W7 与 W8 在 G2C 后可以按文件边界并行，不能同时修改
  相同热文件。
- **运行时共享规则**：agent 不得让两个消费者共享同一个可变 `AmplitudeRuntime`；不得用
  `shared_ptr<AmplitudeRuntime>`；`AmpEvaluator` 必须独占自己的 runtime；`RuntimeBuilder`
  不设进程级单例。只可共享 `DecayInfo`、同参数计划的 `AmpProgram` 和不可变
  `ParameterPlan`。不得新增函数级 static 缓存。
- **集成 owner**：每个 gate 指定一个集成 owner，负责接口裁决、冲突合并、跨 agent 验证和
  最终 gate 运行；没有 owner 的跨层改动不能直接进入主线。

### 6.3 Agent 任务卡模板

```text
任务 ID / 名称：
目标（一句话）：
必读章节：本文件的 §3、§4、§5 中对应 Gate，以及接口 header/ADR
依赖：已完成的工作流与接口版本
参数化/接口版本：ParameterizationSpec/ParameterPlan、RuntimeSpec、INV-xx
允许修改的文件/目录：
明确禁止修改的文件/目录：
必须保持的不变量：INV-xx、...
实现要点：
验收测试（命令与预期）：
非目标：
交付格式：变更摘要 / 运行结果 / 风险与未决问题 / 下一步需要的接口
```

### 6.4 Agent 交付要求

- 改变生产代码的 agent 必须给出 CPU 编译/测试结果；涉及 GPU 的必须说明实际跑过 GPU 路径和
  未覆盖项。
- 任何新增/修改的模型语义必须附带 golden/差分测试；不能只更新 golden 使测试通过。
- 任何接口变化必须给出旧接口适配策略；不允许在多个 feature 中分别特判。
- 不允许在多个消费者间共享可变 `AmplitudeRuntime`/workspace；不允许新增共享函数级 static；
  `AmpEvaluator` 必须 move-only owning，不得改成 non-owning view 或共享 runtime。
- 涉及 fit_mode/参数化的改动必须同时验证 FREEPARAMS/VSPACE 参数计划与 params 解释；不能只测默认模式。
- 涉及 `FitSnapshot` 的改动必须验证 version 检查、调用作用域和 Writer 使用 host `FitResult`；
  不得把它加进公共 Python API 或跨异步任务保存。
- 发现既有失败或 flaky 先用最小复现记录，不能通过 skip/xfail 让新 PR 看似全绿；
  xfail 必须遵守 §7.4。
- 不提交临时文件、调试输出、个人集群路径或未声明的环境变量默认行为。

---

## 7. 测试与 Gate 策略

### 7.1 测试分层

> **实施状态（2026-12-20 更新：设计已落地）**：pytest 测试体系已按
> [doc/pytest-development-guide.md](doc/pytest-development-guide.md)（v4）重组为**三层目录**：
> `tests/debug/`（L1 Debug）、`tests/functional/`（L2 Functional+Speed）、`tests/scenarios/`（L3 Scenario）；
> 另设 `tests/contracts/`（三层之外的静态/架构/文档/构建合同）与 `tests/hardware/`（多卡/40GB/audit/float/real-data
> 专项门禁）。原根目录 `tests/test_*.py`（73 个文件）已按映射迁移/拆分并退役；逐项映射与不变量见
> `tests/migration_map.yaml`，实施记录与验证结果见 [doc/pytest-migration-report.md](doc/pytest-migration-report.md)。
> 运行入口：`scripts/run_tests.sh`（全量；`--profile contracts|debug-core|debug-extended|debug-cuda|functional|
> functional-cuda|scenarios|scenarios-cuda|perf|hardware`）、`scripts/run_tests_parallel.sh`（并行逐文件 CPU）、
> `scripts/run_tests_gpu.sh`（单卡 GPU，marker/目录驱动分批 + parity/results）、`scripts/run_tests_multigpu.sh`
> （多卡常规门禁：单卡 `NOT_EVALUATED`，CI 用 `--require-multigpu`）、`scripts/run_tests_float.sh`（原生 float 构建）、
> `scripts/verify_all.sh`（一键验收）。**本节下面的五层（模型/运行时/状态/feature/服务）是重构前测试覆盖维度的历史总结**，
> 仍可作为覆盖检查表，但不再是文件/运行入口的组织方式（pytest 已改为三层）；本文其余位置出现的旧
> `tests/test_*.py` 路径均为迁移前位置，映射见 `tests/migration_map.yaml` 与迁移报告；历史证据数字不变。

1. **模型层（host-only）**：配置负例、显式外部文件缺失/非法 fail-fast、`DecayInfo` 静态
   摘要 golden、`ParameterizationSpec`（FREEPARAMS/VSPACE）与参数计划、默认
   `print()/paramNames()` 兼容、`CouplingMap`/`ThetaBindings`、精确链串、free/fixed/trans/var_equal。
2. **运行时层**：无数据构建 runtime、`AmpEvaluator` owning/move-only、最小
   `BatchExecutionPlan`、独立 runtime 实例隔离、无全局单例、振幅/导数和 NLL/Hessian 对照、
   CPU/CUDA、常驻/流式。
3. **状态层**：`EventData` 权重归属、`ensureAmplitudes`/`ensureGram`、`FitSnapshot` 的
   version 检查/调用作用域/不进入公共 API、不同 θ 交错调用、异常路径恢复、多 analysis 实例隔离。
4. **feature 层**：独立 ToyMC/外部 generator、带权相空间、fit/ToyMC 参数化一致性、输出格式、
   fit.py 与 gen_toy_mc.py 冒烟。
5. **服务层**：device/query 失败、fake backend、单卡/多卡、sanitizer、设备 module/JIT
   缓存生命周期、大样本性能基准。

### 7.2 必跑 Gate

- CPU 后端全量测试；
- CUDA 后端的既定分组测试（使用独立进程/批次，避免 session 级 analysis 缓存把
  8 GiB 卡撑爆；不能把 OOM 当通过或静默跳过）；
- host CPU-backend C++ 单测；
- 本阶段新增的接口/状态/golden 测试；
- 大样本性能基准（可在 nightly/集群运行，但结果必须归档并与基线比较）；
- 多 GPU 用例在真实多卡机器上补跑；单卡环境只允许验证接口和假设备逻辑，
  **（2026-12-20 补：2×A100-40GB 已补跑，见顶部多卡验证块）**，
  不能宣称多 GPU 已通过。

> **新门禁入口（2026-12-20 起，三层体系落地后）**：合同/快速层用 `scripts/run_tests.sh --profile ...`
> 或 `scripts/run_tests_parallel.sh`；单卡 GPU 用 `scripts/run_tests_gpu.sh`；多卡常规门禁用
> `scripts/run_tests_multigpu.sh`（单卡 `NOT_EVALUATED` 退出 0，CI 双卡节点 `--require-multigpu`）；原生 float 用
> `scripts/run_tests_float.sh`；发布前全量仍用 `scripts/run_tests.sh` / `scripts/verify_all.sh`。上面 5 条覆盖要求
> 保持不变；profile 预算、失败现场保留、skip/NOT_EVALUATED 清单与 provenance 详见 guide §7.4/§9.2 与迁移报告。

### 7.3 兼容性与 golden 来源

- 公开 Python API 名称和调用方式不破坏；
- 现有 config 不因严格校验被静默拒绝；显式声明的外部文件缺失/非法必须显式失败，
  未声明的可选节点允许缺失；若确需破坏兼容，先记录迁移规则并加兼容测试；
- ROOT 输出对象名、参数顺序、图例与已有 plot 脚本保持兼容；
- 数值结论、NLL、梯度/Hessian 和 fit fraction 在未声明变更时符合 golden 容差；
- `DecayInfo.print()/paramNames()` 默认（FREEPARAMS）语义不变；VSPACE 等必须显式提供
  `ParameterizationSpec`/`ParameterPlan`，不得用默认参数解释；
- 重构期间 `writeInterfResult` 保持可用并标记 deprecated，不作为删除/兼容性变更混入；
- **G1/G2 的 golden 以实际 `AmpCalc` slots / 拟合参数行为 / ROOT 输出为基准**，不得以
  当前已知错误的 `DecayInfo` theta 列表为基准；
- `DecayInfo` 对 Custom/fix_var/var_equal 的修正属于有意差异，需写入预期差异记录并提供
  对应测试，不能要求新旧输出逐项相同。

### 7.4 已知失败与 xfail 规则

- Phase 0 可以用 xfail 记录已确认的基线失败，但必须：
  - 带明确 issue/计划条目编号；
  - 使用 strict xfail（`xfail_strict=True` 等价语义）；
  - 修复 PR 同步移除 xfail；
- 后续阶段原则上不得新增 xfail；确需临时标记时也必须绑定 issue、使用 strict 模式，并在
  修复 PR 中移除，不能留下无期限 xfail；
- 不允许用 skip 或 xfail 把新 PR 伪装成全绿；所有已知失败必须有显式跟踪。

---

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 大重构周期长、合并困难 | 阶段化、每阶段可回退；旧 API/适配器保留；禁止一次性重写 |
| 性能退化 | Phase 0 先建大样本 benchmark；每个 runtime/strategy 改动对标；保留通用实现作为 fallback |
| 模型语义漂移 | 唯一公开静态模型 DecayInfo；golden/旧新差分测试；参数一致性测试 |
| fit_mode/参数化解释不一致 | `ParameterizationSpec/ParameterPlan`；默认 print 行为保持；FREEPARAMS/VSPACE 双 golden；ToyMC 复用最佳拟合参数必须使用同一 plan |
| 两个消费者误共享可变 runtime / AmpEvaluator 退化成 view | 不变量 INV-03；`AmpEvaluator` move-only owning；禁止 `shared_ptr<AmplitudeRuntime>`；`RuntimeBuilder` 不设全局单例；构造/隔离测试 |
| 把多个阶段混在一个 PR | 使用 G0/G1/G2A/G2B/G2C/G3/G4 独立 gate；每个 PR 只承诺一个 gate |
| Phase 2A 在完整 ExecutionPlan 前临时另算布局 | Phase 2A 先定义最小 `RuntimeSpec`/`BatchExecutionPlan`；Phase 2C 扩展完整 `RuntimeSpec`/Fit/Resident 计划；gate 检查无临时尺寸公式 |
| Phase 2B 的临时 Fit 分配适配器变成第二套真相 | 显式标记为过渡适配器、不得新增尺寸公式；Phase 2C 由 `ExecutionPlan` 接管并删除；gate 检查无残留 |
| FitSnapshot 被长期持有或当成公共缓存 | 仅调用作用域、version 检查、不拥有/复制 A/Gram；Writer 用 host `FitResult`；测试版本与生命周期 |
| 隐藏设备错误和跨卡错误 | backend 集中设备 guard/transfer/query；buffer 记录设备；fake backend + compute-sanitizer + 集群多卡 |
| 多智能体互相覆盖代码 | 合同先行；热文件单 owner；独立 worktree/分支；集成 owner 只按接口合并 |
| 条件似然/物理专用基实现错误 | 先参考公式/解析极限；通用 LS 与专用实现对照；梯度/Hessian 有限差分；不在 fit/输出特判 |
| CPU-GPU 混合调度复杂度过高 | 第一阶段严格限制为 host 存储 + 分块送 GPU；真正同时执行另立 ADR |
| 显式外部文件 fail-fast 破坏旧配置 | 用现有 config/外部文件做兼容扫描；报告位置和修复建议；只有未声明的可选节点允许缺失；迁移说明 |
| 测试环境显存不足、session cache 干扰 | GPU 测试按文件/批次隔离；避免跨测试长生命周期 analysis 缓存；记录实际可用设备 |
| 抽象过度、开发变慢 | 只保留 `DecayInfo`、`ParameterizationSpec/ParameterPlan`、`AmpProgram`/`AmplitudeRuntime`、`Objective`、`ExecutionPlan` 等必要边界；先静态工厂后 registry |
| 共享设备编译/JIT 状态 | `AmpProgram` 只存不可变 host block/slot/模板；设备 module/handle/workspace 逐 runtime；仅内容寻址、不可变的磁盘缓存可共享；逐实例测试 |
| 新加速器工具链/精度/生态差异 | 先做目标平台小 config spike 与 ADR；以 CPU 为参考做 parity；显式声明 FP64/归约/多卡支持；独立 `_xx.so`；不把 CUDA API 当成通用接口 |
| 兼容性清理混入重构 | `writeInterfResult` 重构期间保留并标记 deprecated；删除另开兼容性 PR，不阻塞 Runtime gate |
| 公共命名再次分裂 | 公共静态模型只叫 DecayInfo；内部 Plan/ModelPlan 不导出；接口评审按本计划术语 |

---

## 9. 待决策问题

以下问题不是本计划的阻塞项，但需要在对应阶段前明确；已经在上文 1.3/3.3 决定的事项不再重复：

1. **条件似然第一版边界**（F1，G4 后）：按类别/区域条件、nuisance/profile，还是其他
   conditioning；哪些条件变量进入 `EventData`？
2. **未来 `ParameterizationSpec` 模式**：第一版只覆盖 FREEPARAMS/VSPACE；未来参数化模式如何
   表示、如何兼容已有参数向量/输出，是否需要单独 ADR？
3. **Python 公开 API 形态（2026-12-18 已决定）**：稳定公共窄接口是
   **`AmpEvaluator.intensity`**（`AmpEvaluator` 为 move-only owning facade；
   `RuntimeBuilder.makeEvaluator` 创建它）；`DecayInfo`/`ParameterizationSpec`/
   `ParameterPlan`/`analysis` 等既有公开 API 保持兼容。**`AmplitudeRuntime`（含
   `evaluateAmplitudes`/`amplitudeDerivatives`）与 `RuntimeBuilder.makeRuntime` 保留 Python
   绑定供内部隔离测试与 2C 接线，但明确标为“内部/不稳定测试 API（非稳定公共接口）”**；
   `RuntimeSpec`/`ResolvedRuntimeSpec`/`BatchExecutionPlan`/`WorkspaceLayout` 为内部计划
   元数据（可能随 2C 调整）；`FitSnapshot`/`FitResult` 明确不进入公共 API；独立 ToyMC 的
   Python 入口留待 Phase 3。`Runtime.h`/`ExecutionPlan.h`/`main.cu` docstring 已同步标注，
   旧路径 `tests/test_runtime_boundaries.py::test_internal_runtime_api_is_marked_unstable_in_python_docs`
   （迁移后为 `tests/functional/test_runtime_api.py::test_internal_runtime_api_is_marked_unstable_in_python_docs`）
   守护。
   **2C 结论（2026-12-19）**：稳定公共窄接口未变；2C 新增的 `analysis._fit_plan()`/
   `_memory_ledger()`、`AmplitudeRuntime.hasFitPlan/fitPlan/fit*BytesPerGpu`、
   `RuntimeSpec.mode/streaming/hasEventLayout`、`DeviceManager.deviceFreeMemoryKnown` 均
   定位为内部/不稳定诊断（测试/2C 接线），未新增稳定公共 API；`FitExecutionPlan`/
   `GpuMemoryPlan`/`RegionBudget`/`MemoryLedger`/`ExecutionPlanApply` 为内部计划元数据；
   `FitSnapshot`/`FitResult` 仍未进入公共 API。2C 没有把 `AmplitudeRuntime` 升级为稳定接口。
   **Phase 3/4 结论（2026-12-19；公共 API 精简见 §3.6，2026-12-19 晚）**：独立 ToyMC Python
   公共入口为 `ctpwa.toymc`（`source="genbod"|"genbod-weighted"|"tgen"`，默认 genbod）；
   `PhaseSpaceSource`/`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/`PhaseSpaceBatch`/
   模块级 `writeMC` 与 `RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime` 等一并归入
   `ctpwa._internal`（**非公共 API**；`AmpEvaluator.intensity` 仍是内部隔离测试的稳定窄
   facade，docstring 未改）。Phase 4 的公共目标入口为 `analysis.getObjective()`（`Objective`/
   `LikelihoodTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation` 仅在
   `_internal`；公共合成项用法为 `addGaussianConstraint`/`addQuadraticPenalty`）。
   `PhaseSpaceSource`/`LikelihoodTerm`/`ModelObjectiveBackend` 未绑 trampoline（Python 暂不能
   自定义子类）；`toymc`/`_internal.PhaseSpaceSource`/`LikelihoodTerm` 的稳定性以 Phase 3/4
   notes §11 与头文件 docstring 为准。
4. **真正 CPU/GPU 同时执行的 ADR**：当前单进程只加载一个后端 `.so`，需要决定未来是否支持
   双后端加载、类型注册和调度；第一阶段不做。
   **2C 结论（2026-12-19）**：仍未支持；2C 保持 host 存储 + 分块送 GPU，未引入双后端加载/
   调度（P2C.5）；真正同时执行仍需独立 ADR（F2），不因 2C 完成而视为已决定。
5. **后续 feature track 的优先级**：F1 条件似然、F2 CPU-GPU 内存分级、F3 特殊振幅基；
   它们不应同时占用同一批关键文件。
6. **参数化元数据的持久化**：拟合输出/最佳拟合参数文件是否需要记录 `ParameterizationSpec`
   和 `ParameterPlan` 版本，以便后续 ToyMC 自动校验；第一版如何要求调用方显式指定？
   **2C 结论（2026-12-19）**：未处理，仍开放。2C 未在输出/最佳拟合参数文件中持久化
   `ParameterizationSpec`/`ParameterPlan` 版本；Phase 3/ToyMC 复用参数时仍需调用方显式提供
   同一 spec/plan。
   **Phase 3/4 结论（2026-12-19）**：仍未处理，仍开放。ToyMC 构造/`intensity`/`generate` 要求
   调用方显式给出与拟合相同的 `ParameterizationSpec`/`ParameterPlan`（长度错配/plan 不匹配显式
   报错），但未在 `fit` 输出/最佳拟合参数文件中持久化 plan 版本；`Objective` 的
   `paramNames` 可作诊断/对照，不等于持久化契约。留待 F1/后续 ADR。
7. **国产/新加速后端范围**（F5）：目标平台/API 是什么（Ascend CANN、HIP/ROCm、SYCL、OpenCL
   等）？首版是否只做 fit 主链路（含 amplitude/Hessian/Gram），还是也要 ToyMC/输出？
   是否需要多卡、是否要求与 CUDA 同进程共存？先做 ADR/spike 再进计划。
   **2C 结论（2026-12-19）**：未启动；2C 已把设备查询/peer 原语集中到 Backend，但未新增
   或验证任何新加速后端；F5 仍按 §3.4.1 另立 ADR/spike。

> **Phase 2C 结论/仍未决项（2026-12-19；v2.2 turn-12 阻断修复后更新）**：上述第 3 项已按
> 2C 现状更新（仅内部诊断新增）；第 4 项保持不做；第 6/7 项未处理。**初版门禁证据已归档**：
> CPU/纯 host、单卡 GPU 门禁（794/10/1）、GPU golden/fingerprint、GPU benchmark 重跑、
> M1-M2 A/B（CPU）PASS，详见 [2C notes](doc/architecture-m2-phase2c-notes.md) §3.4；
> **真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20；job 1216779/1231296；`e67e767`+`c2a761a`；
> 全量 888/65/1/0、parity/results PASS；见顶部与 2C notes 顶部注）**；
> **v2.1 复审加固（session-69ecb397 意见）已实现并附证据**：G2B helper 内部 RAII；
> 3.1 写出/Gram/Hessian 计划化与 chunk 唯一来源；3.2 单 scan context + 峰值入账；
> 3.3 `ExecutionPolicy` 冻结；3.4 多卡 reduce scratch 入计划 + `SKIP_MEM_CHECK` 仅放行已知
> 容量不足；18 regions（新增 `output_full`/`gram_workspace`/`hessian_transient`）；6 类
> 专项测试。**v2.1 门禁**：build5 与 build6 CPU 全量均为 **830 passed / 0 failed / 63 skipped /
> 0 errors**（build5 `p2c_cpu_full_after_hardening.log`；build6 最终 `p2c_cpu_full_final.log`，
> `CPU_FULL_RC=0`）；build6 定向 **27 passed / 60.93 s**
> （`p2c_final_run3.log`）；C++ `p2c_cpp_host_final.log` rc=0；CPU A/B **PASS**
> （`p2c_ab_final.log`；parent `b901672` vs head `b769b71-dirty`）；CUDA build6 **RC=0**；
> **GPU 12 批 810 passed / 10 skipped / 1 xfailed**（初版 794/10/1；`p2c_gpu_full_final.log` +
> 单独重跑 `p2c_gpu_phase2c.log` 27 passed/172.24 s 与 `p2c_gpu_remaining_final.log` 92+135+58）；
> GPU golden 4 配置 CHECK OK、GPU fingerprint 7/7 一致 0 坏点；GPU hybrid 4 配置
> actual≤planned；**本轮未重跑 GPU benchmark、GPU A/B 未单独跑**。
> **v2.2 turn-12 阻断修复（最新复审 2 项）已实现并附独立审计**：① `batch_ctx` 懒建 +
> fit batch API 按 `batch_api_max_events`（eff2=10000）分块 +
> `fitBatchApiCachePeakBytesPerGpu` + 第 19 region `batch_api_cache`（仅 device0 非零；8 项
> breakdown）；② `getAmps` 纯 kernel 发射（无 cudaMalloc/cudaFree/cudaMemcpy；旧 Resonance
> 重载删除）+ 持久 block metadata/offset cache（`computeBlockAmplitudes`/`ensureAmpOffsets`；
> offset cache 始终计入，`n_theta==0` 也计入，free_phsp 3→2 样本 +8B/上下文）。**19 regions**
> （v2.1 18 + `batch_api_cache`；仅 `resident_a` exact；init 后 19 项全记录）。**独立
> AllocLedger 审计**（CPU 真实逐指针台账）：`test_p2c_allocation_audit` 5 passed——init eff2
> 16,999,980 ≤ 75,059,080（release=0）；getHessian 3,440,128 ≤ 3,445,008（allocs 67/67）；
> getFitFractions 15,840,216 ≤ 22,321,620（allocs 63→55）；getIntensity(20000) 14,480,184 ≤
> 20,882,100（ledger actual=18,697,096；allocs 36/34）；custom_p17 tail777 1,156,496 ≤
> 18,137,192（allocs ~484→419）。**CPU build7 证据**：`_cpu.so` `b1d3f1a-dirty /
> 2026-12-19T05:07:44Z`；定向 plan 16、hardening 17、audit 5、m2_boundaries 19、device_leak 9、
> m2_write_interf 14、cpu_numerics 15/15、runtime 5 文件 135、MC/amp 等 32 passed/9 skipped、
> free_phsp/write/efficiency/matrix 等通过；C++ `p2c_v22_cpp_host.log` rc=0（`test_backend`
> ALL PASSED 含 `[11] AllocLedger`、`test_fit_execution_plan` all passed、
> `test_fit_workspace_bytes` 142 checks、`test_phsp_chunk` 26、`test_model_host_only` 11975/0、
> state 611）。**CPU 全量 v2.2 最终 `p2c_v22_cpu_full.log` → 841 passed / 0 failed / 63 skipped /
> 0 errors（`CPU_FULL_RC=0`；较 v2.1 830 +11）**。**GPU v2.2 门禁（最终）**：CUDA build7
> **RC=0**（24/24；`_cuda.so` `b1d3f1a-dirty / 2026-12-19T05:20:06Z`）；**唯一 12 批等效
> 816 passed / 15 skipped / 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；实际
> 执行累计 **844 passed / 19 skipped / 1 xfailed**（part3/part4 重复 MC/amp 28+4 均过）；
> golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点；hybrid 实际峰值 4 配置 actual≤planned
> （eff2 `batch_api_cache` 19,177,096≤21,362,100；free_phsp 15,976,216≤16,880,676；chunk
> maxdiff 0.0）；**CPU A/B v2.2 PASS**（`p2c_v22_ab.log`，45.9 s；fresh
> `build/ab_m1_artifacts/`；tracked 旧基线未改）。
> **仍未跑**：大样本性能基线（G0）/GPU benchmark/GPU A-B、原生 float `.so`、CUDA alloc
> ledger、`test_memory_monitor`、统一 `job_validate_all.sh` 新资源与 `run_tests_gpu.sh` 新接入的
> 集群端到端复验（**真实多卡/集群已由 2×A100-40GB 验证归档，2026-12-20，见顶部**）；GPU
> benchmark 未重跑、GPU A/B 未单独跑、`tests/baselines/ab_m1/` tracked 旧基线未同步。
> **G2C 状态：复审 2 阻断点已实现并附独立
> 审计；正式签收待维护者/剩余硬件门禁，本计划不代签**；不写成“G2C 已签收”或“Phase 2
> 全部完成”。

> **Phase 3/4 结论/仍未决项（2026-12-19）**：§9 第 3 项已按 Phase 3/4 现状补充（独立 ToyMC
> Python 入口与 Objective 目标接口已提供；`AmplitudeRuntime` 内部定位不变）；第 6 项
> （参数化元数据持久化）仍开放；第 7 项（F5）未启动。**G3/G4 实现已完成（提交
> `739340e`）**：Phase 3 专项 **19 passed / 88.72 s**（`build/p34_phase3_test2.log`，
> 编辑前构建归档）、
> Phase 4 专项 **23 passed / 8.62 s**（`build/p34_phase4_test2.log`）、**C++ host
> `build_and_run.sh` RC=0**（`build/p34_cpp_host.log`）、**CUDA 构建 RC=0**
> （`build/p34_cuda_build1.log`；`_cuda.so` 15:17）、最终 CPU 构建 15:19 `_cpu.so`
> （`build/p34_cpu_build5.log`，`build_time=2026-12-19T07:18:32Z`）；**最终 CPU 全量
> （最终测试文件）`build/p34_cpu_full_final2.log` → 883 passed / 0 failed / 63 skipped /
> 1 xfailed（709.90 s / 11:49；`CPU_FULL_RC=0`）；首次干净全量 `p34_cpu_full_final.log`
> （781.52 s，含修复前 Phase 4 测试）亦 883/0/63/1；15:07 并发环境 3 个 `test_cpu_numerics`
> F 日志已废弃；**GPU 13 批
> 等效 858 passed / 10 skipped / 1 xfailed**（实际执行累计 881/10/1；Phase 3 新批 19 passed/
> 269.39 s；Phase 4 重跑 23/34.35 s）；**golden 4 配置 CHECK OK、fingerprint 7/7 一致
> 0 坏点、CPU A/B PASS（42.4 s）**；**Phase 4 兼容 49 passed/7 skipped、扩展 185 passed/
> 1 skipped/1 xfailed**；**NLL 逐位相同、Hessian 逐位相同、grad 最大差 6.4e-12**；
> 新批整批重跑 **42 passed/285.56 s**（`p34_gpu_p34_batch.log`）；**初版最终证据已归档**
> （见 [Phase 3/4 notes §4](doc/architecture-m2-phase3-4-notes.md)）。
> **turn-17 复审修复（2026-12-19 晚；审查基线 `0dc4a4c`）已实现**：`Objective.paramNames`
> 修正为 `[全部 Re | 全部 Im | θ]`（多耦合顺序/坐标回归）；Python Objective `keep_alive`
> 持住 analysis（C++ 仍非 owning）；`RuntimeContext` 构造异常 guard（失败台账 peak=507,880B、
> live=0、allocs=3/frees=3）+ 仅测试钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`；Phase 3 元数据校验
> 加固（仅 `mother_rest`、每批 expected order/frame）+ TGen `setSeed` 自比较测试修正。
> 新测试数：Phase 3 **20**、Phase 4 **27**（16+11）、audit **6**、`test_runtime_boundaries` 33、
> 总收集 **953**；本地定向：Phase 3 **20 passed/83.45 s**、Phase 4 **27 passed/10.58 s**、
> audit 6 + boundaries 33 = **39 passed/16.60 s**、构造异常台账 **1 passed/1.26 s**、
> `p34_t44_boundaries_cpu.log` **62 passed/12.71 s**；CPU 17:20 重建 RC=0、CUDA 17:25 重建 RC=0；GPU 确认 Phase 3 **20 passed/253.66 s**、
> Phase 4 **27 passed/41.82 s**（新批 47/266.90 s）、GPU 兼容 37/4 与 2 passed；CPU 全量首轮
> 并发 **2 failed/887 passed/63 skipped/1 xfailed**（717.33 s，RC=1；两例 Hessian FD 容差，
> 空闲单跑 2 passed/3.66 s，已弃用），无并发干净全量 `rev_cpu_full_final2.log`
> **889 passed / 0 failed / 63 skipped / 1 xfailed（685.16 s，`CPU_FULL_RC=0`）**；
> **C++ host RC=0、GPU 13 批 863/10/1 等效、golden 4 配置 CHECK OK、fingerprint 7/7 一致、
> CPU A/B PASS（42.6 s）、提交 `458fa2c`**（Phase 3/4 notes §10.6）。**残余**：Python
> 自定义 source/term 子类不支持；TGen 全局 `gRandom` 单线程、
> ≤18 末态；**Phase 3 参考系仅 `mother_rest`**；GENBOD flat 高末态显式报错；nuisance/profile
> 拟合留 F1；`analysis.generateMC`
> 候选 seed 派生改为 source 连续推进（旧签名/stats 键/语义/可复现保留）；`fit.py` 非目标接口
> 仍用 analysis；**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296）**；
> 大样本 G0/原生 float `.so`/CUDA alloc ledger/`test_memory_monitor`/GPU benchmark/GPU A-B
> 沿用 Phase 2C 残余。**G3/G4 状态：初版实现与证据已归档；turn-17
> 复审修复已实现并完成最终门禁归档（提交 `458fa2c`）；正式签收待维护者，本计划不代签**；不写成“G3/G4
> 已签收”或“Phase 3/4 全部完成”。
>
> **公共 Python API 精简（2026-12-19 晚；用户要求；2026-12-20 `devicemanager`→`dev` 更名；详见
> §3.6 与 `CHANGELOG.md` 顶部条目）**：顶层公共收敛为 4 个小写类 `ctpwa.decayinfo`/`dev`/
> `analysis`/`toymc` + `backend()`/`build_info()`（`__all__` 精确 6 名）；`Objective`/term 类与
> `RuntimeBuilder`/`AmpEvaluator`/`PhaseSpaceSource` 等内部/调试类型全部移入
> `ctpwa._internal`（非公共；保留 `DeviceManager`/`devicemanager` 等别名）；`toymc` 来源用
> `source="genbod"|"genbod-weighted"|"tgen"`；公共目标经 `analysis.getObjective()` +
> `addGaussianConstraint`/`addQuadraticPenalty`。**代码/测试提交**：`f16697d`（标题原文含
> `devicemanager`；43 files，+650/-406）+ `3df118b`（A/B 脚本兼容旧 parent）+ **`43da714`**
> （`refactor(api): rename public devicemanager to dev`；8 files，+26/-24），文档提交紧随
> `43da714`（上轮文档 `6ca7bc4`）。**f16697d 时代最终门禁（历史）**：CPU/CUDA 构建、CPU 全量
> `api_cpu_full_final.log` 890/0/63/1（734.00 s）、C++ host RC=0、GPU 13 批（864/10/1；新批
> 48/307.40 s）、golden/fingerprint/A-B 已回填（§3.6/CHANGELOG）；**43da714 更名轮已回填**：CPU
> 最终全量 `dev_cpu_full_final.log` 890/0/63/1（785.25 s，`DEV_CPU_FULL_RC=0`）、GPU 13 批
> 864/10/1（新批 48/303.37 s；+audit 6 skipped → 864/16/1）、golden 4 配置 CHECK OK、fingerprint
> 7/7 一致 0 坏点（hess ≤3.347e-10）、CPU A/B PASS（48.5 s）、C++ host 改名轮未重跑（沿用
> `api_cpp_host.log` RC=0）；G3/G4（及既有 Gate）签收边界不变。

---

## 10. 第一个里程碑与建议顺序

### M1 — G0 + G1（Phase 0 + Phase 1）

1. 基线测试、负例测试、参数一致性/参数化基线和状态交错测试；
2. Config fail-fast（含显式外部文件缺失/非法）；
3. `DecayInfo` 统一静态模型（PImpl），`ParameterizationSpec/ParameterPlan`
   （FREEPARAMS/VSPACE、`CouplingMap` + `ThetaBindings`）；
4. 修正 Custom/fix_var/var_equal/trans 的 theta 语义；VSPACE 不重展开物理模型；
5. 移除 `ResultBuilder`/`PhspGramBuild` 对 `Analysis.h` 的反向依赖。

可检验结果：

- `DecayInfo.print()` 不需要 analysis、不需要数据文件；
- 默认 `print()/paramNames()` 行为不变；VSPACE 通过显式 spec/plan 使用，并用同一参数向量对照；
- 所有 config 的静态模型摘要与参数 golden 有记录；已知错误输出标为有意修正；
- 参数名/实际 slots 一致；
- 非法配置/显式缺失外部文件不会构造出有效分析对象；
- 公共 API/物理结果未变。

### M2 — G2A + G2B（Phase 2A + Phase 2B）

1. 独立 `AmpProgram`/`AmplitudeRuntime`/owning `AmpEvaluator` 和最小 `RuntimeSpec`/`BatchExecutionPlan`；
2. `analysis` 使用自己的 runtime（按 `ParameterPlan` 构建），删除内部模型二次展开；
3. `EventData` 拥有权重和样本积分，`AnalysisState` 只拥有 θ/A/Gram/version；
4. `ensureAmplitudes`/`ensureGram` 两级同步；
5. 内部/调用作用域 `FitSnapshot` 和输出一致性；`writeInterfResult` 保留并标记 deprecated。

可检验结果：

- 无 analysis、无数据文件可以构建 runtime 并求强度；`AmpEvaluator` 独占 runtime、可 move
  不可 copy；两个实例互不干扰；RuntimeBuilder 无全局单例；
- 最小 `RuntimeSpec`/`BatchExecutionPlan` 已用于实际分配；Analysis 的 Fit/Resident 计划留到
  M3（**M3/Phase 2C 已实现：`FitExecutionPlan` + `MemoryLedger` + `ExecutionPlanApply`**）；
- analysis 与 ToyMC 共享 `DecayInfo`/`AmpProgram` 的设计清晰，但各自持有独立 runtime 的
  不变量可测试；
- 交错 API 调用不再混合 θ；
- NLL/梯度/Hessian 保持基线；
- 测试能覆盖 FitSnapshot 版本检查、调用作用域和“不进入公共 API”；Writer 使用 host `FitResult`。

### M3 — G2C + G3（Phase 2C + Phase 3）

> **进度（2026-12-19；晚更新 v2.2 turn-12 阻断修复）**：Phase 2C（G2C）初版已实现；CPU/纯 host 门禁、
> 单卡 GPU 门禁（794/10/1）、GPU golden/fingerprint、GPU benchmark 重跑、M1-M2 A/B（CPU）
> PASS 均已归档。**v2.1 复审加固**（G2B helper RAII、3.1–3.4、18 regions、ExecutionPolicy
> 冻结、scan/Gram/Hessian/写出峰值入账、SKIP 语义、6 类专项测试）已实现并附证据；build5
> CPU 全量 **830/0/63/0**、build6 定向 27 passed/60.93 s、C++ 纯 host rc=0、CPU A/B PASS；
> build6 CPU 全量最终 **830/0/63/0**（`p2c_cpu_full_final.log`）；CUDA build6 RC=0；**GPU 12 批
> 810 passed / 10 skipped / 1 xfailed**（初版 794/10/1；批次 1–8 `p2c_gpu_full_final.log`，
> 剩余 4 批单独重跑：Phase 2C 27 passed/172.24 s、M1 基线/状态 92+1skip、M2 运行期 135、
> M2 状态/写结果 58，见 `p2c_gpu_phase2c.log`/`p2c_gpu_remaining_final.log`）；GPU golden 4
> 配置 CHECK OK、fingerprint 7/7 一致 0 坏点；GPU hybrid 4 配置 actual≤planned；本轮未重跑
> GPU benchmark、GPU A/B 未单独跑。
> **v2.2 turn-12 两项阻断已实现并附独立审计**：`batch_ctx` 懒建 + fit batch API 按
> `batch_api_max_events`（eff2=10000）分块 + 第 19 region `batch_api_cache` + 报告/账本/预检；
> `getAmps` 纯 kernel 发射 + 持久 block metadata/offset cache（`computeBlockAmplitudes`/
> `ensureAmpOffsets`；offset cache 始终计入，`n_theta==0` 也计入）；19 regions（含
> `batch_api_cache`；仅 `resident_a` exact）；`test_p2c_allocation_audit` 5 passed
> （init eff2 16,999,980 ≤ 75,059,080；getHessian 3,440,128 ≤ 3,445,008；getFitFractions
> 15,840,216 ≤ 22,321,620，allocs 63→55；getIntensity(20000) 14,480,184 ≤ 20,882,100；
> custom_p17 tail777 1,156,496 ≤ 18,137,192，allocs ~484→419）；CPU build7 定向/C++ host
> rc=0（`test_fit_workspace_bytes` 142 checks）；CPU 全量 v2.2 **841/0/63/0**
> （`p2c_v22_cpu_full.log`，`CPU_FULL_RC=0`）；CUDA build7 RC=0；GPU v2.2 **唯一 12 批等效
> 816 passed / 15 skipped / 1 xfailed**（实际执行累计 844/19/1，重复 MC/amp 28+4 均过）+
> golden 4 配置 CHECK OK + fingerprint 7/7 一致 0 坏点 + hybrid 峰值 4 配置 actual≤planned；
> **CPU A/B v2.2 PASS**（`p2c_v22_ab.log`，45.9 s）。
> **真实多卡/集群验证（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
> `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0）**、`multigpu_parity`/`multigpu_results`
> PASS（见顶部多卡验证块）。
> **PENDING（仅未跑项）**：G0 大样本性能基线/GPU benchmark/GPU A-B、原生 float `.so`、CUDA
> alloc ledger、`test_memory_monitor`、统一 `job_validate_all.sh` 新资源与 `run_tests_gpu.sh`
> 新接入的集群端到端复验；**正式签收待维护者确认**。
> **Phase 3（G3）已实现（2026-12-19）**：独立 ToyMC + `PhaseSpaceSource`/`PhaseSpaceBatch` +
> `GenbodPhaseSpaceSource` + `TGenPhaseSpaceSource` + `RejectionSampler` 扩展 + `EventWriter` +
> `analysis.generateMC` 兼容包装 + `bind_toymc`；Phase 3 专项 **19 passed / 88.72 s**
> （`p34_phase3_test2.log`，编辑前构建归档）、**C++ host RC=0**（`p34_cpp_host.log`）、
> **CUDA 构建 RC=0**（`p34_cuda_build1.log`）、**最终 CPU 全量 883/0/63/1**
> （`p34_cpu_full_final2.log`，709.90 s，RC=0；`p34_cpu_full_final.log` 781.52 s 亦同）、
> **GPU Phase 3 新批 19 passed / 269.39 s**
> （`p34_phase3_gpu.log`）、**GPU 13 批 858/10/1 等效**（实际执行 881/10/1）、**golden 4 配置
> CHECK OK**、**fingerprint 7/7 一致**、**CPU A/B PASS（42.4 s）**；新批整批重跑
> **42 passed/285.56 s**。**turn-17 复审修复（task-44）**：元数据校验加固（仅 `mother_rest`；
> ToyMC/sampler 共用 helper；`RejectionSamplerCtx` 每批 expected order/frame；C++ 第 10–11 组；
> Phase 3 **20 tests**、本地 **20 passed/83.45 s**）与 TGen `setSeed` 自比较测试修正（实现未改）；
> 最终 CPU 全量 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效（新批 47/266.90 s）、
> golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS（42.6 s）、提交 `458fa2c`。
> **公共入口（§3.6，2026-12-19 晚）**：`ctpwa.toymc`（`source="genbod"|"genbod-weighted"|
> "tgen"`）；`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/`PhaseSpaceSource`/`PhaseSpaceBatch`/
> `writeMC` 与 `PhaseSpaceGenerator` 仅在 `ctpwa._internal`（非公共）；`test_phase3_toymc` 20
> tests 含公共面与来源字符串用例；CPU 定向 79 passed/1 skipped（含 phase3 20）、最终 CPU 全量
> `api_cpu_full_final.log` 890/0/63/1（734.00 s）；代码提交 `f16697d` + `3df118b` + `43da714`
> （设备管理器更名 `dev`）；GPU 新批 48 passed/307.40 s、golden/fingerprint/A-B 已回填；
> **43da714 更名轮已回填**：CPU 全量 `dev_cpu_full_final.log` 890/0/63/1（785.25 s）、GPU 13 批
> 864/10/1（新批 48/303.37 s）、golden/fingerprint/A-B 通过、C++ host 未重跑（沿用
> `api_cpp_host.log` RC=0）。
> **G3 正式签收待维护者**。详见
> [doc/architecture-m2-phase3-4-notes.md](doc/architecture-m2-phase3-4-notes.md)。

1. 在最小 `RuntimeSpec`/Batch 计划上扩展 Fit/Resident `ExecutionPlan` 与完整 `RuntimeSpec`；每场景独立计划；
2. 实际分配使用计划并完成完整内存账本；设备查询失败显式报错；
3. backend 原语集中化但不搬物理 kernel；
4. 独立 ToyMC + `PhaseSpaceSource` + TGenPhaseSpace 适配器。

可检验结果：

- Fit/ToyMC 计划分开；**（2C 已实现并测试：`buildBatchExecutionPlan` 拒绝 FitResident，
  `buildFitExecutionPlan` 仅接受 FitResident；ToyMC 模式计划独立构建）**
- 内存账本/失败路径/设备放置有测试；Phase 2B 临时 Fit 分配适配器已删除；**（2C 已完成
  CPU/纯 host + 单卡 GPU 证据：初版 `test_p2c_execution_plan.py` 15 tests（GPU 15 passed）、
  `test_fit_execution_plan.cpp`、`test_fit_workspace_bytes.cpp`、`test_backend.cpp`；
  v2.1 复审加固后为 `test_p2c_execution_plan.py` 16 tests + `test_p2c_hardening.py` 11 tests，
  18 regions 全记录、`scan_workspace`/`scan_runtime_cache` 峰值入账、`ExecutionPolicy` 冻结、
  `SKIP_MEM_CHECK` 仅放行已知容量不足；v2.2 后为 `test_p2c_execution_plan.py` 16 +
  `test_p2c_hardening.py` 17 + `test_p2c_allocation_audit.py` 5，19 regions 全记录、
  `batch_api_cache` 懒建/报告、`getAmps` 收口/offset 始终计入、独立 AllocLedger 审计
  （5 场景 peak≤plan + live 稳定 + alloc 有界）；JIT 仍未入账（默认关闭，构造前
  `CTPWA_JIT=1` fail-fast）、**真实多卡已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296）；
  大样本 G0/GPU benchmark/A-B 未跑**——见 2C notes §10）**
- ToyMC 不构造 analysis、不读 data/phsp/bkg；**（Phase 3 已实现并测试：
  `test_toymc_works_without_analysis_or_data_files`；静态边界
  `test_phase3_io_does_not_depend_on_analysis_or_data_reader`；见 Phase 3/4 notes §2.5/§5）**
- fit 与 ToyMC 使用同一 `ParameterizationSpec/ParameterPlan` 的参数向量有测试；**（Phase 3
  已实现并测试：`test_toymc_parameterization_matches_runtime_and_analysis[FREEPARAMS|VSPACE]`、
  `test_toymc_vspace_and_freeparams_same_physics_counts`；参数长度/plan 不匹配显式报错）**
- 相空间权重/顺序/参考系/RNG 语义明确；**（Phase 3 已实现：`PhaseSpaceBatch`
  momenta/base_weights/final_state_order/frame/trials；`w_eff=base_weight×intensity`；
  source 有状态 RNG；TGen `gRandom` 接管/恢复；见 Phase 3/4 notes §2.1–§2.5）**
- 同一内建 generator 同 seed 可复现，外部 generator 按统计语义验证。**（Phase 3 已实现并
  测试：GENBOD vs legacy `PhaseSpaceGenerator` 逐位、`analysis.generateMC` vs 独立 ToyMC
  同 plan/seed/batch/source；TGen vs GENBOD 权重/分布统计一致、`gRandom` 恢复、≤18；
  见 Phase 3/4 notes §4.2/§5）**

### M4 — G4（Phase 4）

> **进度（2026-12-19）**：**Phase 4（G4）已实现**：`Objective`/`LikelihoodTerm`/
> `ModelObjectiveBackend`/`NLLTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/
> `ObjectiveEvaluation`；`AnalysisModelBackend` + `analysis.getObjective()`（公共入口；
> `ctpwa.Objective(ana, ...)` 现为 `ctpwa._internal.Objective(ana, ...)`）；`example/fit.py` 的 `UnifiedPWAOptimizer(objective=None)` 目标
> value/grad/Hessian 全经 `self.objective`（默认 `getObjective()`/可注入/legacy adapter；
> nuisance 构造期报错留 F1；`amp_lambda` 等拟合层项保留）；`∂A/∂θ` 归 `AmplitudeRuntime`
> 内部 API 分层。Phase 4 专项 **23 passed / 8.62 s**（`p34_phase4_test2.log`）、**C++ host
> RC=0**、**CUDA 构建 RC=0**、**最终 CPU 全量 883/0/63/1**（`p34_cpu_full_final2.log`，
> 709.90 s，RC=0，覆盖修复后的 Phase 4 23 tests；`p34_cpu_full_final.log` 781.52 s 亦同；
> GPU 重跑 23/34.35 s）；**Phase 4 兼容 49 passed/7 skipped、扩展
> 185 passed/1 skipped/1 xfailed**；**GPU 13 批 858/10/1 等效**（实际执行 881/10/1）、
> **golden 4 配置 CHECK OK**、**fingerprint 7/7 一致**、**CPU A/B PASS（42.4 s）**；**NLL
> 逐位相同、Hessian 逐位相同、grad 最大差 6.4e-12**；新批整批重跑 **42 passed/285.56 s**；
> **turn-17 复审修复（task-43）**：`Objective.paramNames` 修正为 `[全部 Re | 全部 Im | θ]`、
> Python `keep_alive` 持住 analysis；Phase 4 测试 **27**（objective 16 + fit_driver 11；CPU 27/10.58 s、GPU 27/41.82 s）；
> 最终 CPU 全量 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效、golden/fingerprint/A-B
> 已重跑、提交 `458fa2c`（Phase 3/4 notes §10.6）；**G4 正式签收待维护者**（不写成“已签收”）。
> **公共入口（§3.6，2026-12-19 晚）**：公共只经 `analysis.getObjective()` 使用目标，合成项用
> `addGaussianConstraint`/`addQuadraticPenalty`；`Objective`/`LikelihoodTerm`/
> `QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation` 仅在 `ctpwa._internal`
> （非公共）；`test_phase4_objective` 17 tests（新增 `test_public_objective_via_analysis_only`）；
> CPU 定向 79 passed/1 skipped（含 phase4 objective 17）、最终 CPU 全量 `api_cpu_full_final.log`
> 890/0/63/1（734.00 s）；代码提交 `f16697d` + `3df118b` + `43da714`（设备管理器更名 `dev`）；
> GPU 新批 48 passed/307.40 s、golden/fingerprint/A-B 已回填；**43da714 更名轮已回填**：CPU 全量
> `dev_cpu_full_final.log` 890/0/63/1（785.25 s）、GPU 13 批 864/10/1（新批 48/303.37 s）、
> golden/fingerprint/A-B 通过、C++ host 未重跑（沿用 `api_cpp_host.log` RC=0）。

1. `Objective`/`LikelihoodTerm` 抽取；
2. 通用拟合目标接口；
3. nuisance/profile 参数归属拟合层。

后续 feature track（F1–F5）在对应接口稳定后另立 ADR；不阻塞 M1–M4。

可检验结果（Phase 4 专项/兼容/扩展/GPU 13 批已覆盖；详见 Phase 3/4 notes §6）：

- 同一参数下 `Objective.value/gradient/hessian` 与 `getNLL`/autograd/`getHessian` 一致，
  且 `getNLL`/`getHessian`/参数名/`_fit_plan()`/`writeResult` 输出不变；
- 合成 term（`QuadraticPenaltyTerm`/`GaussianConstraintTerm`）可增删/替换并驱动拟合器；
  `_GuardedAnalysis` 下无直接 `getNLL`/`getHessian` 调用；`include_nll=false` 纯合成目标可优化；
- nuisance 只扩展 `Objective` 参数布局（base NLL 块不变、nuisance 行/列为 0、约束项进入
  nuisance）；`DecayInfo`/`ParameterPlan`/`getParamNames` 不含 nuisance；nuisance/profile
  拟合留 F1；
- `∂A/∂θ` 仍在 `AmplitudeRuntime`（内部 API）；`Objective`/`AmpEvaluator` 不暴露振幅导数。

---

## 11. 变更检查单

### 新增/修改物理模型、参数语义或振幅基时

- [ ] 改的是 `DecayInfo`（内部 Plan）还是 runtime 在偷偷重新解释？
- [ ] `ParameterizationSpec` 是否显式？VSPACE 等是否只派生 `ParameterPlan` 而未重展开物理模型？
- [ ] `CouplingMap` 与 `ThetaBindings` 是否分开？`CouplingMap` 是否仍是复线性映射？
      是否把统计 nuisance 塞给了 DecayInfo？
- [ ] 默认 `DecayInfo.print()/paramNames()` 保持 FREEPARAMS 行为，还是需要显式 spec？
- [ ] golden 是否以实际 `AmpCalc` slots/拟合行为为参考？有意输出差异是否记录？
- [ ] 是否影响 `DecayInfo.print()`、fit 向量、Hessian、ToyMC 参数和 ROOT 输出？
- [ ] 是否只在 fit/输出层修补系数或特例？
- [ ] 显式声明的外部文件缺失/非法是否 fail-fast，且未声明的可选节点仍允许缺失？

### 新增/修改 runtime 或状态路径时

- [ ] 是否只共享不可变 `DecayInfo`/`AmpProgram`，每个消费者有独立 `AmplitudeRuntime`/workspace？
- [ ] `AmpEvaluator` 是否为 move-only owning facade（独占一个 runtime）？是否误用了
      non-owning view 或 `shared_ptr<AmplitudeRuntime>`？RuntimeBuilder 是否无全局单例？
- [ ] 是否引入函数级 static buffer 或共享可变设备状态？
- [ ] runtime 的公共窄接口是否仍只有 `intensity`？workspace 是否被误暴露？
- [ ] 是否使用计划层作为唯一尺寸/布局来源（Phase 2A 最小 `RuntimeSpec`/`BatchExecutionPlan`；
      Phase 2C 的 `FitExecutionPlan`/`MemoryLedger`；不得另算一套布局或回退 `MemoryLayout`/
      `FitAllocationAdapter`）？
- [ ] 实际分配是否经 `ExecutionPlanApply` 并记账（exact `resident_a` 严格相等、budget
      `actual <= planned`；未记录 budget 是否明确说明）？分块是否来自计划而非查询空闲显存？
- [ ] θ/A/Gram 是否通过 `ensureAmplitudes`/`ensureGram` 更新？输出是否使用一致 `FitSnapshot`？
- [ ] `FitSnapshot` 是否只用于调用作用域内、非 owning、带 version 检查，且未进入公共 API？
      Writer 长期保存时是否使用 host `FitResult`？
- [ ] 是否区分 ∂A/∂θ 与 NLL gradient/Hessian？

### 新增/修改 kernel 或设备路径时

- [ ] 是否使用 backend 原语处理 device guard、alloc/copy/query、transfer/reduce 和 launch，
      没有在业务层直接 set device/copy/query？
- [ ] 设备查询失败是否显式失败/告警（`query_device_memory` 返回 false 不得当成 0 或回退
      `total_memory`）；跨设备拷贝/归约是否走 `peer_copy`/`peer_reduce_sum`（或保持既有的
      持久 scratch 语义）？
- [ ] 物理 kernel 是否仍在对应数值模块，没有被错误搬进 backend？
- [ ] 是否避免逐事件 virtual dispatch？
- [ ] buffer 所属设备、跨设备传输和 launch/grid/batch 策略是否显式？
- [ ] 设备 module/handle/workspace 是否逐 runtime 管理，而非放进 `AmpProgram` 或全局共享？
- [ ] 是否有小输入正确性测试、CPU/GPU parity、性能基准和失败路径测试？
- [ ] `ExecutionPlan` 是否按 Fit/ToyMC 场景构建，而非全局单例？
- [ ] 新增/调整计划公式、region、chunk 或 env 读取时，是否同步更新 `MemoryLedger` 对账、
      `test_fit_execution_plan`/`test_p2c_execution_plan`/`test_fit_workspace_bytes`，并说明
      哪些 region 无实际报告（如 `scan_workspace`/`scan_runtime_cache`）以及 JIT 是否入账？

### 新增拟合目标或统计量时

- [ ] 是否新增 `LikelihoodTerm`/Objective，而不是修改 AmpRuntime？
- [ ] 是否区分振幅导数与目标函数导数？
- [ ] 统计 nuisance/profile 参数是否留在 Objective/拟合层？
- [ ] 是否保持现有 NLL/Hessian/ROOT 输出兼容？

### 新增 ToyMC/相空间功能时

- [ ] 是否使用 `PhaseSpaceSource`/`PhaseSpaceBatch`，保留 base weights、顺序、参考系和 RNG 状态？
- [ ] 是否明确 weighted/unweighted 的权重公式，并测试 base weight 不为空的情况？
- [ ] 是否避免每批重置同一 seed，并保存/恢复调用方 `gRandom` 状态？第一版是否声明非线程安全？
- [ ] 是否能在没有 analysis、没有 data/phsp/bkg 的进程里运行？
- [ ] 同一 seed 的逐事件一致性是否只针对同一个生成器；跨生成器是否只做权重/统计验证？
- [ ] fit 与 ToyMC 共享同一组参数时，是否显式使用同一 `ParameterizationSpec/ParameterPlan`？
- [ ] 公共入口是否保持 `ctpwa.toymc`（来源用 `source="genbod"|"genbod-weighted"|"tgen"`）？
      来源类/批次等新增实现是否放 `_internal`（非公共），并同步 README/CHANGELOG/§3.6 与公共面测试？

### 修改文件结构时

- [ ] 是否引入下层 include `Analysis.h` 或上层 include 私有实现？
- [ ] 是否在独立文件里能编译和测试？
- [ ] 是否保留旧 API 的适配层，而不是一次性切断外部脚本？
- [ ] xfail/skip 是否遵守 §7.4，并已绑定 issue 与修复退出条件？
- [ ] 是否遵守 §3.6 公共 API 精简：新增公共名须有明确用户需求并更新 `__all__`/README/CHANGELOG；
      其余内部/调试类型放 `ctpwa._internal`，不得泄漏到顶层？

### Phase 2C / G2C 完成检查单（初版 2026-12-19 归档；v2.1/v2.2 复审加固检查单见下）

> 状态说明：以下 `[x]` 表示**实现 / 门禁 / 证据已确认**；`[ ]` 表示**未运行 / 未验证 /
> 待维护者签收**。
> 详细证据见 [doc/architecture-m2-phase2c-notes.md](doc/architecture-m2-phase2c-notes.md) §3/§4。

- [x] `RuntimeSpec` v2（`Batch`/`FitResident`/`ToyMC`、`streaming`、`event_layout`、
      `batchMode` 兼容；去掉 `batch_mode`）与精度/设备/模式 fail-fast；
- [x] `FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`（初版 15 regions；v2.1 扩展为 18）在 `ExecutionPlan.cu`
      唯一派生；Batch/ToyMC 计划独立构建；Fit 计划放置/分块/公式自洽校验；
- [x] `MemoryLedger`（exact `resident_a`；budget 对账；未记录 budget 明确跳过）与
      `ExecutionPlanApply` 消费计划；`Initialize` 顺序锁定；
- [x] `analysis` 写出/扫描 chunk 来自计划；`getNLL/getHessian/reCalcAmp/computeMatrixErrors/
      writeResult/writeInterfResult` 后刷新并 `verify`；`release` 清空 plan/ledger；
- [x] 删除 `FitAllocationAdapter`/`MemoryLayout` 及旧 C++/Python 测试；无第二套布局 token；
- [x] B3：`free_memory_known` + `query_device_memory` + 无 `total_memory` 回退；
      `checkCapacity(FitExecutionPlan)`/`evaluate_plan_capacity` fake 测试；
- [x] Backend `peer_copy`/`peer_reduce_sum`/`PeerElemType`；`MultiGpuStorage` 用 `peer_copy`
      + 持久 scratch；迁移模块无裸 `cudaMemGetInfo`/`cudaMemcpyPeer`；
- [x] `AmpCasDecay`/`AmpCalc`/`NLL`/`Fit`/`Hessian`/`Output` 实际内存报告与 fit runtime 逐卡
      报告；账本映射与测试（`test_fit_workspace_bytes` 90 checks 等）；
- [x] CPU 最终全量 **813 passed / 0 failed / 63 skipped / 0 errors** + 既有 1 xfailed
      （`p2c_cpu_full6.log`，全部测试改动定稿、host 空闲；`full5` 新增静态测试前为
      812/0/63/0）；CPU slow 1 passed；纯 host **11975 checks**；state **611 checks**；
      golden **34 configs**；
      `build_and_run.sh` 全量 rc=0；`test_fit_execution_plan` all passed；
      `test_fit_workspace_bytes` 90 checks；`test_backend` ALL PASSED；
- [x] `test_p2c_execution_plan.py` 静态/行为覆盖（15 tests；**CPU final full6 row 15 passed /
      29 s** 与 **GPU 15 passed / 84.79 s** 双日志确认）；
- [x] **CUDA 构建**：`CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 python3 setup.py
      build_ext --inplace`，RC=0；`_cuda.so` `06402a7-dirty / 2026-12-18T18:13:47Z`；
- [x] **GPU 单卡门禁**：12 批合计 **794 passed / 10 skipped / 1 xfailed**（约 45.8 min；
      `scripts/run_tests_gpu.sh` 含 Phase 2C 批；`p2c_gpu_*.log`）；
- [x] **GPU golden/fingerprint**：golden 4 配置 CHECK OK；fingerprint 7/7 一致（nll ≤2.274e-13、
      grad ≤6.366e-12、hess ≤6.403e-10，0 坏点）；
- [x] **Phase 2C GPU benchmark（初版 v2.0 时点；v2.1 本轮未重跑，见下方 v2.1 清单）**：`tests/baselines/benchmark_baseline_gpu_sm120.json` 已重跑写回
      （captured `2026-12-18T19:16:18Z`；simple/with_trans/eff2/ident4 17.38/34.20/25.01/19.66 s；
      单卡小样本，非 G0/多卡）；
- [x] **M1-M2 A/B（CPU）**：overall PASS；fingerprint 7/7、静态 17 配置 expected=57/
      unexpected=0、ROOT 4/4 逐位一致（`build/p2c_ab/out/summary.txt`）；
- [x] **真实多卡 GPU/集群（2026-12-20；2×A100-40GB，job 1216779/1231296；`e67e767`+`c2a761a`）**：
      全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed（1:37:27，B_RC=0；总 954）**；
      `multigpu_parity.py`/`multigpu_results.py` PASS；双卡下 3 个原 skip 用例实际执行通过；
      见顶部多卡验证块与 2C notes 顶部注；
- [ ] **G0 大样本性能基线 / GPU benchmark / GPU A-B**：本次仅全量 pytest + parity/results，
      未做 G0 大样本 benchmark/GPU A/B（旧 `benchmark_baseline_gpu_sm120.json` 保持旧 captured 值）；
- [ ] 原生 float `.so` 验证；`CTPWA_ALLOC_LEDGER=1` 的 CUDA 构建（GPU ledger 门禁，若需要）；
      `test_memory_monitor`（~40 GB）— 未运行；
- [ ] 统一 `job_validate_all.sh` 新资源参数（`--cpus-per-task=16 --mem=50000`、`MAX_JOBS=8`、
      A100 override）与 `run_tests_gpu.sh` 新接入 parity/results 的集群端到端复验 — 未运行；
- [ ] GPU 覆盖边界：`test_cpu_*`（CPU-only）、GPU 脚本外个别文件未在 GPU 跑（CPU 已覆盖）—
      不宣称 GPU 全仓无遗漏；
- [ ] **正式签收**：G2C（及 G0/G1/G2A/G2B）由维护者确认；本计划不代签；G0 缺口（大样本/
      GPU benchmark/A-B）补齐前不写成“G2C 已签收”或“Phase 2 全部完成”。

#### v2.1 复审加固检查单（2026-12-19；历史归档；18 regions；session-69ecb397 意见）

> 状态说明：`[x]` = 实现/证据已确认；`[ ]` = 未完成/未运行/待维护者。详见
> [2C notes §9](doc/architecture-m2-phase2c-notes.md) 与
> [review hardening 附录](doc/architecture-m2-phase2c-hardening.md)。本节不改变上方初版
> 检查单的历史记录，也不改变“正式签收待维护者”的边界。

- [x] **G2B helper 内部 RAII**：`DeviceMomentaList` 分配即登记；`convertToLorentzVectors`
      按计划字节校验并返回 RAII；`test_write_result_helper_exception_frees_partial_momenta`
      （`CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc`，`_alloc_ledger` live=0）通过；
      `test_device_leak.py` 9 passed；
- [x] **G2C 3.1 计划化**：`WriteMemoryPlan` + `output_full`（ResultBuilder/writeInterfResult
      全量缓冲+momenta 按计划字节分配、交叉校验、峰值入账）；`gram_workspace`（Gram 去
      free-memory 收窄 + `DevBuffer` RAII + peak 报告；`test_phsp_chunk` 26 checks）；
      `hessian_transient`（Hessian chunk 由冻结 policy/ctx 驱动、不再按空闲显存定 chunk；
      vv/segment/unified/remote/peer/weights 峰值入账；`test_fit_workspace_bytes` 109 checks）；
      cache2 扫 61 个可用 configs（a≤60,P≤25；`custom_p17` 按 16-param cap 预期拒绝）0 超限；
- [x] **G2C 3.2 scan 可靠上界**：唯一 `scan_ctx` + 6 个 `fitScan*` 报告；`scan_workspace`/
      `scan_runtime_cache` 入账（18 项 init 后全记录，未用路径 0）；`BatchIntegrals`
      workspace `DevBuffer` RAII + `workspace_peak_bytes`；TRUTH=777/1333 尾批实测入账、
      重复调用峰值不变；free_phsp 流式 init `batch_a`/`scan_runtime_cache` >0；
- [x] **G2C 3.3 env 冻结**：`ExecutionPolicy` 构造期一次冻结（JIT/NO_KIN/NO_STATIC/
      NO_PROP6/KEEP_SLAMP/SL_BATCH_MB/AD/NO_LIFT/LIFT_GRAD/NO_BWR_SPEC/HESS/UH）；
      `RuntimeContext` 在 `addBlock` 前 apply、cas 后 `setSlBatchBytes`；构造后设 8 env
      plan 不变、NLL/Hessian 不变、ledger verify 通过；构造前 `CTPWA_JIT=1` fail-fast；
      `keep_slamp` env-only；trans 关闭逐 JP 早释放、`var_equal`-only early 保持旧行为；
- [x] **G2C 3.4 多卡 scratch + SKIP**：`runtime_cache`/`nll_workspace`/`scan_*` 含多卡 reduce
      scratch（AmpCalc `n_theta*8`；NLL `3*na*cpx` reduce + primary 专属项；Gram/Hessian
      peer）；`capacity_known`/`skip_allowed`/`capacity_skip_allowed`；`Initialize` 仅
      已知容量不足可跳过，query failure/未知显式抛错；C++ `test_fit_execution_plan` [4]/[8]
      与 `test_fit_workspace_bytes` 通过；
- [x] **6 类专项测试**：`test_p2c_hardening.py` 11、`test_p2c_execution_plan.py` 16、
      `test_m2_write_interf.py` 14、`test_m2_boundaries.py` 19、`test_device_leak.py` 9；
      build6 定向 27 passed/60.93 s（`p2c_final_run3.log`）；
- [x] **CPU/C++ 门禁（v2.1）**：build5 与 build6 全量均为 **830 passed / 0 failed / 63 skipped /
      0 errors**（build5 `p2c_cpu_full_after_hardening.log`；build6 最终
      `p2c_cpu_full_final.log`，`CPU_FULL_RC=0`）；C++ `p2c_cpp_host_final.log` rc=0
      （`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 109 checks、
      `test_phsp_chunk` 26 checks、`test_model_host_only` 11975/0 含 34 golden）；
- [x] **CPU A/B（v2.1）**：`p2c_ab_final.log` overall PASS（parent `b901672` vs head
      `b769b71-dirty`，82.6 s；7/7 fingerprint ok、0 坏点、static/ROOT 仅预期差异；fresh
      产物 `build/ab_m1_artifacts/`）；注意 `tests/baselines/ab_m1/` 当前仍为 M1 时点
      tracked 基线、未同步，是否同步由 lead 后续处理；
- [x] **build6 CPU 全量终跑**：**830 passed / 0 failed / 63 skipped / 0 errors**
      （`p2c_cpu_full_final.log`，`CPU_FULL_RC=0`；`test_p2c_execution_plan.py` 16/33 s、
      `test_p2c_hardening.py` 11/25 s 等）；
- [x] **CUDA 构建（build6）**：RC=0（`p2c_cuda_build6.log`，`_cuda.so` `b769b71-dirty /
      2026-12-19T03:04:53Z`，11:15）；
- [x] **GPU 12 批（单卡 RTX 5060 8GB）**：**810 passed / 10 skipped / 1 xfailed**（初版 794/10/1）；
      批次 1–8 见 `p2c_gpu_full_final.log`（48+1xfail、12+2skip、45+3skip、38、5、22、
      99+4skip、229）；`run_tests_gpu.sh` 单次 30min 上限在 Phase 2C 批开始后 SIGTERM，剩余
      4 批单独重跑：Phase 2C **27 passed / 172.24 s**（`p2c_gpu_phase2c.log`）、M1 基线/状态
      92+1skip、M2 运行期 135、M2 状态/写结果 58（`p2c_gpu_remaining_final.log`）；
- [x] **GPU golden / fingerprint（v2.1）**：golden 4 配置 CHECK OK
      （`p2c_gpu_golden_final.log`）；fingerprint 7/7 一致、0 坏点（nll ≤4.547e-13、
      grad ≤2.728e-12、hess ≤2.037e-10；`p2c_gpu_fingerprint_cmp_final.log`、
      `p2c_gpu_fp_final.json`）；
- [x] **GPU hybrid actual≤planned**：4 配置 hybrid（floatAmps=True）全部 verify 通过、0 超限
      （`p2c_gpu_peak_evidence2.log`/`p2c_gpu_peak_evidence.log`，详见 2C notes §9.4.5）；
- [ ] **GPU benchmark / GPU A/B（v2.1；历史时点）**：当时未重跑 GPU benchmark（旧
      `tests/baselines/benchmark_baseline_gpu_sm120.json` 保持旧 captured 值）；GPU A/B 未单独跑
      （A/B 为 CPU clean-parent）；另 `tests/baselines/ab_m1/` tracked 基线未同步。
      **后续（2026-12-20）**：2×A100-40GB 真实多卡已验（job 1216779/1231296；全量 888/65/1/0、
      parity/results PASS），但 G0 大样本/GPU benchmark/GPU A-B 仍未做；
- [ ] **覆盖边界/残余**：**真实多卡/集群已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；
      全量 888/65/1/0、parity/results PASS）**；`test_memory_monitor`（~40GB 显存）、原生 float
      `.so`、CUDA alloc ledger、G0 大样本/GPU benchmark/GPU A-B、统一脚本新接入的集群端到端
      复验仍未跑；`computeUnifiedHessian` 内部裸 cudaMalloc 保留（chunk/峰值已入计划/报告）；
      `JITCustom` 静态自门控保留；CPU OMP `getFitFractions` ~1e-12 漂移（既有 atomicAdd）；
      不宣称 GPU 全仓无遗漏；
- [ ] **正式签收**：G2C 正式签收待维护者/剩余硬件门禁；本计划不代签；不写成“G2C 已签收”
      或“Phase 2 全部完成”。

### 公共 Python API 精简检查单（2026-12-19 晚；2026-12-20 `devicemanager`→`dev` 更名；详见 §3.6）

> 状态：`[x]` = 实现/证据已确认；`[ ]` = 正式签收待维护者。
> **f16697d 时代**：代码/测试提交 `f16697d`（43 files，+650/-406）+ `3df118b`、文档 `6ca7bc4`；
> 最终门禁已回填（CPU/CUDA 构建、CPU 全量 890/0/63/1/734.00 s、C++ host RC=0、GPU 13 批
> 864/10/1、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS 48.0 s）。
> **更名轮（2026-12-20）**：代码/测试提交 `43da714`（8 files，+26/-24）；CPU/CUDA 构建/定向、
> CPU 最终全量 `dev_cpu_full_final.log` 890/0/63/1/785.25 s（`DEV_CPU_FULL_RC=0`）、GPU 13 批
> 864/10/1（新批 48/303.37 s；+audit → 864/16/1）、golden 4 配置 CHECK OK、fingerprint 7/7 一致
> 0 坏点（hess ≤3.347e-10）、CPU A/B PASS 48.5 s 均已回填；C++ host 改名轮未重跑（沿用
> `api_cpp_host.log` RC=0）；不改写既有 G0–G4 签收边界。

- [x] 公共顶层仅 4 个小写类 + 2 个函数；`ctpwa.__all__ == ["decayinfo","dev","analysis",
      "toymc","backend","build_info"]`（`test_cpu_api` 断言精确 6 名、4 类均为小写、`devicemanager`/
      `DeviceManager` 等旧名不在顶层）；
- [x] pybind 类名注册为小写 `decayinfo`/`dev`/`toymc`（`analysis` 不变）；`_internal` 转发后端
      全部非下划线符号 + 别名 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 指向同一类型
      （`DeviceManager is dev`、`devicemanager is dev`）+ `BACKEND`/`FALLBACK_REASON`；
      `ctpwa.diagnostics` 子模块保留；
- [x] **设备管理器更名（2026-12-20；`43da714`）**：`ctpwa.devicemanager` → **`ctpwa.dev`**；
      旧顶层 `devicemanager` 移除；C++ `DeviceManager` 类型/`src/device/DeviceManager.*` 与
      `_internal.DeviceManager`/`_internal.devicemanager` 别名保留；`example/fit.py`/
      `benchmark_baseline.py`/`test_structure`/`test_precision`/`test_runtime_boundaries`/
      `test_cpu_api` 已迁移；
- [x] `toymc` 公共简化入口：`source="genbod"`（默认）|`"genbod-weighted"`|`"tgen"`（大小写
      不敏感/兼容别名；未知来源显式 `ValueError`）；`ctpwa._internal.TGenPhaseSpaceSource` 等
      对象重载仍可高级使用；`toymc(info, source="tgen")` 内部构造 TGen source；
- [x] `Objective` 不再顶层暴露：公共经 `analysis.getObjective()`；新增
      `addQuadraticPenalty(indices, center, weight=1.0, name="")`（与 `addGaussianConstraint`
      同为便捷方法）；`Objective`/term 类仅 `_internal`；keep_alive 语义不变；
- [x] 测试迁移：`test_cpu_api`（公共面精确断言）、`test_architecture_boundaries`/
      `test_runtime_boundaries`/`test_m2_boundaries`（顶层仅 4 类，内部类型在 `_internal`，
      `AmpProgram`/`AmpCalc`/`DevBuffer`/`MultiGpuStorage`/`FitSnapshot`/`ExecutionBackend`
      不绑定）、`test_phase3_toymc`（20；公共面 + source 字符串 + 对象重载）、
      `test_phase4_objective`（17；`test_public_objective_via_analysis_only`）等；
- [x] 示例/脚本迁移：`example/fit.py` → `ctpwa.dev()`；`example/gen_phsp_mc.py` →
      `_internal.PhaseSpaceGenerator`；`scripts/run_tests_gpu.sh` → `_internal.FALLBACK_REASON`；
      `tests/cpu_backend/dump_results.py` → `_internal.BACKEND`；`example/README.md` 同步；
- [x] **CPU 构建/全量（已回填）**：`api_cpu_build3.log` RC=0（`_cpu.so` 20:22；`git_revision=
      f16697d-dirty`、`build_time=2026-12-19T12:22:06Z`）；**最终 `api_cpu_full_final.log` →
      890 passed / 0 failed / 63 skipped / 1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**；
      `api_cpu_full2.log`（build2，787.32 s）同结果旁证；`api_cpu_full1.log` 在 build 中废弃、
      未作证据；定向 `api_test3.log` **79 passed/1 skipped/104.52 s**（cpu_api 10 = 9 passed + 1 skipped、
      runtime_boundaries 33、phase3 20、phase4 objective 17）；`fit_driver` 11 含在全量内；
- [x] **CUDA 构建/其余门禁（已回填）**：CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；
      **27,709,232 B**；`build_time=2026-12-19T12:22:57Z`、`git_revision=f16697d-dirty`）；
      C++ host `api_cpp_host.log` **RC=0**；GPU 13 批 **864 passed / 10 skipped / 1 xfailed**
      （新批 `api_gpu_p34_batch.log` **48 passed/307.40 s**；+audit 6 skipped → 864/16/1；
      `api_gpu_part1/2/3.log`）；golden `api_gpu_evidence.log` **CHECK OK: 4 configs match**；
      fingerprint `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、
      hess ≤2.692e-10）；CPU A/B `api_ab2.log` **overall PASS（48.0 s；首跑 `api_ab.log` 失败由
      `3df118b` 修复）**；docs commit 紧随 `f16697d` + `3df118b`；
- [x] **更名轮 CPU/CUDA 构建与定向（已回填）**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；
      **6,841,928 B**；`git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；
      CUDA `_cuda.so` 00:37（`dev_cuda_build1.log` RC=0；**27,704,824 B**；
      `build_time=2026-12-19T16:36:56Z`）；定向 `dev_test1.log` **103 passed / 9 skipped /
      110.86 s**（test_cpu_api 9 pass+1 skip、runtime_boundaries、phase3、phase4_objective、
      structure、precision；收集 954）；
- [x] **更名轮其余门禁（已回填）**：CPU 最终全量 `dev_cpu_full_final.log` → **890 passed /
      0 failed / 63 skipped / 1 xfailed，785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；GPU 13 批唯一
      **864 passed / 10 skipped / 1 xfailed**（新批 `dev_gpu_p34_batch.log` **48 passed/303.37 s**；
      +audit 6 skipped → 864/16/1；`dev_gpu_part1/2/3.log`）；golden `dev_gpu_evidence.log`
      **CHECK OK: 4 configs match**；fingerprint `dev_gpu_fp.json` vs `api_gpu_fp.json` **7/7 一致
      0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤3.347e-10）；CPU A/B `dev_ab.log`
      **overall PASS（48.5 s）**；**C++ host 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；
      文档 commit 紧随 `43da714`；
- [ ] **残余/签收**：`_internal` 非公共/可能随重构调整；`Runtime.h`/`ExecutionPlan.h`/
      `ExecutionPlanApply.h`/`main.cu` 已把 AmpEvaluator/AmplitudeRuntime 窄接口措辞改为“内部
      稳定窄接口”，`include/app/Analysis.h` 诊断注释改为“不进入公共 API”（`test_runtime_boundaries`
      同步）；版本号不 bump（仍 `0.3.30`；发布时按既有流程）；C++ 侧类名/接口不变；旧顶层名
      移除为**破坏性变更**（迁移表见 §3.6 与 CHANGELOG 顶部）；G3/G4（及既有 Gate）正式签收
      仍待维护者，本计划不代签。

### 复审修复（turn-17）完成检查单（2026-12-19 晚；审查 session-69ecb397 turn 17；基线 `0dc4a4c`）

> 状态：`[x]` = 实现/最终证据已确认；`[ ]` = 正式签收待维护者。最终数字/commit 见
> [Phase 3/4 notes §10.6](doc/architecture-m2-phase3-4-notes.md)（提交 `458fa2c`）。本节不改变
> 上方 G2C/G3/G4 检查单的“正式签收待维护者”边界与历史结论。

- [x] **`Objective.paramNames` 顺序（task-43，必修）**：`AnalysisModelBackend::paramNames()` 改为
      `Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[n..]`（`[全部 Re | 全部 Im | θ]`）；
      `Objective.paramNames` 长度 == `nParams`；`analysis.getParamNames()` 不变；多耦合
      `with_trans`/`eff2`/`constraints_free` 顺序+坐标映射回归（合成项全局下标 1/nVector+1/2nVector）；
- [x] **Python Objective 生命周期（task-43）**：`analysis.getObjective` 绑 `keep_alive<0,1>`；
      `ctpwa.Objective(ana,...)` 构造 `keep_alive<1,2>`；refcount/weakref 生命周期测试
      （`del ana` 后 objective 仍可 value/gradient；全释后可回收）；C++ `AnalysisModelBackend`
      仍非 owning；
- [x] **RuntimeContext 构造异常保护（task-45，Phase 2C 建议）**：`release_amp_calc_if_context_ok`
      + `RuntimeContextConstructionGuard`（异常 release、成功 disarm；析构复用 helper）；仅测试
      故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`；`test_runtime_boundaries.py` 白名单仅允许该钩子；
      `test_p2c_allocation_audit.py` 6 tests（新增 `test_runtime_context_construction_failure_releases_ampcalc`：
      失败构造台账 peak=507,880B、live=0、allocs=3/frees=3；正常 evaluator 后 live=0）；
- [x] **Phase 3 元数据校验加固 + TGen 测试修正（task-44）**：共享 helper（仅 `mother_rest`，
      拒绝非 `mother_rest`/空 frame/order 不匹配/nFinal/weightMax 非法）；`RejectionSamplerCtx`
      `expected_final_state_order`/`expected_frame` 逐批校验；ToyMC 构造/generate 共用；C++
      第 10–11 组 fake source 负例；TGen `setSeed` 自比较修 `b4` vs `b`（实现未改）；Phase 3
      **20 tests**；
- [x] 本地定向证据：Phase 3 **20 passed/83.45 s**（`p34_t44_phase3_cpu.log`）；Phase 4
      **27 passed/10.58 s**（`tmp/phase4_task43_cpu_tests.log`）；audit 6 + `test_runtime_boundaries`
      33 = **39 passed/16.60 s**（`rev_lead_cpu1.log`）；`test_runtime_context_construction_failure_releases_ampcalc`
      **1 passed/1.26 s**（`rev_runtime_guard_test.log`）；`test_rejection_sampler` 扩展 all checks
      passed（`rev_cpp_host.log`）；`p34_t44_boundaries_cpu.log` **62 passed/12.71 s**；CPU 17:20
      重建 RC=0（`rev_cpu_build1.log`）、CUDA 17:25 重建 RC=0（`rev_cuda_build1.log`；`_cuda.so` 27,640,800 B）；
- [x] **最终门禁**：CPU 17:20 重建 RC=0（`_cpu.so`，`build_time=2026-12-19T09:19:58Z`）/
      CUDA 17:25 重建 RC=0（`_cuda.so` 27,640,800 B，`build_time=2026-12-19T09:22:26Z`）；
      C++ host **RC=0**（`rev_cpp_host.log`）；无并发干净 CPU 全量 `rev_cpu_full_final2.log`
      **889 passed / 0 failed / 63 skipped / 1 xfailed（685.16 s，`CPU_FULL_RC=0`）**；
      GPU 新批 **47 passed/266.90 s** + 12 批回归 → **863/10/1 等效**；golden 4 配置 CHECK OK、
      fingerprint 7/7 一致 0 坏点、CPU A/B PASS（42.6 s）；代码/测试提交 `458fa2c`，文档提交
      紧随其后；
- [ ] **正式签收**：G3/G4（及 G2C 补丁）正式签收仍待维护者；本计划不代签；不写成“已签收”。

### Phase 3 / G3 完成检查单（2026-12-19；实现 + 最终证据已归档）

> 状态说明：`[x]` = 实现/证据已确认；`[ ]` = 未运行/未复核/待维护者。详细证据、日志与残余见
> [doc/architecture-m2-phase3-4-notes.md](doc/architecture-m2-phase3-4-notes.md) §2/§4/§5/§8。
> 本节不改变上方 Phase 2C/v2.1/v2.2 检查单的历史记录或“正式签收待维护者”边界。

- [x] `PhaseSpaceSource`/`PhaseSpaceBatch` 契约：`momenta`/`base_weights`/`final_state_order`/
      `frame`/`trials`；`validate()` 显式失败；四动量 `(E,px,py,pz)` CPU float64；第一版声明
      非线程安全；
- [x] 统一权重语义：`weighted: w_eff = base_weight × intensity`；`unweighted: 接受概率 ∝
      w_eff/Imax`；Imax 自适应抬高+精确重判；C++ 1-D 玩具（`b=1+x`、`f=1+2x`；目标均值 12/19，
      忽略 base weight 为 7/12）检出遗漏；
- [x] `GenbodPhaseSpaceSource`：flat/`weighted_proposal`；stateful `mt19937_64`；同 seed 与
      legacy `PhaseSpaceGenerator.generate/generateWeighted` 逐位一致；连批不重复/`setSeed` 重放；
      flat 高末态可行性显式报错（64 点 probe，>1e10 试抽拒绝）；
- [x] `TGenPhaseSpaceSource`：`Generate()` 权重→`base_weights`、`GetWtMax()`、≤18/≥2、
      `gRandom` RAII 交换/恢复+调用方 seed 校验、`seed=0` 固定非零映射、同 seed 可复现/连批推进、
      与 GENBOD 权重/分布统计一致；
- [x] `RejectionSampler` 扩展：legacy `generate_flat` 逐位保留、`generate_next`、base_weights/
      trials 聚合、跨批 order/frame 与平权/带权一致性校验、接受 RNG 连续；C++ 6–9 组通过；
- [x] 独立 `ToyMC`：PImpl/move-only owning `AmpEvaluator`（独占 runtime）；不构造 analysis、
      不读 data/phsp/bkg、不建 Gram；`intensity`/`generate`/`write`；source order 校验；stats 键；
      RNG/seed 语义；FREEPARAMS/VSPACE 参数化一致；参数长度/plan 错配显式报错；
- [x] `analysis.generateMC` 兼容包装走同一编排，与独立 ToyMC 同 plan/seed/batch/source 事件
      一致（CPU 逐事件；GPU 同事件率 >0.99）；旧 stats 键/事件语义保留；`EventWriter` 与
      `ToyMC.write`/模块级 `writeMC`/`analysis.writeMC` 输出一致；`bind_toymc` 接线；
- [x] 静态边界：io ToyMC/source/EventWriter 不依赖 Analysis/DataReader/IntensityEvaluator/app；
- [x] Phase 3 专项：旧路径 `tests/test_phase3_toymc.py` **19 passed / 88.72 s**
      （迁移后拆分见 `tests/functional/test_toymc_contract.py`、`tests/scenarios/test_toymc_process.py`、
      `tests/contracts/test_toymc_static.py`）
      （`build/p34_phase3_test2.log`，15:07 构建/编辑前归档）；**C++ host `build_and_run.sh`
      RC=0**（`build/p34_cpp_host.log`：`test_rejection_sampler` 扩展 6–9 组通过）；
      **CUDA 构建 RC=0**（`p34_cuda_build1.log`）；
- [x] **最终 CPU 全量（`build/p34_cpu_full_final2.log`）**：**883 passed / 0 failed / 63 skipped /
      1 xfailed**（709.90 s / 11:49，`CPU_FULL_RC=0`；最终测试文件，含 Phase 3 19 tests 全过）；
      首次干净全量 `p34_cpu_full_final.log`（781.52 s，含修复前 Phase 4 测试）亦 883/0/63/1；
      15:07 并发环境 3 个 `test_cpu_numerics` F 已废弃，单跑/整文件/前缀均未复现；
- [x] **GPU Phase 3 新批**：**19 passed / 269.39 s**（`p34_phase3_gpu.log`；含 GPU 同事件率/
      TGen 统计）；GPU 兼容小批 37 passed/4 skipped（`p34_phase3_gpu_compat.log`）与 17 passed
      （`p34_phase3_gpu_mc_compat2.log`）；
- [x] **GPU 13 批**：等效 **858 passed / 10 skipped / 1 xfailed**（实际执行累计 881/10/1；
      `p34_gpu_part1/2/3.log`；新增批 Phase 3 19 + Phase 4 23 = 42）；`p34_gpu_p34_batch.log`
      整批重跑 **42 passed/285.56 s**；`test_p2c_allocation_audit.py` GPU 5 skipped；
- [x] **golden / fingerprint / A-B 已重跑**：GPU golden 4 配置 CHECK OK
      （`p34_gpu_evidence2.log`）；GPU fingerprint 7/7 一致 0 坏点（nll ≤6.821e-13、
      grad ≤3.638e-12、hess ≤8.768e-10；`p34_gpu_fp2.json`）；CPU A/B PASS
      （expected differences only，42.4 s；`p34_ab.log`）；
- [ ] **残余**：Python 自定义 `PhaseSpaceSource` 子类不支持；TGen 全局 `gRandom` 单线程、≤18；
      GENBOD flat 高末态显式报错；`analysis.generateMC` 候选 seed 派生改为 source 连续推进
      （旧签名/stats 键/语义/可复现保留，不保证与旧实现逐事件逐位相同）；**真实多卡/集群已由
      2×A100-40GB 验证（2026-12-20，job 1216779/1231296）**；大样本 G0/GPU benchmark/GPU A-B/
      原生 float `.so`/CUDA alloc ledger/`test_memory_monitor` 等 Phase 2C 残余沿用；
- [ ] **正式签收**：G3 正式签收待维护者；本计划不代签；不写成“G3 已签收”或“Phase 3 全部完成”。

### Phase 4 / G4 完成检查单（2026-12-19；实现 + 最终证据已归档）

> 状态说明：`[x]` = 实现/证据已确认；`[ ]` = 未运行/未复核/待维护者。详细证据、日志与残余见
> [doc/architecture-m2-phase3-4-notes.md](doc/architecture-m2-phase3-4-notes.md) §3/§4/§6/§8。

- [x] `Objective`/`LikelihoodTerm`/`ModelObjectiveBackend`/`NLLTerm`/`QuadraticPenaltyTerm`/
      `GaussianConstraintTerm`/`ObjectiveEvaluation`/`Objective` 实现；纯 fit 层不 include/引用
      配置、模型、四动量、求值/设备；`Objective` 不暴露振幅导数；
- [x] 参数布局 `[model(2*nVector+nTheta)|nuisance]`；完整 `paramNames`（`AnalysisModelBackend`
      把 `getParamNames()` 展开为 `[全部 Re | 全部 Im | θ]`，再追加 nuisance；**turn-17 修正
      初版 `Re/Im` 交错 bug**）；全局下标；
      空/重复/冲突名、长度/dtype/设备/下标越界显式报错；
- [x] `value` 可微；`gradient`/`hessian` 与 backend 一致；合成项解析 value/grad/Hessian；term
      增删/替换/`clearTerms`/自动去重/显式重名报错/删除不存在报错；`include_nll`；无 term 报错；
      `valueAndGrad`/`evaluate`（`need_hessian=false`）；
- [x] `AnalysisModelBackend` 直接调 `getNLL`/autograd/`getHessian`；不重建 runtime/model；不缓存
      全局 Objective；`Analysis.h` 未改（自由函数+`main.cu` 绑定）；`gradient` 不污染调用方图；
      `Objective.gradient/hessian/valueAndGrad/evaluate` 绑定释放 GIL；`value` 保留可微图；
- [x] `example/fit.py`：`UnifiedPWAOptimizer(objective=None)`；默认 `getObjective()`/可注入/
      `_LegacyAnalysisObjective` 回退；目标求值/梯度/Hessian 全经 `self.objective`（AST 静态
      守护）；`reparam`/`lbfgs`/`projected` 三路径；`amp_lambda` 等拟合层项与固定参考坐标/投影
      策略保留；带 nuisance Objective 构造期 `ValueError`（含 F1）；
- [x] 分层：`∂A/∂θ` 归 `AmplitudeRuntime`（内部/不稳定测试 API）；`AmpEvaluator` 公共窄接口
      不暴露；`Objective`/`AnalysisObjective` 静态禁词检查；
- [x] 兼容断言：`getNLL`/`getHessian`/参数名/`_fit_plan()` 前后不变；`writeResult` ROOT 键与
      主要矩阵不变；默认目标与基线一致测试；
- [x] Phase 4 专项：`test_phase4_objective.py` 12 + `test_phase4_fit_driver.py` 11 →
      **23 passed / 8.62 s**（`build/p34_phase4_test2.log`，15:07 构建）；**C++ host RC=0**；
      **CUDA 构建 RC=0**；
- [x] **最终 CPU 全量（`build/p34_cpu_full_final2.log`）**：883 passed / 0 failed / 63 skipped /
      1 xfailed（709.90 s / 11:49，RC=0；最终测试文件，覆盖修复后 Phase 4 23 tests；首次干净
      全量 `p34_cpu_full_final.log` 781.52 s 亦同）；GPU Phase 4 批首跑 2 failed（2 个测试侧问题，
      `test_phase4_objective.py` 15:32 已修复、CPU 复核 23/8.42 s；GPU part2 重跑
      23 passed/34.35 s，见 Phase 3/4 notes §4.3）；
- [x] **Phase 4 兼容回归**：**49 passed / 7 skipped（92.32 s）**；**扩展回归**：
      **185 passed / 1 skipped / 1 xfailed（155.54 s）**；最终 build5 全量覆盖；
- [x] **GPU 13 批**：等效 **858/10/1**（实际执行 881/10/1）；**兼容数值**：NLL 逐位相同、
      Hessian 逐位相同、grad 最大差 6.4e-12（另一次 7.96e-13）；C++ `Objective.gradient` vs
      Python AD 最大差 1.73e-11；**golden/fingerprint/A-B 已重跑**（4 配置 CHECK OK、7/7 一致
      0 坏点、CPU A/B PASS）；`p34_gpu_p34_batch.log` 整批重跑 **42 passed/285.56 s**；
      最终 CPU 全量 `p34_cpu_full_final2.log` 883/0/63/1；
- [x] **turn-17 复审修复（task-43）**：`AnalysisModelBackend::paramNames()` 改为
      `[全部 Re | 全部 Im | θ]`（多耦合 with_trans/eff2/constraints_free 顺序+坐标回归）；
      Python 两入口 `keep_alive` 持住 analysis（refcount/weakref 测试）；C++ 仍非 owning；
      Phase 4 **27 tests**（objective 16 + fit_driver 11；CPU 27/10.58 s、GPU 27/41.82 s）；
      最终 CPU 全量 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效、golden/fingerprint/A-B
      已重跑、提交 `458fa2c`（Phase 3/4 notes §10.6）；
- [ ] **残余**：nuisance/profile 拟合留 F1；Python 自定义 `LikelihoodTerm`/
      `ModelObjectiveBackend` 子类不支持；`fit.py` 非目标接口仍用 analysis；C++ `Objective`
      对 analysis 非 owning（C++ 调用方保证；Python 由 `keep_alive` 持住 analysis）；未重跑项
      沿用 Phase 2C 边界；
- [ ] **正式签收**：G4 正式签收待维护者；本计划不代签；不写成“G4 已签收”或“Phase 4 全部完成”。

#### v2.2 turn-12 阻断修复检查单（2026-12-19 晚；当前）

> 状态说明：`[x]` = 实现/证据已确认；`[ ]` = 未运行/未重跑/待维护者。详见
> [2C notes §10](doc/architecture-m2-phase2c-notes.md) 与
> [hardening 附录 §8–§13](doc/architecture-m2-phase2c-hardening.md)。本节不改变上方初版/
> v2.1 检查单的历史记录或“正式签收待维护者”边界。

- [x] **turn-12 ① `batch_ctx` 计划外分配关闭**：fit runtime 懒建 `batch_ctx`（首次 batch API
      才建；非 fit 立即建）；fit batch API 按 `batch_api_max_events`（=`max_g(batch_a_events_gpu)`；
      eff2=10000）分块（20000/15000 等价；`lastPlan`/amp_ptrs=最后一块；非 fit 不变）；
      `fitBatchApiCachePeakBytesPerGpu()` + 第 19 region **`batch_api_cache`**（仅 device0 非零；
      8 项 breakdown + `batch_api_max_events`，共 9 个 `batch_api_*` 字段）；`ExecutionPlanApply`/`main.cu`/`_fit_plan()`/
      ledger 全接入；
- [x] **turn-12 ② `getAmps` 瞬态 5 分配关闭**：`getAmps` 纯 kernel 发射（无
      `cudaMalloc/cudaFree/cudaMemcpy`；旧 Resonance 重载删除）；`AmpCalc::computeBlockAmplitudes`
      /`ensureAmpOffsets` 复用持久 block metadata + offset cache；Runtime `run_chains_blocks`
      与 batch evaluate 统一入口；offset cache 始终计入（`n_theta==0` 也计入；free_phsp
      3→2 样本五个计划字段各 +8B）；
- [x] **19 regions 与账本**：v2.1 18 项 + `batch_api_cache`（位于 `scan_runtime_cache` 后、
      `gram` 前）；仅 `resident_a` exact；init 后 19 项全记录（懒建前/device>0 为 0）；
      C++ `test_fit_execution_plan` 19 regions/公式/2-3 卡/19-region ledger；
- [x] **独立 AllocLedger 审计**：`AllocLedger` 增 `live_bytes`/`peak_live_bytes`（CPU 真实
      逐指针台账；CUDA 仅 `CTPWA_ALLOC_LEDGER=1` 构建）；`test_p2c_allocation_audit.py`
      **5 passed/11.51 s**：init eff2 16,999,980 ≤ 75,059,080（release=0）；getHessian
      3,440,128 ≤ 3,445,008（allocs 67/67）；getFitFractions 15,840,216 ≤ 22,321,620
      （allocs 63→55，上界 58）；getIntensity(20000) 14,480,184 ≤ 20,882,100（ledger actual=
      18,697,096；allocs 36/34）；custom_p17 tail777 1,156,496 ≤ 18,137,192
      （allocs ~484→419，上界 450）；`release` live=0；
- [x] **CPU build7 定向（已确认）**：`_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`；
      `test_p2c_execution_plan` 16、`test_p2c_hardening` 17、`test_p2c_allocation_audit` 5、
      `test_m2_boundaries` 19、`test_device_leak` 9、`test_m2_write_interf` 14、
      `cpu_numerics` 15/15、runtime 5 文件 135、MC/amp 等 32 passed/9 skipped、free_phsp/
      write/efficiency/matrix 等通过；`p2c_v22_run1.log` 52 passed/60.31 s（组合筛选）；
- [x] **C++ 纯 host（v2.2）**：`p2c_v22_cpp_host.log` **rc=0**：`test_backend` ALL PASSED
      （含 `[11] AllocLedger live_bytes/peak_live_bytes`）；`test_fit_execution_plan` all passed
      （19 regions/batch_api/2-3 卡）；`test_fit_workspace_bytes` **142 checks**（含
      `[7] getAmps zero-transient/computeBlockAmplitudes`）；`test_phsp_chunk` 26；
      `test_model_host_only` 11975/0（34 golden）；`test_analysis_state` 611；
- [x] **CPU 全量 v2.2**：**841 passed / 0 failed / 63 skipped / 0 errors**
      （`p2c_v22_cpu_full.log`，`CPU_FULL_RC=0`；较 v2.1 830 +11；每文件 plan 16、hardening 17、
      allocation_audit 5、m2_boundaries 19、device_leak 9、m2_write_interf 14、cpu_numerics 15、
      runtime 5 文件 135、`test_numerical` 37）；
- [x] **CUDA build7**：**RC=0**（24/24；`p2c_cuda_build7.log`；`_cuda.so` `b1d3f1a-dirty /
      2026-12-19T05:20:06Z`，13:30）；
- [x] **GPU v2.2 门禁**：**唯一 12 批等效 816 passed / 15 skipped / 1 xfailed**（v2.1
      810/10/1；+6 hardening、+5 audit skip）；**实际执行累计 844 passed / 19 skipped /
      1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，均通过；全部 RC=0）；
      `p2c_v22_gpu_part1.log`–`part4.log`；**GPU golden** 4 配置 CHECK OK、**fingerprint**
      7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10）；**实际峰值**
      （hybrid floatAmps=True）4 配置 actual≤planned（eff2 `batch_api_cache` 19,177,096≤
      21,362,100；free_phsp 15,976,216≤16,880,676；chunk maxdiff 0.0；ledger verify 全过；
      `batch_api_cache` 仅 device0 非零），见 `p2c_v22_gpu_evidence.log`/`p2c_v22_gpu_fp.json`；
- [x] **CPU A/B v2.2**：`p2c_v22_ab.log` overall PASS（expected differences only），45.9 s
      （parent `b901672` vs head `b1d3f1a-dirty`）；fresh 捕获/指纹在 `build/ab_m1_artifacts/`；
      tracked `tests/baselines/ab_m1/` 旧基线未改；
- [x] **真实多卡/集群（2026-12-20；2×A100-40GB）**：job 1216779/1231296；`e67e767`（batch API
      cap 动态派生）+ `c2a761a`（`run_tests_gpu.sh` 双卡自动 parity/results、`job_validate_all.sh`
      资源 16 CPU/50GB + `MAX_JOBS=8`、A100 override）；全量 pytest **888/65/1/0（1:37:27，
      B_RC=0）**、parity/results PASS；
- [ ] **未跑/残余**：`test_memory_monitor`（~40GB）；原生 float `.so`；
      CUDA alloc ledger 构建（CPU 真实审计；CUDA 默认不跟踪）；G0 大样本/GPU benchmark/GPU A-B
      未重跑；`tests/baselines/ab_m1/` tracked 旧基线未同步；统一脚本新资源/新接入的集群端到端
      复验未跑；
      `computeUnifiedHessian`/`reorderVVBlockInterleavedToGrouped` 裸 cudaMalloc 保留；
      `JITCustom` 静态自门控；CPU OMP `getFitFractions` ~1e-12 漂移；
- [ ] **正式签收**：G2C 正式签收待维护者/剩余硬件门禁；本计划不代签；不写成“G2C 已签收”
      或“Phase 2 全部完成”。
