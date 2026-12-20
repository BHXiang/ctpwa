# Phase 2C 复审加固与 turn-12 阻断修复（v2.2）评审响应附录

> **旧测试路径/层名注记（2026-12-20）**：本文为历史归档；文中 `tests/test_*.py` 均为重构前旧根目录路径，
> 旧 L0/L1/L2（结构/数值/端到端）测试分层也已退役。现行 pytest 按三层目录组织在 `tests/debug/`、
> `tests/functional/`、`tests/scenarios/`（静态/架构合同在 `tests/contracts/`，硬件专项在 `tests/hardware/`），
> 设计见 `doc/pytest-development-guide.md`，旧→新逐项映射见 `tests/migration_map.yaml`，实施记录见
> `doc/pytest-migration-report.md`。历史数字、结论与签收边界不变。

> **公共 Python API 已精简（2026-12-19 晚；2026-12-20 设备管理器更名）**：本文档为历史归档；文中涉及的 Python 类名/调试接口
> （如 `ctpwa.DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/
> `PhaseSpaceGenerator`/`Objective`/`PhaseSpaceSource` 等）现均位于 `ctpwa._internal`（下划线
> 命名空间、**非公共 API**，仅测试/高级/调试；保留 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 别名）；
> 顶层公共仅 4 个小写类 `ctpwa.decayinfo`/`dev`/`analysis`/`toymc` +
> `ctpwa.backend()`/`ctpwa.build_info()`（设备管理器 2026-12-19 晚期曾名 `devicemanager`，2026-12-20 更名 `dev`；
> 旧顶层 `devicemanager` 已移除）。历史数字、结论与签收边界不变；详见 `CHANGELOG.md` 顶部条目、
> `ARCHITECTURE_REFACTOR_PLAN.md` §3.6 与 `doc/architecture-m2-phase3-4-notes.md` §11。

> **真实多卡/集群验证更新（2026-12-20；2×A100-40GB；job 1216779/1231296；`e67e767`+`c2a761a`）**：
> 2×A100-40GB（Slurm `gpupwa` 分区，`--gres=gpu:a100:2`、`--qos=pwadedicate`，CUDA sm_80；
> V100 `gpu` 分区 100+ pending 故用空闲 A100）已完成真实多卡验证：全量 pytest **888 passed /
> 65 skipped / 1 xfailed / 0 failed（1:37:27，B_RC=0；总 954）**、`multigpu_parity.py`/
> `multigpu_results.py` PASS；`e67e767` 修复 2 卡 batch API cap 断言（eff2=5000，动态派生）、
> `c2a761a` 将 parity/results 接入 `run_tests_gpu.sh` 并修 `job_validate_all.sh` 资源（16 CPU/50GB
> + `MAX_JOBS=8`）与 A100 override。**本文档历史章节中“真实多卡未跑/多卡未验证/仅 fake 2/3 卡”
> 等表述为当时时点记录，现以本条为准**（历史数字、结论与签收边界不变）。仍待：G0 大样本/
> GPU benchmark/GPU A-B、原生 float `.so`、CUDA alloc ledger、`test_memory_monitor`（40GB）、
> 统一脚本新接入的集群端到端复验；正式签收待维护者。详见 `CHANGELOG.md` 顶部条目、
> `ARCHITECTURE_REFACTOR_PLAN.md` 顶部多卡验证块与 `doc/architecture-m2-notes.md` §5.6 /
> `doc/architecture-m2-phase3-4-notes.md` §12。

> 日期：2026-12-19（晚）
> 分支：`refactor/model-runtime-m1`（初版 Phase 2C 代码/测试 `ae56cd1`；v2.1 加固源码/测试
> `6526b85`、v2.1 文档 `b1d3f1a`；**v2.2 turn-12 阻断修复源码/测试提交 `c807d73`**；
> 文档由 lead 做 docs commit）
> 评审来源：session-69ecb397 对 Phase 2A/2B/2C 的独立复审（v2.1：G2A 可签收；G2B helper
> 内部 RAII 残余；G2C 3.1–3.4 阻断 + 6 类专项测试；**turn 12：`batch_ctx` 计划外分配 +
> `getAmps` 瞬态 5 分配两项阻断**）
> 主记录：[doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md) **§10（v2.2）**
> / §9（v2.1 归档）；
> 计划：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md)；
> M2 索引：[doc/architecture-m2-notes.md](architecture-m2-notes.md) §5。
> 本文件原在 `.gitignore` 忽略范围内；v2.1 文档提交 `b1d3f1a` 已用 `git add -f` 将其纳入
> 跟踪，v2.2 修改直接 `git add` 即可。

## 0. 当前状态（v2.2；turn-12 两项阻断已关闭并附独立审计）

- **turn-12 两项阻断已实现并附独立审计**：
  ① `batch_ctx` 改**懒建**（fit 首次 batch API 才建；非 fit 仍立即建）+ fit batch API 按
  `batch_api_max_events` 分块（eff2=10000；20000/15000 等价）+ 新增
  `fitBatchApiCachePeakBytesPerGpu()` 与第 19 region **`batch_api_cache`**（仅 device0 非零；
  8 项 breakdown + `batch_api_max_events`，共 9 个 `batch_api_*` 字段）；
  ② `AmpCasDecay::getAmps` 改为**纯 kernel 发射**（无 `cudaMalloc/cudaFree/cudaMemcpy`；
  旧 Resonance 重载删除），复用 `AmpCalc` 持久 block metadata + 持久 offset cache；
  `computeBlockAmplitudes`/`ensureAmpOffsets` 统一 fit/scan/batch 入口；offset cache 在
  `ampcalc_cache_for_gpu` **始终计入**（`n_theta==0` 也计入；free_phsp 3→2 样本差 8B）。
- **19 regions**：v2.1 18 项 + `batch_api_cache`（位于 `scan_runtime_cache` 与 `gram` 之间）；
  仅 `resident_a` exact；init 后 19 项全记录（`batch_api_cache` 懒建前 0；device>0 恒 0）。
- **独立 AllocLedger 审计（CPU 真实逐指针台账；`live_bytes`/`peak_live_bytes`）**：
  `tests/test_p2c_allocation_audit.py` **5 passed / 11.51 s**：
  init eff2 peak=**16,999,980** ≤ plan.totalBytes=**75,059,080**（release live=0）；
  getHessian 3,440,128 ≤ 3,445,008（allocs 67/67，live=(6,96B)）；
  getFitFractions 15,840,216 ≤ 22,321,620（allocs **63→55**，上界 58；
  live=(11,5,280,160B)）；getIntensity(20000) 14,480,184 ≤ 20,882,100（ledger actual=
  18,697,096；allocs 36/34）；custom_p17+truth tail777 1,156,496 ≤ 18,137,192
  （allocs **~484→419**，上界 450）；详见 §11。
- **CPU build7 证据（已确认）**：`_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`
  （`p2c_cpu_build7.log` RC=0）；定向：plan 16、hardening 17、allocation audit 5、
  m2_boundaries 19、device_leak 9、m2_write_interf 14、cpu_numerics 15/15、runtime 5 文件
  135、MC/amp 等 32 passed/9 skipped、free_phsp/write/efficiency/matrix 等通过；
  **CPU 全量 v2.2 最终 `build/p2c_v22_cpu_full.log` → 841 passed / 0 failed / 63 skipped /
  0 errors（`CPU_FULL_RC=0`；较 v2.1 830 +11）**；C++ 纯 host
  `p2c_v22_cpp_host.log` **rc=0**：`test_backend` ALL PASSED（含 `[11] AllocLedger`）、
  `test_fit_execution_plan` all passed（19 regions/batch_api/2-3 卡）、
  `test_fit_workspace_bytes` **142 checks**（含 `[7] getAmps zero-transient`）、
  `test_phsp_chunk` 26、`test_model_host_only` 11975/0（34 golden）、state 611。
- **GPU v2.2 门禁（最终）**：**CUDA build7 RC=0**（24/24，13:30；`_cuda.so` `b1d3f1a-dirty /
  2026-12-19T05:20:06Z`，`build/p2c_cuda_build7.log`）；**唯一 12 批等效 816 passed /
  15 skipped / 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；实际执行累计
  **844 passed / 19 skipped / 1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，均
  通过；所有批次 RC=0）。**GPU golden** 4 配置 CHECK OK；**GPU fingerprint** 7/7 一致、
  0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10）；**GPU 实际峰值**
  （hybrid，floatAmps=True）4 配置全部 actual≤planned（eff2 `batch_api_cache` actual
  19,177,096 ≤ planned 21,362,100；free_phsp 15,976,216 ≤ 16,880,676；chunk maxdiff 0.0；
  ledger verify 全过；GPU `batch_api_cache` 仅 device0 非零），详见 §12。
- **CPU A/B v2.2**：`build/p2c_v22_ab.log` → **overall PASS（expected differences only）**，
  45.9 s（parent `b901672` vs head `b1d3f1a-dirty`）；fresh 捕获/指纹产物在
  `build/ab_m1_artifacts/`（ignored）；tracked `tests/baselines/ab_m1/` 旧基线未改。
- **状态**：**复审 2 阻断点已实现并附独立审计（待重审/签收）；正式签收待维护者/剩余硬件门禁**；本文件不代签，
  不写“G2C 已签收”或“Phase 2 全部完成”；G0/G1/G2A/G2B 边界与 2A/2B 既有结论不变。
- **v2.1 归档**：§0 旧内容与 §1–§7 保留为 v2.1（18 regions / `6526b85` / `b1d3f1a`）历史
  归档；当前 v2.2 详情见 §8–§13（与 notes §10 一致，差异以 notes §10 为准）。

## 0A. v2.1 归档状态（历史；18 regions；当前 v2.2 见上及 §8–§13）

- **复审意见已实现并附证据**：G2B helper 内部 RAII、G2C 3.1（写出/Gram/Hessian 计划化与
  chunk 唯一来源）、3.2（单 scan context + 峰值入账）、3.3（`ExecutionPolicy` 冻结）、
  3.4（多卡 reduce scratch 入计划 + `SKIP_MEM_CHECK` 仅放行已知容量不足）、6 类专项测试。
- **region 从 15 扩展为 18**：新增 `hessian_transient`、`output_full`、`gram_workspace`；
  `scan_workspace`/`scan_runtime_cache` 由未记录改为实际峰值入账；仅 `resident_a` 仍为 exact。
- **CPU/纯 host/C++ 门禁**：build6（`_cpu.so` `b769b71-dirty / 2026-12-19T03:04:09Z`，11:04）
  与 build5 CPU 全量均为 **830 passed / 0 failed / 63 skipped / 0 errors**（build6 最终：
  `build/p2c_cpu_full_final.log`，`CPU_FULL_RC=0`；build5：
  `build/p2c_cpu_full_after_hardening.log`）；build6 定向 **27 passed / 60.93 s**
  （`build/p2c_final_run3.log`）；C++ `build/p2c_cpp_host_final.log` **rc=0**
  （`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 109 checks、
  `test_phsp_chunk` 26 checks、`test_model_host_only` 11975/0 含 34 golden configs、
  `test_backend` ALL PASSED）；CPU A/B **PASS（expected differences only）**
  （`build/p2c_ab_final.log`，parent `b901672` vs head `b769b71-dirty`，82.6 s；
  7/7 fingerprint ok、0 坏点、static/ROOT 仅预期差异；fresh 产物 `build/ab_m1_artifacts/`；
  `tests/baselines/ab_m1/` tracked 旧基线未改）。
- **GPU 门禁（v2.1，单卡 RTX 5060 8GB；CUDA build6 RC=0，`_cuda.so` `b769b71-dirty /
  2026-12-19T03:04:53Z`，11:15 重建）**：12 批合计 **810 passed / 10 skipped / 1 xfailed**
  （初版 Phase 2C 为 794/10/1）。批次 1–8 见 `build/p2c_gpu_full_final.log`（48+1xfail、
  12+2skip、45+3skip、38、5、22、99+4skip、229）；**`run_tests_gpu.sh` 单次 30 分钟上限在
  Phase 2C 批开始后 SIGTERM**，剩余 4 批单独重跑：Phase 2C **27 passed / 172.24 s**
  （`p2c_gpu_phase2c.log`：plan 16 + hardening 11）、M1 基线/状态 92+1skip、M2 运行期 135、
  M2 状态/写结果 58（`p2c_gpu_remaining_final.log`）。**GPU golden** 4 配置 CHECK OK
  （`p2c_gpu_golden_final.log`）；**GPU fingerprint** 7/7 一致、0 坏点（nll ≤4.547e-13、
  grad ≤2.728e-12、hess ≤2.037e-10；`p2c_gpu_fingerprint_cmp_final.log`、
  `p2c_gpu_fp_final.json`）；**GPU hybrid 实际峰值** 4 配置 actual≤planned
  （`p2c_gpu_peak_evidence2.log`/`p2c_gpu_peak_evidence.log`，§4）。**本轮未重跑 GPU
  benchmark**（旧 `benchmark_baseline_gpu_sm120.json` 保持旧 captured 值）；**GPU A/B 未单独
  跑**；**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；全量
  888/65/1/0、parity/results PASS，见顶部注）**；`test_memory_monitor`、原生 float `.so`、
  CUDA alloc ledger 仍未跑。
- **正式签收**：复审意见已实现并附证据，**G2C 正式签收待维护者/剩余硬件门禁**；本文件不代签，
  不写“G2C 已签收”或“Phase 2 全部完成”。G0 仍缺大样本性能基线/GPU benchmark/GPU A-B
  （真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20）；
  G0/G1/G2A/G2B 签收边界不变；M2 初版 Phase 2A/2B 结论不改写（本轮补齐 G2B helper 残余）。

## 1. v2.1 复审结论与关闭矩阵（归档）

复审结论（session-69ecb397）：G2A 可签收；G2B 主体完成、剩 helper 内部 RAII；G2C 暂不具备
签收条件（3.1 计划外分配/第二套 chunk；3.2 `scan_runtime_cache` 不可靠/未记录；3.3 JIT/env
可绕过；3.4 多卡 scratch 未入计划 + `SKIP_MEM_CHECK` 可绕过查询失败）；建议补 6 类专项测试。

| 复审项 | 关闭状态 | 实现（关键文件/要点） | 测试（关键项） | 实测证据（字节，actual/planned） | 残余边界 |
|---|---|---|---|---|---|
| G2B：helper 内部 RAII | **实现完成 / CPU 门禁通过** | `include/app/AppSupport.h`：`DeviceMomentaList` 在每次 `cudaMalloc` 成功后立即登记所有权（再做故障注入/拷贝），异常由局部析构释放；`convertToLorentzVectors` 返回 RAII 容器并按计划 `output_momenta_bytes` 校验布局；`ResultBuilder.cu` 直方图后 `reset` | `tests/test_device_leak.py::test_write_result_helper_exception_frees_partial_momenta`（`CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc`；`_alloc_ledger` live=0）；`test_device_leak.py` 9 passed | 单测 1 passed / 4.95 s（build6）；build5 全量 `test_device_leak.py` 9 passed | G2B 正式签收待维护者；CUDA 默认构建未开 `CTPWA_ALLOC_LEDGER`，不称 GPU ledger 已验证 |
| G2C 3.1：计划外分配/第二套 chunk | **实现完成 / CPU+C++ 门禁通过** | 写出：`include/output/WriteMemoryPlan.h` + `ResultBuilder.h/.cu` + `AnalysisWrite.cu`（`output_full` 全量结果/partial/四动量/干涉/上转 + misc 按计划字节分配、交叉校验、实测峰值回写）；Gram：`PhspGram*.cu` 去 `query_device_memory`/`free/8` 收窄、chunk 只来自计划、`DevBuffer` RAII、三入口峰值报告、`PhspChunk.h` 口径；Hessian：`ExecutionPolicy` 冻结 chunk/fast，`Full/CouplingHessianCtx` 新字段，`ComputeHessian.cu` 删 `free_mem/4` chunk，`HessianContrib.cu` RAII+峰值，`AmpGen::computeUnifiedHessian` 用冻结 chunk 并回报窗口/块/remote/peer 峰值 | `test_p2c_hardening.py`（output_full 强制 chunk、free_phsp 流式峰值、plan/ledger 新字段）；`test_p2c_execution_plan.py`（WR/TRUTH/HESS/UH env override、eff2/free_phsp）；`test_m2_write_interf.py`（2 个 output_full 计划项）；`test_phsp_chunk.cpp` 26 checks；`test_fit_workspace_bytes.cpp` 109 checks；`test_fit_execution_plan` [3]/[4] | eff2 WR=500：`output_full` 1,660,880/1,660,964；free_phsp 1,660,880/1,660,964；with_trans 1,981,024/1,981,180；simple 1,580,844/1,580,920；Gram simple 484,128/960,064、with_trans 2,881,152/5,762,304、eff2 960,128/1,920,256、free_phsp 1,920,256/1,920,256；Hessian eff2 3,440,592/3,445,008、with_trans 4,882,240/4,886,720、simple 2,000,168/2,004,392、free_phsp 248,416/260,672；cache2 扫 61 个可用 configs（a≤60,P≤25；`custom_p17` 按 16-param cap 预期拒绝）**0 超限** | `computeUnifiedHessian` 内部仍裸 `cudaMalloc/cudaFree`（chunk/峰值已入计划与报告）；`gram_workspace` 为 resident/stream 包络；Hessian 瞬态为分段上界报告口径 |
| G2C 3.2：scan 上下文/报告不可靠 | **实现完成 / CPU+C++ 门禁通过** | `Runtime.cu`：唯一 `scan_ctx`（懒建、`cap=fit_n_gpus`、尾批复用；去掉按 active-GPU 数多份缓存），新增 6 个 `fitScan*BytesPerGpu()`；`ExecutionPlan.cu` `scan_runtime_cache` 按唯一上下文 + breakdown（ampcalc/SL peak/aux/scratch，`scan_reduce_scratch` 子集）；`scan_workspace` = `BatchIntegrals` ws + primary `theta_dev`；`BatchIntegrals` 加 `workspace_peak_bytes`、ws 改 `DevBuffer` RAII | `test_p2c_hardening.py::test_free_phsp_streaming_peaks_recorded`、`test_tail_batch_scan_peaks_recorded`（777/1333）；`test_p2c_execution_plan.py` free_phsp/eff2；C++ `test_fit_execution_plan` [3]/[4]（breakdown、2/3 卡）；`test_fit_workspace_bytes` [4] | eff2 TRUTH=777：`scan_workspace` 111,920/118,136（差 777×8 保守 weights）、`scan_runtime_cache` 2,309,512/19,841,588、`batch_a` 74,592/960,000；1333：191,984/202,648、3,234,696/19,841,588、127,968/960,000；free_phsp init `batch_a` 960,000/960,000、`scan_runtime_cache` 14,455,944/15,360,388；重复调用峰值不变、verify 通过 | 真实多卡实际未跑；`scan_runtime_cache` 取保守上界（actual 常明显小于 planned）；CPU OMP `getFitFractions` ~1e-12 漂移（既有 atomicAdd，非计划/账本） |
| G2C 3.3：JIT/env 可绕过 | **实现完成 / CPU+C++ 门禁通过** | `include/runtime/ExecutionPolicy.h`（纯 host）；`buildFitExecutionPlan` 入口一次冻结 `policy`；`RuntimeContext` 在 `addBlock` 前 `applyExecutionPolicy`、cas 构造后 `setSlBatchBytes`；`AmpGen.cu` 执行路径改成员（jit/prop6/kin/static/keep_slamp/ad/lift/lift_grad/bwr_spec/SL batch），不再 getenv；Hessian chunk/fast 由 ctx 冻结值驱动；独立 `AmpCalc`/`AmpCasDecay` 保留一次 env 默认快照；`keep_slamp` env-only | `test_p2c_hardening.py::test_env_freeze_after_construction`、`test_jit_enabled_before_construction_fails_fast`；`test_p2c_execution_plan.py` HESS/UH env override；C++ `test_fit_execution_plan` [6]/[6b]/[7]；`test_fit_workspace_bytes` [6] | 构造后设 8 个 env（JIT/NO_KIN/NO_STATIC/NO_PROP6/SL_BATCH_MB/UH_CHUNK/HESS_CHUNK/KEEP_SLAMP）：plan 前后相等、policy jit=false/keepSlamp=false、Hessian 数值不变、chunk 仍 1234/2345、ledger verify 通过；`CTPWA_JIT=1` 构造前 fail-fast | `JITCustom::jitEnabled()`/`jitCompileBlock` 静态自门控保留（直接非 AmpCalc 路径仍读 env；JIT 未入账）；纯诊断 env 按需读取；`AmpCasDecay`/`AmpCalc` 独立构造各读一次 env 默认 |
| G2C 3.4：多卡 scratch + SKIP 绕过 | **实现完成 / C++ fake 门禁通过** | 计划：`runtime_cache` primary&&n_gpus>1&&n_theta>0 +`n_theta*8`；`nll_workspace` primary&&n_gpus>1 含 `3*na*cpx` reduce scratch（连同 primary 专属项，等布局差 `5*na*cpx+16*na+16+n_theta*8`）；`scan_runtime_cache` 含 reduce scratch 子集；Gram/Hessian peer 入计划；`DeviceManager::CapacityResult{capacity_known,skip_allowed}` + `capacity_skip_allowed()`；`Initialize.cu` 仅 `skip_requested && capacity_known && skip_allowed && capacity_skip_allowed` 才跳过，否则显式抛错（提示 SKIP 不能绕过 query failure/未知） | C++ `test_fit_execution_plan` [4]（2/3 卡公式/placement、等布局差、Gram/Hessian peer）、[8]（fake query failure/unknown/unavailable/missing/mixed 2 卡）；`test_fit_workspace_bytes` [4]/[5]；`test_p2c_hardening` SKIP 静态/行为；`test_m2_boundaries` 第 19 项；`test_p2c_execution_plan` B3 | C++ `test_fit_execution_plan` all passed；`test_fit_workspace_bytes` 109 checks；静态断言 `capacity_known`/`skip_allowed`/`capacity_skip_allowed` 与“SKIP 不能绕过 query failure”通过 | 真实多卡硬件未跑；真实 OOM 跳过路径未在 GPU 验证（仅 fake/静态/正常路径） |
| 建议 6 专项测试 | **实现并运行（CPU double + GPU hybrid 均已覆盖）** | ① `N_phsp>chunk`：eff2+WR=500；② 流式 hybrid 多副本：free_phsp 峰值项（CPU double + GPU hybrid 4 配置）；③ 不同尾批共存：777/1333；④ helper 构造途中异常：`CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc`；⑤ 构造后改 env：8 开关；⑥ 多卡 scratch/skip fake：C++ [4]/[8] | `test_p2c_hardening.py` 11、`test_p2c_execution_plan.py` 16、`test_m2_write_interf.py` 14、`test_m2_boundaries.py` 19、`test_device_leak.py` 9；C++ 三件套 | 见各行与 `doc/architecture-m2-phase2c-notes.md` §9.4–§9.5（GPU hybrid 见 §9.4.5） | 真实多卡硬件/多卡尾批实际未跑（仅 C++ fake 2/3 卡公式）；GPU 上真实 OOM 跳过路径未验证（仅 fake/静态/正常路径） |

## 2. ExecutionPolicy 冻结清单与映射

`include/runtime/ExecutionPolicy.h` 定义：`jit`、`prop6`、`kin`、`static_factors`、
`keep_slamp`、`ad`、`lift`、`lift_grad`、`bwr_spec`、`hess_fast`、`sl_batch_bytes`、
`hessian_segment_chunk_events`、`hessian_unified_chunk_events`。

- 冻结：`buildFitExecutionPlan` 入口调用 `executionPolicyFromEnv(max_known_sample_events)`
  一次 → `fit.policy`；计划公式、`RuntimeContext`（`applyExecutionPolicy` 在 `addBlock` 前；
  cas 构造后 `setSlBatchBytes`）、`Full/CouplingHessian`、`ComputeHessian`/`HessianContrib`、
  `AmpGen` 全部只读该冻结值；构造后改 env 不改变 plan/执行。
- 映射：
  - `CTPWA_JIT`/`CTPWA_NO_JIT` → `jit`（默认 false；plan 构造期 `jit=true` fail-fast）；
  - `CTPWA_NO_PROP6`/`CTPWA_NO_KIN`/`CTPWA_NO_STATIC`（存在即关）→ `prop6`/`kin`/`static_factors`；
  - `CTPWA_KEEP_SLAMP`（存在即 true，**env-only**）→ `keep_slamp`（`releaseStaticCasData` 跳过释放；
    `early_sl_release = program.earlyStaticSLReleaseEnabled() && !keep_slamp`）；
  - `CTPWA_AD`（`'0'` 关）→ `ad`；`CTPWA_NO_LIFT`（`'1'` 关）→ `lift`；`CTPWA_LIFT_GRAD`（`'1'` 开）→ `lift_grad`；
  - `CTPWA_NO_BWR_SPEC`（存在即关）→ `bwr_spec`；`CTPWA_HESS_FAST`（CPU 恒 true；GPU `atoi!=0`）→ `hess_fast`；
  - `CTPWA_SL_BATCH_MB`（`>0`→MB<<20，默认 2GiB）→ `sl_batch_bytes`；
  - `CTPWA_HESS_CHUNK`/`CTPWA_UH_CHUNK`（`>0` 覆盖；默认 `min(50000/150000, max(1, max_known_sample_events))`）
    → `hessian_segment_chunk_events`/`hessian_unified_chunk_events`（计划字段/每卡字段/ctx 同值）。
- 计划期一次性读取但不在 policy 内：`CTPWA_WR_BATCH`、`CTPWA_TRUTH_BATCH`（→
  `write_result_batch_events`/`batch_scan_events`）；`phsp_gram_batch_events`/
  `phsp_stream_batch_events` 由公式派生（不读 env）。
- `keep_slamp`/`trans`/`var_equal`：`keep_slamp` 仅 env；`trans` 使
  `AmpProgram::early_static_sl_release_=false`（关闭逐 JP 早释放），但 `keep_slamp=false`；
  `var_equal` 存在独立字段、不进 `getConstraints()`，`var_equal`-only 的 early 保持旧行为；
  `Initialize` 末尾仍 `releaseStaticCasData()`（保留自由/conjugate 链、释放固定链），仅
  `keep_slamp` 整体跳过。
- 纯诊断 env（`PROF`/`MEMPROBE`/`UH_PROBE`/`JIT_DEBUG`/`ABLATE`/`DUMP_*`/`PLAN_DUMP`/
  `HESS_CHECK`/`GRAD_DEBUG`/`STATIC_DEBUG`/`FD_*`/`POL_MODE` 等）保留按需读取，不参与计划/预算。

## 3. ExecutionPlan v2.1：18 regions（exact/budget 与 ledger 规则）

顺序固定，仅 `resident_a` 为 exact；其余为 budget 上界。`MemoryLedger::verify()`：exact 必须
已记录且 `actual==planned`；budget 已记录要求 `actual<=planned`；未记录 budget 跳过（通用协议；
analysis 路径已记录全部 18 项）；未记录 exact/未知 region 抛错。analysis 在 `Initialize` 末尾、
`getNLL`/`getHessian`/`reCalcAmp`/批积分/`computeMatrixErrors`/`writeResult`/`writeInterfResult`/
`computeCouplingHessian` 后刷新并 verify；`release()` 清空 plan/ledger 与峰值向量。

| # | region | exact | 口径 |
|---|---|---|---|
| 1 | `resident_a` | 是 | `amp_offsets[g].back()*amp_elem_bytes`（float2=8 / double=16） |
| 2 | `sl_table_peak` | 否 | `n_resident*n_polar*sl_peak_rows*16`；early/keep 规则决定峰值行（early=false 或 keep_slamp 为全表） |
| 3 | `sl_table_aux` | 否 | cas 辅助缓冲上界（σ 动量、decayNodes/slComb/polMap 等；取全量上界） |
| 4 | `sl_scratch_peak` | 否 | `max_cas(min(nEv,SL 批上限)*scratch_per_sl*16+3*nNodes*4)`，批上限 = `policy.sl_batch_bytes` |
| 5 | `runtime_cache` | 否 | `ampcalc_cache_for_gpu`：block metadata/AST aux、maps、AD desc、offset、params/grad；`n_theta>0` 逐事件 dF+T+prop6+kin+static（按冻结开关）；primary&&n_gpus>1&&n_theta>0 另 +`n_theta*8` reduce scratch |
| 6 | `nll_workspace` | 否 | `nll_workspace_for_gpu`（持久+scratch；primary 专属；n_gpus>1 含 `3*na*cpx` reduce scratch；n_theta>0 非流式含 d_P_part/d_w/d_S） |
| 7 | `hessian_workspace` | 否 | `hessian_workspace_bytes(n_amp,n_theta)`；仅 primary |
| 8 | `hessian_transient` | 否 | `max(segment, unified)`；segment = vv_total + upcast + max(fast,fallback) + weights + misc（`4096+2*ext*16+(2a+P)^2*8`）；unified(P>0) = max(db_call,phsp_call)+`4096+ext*40+(2a+P)^2*8+P²*8+peer_scratch`；remote 项 `2*P²*8+(4aP+P+2a)*8+16`；db 权重 `(n_data+n_bkg)*8`；`ext=a+P` |
| 9 | `output_workspace` | 否 | `chunk=min(max(write_result_batch_events,phsp_stream_batch_events),n_phsp)`；amp upcast + total + partial + interf 最坏 pair |
| 10 | `output_full` | 否 | `max(result_final+result_partial+momenta, interf_total+interf_partial+pairs+upcast)+misc`；momenta 按全部样本×config 粒子数×32B；misc=`npart*8+npairs*4+namp*32+80`；streaming writeInterf 不分配全量缓冲，不更新 |
| 11 | `batch_a` | 否 | `max(ceil(batch_scan_events/n_gpus), min(phsp_stream_batch_events,n_phsp[g]), 1)*n_polar*n_amp*elem` |
| 12 | `scan_workspace` | 否 | `batch_scan_events*(n_polar*cpx+n_polar*n_amp*cpx+upcast?+8) + (primary?n_theta*8:0)` |
| 13 | `scan_runtime_cache` | 否 | 唯一 scan context 上界：`ampcalc_cache_for_gpu(nEv=batch_a_events_gpu,n_gpus)+nEv*n_polar*full_sl_rows*16+cas_aux+sl_scratch_peak`；含 breakdown（ampcalc/SL peak/aux/scratch，reduce 子集） |
| 14 | `gram` | 否 | `n_amp²*16`，仅 `gram_device` |
| 15 | `gram_double` | 否 | 流式 `n_amp²*16`，仅 `gram_device` |
| 16 | `gram_workspace` | 否 | `max(resident,stream)`；resident=`chunk_gram*nP*nA*16+nA²*16+(nA==1?4096:0)+peer(gram_device nA²*16)`；stream=`upcast+scaled+m_c+batch_d+m_d+peer(gram_device 2*nA²*16)`；批 A 归 `batch_a` |
| 17 | `input_weights` | 否 | `Σ events[g][*]*8`（保守全样本；无权重实际 0） |
| 18 | `theta` | 否 | `n_theta*8`，仅 primary |

init 后 18 项全部记录：未用路径记 0（如 `output_full`/`hessian_transient`/`scan_workspace`
在写出/Hessian/扫描前为 0；resident 的 `scan_runtime_cache`/`batch_a` 为 0；非 primary 的
`theta`/`hessian_workspace`、非 gram_device 的 `gram`/`gram_double` 为 0）。
`gram`/`gram_double` 实际==计划，但语义仍为 budget；唯一 exact 为 `resident_a`。

## 4. 实际 vs 计划（关键数字）

以下为 CPU double、单卡、build6（`b769b71-dirty / 2026-12-19T03:04:09Z`）复测；
`actual/planned`：

- init：`gram_workspace` simple 484,128/960,064、with_trans 2,881,152/5,762,304、
  eff2 960,128/1,920,256、free_phsp 1,920,256/1,920,256；
  `scan_runtime_cache` free_phsp 14,455,944/15,360,388（resident 配置 init 0）；
  `batch_a` free_phsp 960,000/960,000；`resident_a` 四配置均精确相等。
- NLL：`nll_workspace` simple 1,060,896/1,540,992、with_trans 1,061,232/1,541,648、
  eff2 1,060,976/1,541,136、free_phsp 48,144/48,256；`runtime_cache` 均 <= planned。
- Hessian：`hessian_transient` simple 2,000,168/2,004,392、with_trans 4,882,240/4,886,720、
  eff2 3,440,592/3,445,008、free_phsp 248,416/260,672；`hessian_workspace` 216/240、1,368/1,512、
  664/712、80/80。cache2 61-config 扫描（`+P²*8` 前）0 超限（eff2 3,440,592/3,444,880、
  with_trans 4,882,240/4,886,592、nested_free 1,168,208/3,553,792、with_deep_trans
  1,616,832/12,325,184、free_phsp 248,416/260,672）；build6 最终 `+P²*8` 仅放宽 P>0 的
  unified 预算（eff2/with_trans +128；nested_free 受 segment 主导不变）。
- 写出：`output_full` eff2 WR=500 1,660,880/1,660,964；free_phsp 1,660,880/1,660,964；
  with_trans 1,981,024/1,981,180；simple 1,580,844/1,580,920；`output_workspace` chunk 随
  计划（eff2 WR=500 → 12,000/320,000；free_phsp streaming interf → 320,000/320,000）。
- 尾批：TRUTH=777 `scan_workspace` 111,920/118,136、`scan_runtime_cache` 2,309,512/19,841,588；
  TRUTH=1333 191,984/202,648、3,234,696/19,841,588；actual = planned - chunk×8（保守 weights）
  再含 theta_dev；重复调用峰值不变；`getFitFractions` 重复 maxdiff 1.271e-12 / 1.034e-12（既有漂移）。
- chunk/env：eff2 HESS/UH=1234/2345 → `hessian_transient` 807,272/811,688；构造后设 8 个
  env → plan 相等、Hessian 不变、policy 不漂移、ledger verify 通过；构造前 `CTPWA_JIT=1` fail-fast。
- G2B：`test_write_result_helper_exception_frees_partial_momenta` 1 passed/4.95 s，live=0。

**GPU hybrid（单卡 RTX 5060 8GB，CUDA build6；`floatAmps=True`）实际峰值**（详见 notes §9.4.5；
`build/p2c_gpu_peak_evidence2.log`/`p2c_gpu_peak_evidence.log`，全部 verify 通过、0 超限）：

- simple：`gram_workspace` 484,128/1,440,064、`hessian_transient` 2,480,168/2,484,392、
  `output_full` 1,580,844/1,580,920、`output_workspace` 640,000/640,000；`writeInterfResult`
  不适用（npartials=1）。
- with_trans：`gram_workspace` 2,881,152/8,642,304、`hessian_transient` 7,762,240/7,766,720、
  writeResult `output_full` 1,981,024/4,640,380、**writeInterfResult `output_full`
  4,640,228/4,640,380（hybrid 全量上转）**、`output_workspace` 3,440,000/4,640,000。
- eff2：`gram_workspace` 960,128/2,880,256、`hessian_transient` 4,400,592/4,405,008、
  `output_full` 1,660,880/1,660,964、`scan_workspace` 2,400,032/2,480,032、
  `scan_runtime_cache` 17,656,584/19,841,588、`output_workspace` 1,200,000/1,280,000。
- free_phsp（hybrid streaming）：`gram_workspace` **2,880,256/2,880,256（=plan）**、
  `hessian_transient` 344,416/356,672、`scan_runtime_cache` 14,455,944/15,360,388、
  writeResult `output_full` 1,660,880/1,660,964、streaming writeInterfResult
  `output_full` 1,660,880/1,660,964、`output_workspace` **1,280,000/1,280,000**（含 chunk pair）。

## 5. 测试与门禁矩阵

| 门禁 | 结果 | 日志/路径 | 备注 |
|---|---|---|---|
| CPU 全量（build5） | **830 passed / 0 failed / 63 skipped / 0 errors** | `build/p2c_cpu_full_after_hardening.log` | 含 plan 16、hardening 11、m2_boundaries 19、device_leak 9、m2_write_interf 14 等 |
| CPU 全量（build6） | **830 passed / 0 failed / 63 skipped / 0 errors**（`CPU_FULL_RC=0`） | `build/p2c_cpu_full_final.log`（11:21）、`build/p2c_cpu_build6.log` | `test_p2c_execution_plan.py` 16/33 s、`test_p2c_hardening.py` 11/25 s、`test_m2_boundaries.py` 19、`test_device_leak.py` 9、`test_m2_write_interf.py` 14 等均通过 |
| CPU 定向（build6） | **27 passed / 60.93 s** | `build/p2c_final_run3.log` | plan 16 + hardening 11；更早 `p2c_plan_run2.log` 16 passed/34.92 s、`p2c_hardening_run2.log` 11 passed/23.90 s |
| m2/写出/状态 | 28 passed（m2_boundaries 19 + device_leak 9）；22 passed/7 skipped（m2_write_interf 14 + free_phsp 等）；G2B helper 1 passed | build5 全量行；analysis2/core2 汇报 | G2B helper 异常单测亦单独复跑通过（4.95 s） |
| C++ 纯 host | **rc=0**：`test_fit_execution_plan` all passed（[1]–[8]，18 regions、2/3 卡 fake、SL keep、skip fake query）；`test_fit_workspace_bytes` **109 checks**；`test_phsp_chunk` **26 checks**；`test_model_host_only` **11975/0**（含 34 golden）；`test_backend` ALL PASSED 等 | `build/p2c_cpp_host_final.log` | `build_and_run.sh` rc=0 |
| CPU A/B | **PASS（expected differences only）**；unexpected_problems none；AB_RC=0；82.6 s；7/7 fingerprint ok、0 坏点；nll Δ0、grad ≤2.592e-11、hess ≤2.274e-13；static/ROOT 仅预期差异 | `build/p2c_ab_final.log`、`build/ab_m1_artifacts/`（fresh） | parent `b901672` vs head `b769b71-dirty`（`build_time 2026-12-19T03:04:09Z`）；`tests/baselines/ab_m1/` tracked 旧基线保持未改；GPU A/B 未单独跑 |
| CUDA 构建（build6） | **RC=0**（11:15）；`_cuda.so` `b769b71-dirty / 2026-12-19T03:04:53Z` | `build/p2c_cuda_build6.log` | 与 build6 CPU 源码一致 |
| GPU 12 批（单卡 RTX 5060 8GB） | **810 passed / 10 skipped / 1 xfailed**（初版 Phase 2C 794/10/1）；批次 1–8：48+1xfail、12+2skip、45+3skip、38、5、22、99+4skip、229；**单次 30min 上限在 Phase 2C 批开始后 SIGTERM**，剩余 4 批单独重跑：Phase 2C **27 passed/172.24 s**、M1 基线/状态 92+1skip、M2 运行期 135、M2 状态/写结果 58 | 批次 1–8：`build/p2c_gpu_full_final.log`；剩余：`build/p2c_gpu_phase2c.log`、`build/p2c_gpu_remaining_final.log` | 覆盖边界：`test_memory_monitor`（需 40GB）、原生 float `.so`、CUDA alloc ledger、真实多卡硬件未跑；GPU 脚本外个别文件由 CPU 覆盖 |
| GPU golden / fingerprint | golden 4 配置 CHECK OK；fingerprint 7/7 一致、0 坏点（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤2.037e-10） | `build/p2c_gpu_golden_final.log`、`build/p2c_gpu_fingerprint_cmp_final.log`、`build/p2c_gpu_fp_final.json` | 单卡 GPU；与 `static_model_baseline.json` 对照 |
| GPU hybrid 实际峰值 | 4 配置 hybrid（floatAmps=True）全部 actual≤planned、ledger verify 通过（§4） | `build/p2c_gpu_peak_evidence2.log`、`build/p2c_gpu_peak_evidence.log` | `simple` npartials=1 无合法 interf pair；其余覆盖写出/干涉 |
| GPU benchmark / GPU A/B | **本轮未重跑 benchmark**；GPU A/B 未单独跑 | — | `benchmark_baseline_gpu_sm120.json` 仍为旧 captured 值；A/B 为 CPU clean-parent |

## 6. 残余边界（如实）

1. **正式签收**：G2C 正式签收待维护者/剩余硬件门禁；G0 仍缺大样本性能基线/GPU benchmark/
   GPU A-B（**真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20，job 1216779/1231296**）；
   G0/G1/G2A/G2B 边界不变；Phase 2 整体未宣称完成。
2. **真实多卡（2026-12-20 已由 2×A100-40GB 验证）**：job 1216779/1231296（全量 888/65/1/0、
   parity/results PASS）已在真实 2 卡覆盖多卡 P2P/reduce、多卡 scan context 与 3 个原 skip
   用例；此前 fake 2/3 卡公式/placement + 单卡 GPU 测试保留。
3. **GPU 单卡 hybrid 已确认；多卡 actual 峰值专项未测**：单卡 RTX 5060 hybrid 4 配置实测
   actual≤planned（§4/notes §9.4.5；free_phsp streaming `gram_workspace`=plan；with_trans
   interf `output_full` 4,640,228/4,640,380）；**真实多卡/集群已由 2×A100-40GB 验证（2026-12-20；
   全量 888/65/1/0、parity/results PASS）**，但本次未做 40GB 级 `test_memory_monitor`/多卡
   actual 峰值专项测量，不把单卡证据夸大为 40GB/alloc ledger 已验证。
4. **`computeUnifiedHessian` 裸 `cudaMalloc` 保留**：chunk 由冻结 policy/参数控制、峰值已入
   计划/报告；但内部与 `reorderVVBlockInterleavedToGrouped` 仍裸分配，未全 RAII 化；不宣称
   逐分配 tracker。
5. **`JITCustom` 静态自门控保留**：`jitEnabled()` 首次调用缓存 env；analysis/fit 路径由
   `policy.jit` 冻结（构造后设 `CTPWA_JIT=1` 不启用；构造前 fail-fast）；直接非 AmpCalc 调用仍
   env-gated；JIT 物化缓存未入计划（默认关闭）。
6. **极端 P 由 P² 封口**：`hessian_transient` 含 `P²*8`（`res_hess`）与 `(2a+P)²*8`（输出张量）；
   build6 加入显式 `+P²*8`；61-config 扫描 0 超限；属分段上界口径。
7. **CPU OMP atomicAdd 漂移**：`getFitFractions` 重复调用 ~1e-12（1.27e-12/1.03e-12）；旧问题，
   `OMP=1` 逐位一致；测试容差 CPU `rtol=1e-10/atol=1e-12`（GPU 1e-6）；与计划/账本无关。
8. **`keep_slamp`/trans/var_equal**：见 §2；`var_equal`-only early 保持旧行为；`keep_slamp` env-only。
9. **保守上界**：`gram_workspace` 包络、`scan_runtime_cache` 以 `batch_a` 计、`runtime_cache`/
   `nll_workspace` 含保守 aux、`output_full` momenta 全样本、`input_weights` 全样本；未用路径 0。
10. **GPU alloc ledger/覆盖边界**：CUDA 默认未开 `CTPWA_ALLOC_LEDGER`（G2B live=0 在 CPU 验证；
    GPU 验证异常恢复/不崩溃，不称 GPU ledger 已验证）；`test_cpu_*`/`test_memory_monitor` 未在
    GPU 跑；不宣称 GPU 全仓无遗漏。
11. **既有保留项**：`getIntensity`/`generateMC` batch 上下文不入 fit ledger；`intensity()` dF
    性能债仍在；原生 float `.so` 未验证；JIT 未入账。
12. **benchmark / A-B 边界**：本轮未重跑 GPU benchmark（`tests/baselines/
    benchmark_baseline_gpu_sm120.json` 仍为旧 captured 值）；GPU A/B 未单独跑；CPU A/B
    PASS，但 `tests/baselines/ab_m1/` tracked 旧基线保持未改（fresh 产物在
    `build/ab_m1_artifacts/`，如需归档由 lead 后续单独处理）。

## 7. 归档与复核入口

- 详细实现/公式/证据：`doc/architecture-m2-phase2c-notes.md` §9（本附录 §1–§6 与其一致；
  若有差异以 notes §9 为准）。
- 计划/状态：`ARCHITECTURE_REFACTOR_PLAN.md` 顶部与 Phase 2C 节、完成检查单；M2 索引：
  `doc/architecture-m2-notes.md` §5；变更摘要：`CHANGELOG.md`（代码/测试提交
  `6526b85`；文档由 lead 做 docs commit）。
- 复核命令示例（CPU）：
  - `cd tests && PYTHONPATH=.. CTPWA_QUIET=1 OMP_NUM_THREADS=2 python3 -m pytest -q test_p2c_execution_plan.py test_p2c_hardening.py`
  - `./build/cpu_backend/test_fit_execution_plan tests/configs && ./build/cpu_backend/test_fit_workspace_bytes && ./build/cpu_backend/test_phsp_chunk && ./build/cpu_backend/test_model_host_only`
- 日志（均在 ignored `build/`）：`p2c_cpu_full_after_hardening.log`、`p2c_cpu_full_final.log`、
  `p2c_final_run3.log`、`p2c_plan_run2.log`、`p2c_hardening_run2.log`、`p2c_cpp_host_final.log`、
  `p2c_ab_final.log`、`p2c_cuda_build6.log`、`p2c_gpu_full_final.log`、
  `p2c_gpu_phase2c.log`、`p2c_gpu_remaining_final.log`、`p2c_gpu_golden_final.log`、
  `p2c_gpu_fingerprint_cmp_final.log`、`p2c_gpu_fp_final.json`、`p2c_gpu_peak_evidence.log`、
  `p2c_gpu_peak_evidence2.log`、`p2c_cpu_build6.log`、`ab_m1_artifacts/`。
- 提交：v2.1 源码/测试已提交 `6526b85`、文档 `b1d3f1a`（已将本文件经 `git add -f` 纳入
  跟踪）；`doc/architecture-m2-phase2c-notes.md` 已跟踪；`ctpwa/_cuda.so.bak-before-abl`
  不提交；本文件作者未 commit，文档由 lead 统一提交。

---

## 8. v2.2 turn-12 两项阻断关闭矩阵

> 评审来源：session-69ecb397 turn 12（v2.2 前置核查）；review 结论：“G2C 暂不能签收”，
> 仍有 2 类确定计划外设备分配：① Fit runtime 无条件建 `batch_ctx`（持久 metadata/aux +
> batch API 缓存未进计划/报告）；② `AmpCasDecay::getAmps` 每次 `cudaMalloc/free` 5 个瞬态
> 缓冲。并确认上轮 chunk/Policy/尾批/SKIP/Gram/Hessian 已关闭或未见新阻断。

| 复审项 | 实现（文件/要点） | 测试 | 独立审计/实测证据 | 残余边界 |
|---|---|---|---|---|
| ① `batch_ctx` 计划外分配 | `Runtime.cu`：`ensure_batch_ctx()` 懒建（fit 首次 batch API 才建；非 fit 立即建）；fit batch API 按 `batch_api_max_events=max_g(batch_a_events_gpu)` 分块（eff2=10000；`intensity`/`evaluate`；`N=20000`→10000+10000、`15000`→10000+5000；`lastPlan`/`amp_ptrs`=最后一块；非 fit 不变；异常 reset 重抛）；新增 `fitBatchApiCachePeakBytesPerGpu()`（device0：ampcalc peak+ΣSL peak+Σaux+max scratch+Impl A/ws/out 高水位）；`ExecutionPlan.h/.cu` 新增 `batch_api_max_events`+8 项 `batch_api_*_bytes` 与第 19 region `batch_api_cache`（仅 device0 非零）；`AnalysisMethods` 记录 ledger；`generateMC` 末尾 refresh；`main.cu`/`fitPlanDict` 绑定 | `test_p2c_hardening.py::test_batch_api_lazy_build_and_ledger`（init 19 行、batch_api_cache=0；getIntensity(20000) 后 g0>0≤plan、其余卡 0）、`test_batch_api_chunking_equivalence_and_generate_mc`、`test_batch_scan_tail_coexistence`（eff2 TRUTH=777 三上下文共存，19-region verify）、`test_large_aux_tail_scan_and_batch_api`、`test_peak_members_and_ledger_19_regions_wiring_static`；`test_p2c_execution_plan.py`；C++ `test_fit_execution_plan`（19 regions/batch_api/2-3 卡）；`test_fit_workspace_bytes` 142 checks；`test_backend` [11] | init eff2 peak=**16,999,980** ≤ plan.totalBytes=**75,059,080**；getIntensity(20000) 独立 peak=**14,480,184** ≤ planned `batch_api_cache`=**20,882,100**，MemoryLedger actual=**18,697,096**，allocs=(36,34)，live=(13,6,320,160B)，release live=0；eff2 plan breakdown=6,401,392+480,000+1,600,172+11,360,024+960,000+512+80,000=20,882,100 | 真实多卡硬件未跑；三上下文仅 CPU 单卡 + fake 2/3 卡计划；`batch_api_cache` 仅 device0 按设计；`batch_api_max_events` 保守（`batch_a` 上界）；GPU v2.2 实测：eff2 `batch_api_cache` actual **19,177,096** ≤ planned **21,362,100**、free_phsp **15,976,216** ≤ **16,880,676**、chunk maxdiff 0.0、ledger verify 全过 |
| ② `getAmps` 瞬态 5 分配 | `AmpGen.cuh/.cu`：`getAmps` 改纯 kernel 发射（持久 `d_resonances/d_all_params/d_all_channels/d_amp_offsets/d_event_offsets` 参数；函数体无 `cudaMalloc/cudaFree/cudaMemcpy`；旧 Resonance 重载删除）；新增 `AmpCalc::ensureAmpOffsets`（内容缓存上传/复用 `d_ev_off_cache_/d_amp_off_cache_`；不变不重传；扩容才重分配；计入 `offset_cache` 报告）与 `computeBlockAmplitudes`（持久 ResBlock metadata + offset cache → `cas->getAmps`；校验 block/cas/活性行/空指针）；`Runtime` `run_chains_blocks` 与 batch evaluate 统一走 `computeBlockAmplitudes`（不再直接调 `cas->getAmps`）；`ExecutionPlan.cu` offset cache 移出 `n_theta>0` **始终计入** `runtime_cache`/`scan_ampcalc`/`batch_api_ampcalc` | `test_p2c_hardening.py::test_getamps_transient_eliminated_and_offset_in_plan_static`、`test_offset_cache_always_counted_even_n_theta_zero`（free_phsp 3→2 样本五个字段各 +8B）、`test_large_aux_tail_scan_and_batch_api`；C++ `test_fit_workspace_bytes` [7]（142 checks）；`test_fit_execution_plan`；`test_backend` [11]；`test_p2c_allocation_audit.py` 5 tests | getFitFractions eff2 peak=**15,840,216** ≤ **22,321,620**；allocs **63→55**（上界 58）；live=(11,5,280,160B) 稳定；custom_p17 tail777 peak=**1,156,496** ≤ **18,137,192**；allocs **~484→419**（上界 450）；getHessian allocs=(67,67)、live=(6,96B)；offset delta=8B/上下文 | block metadata 仍为 addBlock 持久分配、offset cache 首次/扩容仍有分配（均已计入 ampcalc/offset_cache 与计划）；`computeUnifiedHessian` 裸 cudaMalloc 保留；JIT 未入账 |
| 上轮关闭项复核 | Gram/Hessian free-memory chunk 已删；所有 RuntimeContext 在 `addBlock` 前 apply Policy；唯一 `scan_ctx` + k≤cap 尾批复用自洽；JIT fit 计划构造期 fail-fast；SKIP 仅放行已知容量不足；除上述两项未发现另一确定性公式错误 | `test_p2c_execution_plan` 16、`test_p2c_hardening` 17、`m2_boundaries` 19、`m2_write_interf` 14、`device_leak` 9；C++ 三件套 | 见 §12 | v2.1 残余继续有效（真实多卡/40GB/float `.so`/CUDA alloc ledger 等） |

## 9. 19-region 表与 `batch_api_cache`（v2.2）

固定顺序：`resident_a`, `sl_table_peak`, `sl_table_aux`, `sl_scratch_peak`,
`runtime_cache`, `nll_workspace`, `hessian_workspace`, `hessian_transient`,
`output_workspace`, `output_full`, `batch_a`, `scan_workspace`, `scan_runtime_cache`,
**`batch_api_cache`**, `gram`, `gram_double`, `gram_workspace`, `input_weights`, `theta`。
**仅 `resident_a` exact=true；其余 18 项 budget（含 `batch_api_cache`，actual≤planned）**。

**`batch_api_cache`（新，仅 device0 非零；N=`batch_api_max_events=max_g(batch_a_events_gpu)`）**：

- `batch_api_ampcalc_cache_bytes` = `ampcalc_cache_for_gpu(model,N,n_theta,ev_off_size,
  amp_off_size,n_gpus=1,primary=true)`（`ev_off_size/amp_off_size` 取 g0 layout offsets 长度
  ≥2，实际 batch API offsets size=2 → 实际≤计划，保守；offset cache 始终计入）；
- `batch_api_sl_peak_bytes = N*n_polar*full_sl_rows*16`；
- `batch_api_sl_aux_bytes = cas_aux_for_gpu(model,N,n_polar_total,pol_map_size)`；
- `batch_api_sl_scratch_bytes = sl_scratch_peak_for_gpu(model,N,policy.sl_batch_bytes)`；
- `batch_api_a_bytes = N*n_polar*n_amp*amp_elem_bytes(resolved)`；
- `batch_api_workspace_bytes = align256(n_theta*8)+align256(n_amp*kComplexElemBytes)+
  (upcast?align256(N*n_polar*n_amp*kComplexElemBytes):0)`，`upcast=float_amps&&!native_float_so`；
- `batch_api_output_bytes = N*8`；
- `batch_api_cache_bytes = 以上 7 项之和`；device>0 全 0。

**计划/账本**：`GpuMemoryPlan`/`FitExecutionPlan` 新增 `batch_api_max_events` + 8 项
`batch_api_*_bytes`；`validate`/预检 total/`MemoryLedger` 19 行/`fitPlanDict`/`_fit_plan()`/
`main.cu` 全接入；init 后每卡 19 行全记录（`batch_api_cache` 懒建前 0；g>0 恒 0；调用 batch
API 后 g0 实际≤plan）；`MemoryLedger::verify()` 语义不变；`release()` 清理；`_fit_plan()`
新增 `batchApiMaxEvents`、每卡 `batchApi*` 字段。其余 18 项口径与 v2.1 相同（§3 归档），
唯一公式变化：`runtime_cache`/`scan_ampcalc`/`batch_api_ampcalc` 的 offset cache 始终计入。

eff2（CPU build7）plan 示例：`totalBytes=75,059,080`、`nRegions=19`、`batchApiMaxEvents=10000`、
`batch_api_cache=20,882,100`（ampcalc 6,401,392 + slPeak 480,000 + slAux 1,600,172 +
slScratch 11,360,024 + A 960,000 + ws 512 + out 80,000）；free_phsp（n_theta=0，streaming）：
`runtime_cache=1,920,224`、`scan_runtime_cache=15,360,420`、`batch_api_cache=16,400,676`。

## 10. `getAmps` 收口与 offset cache 始终计入

- 根因（turn 12）：`getAmps` 每次新建 5 个瞬态 GPU 缓冲，未入计划/报告且与 SL/cas/ampcalc
  同时存活；cas 报告明确排除它们。
- 方案：持久 block metadata（`ResBlock::d_resonances/d_all_params/d_all_channels`）+
  持久 offset cache（`d_ev_off_cache_/d_amp_off_cache_` + 内容快照；`ensureAmpOffsets`
  上传/复用；`reComputeAmps`/`computeBlockAmplitudes` 共用）；`getAmps` 新签名只收持久
  指针，函数体零 `cudaMalloc/cudaFree/cudaMemcpy`，仅 kernel 发射/同步；旧 Resonance 重载
  删除；`Runtime` 两处（`run_chains_blocks`、batch `evaluate_single`）改走
  `computeBlockAmplitudes` 并校验 `blockCas`；静态测试保障。
- 公式：`ampcalc_cache_for_gpu` 中 offset cache 从 `n_theta>0` 移出，**始终计入**
  `(max(1,ev_off_size)+max(1,amp_off_size))*4`。free_phsp 3 样本 vs 2 样本布局五个字段
  （`runtimeCache`/`scanAmpcalc`/`scanRuntimeCache`/`batchApiAmpcalc`/`batchApiCache`）
  精确 +8B；`n_theta==0` 也上传 offsets 到持久 cache。
- 效果：getFitFractions eff2 allocs 63→55（上界 58）；custom_p17 tail777 ~484→419（上界
  450）；getHessian allocs=(67,67) 仅剩既有持久重分配；`getAmps` 瞬态遗漏消除。

## 11. 独立 AllocLedger 审计（CPU 真实台账）

实现：指针→字节 map；`live_count/live_bytes/peak_live_bytes/alloc_bytes/total_allocs/
total_frees`；CPU 后端 `ctpwa::alloc/dealloc` 真实记账（所有 DevBuffer/MultiGpuStorage/CPU
`cudaMalloc` shim 经此）；CUDA 仅 `CTPWA_ALLOC_LEDGER=1` 构建跟踪（默认不跟踪）；未知/reset
前指针 free 忽略、不产生负值；线程安全；关闭快路径零锁；`analysis._alloc_ledger(enable)`
返回上述字段（`True`=reset+enable；`False`=关闭；`None`=只读）。

审计口径（`tests/test_p2c_allocation_audit.py`，CPU-only、GPU skip）：warm 后 reset，测单次/
连续两次；判据=独立 peak ≤ 计划上界 + 连续两次 live 稳定 + alloc 有界 + release live=0；
**不要求调用期 live==0**（既有 `computeSLAmps`/`invalidateBatchCaches`/`precomputeJacobian`
每次 free+realloc）；torch 张量不计入。

| 场景 | 独立 peak | 计划上界/组成 | 连续两次 live | allocs | 备注 |
|---|---|---|---|---|---|
| init eff2 | **16,999,980** | plan.totalBytes=**75,059,080** | init 后 live=(18,4,390,452B)；release=0 | 25（累计） | 独立真实峰值 ≤ 总预算 |
| getHessian eff2 | **3,440,128** | hessian_transient=**3,445,008** | (6,96B) | (67,67) | 既有 6 Jacobian 持久重分配 |
| getFitFractions eff2 | **15,840,216** | ba+sw+sc=**22,321,620**（960,000+1,520,032+19,841,588） | (11,5,280,160B) | **(55,55)**（上界 58） | 旧实测 63→新 55；ledger scan_ws=1,440,032、batch_a=960,000 |
| getIntensity(20000) eff2 | **14,480,184** | batch_api_cache=**20,882,100**；ledger actual=**18,697,096** | (13,6,320,160B)；release=0 | (36,34)（上界 48） | cap=10000 分两块 |
| custom_p17+truth tail777 | **1,156,496** | ba+sw+sc=**18,137,192**（480,000+80,944+17,576,248） | (7,367,904B) | **(419,419)**（上界 450） | 旧预计 ~484→419；runtime_cache_plan=4,576,052 |

限制：CPU 真实台账；CUDA 默认不跟踪、CUDA ledger build 未跑；torch/非 `ctpwa::alloc`
分配不计；旧→新 alloc 对照中 custom_p17 旧值 ~484 为预计（eff2 旧 63 为实测）；非同时刻
A/B；窗口内 live 稳定+峰值上界+alloc 有界共同捕获遗漏/泄漏。

## 12. 测试与门禁矩阵（v2.2）

| 门禁 | 结果 | 日志/路径 | 备注 |
|---|---|---|---|
| CPU build7 | `_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`；RC=0 | `build/p2c_cpu_build7.log` | v2.2 当前 CPU 构建 |
| CPU 定向（build7） | `test_p2c_execution_plan` 16、`test_p2c_hardening` 17、`test_p2c_allocation_audit` 5、`test_m2_boundaries` 19、`test_device_leak` 9、`test_m2_write_interf` 14、`cpu_numerics` 15/15、runtime 5 文件 135、MC/amp 等 32 passed/9 skipped、free_phsp/write/efficiency/matrix 等通过 | `build/p2c_v22_run1.log`（52 passed/60.31 s 组合）、`build/p2c_ledger/python_test_p2c_allocation_audit.log`（5 passed/11.51 s）、`build/p2c_ledger/python_test_device_leak_after_patch.log`（9 passed/15.86 s）、`build/p2c_v22_numerics.log`（15 passed/26.20 s）、`build/p2c_v22_runtime.log`（135 passed/87.44 s） | 早期 `p2c_v22_reg1.log` 2 例失败：helper 用例因 `precomputeJacobian` realloc 改显式 H 后 9/9；`hess_mult` 数值单测单独重跑 15/15；`m2_write_interf` 2 个失败注入用例改 delta 模式后 14 passed |
| CPU 全量（build7） | **841 passed / 0 failed / 63 skipped / 0 errors**（`CPU_FULL_RC=0`；较 v2.1 830 +11） | `build/p2c_v22_cpu_full.log`（13:29） | 每文件：plan 16、hardening 17、allocation audit 5、m2_boundaries 19、device_leak 9、m2_write_interf 14、cpu_numerics 15、runtime 5 文件 135、`test_numerical` 37；不以 v2.1 的 830 代替 v2.2 |
| C++ 纯 host | **rc=0**：`test_backend` ALL PASSED（`[11] AllocLedger live_bytes/peak_live_bytes`）；`test_fit_execution_plan` all passed（19 regions/`batch_api_*`/2-3 卡/19-region ledger）；`test_fit_workspace_bytes` **142 checks**（`[7] getAmps zero-transient/computeBlockAmplitudes`）；`test_phsp_chunk` 26；`test_model_host_only` 11975/0（34 golden）；state 611 | `build/p2c_v22_cpp_host.log`、`build/p2c_ledger/test_analysis_state.log`、`build/p2c_ledger/run_{1..5}.log` | `build_and_run.sh` rc=0 |
| 独立分配审计 | `test_p2c_allocation_audit.py` 5 passed/11.51 s（数字见 §11） | `build/p2c_ledger/python_test_p2c_allocation_audit.log` | `p2c_audit_run1.log` 为早期上界过紧（custom_p17 240→450 后通过） |
| CUDA build7 | **CUDA_BUILD_RC=0**（24/24）；`_cuda.so` `b1d3f1a-dirty / 2026-12-19T05:20:06Z`，13:30 | `build/p2c_cuda_build7.log` | v2.2 当前 CUDA 构建 |
| GPU v2.2 门禁（最终） | part1：Phase 2C v2.2 **33 passed / 5 skipped**（plan 16 + hardening 17；audit 5 GPU skip）、M2 runtime **135 passed**；part2：M2 state/write **58 passed**、numerics **48 passed / 1 xfailed**；part3：share/matrix/write **45 passed / 3 skipped**、precision **12 passed / 2 skipped**、phsp/interf **22 passed**、MC/amp **28 passed / 4 skipped**；part4：models/constraints **38**、interp/nested **5**、endtoend/other **99 passed / 4 skipped**、M1 model/plan **229**、M1 baseline/state **92 passed / 1 skipped**；**唯一 12 批等效 816 passed / 15 skipped / 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；**实际执行累计 844 passed / 19 skipped / 1 xfailed**（part3/part4 重复 MC/amp 28+4 均过；全部 RC=0） | `build/p2c_v22_gpu_part1.log`–`part4.log` | 全部通过；v2.1 GPU 归档见 §5 |
| GPU golden / fingerprint / 峰值（v2.2） | **golden** 4 配置 CHECK OK（simple/custom/constraints_fix/hess_mult）；**fingerprint** 7/7 一致、0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10）；**实际峰值**（hybrid floatAmps=True，4 配置）全部 actual≤planned、ledger verify 通过：eff2 hessian 4,400,592/4,405,008、output_full 1,660,880/1,660,964、scan_workspace 2,400,032/2,480,032、scan_runtime_cache 17,656,584/19,841,588、`getIntensity(20000)` batch_api_cache **19,177,096/21,362,100**、chunk maxdiff 0.0；free_phsp hessian 344,416/356,672、output_full 1,660,880/1,660,964、scan_runtime_cache 14,455,960/15,360,420、batch_api_cache **15,976,216/16,880,676**、chunk maxdiff 0.0；simple/with_trans 峰值均≤plan、batch_api planned 17,441,420/34,483,356（未调用 actual 0）；全部通过（`golden_rc=0`、`fp_rc=0`、`peak_rc=0`） | `build/p2c_v22_gpu_evidence.log`、`build/p2c_v22_gpu_fp.json` | GPU `batch_api_cache` 仅 device0 非零；hybrid 计划值随 float 档/上转区与 CPU double 略有差异 |
| CPU A/B（v2.2） | parent `b901672` vs head `b1d3f1a-dirty`；**overall PASS（expected differences only）**，45.9 s | `build/p2c_v22_ab.log`、`build/ab_m1_artifacts/` | fresh 捕获/指纹在 ignored `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 旧基线未改 |
| GPU benchmark / GPU A/B | v2.2 未重跑 GPU benchmark、GPU A/B 未单独跑 | — | 旧 `benchmark_baseline_gpu_sm120.json` 保持旧 captured 值；A/B 为 CPU clean-parent（v2.2 CPU A/B PASS） |

## 13. 残余边界与签收状态（v2.2）

1. **状态表述**：turn-12 两项阻断点已实现并附独立审计；**正式签收待维护者/剩余硬件门禁**
   （是否签收由维护者/重审判断）；不写“G2C 已签收”或“Phase 2 全部完成”；G0/G1/G2A/G2B
   与 2A/2B 既有结论不变。
2. **真实多卡（2026-12-20 已由 2×A100-40GB 验证）**：job 1216779/1231296（全量 888/65/1/0、
   parity/results PASS）已覆盖真实 2 卡全量（含 `batch_api_cache` 仅 device0 按设计、
   `batch_api_max_events` 动态派生修复 `e67e767`、多卡 reduce/peer、3 个原 skip 用例）；
   此前 CPU 单卡 + fake 2/3 卡验证保留。
3. **GPU v2.2 已跑（单卡 RTX 5060 8GB）**：CUDA build7 **RC=0**（24/24，13:30，`_cuda.so`
   `b1d3f1a-dirty / 2026-12-19T05:20:06Z`）；**唯一 12 批等效 816 passed / 15 skipped /
   1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；实际执行累计 **844 passed /
   19 skipped / 1 xfailed**（part3/part4 重复 MC/amp 28+4 均过）；golden 4 配置 CHECK OK；
   fingerprint 7/7 一致 0 坏点；hybrid 峰值 4 配置 actual≤planned（eff2 `batch_api_cache`
   19,177,096≤21,362,100；free_phsp 15,976,216≤16,880,676；chunk maxdiff 0.0；ledger
   verify 全过；`batch_api_cache` 仅 device0 非零）。
4. **未跑项**：**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
   全量 888/65/1/0、parity/results PASS，见顶部注与第 2 条）**；`test_memory_monitor`（~40GB）；
   原生 float `.so`；CUDA alloc ledger 构建（默认 CUDA 不跟踪 cudaMalloc，独立审计仅 CPU；
   `test_p2c_allocation_audit.py` GPU skip）；GPU benchmark 未重跑；GPU A/B 未单独跑；A/B
   tracked 基线未同步（v2.2 CPU A/B 已 PASS：`build/p2c_v22_ab.log`，45.9 s）；统一脚本新接入
   的集群端到端复验未跑。
5. **`computeUnifiedHessian`/`reorderVVBlockInterleavedToGrouped` 内部裸 cudaMalloc 保留**
   （chunk 由冻结 policy/参数控制、峰值入 `hessian_transient` 报告）；未全 RAII 化。
6. **`JITCustom` 静态自门控保留**（analysis/fit 由 `policy.jit` 冻结；构造前 `CTPWA_JIT=1`
   fail-fast；JIT 物化缓存未入计划）。
7. **CPU OMP>1 `getFitFractions` ~1e-12 漂移**（既有 `ComputeBF` atomicAdd；`OMP=1` 逐位
   一致；测试容差 CPU 1e-10/1e-12、GPU 1e-6）；非计划/账本问题。
8. **`keep_slamp`/trans/var_equal** 规则不变：keep_slamp env-only；trans 关闭逐 JP 早释放
   但 keep_slamp=false；var_equal-only early 保持旧行为；Initialize 末尾仍释放固定链。
9. **计划上界保守**：`batch_api_max_events=max_g(batch_a_events_gpu)`（含流式 chunk）；
   batch API offsets 实际 size=2 ≤ 计划 g0 layout 长度；`batch_api_cache` 仅 device0；
   `gram`/`gram_double` 实际==计划但语义仍 budget；唯一 exact `resident_a`。
10. **AllocLedger 口径限制**：CPU 真实逐指针；torch/非 `ctpwa::alloc` 不计；调用期不要求
    live==0（既有 free+realloc）；旧→新 alloc 对照部分为预计；CUDA ledger build 未跑。
11. **v2.2 提交/工作树**：源码/测试已提交 **`c807d73`**（24 files，+2921/-377，含新增
    `tests/test_p2c_allocation_audit.py`）；文档改动由 lead 做 docs commit；
    `doc/architecture-m2-phase2c-hardening.md` 已在 v2.1 文档提交 `b1d3f1a` 纳入跟踪（v2.2
    直接 add）；
    `ctpwa/_cuda.so.bak-before-abl` 不提交；v2.1 代码 `6526b85`/文档 `b1d3f1a` 历史保留。
