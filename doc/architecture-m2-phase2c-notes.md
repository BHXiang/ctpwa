# Phase 2C 实施记录：Fit/Resident ExecutionPlan、完整内存账本与 Backend 原语（G2C）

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

> 分支：`refactor/model-runtime-m1`；Phase 2C 初版代码/测试提交 `ae56cd1`（父提交 `06402a7`），
> v2.1 复审加固源码/测试提交 **`6526b85`**、v2.1 文档提交 `b1d3f1a`；
> v2.2 复审阻断修复源码/测试提交 **`c807d73`**（2026-12-19 晚；文档由 lead 做 docs commit）。
> 日期：2026-12-19
> 依据：`ARCHITECTURE_REFACTOR_PLAN.md` §1.3/§3.3.4/§3.3.7/§4/§5 Phase 2C/§7；
> M2 交接：[doc/architecture-m2-notes.md](architecture-m2-notes.md) §1.5/§2.5/§4.4；
> M1 证据：[doc/architecture-m1-notes.md](architecture-m1-notes.md)、
> [doc/architecture-m1-ab.md](architecture-m1-ab.md)、
> [doc/architecture-m1-baseline.md](architecture-m1-baseline.md)。
>
> **当前状态（2026-12-19 晚，v2.2 复审阻断修复后；v2.1 与初版状态保留为历史归档，见下）**：
> - **最新复审（session-69ecb397 turn 12）2 个阻断项已实现并附独立审计**：
>   ① **`batch_ctx` 计划外分配**：fit runtime 取消无条件建 `batch_ctx`，改**懒建**（首次
>   batch API 调用才建；非 fit runtime 仍立即建）；fit batch API 按计划
>   `batch_api_max_events`（=`max_g(batch_a_events_gpu)`；eff2=10000）自动分块
>   （`intensity`/`evaluate`；`lastPlan`/`amp_ptrs` 为最后一块；非 fit 行为不变）；新增
>   `fitBatchApiCachePeakBytesPerGpu()` 实际报告与第 19 个 region **`batch_api_cache`**
>   （仅 device 0 非零；8 项 breakdown：ampcalc + SL peak/aux/scratch + A + workspace +
>   output + cache 合计，另有 `batch_api_max_events`；即共 9 个 `batch_api_*` 字段；详见 §10）。
>   ② **`AmpCasDecay::getAmps` 瞬态 5 分配**：改为复用 `AmpCalc` 持久 block metadata
>   （`ResBlock::d_resonances/d_all_params/d_all_channels`）与持久 offset cache
>   （`d_ev_off_cache_/d_amp_off_cache_`）；新增 `AmpCalc::computeBlockAmplitudes` /
>   `ensureAmpOffsets`，`getAmps` 变为**纯 kernel 发射**（无 `cudaMalloc/cudaFree/cudaMemcpy`；
>   旧 Resonance 重载删除）；Runtime `run_chains_blocks` 与 batch evaluate 统一走
>   `computeBlockAmplitudes`；offset cache 在 `ampcalc_cache_for_gpu` 中**始终计入**
>   （`n_theta==0` 也计入；free_phsp 3→2 样本布局每个上下文精确差 8B）。
> - **独立 AllocLedger 审计（CPU 真实逐指针台账）**：`AllocLedger` 新增 `live_bytes`/
>   `peak_live_bytes`（指针→字节 map；CPU 后端 `ctpwa::alloc/dealloc` 真实记账；CUDA 仅
>   `CTPWA_ALLOC_LEDGER=1` 构建）。`tests/test_p2c_allocation_audit.py` **5 passed**：
>   init eff2 peak=**16,999,980** ≤ plan.totalBytes=**75,059,080**（release live=0）；
>   getHessian peak=**3,440,128** ≤ hessian_transient=**3,445,008**（allocs 67/67，
>   live=(6,96B)）；getFitFractions peak=**15,840,216** ≤ ba+sw+sc=**22,321,620**
>   （allocs **63→55**，上界 58；live=(11,5,280,160B)）；getIntensity(20000) peak=
>   **14,480,184** ≤ batch_api_cache planned=**20,882,100**（ledger actual=**18,697,096**；
>   allocs 36/34；live=(13,6,320,160B)）；custom_p17+phsp_truth+TRUTH_BATCH=777 peak=
>   **1,156,496** ≤ bound=**18,137,192**（allocs **~484→419**，上界 450；live=(7,367,904B)）。
>   审计口径=稳定 live 集+计划上界+alloc 次数（不要求调用期 live==0，既有
>   computeSLAmps/invalidateBatchCaches/precomputeJacobian 会 free+realloc）；详见 §10.5。
> - **19 regions**：v2.1 的 18 项 + `batch_api_cache`（位于 `scan_runtime_cache` 与 `gram`
>   之间）；仅 `resident_a` 仍为 exact；init 后 19 项全记录（`batch_api_cache` 懒建前记录
>   0，device>0 恒 0）；`_fit_plan()` 镜像 `batchApiMaxEvents` 与 8 项 breakdown。
> - **CPU build7 证据（已确认）**：`_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`
>   （`p2c_cpu_build7.log` RC=0）；定向：`test_p2c_execution_plan` 16、`test_p2c_hardening`
>   17、`test_p2c_allocation_audit` 5、`test_m2_boundaries` 19、`test_device_leak` 9、
>   `test_m2_write_interf` 14、`cpu_numerics` 15/15、runtime 5 文件 135、MC/amp 等
>   32 passed/9 skipped、free_phsp/write/efficiency/matrix 等通过；`p2c_v22_run1.log`
>   52 passed/60.31s（组合筛选）。**CPU 全量 v2.2 最终 `build/p2c_v22_cpu_full.log` →
>   841 passed / 0 failed / 63 skipped / 0 errors（`CPU_FULL_RC=0`）**（较 v2.1 830 +11：
>   hardening 17(+6)、allocation_audit 5 新增、m2_write_interf 14 等；每文件：
>   plan 16、hardening 17、allocation_audit 5、m2_boundaries 19、device_leak 9、
>   m2_write_interf 14、cpu_numerics 15）。C++ 纯 host `p2c_v22_cpp_host.log` **rc=0**：
>   `test_backend` ALL PASSED（含 `[11] AllocLedger live_bytes/peak_live_bytes`）、
>   `test_fit_execution_plan` all passed（19 regions/batch_api/2-3 卡）、
>   `test_fit_workspace_bytes` **142 checks**（含 `[7] getAmps zero-transient/
>   computeBlockAmplitudes`）、`test_phsp_chunk` 26、`test_model_host_only` 11975/0（34
>   golden）、`test_analysis_state` 611 checks。
> - **GPU v2.2 门禁（最终）**：**CUDA build7 RC=0**（24/24，13:30；`_cuda.so` `b1d3f1a-dirty /
>   2026-12-19T05:20:06Z`，`build/p2c_cuda_build7.log`）；**唯一 12 批等效 816 passed /
>   15 skipped / 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；实际执行累计
>   **844 passed / 19 skipped / 1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，
>   均通过；所有批次 RC=0）。**GPU golden** 4 配置 CHECK OK；**GPU fingerprint** 7/7 一致、
>   0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10）；**GPU v2.2 实际峰值**
>   （hybrid，floatAmps=True）4 配置全部 actual≤planned（eff2 `batch_api_cache` actual
>   19,177,096 ≤ planned 21,362,100；free_phsp 15,976,216 ≤ 16,880,676；chunk maxdiff 0.0；
>   ledger verify 全过；GPU `batch_api_cache` 仅 device0 非零）；详见 §10.6。
> - **CPU A/B v2.2**：`build/p2c_v22_ab.log` → **overall PASS（expected differences only）**，
>   45.9 s（parent `b901672` vs head `b1d3f1a-dirty`）；fresh 捕获/指纹产物在
>   `build/ab_m1_artifacts/`（ignored）；tracked `tests/baselines/ab_m1/` 旧基线未改。
> - **仍未跑/残余**：**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
>   全量 888/65/1/0、parity/results PASS，见顶部注）**；`test_memory_monitor`（~40GB）、原生
>   float `.so`、CUDA alloc ledger 构建（默认 CUDA 不跟踪；CPU 真实独立审计）、GPU benchmark
>   未重跑、GPU A/B 未单独跑、`computeUnifiedHessian` 裸 cudaMalloc、JITCustom 静态自门控、CPU
>   OMP drift、A/B tracked 旧基线未同步、统一脚本新接入的集群端到端复验；**正式签收待维护者/
>   剩余硬件门禁**。
> - **状态**：复审 2 阻断点已实现并附独立审计（**待重审/签收**）；**正式签收待维护者/剩余硬件门禁**；本文件
>   不代签，不写“G2C 已签收”；Phase 2 整体未宣称完成。当前 v2.2 详情见 **§10**；
>   v2.1 归档见 **§9**（18 regions / `6526b85` / `b1d3f1a`）。
>
> **v2.1 归档状态（2026-12-19 晚，v2.1 复审加固后；历史；18 regions）**：
> - **复审意见（session-69ecb397）已实现并附证据**：G2B helper 内部 RAII；G2C 3.1 写出/Gram/
>   Hessian 全量缓冲与 chunk 全部入计划；3.2 单 scan context + `scan_workspace`/
>   `scan_runtime_cache` 峰值入账；3.3 `ExecutionPolicy` 构造期一次冻结；3.4 多卡 reduce
>   scratch 入计划 + `SKIP_MEM_CHECK` 仅放行已知容量不足；6 类专项测试。region 从初版 15 个
>   扩展为 **18 个**（新增 `hessian_transient`/`output_full`/`gram_workspace`，并补齐
>   `scan_workspace`/`scan_runtime_cache` 实际报告）。
> - **CPU/纯 host/C++ 门禁（v2.1）**：build6（`_cpu.so` `b769b71-dirty /
>   2026-12-19T03:04:09Z`，11:04）与 build5 CPU 全量均为 **830 passed / 0 failed /
>   63 skipped / 0 errors**（build6 最终：`build/p2c_cpu_full_final.log`，`CPU_FULL_RC=0`；
>   build5：`build/p2c_cpu_full_after_hardening.log`；含 16 `test_p2c_execution_plan` +
>   11 `test_p2c_hardening` + 19 `test_m2_boundaries` + 9 `test_device_leak` +
>   14 `test_m2_write_interf` 等）；build6（11:02 `+P²*8` 与 `AnalysisWrite` 设备切换小修后
>   重建）定向 **27 passed / 60.93 s**（`build/p2c_final_run3.log`）；C++ `build/p2c_cpp_host_final.log` **rc=0**
>   （`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 109 checks、
>   `test_phsp_chunk` 26 checks、`test_model_host_only` 11975/0 含 34 golden configs、
>   `test_backend` ALL PASSED）；CPU A/B **PASS**（`build/p2c_ab_final.log`）。
> - **GPU 门禁（v2.1，单卡 RTX 5060 8GB；CUDA build6 RC=0，`_cuda.so` `b769b71-dirty /
>   2026-12-19T03:04:53Z`，11:15 重建）**：12 批合计 **810 passed / 10 skipped / 1 xfailed**
>   （初版 Phase 2C 为 794/10/1）。批次 1–8 见 `build/p2c_gpu_full_final.log`（数值核心
>   48 passed+1 xfailed、精度档 12 passed+2 skipped、份额/矩阵/写出 45 passed+3 skipped、
>   模型/约束 38 passed、插值/嵌套 5 passed、phsp/干涉 22 passed、端到端/其它 99 passed+4
>   skipped、M1 模型/计划 229 passed）；**`run_tests_gpu.sh` 单次 30 分钟上限在 Phase 2C 批
>   开始后 SIGTERM**，剩余 4 批单独重跑：Phase 2C `build/p2c_gpu_phase2c.log` **27 passed /
>   172.24 s**（plan 16 + hardening 11）、M1 基线/状态 92 passed+1 skipped、M2 运行期
>   135 passed、M2 状态/写结果 58 passed（`build/p2c_gpu_remaining_final.log`）。
>   **GPU golden**：4 配置 CHECK OK（simple/custom/constraints_fix/hess_mult；
>   `build/p2c_gpu_golden_final.log`）；**GPU fingerprint**：7/7 一致、0 坏点（nll
>   ≤4.547e-13、grad ≤2.728e-12、hess ≤2.037e-10；`build/p2c_gpu_fingerprint_cmp_final.log`、
>   `build/p2c_gpu_fp_final.json`）；**GPU hybrid 实际峰值**（floatAmps=True，4 配置
>   actual≤planned，`build/p2c_gpu_peak_evidence2.log`/`p2c_gpu_peak_evidence.log`，见 §9.4.5）。
>   **本轮未重跑 GPU benchmark**（原 `tests/baselines/benchmark_baseline_gpu_sm120.json` 保持
>   旧 captured 值，不写成已更新）；**GPU A/B 未单独跑**（A/B 为 CPU clean-parent）；
>   **真实多卡/集群已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；见顶部注）**；
>   `test_memory_monitor`、原生 float `.so`、CUDA alloc ledger、GPU benchmark/GPU A-B 仍未跑。
> - **正式签收**：复审意见已实现并附证据，**正式签收待维护者/剩余硬件门禁**；本文件不代签，
>   不写“G2C 已签收”。M2 既有 G2A/G2B 结论不变（G2B helper 复核项已补）；Phase 2 整体仍
>   不宣称全部完成。
> - 详细关闭矩阵/18-region 表/ExecutionPolicy/实际 vs 计划证据/残余边界见 **§9** 与
>   [doc/architecture-m2-phase2c-hardening.md](architecture-m2-phase2c-hardening.md)
>   （v2.1 历史归档）；当前 v2.2 见 §10 与 hardening 附录 v2.2 节。
>
> **初版状态（`ae56cd1`，2026-12-19 早些时候；15 regions、`scan_*` 未记录等已由 v2.1 取代）**：
> - **实现：已完成**（P2C.1–P2C.5 代码/测试已落盘；见 §2、§7）。
> - **CPU / 纯 host 门禁：通过**（CPU 最终全量 **813 passed / 0 failed / 63 skipped /
>   0 errors** + 既有 1 xfailed（`test_nll_finite_with_deep_trans`，不计入 passed）；
>   `build/p2c_cpu_full6.log`；`test_p2c_execution_plan.py` CPU row 15 passed；纯 host 11975
>   checks；state 611 checks；计划层测试 all passed；fit workspace 90 checks；golden 34；
>   CPU slow 1 passed；`build_and_run.sh` 全量 rc=0；详见 §3.1–§3.3）。
> - **单卡 GPU 门禁：通过**（RTX 5060 8GB；CUDA `_cuda.so` `06402a7-dirty / 2026-12-18T18:13:47Z`；
>   12 批合计 **794 passed / 10 skipped / 1 xfailed**（约 45.8 min）；GPU golden 4 配置、
>   GPU fingerprint 7 配置一致、GPU benchmark 已重跑写回；详见 §3.4）。
> - **M1-M2 A/B（CPU）：PASS**（parent `b901672` vs head 2C；fingerprint 7/7、静态 17 配置
>   expected=57/unexpected=0、ROOT 4/4 逐位一致；详见 §3.4.4）。
> - **真实多卡/集群（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
>   `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0；总 954）**、`multigpu_parity`/
>   `multigpu_results` PASS；见顶部注。
> - **大样本性能基线（G0）**：未跑（本次多卡轮仅全量 pytest + parity/results，未做 G0 大样本
>   benchmark/GPU A-B）。
> - **正式签收：待维护者确认**（本文件不代签，不写成“G2C 已签收”）。
> - **G0/G1/G2A/G2B 签收边界不变**：G0 仍缺大样本性能基线（真实多卡 GPU 门禁已由 2×A100-40GB
>   验证归档，2026-12-20）；G1 阻断项
>   已关闭但正式签收由维护者确认；G2A/G2B 状态见 M2 notes §3.6/§4.4；**Phase 2 不应说成
>   全部完成**。M1/M2 历史文档中“Phase 2C 未完成”是当时时点表述，现已由本文件与
>   `ARCHITECTURE_REFACTOR_PLAN.md` 顶部更新取代，历史证据不改写。

## 1. 交付摘要

### 1.1 目标与范围（已完成实现）

Phase 2C 在 Phase 2A 最小 `RuntimeSpec`/`BatchExecutionPlan` 之上：

1. 扩展 `RuntimeSpec` 为 v2（`Batch` / `FitResident` / `ToyMC`、`streaming`、可选
   `RuntimeEventLayout`；去掉 `batch_mode` 字段并保留 `batchMode` 兼容属性）；
2. 扩展计划层为 Fit/Resident 完整计划：`FitExecutionPlan` / `GpuMemoryPlan` /
   `RegionBudget`（初版 15 个 region；v2.1 复审加固扩展为 18 个，见 §9.3）、分块策略、
   放置与 `buildFitExecutionPlan`；
3. 新增 `MemoryLedger`（exact/budget 对账）与 `ExecutionPlanApply`（app 层唯一计划消费者）；
4. `analysis` 全链路迁移到计划：`Initialize` 重排为
   `EventData → RuntimeEventLayout → buildFitExecutionPlan → checkCapacity(plan) →
   makeFitRuntime(plan) → 按计划分配 A/Gram → 物化 → adoptCaches`；写出/批扫描 chunk 从
   计划读取；`_fit_plan()`/`_memory_ledger()` 内部诊断；
5. 删除 Phase 2B 临时 `FitAllocationAdapter` 与第二套全局布局 `MemoryLayout` 及旧测试；
6. 修复 B3：`free_memory_known` + 统一 `query_device_memory`，设备查询失败/未知显式失败，
   不再回退 `total_memory`；
7. Backend 增加 `query_device_memory`、`peer_copy`、`peer_reduce_sum`（`PeerElemType`）原语；
   迁移 `MultiGpuStorage`、`AmpGen`、fit/output 查询/peer 调用点；
8. 为完整账本提供实际内存报告 API：`AmpCasDecay`、`AmpCalc`、`NLLPersistentWorkspace`、
   `FitWorkspace`、`HessianWorkspace`、`OutputWorkspace` 与 fit runtime 逐卡报告；
9. Phase 2C 仍坚持 host 存储 + 分块送 GPU，**不承诺 CPU/GPU 同时执行**。

### 1.2 新增/删除/修改文件（概览；完整 `git status` 见 §7）

| 文件 | 变化 |
|---|---|
| `include/runtime/ExecutionPlan.h` / `src/runtime/ExecutionPlan.cu` | 扩展 `RuntimeSpec` v2、`RuntimeMode`、`RuntimeEventLayout`、`WorkspaceLayout` 保留、`RegionBudget`/`GpuMemoryPlan`/`FitExecutionPlan`、`buildFitExecutionPlan`、`splitEventsAcrossGpus`、`makeRuntimeEventLayout`；公式/分块/放置唯一来源 |
| `include/runtime/MemoryLedger.h`（新） | 纯 host 内存账本：`MemoryLedgerRow`、`record`、`verify`、`to_rows`、`plannedTotal`/`actualTotal` |
| `include/app/ExecutionPlanApply.h`（新） | 计划消费者（`allocateResidentAmplitudes`/`allocateGram`/`allocateBatchAmplitudes`）、ledger 记录 helper、`_fit_plan`/`_memory_ledger` 字典转换；header-only |
| `include/runtime/Runtime.h` / `src/runtime/Runtime.cu` | `makeFitRuntime(const FitExecutionPlan&)`、plan 快照与 `hasFitPlan()/fitPlan()`、fit 逐卡报告；`resolve_fit_runtime_spec` 合并进 `ExecutionPlan.cu`；fit 上下文实际峰值跟踪 |
| `include/runtime/AmpProgram.h` / `src/runtime/AmpProgram.cu` | `AmpProgramChain::n_sigma`（供 SL 峰值/runtime cache 预算） |
| `include/app/Analysis.h` | 去除 `FitAllocationAdapter`/`MemoryLayout` include；新增 `fit_plan_`、`memory_ledger_`、`batch_a_peak_bytes_`、`fitPlan()/memoryLedger()`、`refreshMemoryLedger()`；`phspGramBatchEvents()` 改读计划，不再查空闲显存 |
| `src/app/Initialize.cu` | 计划驱动初始化顺序；预检用 `checkCapacity(plan)`；按计划分配 A/Gram；`memory_ledger_.reset/record/verify`；分块来自计划 |
| `src/app/AnalysisMethods.cu` | `refreshMemoryLedger()`（记录 13 个可测 region + verify）；`evaluateBatchStorage` 用计划 batch A；`ctx.batch_size` 来自计划；`getNLL/getHessian/reCalcAmp/computeMatrixErrors` 后刷新账本；`release()` 清空 plan/ledger/批峰值 |
| `src/app/AnalysisWrite.cu` / `src/app/ResultBuilder.cu` / `include/app/ResultBuilder.h` | 写出/流式 chunk 来自 `FitExecutionPlan`（`ResultBuilderOps.write_result_batch_events`/`phsp_stream_batch_events`）；写出后刷新账本；不再调 `writeResultWindowEvents`/本地 `PHSP_BATCH` |
| `include/fit/BatchIntegrals.h` / `src/fit/BatchIntegrals.cu` | `BatchIntegralCtx::batch_size` 由 analysis 从计划传入；本层不再读 `CTPWA_TRUTH_BATCH`/查空闲显存 |
| `src/app/main.cu` | 绑定：`RuntimeSpec` 新构造参数 `mode/streaming` 与只读 `mode/streaming/hasEventLayout/batchMode`；`AmplitudeRuntime.hasFitPlan/fitPlan/fit*BytesPerGpu`；`DeviceManager.deviceFreeMemoryKnown`；`analysis._fit_plan()/_memory_ledger()`（内部/不稳定） |
| `include/device/Backend.h` / `src/device/Backend.cpp` | 新增 `query_device_memory`、`peer_copy`、`peer_reduce_sum`、`PeerElemType`；CUDA/CPU 双实现 |
| `include/device/BackendHelpers.h` | `ctpwaCheckedMalloc` 的失败诊断改用 `query_device_memory`（查询失败明确标注“空闲未知”，不回退总显存） |
| `include/device/DeviceManager.cuh` / `src/device/DeviceManager.cu` | `DeviceInfo::free_memory_known`；去除 `MemoryLayout` 依赖；`checkCapacity(FitExecutionPlan)`；纯 host `evaluate_plan_capacity(plan, devices)`；旧标量入口改为共用 `evaluate_demands` 且不再回退 total |
| `include/device/MultiGpuStorage.h` | `broadcast_from_pointer`/`reduce_scaled_to`/`multi_gpu_add_peer` 改用 `peer_copy`；reduce 保持“持久 `reduce_scratch_` + 本地 add”不逐次 malloc；`scratchDevice()` |
| `include/amplitude/AmpGen.cuh` / `src/amplitude/AmpGen.cu` | `AmpCasDecay`：`DeviceBytesBreakdown`、`deviceBytesBreakdownPerGpu/currentDeviceBytesPerGpu/slTablePeakBytesPerGpu/slTableAuxPeakBytesPerGpu/devicePeakBytesPerGpu/slScratchPeakBytesPerGpu`；`AmpCalc`：`CacheBytesBreakdown`、`persistentCacheBreakdownPerGpu/persistentCacheBytesPerGpu/persistentCachePeakBytesPerGpu`；峰值跟踪；显存查询改后端原语 |
| `include/fit/FitWorkspace.h`、`include/fit/HessianWorkspace.h`、`include/output/OutputWorkspace.h`、`src/output/OutputWorkspace.cu` | `FitWorkspace::bytes()`；`NLLDeviceScratch::bytes()`、`NLLPersistentWorkspace::totalBytes()/totalBytesPerGpu()`；`HessianWorkspace::breakdown()/peakBytes()`；`OutputWorkspace::breakdown()/peakBytes()`；`cudaMemGetInfo` 迁移为 `query_device_memory` |
| `src/fit/{FullHessian,ComputeHessian,ComputeResults,PhspGram}.cu` | 设备查询统一迁移为 `query_device_memory`（语义/降级策略见 §2.6） |
| 删除 | `include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h`、`tests/cpu_backend/test_memory_layout.cpp`、`tests/cpu_backend/test_precheck_plan.cpp`、`tests/test_m2_precheck_plan.py` |
| 新增测试 | `tests/test_p2c_execution_plan.py`、`tests/cpu_backend/test_fit_execution_plan.cpp`、`tests/cpu_backend/test_fit_workspace_bytes.cpp` |
| 更新测试/脚本 | `tests/test_runtime_{evaluator,boundaries}.py`、`tests/test_m2_boundaries.py`、`tests/test_plot_obs.py`、`tests/cpu_backend/{test_backend.cpp,build_and_run.sh}`、`scripts/run_tests_gpu.sh`（lead 增 Phase 2C 批） |

### 1.3 明确未纳入 / 已知边界（不夸大）

- **真实多卡 GPU/集群（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
  `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0）**、`multigpu_parity`/
  `multigpu_results` PASS；此前仅纯 host fake 2/3 卡放置/拆分测试，已补真实多卡全量 + parity/
  results。**大样本性能基线（G0）未跑**（本次未做 G0 大样本 benchmark/GPU A-B）。
- **（初版时点；v2.1 已改，见 §9）`scan_workspace` / `scan_runtime_cache` 未记录实际值**：
  初版时这两块是 `BatchIntegrals`/`MatrixErrors` 内部瞬态 `cudaMalloc` 缓冲，没有实际字节
  报告接口；`MemoryLedger` 保留为未记录 budget。v2.1 已增加单 scan context 与峰值报告，
  18 个 region 均在 init 后记录（未用路径记 0，见 §9.2/§9.3）。
- **`getIntensity`/`generateMC` 的独立 batch 上下文不计入 fit ledger**：它们走 fit runtime
  内部的 1-GPU batch 上下文，不属于 `FitExecutionPlan` 管理的 fit/resident 分配；也不承诺
  多 GPU 分摊（沿用 M2 已知限制，见 M2 notes §2.5 item 2）。
- **AmpCalc JIT 未入账**：默认 JIT 关闭；`buildFitExecutionPlan` 在 `CTPWA_JIT=1` 时显式抛错
  （需先扩展预算公式）；因此**不能声称 JIT 已纳入账本**。v2.1 进一步把 JIT/缓存/分块开关
  冻结进 `ExecutionPolicy`，构造后修改 env 不再绕过（残余见 §9.6）。
- **原生 float `.so` 未构建/未验证**（仍属未跑项）；CUDA double `.so` 的 hybrid/float/double
  精度档与 cuda-only 测试已由单卡 GPU 门禁覆盖（§3.4）。
- **`intensity()` 仍无条件 `reComputeAmps` 生成 dF**（功能正确、非 G2C 阻断；性能债仍在）。
- **GPU 分配 ledger**：默认 CUDA 构建未开 `CTPWA_ALLOC_LEDGER`；M2 的 ledger 范围说明仍适用，
  不得表述为“GPU ledger 已验证”。
- **GPU 覆盖边界**：单卡 GPU 门禁按 `scripts/run_tests_gpu.sh` 批次运行；`test_memory_monitor`
  （需 ~40 GB 卡）、`test_cpu_*`（CPU-only）以及 GPU 脚本外个别文件未在 GPU 跑（CPU 门禁已
  覆盖）——**不要宣称 GPU 全仓无遗漏**。

## 2. 实现细节

### 2.1 RuntimeSpec v2 与场景解析（P2C.1）

`RuntimeSpec`（`include/runtime/ExecutionPlan.h`）字段：

- `backend`（AUTO/CPU/CUDA）、`precision`（AUTO/FLOAT/DOUBLE/HYBRID）、`device`、`n_gpus`、
  `batch_size`（0=按调用 batch；>0 固定上限，不内部拆批）；
- **`mode`**：`RuntimeMode::{Batch, FitResident, ToyMC}`（Python 字符串 `batch` /
  `fit_resident` / `toymc`；解析别名见 `runtimeModeFromString`：`batch_mode`、`fit-resident`/
  `fitresident`/`fit`/`resident`、`toy_mc`/`toy-mc`/`toy`）；
- **`streaming`**：phsp 流式模式（`free_phsp_amplitudes`），仅 `FitResident` 计划语义使用；
- **`event_layout`**：`std::optional<RuntimeEventLayout>`（仅 C++ 内部设置；Python 只读
  `hasEventLayout`；Batch/ToyMC runtime 不接受业务 layout）；
- 移除 `batch_mode` 字段；Python `batchMode` 保留为兼容属性，语义为
  `mode != FitResident`；`RuntimeSpec()` 默认仍为 Batch 单卡。

`resolveRuntimeSpec`（`ExecutionPlan.cu` 唯一解析点；原 `Runtime.cu::resolve_fit_runtime_spec`
已合并删除）：

| 维度 | 规则 |
|---|---|
| backend | `auto` → 当前编译后端；请求与编译后端不符显式抛 `runtime_error` |
| 设备 | Batch/ToyMC：仅 `device=0, n_gpus=1`；FitResident：`n_gpus>=1` 且 `device∈[0,n_gpus)`；越界/多卡请求按模式显式失败 |
| 精度（CPU 构建） | `auto/float/double/hybrid` 均归一到 `double`（`float_amps=false,d_f_float=false`） |
| 精度（CUDA double `.so`） | `double`→全 double；`hybrid/auto`→hybrid（A float2）；`float`→**仅 FitResident 允许全 float 档**（A/dF float2），Batch/ToyMC 显式拒绝 |
| 精度（CUDA float `.so`） | `float/hybrid/auto`→原生 float；`double`→显式报错（未验证构建，见 §6） |
| 非法枚举/负值 | 显式抛 `runtime_error`/`invalid_argument`，不静默 fallback |

`buildBatchExecutionPlan` 仍是 Batch/ToyMC 的唯一批次计划来源（拒绝 `FitResident`）：
`events_per_gpu`、`events_offsets={0,N}`、`amp_offsets={0,N*nPolar*nAmp}`、
A 表/强度输出独立预算、`WorkspaceLayout{theta_off,v_ext_off,upcast_off,total}`（三区 256B
对齐）与 `workspace_layouts_per_gpu`。**Phase 2C 是在该计划上扩展 Fit/Resident 计划，而不是
另起一套全局布局**；Batch/ToyMC 与 FitResident 计划可分别构建（`buildFitExecutionPlan`
只接受 `FitResident`，`buildBatchExecutionPlan` 只接受 Batch/ToyMC）。

### 2.2 Fit/Resident 计划：`FitExecutionPlan` / `GpuMemoryPlan` / `RegionBudget`（P2C.2；初版 15 regions，v2.1 见 §9.3）

`buildFitExecutionPlan(spec, program, layout)`（`ExecutionPlan.cu`）是 Fit/Resident 全部尺寸、
分块、放置与 region 预算的**唯一计算点**；`Runtime`、`DeviceManager`、`analysis`、
`ExecutionPlanApply` 只消费，不再另算公式。

**输入与 fail-fast**：

- 要求 `spec.mode == FitResident`；`spec.event_layout` 若提供必须与显式 `layout` 完全一致；
  `layout.n_gpus == resolved.n_gpus`；layout 形状/偏移/流式规则由 `validate_layout` 校验；
- **0-resident fail-fast**：任一 GPU 分片 `n_resident==0` 显式抛错（runtime 不支持空 GPU 分片，
  且 0 长度 DevBuffer 的 1 元素占位会低估按事件公式的预算；要求减少 `n_gpus` 或移动事件）；
- **`CTPWA_JIT=1` fail-fast**：JIT 物化缓存未纳入公式时显式抛错（`CTPWA_NO_JIT=1` 可显式
  关闭；默认 JIT 关闭）；
- 构建后调用 `FitExecutionPlan::validate()` 自洽校验（resolved 与 `resolveRuntimeSpec` 一致、
  placement、region 与字段一致、region 求和、`n_resident>0` 等）；任何不一致抛
  `runtime_error`。

**15 个 region（`GpuMemoryPlan::regions`，顺序固定；除 `resident_a` 外均为 budget 上界）**：

| # | region | 口径（`ExecutionPlan.cu` 文件头有逐项公式） | exact? |
|---|---|---|---|
| 1 | `resident_a` | `amp_offsets[g].back() * amp_elem_bytes`（amp_elem_bytes：float2=8B，double/CPU=16B） | **是（唯一 exact）** |
| 2 | `sl_table_peak` | `n_resident * n_polar * sl_peak_rows * 16B`；`sl_peak_rows` 由 chain×JP 的 `nSL*nSigma` 与 early-release/keep 规则决定（`early=false` 或 `CTPWA_KEEP_SLAMP=1` 为全表） | 否 |
| 3 | `sl_table_aux` | cas 辅助缓冲上界（σ 动量数组、decayNodes/slComb/polMap 等；cas 释放后仅保留 σ=0，预算取全量上界） | 否 |
| 4 | `sl_scratch_peak` | `computeSLAmps` 瞬时 `d_amp_buffer`/`d_dimj*` 峰值上界（受 `CTPWA_SL_BATCH_MB` 单批上限影响） | 否 |
| 5 | `runtime_cache` | AmpCalc 持久缓存上界：dF/prop6/kin/static、d_T、block metadata（模型 AST aux 保守上界按类型给足）、mapping、offset cache、params/grad per GPU、AD desc；开关与 `AmpCalc::reComputeAmps` 一致（`CTPWA_NO_PROP6/NO_KIN/NO_STATIC`） | 否 |
| 6 | `nll_workspace` | `NLLPersistentWorkspace` 持久+scratch 上界（含 primary 专属缓冲；实际报告 ≤ 计划） | 否 |
| 7 | `hessian_workspace` | `HessianWorkspace` 上界（P=n_theta/nAmp 公式；仅 primary） | 否 |
| 8 | `output_workspace` | 写出分块上界（`chunk = min(max(write_result_batch_events, phsp_stream_batch_events), n_phsp)`；amp upcast+total+partial+interf 最坏 pair 数；仅按 `n_phsp` 计） | 否 |
| 9 | `batch_a` | 每卡内部批扫描/流式写出 A 表上限：`max(ceil(batch_scan_events/n_gpus), min(phsp_stream_batch_events, n_phsp[g])) * n_polar * n_amp * elem` | 否 |
| 10 | `scan_workspace` | `BatchIntegrals`/`MatrixErrors` 瞬态 `ws_*` 上界（与 `batch_scan_events` 对齐） | 否 |
| 11 | `scan_runtime_cache` | 懒建 batch-scan 上下文（AmpCalc+cas）上界（保守；`batch_a_events_gpu>0` 时非零） | 否 |
| 12 | `gram` | `n_amp^2 * 16B`，仅 `gram_device`（= primary） | 否 |
| 13 | `gram_double` | 流式模式 `n_amp^2 * 16B`，仅 `gram_device`；非流式为 0 | 否 |
| 14 | `input_weights` | `Σ_all_samples events[g][*] * 8B`（保守全样本上界；无权重样本实际为 nullptr，实际更小） | 否 |
| 15 | `theta` | `n_theta * 8B`，仅 `primary_device` | 否 |

**放置规则**：`primary_device = spec.device`；`gram_device = primary_device`；
`theta`/`hessian_workspace` 仅 primary；`gram`/`gram_double` 仅 gram_device；其余按 GPU 计算；
`n_particles` 为 cas 索引空间粒子数（节点粒子 ∪ 末态）；`n_sl_peak` 为静态 SL 保留峰值行数。

**分块策略（全部在计划构建期决定，不查空闲显存；env 覆盖保留）**：

| 字段 | 公式/来源 |
|---|---|
| `write_result_batch_events` | `CTPWA_WR_BATCH > 0` 优先；否则 `100000` 与 `200MB / per_ev` 取小（`per_ev = nPolar*nAmp*8 + nPartials*8 + 8`），下限 2000；env 存在但非法值时按旧行为取 100000 |
| `phsp_gram_batch_events` | `min(150000, 512MB / (nPolar*nAmp*16))`，下限 1（不再取 `free/8`） |
| `phsp_stream_batch_events` | `min(100000, 200MB / (nPolar*nAmp*8))`，下限 2000 |
| `batch_scan_events` | `CTPWA_TRUTH_BATCH > 0` 优先；否则 `min(100000, max(1, max(已知样本总事件数)))`（phsp/data/bkg 各自总事件数取最大） |

`batch_scan_events` 的 Phase 2C 细化理由：旧 `BatchIntegrals` 固定按 100000 建默认批，小样本
会让 `scan_workspace`/`scan_runtime_cache`/`batch_a` 虚高，预检不能反映真实规模；按已知样本
规模封顶后，小样本预算更贴近实际。外部 `phsp_truth` 文件更大时，`BatchIntegrals` 仍按该
chunk 分批，每批 A/workspace 不超过本计划预算（budget 按 `batch_scan_events` 计）。

**迁移 helper**（原 `FitAllocationAdapter` 中迁入计划层）：

- `splitEventsAcrossGpus(init_events, n_gpus)`：按旧 `initializeMultiGPUs` 均分规则（前
  remainder 张各多 1）拆每类样本事件数；返回 `[gpu][sample]`；
- `makeRuntimeEventLayout(events, n_polar, n_amplitudes, streaming)`：由每卡
  `{nPhsp,nData,nBkg,...}` 生成 `events_offsets`/`amp_offsets`（流式时 phsp 段 A 偏移为 0，
  仅 data+bkg 驻留）；
- `RuntimeEventLayout` 为纯 host 计划输入（`events/events_offsets/amp_offsets/n_gpus`），
  刻意不使用独立 `EventLayout` 类型 token（runtime 边界测试守护）。

### 2.3 MemoryLedger 对账协议（P2C.2/P2C.4，INV-05；v2.1 18 项全记录见 §9.3）

`include/runtime/MemoryLedger.h`（纯 host、可默认构造/拷贝/赋值，无 torch/CUDA/设备调用）：

- `reset(plan)`：按 `(device, region)` 展开全部 15 个 region 行；重复 region 报错；
- `record(region, device, actual)`：未在计划声明的 `(region, device)` 显式抛错（防拼写导致
  静默漏项）；重复 record 以最后一次为准；
- `verify()`：
  - **exact 区域必须已记录且 `actual == planned`**；未记录或不等抛 `runtime_error`；
  - **budget 区域**若已记录则要求 `actual <= planned`；未记录的 budget 跳过（尚不可观测/
    未执行该路径）；
  - 不满足时报 region/device/planned/actual；
- 输出 `to_rows()`、`plannedTotal()`、`actualTotal()`、`hasActual()`、`allRecorded()`。

实际接入（`analysis`）：

- exact：**仅 `resident_a`** —— 分配后立即用实际 `d_all_amplitudes[g].bytes()` 记录并校验
  `== resident_a_bytes`；`initialize` 末尾与每次刷新都会 `verify()`；
- `gram`/`gram_double`：按计划分配并记录（分配字节等于计划；在 ledger 语义中为 budget 区域，
  测试同时核对 actual==计划值）；
- 其余可测 budget：`sl_table_peak`、`sl_table_aux`、`sl_scratch_peak`、`runtime_cache`、
  `nll_workspace`、`hessian_workspace`、`output_workspace`、`batch_a`、`input_weights`、`theta`；
  数值来自 runtime 报告、`NLLPersistentWorkspace::totalBytesPerGpu`、
  `HessianWorkspace::totalBytes`、`OutputWorkspace::bytes`、EventData 实际权重指针等；
- **未记录 budget**：`scan_workspace`、`scan_runtime_cache`（无实际报告接口，见 §2.8）；
- 刷新时机：`initialize` 末尾、`getNLL`、`getHessian`、`reCalcAmp`、`computeMatrixErrors`、
  `writeResult`、`writeInterfResult` 之后；`release()` 清空 plan/ledger/批峰值；
- 诊断读取即对账：`_memory_ledger()` 绑定在返回前调用 `verify()`，不满足直接抛
  `RuntimeError`，不返回“看似正常”的账本。

**说明（诚实口径）**：`gram` 是 budget 区域（`exact=false`），并非 MemoryLedger 的 exact
区域；当前实现在分配/记录时等于计划值，测试逐值核对。`resident_a` 是唯一 exact 区域。

### 2.4 `ExecutionPlanApply` 与 analysis 迁移（P2C.2/P2C.4）

`include/app/ExecutionPlanApply.h`（header-only，不新增 TU）：

- `allocateResidentAmplitudes(AmplitudeCache&, const EventData&, const FitExecutionPlan&)`：
  - 严格取 `plan.per_gpu[g].resident_a_bytes`；先校验 EventData 的 nGpus/几何
    （n_amplitudes/n_polar/float_amps/phsp_freed）与 `amp_offsets` 推导字节一致，不一致
    立即抛错；按需分配/保留空槽；分配后校验实际字节；
- `allocateGram(GramCache&, const FitExecutionPlan&)`：`gram` 在 `gram_device` 分配
  `gram_bytes`；流式时再分配 `gram_double_bytes`；校验流式/非流式与 `gram_double` 一致性；
- `allocateBatchAmplitudes(plan, local_amp_offsets, float_amps)`：字节 = offsets.back()*
  elem_bytes，必须 ≤ `plan.per_gpu[g].batch_a_bytes`；返回 `MultiGpuStorage`（调用方释放）；
- ledger 辅助：`residentAmpBytes`、`ledgerHasRegion`、`ledgerRecordIfPresent`、
  `ledgerRecordPerGpu`；
- 内部诊断：`fitPlanDict`/`memoryLedgerDict`（供 `main.cu` 的 `_fit_plan()`/
  `_memory_ledger()`；**内部/不稳定**，不进入稳定公共窄接口）。

**`Initialize.cu` 新顺序**（静态测试 `test_initialize_orders_events_plan_precheck_runtime_alloc`
锁定）：

1. 读配置/数据、精度解析、事件分卡 `splitEventsAcrossGpus`；
2. 构造不可变 `EventData`（`EventDataBuilder`）；确定 `phsp_streamed`（在 EventData 之前）；
3. 由 `EventData` 构造 `RuntimeEventLayout`；
4. `RuntimeBuilder(decay_info_, plan)` → `program()`；
   `buildFitExecutionPlan(fit_spec, prog, layout)` → `fit_plan_` + `memory_ledger_.reset`；
5. `device_mgr_.checkCapacity(fit_plan_)`（B3；失败消息用 plan per-GPU total / n_resident；
   `CTPWA_SKIP_MEM_CHECK` 行为保留）；
6. `builder.makeFitRuntime(fit_plan_)`，校验 runtime 拓扑/plan 快照/resolved 精度/nTheta；
7. `ExecutionPlanApply::allocateResidentAmplitudes` → `evaluateResidentAmplitudes` →
   `refreshMemoryLedger()`；
8. `ExecutionPlanApply::allocateGram` → 构建 Gram（常驻或流式，chunk 来自计划）→
   `state_.adoptCaches`（A/Gram/theta/ops）；
9. 末尾 `refreshMemoryLedger(); memory_ledger_.verify();`。

**chunk 来源统一**：

- `AnalysisWrite.cu`：`rb_ops.write_result_batch_events = fit_plan_.write_result_batch_events`、
  `rb_ops.phsp_stream_batch_events = fit_plan_.phsp_stream_batch_events`；流式分支使用
  `fit_plan_.phsp_stream_batch_events`；写出后 `refreshMemoryLedger()`；
- `ResultBuilder.cu`：常驻窗口取 `ops.write_result_batch_events`；流式窗口取
  `ops.phsp_stream_batch_events`（未注入显式报错，不静默回退第二套公式）；
- `Analysis.h::phspGramBatchEvents()`：返回 `fit_plan_.phsp_gram_batch_events`；plan 未建/
  已释放时回退 150000（不再查空闲显存）；
- `BatchIntegrals`：chunk 取 `ctx.batch_size`（analysis 从 `fit_plan_.batch_scan_events`
  传入；非 analysis 调用方 0 → 100000）；本层不再读 `CTPWA_TRUTH_BATCH`、不查空闲显存；
- `evaluateBatchStorage`：batch A 由 `ExecutionPlanApply::allocateBatchAmplitudes` 按计划
  分配并记录 `batch_a` 峰值；批 GPUs 不得超过 plan.n_gpus。

**删除**：`include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h` 及所有
include/调用；`tests/cpu_backend/{test_precheck_plan.cpp,test_memory_layout.cpp}` 与
`tests/test_m2_precheck_plan.py` 删除（由 `test_p2c_execution_plan.py` /
`test_fit_execution_plan.cpp` 覆盖）；`build_and_run.sh` 移除旧 target、新增
`test_fit_execution_plan` / `test_fit_workspace_bytes`；`scripts/run_tests_gpu.sh` 的 GPU
批次更新（去掉 `test_m2_precheck_plan.py`、新增 Phase 2C 批）。

### 2.5 B3 修复与设备查询原语（P2C.2/P2C.4）

- **`Backend.h/.cpp`**：新增
  `bool query_device_memory(int device, std::size_t* free_bytes, std::size_t* total_bytes)`；
  - CUDA：临时切到目标设备 `cudaMemGetInfo` 后恢复当前设备；失败返回 false、不修改输出；
  - CPU：仅 device 0，`free=avail RAM`、`total=total RAM`；`sysconf` 不可用返回 false；
  - `available_memory()`/`total_memory()` 复用同一原语（失败返回 0）；
- **`DeviceInfo::free_memory_known`**（默认 true）：`detect()` 查询失败/不可用置 false 且
  `free_memory=0`；CPU 伪设备正常为 true；
- **`checkCapacity(const FitExecutionPlan&, warn_fraction=0.8)`**：先 `plan.validate()`；
  每卡 need = `plan.per_gpu[g].precheck_peak_bytes()`（2026-12-25 起：常驻区 +
  Hessian 阶段第二份 runtime cache + 各阶段瞬态峰值 max；不是 19-region 求和；
  `total_bytes()` 仍用于账本对账；写出阶段默认按 writeResult result 分支，
  writeInterf 完整 output_full 通过 `precheck_peak_bytes(true)` 暴露）；条件不满足显式 FAIL：
  - 设备缺失 → `(device missing)`；不可用 → `(device unavailable)`；
  - `free_memory_known=false` 或 `free_memory==0` → `(free memory query failed)`；
  - `need > free` → FAIL（`failing_buffer` 为最大 region 名；明细仍列 19 region 预算）；
  - `need > warn_fraction*free` → WARN；
  - **任何情况下都不回退 `total_memory`**；
- **纯 host 可测入口** `evaluate_plan_capacity(plan, devices, warn_fraction)`：C++ fake
  `DeviceInfo` 向量可直接注入 `free_memory_known=false` / `free=0` / 不可用 / 缺设备；
- **旧标量 `checkCapacity(events_per_gpu,...)`** 保留用于 Python `checkCapacity` 兼容，改为共用
  `evaluate_demands`（同样不再回退 total）；
- `BackendHelpers.h::ctpwaCheckedMalloc` 失败诊断改走 `query_device_memory`；查询失败明确
  报“空闲未知（query failed）”；
- Python 只新增只读 `DeviceManager.deviceFreeMemoryKnown(i)`；`checkCapacity(plan)` 为 C++/
  analysis 内部路径（未作为稳定公共 API 新增）。

### 2.6 Backend peer 原语与调用点迁移（P2C.3）

`Backend.h` 新增：

- `bool peer_copy(void* dst, int dst_device, const void* src, int src_device, std::size_t bytes)`：
  - CUDA：同卡走 `cudaMemcpy` D2D，跨卡走 `cudaMemcpyPeer`；空指针/非法设备/失败返回 false；
  - CPU：同地址空间 `memmove`；`bytes==0` 成功；
- `enum class PeerElemType { Double, ComplexDouble, Float, ComplexFloat }`；
- `bool peer_reduce_sum(dst, dst_device, src, src_device, count, elem, alpha=1.0)`：
  `dst += alpha*src`；CUDA 先 `peer_copy` 到临时缓冲再本地 `daxpy/axpy_z`（`Float` 不支持，
  返回 false）；CPU 直接逐元素累加（支持四种类型）。

**迁移范围**：

- `MultiGpuStorage`：
  - `broadcast_from_pointer` / `multi_gpu_add_peer` 改用 `peer_copy`；
  - `reduce_scaled_to` 使用 **`peer_copy` 到持久 `reduce_scratch_` + 目标设备本地
    `add_scaled_inplace`**（保持旧“按容量复用、不逐次 malloc”的 `scratchBytes()` 语义）；
    **不是**在每条 reduce 路径实时调用 `peer_reduce_sum`；
  - `peer_reduce_sum` 作为 Backend 原语保留，由 `test_backend` 覆盖（CPU 四类型 + 边界）；
- 查询点迁移（`test_p2c_execution_plan.py::test_backend_query_and_peer_primitives_used_by_migrated_modules`
  静态守护）：`src/amplitude/AmpGen.cu`、`src/output/OutputWorkspace.cu`、
  `src/fit/{FullHessian,ComputeHessian,ComputeResults,PhspGram,BatchIntegrals}.cu`、
  `include/device/BackendHelpers.h` 不再有裸 `cudaMemGetInfo`，统一 `query_device_memory`；
  `MultiGpuStorage.h` 不再有裸 `cudaMemcpyPeer`；`Backend.cpp` 保留底层实现；
- 诊断查询失败处理：
  - `AmpGen` 的 SL 表显存检查、`PhspGram`、`FullHessian`/`ComputeHessian` 关键容量检查：
    查询失败显式抛错；
  - `ComputeResults`/`ComputeHessian` 的纯打印诊断：查询失败标注“剩余显存未知”，不参与
    分配/分块决策；
  - `BatchIntegrals` 的 `CTPWA_MEMPROBE` 打印：失败标注“free=未知”，仅诊断；
  - `OutputWorkspace.cu` 的旧 `writeResultWindowEvents` helper（见 §5）：查询失败明确告警并
    降级静态上限（不回退 total）；**该 helper 已不被 analysis 使用**，仅兼容/单测保留。

### 2.7 实际内存报告 API 与账本映射（P2C.2）

| 报告来源 | API（只读；无设备调用/分配） | 范围/说明 |
|---|---|---|
| `AmpCasDecay` | `DeviceBytesBreakdown`、`deviceBytesBreakdownPerGpu()`、`currentDeviceBytesPerGpu()`、`slTablePeakBytesPerGpu()`、`slTableAuxPeakBytesPerGpu()`、`devicePeakBytesPerGpu()`、`slScratchPeakBytesPerGpu()` | SL 主表、sign/mom 表、SL 组合、decayNodes、polMap、momenta；不含 getAmps 即用即弃缓冲与 JIT；`sl_scratch_peak` 单独报告（`computeSLAmps` 瞬时 scratch） |
| `AmpCalc` | `CacheBytesBreakdown`、`persistentCacheBreakdownPerGpu()`、`persistentCacheBytesPerGpu()`、`persistentCachePeakBytesPerGpu()` | dF/prop6/kin/static、d_T、block metadata、mapping、offset cache、params/grad、AD desc、JIT（默认 0）；不含 cas 表与 Hessian 瞬态；峰值在分配/释放路径更新 |
| `AmplitudeRuntime`（fit） | `hasFitPlan()`、`fitPlan()`、`fitSlTablePeakBytesPerGpu()`、`fitSlScratchPeakBytesPerGpu()`、`fitCasAuxPeakBytesPerGpu()`、`fitAmpCalcCacheBytesPerGpu()`、`fitRuntimeCacheBytesPerGpu()` | 由 `makeFitRuntime(plan)` 保存计划快照；`fitRuntimeCacheBytesPerGpu = fitAmpCalcCache + fitCasAuxPeak`；普通 batch/ToyMC runtime 返回空/None；**内部/不稳定 API** |
| `NLLDeviceScratch` / `NLLPersistentWorkspace` | `bytes()`、`totalBytes()`、`totalBytesPerGpu()` | 含 `device_scratch`、`d_S_bufs`、`d_P_part`、`d_grad_*`、`d_w_*`、MultiGpuStorage reduce scratch；**不含** cuBLAS handle（不透明库对象，大小不可知）与 NLLFunction 局部 torch 张量 |
| `FitWorkspace` | `bytes()` | P_vec + phsp 标量 |
| `HessianWorkspace` | `totalBytes()`、`breakdown()`、`peakBytes()` | 容量够复用、只扩不缩；`peakBytes()==totalBytes()`，clear 归零 |
| `OutputWorkspace` | `bytes()`、`breakdown()`、`peakBytes()` | amp upcast + chunk total/partial/interf；无 clear API，`peakBytes()==bytes()` |

`analysis::refreshMemoryLedger()` 的映射：

- `sl_table_peak` ← `runtime_->fitSlTablePeakBytesPerGpu()`；
- `sl_table_aux` ← `runtime_->fitCasAuxPeakBytesPerGpu()`；
- `sl_scratch_peak` ← `runtime_->fitSlScratchPeakBytesPerGpu()`；
- `runtime_cache` ← `runtime_->fitAmpCalcCacheBytesPerGpu()`（**不是**合并值
  `fitRuntimeCacheBytesPerGpu`，后者仅作诊断汇总）；
- `nll_workspace` ← `nll_ws_->totalBytesPerGpu()`；`hessian_workspace` ←
  `hess_ws_->totalBytes()`（primary）；
- `output_workspace` ← 各卡 `out_ws_[g]->bytes()`；
- `batch_a` ← `evaluateBatchStorage` 跟踪的每卡峰值；
- `resident_a`/`gram`/`gram_double`/`theta`/`input_weights` ← 实际 state/EventData 字节。

**已知口径限制**：计划中某些预算为保守上界（模型 AST aux、scan runtime cache、NLL
workspace 等），实际报告 ≤ 计划由测试校验；JIT 未入账；scan_* 无实际报告（§2.8）。

### 2.8 明确未纳入账本/未实现项（初版时点；v2.1 已补齐 scan_* 与 18 regions，见 §9）

1. **`scan_workspace` / `scan_runtime_cache`**：`BatchIntegrals`/`MatrixErrors` 内部瞬态
   `cudaMalloc`，无实际字节报告 API；`MemoryLedger` 保留为未记录 budget（`verify` 跳过未记录
   budget；计划预算仍存在并由 `FitExecutionPlan` 约束）；测试显式断言这两项未记录。
2. **`getIntensity`/`generateMC` 的独立 batch 上下文**：fit runtime 内部保留独立的 1-GPU
   batch 上下文（Phase 2A/2B 接续），不属 `FitExecutionPlan` 的 fit/resident 分配，不进
   ledger；对现有测试/单卡无影响；多 GPU 分摊为 M2 交接项（2C fit/resident 多卡计划已实现；
   **真实多卡已由 2×A100-40GB 验证归档，2026-12-20，job 1216779/1231296；见顶部注**）。
3. **JIT 未入账**：`AmpCalc` 默认 JIT 关闭；`CTPWA_JIT=1` 时 `buildFitExecutionPlan` 显式
   抛错（需先扩展预算公式与报告）。`AmpCalc` 报告中的 `jit` 字段在默认路径为 0。
4. **真实多卡/集群（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；全量
   888/65/1/0、parity/results PASS，见顶部注）；**大样本 G0/GPU benchmark/GPU A-B 仍缺**。
5. **原生 float `.so`**：未构建/未验证；`resolveRuntimeSpec` 映射已有；CUDA double `.so`
   的 hybrid/float/double 精度档已由单卡 GPU 门禁覆盖，原生 float `.so` 仍属未跑项。
6. **`intensity()` dF 性能债**：仍无条件 `reComputeAmps` 生成 dF（功能正确，非 2C 阻断）；
   批扫描不建 dF 的优化仍未做。
7. **工具链/依赖**：`ExecutionPlan.h`/`MemoryLedger.h` 纯 host（不 include torch/CUDA/
   app/amplitude 头；无 virtual dispatch）；`ExecutionPlan.cu` 只依赖 host 模块，可纯 host
   编译测试（`test_fit_execution_plan` 不链接 torch 库，但经 `Backend.h` 传递需要 torch 头）。

## 3. 验证证据

> 说明：§3.1–§3.4 汇总已确认的构建/门禁证据（CPU、纯 host、单卡 GPU、GPU golden/fingerprint、
> GPU benchmark、M1-M2 A/B）；§3.5 列出仍未运行项与覆盖边界；§3.6 为日志索引。所有日志位于
> `build/`（ignored，本文件只引用文件名，不提交日志）。build_info 以
> `python3 -c "import ctpwa; print(ctpwa.build_info())"` 及 benchmark JSON 为准。

### 3.1 构建信息

- **CPU 构建**：`CTPWA_BACKEND=cpu MAX_JOBS=4`（`_cpu.so`，backend=cpu，precision=double，
  complex_bytes=16，has_cuda=False）；
  `build_info = {'git_revision': '06402a7-dirty', 'build_time': '2026-12-18T17:51:03Z',
  'has_cuda': False}`（本地 2026-12-19 01:51；日志 `build/p2c_cpu_build4.log` 至 01:52）。
  （早先交接中的“17:52/本地 01:52”为约数；以 build_info 为准。）
- **CUDA 构建**：`CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 python3 setup.py
  build_ext --inplace`，日志 `build/p2c_cuda_build.log`，**RC=0**；`_cuda.so` build_info：
  backend=cuda、precision=double、complex_bytes=16、git_revision=`06402a7-dirty`、
  build_time=`2026-12-18T18:13:47Z`（本地 02:13）、has_cuda=True。
  环境与 M2 门禁一致：Linux/WSL2 16 CPU 线程；单卡 NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；
  torch 2.12.0+cu132，ROOT 6.40.02。

### 3.2 CPU / 纯 host 门禁（已确认）

| 门禁 | 命令/范围 | 结果 | 日志/依据 |
|---|---|---|---|
| CPU 全量（最终） | `JOBS=3 bash scripts/run_tests_parallel.sh`（`_cpu.so`，全部测试改动定稿、host 空闲） | **813 passed, 0 failed, 63 skipped, 0 errors** + 既有 1 xfailed `test_nll_finite_with_deep_trans`（不计入 passed）；其中 `test_p2c_execution_plan.py` row = **15 passed / 29 s** | `build/p2c_cpu_full6.log` |
| CPU 全量（历史） | 同上（新增静态测试前） | **812 passed, 0 failed, 63 skipped, 0 errors** + 既有 1 xfailed | `build/p2c_cpu_full5.log`（另 `p2c_cpu_full3.log` 同为 812/0/63/0） |
| CPU slow 基线 | `CTPWA_BASELINE_SLOW=1 pytest tests/test_static_model_baseline.py -q -k slow` | **1 passed, 86 deselected**（102.46 s） | `build/p2c_cpu_slow.log` |
| golden 漂移 | `scripts/capture_static_model_baseline.py --check` | **CHECK OK: 34 configs match** | `build/p2c_golden_check.log` |
| C++ state 单测 | `bash scripts/run_state_tests.sh` | **all 611 checks passed**（20 cases；M2 hotfix 后未回退） | `build/p2c_state.log` |
| 纯 host 模型层 | `build_and_run.sh --pure-host-only`（`test_model_host_only`） | **11975 checks / 0 failures** | `build/p2c_pure_host3.log`、`build/p2c_build_and_run2.log` |
| 纯 host 计划层 | 同上（`test_fit_execution_plan`，9 组） | **all fit execution plan tests passed** | `build/p2c_pure_host3.log`、`build/p2c_build_and_run2.log` |
| `build_and_run.sh` 全量 | 12 targets（含 `test_backend`、`test_dev_buffer`、`test_fit_execution_plan`、`test_fit_workspace_bytes`、`test_model_host_only` 等） | **rc=0**；`test_backend ALL PASSED`；`test_fit_workspace_bytes` **90 checks passed**；`test_fit_execution_plan` all passed；`test_model_host_only` 11975/0；`test_dev_buffer` 回归通过 | `build/p2c_build_and_run2.log` |
| `p2c` 计划/账本验收 | `pytest tests/test_p2c_execution_plan.py` | 共 **15 tests**（8 静态 + 7 行为；新增 `test_backend_query_and_peer_primitives_used_by_migrated_modules`）；**CPU 最终全量 row = 15 passed / 29 s**（`p2c_cpu_full6.log`）；**GPU = 15 passed / 84.79 s**（`p2c_gpu_plan.log`）；新增前 CPU `p2c_plan_tests2.log` 为 14 passed | `build/p2c_cpu_full6.log`、`build/p2c_gpu_plan.log`、`build/p2c_plan_tests2.log` |

> 过程记录：`JOBS=4` 全量首次在 host 高负载下出现 1 项 FD 容差抖动
> （`test_cpu_numerics`，`build/p2c_cpu_full4.log`: 811 passed/1 failed）；该文件单独重跑
> **15 passed**（`build/p2c_diag_cpu_numerics.log`）；随后 `JOBS=3` 全量重跑全绿
> （`p2c_cpu_full5.log` 812/0/63/0，新增静态测试前；测试改动定稿后 `p2c_cpu_full6.log`
> **813/0/63/0** 最终通过）。非代码回归，但记录表明高负载下该数值容差用例有抖动风险。

### 3.3 专项 / 回归覆盖（已确认）

- **运行时 5 文件**（`test_runtime_{evaluator,isolation,boundaries,core,program}.py`）：
  **135 passed**（`build/p2c_cpu_full6.log`：58+6+33+6+32）；覆盖 `RuntimeSpec` v2
  （mode/streaming/hasEventLayout/batchMode 只读）、ToyMC 计划独立构建、FitResident 守卫、
  fit runtime 报告/`hasFitPlan`、计划层 host-only、B3 `free_memory_known`、无第二套布局。
- **m2 写结果/显存/边界**：`test_m2_write_interf.py` 11 + `test_free_phsp_matrix.py` 2 +
  `test_device_leak.py` 8 = **21 passed**；`test_write_result_robustness.py` **5 passed,
  3 skipped**；`test_free_phsp.py` **1 passed, 4 skipped**；`test_m2_boundaries.py`
  **18 passed**（2C 删除 adapter/MemoryLayout 静态契约）；`test_state_interleaving.py`
  6 passed；`test_plot_obs.py` 0 passed/5 skipped（GPU-only）；均见 `p2c_cpu_full6.log`。
- **模型/计划回归**：`test_parameter_plan.py`、`test_config_validation.py`（89）、
  `test_architecture_boundaries.py`（10）、`test_pure_host_model.py`（28）等随全量通过。
- **`test_fit_execution_plan.cpp`（纯 host）覆盖**：RuntimeSpec v2/resolve；Batch/ToyMC 计划
  独立构建与 mode 互斥；1 卡 Fit 公式/regions/chunks；2 卡与 3 卡 fake layout 的事件拆分与
  primary/gram 不在 0 号卡；流式/非法 layout/`event_layout` 不一致/`n_gpus` 不一致/
  `CTPWA_JIT=1` fail-fast；`CTPWA_WR_BATCH`/`CTPWA_TRUTH_BATCH`/`CTPWA_NO_PROP6`/`NO_KIN`/
  `KEEP_SLAMP` 反映计划；固定 θ（n_theta==0）预算；SL keep 规则（no-fix_var/fix_var 全固定与
  部分固定/free_var/trans/var_equal/with_trans/constraints_equal/trans_multi/with_deep_trans/
  example）；MemoryLedger exact/budget/未记录/未知 region；B3 fake capacity（OK/WARN/FAIL、
  `free_memory_known=false`、`free==0`、不可用/缺设备/空列表、2 卡缺设备、篡改 plan 抛错、
  旧标量入口不回退）。
- **`test_fit_workspace_bytes.cpp`（纯 host，90 checks）覆盖**：HessianWorkspace 分配/复用/
  breakdown/peak/clear；OutputWorkspace 字节与旧 `writeResultWindowEvents` helper 行为；
  FitWorkspace；`NLLDeviceScratch::bytes`/`NLLPersistentWorkspace::totalBytes`/
  `totalBytesPerGpu`（含 reduce scratch 归卡、`total==ΣperGpu`、release 归零）；MultiGpuStorage
  `broadcast_from_pointer`/`reduce_sum_to`/`reduce_scaled_to`/`multi_gpu_add_peer` 的
  `peer_copy` 数值语义与持久 scratch 复用。
- **`test_backend.cpp` 新增**：`query_device_memory`（CPU 成功/越界失败且不修改输出/复用
  `total_memory`/`available_memory`）、`peer_copy`（同/跨设备、0 字节、空指针/非法设备）、
  `peer_reduce_sum`（double/ComplexDouble/Float/ComplexFloat、alpha、count==0、空指针/
  非法设备；CUDA 构建对 Float 返回 false）。
- **`test_p2c_execution_plan.py` 覆盖**：静态 8 项（Initialize 顺序、无第二套 chunk/free 查询
  公式、写出 chunk 来自计划、BatchIntegrals 取 ctx、Backend query/peer 迁移静态断言、
  ledger 记录与 verify 接线、B3 plan 预检无 total 回退、adapter/MemoryLayout 删除）；行为 7 项
  （simple/with_trans/constraints_fix/fix_var/free_phsp/eff2/env 覆盖/release；plan 字段与
  regions/placement/公式、exact `resident_a` 对账、budget actual≤planned、ledger 刷新、
  `release` 清空）。

### 3.4 单卡 GPU 门禁、GPU golden/fingerprint、benchmark 与 M1-M2 A/B（已确认）

#### 3.4.1 单卡 GPU 门禁（12 批；`CTPWA_DEVICE=cuda CTPWA_QUIET=1 OMP_NUM_THREADS=2`）

环境：单卡 NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；`_cuda.so` build_info 见 §3.1
（`06402a7-dirty / 2026-12-18T18:13:47Z`）。各批按 `scripts/run_tests_gpu.sh` 拆批、不重叠运行
（Phase 2C 批已加入脚本）；日志 `build/p2c_gpu_*.log`：

| 批 | 文件范围 | 结果 | 耗时 | 日志 |
|---|---|---|---|---|
| Phase 2C 计划/账本 | `test_p2c_execution_plan.py` | **15 passed** | 84.79 s | `p2c_gpu_plan.log` |
| 2A/2B runtime | `test_runtime_{evaluator,isolation,boundaries,core,program}.py` | **135 passed** | 241.74 s | `p2c_gpu_runtime.log` |
| M2 状态/写结果/device_leak | `test_state_interleaving.py`、`test_fit_state_purity.py`、`test_m2_state_protocol.py`、`test_m2_write_interf.py`、`test_m2_boundaries.py`、`test_device_leak.py` | **53 passed** | 326.56 s | `p2c_gpu_m2.log` |
| M1 模型/计划 | `test_parameter_plan.py`、`test_architecture_boundaries.py`、`test_model_host_only.py`、`test_pure_host_model.py`、`test_config_validation.py` | **229 passed** | 476.66 s | `p2c_gpu_m1plan.log` |
| phsp/干涉 | `test_free_phsp.py`、`test_free_phsp_matrix.py`、`test_static_budget.py`、`test_interference.py`、`test_legends.py`、`test_plot_obs.py` | **22 passed** | 240.63 s | `p2c_gpu_freephsp.log` |
| 份额/矩阵/写出 | `test_efficiency.py`、`test_identical.py`、`test_matrix_errors.py`、`test_matrix_validation.py`、`test_write_result_robustness.py`、`test_data_weights_write.py` | **45 passed, 3 skipped** | 323.83 s | `p2c_gpu_write.log` |
| 数值/精度档 | `test_numerical.py`、`test_hessian_diagnostics.py`、`test_hessian_bwr_spec.py`、`test_float_mode.py`、`test_precision.py`、`test_native_float.py` | **60 passed, 2 skipped, 1 xfailed** | 180.07 s | `p2c_gpu_numfloat.log` |
| 模型/约束 | `test_constraints.py`、`test_barrier.py`、`test_custom.py`、`test_custom_models.py`、`test_custom_q0.py` | **38 passed** | 85.34 s | `p2c_gpu_models.log` |
| 插值/嵌套 | `test_interp.py`、`test_nested_resonances.py` | **5 passed** | 37.01 s | `p2c_gpu_interp.log` |
| 端到端/其它 | `test_endtoend.py`、`test_ownership.py`、`test_structure.py`、`test_reparam.py`、`test_fit_mode.py`、`test_theta_propagation.py`、`test_fd_utils.py`、`test_mod_kernel_local_mem.py`、`test_trans_host.py`、`test_deep_chains.py`、`test_mc.py`、`test_mc_amplitude.py`、`test_read_interference_example.py` | **99 passed, 4 skipped** | 269.00 s | `p2c_gpu_endtoend.log` |
| M1 基线/采样 | `test_sampling_math.py`、`test_static_model_baseline.py` | **92 passed, 1 skipped** | 168.30 s | `p2c_gpu_baseline.log` |
| slow baseline | `CTPWA_BASELINE_SLOW=1 pytest ... -k slow` | **1 passed, 86 deselected** | 313.25 s | `p2c_gpu_slow.log` |
| **合计（按批不重叠）** | 12 批 | **794 passed, 10 skipped, 1 xfailed** | **约 45.8 min** | `build/p2c_gpu_*.log` |

> 1 xfailed 为既有 `test_nll_finite_with_deep_trans`；skip 为 GPU-only/双卡/原生 float `.so`
> 专属用例（`test_native_float` 在 double `.so` 上 skip 等）。**覆盖边界**：`test_memory_monitor`
> 需 ~40 GB 显存未跑；`test_cpu_*` 为 CPU-only；GPU 脚本外个别文件未在 GPU 跑（CPU 门禁已覆盖）
> ——**不要宣称 GPU 全仓无遗漏**。

#### 3.4.2 GPU golden 与 GPU fingerprint

- **GPU golden**：`capture_static_model_baseline.py --check --configs
  simple,custom,constraints_fix,hess_mult` → **CHECK OK: 4 configs match**
  （`build/p2c_gpu_golden.log`；build_time `2026-12-18T18:13:47Z`）。CPU golden 34 configs
  见 §3.2。
- **GPU fingerprint**（对比 `fingerprint-baseline-gpu-sm120.json`）：7 配置
  `simple/with_trans/flatte/gs/interp/ident2/ident3` **全部一致**，0 坏点：
  `nll max|Δ| ≤ 2.274e-13`、`grad ≤ 6.366e-12`、`hess ≤ 6.403e-10`
  （`build/p2c_gpu_fingerprint_cmp2.log`）。

#### 3.4.3 GPU benchmark

已用 Phase 2C 构建重跑并写回 `tests/baselines/benchmark_baseline_gpu_sm120.json`：
captured_at_utc=`2026-12-18T19:16:18Z`；build_info `06402a7-dirty / 2026-12-18T18:13:47Z`
（backend=cuda, precision=double, complex_bytes=16, has_cuda=True）；4 配置耗时：

| 配置 | Phase 2C 耗时 | M2 hotfix 旧值 |
|---|---|---|
| `simple` | 17.38 s | 19.32 s |
| `with_trans` | 34.20 s | 38.79 s |
| `eff2` | 25.01 s | 27.61 s |
| `ident4` | 19.66 s | 21.33 s |

日志 `build/p2c_gpu_benchmark.log`。**仍为单卡小样本 benchmark（`multi_gpu_boundary.num_devices=1`），
不是 G0 大样本性能基线，也不是多卡 Gate**；`multi_gpu_boundary.note` 保持该声明。

#### 3.4.4 M1-M2 A/B（CPU；parent `b901672` vs head Phase 2C）

命令：`python3 scripts/ab_m1_parent_vs_head.py --out-dir build/p2c_ab/out --work-dir
build/p2c_ab/work --head-label head_2c --head-note "post-Phase2C CPU build 06402a7-dirty
(2026-12-18T17:51:03Z)" --quiet` → **overall PASS**（expected differences only）。
输出：`build/p2c_ab/out/summary.txt`（`--quiet` 下 `build/p2c_ab.log` 为空）；
generated_at_utc=`2026-12-18T19:17:24Z`；parent `b901672`（build_time
`2026-12-17T16:08:11Z`）vs head `06402a7-dirty`（`2026-12-18T17:51:03Z`）：

- **fingerprint 7/7 一致**：`nll max|Δ|=0`、`grad ≤ 2.819e-11`、`hess ≤ 2.274e-13`，0 坏点；
- **静态/打印 17 配置**：expected=57、unexpected=0（均为 M1 已记录预期差异）；
- **ROOT `writeResult` 4/4 逐位一致**（`params/keys/objects equal`，`max|d|=0`）。

### 3.5 未运行项与覆盖边界（PENDING 仅保留这些）

以下项目**尚未运行/未验证**，不得写成已通过：

1. **真实多卡 GPU / 集群（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
   `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0；总 954）**、`multigpu_parity`/
   `multigpu_results` PASS（见顶部注；此前 fake 2/3 卡测试保留）；
2. **大样本性能基线（G0）/ GPU benchmark / GPU A-B**：当前仅单卡小样本 benchmark（§3.4.3）；
   G0 仍缺大样本基线；本次多卡轮仅全量 pytest + parity/results，未做 G0 大样本 benchmark/
   GPU A-B；
3. **原生 float `.so`**：未构建/未验证（CUDA double `.so` 的 hybrid/float/double 精度档已由
   单卡 GPU 门禁覆盖）；
4. **CUDA alloc ledger 构建**：默认 CUDA 构建未开 `CTPWA_ALLOC_LEDGER`；如需 GPU ledger
   门禁须单独 `CTPWA_ALLOC_LEDGER=1 CTPWA_BACKEND=cuda` 构建（不得表述为“GPU ledger 已验证”）；
5. **`test_memory_monitor`**：需 ~40 GB 显存，未跑；
6. **GPU 覆盖边界**：`test_cpu_*` 为 CPU-only；GPU 脚本外个别文件未在 GPU 跑（CPU 门禁已覆盖）；
   **不宣称 GPU 全仓无遗漏**。

> **CPU 最终全量已确认（2026-12-19）**：`build/p2c_cpu_full6.log`（JOBS=3，全部测试改动
> 定稿、host 空闲）→ **813 passed / 0 failed / 63 skipped / 0 errors** + 既有 1 xfailed；
> 其中 `test_p2c_execution_plan.py` row = 15 passed / 29 s；与 GPU `p2c_gpu_plan.log` 的
> 15 passed 对应同一 15 tests。`full5`（新增静态测试前）812/0/63/0 保留为历史记录。
>
> **正式签收**：G2C 的 CPU/纯 host + 单卡 GPU + A/B + benchmark 证据已齐备；**正式签收由
> 维护者确认（本文件不代签）**；G0 仍缺大样本性能基线/GPU benchmark/GPU A-B（**真实多卡
> GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20，job 1216779/1231296**），G0/G1/G2A/G2B 签收
> 边界不变，**Phase 2 仍不应说成全部完成**。

### 3.6 日志索引（`build/`，ignored）

- 构建：`p2c_cpu_build4.log`（CPU `_cpu.so`）、`p2c_cuda_build.log`（CUDA `_cuda.so`，RC=0）
- CPU/纯 host：`p2c_cpu_full6.log`（**最终全量 813/0/63/0**，`test_p2c` row 15）、
  `p2c_cpu_full5.log`（全量 812/0/63/0，新增静态测试前）、`p2c_cpu_full4.log`
  （JOBS=4 抖动记录）、`p2c_diag_cpu_numerics.log`（单文件 15 passed）、`p2c_cpu_full3.log`
  （另一次 812/0/63/0）、`p2c_cpu_slow.log`、`p2c_golden_check.log`、`p2c_state.log`、
  `p2c_pure_host3.log`、`p2c_build_and_run2.log`、`p2c_plan_tests2.log`（14 passed）、
  `p2c_static_after_add.log`（新增静态测试后的增量筛选 9 passed/6 deselected）、
  `p2c_ab/out/summary.txt`（M1-M2 A/B）
- GPU/benchmark：`p2c_gpu_plan.log`、`p2c_gpu_runtime.log`、`p2c_gpu_m2.log`、
  `p2c_gpu_m1plan.log`、`p2c_gpu_freephsp.log`、`p2c_gpu_write.log`、`p2c_gpu_numfloat.log`、
  `p2c_gpu_models.log`、`p2c_gpu_interp.log`、`p2c_gpu_endtoend.log`、`p2c_gpu_baseline.log`、
  `p2c_gpu_slow.log`、`p2c_gpu_golden.log`、`p2c_gpu_fingerprint_cmp2.log`（及
  `p2c_gpu_fingerprint_gen2.log`）、`p2c_gpu_benchmark.log`
- 早期过程日志（非最终）：`p2c_cpu_build*.log`、`p2c_cpu_full*.log`、`p2c_pure_host*.log`、
  `p2c_plan_tests.log` 等（中间迭代，不作为最终结论）。

## 4. G2C 逐条对照表

> 依据 `ARCHITECTURE_REFACTOR_PLAN.md` §5 Gate G2C。**结论**：实现层满足 G2C 验收条件；
> CPU/纯 host 门禁、单卡 GPU 门禁（794/10/1）、GPU golden/fingerprint、GPU benchmark、M1-M2
> A/B 证据齐备；**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
> 全量 888/65/1/0、parity/results PASS，见顶部注）**；**大样本（G0）/GPU benchmark/GPU A-B、
> 原生 float `.so`、CUDA alloc ledger、`test_memory_monitor` 未跑**；**正式签收待维护者
> 确认**，本文件不代签。
> （v2.1 复审加固后的关闭矩阵、18 regions 与实测证据见 §9；本表保留初版时点结论。）

| G2C 条件 | 状态 | 证据/说明 |
|---|---|---|
| 最小 Batch 计划被扩展而非另起一套 Fit 布局 | **实现完成 / CPU + 单卡 GPU 门禁通过** | `RuntimeSpec` v2 在同一 `ExecutionPlan.h/.cu` 中扩展；`BatchExecutionPlan` 保留并由 Phase 2A 测试回归；`FitExecutionPlan` 使用同一 `RuntimeEventLayout`/模型/计划层；无第二套 workspace/布局公式；静态测试禁止 app/fit 残留 `MemoryLayout`/`FitAllocationAdapter`/`buildMemoryLayout`/`planCasKeep`/`gpuEventSplit`/`amplitudeElementBytes`/本地 `PHSP_BATCH`/`writeResultWindowEvents` 等 token（`test_p2c_execution_plan.py`）；`test_runtime_boundaries.py` 校验计划层 host-only、无 virtual、布局只在 ExecutionPlan.cu；CPU/GPU 均通过 |
| Fit 与 batch/ToyMC 场景可以分别构建 `ExecutionPlan`；实际分配消费计划 | **实现完成 / CPU + 单卡 GPU 门禁通过** | `buildBatchExecutionPlan` 拒绝 FitResident；`buildFitExecutionPlan` 仅接受 FitResident；`test_fit_execution_plan` [2]/[3]/[4]/[5]；ToyMC `RuntimeSpec(mode="toymc")` 的 `lastPlan` 行为测试（`test_runtime_boundaries.py::test_runtime_spec_modes_toymc_plan_and_fitresident_guard`）；analysis 分配经 `ExecutionPlanApply`（exact `resident_a`、Gram 按计划、batch A ≤ 计划）；`allocateResidentAmplitudes`/`allocateGram`/`allocateBatchAmplitudes` 对不上计划显式抛错 |
| 分配字节与计划一致（账本对账） | **实现完成 / CPU + 单卡 GPU 门禁通过（有明确未记录项）** | `MemoryLedger`：exact `resident_a` 严格相等；`gram`/`gram_double` 记录 actual==planned（budget 语义）；其余已记录 budget 满足 `actual <= planned`；`test_p2c_execution_plan` 行为用例在 simple/with_trans/constraints_fix/fix_var/free_phsp/eff2/env 覆盖上逐项核对 plan/regions/placement/ledger（CPU final full6 15 + GPU 15 passed）；`initialize` 末尾与 NLL/Hessian/写结果后 `verify()`；**`scan_workspace`/`scan_runtime_cache` 无实际报告接口，保持未记录 budget（明确说明，不冒充已对账）**；**JIT 未入账**（`CTPWA_JIT=1` fail-fast） |
| 设备查询失败显式失败 | **实现完成 / CPU + 单卡 GPU 门禁通过；真实多卡查询已由 2×A100-40GB 验证（2026-12-20）** | `query_device_memory` 失败返回 false、不修改输出；`DeviceManager::detect` 置 `free_memory_known=false`；plan 预检（`checkCapacity(plan)`/`evaluate_plan_capacity`）在 unknown/free==0/不可用/缺失时显式 FAIL，消息含 `(free memory query failed)` 等；静态测试禁止 `free_memory>0 ? free : total_memory` 回退；`test_fit_execution_plan` [8] 用 fake `DeviceInfo` 注入查询失败；`test_backend` [8] 验证 query 失败语义；Python `deviceFreeMemoryKnown` 行为测试；GPU 单卡门禁已通过 |
| Phase 2B 临时 Fit 分配适配器已删除，无“唯一全局布局” | **实现完成 / CPU + 单卡 GPU 门禁通过** | `include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h` 及旧 C++/Python 测试已删除；全仓 include/代码 token 静态检查（`test_p2c_execution_plan.py`、`test_m2_boundaries.py`、`test_runtime_boundaries.py`）；`analysis` 不再持有 `memory_layout_`；`DeviceManager` 不再 include `MemoryLayout.h`；`Runtime` 仍不承载唯一全局布局（每个 analysis 一份 plan） |
| 不承诺 CPU/GPU 同时执行 | **保持（未改变）** | 仍为 host 存储 + 分块送 GPU；单进程单后端 `.so`；未引入双后端加载/调度；CPU/GPU 同时执行仍属独立 ADR（PLAN §9 item 4） |
| 完整 `RuntimeSpec` 与后端/精度/模式校验 | **实现完成 / CPU + 单卡 GPU 门禁通过；原生 float `.so` 未跑** | `RuntimeSpec` v2 解析与失败路径（`test_fit_execution_plan` [1]）；Python 只读属性/非法字符串/类型测试（`test_runtime_evaluator.py`、`test_runtime_boundaries.py`）；CUDA double `.so` 的 hybrid/float/double 精度档与 cuda-only 用例由单卡 GPU 门禁覆盖（`p2c_gpu_numfloat.log` 等）；原生 float `.so` 未构建/未验证 |
| `MemoryLedger`/失败路径/设备放置测试 | **CPU/纯 host + 单卡 GPU 完成；真实多卡已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296）** | CPU/GPU 单卡 1 卡、fake 2/3 卡放置；`evaluate_plan_capacity` 失败注入；`MemoryLedger` 超预算/未记录 exact/未知 region 抛错；真实多卡全量 pytest + parity/results 已跑（含 3 个原 skip 用例通过） |
| G2C 门禁证据（GPU 门禁 / A-B / benchmark） | **单卡 GPU 通过；A-B PASS；benchmark 已重跑；真实多卡已由 2×A100-40GB 验证（2026-12-20）；大样本/G0 等未跑** | 单卡 GPU 12 批 **794 passed / 10 skipped / 1 xfailed**（约 45.8 min，§3.4.1）；GPU golden 4 配置（§3.4.2）；GPU fingerprint 7/7 一致（§3.4.2）；benchmark 4 配置重跑写回（§3.4.3）；M1-M2 A/B（CPU）PASS（§3.4.4）；**真实多卡/集群**：2×A100-40GB（job 1216779/1231296；全量 888/65/1/0、parity/results PASS）；**未跑**：大样本 G0/GPU benchmark/GPU A-B、原生 float `.so`、CUDA alloc ledger、`test_memory_monitor`（§3.5） |

## 5. 合同细则与兼容性变更

1. **`RuntimeSpec` 向后兼容**：Python 位置参数前 5 个 `(backend, device, precision,
   batch_size, n_gpus)` 不变；新增末尾 `mode="batch"`、`streaming=False` 关键字/位置参数；
   `batchMode` 保留只读兼容属性（= `mode != fit_resident`）；`mode`/`streaming`/
   `hasEventLayout` 为只读属性；`event_layout` 仅 C++ 内部设置（Python 不可设置）。
   `RuntimeSpec` 仍为值对象快照（属性只读）。
2. **计划层字段/语义**：
   - `FitExecutionPlan` 含 `spec/resolved/event_layout/n_gpus/n_amplitudes/n_polar/n_theta/
     n_particles/n_sl_peak/phsp_freed/early_sl_release/primary_device/gram_device/
     batch_scan_events/phsp_gram_batch_events/phsp_stream_batch_events/
     write_result_batch_events/per_gpu`；
   - `GpuMemoryPlan::regions` 固定 15 项顺序（§2.2）；**exact 仅 `resident_a`**，其余为 budget；
   - `FitExecutionPlan::validate()` 是结构/放置/账本自洽的权威校验；`checkCapacity(plan)` 调用
     它；`plan.total_bytes() == Σ per_gpu.total_bytes()`；
   - `MemoryLedger::verify()` 未记录 exact 抛错；未记录 budget 跳过；**重复 record 覆盖**；
     未知 region 抛错。
3. **chunk / env 语义变化（有意行为变化，需测试适配）**：
   - `CTPWA_WR_BATCH`、`CTPWA_TRUTH_BATCH` 现在在 **analysis 构造 / `buildFitExecutionPlan`**
     时读取，而不是 `writeResult`/`BatchIntegrals` 调用时动态查询；因此 `writeResult` 中途
     改 env 不再生效——需在创建 analysis 前设置。`tests/test_plot_obs.py` 已相应改为分别
     构造 analysis；`tests/test_m2_write_interf.py` 仅更新陈旧 docstring（行为/断言不变）；
   - 写出 chunk 不再查询空闲显存（旧 `writeResultWindowEvents` 的 `free/4` 预算不再用于
     analysis）；`phsp_gram_batch_events` 不再取 `free/8`；
   - `batch_scan_events` 默认从固定 100000 改为 `min(100000, max(1, 已知样本总事件数))`；
     外部 truth 更大时由 `BatchIntegrals` 分批；
   - 旧 `writeResultWindowEvents` helper 仍保留在 `OutputWorkspace.cu`（兼容/单测使用；
     `test_fit_workspace_bytes` 覆盖其 env/失败降级行为），但 **analysis 不再调用**；
   - `Analysis.h::phspGramBatchEvents()` 在 plan 未建/已释放时回退 150000（兼容旧直接调用）。
4. **fail-fast 变化**：
   - Fit 计划任一 GPU 分片 `n_resident==0` 显式抛错（不再支持空分片；旧行为可能构造空分片/
     低估值）；
   - `buildFitExecutionPlan` 在 `CTPWA_JIT=1` 时显式抛错（未入账）；`CTPWA_NO_JIT=1` 可关闭；
   - `RuntimeSpec` 非法 mode/backend/precision、FitResident 非法设备范围、Batch/ToyMC 多卡或
     `device!=0`、`buildBatchExecutionPlan` 收到 FitResident、`buildFitExecutionPlan` 收到
     非 FitResident、`event_layout` 与显式 layout 不一致：均显式抛错，不静默 fallback；
   - `checkCapacity(FitExecutionPlan)` 先 `validate()`，非法 plan 直接抛错。
5. **B3/设备查询**：`DeviceInfo::free_memory_known` 新增；`estimate` 旧标量接口保留（公式与
   旧预检口径一致，不含 2C 的 runtime cache/NLL/Hessian/Output workspace；Fit/Resident
   预检请用 plan）；旧 `checkCapacity(events,...)` 仍可用且同样不回退 total；device 查询失败
   不再被掩盖为“正常容量”。
6. **Backend peer**：`MultiGpuStorage` 的 reduce 用 `peer_copy` + 持久 scratch + 本地 add
   （数值路径与旧实现一致、不逐次 malloc、保持 `scratchBytes()` 语义）；`peer_reduce_sum`
   为新增原语，当前由 `test_backend` 覆盖，未替换 MultiGpuStorage reduce 主路径；
   `peer_copy` 空/非法设备失败显式返回 false，调用方转抛 `runtime_error`。
7. **内部/不稳定接口（API 定位延续）**：
   - 稳定公共窄接口仍为 `AmpEvaluator.intensity`；本次未新增稳定公共 API；
   - `_fit_plan()`/`_memory_ledger()`（analysis）、`AmplitudeRuntime.hasFitPlan/fitPlan/
     fit*BytesPerGpu`、`RuntimeSpec.mode/streaming/hasEventLayout`、`DeviceManager.
     deviceFreeMemoryKnown` 均为**内部/不稳定**（测试/诊断/2C 接线）；计划层类型
     （`FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`/`MemoryLedger`/`ExecutionPlanApply`）
     为内部计划元数据；
   - `FitSnapshot`/`FitResult` 仍未进入公共 API；Writer 仍只消费 host `FitResult`；
   - `AmplitudeRuntime` 公开面排除项在 `test_runtime_evaluator.py` 中扩充了 Phase 2C 报告名。
8. **删除与测试迁移**：`FitAllocationAdapter`/`MemoryLayout` 及旧 C++ 测试
   （`test_precheck_plan.cpp`/`test_memory_layout.cpp`）/Python `test_m2_precheck_plan.py`
   删除；`build_and_run.sh` 移除旧 target、新增 2 个 2C target；`scripts/run_tests_gpu.sh`
   的 GPU 批更新（去掉旧 precheck 测试、新增 Phase 2C 批）；`test_m2_boundaries.py` 的
   TEMPORARY 检查改为“2C 删除完成”断言；`test_runtime_boundaries.py` 新增 5 个 2C 静态/
   行为测试；`test_plot_obs.py` 按 env 构造期读取调整；`test_runtime_evaluator.py` 更新
   `RuntimeSpec` 新属性与内部报告白名单；`tests/baselines/benchmark_baseline_gpu_sm120.json`
   由 lead 用 Phase 2C CUDA 构建重跑写回（§3.4.3）。
9. **历史文档**：M1 的 `doc/architecture-m1-*.md` 与 M2 notes 中“Phase 2C 未完成”为当时
   时点记录；本文件与 PLAN 顶部给出当前权威状态。M1 clean-parent A/B 证据不受 2C 影响；
   **post-2C M1-M2 A/B（CPU）已执行并 PASS**（§3.4.4）。

## 6. 残余风险与后续

| 风险/遗留 | 现状 | 缓解/后续 |
|---|---|---|
| 真实多卡/集群（已回归）/大样本未跑 | **2×A100-40GB 真实多卡已由 job 1216779/1231296 验证（2026-12-20；全量 888/65/1/0、parity/results PASS，见顶部注）**；此前仅纯 host fake 2/3 卡放置/拆分；单卡 GPU 门禁/benchmark 已完成 | 大样本 G0/GPU benchmark/GPU A-B 仍待；不得把本次全量+parity/results夸大为 G0 已完成 |
| 单卡 GPU/A-B/benchmark 已补 | 单卡 GPU 12 批 794/10/1；GPU golden 4；fingerprint 7/7；benchmark 重跑；M1-M2 A/B PASS（§3.4） | 证据已归档；正式签收前仍需维护者确认 |
| `scan_workspace`/`scan_runtime_cache` 无实际报告 | 仅计划预算，未记录实际 | 后续若需完整账本，在 `BatchIntegrals`/`MatrixErrors` 暴露实际峰值；当前明确说明未记录 |
| `getIntensity`/`generateMC` batch 上下文不入账 | 独立 1-GPU 上下文；不计 fit ledger | Phase 3 ToyMC 独立计划/账本；必要时扩展 batch 计划支出记录 |
| JIT 未入账 | 默认 JIT 关闭；`CTPWA_JIT=1` fail-fast | 启用 JIT 前先扩展 `FitExecutionPlan` 预算与 `AmpCalc` 报告；当前拒绝而非静默低估 |
| `intensity()` dF 性能债 | 仍无条件 `reComputeAmps` 生成 dF | 后续 benchmark/profile 后决定优化（非 2C 阻断） |
| 原生 float `.so` 未构建 | `resolveRuntimeSpec` 映射已有；CUDA double `.so` 的 hybrid/float/double 已由 GPU 门禁覆盖；原生 float `.so` 未验证 | 后续单独构建验证；不得称原生 float 已验 |
| 计划上界保守/模型 aux | BWR/Flatte/GS/Custom/Interp 等按类型给上界；`actual<=planned` 在已测配置通过 | 新增模型类型时同步校准 `model_aux_upper_doubles`/公式；测试覆盖新模型 |
| NLL workspace 未计 cuBLAS 句柄 | 不透明库对象，大小不可知；注释已说明 | 若需严格账本，可另加估算/单独类别（当前明确不计） |
| GPU alloc ledger 未启用 | 默认 CUDA 构建未开 `CTPWA_ALLOC_LEDGER`；2C 未改变 | 若要 GPU ledger 门禁须单独构建；不得称“GPU ledger 已验证” |
| GPU 覆盖边界 | 单卡 GPU 未跑 `test_memory_monitor`（~40GB）、`test_cpu_*`（CPU-only）；GPU 脚本外个别文件未在 GPU 跑（CPU 已覆盖） | 明确记录边界，不宣称 GPU 全仓无遗漏 |
| 高负载下数值容差抖动 | `JOBS=4` 时 `test_cpu_numerics` 曾 1 项 FD 抖动；单跑 15/15 通过 | 保持 `JOBS=3` 门禁；后续评估容差/负载隔离 |
| 正式签收边界 | G0/G1/G2A/G2B/G2C 均未由维护者正式签收；G0 仍缺大样本/GPU benchmark/GPU A-B（真实多卡已由 2×A100-40GB 验证，2026-12-20）；Phase 2 未全部完成 | 维护者确认；本文件与 PLAN 不代签；G0 缺口补齐前不宣称 Phase 2 完成 |

## 7. 工作树文件清单（初版 `ae56cd1` 提交前核对；v2.1 工作树/提交清单见 §9.7）

`git status --short`（不含 `ctpwa/_cuda.so.bak-before-abl` 等构建产物；新文档本文件为 ignored，
需 lead force-add）：

- 修改：`include/amplitude/AmpGen.cuh`、`include/app/{Analysis.h,ResultBuilder.h}`、
  `include/device/{Backend.h,BackendHelpers.h,DeviceManager.cuh,MultiGpuStorage.h}`、
  `include/fit/{BatchIntegrals.h,FitWorkspace.h,HessianWorkspace.h}`、
  `include/output/OutputWorkspace.h`、`include/runtime/{AmpProgram.h,ExecutionPlan.h,Runtime.h}`、
  `scripts/run_tests_gpu.sh`、`src/amplitude/AmpGen.cu`、`src/app/{AnalysisMethods.cu,
  AnalysisWrite.cu,Initialize.cu,ResultBuilder.cu,main.cu}`、`src/device/{Backend.cpp,
  DeviceManager.cu}`、`src/fit/{BatchIntegrals.cu,ComputeHessian.cu,ComputeResults.cu,
  FullHessian.cu,PhspGram.cu}`、`src/output/OutputWorkspace.cu`、`src/runtime/{AmpProgram.cu,
  ExecutionPlan.cu,Runtime.cu}`、`tests/cpu_backend/{build_and_run.sh,test_backend.cpp}`、
  `tests/baselines/benchmark_baseline_gpu_sm120.json`（lead 用 Phase 2C CUDA 构建重跑写回）、
  `tests/test_m2_boundaries.py`、`tests/test_plot_obs.py`、`tests/test_runtime_boundaries.py`、
  `tests/test_runtime_evaluator.py`（以及本文件、PLAN、CHANGELOG、test_m2_write_interf
  docstring 的文档改动）。
- 删除：`include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h`、
  `tests/cpu_backend/test_memory_layout.cpp`、`tests/cpu_backend/test_precheck_plan.cpp`、
  `tests/test_m2_precheck_plan.py`。
- 新增：`include/app/ExecutionPlanApply.h`、`include/runtime/MemoryLedger.h`、
  `tests/cpu_backend/test_fit_execution_plan.cpp`、`tests/cpu_backend/test_fit_workspace_bytes.cpp`、
  `tests/test_p2c_execution_plan.py`、`doc/architecture-m2-phase2c-notes.md`（本文件）。
- 未跟踪构建产物：`ctpwa/_cuda.so.bak-before-abl`（不应提交）；最终提交前由 lead 确认
  tracked 文件无 `.so.bak`/日志/临时文件。
- 工作树 diff 规模：`48 files changed`（约 4900 insertions / 2000 deletions；含
  benchmark JSON/脚本/测试改动与本轮文档改动；不含未跟踪新文件与新文档；以 lead 提交前
  最终 `git diff --stat` 为准）。

## 8. 签收边界与维护者交接

- **已完成（可核查）**：Phase 2C 实现（P2C.1–P2C.5）；CPU/纯 host 门禁（§3.2–§3.3）；
  **单卡 GPU 门禁 794/10/1**、GPU golden 4、GPU fingerprint 7/7、GPU benchmark 重跑
  （§3.4.1–§3.4.3）；**M1-M2 A/B（CPU）PASS**（§3.4.4）；G2C 实现层逐条对照（§4）；
  删除旧适配器/第二套布局；B3；Backend query/peer；实际内存报告与账本接线。
- **CPU 最终全量已确认**：**813 passed / 0 failed / 63 skipped / 0 errors** + 既有 1 xfailed
  （`build/p2c_cpu_full6.log`；`test_p2c_execution_plan.py` CPU row 15 passed / 29 s、GPU
  15 passed / 84.79 s）。
- **真实多卡/集群验证（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
  `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0；总 954）**、`multigpu_parity`/
  `multigpu_results` PASS（见顶部注）。
- **PENDING（仅真正未跑项；不宣称）**：大样本性能基线（G0）/GPU benchmark/GPU A-B、原生
  float `.so`、`CTPWA_ALLOC_LEDGER=1` 的 CUDA 构建、`test_memory_monitor`（~40 GB）、统一脚本
  新接入的集群端到端复验；另有 GPU 覆盖边界（`test_cpu_*` CPU-only、GPU 脚本外个别文件未在
  GPU 跑，CPU 已覆盖）与真机 JIT 泄漏（既有）。
- **正式签收**：由维护者确认；**本文件不代签**。G2C 的实现/CPU/单卡 GPU/A-B/benchmark 证据
  已齐备，但**正式签收仍待维护者**；G0 仍缺大样本性能基线/GPU benchmark/GPU A-B（真实多卡已由
  2×A100-40GB 验证，2026-12-20），G0/G1/G2A/G2B 签收边界不变，**不应写成“G2C 已签收”或
  “Phase 2 全部完成”**。G0/G1 缺口与 M1/M2 历史状态
  见 `ARCHITECTURE_REFACTOR_PLAN.md` 顶部与 `doc/architecture-m2-notes.md` §3.6/§4.4/§5。

---

## 9. Phase 2C 复审加固（v2.1 归档；2026-12-19；18 regions；session-69ecb397 复审意见）

> **归档说明**：本节记录 v2.1（代码 `6526b85` / 文档 `b1d3f1a`，18 regions）的实现与
> 门禁证据，保留为历史归档；**当前 v2.2 状态见 §10**（19 regions / turn-12 两项阻断修复 /
> 独立 AllocLedger 审计）。
>
> 背景：初版 Phase 2C（`ae56cd1`，§1–§8）通过 CPU/纯 host/单卡 GPU 门禁与 A-B/benchmark 后，
> 独立复审（session-69ecb397）结论为：G2A 可签收；G2B 剩 helper 内部 RAII；G2C 暂不具备
> 签收条件（3.1 计划外分配/第二套 chunk；3.2 `scan_runtime_cache` 不可靠/未记录；
> 3.3 JIT/env 可绕过；3.4 多卡 scratch 未入计划 + `SKIP_MEM_CHECK` 可绕过查询失败；另建议
> 6 类专项测试与关闭顺序）。
>
> 本轮按该意见完成实现与验证；**状态表述为“复审意见已实现并附证据，正式签收待维护者/
> 剩余硬件门禁”**，不写成已签收。§1–§8 的初版实现/门禁结论保留为历史记录；凡与本 §9
> 冲突处（15 regions、`scan_*` 未记录、`SKIP_MEM_CHECK` 语义、`keep_slamp` 等）以 §9 为准。

### 9.1 复审意见逐条关闭矩阵

| 复审项 | 复审意见摘要 | 本轮实现（文件/要点） | 测试 | 实测证据 | 残余边界 |
|---|---|---|---|---|---|
| G2B 残余 | `convertToLorentzVectors` helper 内部逐 GPU 裸分配，返回后才交给 RAII，构造途中异常泄漏 | `include/app/AppSupport.h`：`DeviceMomentaList` RAII；每次 `cudaMalloc` 成功后立即登记所有权（`out.ptrs[i] = d_momenta_i`），再做故障注入/拷贝，异常由局部析构释放；helper 返回 RAII 容器并接受计划字节 `planned_bytes_per_gpu` 做布局交叉校验；`ResultBuilder.cu` 持有并在直方图后 `reset` 释放 | `tests/test_device_leak.py::test_write_result_helper_exception_frees_partial_momenta`（`CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc`，`_alloc_ledger` live=0）；`test_device_leak.py` 9 passed | 单测 1 passed（4.95 s，build6）；build5 CPU 全量 `test_device_leak.py` 9 passed | G2B 正式签收仍待维护者；CUDA 默认构建未开 `CTPWA_ALLOC_LEDGER`（ledger live=0 在 CPU 验证；GPU 仅验证异常恢复/不崩溃，不称 GPU ledger 已验证） |
| G2C 3.1 | 并非所有实际分配和 chunk 都来自计划（写出全量缓冲、Gram 工作区/重建 free-memory 收窄、Hessian 按空闲显存定 chunk 与 `d_B/d_hessian_chunk`） | （a）写出：`include/output/WriteMemoryPlan.h`（纯 host 计划视图）+ `ResultBuilder.h/.cu` + `AnalysisWrite.cu`；`output_full` region 计划化全量结果/partial/四动量/干涉/上转 + misc；按计划字节分配并交叉校验布局，实测峰值写回 `output_full_peak_bytes_`；`writeResultWindowEvents` 改为 legacy 静态算术（不查显存）。（b）Gram：`ExecutionPlan.cu` 的 `gram_workspace` 公式；`PhspGram.cu`/`PhspGramBuild.cu` 删除 `query_device_memory`/`free/8` 收窄，chunk 只来自 `batch_events()`/`batch_cap`；工作缓冲改 `DevBuffer`/RAII；三入口报告每卡峰值；`include/fit/PhspChunk.h` 固化口径并单测。（c）Hessian：`ExecutionPolicy` 冻结 `hessian_segment/unified_chunk_events` 与 `hess_fast`；`FullHessianCtx`/`CouplingHessianCtx` 新字段；`ComputeHessian.cu` 删除 `free_mem/4` chunk 计算（`chunk_events==0` 回退 50000）；`HessianContrib.cu` chunk 由参数传入、权重/上转改 RAII 并回报峰值；`AmpGen::computeUnifiedHessian` 用冻结 `policy_.hessian_unified_chunk_events` 并逐窗口/块/remote/peer 回报峰值；`Full/CouplingHessian` 汇总 vv/peer/segment/unified/weights 瞬态峰值 | `tests/test_p2c_hardening.py`（`output_full_resident_under_forced_write_chunking`、`free_phsp_streaming_peaks_recorded`、`plan_new_fields_and_init_ledger_general`）；`tests/test_p2c_execution_plan.py`（WR/TRUTH/HESS/UH env override、free_phsp、eff2 NLL/Hessian/写结果）；`tests/test_m2_write_interf.py`（`output_full_peak_matches_plan_eff2_chunked`、`output_full_streaming_free_phsp_paths`、`write_full_output_buffers_planned_peak_and_legacy_window`）；`tests/cpu_backend/test_phsp_chunk.cpp` 26 checks；`tests/cpu_backend/test_fit_workspace_bytes.cpp` 109 checks；`test_fit_execution_plan` [3]/[4] | 见 §9.4：eff2 WR_BATCH=500 `output_full` 1,660,880/1,660,964；free_phsp 1,660,880/1,660,964；with_trans 1,981,024/1,981,180；simple 1,580,844/1,580,920；Gram simple 484,128/960,064、with_trans 2,881,152/5,762,304、eff2 960,128/1,920,256、free_phsp 1,920,256/1,920,256；Hessian eff2 3,440,592/3,445,008、with_trans 4,882,240/4,886,720、simple 2,000,168/2,004,392、free_phsp 248,416/260,672；cache2 扫全部可用 61 configs（a≤60,P≤25；`custom_p17` 按 16-param cap 预期拒绝）**0 超限** | `computeUnifiedHessian` 内部仍保留裸 `cudaMalloc/cudaFree`（chunk 与峰值已入计划/报告，未改成 RAII）；`gram_workspace` 为 resident/stream 包络（顺序子步骤按同时存活保守计）；Hessian 瞬态为分段上界报告口径（§9.6） |
| G2C 3.2 | `scan_runtime_cache` 不是可靠上界：fit runtime 同时建 batch+fit 上下文、`scan_ctxs` 按 active-GPU 数永久缓存多份、计划只按一份估算、SL scratch 未计、`scan_*` 未记录 | `Runtime.cu`：fit runtime 的 batch-scan 只保留**唯一** `scan_ctx`（懒建、`cap=fit_n_gpus`；所有 k≤cap 尾批复用；不再按 active-GPU 数建多份）；新增 6 个 `fitScan*BytesPerGpu()` 报告（SL 主表/aux/scratch、AmpCalc cache、reduce scratch 子集、runtime cache 合计）；`ExecutionPlan.cu` 的 `scan_runtime_cache` 按该唯一上下文计算并给出 breakdown；`scan_workspace` 按 `BatchIntegrals` workspace + primary `theta_dev`；`BatchIntegrals.h/.cu` 加 `workspace_peak_bytes` 报告、`ws_*` 改 `DevBuffer` RAII（无裸 cudaMalloc/cudaFree）；`AnalysisMethods.cu` 在 `refreshMemoryLedger` 记录 `scan_workspace`/`scan_runtime_cache`，`computeFileBatchIntegralsAtTheta` 用 scope-exit 合并本地峰值 + `theta_dev` | `test_p2c_hardening.py::test_free_phsp_streaming_peaks_recorded`、`test_tail_batch_scan_peaks_recorded`（777/1333）、`test_plan_new_fields_and_init_ledger_general`；`test_p2c_execution_plan.py::test_plan_free_phsp_streaming_and_write`、`test_ledger_refreshes_after_nll_hessian_write`；`test_batch_integrals_workspace_raii_and_peak_report_static`；`test_m2_boundaries.py` 第 19 项；C++ `test_fit_execution_plan` [3]/[4]（scan breakdown、2/3 卡 reduce scratch）；`test_fit_workspace_bytes` [4] | eff2 TRUTH_BATCH=777：`scan_workspace` 111,920/118,136（差=777×8 保守 weights）、`scan_runtime_cache` 2,309,512/19,841,588、`batch_a` 74,592/960,000；1333：191,984/202,648、3,234,696/19,841,588、127,968/960,000；free_phsp 流式 init：`batch_a` 960,000/960,000、`scan_runtime_cache` 14,455,944/15,360,388；重复调用峰值不变、verify 通过 | 真实多卡硬件的 scan 实际峰值未跑（仅纯 host fake 2/3 卡公式与 CPU 单卡）；`scan_runtime_cache` 计划按 `batch_a` 上界（覆盖 stream chunk）取保守值，actual 通常明显小于 planned；CPU `getFitFractions` 重复调用有 ~1e-12 漂移（既有 OMP atomicAdd，§9.6） |
| G2C 3.3 | JIT fail-fast 可在构造后绕过；其它影响预算的 env 在后续求值时懒读，计划漂移 | 新增 `include/runtime/ExecutionPolicy.h`（纯 host）；`buildFitExecutionPlan` 入口一次冻结 env 进 `fit.policy`（Hessian chunks 按已知样本总事件数封顶）；`RuntimeContext` 构造在 `addBlock` 前 `amp_calc.applyExecutionPolicy(policy)`、cas 构造后 `setSlBatchBytes(policy.sl_batch_bytes)`；`AmpGen.cu` 执行路径改成员（`jit_enabled_`/`prop6_enabled_`/`kin_enabled_`/`static_enabled_`/`keep_slamp_`/`ad_enabled_`/`lift_enabled_`/`lift_grad_enabled_`/`bwr_spec_enabled_`/`sl_batch_bytes_`/`policy_`）不再 getenv；Full/CouplingHessian 用 ctx 冻结 chunk/fast；`AmpCalc::computeUnifiedHessian`/`HessianContrib`/`ComputeHessian` 不再读 chunk env/查空闲显存；`AmpCalc`/`AmpCasDecay` 独立构造保留一次 env 快照默认（旧测试/独立路径），Runtime 用 plan 覆盖；`AmpProgram::early_static_sl_release_` 在程序构建时确定；`keep_slamp` 仅 env-only | `test_p2c_hardening.py::test_env_freeze_after_construction`（构造后设 JIT/NO_KIN/NO_STATIC/NO_PROP6/SL_BATCH_MB/UH_CHUNK/HESS_CHUNK/KEEP_SLAMP，plan 不变、NLL/Hessian 数值不变、ledger verify 通过）、`test_jit_enabled_before_construction_fails_fast`；`test_p2c_execution_plan.py::test_hessian_chunk_env_overrides_reflected_in_plan_policy_and_ledger`、`test_env_chunk_overrides_reflected_in_plan_and_write`；C++ `test_fit_execution_plan` [6]/[6b]/[7]；`test_fit_workspace_bytes` [6] | build6 复测 eff2（构造时 HESS=1234/UH=2345，随后把 8 个开关改为 JIT=1/NO_KIN=1/NO_STATIC=1/NO_PROP6=1/SL_BATCH_MB=1/UH_CHUNK=1/HESS_CHUNK=1/KEEP_SLAMP=1）：`plan1 == plan0` 为 True、Hessian `allclose` True、policy.jit=False、keepSlamp=False、chunk 仍 1234/2345、ledger verified；`CTPWA_JIT=1` 构造前 fail-fast 通过 | `JITCustom::jitEnabled()`/`jitCompileBlock` 静态自门控保留（直接调用 JITCustom 的非 AmpCalc 路径仍读 env；analysis/fit 路径由 policy 冻结且 JIT 未入账）；纯诊断 env（PROF/MEMPROBE/UH_PROBE/JIT_DEBUG/ABLATE/DUMP/PLAN_DUMP/HESS_CHECK 等）仍按需读取；`AmpCasDecay`/`AmpCalc` 独立构造各读一次 env 作默认（构造后修改不再生效） |
| G2C 3.4 | 多卡归约 scratch 未完整入计划；`CTPWA_SKIP_MEM_CHECK` 可放行容量查询失败 | （a）`ExecutionPlan.cu`：`runtime_cache` 在 primary&&n_gpus>1&&n_theta>0 时 +`n_theta*8`（`d_grad_per_gpu_` reduce scratch）；`nll_workspace` 在 primary&&n_gpus>1 时计入 `3*na*cpx` reduce scratch（`d_P_part`/`d_grad_per_gpu`/`d_grad_bkg_per_gpu` 的 MultiGpuStorage reduce scratch），连同 primary 专属持久项与 `d_grad_res`，等布局下比非 primary 多 `5*na*cpx+16*na+16+n_theta*8`；`scan_runtime_cache` 同口径含 reduce scratch 并暴露 `scan_reduce_scratch_bytes` 子集；`gram_workspace` peer = resident `nAmp²*16` / stream `2*nAmp²*16`（仅 gram_device）；`hessian_transient` 含 vv peer、remote 输出缓冲、unified peer scratch。（b）`DeviceManager`：`CapacityResult` 新增 `capacity_known`/`skip_allowed` 与 `capacity_skip_allowed()`；`checkCapacity(plan)`/`evaluate_plan_capacity` 在查询失败/不可用/缺设备/无设备/`free==0` 时置 `capacity_known=false, skip_allowed=false`；`Initialize.cu` FAIL 分支仅当 `skip_requested && cap.capacity_known && cap.skip_allowed && capacity_skip_allowed(cap)` 才跳过；否则显式抛错，提示 SKIP 不能绕过 query failure/未知 | C++ `test_fit_execution_plan` [4]（2/3 卡公式、等布局 primary 差、Gram peer、Hessian peer/remote）、[8]（fake OK/WARN/known-insufficient/query-fail/`free==0`/unavailable/missing/no-devices/mixed 2 卡）；`test_fit_workspace_bytes` [4]/[5]；`test_p2c_hardening.py::test_skip_mem_check_only_allows_known_insufficient_capacity_static`、`test_skip_mem_check_env_does_not_mask_missing_device_static_and_behavior`；`test_m2_boundaries.py` 第 19 项；`test_p2c_execution_plan.py::test_b3_device_manager_plan_precheck_no_total_memory_fallback` | C++ `test_fit_execution_plan` all passed（含 2/3 卡与 skip fake）；`test_fit_workspace_bytes` 109 checks；静态断言 `capacity_known`/`skip_allowed`/`capacity_skip_allowed` 与 SKIP 不能绕过 query failure 通过 | 真实多卡硬件未跑（只验证计划公式与 fake 设备）；`SKIP_MEM_CHECK` 仅静态/正常路径覆盖，真实 OOM 跳过路径未在 GPU 上验证 |
| 建议 6 专项测试 | ① `N_phsp > chunk`；② 流式 hybrid 多副本；③ 不同尾批共存；④ helper 构造途中异常；⑤ 构造后改 env；⑥ 多卡 scratch / skip fake query | 新增/更新测试见 §9.5；② 的 CPU double 与 GPU hybrid（4 配置 actual≤planned，§9.4.5）均已覆盖 | `tests/test_p2c_hardening.py`（11 tests）、`test_p2c_execution_plan.py`（16 tests）、`test_m2_write_interf.py`（14 tests，含 2 个 output_full 计划项）、`test_m2_boundaries.py`（19 tests）、`test_device_leak.py`（9 tests，含 helper 异常）；C++ 三件套 | 见 §9.4/§9.5 | 真实多卡硬件/多卡尾批实际未跑（仅 C++ fake 2/3 卡公式）；GPU 上真实 OOM 跳过路径未验证（仅 fake/静态/正常路径） |

### 9.2 ExecutionPolicy 冻结清单与映射（v2.1）

`include/runtime/ExecutionPolicy.h`（纯 host，只依赖标准库）定义
`ExecutionPolicy{jit, prop6, kin, static_factors, keep_slamp, ad, lift, lift_grad,
bwr_spec, hess_fast, sl_batch_bytes, hessian_segment_chunk_events,
hessian_unified_chunk_events}`。

**冻结时机与消费路径**：

- `buildFitExecutionPlan` 在入口调用 `executionPolicyFromEnv(max_known_sample_events)`
  **一次**，结果存入 `FitExecutionPlan::policy`（并镜像 `fit.hessian_*_chunk_events` 与
  每卡 `GpuMemoryPlan::hessian_*_chunk_events`）；之后的计划公式与所有 consumer 只读该值。
- `AmplitudeRuntime` 持有 plan 快照并传递 `policy` 给所有 `RuntimeContext`；`RuntimeContext`
  构造时在 `addBlock` **之前**调用 `AmpCalc::applyExecutionPolicy(policy)`，在 cas 创建后调用
  `AmpCasDecay::setSlBatchBytes(policy.sl_batch_bytes)`。`AmpCalc` / `AmpCasDecay` 独立构造
  （旧测试/非 Runtime 路径）仍从 env 冻结一次默认值，Runtime 路径覆盖之。
- `AmpProgram::early_static_sl_release_` 在程序构建时确定（`CTPWA_KEEP_SLAMP` 未设置且无
  trans 约束）；计划/运行期再以 `early_sl_release =
  program.earlyStaticSLReleaseEnabled() && !policy.keep_slamp` 组合，构造后改 env 不再改变它。
- 纯诊断/调试 env（`CTPWA_PROF`、`CTPWA_MEMPROBE`、`CTPWA_UH_PROBE`、`CTPWA_JIT_DEBUG`、
  `CTPWA_HESS_CHECK`、`CTPWA_ABLATE`、`CTPWA_DUMP_*`、`CTPWA_PLAN_DUMP`、`CTPWA_GRAD_DEBUG`、
  `CTPWA_STATIC_DEBUG`、`CTPWA_FD_*`、`CTPWA_POL_MODE` 等）保留按需读取，不参与计划/预算。

| 环境变量 | policy 字段 | 映射/默认（与旧行为一致） | 冻结后 consumer / 影响 |
|---|---|---|---|
| `CTPWA_JIT` / `CTPWA_NO_JIT` | `jit` | `CTPWA_JIT=1` 且 `CTPWA_NO_JIT!=1` → true；默认 false | `buildFitExecutionPlan` 在 `policy.jit=true` 时显式 fail-fast（JIT 未入账）；`AmpCalc::jit_enabled_`/`jit_hessian_enabled_`（`CTPWA_JIT_HESSIAN` 只在 `jit=true` 时生效）；`JITCustom::jitEnabled()` 静态自门控保留（§9.6） |
| `CTPWA_NO_PROP6` | `prop6` | 变量存在 → false；默认 true | `AmpCalc::prop6_enabled_`；`runtime_cache` 中 prop6 每事件项；`AmpGen` 执行分支 |
| `CTPWA_NO_KIN` | `kin` | 变量存在 → false；默认 true | `AmpCalc::kin_enabled_`；`runtime_cache` 中 kin 项 |
| `CTPWA_NO_STATIC` | `static_factors` | 变量存在 → false；默认 true | `AmpCalc::static_enabled_`；`runtime_cache` 中 static 项 |
| `CTPWA_KEEP_SLAMP` | `keep_slamp` | 变量存在 → true；默认 false；**仅 env-only**，trans/var_equal 不置它 | `AmpCalc::keep_slamp_`：`releaseStaticCasData()` 跳过静态 SL 释放；计划 `early_sl_release` 取 `program.earlyStaticSLReleaseEnabled() && !keep_slamp`；`sl_table_peak` 预算相应取全表 |
| `CTPWA_AD` | `ad` | 变量存在且首字符 `'0'` → false；默认 true | `AmpCalc::ad_enabled_`（`addBlock` 的 AD 路径） |
| `CTPWA_NO_LIFT` | `lift` | 变量存在且首字符 `'1'` → false；默认 true | `AmpCalc::lift_enabled_`（`addBlock` aux2 lift） |
| `CTPWA_LIFT_GRAD` | `lift_grad` | 变量存在且首字符 `'1'` → true；默认 false | `AmpCalc::lift_grad_enabled_` |
| `CTPWA_NO_BWR_SPEC` | `bwr_spec` | 变量存在 → false；默认 true | `AmpCalc::bwr_spec_enabled_`；`computeUnifiedHessian` 的 BWR special 路径 |
| `CTPWA_HESS_FAST` | `hess_fast` | CPU 构建恒 true；GPU：未设置或 `atoi!=0` → true | `FullHessianCtx`/`CouplingHessianCtx::hessian_fast`；`hessian_segment_*` 公式按 fast/fallback 取 max |
| `CTPWA_SL_BATCH_MB` | `sl_batch_bytes` | `>0` → `MB<<20`；默认 2 GiB | `AmpCasDecay::setSlBatchBytes`；`computeSLAmps` 批次；`sl_scratch_peak`/`scan_sl_scratch` 公式 |
| `CTPWA_HESS_CHUNK` | `hessian_segment_chunk_events` | `>0` 覆盖；否则 `min(50000, max(1, max_known_sample_events))` | 计划 chunk 字段；`FullHessianCtx`/`CouplingHessianCtx`；`hessianSegmentContrib`/`computeDataHessianContrib*` chunk |
| `CTPWA_UH_CHUNK` | `hessian_unified_chunk_events` | `>0` 覆盖；否则 `min(150000, max(1, max_known_sample_events))` | 计划 chunk 字段；`FullHessianCtx`/`CouplingHessianCtx`；`AmpCalc::computeUnifiedHessian` 事件窗口 |

补充：

- 上述执行开关在 `AmpGen.cu`/`ComputeHessian.cu`/`HessianContrib.cu`/`PhspGram*.cu` 执行路径中
  不再 `getenv`（`AmpGen` 仅保留 `CTPWA_POL_MODE` 调试分派、`CTPWA_SL_BATCH_MB` 的独立构造
  默认快照、`CTPWA_JIT_HESSIAN` 的构造期一次读取；其它为纯诊断）。
- `CTPWA_WR_BATCH`/`CTPWA_TRUTH_BATCH` 不在 `ExecutionPolicy` 内，但同样在 `buildFitExecutionPlan`
  入口读取一次并写入 `write_result_batch_events`/`batch_scan_events`；`phsp_gram_batch_events`/
  `phsp_stream_batch_events` 由公式派生（不读 env）；`CTPWA_HESS_CHUNK`/`CTPWA_UH_CHUNK`
  默认值按 `max_known_sample_events = max(Σphsp, Σdata, Σbkg)` 封顶（未知时为默认上限）；
  显式 `>0` 覆盖优先。
- **`keep_slamp`/`trans`/`var_equal` 规则（v2.1 对齐旧行为）**：
  - `keep_slamp` 只来自 `CTPWA_KEEP_SLAMP`（env-only）；`trans`/`var_equal` 不置
    `keep_slamp`，所以 trans 配置的 `policy.keepSlamp=false`、`earlySlRelease=false`。
  - `AmpProgram::early_static_sl_release_` 只在有 `trans` 约束时置 false（`var_equal` 存在独立
    字段、不进 `getConstraints()`），因此 **`var_equal`-only 配置的 early 保持旧行为**
    （true）；`constraints_equal.yml` 在 C++ 计划测试中核验 `keep_slamp=false`、峰值不变。
  - trans 的 `early=false` 只关闭“逐 JP 早释放”；`Initialize` 末尾仍调用
    `releaseStaticCasData()`，按 `nFree>0`/conjugate 规则保留自由链、释放固定链；只有
    `CTPWA_KEEP_SLAMP` 存在时才整体跳过释放。
- **构造后 env 修改**：`test_env_freeze_after_construction` 覆盖 JIT/NO_KIN/NO_STATIC/
  NO_PROP6/SL_BATCH_MB/UH_CHUNK/HESS_CHUNK/KEEP_SLAMP 八项，`plan` 完全不变、NLL/Hessian
  数值不变、ledger verify 通过；`CTPWA_JIT=1` 构造前仍 fail-fast。`CTPWA_WR_BATCH`/
  `CTPWA_TRUTH_BATCH` 也在构造期冻结（构造后改 env 不改变 plan；旧“调用时读 env”行为已变）。

### 9.3 ExecutionPlan v2.1：18 regions、exact/budget 与 ledger 记录规则

`FitExecutionPlan::per_gpu[g].regions` 固定 **18 项**、顺序固定（`GpuMemoryPlan` 注释与
`FitExecutionPlan::validate()` 校验）；**仅 `resident_a` 为 exact，其余 17 项为 budget**。
v2.1 新增 `hessian_transient`/`output_full`/`gram_workspace`，并把 `scan_workspace`/
`scan_runtime_cache` 由“未记录”改为实际峰值入账。

| # | region | exact | 公式/口径（`ExecutionPlan.cu` 唯一计算） | ledger recorded 规则（v2.1） |
|---|---|---|---|---|
| 1 | `resident_a` | **是** | `amp_offsets[g].back() * amp_elem_bytes`（float2=8B，double/CPU=16B） | 分配后记录；`verify` 要求已记录且 `actual == planned` |
| 2 | `sl_table_peak` | 否 | `n_resident * n_polar * sl_peak_rows * 16B`；`sl_peak_rows` 由 chain×JP 的 `nSL*nSigma` 与 early/keep 规则决定（`early = program.earlyStaticSLReleaseEnabled() && !policy.keep_slamp`；early=false 或 keep_slamp 时全表） | runtime `fitSlTablePeakBytesPerGpu()`；init 后记录 |
| 3 | `sl_table_aux` | 否 | cas 辅助缓冲上界（σ 动量数组 + decayNodes/slComb/polMap 等；cas 释放后仅保留 σ=0，预算取全量上界） | runtime `fitCasAuxPeakBytesPerGpu()`；init 后记录（实际略小于计划） |
| 4 | `sl_scratch_peak` | 否 | `max_cas(min(nEv, SL 批上限) * scratch_per_sl * 16 + 3*nNodes*4)`；批上限来自 `policy.sl_batch_bytes` | runtime `fitSlScratchPeakBytesPerGpu()`；init 后记录 |
| 5 | `runtime_cache` | 否 | `ampcalc_cache_for_gpu`（block metadata/AST aux、maps、AD desc、offset cache、params/grad per GPU；`n_theta>0` 时逐事件 dF+d_T+prop6+kin+static，开关按冻结 policy；primary&&n_gpus>1&&n_theta>0 另 +`n_theta*8` reduce scratch） | runtime `fitAmpCalcCacheBytesPerGpu()`；随 NLL/reCompute 更新峰值 |
| 6 | `nll_workspace` | 否 | `nll_workspace_for_gpu`（NLL 持久+scratch；primary 专属项；`n_gpus>1` 另计 `3*na*cpx` MultiGpuStorage reduce scratch + `n_theta*8`；`n_theta>0` 非流式含 d_P_part/d_w/d_S 等） | `nll_ws_->totalBytesPerGpu()`；init 记 0（未建），NLL 后记录 |
| 7 | `hessian_workspace` | 否 | `hessian_workspace_bytes(n_amp,n_theta)`（仅 primary；P=n_theta） | `hess_ws_->totalBytes()`；primary 记录，其余 0 |
| 8 | `hessian_transient`（新） | 否 | `max(segment, unified)`：`segment = vv_total + upcast + max(fast,fallback) + weights + misc`，`vv_total=(primary?2:1)*((2*ext)^2*8)`，`misc=4096+2*ext*16+(2a+P)^2*8`；`unified(P>0) = max(db_call, phsp_call) + 4096+ext*40+(2a+P)^2*8+P²*8+peer_scratch`；`db_call` 含 db 权重 `(n_data+n_bkg)*8`；remote 含 `2*P²*8+(4aP+P+2a)*8+16`；`peer_scratch(primary&&n_gpus>1)=max(P²,2aP,2a,P,1)*8`；P=0 时 unified 为 0；`ext=a+P` | `FullHessianCtx`/`CouplingHessianCtx::hessian_transient_peak`（max 累计；含 vv/peer/segment/unified/remote/weights）；init 0，getHessian/computeCouplingHessian 后记录 |
| 9 | `output_workspace` | 否 | `chunk=min(max(write_result_batch_events, phsp_stream_batch_events), n_phsp)`；amp upcast + total + partial + interf 最坏 pair | `out_ws_[g]->bytes()`；init 0，写出后记录 |
| 10 | `output_full`（新） | 否 | 每卡 `full = max(result_final+result_partial+momenta, interf_total+interf_partial+pairs+upcast) + misc`；`result_final=n_phsp*8`；`result_partial=n_phsp*n_partials*8`；`momenta=(nPhsp+nData+nBkg)*n_config_particles*32`；`interf_*` 按 `n_phsp`/`n_partials`/`npairs_max=npart*(npart-1)/2`；`interf_upcast=(float_amps&&!native_float_so)?n_phsp*n_polar*n_amp*16:0`；`misc=npart*8+npairs*4+namp*32+80` | writeResult 由 ResultBuilder 上报（结果+partial+momenta+实际 misc），writeInterfResult resident 由 AnalysisWrite 上报（interf 大缓冲+实际 misc）并取 max；init 0；streaming writeInterfResult 不分配全量缓冲，不更新 |
| 11 | `batch_a` | 否 | `max(ceil(batch_scan_events/n_gpus), min(phsp_stream_batch_events, n_phsp[g]), 1) * n_polar * n_amp * elem_bytes` | `batch_a_peak_bytes_`；init 0；每次 batch 求值取 max（含流式 Gram 初始化） |
| 12 | `scan_workspace` | 否 | `batch_scan_events*(n_polar*cpx + n_polar*n_amp*cpx + (float_amps&&!native_float_so?n_polar*n_amp*16:0) + 8) + (primary?n_theta*8:0)`（`ws_weights` 为保守项） | `scan_workspace_peak_bytes_`：BatchIntegrals 每卡实际 ws + primary `theta_dev`，scope-exit 合并取 max；init 0；无 scan 路径记录 0 |
| 13 | `scan_runtime_cache` | 否 | 唯一 batch-scan 上下文（n_gpus）上界：`ampcalc_cache_for_gpu(nEv=batch_a_events_gpu,n_gpus) + batch_a_events_gpu*n_polar*n_sl_full_rows*16 + cas_aux_for_gpu + sl_scratch_peak_for_gpu`；breakdown 字段：`scan_ampcalc_cache`/`scan_sl_peak`/`scan_sl_aux`/`scan_sl_scratch`；`scan_reduce_scratch` 是 ampcalc 的子集（primary&&n_gpus>1 时 `n_theta*8`） | `runtime_->fitScanRuntimeCacheBytesPerGpu()`；无 scan context 时记 0 向量；流式 init 经 `evaluateBatchStorage` 建唯一 context 后 >0；resident init 0 |
| 14 | `gram` | 否 | `n_amp²*16`，仅 `gram_device` | state 实际字节；gram_device 记录 actual==planned，其余 0 |
| 15 | `gram_double` | 否 | 流式 `n_amp²*16`，仅 `gram_device`；非流式 0 | state 实际字节；同上 |
| 16 | `gram_workspace`（新） | 否 | `max(resident, stream)`：resident `min(phsp_gram_batch_events,n_phsp)*n_polar*n_amp*16 + n_amp²*16 + (n_amp==1?2*256*8:0) + (gram_device?n_amp²*16:0)`；stream `upcast + scaled + m_c + batch_d + m_d + peer`，`upcast=(float_amps&&!native_float_so)?chunk*n_polar*n_amp*16:0`，`chunk=min(phsp_stream_batch_events,n_phsp)`，`peer(gram_device)=2*n_amp²*16`；批 A 表归 `batch_a` | `PhspGram*` 输出参数（init 与 rebuild 取 max）；活动卡上报模式包络（resident→resident 项；streaming→stream 项）≤ planned；init 后即记录 |
| 17 | `input_weights` | 否 | `Σ events[g][*] * 8B`（全样本保守上界） | EventData 实际权重数组字节（无权重指针则 0；按权重是否存在逐项累加）；init 后记录 |
| 18 | `theta` | 否 | `n_theta*8B`，仅 primary | state θ 逻辑字节（primary 记录，其余 0） |

**Ledger 对账协议（`MemoryLedger`，与初版一致但分析层记录全部 18 项）**：

- `reset(plan)` 按 `(device, region)` 展开 18 行；重复 region 抛错。`record(region, device,
  actual)` 未声明的 `(region,device)` 抛错；重复 record 以最后一次为准。
- `verify()`：exact 区域必须已记录且 `actual == planned`；budget 区域若已记录要求
  `actual <= planned`；未记录 budget 跳过（通用协议保留；analysis 路径已记录全部 18 项）；
  未记录 exact 抛错；不满足时报 region/device/planned/actual。
- `analysis` 在 `Initialize` 末尾、`getNLL`/`getHessian`/`reCalcAmp`/
  `computeFileBatchIntegrals`（getFitFractions/efficiency 等）/`computeMatrixErrors`/
  `writeResult`/`writeInterfResult`/`computeCouplingHessian` 后刷新并 `verify()`；
  `_memory_ledger()` 返回前强制 `verify()`；`release()` 清空 plan/ledger 与峰值向量。
- **init 后 18 项全部有记录**：未用路径记 0（`output_full`/`hessian_transient`/`scan_workspace`
  在写出/Hessian/批扫描前为 0；resident 配置的 `scan_runtime_cache`/`batch_a` 为 0；
  非 primary 的 `theta`/`hessian_workspace`、非 gram_device 的 `gram`/`gram_double` 为 0），
  `0 <= budget` 恒成立；`resident_a` 必须 `actual == planned > 0`。
- 语义：`gram`/`gram_double` 实际==计划，但仍是 budget 区域；**唯一 exact 仍为 `resident_a`**。
- `_fit_plan()` 镜像新增字段与 policy/breakdown（内部/不稳定，不进入稳定公共 API）。

### 9.4 实际 vs 计划证据（CPU double、单卡、build6 复测）

> 口径：`actual/planned`（字节/字节）；`actual` 来自 `_memory_ledger()`（返回前强制 `verify()`），
> `planned` 来自 `_fit_plan()`；除非注明，均为 build6（`_cpu.so` `b769b71-dirty /
> 2026-12-19T03:04:09Z`，CPU double，1 GPU）在 `tests/configs/{simple,with_trans,eff2,free_phsp}.yml`
> 上的实测。`cache2` 的 61-config Hessian 扫描在 11:02 `+P²*8` 小修前完成（见 9.4.4）。

#### 9.4.1 init 后（18 项全部记录；未用路径 0）

| region（actual/planned） | simple | with_trans | eff2 | free_phsp（streaming） |
|---|---|---|---|---|
| `resident_a`（exact） | 532,800 / 532,800 | 3,196,800 / 3,196,800 | 1,065,600 / 1,065,600 | 105,600 / 105,600 |
| `sl_table_peak` | 532,800 / 532,800 | 1,598,400 / 1,598,400 | 532,800 / 532,800 | 52,800 / 52,800 |
| `sl_table_aux` | 1,776,160 / 1,776,172 | 5,328,480 / 5,328,516 | 1,776,160 / 1,776,172 | 176,160 / 176,172 |
| `sl_scratch_peak` | 12,609,624 / 12,609,624 | 12,609,624 / 12,609,624 | 12,609,624 / 12,609,624 | 1,249,624 / 1,249,624 |
| `runtime_cache` | 507,880 / 3,447,112 | 3,132,816 / 13,221,504 | 1,015,760 / 6,894,192 | 1,015,760 / 1,920,192 |
| `nll_workspace` | 0 / 1,540,992 | 0 / 1,541,648 | 0 / 1,541,136 | 0 / 48,256 |
| `hessian_workspace` | 0 / 240 | 0 / 1,512 | 0 / 712 | 0 / 80 |
| `hessian_transient` | 0 / 2,004,392 | 0 / 4,886,720 | 0 / 3,445,008 | 0 / 260,672 |
| `output_workspace` | 0 / 160,000 | 0 / 1,760,000 | 0 / 320,000 | 0 / 320,000 |
| `output_full` | 0 / 1,580,920 | 0 / 1,981,180 | 0 / 1,660,964 | 0 / 1,660,964 |
| `batch_a` | 0 / 480,000 | 0 / 2,880,000 | 0 / 960,000 | **960,000 / 960,000** |
| `scan_workspace` | 0 / 1,040,016 | 0 / 3,440,032 | 0 / 1,520,032 | 0 / 1,520,000 |
| `scan_runtime_cache` | 0 / 16,640,908 | 0 / 30,082,844 | 0 / 19,841,588 | **14,455,944 / 15,360,388** |
| `gram` | 16 / 16 | 576 / 576 | 64 / 64 | 64 / 64 |
| `gram_double` | 0 / 0 | 0 / 0 | 0 / 0 | 64 / 64 |
| `gram_workspace` | 484,128 / 960,064 | 2,881,152 / 5,762,304 | 960,128 / 1,920,256 | **1,920,256 / 1,920,256** |
| `input_weights` | 0 / 88,800 | 0 / 88,800 | 0 / 88,800 | 0 / 88,800 |
| `theta` | 16 / 16 | 32 / 32 | 32 / 32 | 0 / 0 |

说明：resident 配置的 `gram_workspace` 实际为 resident 包络（计划取 `max(resident,stream)`，
故 actual 约为 planned 一半）；free_phsp 流式实际等于 stream 包络（也是计划 max）；
`free_phsp` 初始化即经 `evaluateBatchStorage` 构建流式 Gram，所以 `batch_a` 与
`scan_runtime_cache` 在 init 后已 >0（resident 配置为 0）；`input_weights` 计划按全样本
保守计，这些配置无权重数组，故 actual=0；`sl_table_aux` 计划略高于实际（保守对齐/上界）。

#### 9.4.2 关键操作后的峰值（actual/planned）

| 配置/操作 | nll_workspace | runtime_cache | hessian_workspace | hessian_transient | output_full | output_workspace |
|---|---|---|---|---|---|---|
| simple：NLL | 1,060,896 / 1,540,992 | 2,284,248 / 3,447,112 | — | — | — | — |
| simple：Hessian | — | — | 216 / 240 | 2,000,168 / 2,004,392 | — | — |
| simple：writeResult | — | — | — | — | 1,580,844 / 1,580,920 | 160,000 / 160,000 |
| with_trans：NLL | 1,061,232 / 1,541,648 | 8,461,800 / 13,221,504 | — | — | — | — |
| with_trans：Hessian | — | — | 1,368 / 1,512 | 4,882,240 / 4,886,720 | — | — |
| with_trans：writeResult | — | — | — | — | 1,981,024 / 1,981,180 | 560,000 / 1,760,000 |
| eff2：NLL | 1,060,976 / 1,541,136 | 4,568,464 / 6,894,192 | — | — | — | — |
| eff2：Hessian | — | — | 664 / 712 | 3,440,592 / 3,445,008 | — | — |
| free_phsp：NLL | 48,144 / 48,256 | 1,015,760 / 1,920,192 | — | — | — | — |
| free_phsp：writeResult | — | — | 80 / 80 | 248,416 / 260,672 | 1,660,880 / 1,660,964 | 240,000 / 320,000 |
| free_phsp：writeInterfResult | — | — | 80 / 80 | 248,416 / 260,672 | 1,660,880 / 1,660,964（高水位不变） | 320,000 / 320,000 |

说明：free_phsp 的 `writeInterfResult` 走 streaming 分支，只分配 chunk 级 `OutputWorkspace`
（total+partial+1 pair），不分配全量缓冲，故 `output_full` 保持 writeResult 的高水位；若只调用
streaming `writeInterfResult`，`output_full` 保持 0（`test_output_full_streaming_free_phsp_paths`
覆盖）。simple/with_trans/eff2 的 `writeResult` 均按计划全量分配（与 chunk 无关）。

#### 9.4.3 计划化 chunk / 尾批 / env 冻结证据

- **`N_phsp > chunk`（eff2 + `CTPWA_WR_BATCH=500`，N_phsp=10000）**：plan
  `writeResultBatchEvents=500`；writeResult 后 `output_full` **1,660,880 / 1,660,964**、
  `output_workspace` **12,000 / 320,000**（500 事件 chunk）；writeInterfResult resident
  后 `output_full` 高水位仍 **1,660,880**（其 interf 分支实际 < result 分支）、
  `output_workspace` 仍 12,000；ledger verify 通过。`test_p2c_hardening::test_output_full_resident_under_forced_write_chunking`
  与 `test_m2_write_interf::test_output_full_peak_matches_plan_eff2_chunked` 还逐字节核对
  `actual = result_final + result_partial + momenta + writeResultObservedMisc`。
- **尾批 scan（eff2 + `CTPWA_TRUTH_BATCH=777/1333`）**：
  - 777：`scan_workspace` **111,920 / 118,136**（计划含保守 `ws_weights=chunk*8`，差 6,216）、
    `scan_runtime_cache` **2,309,512 / 19,841,588**、`batch_a` **74,592 / 960,000**；
  - 1333：`scan_workspace` **191,984 / 202,648**（差 10,664）、`scan_runtime_cache`
    **3,234,696 / 19,841,588**、`batch_a` **127,968 / 960,000**；
  - 重复 `getFitFractions` 峰值保持 max（不增长、不下降），verify 通过；
    `getFitFractions` 重复调用 maxdiff **1.271e-12**（777）/ **1.034e-12**（1333），属既有
    OMP atomicAdd 归约级漂移（见 §9.6）。
- **chunk override（构造期 env）**：eff2 `WR_BATCH=1234`、`TRUTH_BATCH=321` →
  plan `writeResultBatchEvents=1234`、`batchScanEvents=321`；writeResult 后
  `output_workspace` **29,616**（1234×(8+2×8)）/320,000、`output_full` 1,660,880/1,660,964；
  `scan_workspace` plan 48,824。eff2 `HESS_CHUNK=1234`/`UH_CHUNK=2345` → plan 字段与 policy
  均 1234/2345；Hessian 后 `hessian_transient` **807,272 / 811,688**（build6；cache2
  早先 `+P²*8` 前为 811,560，差 128）。
- **env 冻结**：eff2 构造后把 `CTPWA_JIT=1`、`CTPWA_NO_KIN=1`、`CTPWA_NO_STATIC=1`、
  `CTPWA_NO_PROP6=1`、`CTPWA_SL_BATCH_MB=1`、`CTPWA_UH_CHUNK=1`、`CTPWA_HESS_CHUNK=1`、
  `CTPWA_KEEP_SLAMP=1` 全部设置：`_fit_plan()` 前后完全相等、policy 仍 jit=false /
  keepSlamp=false、Hessian 与冻结前 `allclose`（数值不变）、hessian chunk 仍 1234/2345、
  ledger verify 通过；`CTPWA_JIT=1` 构造前构造直接抛错（`test_jit_enabled_before_construction_fails_fast`）。

#### 9.4.4 Hessian 覆盖（61 configs 扫描 + build6 复核）

- **p2c-cache2 汇报的扫描**：全部可用 configs（`a≤60, P≤25`，共 **61 个**；`custom_p17`
  按 16-param cap 预期拒绝）运行 `getHessian`，比较 `hessian_transient actual <= planned`，
  **0 超限**。示例（扫描时口径，`+P²*8` 前）：eff2 3,440,592/3,444,880；
  with_trans 4,882,240/4,886,592；nested_free 1,168,208/3,553,792；
  with_deep_trans 1,616,832/12,325,184；free_phsp 248,416/260,672。
- **build6（11:02 `+P²*8` 小修后）复核**：eff2 3,440,592/**3,445,008**（+128）；
  with_trans 4,882,240/**4,886,720**（+128）；free_phsp 248,416/260,672（P=0 不变）；
  nested_free 1,168,208/3,553,792（segment 主导，不变）；with_deep_trans
  1,616,832/12,325,184（P=0，不变）；eff2 + HESS/UH=1234/2345 → 807,272/**811,688**。
  结论：最终 `+P²*8` 只会放宽 P>0 的 unified 预算，61-config 扫描的 0 超限结论保持；
  极端 P 的余量由 `P²*8`（`res_hess`）与 `(2a+P)²*8`（输出张量）项封口（§9.6）。

#### 9.4.5 GPU hybrid 实际峰值（单卡 RTX 5060 8GB，CUDA build6）

> 口径：CUDA double `.so` 的 hybrid 档（`floatAmps=True`，A 存 float2、上转 double；
> `_cuda.so` `b769b71-dirty / 2026-12-19T03:04:53Z`）。由 `build/p2c_gpu_peak_evidence2.log`
> 与 `build/p2c_gpu_peak_evidence.log` 记录，均为 `actual/planned`（字节）；所有路径
> `_memory_ledger()` verify 通过、**0 超限**。`simple` 只有 1 个 partial，`writeInterfResult`
> 无合法 pair（[0,1] 越界），故 simple 无 interf 项；其余三配置覆盖 writeResult 与
> writeInterfResult。

| 配置（hybrid） | Gram `gram_workspace` | Hessian `hessian_transient` | `output_full`（writeResult / writeInterf） | `output_workspace` | `scan_workspace` | `scan_runtime_cache` |
|---|---|---|---|---|---|---|
| simple（floatAmps=True，42.25 MB） | 484,128 / 1,440,064 | 2,480,168 / 2,484,392 | 1,580,844 / 1,580,920（interf 不适用） | 640,000 / 640,000 | 0 / 1,520,016 | 0 / 16,640,908 |
| with_trans（94.43 MB） | 2,881,152 / 8,642,304 | 7,762,240 / 7,766,720 | 1,981,024 / 4,640,380；**interf 4,640,228 / 4,640,380** | 3,440,000 / 4,640,000 | 0 / 6,320,032 | 0 / 30,082,844 |
| eff2（53.88 MB） | 960,128 / 2,880,256 | 4,400,592 / 4,405,008 | 1,660,880 / 1,660,964（write 与 interf 同高水位） | 1,200,000 / 1,280,000 | 2,400,032 / 2,480,032 | 17,656,584 / 19,841,588 |
| free_phsp（26.76 MB，streaming） | **2,880,256 / 2,880,256（=plan）** | 344,416 / 356,672 | write 1,660,880 / 1,660,964；streaming interf 同高水位 | write 1,200,000 / 1,280,000；interf **1,280,000 / 1,280,000** | 0 / 2,480,000 | 14,455,944 / 15,360,388 |

补充（同日志）：

- init 峰值：`simple` `gram_workspace` 484,128/1,440,064、`hessian_transient` 0/2,484,392、
  `output_workspace` 0/640,000、`batch_a` 0/240,000（hybrid 的 `batch_a` 按 8B/元素计）；
  `with_trans` `output_full` planned 4,640,380（interf+upcast 最大分支）、`hessian_transient`
  planned 7,766,720；`eff2` `hessian_transient` planned 4,405,008（hybrid 上转比 CPU double
  +960,000）；`free_phsp` init `batch_a` 480,000/480,000、`scan_runtime_cache`
  14,455,944/15,360,388、`gram_workspace` 2,880,256/2,880,256。
- `with_trans` writeInterfResult 覆盖 hybrid 全量上转：`output_full` 4,640,228，计划
  4,640,380（`result_final+partial+momenta` 分支为 1,981,024；interf 分支含
  `n_phsp*n_polar*n_amp*16=2,880,000` 上转 + total/partial/pairs，占计划 max 分支）。
- `free_phsp` streaming `writeInterfResult` 的 `output_workspace` 为 1,280,000/1,280,000
  （chunk=10000：upcast 960,000 + total 80,000 + partial 160,000 + 1 pair 80,000 = 1,280,000；
  计划同口径），`output_full` 保持 writeResult 的 1,660,880（streaming 不分配全量 interf 缓冲）。
- NLL 峰值示例：simple `nll_workspace` 796,928/1,037,032、`runtime_cache` 2,284,248/3,447,112；
  with_trans 797,424/1,037,888、8,461,800/13,221,504；eff2 797,040/1,037,216、
  4,568,464/6,894,192；free_phsp 24,176/24,288、1,015,760/1,920,192。
- Hessian 持久 workspace：simple 216/240、with_trans 1,368/1,512、eff2 664/712、free_phsp
  80/80。

结论：GPU hybrid 下写出/Gram/Hessian/scan/NLL 的实际峰值均 ≤ 计划预算；`free_phsp`
streaming `gram_workspace` 精确等于计划；`with_trans` hybrid 全量上转的 `output_full`
（4,640,228 ≤ 4,640,380）验证了 `output_interf_upcast_bytes` 口径；无账本超限。

### 9.5 测试与门禁矩阵（v2.1）

| 门禁/批次 | 内容（v2.1 新增/更新） | 结果 | 日志/路径 | 状态/备注 |
|---|---|---|---|---|
| CPU 全量（build5） | 含新增/更新 `test_p2c_execution_plan.py` 16、`test_p2c_hardening.py` 11、`test_m2_boundaries.py` 19、`test_m2_write_interf.py` 14、`test_device_leak.py` 9、`test_runtime_boundaries.py` 33、`test_runtime_evaluator.py` 58 等 | **830 passed / 0 failed / 63 skipped / 0 errors**（门禁汇总口径） | `build/p2c_cpu_full_after_hardening.log`（11:03） | 11:02 后还有 `+P²*8`/`AnalysisWrite` 设备切换小修；build6 终跑见下行 |
| CPU 全量（build6） | build6 重建（`_cpu.so` `b769b71-dirty / 2026-12-19T03:04:09Z`，11:04）后的最终全量 | **830 passed / 0 failed / 63 skipped / 0 errors**，`CPU_FULL_RC=0` | `build/p2c_cpu_full_final.log`（11:21）、`build/p2c_cpu_build6.log` | `test_p2c_execution_plan.py` 16/33 s、`test_p2c_hardening.py` 11/25 s、`test_m2_boundaries.py` 19、`test_device_leak.py` 9、`test_m2_write_interf.py` 14 均通过；与 build5 汇总一致 |
| CPU 定向（build6） | `test_p2c_execution_plan.py` 16 + `test_p2c_hardening.py` 11 同批 | **27 passed / 60.93 s** | `build/p2c_final_run3.log` | 更早定向：plan 16 passed/34.92 s、hardening 11 passed/23.90 s（`p2c_plan_run2.log`/`p2c_hardening_run2.log`）；run1 的 3 failures 为测试口径修正（free_phsp 无 phsp_truth 的 scan_workspace、OMP 漂移容差），run2 通过 |
| m2/写出/状态回归 | `m2_boundaries` 19 + `device_leak` 9 = 28 passed；`m2_write_interf` 14 + free_phsp/free_phsp_matrix/write_result_robustness 等 22 passed/7 skipped；G2B helper 异常单测 1 passed/4.95 s | 全通过 | build5 全量行；analysis2/core2 汇报 | 这些也在 build5 CPU 全量内；build6 定向复跑见上 |
| C++ 纯 host 门禁 | `tests/cpu_backend/build_and_run.sh` 全量 rc=0：`test_backend` ALL PASSED；`test_fit_execution_plan` all passed（[1]–[8]，含 18 regions、2/3 卡 fake 公式/placement、SL keep 规则、skip fake query）；`test_fit_workspace_bytes` **109 checks**；`test_phsp_chunk` **26 checks**；`test_model_host_only` **11975 checks / 0 failures**（含 34 golden configs 通用不变量）；`test_result_writer`/`test_event_counts`/`test_output_window`/`test_decay_desc`/`test_perm_topology`/`test_rejection_sampler` 均通过 | rc=0 | `build/p2c_cpp_host_final.log` | 由 lead 运行；本文件作者亦直接跑过 prebuilt `test_fit_execution_plan`/`test_fit_workspace_bytes`/`test_phsp_chunk`/`test_backend`，均 rc=0 |
| G2B helper 异常 | `test_device_leak.py::test_write_result_helper_exception_frees_partial_momenta`（`CTPWA_TEST_FAIL_MOMENTA_HELPER=after_alloc`；`_alloc_ledger` live=0） | 1 passed | `tests/test_device_leak.py`；build5 全量 row 9 passed | 与 `test_m2_boundaries` 19 + device_leak 9 = 28 passed 汇报一致 |
| CPU golden/静态基线 | `test_model_host_only` 34 golden configs 通用不变量；`test_static_model_baseline.py` 86 passed/1 skipped（全量行）；`test_config_validation.py` 89 passed | 通过 | `build/p2c_cpp_host_final.log`；`build/p2c_cpu_full_after_hardening.log` | 无新 golden 语义变化 |
| CPU A/B（M1 clean-parent） | `scripts/ab_m1_parent_vs_head.py`：parent `b901672` vs head `b769b71-dirty`（build6，`build_time 2026-12-19T03:04:09Z`）；capture static/ROOT + fingerprint 7 配置 | **PASS（expected differences only）**；unexpected_problems none；AB_RC=0；82.6 s；fresh 产物 7/7 fingerprint ok、0 坏点，nll Δ0、grad ≤2.592e-11、hess ≤2.274e-13；static/ROOT 仅预期差异 | `build/p2c_ab_final.log`、`build/ab_m1_artifacts/`（fresh）；`tests/baselines/ab_m1/` 保持旧 tracked 基线 | **注意**：`tests/baselines/ab_m1/` tracked 基线保持旧归档未改（如需归档 fresh 可后续单独做），本文件不把旧 baseline 数字当本轮结果；GPU A/B 本轮未单独跑 |
| CUDA 构建（build6） | `CTPWA_BACKEND=cuda ... setup.py build_ext --inplace`；`_cuda.so` `b769b71-dirty / 2026-12-19T03:04:53Z` | **RC=0**（11:15） | `build/p2c_cuda_build6.log` | 与 build6 CPU 源码一致；GPU 测试开始 |
| GPU 12 批（单卡 RTX 5060 8GB） | `scripts/run_tests_gpu.sh` 同命令分批（每批≤15min）：数值核心/精度档/份额·矩阵·写出/模型·约束/插值·嵌套/phsp·干涉/端到端·其它/M1 模型·计划 + Phase 2C/M1 基线·状态/M2 运行期/M2 状态·写结果 | **810 passed / 10 skipped / 1 xfailed**（初版 Phase 2C 794/10/1）。批次 1–8：48+1xfail、12+2skip、45+3skip、38、5、22、99+4skip、229；**`run_tests_gpu.sh` 单次 30min 上限在 Phase 2C 批开始后 SIGTERM**，剩余 4 批单独重跑：Phase 2C **27 passed/172.24 s**、M1 基线/状态 92+1skip、M2 运行期 135、M2 状态/写结果 58 | 批次 1–8：`build/p2c_gpu_full_final.log`；剩余：`build/p2c_gpu_phase2c.log`、`build/p2c_gpu_remaining_final.log` | 覆盖边界：`test_memory_monitor`（需 40GB）未跑、原生 float `.so` 未建、CUDA alloc ledger 未建、真实多卡硬件未跑；GPU 脚本外个别文件由 CPU 门禁覆盖 |
| GPU golden / fingerprint | GPU golden 4 配置（simple/custom/constraints_fix/hess_mult）；GPU fingerprint 7 配置（simple/with_trans/flatte/gs/interp/ident2/ident3） | golden **CHECK OK: 4 configs match**；fingerprint **7/7 一致、0 坏点**（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤2.037e-10） | `build/p2c_gpu_golden_final.log`、`build/p2c_gpu_fingerprint_cmp_final.log`、`build/p2c_gpu_fp_final.json` | 与 `tests/baselines/static_model_baseline.json` 对照；GPU 单卡 |
| GPU hybrid 实际峰值 | 4 配置 hybrid（floatAmps=True）init/NLL/Hessian/写出/扫描峰值入账 | 全部 `actual ≤ planned`、ledger verify 通过（详见 §9.4.5：simple `hessian_transient` 2,480,168/2,484,392；with_trans 7,762,240/7,766,720、interf `output_full` 4,640,228/4,640,380；eff2 4,400,592/4,405,008；free_phsp 344,416/356,672、`gram_workspace` 2,880,256/2,880,256） | `build/p2c_gpu_peak_evidence2.log`、`build/p2c_gpu_peak_evidence.log` | `simple` npartials=1 无合法 interf pair；其余覆盖写出与干涉 |
| GPU benchmark / GPU A/B | benchmark 重跑、GPU A/B | **本轮未重跑 GPU benchmark**；GPU A/B 未单独跑 | — | `tests/baselines/benchmark_baseline_gpu_sm120.json` 仍为旧 captured 值（不写成已更新）；A/B 为 CPU clean-parent（见上） |

### 9.6 残余边界与签收状态（如实）

1. **正式签收边界**：复审意见已实现并附证据，**G2C 正式签收待维护者/剩余硬件门禁**；本文件
   与 PLAN 不代签，不写成“G2C 已签收”或“Phase 2 全部完成”。G0 仍缺大样本基线/GPU benchmark/
   GPU A-B（真实多卡已由 2×A100-40GB 验证，2026-12-20，job 1216779/1231296）；
   G0/G1/G2A/G2B 签收边界不变；M2 初版 G2A/G2B 结论不改写（本轮补齐 G2B helper RAII 残余；
   G2A 未触碰）。
2. **真实多卡（2026-12-20 已由 2×A100-40GB 验证）**：job 1216779/1231296（全量 888/65/1/0、
   parity/results PASS）已在真实 2 卡覆盖多卡 P2P/reduce、多卡 scan context 与 3 个原 skip
   用例（`test_truth_batch_smaller_than_gpu_count`、`test_recalc_amp_restores_primary_device`、
   `test_sequential_analyses_restore_primary_device`）；此前 fake 2/3 卡测试保留。
3. **GPU 单卡 hybrid 已确认；多卡实际峰值专项未测（真实多卡全量/parity/results 已跑）**：CPU build 为 double（`float_amps=false`）；
   本轮 CUDA double `.so` hybrid 档（`floatAmps=True`）已在单卡 RTX 5060 8GB 上实测 4 配置
   （§9.4.5）：`hessian_transient`/`output_full`/`gram_workspace`/`output_workspace`/
   `scan_workspace`/`scan_runtime_cache`/`nll_workspace` 均 `actual ≤ planned`、ledger verify
   通过（free_phsp streaming `gram_workspace` 2,880,256/2,880,256；with_trans interf
   `output_full` 4,640,228/4,640,380）。**真实多卡已由 2×A100-40GB 验证（2026-12-20；全量
   888/65/1/0、parity/results PASS）**；但本次未做 40GB 级 `test_memory_monitor`/多卡 actual
   峰值专项测量，仍不把单卡 hybrid 证据夸大为 40GB/alloc ledger 已验证。
4. **`computeUnifiedHessian` 保留裸 `cudaMalloc/cudaFree`**：chunk 已由冻结 policy/参数控制、
   瞬态峰值已计入 `hessian_transient` 报告（remote 输出、窗口/块临时、peer scratch 等）；
   但其内部仍为裸分配（未全改 `DevBuffer` RAII），`reorderVVBlockInterleavedToGrouped` 亦保留
   裸 `cudaMalloc`；异常安全性弱于已 RAII 化的 segment/HessianContrib 路径（现有错误路径显式
   抛错，但不宣称逐分配 tracker）。
5. **`JITCustom` 静态自门控保留**：`src/model/JITCustom.cu::jitEnabled()` 仍首次调用时读 env
   并静态缓存，`jitCompileBlock` 以它自门控；analysis/fit 路径由 `policy.jit` 冻结
   （`policy.jit=false` 时构造后设 `CTPWA_JIT=1` 不会启用 JIT；构造前 `CTPWA_JIT=1` 仍
   fail-fast）。直接调用 JITCustom 的非 AmpCalc 路径仍受 env 影响，且 JIT 物化缓存仍未纳入
   FitExecutionPlan（默认关闭；需启用时先扩展预算）。
6. **极端 P 余量由 P² 封口**：`hessian_transient` 含 `res_hess P²*8`（build6 显式加入）与
   `(2a+P)²*8` 输出张量项；极端 P（大 n_theta）下 P² 项为未单列的低阶小项封口（budget 随
   P² 增长）；cache2 61-config 扫描（`+P²*8` 前）0 超限，build6 复核一致。该 region 是分段
   上界报告口径，不是逐次 `cudaMalloc` 统计；新增瞬态项须同步更新公式。
7. **CPU OMP>1 `getFitFractions` ~1e-12 漂移**：重复调用 `getFitFractions` 实测 maxdiff
   1.271e-12（777）/1.034e-12（1333）；来自 `ComputeBF` 的 OMP `atomicAdd` 归约顺序（旧问题，
   `OMP_NUM_THREADS=1` 逐位一致；旧基线亦 ~3.9e-13–5.4e-13）。测试容差按 CPU
   `rtol=1e-10, atol=1e-12`（GPU 沿用 1e-6），与计划/账本无关，不记为计划超限。
8. **`keep_slamp` / trans / var_equal**：`keep_slamp` 仅 `CTPWA_KEEP_SLAMP`（env-only）；
   `trans` 使 `AmpProgram::early_static_sl_release_=false`（关闭逐 JP 早释放），但
   `keep_slamp=false`；`var_equal` 存在独立字段、不进 `getConstraints()`，故 `var_equal`-only
   的 early 保持旧行为；`Initialize` 末尾仍 `releaseStaticCasData()`（保留自由/conjugate 链、
   释放固定链），仅 `keep_slamp` 整体跳过。`AmpProgram` 的 early 属性在程序构建时读取 env，
   计划/运行期再与冻结 `policy.keep_slamp` 相与；正常 analysis 构造中两者同一时点。
9. **计划上界的保守性**：`gram_workspace` 取 resident/stream 包络；`scan_runtime_cache` 以
   `batch_a`（覆盖流式写出 chunk）为事件规模，故小尾批 actual 明显小于 planned；
   `runtime_cache`/`nll_workspace` 含模型 AST aux 与保守缓冲；`output_full` 的 momenta 按全部
   样本×config 粒子数；`input_weights` 按全样本；未用路径记 0。这些都是 `actual <= planned`
   的保守上界，不是精确占用。
10. **GPU alloc ledger / 覆盖边界**：CUDA 默认构建未开 `CTPWA_ALLOC_LEDGER`（G2B helper 的
    live=0 在 CPU 构建验证；GPU 侧验证异常恢复/不崩溃，不称 GPU ledger 已验证）；`test_cpu_*`
    CPU-only、`test_memory_monitor`（需 ~40GB 显存）未在 GPU 跑；GPU 脚本外个别文件由 CPU
    门禁覆盖；不宣称 GPU 全仓无遗漏。GPU 12 批为 `scripts/run_tests_gpu.sh` 同命令分批，
    但因单次 30min 上限在 Phase 2C 批开始后 SIGTERM，后 4 批单独重跑（日志见 §9.5），
    不称“单次脚本跑完 12 批”。
11. **既有保留项不变**：`getIntensity`/`generateMC` 的独立 batch 上下文不进 fit ledger；
    `intensity()` 无条件 `reComputeAmps` 的性能债仍在；原生 float `.so` 未构建/未验证；
    JIT 默认关闭且未入账。
12. **benchmark / A-B 边界**：**本轮未重跑 GPU benchmark**（`tests/baselines/
    benchmark_baseline_gpu_sm120.json` 仍为旧 captured 值，不写成已更新）；**GPU A/B 未单独
    跑**（A/B 为 CPU clean-parent：`p2c_ab_final.log` PASS，fresh 产物 `build/ab_m1_artifacts/`；
    `tests/baselines/ab_m1/` tracked 旧基线保持未改，如需归档 fresh 由 lead 后续单独处理）。

### 9.7 工作树与提交注意事项

- 本轮（v2.1）源码/测试改动**已由 lead 提交为 `6526b85`**
  （`fix(p2c): close Phase 2C review findings (G2B RAII + G2C plan/ledger hardening)`，
  47 files changed / 5992 insertions / 977 deletions），包含新增
  `include/runtime/ExecutionPolicy.h`、`include/output/WriteMemoryPlan.h`、
  `tests/test_p2c_hardening.py` 与下列修改（按目录，供追溯）：
  `include/amplitude/AmpGen.cuh`、`include/app/{Analysis.h,AppSupport.h,ExecutionPlanApply.h,ResultBuilder.h}`、
  `include/device/DeviceManager.cuh`、`include/fit/{BatchIntegrals.h,ComputeHessian.cuh,CouplingHessian.h,FullHessian.h,HessianContrib.h,PhspChunk.h,PhspGram.h,PhspGramBuild.h}`、
  `include/output/OutputWorkspace.h`、`include/runtime/{ExecutionPlan.h,Runtime.h}`、
  `scripts/run_tests_gpu.sh`、`src/amplitude/AmpGen.cu`、`src/app/{AnalysisMethods.cu,AnalysisWrite.cu,Initialize.cu,ResultBuilder.cu,main.cu}`、
  `src/device/DeviceManager.cu`、`src/fit/{BatchIntegrals.cu,ComputeHessian.cu,CouplingHessian.cu,FullHessian.cu,HessianContrib.cu,PhspGram.cu,PhspGramBuild.cu}`、
  `src/output/OutputWorkspace.cu`、`src/runtime/{ExecutionPlan.cu,Runtime.cu}`、
  `tests/cpu_backend/{test_fit_execution_plan.cpp,test_fit_workspace_bytes.cpp,test_phsp_chunk.cpp}`、
  `tests/test_device_leak.py`、`tests/test_m2_boundaries.py`、`tests/test_m2_write_interf.py`、
  `tests/test_p2c_execution_plan.py`、`tests/test_runtime_boundaries.py`、`tests/test_runtime_evaluator.py`
  （提交 `6526b85` 实测 47 files / +5992 / -977；本轮文档写域之外未改源码/测试）。
- **文档跟踪**：`doc/architecture-m2-phase2c-notes.md` **已被 git 跟踪**（直接修改即可）；
  `ARCHITECTURE_REFACTOR_PLAN.md`/`doc/architecture-m2-notes.md`/`CHANGELOG.md` 已跟踪；
  新增 `doc/architecture-m2-phase2c-hardening.md` 当时被 `.gitignore` 忽略、需
  `git add -f`；v2.1 文档提交 `b1d3f1a` 已用 `git add -f` 将其纳入跟踪，此后直接修改/
  `git add` 即可（v2.2 文档同样已跟踪）。
- `doc/architecture-m2-phase2c-notes.md` 既有 §1–§8 保留为初版历史；§9 为 v2.1 权威更新。
  CHANGELOG 新条目已回填代码/测试 commit `6526b85`；文档本身尚未提交，由 lead 做 docs commit
  （当前工作树仅有文档修改 + ignored 新文档 + 未跟踪备份 `ctpwa/_cuda.so.bak-before-abl`）。
- 既有 Phase 2A/2B 结论不改写；M1/M2 历史文档中“2C 未完成”的时点表述仍由顶部状态与 §9 覆盖。

---

## 10. Phase 2C v2.2 复审阻断修复（session-69ecb397 turn 12；2026-12-19 晚）

> 背景：v2.1（§9，18 regions、`6526b85`/`b1d3f1a`）归档后，turn-12 复审确认 chunk/Policy/
> 尾批/SKIP 等上轮问题已基本关闭，但指出 **2 类确定的计划外设备分配**：
> ① Fit runtime 无条件建 `batch_ctx`（持久 metadata/aux + batch API 事件缓存未进计划/报告）；
> ② `AmpCasDecay::getAmps` 每次 `cudaMalloc/free` 5 个瞬态缓冲（`d_resonances`、
> `d_all_params`、`d_all_channels`、`d_amp_offsets`、`d_event_offsets`）未规划/报告。
> 本轮 v2.2 已修复并附**独立 AllocLedger 审计**；v2.1 的 18-region 设计/证据保留为 §9 历史
> 归档，当前以 §10 为准。

### 10.1 turn-12 复审意见逐条关闭矩阵（v2.2）

| 复审项 | 复审意见摘要 | 本轮实现（文件/要点） | 测试 | 独立审计/实测证据 | 残余边界 |
|---|---|---|---|---|---|
| turn-12 ① `batch_ctx` | Fit runtime 构造时无条件同时建 `batch_ctx`+`fit_ctx`；`addBlock` 持久 metadata/aux 与 batch API 事件缓存未进计划/报告/预检；scan 懒建后实际可同时 batch+fit+scan 三份上下文 | （a）**懒建**：`Runtime.cu` 新增 `ensure_batch_ctx()`；fit runtime 首次 batch API（`intensity`/`evaluate`/`getIntensity`/`generateMC`）才创建 (`batch_ctx==nullptr` 时不占任何 metadata/aux)；非 fit runtime 仍在 `init_batch_state` 立即创建。（b）**分块**：`effective_batch_api_chunk_cap()` 对 plan-backed fit runtime 取 `batch_api_max_events`（=`max_g(batch_a_events_gpu)`，eff2=10000；若调用方显式 `batch_size>0` 则 `min(cap,batch_size)`）；`intensity()`/`evaluate()` 在 `N>cap` 时校验全输入后顺序分块，拼接结果/顺序执行；`lastPlan`/`amp_ptrs`/`amp_tables` 为最后一块；异常 `reset_batch_state()` 后重抛；非 fit runtime 不分块（超 `batch_size` 仍抛错）。（c）**计划/19 regions**：`ExecutionPlan.h/.cu` 新增 `batch_api_max_events` + 8 项 `batch_api_*_bytes` 字段与第 19 region `batch_api_cache`；`FitExecutionPlan`/`GpuMemoryPlan`/`validate`/预检/`fitPlanDict`/`main.cu` 绑定全链路接入。（d）**报告/账本**：`Runtime.h/.cu` 新增 `fitBatchApiCachePeakBytesPerGpu()`（仅 device0：`ampcalc` peak + Σ SL peak + Σ SL aux + max SL scratch + `batch_api_buf_peak_bytes_`（A 表/workspace/intensity 输出容量高水位））；`AnalysisMethods::refreshMemoryLedger` 记录 `batch_api_cache`（未建/非 fit/device>0 记 0；`generateMC` 末尾刷新）；`_fit_plan()` 镜像 | `test_p2c_hardening.py::test_batch_api_lazy_build_and_ledger`（init 后 19 regions 全记录且 `batch_api_cache=0`；`getIntensity(20000)` 后 g0 >0≤plan、g>0=0）、`test_batch_api_chunking_equivalence_and_generate_mc`（cap=10000；N=20000 与 10000+10000、15000 与 10000+5000 逐事件一致；generateMC 正常）、`test_batch_scan_tail_coexistence`（eff2 TRUTH_BATCH=777：fit+scan+batch API 三上下文共存，getFitFractions/getIntensity/getHessian/writeResult/writeInterfResult 每步 19-region verify）、`test_large_aux_tail_scan_and_batch_api`、`test_peak_members_and_ledger_19_regions_wiring_static`；`test_p2c_execution_plan.py` 19-region/plan 校验；C++ `test_fit_execution_plan` 19 regions/2-3 卡/batch_api 字段验证；`test_fit_workspace_bytes` 142 checks；`test_backend` [11] | 独立审计：eff2 init peak=**16,999,980** ≤ plan.totalBytes=**75,059,080**，release live=0；`getIntensity(20000)`（cap=10000 分两块）peak=**14,480,184** ≤ planned `batch_api_cache`=**20,882,100**，MemoryLedger actual=**18,697,096**，allocs=(36,34)，live=(13,6,320,160B)，release live=0；计划 breakdown（eff2）：ampcalc 6,401,392 + SL peak 480,000 + SL aux 1,600,172 + SL scratch 11,360,024 + A 960,000 + workspace 512 + output 80,000 = **20,882,100**；simple/with_trans/free_phsp 分别为 17,201,420/33,043,356/16,400,676 | 真实多卡硬件未跑（三上下文共存仅 CPU 单卡 + C++ fake 2/3 卡计划）；`batch_api_cache` 按设计仅 device0 非零；`batch_api_max_events` 取 `batch_a` 上界（保守）；旧无 plan fit runtime 仍以 `spec.batch_size` 分块（兼容路径）；GPU v2.2 实测：eff2 `batch_api_cache` actual **19,177,096** ≤ planned **21,362,100**（hybrid floatAmps=True）、free_phsp **15,976,216** ≤ **16,880,676**、chunk maxdiff 0.0、ledger verify 全过（`p2c_v22_gpu_evidence.log`） |
| turn-12 ② `getAmps` | `run_chains_blocks` 逐 block 调 `cas->getAmps`，每次 `cudaMalloc/free` 5 个瞬态缓冲；与 SL 主表/cas aux/AmpCalc 持久缓存同时存活，且 cas 报告排除它们 | `AmpGen.cuh/.cu`：`getAmps` 改为**纯 kernel 发射**新签名（持久 `d_resonances`/`d_all_params`/`d_all_channels`/`d_amp_offsets`/`d_event_offsets`/`num_offsets`/`resonance_count`），函数体内无 `cudaMalloc/cudaFree/cudaMemcpy`；旧 `Resonance` 重载删除；保留空事件/空 SL/0 共振跳过语义并校验活性行/空指针。新增 `AmpCalc::ensureAmpOffsets()`（按内容缓存上传/复用持久 `d_ev_off_cache_`/`d_amp_off_cache_`；内容不变不重传；需扩容才重分配；记入 `persistentCacheBreakdownPerGpu().offset_cache`）与 `AmpCalc::computeBlockAmplitudes()`（复用 `ResBlock::d_resonances/d_all_params/d_all_channels` 持久 metadata + 持久 offset cache，组装指针后调 `cas->getAmps`，并更新持久峰值）。`Runtime.cu` 的 `run_chains_blocks` 与 batch `evaluate_single` 统一走 `computeBlockAmplitudes`（不再直接调 `cas->getAmps`），并校验 `blockCas` 与链程序一致。`ExecutionPlan.cu`：offset cache 字节 `(max(1,ev_off_size)+max(1,amp_off_size))*4` 从 `n_theta>0` 条件中移出，**始终计入** `runtime_cache`/`scan_ampcalc`/`batch_api_ampcalc`（`n_theta==0` 也计入） | `test_p2c_hardening.py::test_getamps_transient_eliminated_and_offset_in_plan_static`（静态：getAmps 体无 cudaMalloc/cudaFree/cudaMemcpy；旧重载删除；Runtime 不直接调 getAmps 且 ≥2 处 computeBlockAmplitudes）、`test_offset_cache_always_counted_even_n_theta_zero`（free_phsp 3 样本 vs 2 样本：runtimeCache/scanAmpcalc/scanRuntimeCache/batchApiAmpcalc/batchApiCache 全部精确 +8B；`n_theta==0`）；`test_large_aux_tail_scan_and_batch_api`；C++ `test_fit_workspace_bytes` [7] `getAmps zero-transient / computeBlockAmplitudes contract`（142 checks 含此）；`test_fit_execution_plan` 2/3 卡/batch API 公式；`test_backend` [11]；`test_p2c_allocation_audit.py` 5 tests | AllocLedger 审计：getFitFractions eff2 peak=**15,840,216** ≤ ba+sw+sc=**22,321,620**，allocs=**(55,55)**（旧实现实测 63 → 新 55；上界 58 <63），live=(11,5,280,160B) 稳定；custom_p17+truth tail777 peak=**1,156,496** ≤ bound=**18,137,192**，allocs=**(419,419)**（旧预计 ~484，上界 450）；getHessian peak=**3,440,128** ≤ 3,445,008、allocs=(67,67)、live=(6,96B)；free_phsp 3→2 样本 offset delta=8B/上下文；eff2 `batchApiAmpcalcCache=6,401,392`、`runtimeCache=6,894,192` | `getAmps` 虽无瞬态分配，但 block metadata（addBlock）与 offset cache（首次/扩容）仍是持久分配，已计入 `runtime_cache`/`scan_*`/`batch_api_cache`（不再漏项）；`ensureAmpOffsets` 内容变化/扩容时仍有 `cudaMalloc/cudaMemcpy`（属持久 cache 懒建/扩容，已入报告）；`computeUnifiedHessian` 内部裸 cudaMalloc 保留（见 §10.7）；JIT 未入账 |
| 上轮已关闭项复核（turn 12） | chunk/Policy/尾批/SKIP/写出/Gram/Hessian 等 | turn-12 复审确认：Gram/Hessian 运行期 free-memory chunk 已删；所有 `RuntimeContext` 在 `addBlock` 前应用 Policy；单一 `scan_ctx` 与 k≤cap 尾批复用自洽；JIT fit 计划构造期 fail-fast；SKIP 仅放行已知容量不足；除上述两项公共运行链遗漏外未发现另一确定性公式错误 | `test_p2c_execution_plan.py` 16、`test_p2c_hardening.py` 17（含既有 v2.1 项）、`test_m2_boundaries.py` 19、`test_m2_write_interf.py` 14（2 个失败注入用例改 delta 模式、helper 用例显式 H）、`test_device_leak.py` 9；C++ 三件套 | 见 §10.6（CPU build7 / C++ host / GPU v2.2 unique 816/15/1、actual 844/19/1） | v2.1 已列残余仍有效（真实多卡、40GB、float `.so`、CUDA alloc ledger 等）；本轮不重复宣称已签收 |

### 10.2 batch API 上下文：懒建、分块与报告口径（v2.2）

**懒建与生命周期**：

- 非 fit runtime（Batch/ToyMC）：`init_batch_state` 仍立即创建唯一 batch 上下文（行为不变）。
- Fit runtime（`makeFitRuntime`）：构造时**只建 fit_ctx**；`batch_ctx` 为 `nullptr`，直到首次
  batch API 调用（`intensity`/`evaluate`/`getIntensity`/`generateMC` 等）才由
  `ensure_batch_ctx()` 创建（固定 1 GPU/device 0，`RuntimeContext` 仍先
  `applyExecutionPolicy(policy)` 再 `addBlock`，cas 后 `setSlBatchBytes`）。因此 NLL/Hessian/
  写出/scan 路径不会平白多出一份 batch metadata/aux；若从不调用 batch API，
  `batch_api_cache` 实际峰值保持 0（已记录）。
- `fitBatchApiCachePeakBytesPerGpu()`：非 fit 返回空；fit 返回 size=n_gpus 向量，仅 device 0
  非零，值 = `batch_ctx->amp_calc.persistentCachePeakBytesPerGpu()[0]` +
  Σ_cas `slTablePeakBytesPerGpu()[0]` + Σ_cas `slTableAuxPeakBytesPerGpu()[0]` +
  max_cas `slScratchPeakBytesPerGpu()[0]` + `batch_api_buf_peak_bytes_`（`allocate_buffers`
  记录的 A 表+workspace+intensity 输出容量高水位）；未建时全 0。

**事件分块**：

- `batch_api_max_events = max_g(batch_a_events_gpu)`，其中 `batch_a_events_gpu =
  max(ceil(batch_scan_events/n_gpus), min(phsp_stream_batch_events, n_phsp[g]), 1)`；
  `FitExecutionPlan` 与每卡 `GpuMemoryPlan` 镜像同值；`batch_a` region 已覆盖该事件规模
  （`batch_a_bytes = batch_a_events_gpu*n_polar*n_amp*amp_elem_bytes`）。
- Fit runtime 的 `evaluate`/`intensity` 在 `N > cap`（且 `cap>0`）时：先完整校验输入，再按
  `cap` 顺序分块执行并拼接强度结果；`lastPlan`/`amp_ptrs` 反映最后一块；任一块异常
  `reset_batch_state()` 后重抛。若 fit `RuntimeSpec.batch_size>0`，`cap=min(plan cap,
  batch_size)` 以兼容显式上限。非 fit runtime `cap=0`，行为不变（`N>batch_size` 仍抛错）。
- 等价性实测：eff2 `batchApiMaxEvents=10000`；`getIntensity(20000)` 与
  `[0:10000]+[10000:20000]` 逐事件 `allclose`（CPU rtol 1e-10/atol 1e-12；GPU 1e-5/1e-7）；
  `15000` 与 `10000+5000` 一致；`generateMC` 正常并经 `getIntensity` 懒建/分块，
  末尾 `refreshMemoryLedger()` 入账。

**计划口径（`batch_api_cache_for_device0`，仅 device 0；N=`batch_api_max_events`）**：

| 分项字段 | 公式/来源 |
|---|---|
| `batch_api_ampcalc_cache_bytes` | `ampcalc_cache_for_gpu(model, N, n_theta, ev_off_size, amp_off_size, n_gpus=1, is_primary=true)`；`ev_off_size/amp_off_size` 取 g0 layout offsets 长度（≥2，样本数+1；实际 batch API offsets size=2，故实际 ≤ 计划，保守） |
| `batch_api_sl_peak_bytes` | `N * n_polar * full_sl_rows * 16` |
| `batch_api_sl_aux_bytes` | `cas_aux_for_gpu(model, N, n_polar_total, pol_map_size)` |
| `batch_api_sl_scratch_bytes` | `sl_scratch_peak_for_gpu(model, N, policy.sl_batch_bytes)` |
| `batch_api_a_bytes` | `N * n_polar * n_amp * amp_elem_bytes(resolved)`（CPU double=16B；hybrid/float `.so` 按 8B） |
| `batch_api_workspace_bytes` | `align256(n_theta*8) + align256(n_amp*kComplexElemBytes) + (upcast ? align256(N*n_polar*n_amp*kComplexElemBytes) : 0)`；`upcast=resolved.float_amps && !kCompiledFloatSo`（double `.so` hybrid/float 档 16B 上转区；原生 float `.so` 无） |
| `batch_api_output_bytes` | `N * 8`（intensity double[N]） |
| `batch_api_cache_bytes` | 以上 7 项之和；即 `ampcalc+sl_peak+sl_aux+sl_scratch+a+workspace+output`；device>0 全 0 |

**计划/账本/预检整合**：`batch_api_max_events` 与 8 项 `batch_api_*_bytes` 进入
`GpuMemoryPlan`/`FitExecutionPlan`（及 `FitExecutionPlan::validate()`、`evaluate_plan_capacity`
的 per-GPU total、`MemoryLedger` 19 行、`fitPlanDict`/`_fit_plan()`、`main.cu` 绑定）；
`batch_api_cache` 位于 `scan_runtime_cache` 之后、`gram` 之前。init 后每卡 19 行全部记录：
`batch_api_cache` 在懒建前 g0=0、g>0=0；调用 batch API 后 g0 为实际报告值且 `≤ planned`；
`release()` 清空并释放 batch_ctx/缓冲（独立审计 release live=0）。

### 10.3 ExecutionPlan v2.2：19 regions、exact/budget 与 ledger 规则

`FitExecutionPlan::per_gpu[g].regions` 固定 **19 项**、顺序固定（前 18 项与 §9.3 相同，
第 14 项插入 `batch_api_cache`）：`resident_a`, `sl_table_peak`, `sl_table_aux`,
`sl_scratch_peak`, `runtime_cache`, `nll_workspace`, `hessian_workspace`,
`hessian_transient`, `output_workspace`, `output_full`, `batch_a`, `scan_workspace`,
`scan_runtime_cache`, **`batch_api_cache`**, `gram`, `gram_double`, `gram_workspace`,
`input_weights`, `theta`。**仅 `resident_a` exact=true；其余 18 项为 budget**（含
`batch_api_cache`，`actual <= planned`）。

| # | region | exact | 与 v2.1 的关系/口径 | 放置/记录规则（v2.2） |
|---|---|---|---|---|
| 1–13 | `resident_a` … `scan_runtime_cache` | 仅 `resident_a` 是 | 与 §9.3 相同；**变更**：`runtime_cache`/`scan_ampcalc_cache`（以及 `batch_api_ampcalc`）的 offset cache 由 “仅 `n_theta>0`” 改为**始终计入**（`(max(1,ev_off_size)+max(1,amp_off_size))*4`）；其余公式不变 | 按 GPU；`resident_a` 记录 exact 相等；`gram`/`gram_double` 仅 gram_device；`theta`/`hessian_workspace` 仅 primary；`scan_*` 见 §9.3 |
| 14 | **`batch_api_cache`**（新） | 否 | `batch_api_cache_for_device0`：`batch_api_ampcalc + batch_api_sl_peak + batch_api_sl_aux + batch_api_sl_scratch + batch_api_a + batch_api_workspace + batch_api_output`；N=`batch_api_max_events`（`=max_g(batch_a_events_gpu)`） | **仅 device 0 非零**（fixed 1-GPU batch 上下文）；其余卡 0；init 后记录（懒建前 0）；实际由 `fitBatchApiCachePeakBytesPerGpu()` 上报（未建/非 fit 0）；`recorded=true` 恒成立 |
| 15–19 | `gram`, `gram_double`, `gram_workspace`, `input_weights`, `theta` | 否 | 与 §9.3 相同（编号后移 1） | 同 §9.3 |

**新增计划字段（`GpuMemoryPlan`/`FitExecutionPlan`）**：`batch_api_max_events`（int；全局
cap，每卡镜像）+ `batch_api_ampcalc_cache_bytes` / `batch_api_sl_peak_bytes` /
`batch_api_sl_aux_bytes` / `batch_api_sl_scratch_bytes` / `batch_api_a_bytes` /
`batch_api_workspace_bytes` / `batch_api_output_bytes` / `batch_api_cache_bytes`（8 个字节
字段；连同 `batch_api_max_events` 共 9 个 `batch_api_*` 字段）。**Ledger 规则**：`MemoryLedger::verify()` 语义不变（exact `==`；budget 已记录
`<=`；未记录 budget 跳过；未记录 exact/未知 region 抛错）；analysis 在 `Initialize` 末尾及
`getNLL`/`getHessian`/`reCalcAmp`/批积分/`computeMatrixErrors`/`writeResult`/
`writeInterfResult`/`computeCouplingHessian`/`generateMC` 后刷新并 `verify()`；`_memory_ledger()`
返回前强制 verify；`release()` 清空。**19 项在 init 后全部记录**：此前 18 项行为保持，新增
`batch_api_cache` 未用路径记 0（`0 <= budget`）；调 batch API 后 g0 >0 且 ≤ planned，
其余卡 0。`_fit_plan()` 新增 `batchApiMaxEvents`、每卡 8 项 `batchApi*` 字段与
`batchApiCacheBytes`（内部/不稳定）。

### 10.4 `getAmps` 去瞬态分配与 offset cache 始终计入（v2.2）

**根因**：v2.1 中 `run_chains_blocks` 逐 block 调 `cas->getAmps`，旧实现每次在 GPU 上新建
5 个临时缓冲（`d_resonances`/`d_all_params`/`d_all_channels`/`d_amp_offsets`/
`d_event_offsets`），既不在计划公式也不在 cas/AmpCalc 的实际高水位报告内；大 aux 模型
（Custom/Hist/Interp）下与 SL 主表/cas aux/AmpCalc 缓存同时存活，构成遗漏峰值。

**方案（持久 metadata + 持久 offset cache，`getAmps` 纯 kernel 发射）**：

1. **持久 block metadata**：复用 `AmpCalc::ResBlock` 在 `addBlock` 分配的
   `d_resonances` / `d_all_params` / `d_all_channels`（每块/每卡；已由 `block_metadata`
   项进入 `ampcalc_cache_for_gpu` → `runtime_cache`/`scan_ampcalc`/`batch_api_ampcalc`）。
2. **持久 offset cache**：`AmpCalc` 新增 `d_ev_off_cache_` / `d_amp_off_cache_`（每卡
   `int*`）与 `cached_ev_off_`/`cached_amp_off_` 内容快照；`ensureAmpOffsets(event_offsets,
   amp_offsets, n_gpu)` 按内容复用（不变不重传；内容变化重传；容量不足才 `cudaFree+
   cudaMalloc`；失败显式抛错）；`computeBlockAmplitudes` 与 `reComputeAmps` 共用该入口。
3. **`AmpCalc::computeBlockAmplitudes(block_idx, d_amplitudes, event_offsets, amp_offsets,
   n_amplitudes, out_float)`**：校验 block/cas/活性 GPU 行与 `nGpuTables` 上限 →
   `ensureAmpOffsets` → 组装持久指针（`ResBlock::d_*` + offset caches + `num_offsets`）→
   `cas->getAmps`（纯 kernel）→ `updatePersistentCachePeaks()`；暴露 `blockCas(block_idx)`
   供 Runtime 校验 `program.blocks()[bi].chain_program_index` 对应的 cas 一致。
4. **`AmpCasDecay::getAmps` 新签名**（`AmpGen.cuh/.cu`）：
   `getAmps(d_amplitudes, d_resonances, d_all_params, d_all_channels, d_amp_offsets,
   d_event_offsets, num_offsets, resonance_count, site, n_amplitudes, out_float)`；函数体内
   **无 `cudaMalloc`/`cudaFree`/`cudaMemcpy`**，仅切设备、发射 `computeAmpsKernelT`、
   同步/错误检查；保留 `nEvents==0 || nSLCombs==0 || resonance_count==0` 跳过与空指针校验；
   旧 `const std::vector<Resonance>&` 重载删除。
5. **Runtime 统一入口**：`run_chains_blocks`（fit resident/∂A 与 scan 共用）与 batch
   `evaluate_single` 均改为 `amp_calc.computeBlockAmplitudes(...)`（不再直接调
   `cas->getAmps`）；静态测试要求 Runtime 中无 `->getAmps(`/`.getAmps(` 且 ≥2 处
   `computeBlockAmplitudes`。
6. **offset cache 始终计入（公式变更）**：`ExecutionPlan.cu::ampcalc_cache_for_gpu` 中
   `offset_cache = (max(1,ev_off_size)+max(1,amp_off_size))*4` 移出 `n_theta>0` 条件，**始终
   计入**；因此 `runtime_cache`、`scan_ampcalc_cache`、`batch_api_ampcalc_cache` 在
   `n_theta==0`（free_phsp）下也含该字节数。实测 free_phsp：3 样本布局
   （`events_offsets/amp_offsets` 长度 4）vs 去掉 bkg 的 2 样本布局（长度 3），
   `runtimeCache`/`scanAmpcalc`/`scanRuntimeCache`/`batchApiAmpcalc`/`batchApiCache` 均精确
   差 **8B**（`test_offset_cache_always_counted_even_n_theta_zero`）；free_phsp 当前 plan：
   `runtime_cache=1,920,224`、`scan_runtime_cache=15,360,420`、
   `batch_api_cache=16,400,676`（含 offset 32B）。

**计划/实际影响（eff2，CPU double build7）**：

- `batchApiMaxEvents=10000`；`batch_api_cache=20,882,100`（ampcalc 6,401,392 + SL peak
  480,000 + SL aux 1,600,172 + SL scratch 11,360,024 + A 960,000 + ws 512 + output 80,000）；
  `runtime_cache=6,894,192`、`scan_runtime_cache=19,841,588`。
- AllocLedger 实测（§10.5）：getFitFractions allocs 由旧实现 **63** 降至 **55**（上界 58）；
  custom_p17 tail777 allocs 由旧预计 **~484** 降至 **419**（上界 450）；getHessian
  allocs=(67,67)，仅剩既有持久重分配（`computeSLAmps`/`invalidateBatchCaches`/
  `precomputeJacobian` 等）。
- 未收口边界：`getAmps` 本身无瞬态分配，但 block metadata（`addBlock` 持久）与 offset
  cache（首次/扩容）仍会分配，均已在计划/报告中计量；`computeUnifiedHessian` 内部未改走
  `DevBuffer`（见 §10.7）；JIT 仍未入账。

### 10.5 独立 AllocLedger 审计（CPU 真实逐指针台账；v2.2）

**为什么**：MemoryLedger 是“按计划字段自报实际值”，无法独立发现未建模分配；turn-12 要求
“独立验证所有分配，而非仅验证当前自报字段”。v2.2 把 AllocLedger 从“仅 live_count 计数”
升级为**指针→字节 map**，CPU 后端真实逐指针记账。

**实现口径**：

- `include/device/AllocLedger.h` / `src/device/AllocLedger.cu`：新增 `live_bytes`、
  `peak_live_bytes`；`noteAlloc(ptr, bytes)`/`noteFree(ptr)` 维护 `unordered_map<void*,
  int64_t>`（线程安全 mutex）；`reset()` 清空 map/计数/峰值；未知/重置前指针 free 忽略
  （不产生负值）；同地址重复登记替换字节；`enabled=false` 快路径零锁；进程级不析构单例
  避免静态析构顺序问题；`alloc_bytes`/`total_allocs`/`total_frees` 保持旧语义。
- **CPU 后端**：`src/device/Backend.cpp` 的 `ctpwa::alloc`/`dealloc` 是所有设备缓冲
  （`DevBuffer`/`MultiGpuStorage`/CPU shim 的 `cudaMalloc`）唯一出口，分配成功后
  `noteAlloc(p, bytes)`、`free` 前 `noteFree(p)` → **CPU 构建真实台账**。
- **CUDA 后端**：仅 `CTPWA_ALLOC_LEDGER=1` 构建时由 `AllocWrap.h` 包装
  `cudaMalloc/cudaFree` 记账；**默认 CUDA 构建不跟踪**（`live_count/live_bytes/
  peak_live_bytes` 恒 0）；本轮未跑 CUDA ledger build（残余）。
- **Python 绑定**：`analysis._alloc_ledger(enable)` 返回 `enabled`/`live_count`/
  `live_bytes`/`peak_live_bytes`/`alloc_bytes`/`total_allocs`/`total_frees`；
  `enable=True` 先 reset 再开启（开始测量窗口）；`False` 关闭（不 reset）。
- **审计方法（`tests/test_p2c_allocation_audit.py`，CPU-only；GPU skip）**：warm 后
  `_ledger(True)` reset，再测单次/连续两次调用窗口；判据为 **真实峰值 ≤ 计划上界**、
  **连续两次调用 live_count/live_bytes 稳定（不累积）**、**alloc 次数有界**、
  **`release()` 后 live=0**。不要求调用期 `live==0`：既有 `computeSLAmps`/
  `invalidateBatchCaches`/`precomputeJacobian` 每次会 free+realloc 持久缓冲（属既有行为，
  非本轮泄漏）；window 后剩余 live 为已知持久项。torch 张量不经 `ctpwa::alloc`，
  不计入台账（getHessian 返回 H、getFitFractions 返回 ff、getIntensity 返回 I 不计）。

**审计实测表（CPU double build7，1 GPU；`build/p2c_ledger/python_test_p2c_allocation_audit.log`，
5 passed / 11.51 s）**：

| 场景 | 独立 peak_live_bytes | 计划上界/组成 | 连续两次 live（稳定） | allocs（call1/call2） | 备注/旧→新 |
|---|---|---|---|---|---|
| init eff2 | **16,999,980** | `plan.totalBytes=75,059,080` | live_bytes=4,390,452 / live_count=18（init 后）；**release 后 live=0** | 累计 total_allocs=25 | 独立真实峰值 ≤ 总预算；19 regions 全部记录 |
| getHessian eff2 | **3,440,128** | `hessian_transient=3,445,008`（slack=0） | (6, 96B) 稳定 | **(67, 67)** | 含既有 6 个 Jacobian 持久缓冲重分配；ledger `hessian_transient` actual >0 ≤ plan |
| getFitFractions eff2 | **15,840,216** | `batch_a+scan_workspace+scan_runtime_cache = 960,000+1,520,032+19,841,588 = 22,321,620` | (11, 5,280,160B) 稳定 | **(55, 55)**；上界 58 | **旧实现实测 63 → 新 55**（getAmps 每 block×5×批消失）；ledger `scan_workspace`=1,440,032、`batch_a`=960,000 |
| getIntensity(20000) eff2 | **14,480,184** | `batch_api_cache` planned=**20,882,100**；MemoryLedger actual=**18,697,096** | (13, 6,320,160B) 稳定；**release 后 live=0** | **(36, 34)**；上界 48 | cap=10000 分 2 块；独立 peak ≤ ledger actual ≤ planned |
| custom_p17 + phsp_truth + TRUTH_BATCH=777 | **1,156,496** | `batch_a+scan_workspace+scan_runtime_cache = 480,000+80,944+17,576,248 = 18,137,192` | (7, 367,904B) 稳定 | **(419, 419)**；上界 450 | **旧预计 ~484 → 新 419**（13 批×既有持久重分配；旧 getAmps 每批 +5）；`runtime_cache_plan=4,576,052` |

**限制/说明**：审计仅证明 CPU 后端真实分配台账；CUDA 默认不跟踪（需要
`CTPWA_ALLOC_LEDGER=1` 的 ledger build 才能做 GPU 独立审计，本轮未跑）；torch 张量与非
`ctpwa::alloc` 分配不在台账；旧→新 alloc 次数对照来自开发期旧实现实测/按旧 getAmps
每 block×5×批推算（custom_p17 ~484 为预计），非同一时刻 A/B；窗口内 live 稳定 + 峰值上界 +
alloc 有界共同捕获遗漏/泄漏。

### 10.6 测试与门禁矩阵（v2.2）

| 门禁/批次 | 内容（v2.2 新增/更新） | 结果 | 日志/路径 | 状态/备注 |
|---|---|---|---|---|
| CPU build7 构建 | `CTPWA_BACKEND=cpu` 重建；`_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`，13:09 落盘 | **CPU_BUILD_RC=0** | `build/p2c_cpu_build7.log` | 源码/测试工作树未提交；build7 为 v2.2 当前 CPU 构建 |
| CPU 定向（build7） | `test_p2c_execution_plan.py` 16、`test_p2c_hardening.py` 17（新增 6 项 v2.2 测试：getAmps 静态收口、offset 始终计入 8B、batch API 懒建/账本、分块等价+generateMC、eff2 TRUTH=777 三上下文共存、custom_p17 大 aux+尾批）、`test_p2c_allocation_audit.py` 5、`test_m2_boundaries.py` 19、`test_device_leak.py` 9、`test_m2_write_interf.py` 14、`cpu_numerics` 15、runtime 5 文件 135、MC/amp 等 32 passed/9 skipped、free_phsp/write/efficiency/matrix 等通过 | 全通过（lead 汇总）；`p2c_v22_run1.log` 52 passed/60.31 s（组合定向） | `build/p2c_v22_run1.log`、`build/p2c_ledger/python_test_p2c_allocation_audit.log`（5 passed/11.51 s）、`build/p2c_ledger/python_test_device_leak_after_patch.log`（9 passed/15.86 s）、`build/p2c_v22_numerics.log`（15 passed/26.20 s）、`build/p2c_v22_runtime.log`（135 passed/87.44 s） | 早期 `p2c_v22_reg1.log` 的 2 例失败已定位：device_leak helper 用例因 `precomputeJacobian` free+realloc 改传显式正定 H（9/9 通过）；`hess_mult` 数值单测单独重跑 15/15（`p2c_v22_numerics.log`）。`m2_write_interf` 2 个失败注入用例改为 delta 模式（调用前→后 live 相同）后 14 passed |
| CPU 全量（build7） | 全仓 CPU pytest 全量 | **841 passed / 0 failed / 63 skipped / 0 errors**，`CPU_FULL_RC=0`（较 v2.1 830 +11） | `build/p2c_v22_cpu_full.log`（13:29） | 每文件：plan 16、hardening 17、allocation_audit 5、m2_boundaries 19、device_leak 9、m2_write_interf 14、cpu_numerics 15、runtime 5 文件 135；`test_numerical` 37/0；不把 v2.1 的 830 当 v2.2 终态；build5/build6 的 v2.1 归档见 §9.5 |
| C++ 纯 host 门禁 | `build_and_run.sh` 全量 rc=0：`test_backend` **ALL PASSED**（新增 `[11] AllocLedger live_bytes / peak_live_bytes`，含 reset/重复 free/未知 free/重复 alloc/禁用/多线程/真实 alloc 峰值）；`test_fit_execution_plan` **all passed**（19 regions 顺序/exact、`batch_api_*` 9 字段与公式、`batch_api_max_events`、offset +8B、2/3 卡 fake 放置与 batch_api 仅 device0、19-region ledger、skip fake）；`test_fit_workspace_bytes` **142 checks**（新增 `[7] getAmps zero-transient / computeBlockAmplitudes contract`、offset_cache 报告）；`test_phsp_chunk` 26 checks；`test_model_host_only` 11975/0（34 golden）；`test_analysis_state` 611 checks；其余 test_dev_buffer/rejection_sampler/result_writer/event_counts/output_window/decay_desc/perm_topology 通过 | **rc=0** | `build/p2c_v22_cpp_host.log`、`build/p2c_ledger/test_analysis_state.log`、`build/p2c_ledger/run_{1..5}.log` | 由 lead 运行；`test_backend` 强调 ledger 的 pointer→bytes 语句在 CPU 真实分配下重复 5 次通过 |
| 独立分配审计 | `tests/test_p2c_allocation_audit.py`（CPU-only；GPU skip）：init / getHessian / getFitFractions / getIntensity(20000) / custom_p17+truth tail777 | **5 passed / 11.51 s** | `build/p2c_ledger/python_test_p2c_allocation_audit.log`（含 5 行 `[audit]` 实测） | 数字见 §10.5；`p2c_audit_run1.log` 为早期 alloc 上界过紧（custom_p17 上界 240），已按旧 getAmps 实际量级修正为 450 后通过 |
| CPU A/B（v2.2） | M1 clean-parent A/B（parent `b901672` vs head `b1d3f1a-dirty`） | **overall PASS（expected differences only）**，45.9 s；unexpected_problems none | `build/p2c_v22_ab.log`、`build/ab_m1_artifacts/`（fresh 捕获/指纹工作目录）、`build/ab_m1_artifacts/capture_{parent,head}.json`、`fingerprint_{parent,head}.json` | fresh 产物在 ignored `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 旧基线未改（git status 干净、HEAD 内容一致）；v2.1 A/B 归档 `p2c_ab_final.log` 82.6 s |
| CUDA build7 | `CTPWA_BACKEND=cuda ...`；`_cuda.so` `b1d3f1a-dirty / 2026-12-19T05:20:06Z`，13:30 落盘 | **CUDA_BUILD_RC=0**（24/24） | `build/p2c_cuda_build7.log` | v2.2 当前 CUDA 构建 |
| GPU v2.2 门禁（最终；唯一 12 批等效） | part1：Phase 2C v2.2 **33 passed / 5 skipped**（plan 16 + hardening 17；audit 5 GPU skip）、M2 runtime **135 passed**；part2：M2 state/write **58 passed**、numerics core **48 passed / 1 xfailed**；part3：share/matrix/write **45 passed / 3 skipped**、precision **12 passed / 2 skipped**、phsp/interf **22 passed**、MC/amp **28 passed / 4 skipped**；part4：models/constraints **38 passed**、interp/nested **5 passed**、endtoend/other **99 passed / 4 skipped**、M1 model/plan **229 passed**、M1 baseline/state **92 passed / 1 skipped** | **唯一 12 批等效 816 passed / 15 skipped / 1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；**实际执行累计 844 passed / 19 skipped / 1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，均通过；全部批次 RC=0） | `build/p2c_v22_gpu_part1.log`、`p2c_v22_gpu_part2.log`、`p2c_v22_gpu_part3.log`、`p2c_v22_gpu_part4.log` | 全部通过；GPU `batch_api_cache` 仅 device0 非零（ledger verify 通过）；v2.1 的 GPU 12 批/峰值/指纹归档见 §9.5 |
| GPU benchmark / GPU A/B | benchmark 重跑、GPU A/B | **本轮未重跑** | — | 旧 `tests/baselines/benchmark_baseline_gpu_sm120.json` 保持旧 captured 值；A/B 为 CPU clean-parent |

**GPU v2.2 分批结果（单卡 RTX 5060 8GB；CUDA build7；`p2c_v22_gpu_part{1..4}.log`）**：

| 批次（日志） | 内容 | 结果 |
|---|---|---|
| `p2c_v22_gpu_part1.log` | Phase 2C v2.2：`test_p2c_execution_plan.py` 16 + `test_p2c_hardening.py` 17；`test_p2c_allocation_audit.py` 5 在 CUDA skip；M2 runtime 5 文件 | **33 passed / 5 skipped**；M2 runtime **135 passed** |
| `p2c_v22_gpu_part2.log` | M2 状态/写出（state_interleaving/fit_state_purity/m2_state_protocol/m2_write_interf/m2_boundaries/device_leak）；数值核心（numerical/hessian_diagnostics/hessian_bwr_spec） | **58 passed**；**48 passed / 1 xfailed** |
| `p2c_v22_gpu_part3.log` | 份额/矩阵/写出；精度档；phsp/干涉；MC/amp（mc_amplitude/mc/sampling_math/toymc_state） | **45 passed / 3 skipped**；**12 passed / 2 skipped**；**22 passed**；**28 passed / 4 skipped** |
| `p2c_v22_gpu_part4.log` | 模型/约束；插值/嵌套；端到端/其它；M1 模型/计划；M1 基线/状态 | **38 passed**；**5 passed**；**99 passed / 4 skipped**；**229 passed**；**92 passed / 1 skipped** |
| 合计 | 唯一 12 批等效（v2.1 12 批口径，part3/part4 重复的 MC/amp 28+4 只计一次） | **816 passed / 15 skipped / 1 xfailed**（v2.1 810/10/1）；实际执行累计 844/19/1（重复 MC/amp 28+4 均过） |

**GPU v2.2 实际峰值 / golden / fingerprint（`build/p2c_v22_gpu_evidence.log`、`build/p2c_v22_gpu_fp.json`）**：

| 项目 | 结果 |
|---|---|
| **实际峰值（hybrid，floatAmps=True；4 配置）** | 全部 `actual ≤ planned`、ledger `verify` 通过：**simple**（plan total 58.89 MB）gram_workspace 484,128/1,440,064、hessian_transient 2,480,168/2,484,392、output_full 1,580,844/1,580,920、batch_api planned 17,441,420（未调用 actual 0）；**with_trans**（127.32 MB）hessian 7,762,240/7,766,720、output_full（interf）4,640,228/4,640,380、batch_api planned 34,483,356（未调用 actual 0）；**eff2**（74.26 MB）hessian 4,400,592/4,405,008、output_full 1,660,880/1,660,964、scan_workspace 2,400,032/2,480,032、scan_runtime_cache 17,656,584/19,841,588、**`getIntensity(20000)` batch_api_cache actual 19,177,096 ≤ planned 21,362,100**、chunk maxdiff 0.0；**free_phsp**（42.86 MB）gram_workspace 2,880,256/2,880,256、hessian 344,416/356,672、output_full 1,660,880/1,660,964、scan_runtime_cache 14,455,960/15,360,420、**`getIntensity(20000)` batch_api_cache actual 15,976,216 ≤ planned 16,880,676**、chunk maxdiff 0.0。`peak_rc=0`；GPU `batch_api_cache` 仅 device0 非零（hybrid 计划值随 float 档/上转区与 CPU double 略有差异） |
| **GPU golden** | **CHECK OK：4 configs match**（simple/custom/constraints_fix/hess_mult；`p2c_v22_gpu_evidence.log`，`golden_rc=0`；build_time 2026-12-19T05:20:06Z） |
| **GPU fingerprint** | **7/7 一致、0 坏点**（flatte/gs/ident2/ident3/interp/simple/with_trans；nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10；结论“全部一致”；`p2c_v22_gpu_evidence.log` + `p2c_v22_gpu_fp.json`；`fp_rc=0`） |

### 10.7 残余边界、工作树与签收状态（v2.2）

1. **当前状态表述**：turn-12 指出的 **2 项阻断点已实现并附独立审计**（`batch_ctx` 懒建 +
   分块 + 19th region/报告/账本；`getAmps` 去瞬态 + 持久 metadata/offset cache 始终计入）；
   是否具备签收条件交由维护者/重审判断。**正式签收待维护者/剩余硬件门禁**；本文件不代签，
   不写成“G2C 已签收”或“Phase 2 全部完成”；G0/G1/G2A/G2B 签收边界与 M2 初版 2A/2B 结论
   不变。
2. **真实多卡（2026-12-20 已由 2×A100-40GB 验证）**：job 1216779/1231296（全量 888/65/1/0、
   parity/results PASS）已覆盖真实 2 卡全量（含 `batch_api_cache` 仅 device0 按设计、
   `batch_api_max_events` 动态派生修复 `e67e767`、多卡 reduce/peer 与 3 个原 skip 用例）；
   此前 CPU 单卡 + fake 2/3 卡验证保留。
3. **GPU v2.2 已跑（单卡 RTX 5060 8GB）**：CUDA build7 **RC=0**（24/24，13:30，`_cuda.so`
   `b1d3f1a-dirty / 2026-12-19T05:20:06Z`）；**唯一 12 批等效 816 passed / 15 skipped /
   1 xfailed**（v2.1 810/10/1；+6 hardening、+5 audit skip）；实际执行累计 **844 passed /
   19 skipped / 1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，均通过）；GPU
   golden 4 配置 CHECK OK；GPU fingerprint 7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、
   hess ≤5.311e-10）；GPU hybrid 实际峰值 4 配置 actual≤planned（eff2 `batch_api_cache`
   actual 19,177,096 ≤ planned 21,362,100；free_phsp 15,976,216 ≤ 16,880,676；chunk maxdiff 0.0；
   ledger verify 全过；`batch_api_cache` 仅 device0 非零）。**真实多卡已由 2×A100-40GB 验证
   （2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results PASS）；大样本 G0/
   GPU benchmark/GPU A-B 仍属未跑项**（见上）。
4. **`test_memory_monitor`（需 ~40GB 显存）、原生 float `.so`、CUDA alloc ledger 构建未跑**；
   CUDA 默认构建的 AllocLedger 不跟踪 cudaMalloc（`live_*` 恒 0），因此独立审计目前仅
   CPU 真实台账；`tests/test_p2c_allocation_audit.py` 在 GPU build 下 skip。
5. **GPU benchmark 未重跑；GPU A/B 未单独跑；v2.2 CPU A/B PASS**（`build/p2c_v22_ab.log`，
   45.9 s，parent `b901672` vs head `b1d3f1a-dirty`，expected differences only；fresh 捕获/
   指纹在 `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 旧基线未改）；
   `tests/baselines/benchmark_baseline_gpu_sm120.json` 仍为旧 captured 值。
6. **`computeUnifiedHessian` 内部裸 `cudaMalloc/cudaFree` 保留**（chunk 由冻结 policy/参数
   控制、峰值计入 `hessian_transient` 报告；未全改 RAII）；`reorderVVBlockInterleavedToGrouped`
   亦保留裸分配；`getAmps` 已收口，但 block metadata 仍由 `addBlock` 持久分配、offset cache
   首次/扩容仍有分配/拷贝（均已计入 `ampcalc`/offset_cache 与计划）。
7. **`JITCustom` 静态自门控保留**：analysis/fit 路径由 `policy.jit` 冻结（构造前
   `CTPWA_JIT=1` fail-fast；构造后设置不启用）；直接非 AmpCalc 路径仍 env-gated；JIT
   物化缓存未入计划。
8. **CPU OMP>1 `getFitFractions` ~1e-12 漂移**（既有 `ComputeBF` atomicAdd；`OMP=1` 逐位
   一致；测试容差 CPU `rtol=1e-10/atol=1e-12`、GPU 1e-6）仍在；非计划/账本问题。
9. **`keep_slamp` / trans / var_equal** 规则未变：`keep_slamp` env-only；trans 关闭逐 JP
   早释放但 `keep_slamp=false`；`var_equal`-only early 保持旧行为；`Initialize` 末尾仍
   `releaseStaticCasData()`（保留自由/conjugate 链、释放固定链），仅 keep_slamp 整体跳过。
10. **计划上界保守性**：`batch_api_cache` 事件数取 `batch_api_max_events=max_g(batch_a_events_gpu)`
    （含流式写出 chunk；eff2=10000），offset 尺寸取 layout 长度（≥2，实际 batch API offsets
    size=2）→ `batch_api_ampcalc` 实际 ≤ 计划；`SL/aux/scratch` 等为保守上界；实际
    `getIntensity(20000)` ledger actual=18,697,096 ≤ planned=20,882,100，独立 peak=14,480,184。
    `gram_double`/`gram` 实际==计划但语义仍为 budget；只有 `resident_a` exact。
11. **AllocLedger 口径限制**：CPU 真实逐指针台账；torch 张量与非 `ctpwa::alloc` 分配不计；
    窗口内不要求 live==0（既有 `computeSLAmps`/`invalidateBatchCaches`/`precomputeJacobian`
    每次 free+realloc）；旧→新 alloc 次数对照中 custom_p17 旧值 ~484 为按旧 getAmps
    每 block×5×批**预计**（eff2 getFitFractions 旧 63 为实测）；非同一时刻 A/B；CUDA ledger
    build 未跑。
12. **工作树/提交**：v2.2 源码/测试已提交 **`c807d73`**（`fix(p2c): close two remaining
    review blockers (batch API plan coverage + getAmps transient allocations)`，24 files，
    +2921/-377，含新增 `tests/test_p2c_allocation_audit.py`）；文档改动（本文件、
    `ARCHITECTURE_REFACTOR_PLAN.md`、`doc/architecture-m2-notes.md`、`CHANGELOG.md`、
    `doc/architecture-m2-phase2c-hardening.md`）由 lead 做 docs commit；
    `doc/architecture-m2-phase2c-hardening.md` 已在 v2.1 文档提交 `b1d3f1a` 经 `git add -f`
    纳入跟踪，v2.2 直接 add 即可；`ctpwa/_cuda.so.bak-before-abl` 不提交。v2.1 代码
    `6526b85`、文档 `b1d3f1a` 历史保留。
