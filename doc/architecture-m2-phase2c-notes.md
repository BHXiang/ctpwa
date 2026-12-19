# Phase 2C 实施记录：Fit/Resident ExecutionPlan、完整内存账本与 Backend 原语（G2C）

> 分支：`refactor/model-runtime-m1`；Phase 2C 初版代码/测试提交 `ae56cd1`（父提交 `06402a7`），
> v2.1 复审加固源码/测试提交 **`6526b85`**；本文档随后的 docs 提交落盘。
> 日期：2026-12-19
> 依据：`ARCHITECTURE_REFACTOR_PLAN.md` §1.3/§3.3.4/§3.3.7/§4/§5 Phase 2C/§7；
> M2 交接：[doc/architecture-m2-notes.md](architecture-m2-notes.md) §1.5/§2.5/§4.4；
> M1 证据：[doc/architecture-m1-notes.md](architecture-m1-notes.md)、
> [doc/architecture-m1-ab.md](architecture-m1-ab.md)、
> [doc/architecture-m1-baseline.md](architecture-m1-baseline.md)。
>
> **当前状态（2026-12-19，v2.1 复审加固后；下文“初版状态”保留 `ae56cd1` 时点记录）**：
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
>   真实多卡硬件、`test_memory_monitor`、原生 float `.so`、CUDA alloc ledger 仍未跑。
> - **正式签收**：复审意见已实现并附证据，**正式签收待维护者/剩余硬件门禁**；本文件不代签，
>   不写“G2C 已签收”。M2 既有 G2A/G2B 结论不变（G2B helper 复核项已补）；Phase 2 整体仍
>   不宣称全部完成。
> - 详细关闭矩阵/18-region 表/ExecutionPolicy/实际 vs 计划证据/残余边界见 **§9** 与
>   [doc/architecture-m2-phase2c-hardening.md](architecture-m2-phase2c-hardening.md)。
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
> - **真实多卡/集群/大样本：未运行**（本机仅 1 卡；仅纯 host fake 2/3 卡放置测试）。
> - **正式签收：待维护者确认**（本文件不代签，不写成“G2C 已签收”）。
> - **G0/G1/G2A/G2B 签收边界不变**：G0 仍缺大样本性能基线与真实多卡 GPU 门禁；G1 阻断项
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

- **真实多卡 GPU、集群、大样本性能基线未运行**（G0 仍缺）；多卡仅有纯 host fake 2/3 卡
  放置/拆分测试（`test_fit_execution_plan` [4]）。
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
  每卡 need = `plan.per_gpu[g].total_bytes()`（gram 已归 gram_device）；条件不满足显式 FAIL：
  - 设备缺失 → `(device missing)`；不可用 → `(device unavailable)`；
  - `free_memory_known=false` 或 `free_memory==0` → `(free memory query failed)`；
  - `need > free` → FAIL（`failing_buffer` 为最大 region 名）；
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
   ledger；对现有测试/单卡无影响；多 GPU 分摊仍未做（M2 交接）。
3. **JIT 未入账**：`AmpCalc` 默认 JIT 关闭；`CTPWA_JIT=1` 时 `buildFitExecutionPlan` 显式
   抛错（需先扩展预算公式与报告）。`AmpCalc` 报告中的 `jit` 字段在默认路径为 0。
4. **真实多卡/集群/大样本**：本机 0/1 卡；仅 fake 2/3 卡放置与拆分测试；集群/大样本 G0 仍缺。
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

1. **真实多卡 GPU / 集群**：本机仅 1 卡；`test_fit_execution_plan` 只有纯 host fake 2/3 卡
   放置/拆分测试；`makeFitRuntime(n_gpus)`/多卡 reduce 的真实 GPU 回归未跑；
2. **大样本性能基线（G0）**：当前仅单卡小样本 benchmark（§3.4.3）；G0 仍缺大样本基线与
   真实多卡 GPU 门禁；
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
> 维护者确认（本文件不代签）**；G0 仍缺大样本基线与真实多卡门禁，G0/G1/G2A/G2B 签收边界
> 不变，**Phase 2 仍不应说成全部完成**。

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
> A/B 证据齐备；**真实多卡/集群/大样本（G0）、原生 float `.so`、CUDA alloc ledger、
> `test_memory_monitor` 未跑**；**正式签收待维护者确认**，本文件不代签。
> （v2.1 复审加固后的关闭矩阵、18 regions 与实测证据见 §9；本表保留初版时点结论。）

| G2C 条件 | 状态 | 证据/说明 |
|---|---|---|
| 最小 Batch 计划被扩展而非另起一套 Fit 布局 | **实现完成 / CPU + 单卡 GPU 门禁通过** | `RuntimeSpec` v2 在同一 `ExecutionPlan.h/.cu` 中扩展；`BatchExecutionPlan` 保留并由 Phase 2A 测试回归；`FitExecutionPlan` 使用同一 `RuntimeEventLayout`/模型/计划层；无第二套 workspace/布局公式；静态测试禁止 app/fit 残留 `MemoryLayout`/`FitAllocationAdapter`/`buildMemoryLayout`/`planCasKeep`/`gpuEventSplit`/`amplitudeElementBytes`/本地 `PHSP_BATCH`/`writeResultWindowEvents` 等 token（`test_p2c_execution_plan.py`）；`test_runtime_boundaries.py` 校验计划层 host-only、无 virtual、布局只在 ExecutionPlan.cu；CPU/GPU 均通过 |
| Fit 与 batch/ToyMC 场景可以分别构建 `ExecutionPlan`；实际分配消费计划 | **实现完成 / CPU + 单卡 GPU 门禁通过** | `buildBatchExecutionPlan` 拒绝 FitResident；`buildFitExecutionPlan` 仅接受 FitResident；`test_fit_execution_plan` [2]/[3]/[4]/[5]；ToyMC `RuntimeSpec(mode="toymc")` 的 `lastPlan` 行为测试（`test_runtime_boundaries.py::test_runtime_spec_modes_toymc_plan_and_fitresident_guard`）；analysis 分配经 `ExecutionPlanApply`（exact `resident_a`、Gram 按计划、batch A ≤ 计划）；`allocateResidentAmplitudes`/`allocateGram`/`allocateBatchAmplitudes` 对不上计划显式抛错 |
| 分配字节与计划一致（账本对账） | **实现完成 / CPU + 单卡 GPU 门禁通过（有明确未记录项）** | `MemoryLedger`：exact `resident_a` 严格相等；`gram`/`gram_double` 记录 actual==planned（budget 语义）；其余已记录 budget 满足 `actual <= planned`；`test_p2c_execution_plan` 行为用例在 simple/with_trans/constraints_fix/fix_var/free_phsp/eff2/env 覆盖上逐项核对 plan/regions/placement/ledger（CPU final full6 15 + GPU 15 passed）；`initialize` 末尾与 NLL/Hessian/写结果后 `verify()`；**`scan_workspace`/`scan_runtime_cache` 无实际报告接口，保持未记录 budget（明确说明，不冒充已对账）**；**JIT 未入账**（`CTPWA_JIT=1` fail-fast） |
| 设备查询失败显式失败 | **实现完成 / CPU + 单卡 GPU 门禁通过；真实多卡查询未跑** | `query_device_memory` 失败返回 false、不修改输出；`DeviceManager::detect` 置 `free_memory_known=false`；plan 预检（`checkCapacity(plan)`/`evaluate_plan_capacity`）在 unknown/free==0/不可用/缺失时显式 FAIL，消息含 `(free memory query failed)` 等；静态测试禁止 `free_memory>0 ? free : total_memory` 回退；`test_fit_execution_plan` [8] 用 fake `DeviceInfo` 注入查询失败；`test_backend` [8] 验证 query 失败语义；Python `deviceFreeMemoryKnown` 行为测试；GPU 单卡门禁已通过 |
| Phase 2B 临时 Fit 分配适配器已删除，无“唯一全局布局” | **实现完成 / CPU + 单卡 GPU 门禁通过** | `include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h` 及旧 C++/Python 测试已删除；全仓 include/代码 token 静态检查（`test_p2c_execution_plan.py`、`test_m2_boundaries.py`、`test_runtime_boundaries.py`）；`analysis` 不再持有 `memory_layout_`；`DeviceManager` 不再 include `MemoryLayout.h`；`Runtime` 仍不承载唯一全局布局（每个 analysis 一份 plan） |
| 不承诺 CPU/GPU 同时执行 | **保持（未改变）** | 仍为 host 存储 + 分块送 GPU；单进程单后端 `.so`；未引入双后端加载/调度；CPU/GPU 同时执行仍属独立 ADR（PLAN §9 item 4） |
| 完整 `RuntimeSpec` 与后端/精度/模式校验 | **实现完成 / CPU + 单卡 GPU 门禁通过；原生 float `.so` 未跑** | `RuntimeSpec` v2 解析与失败路径（`test_fit_execution_plan` [1]）；Python 只读属性/非法字符串/类型测试（`test_runtime_evaluator.py`、`test_runtime_boundaries.py`）；CUDA double `.so` 的 hybrid/float/double 精度档与 cuda-only 用例由单卡 GPU 门禁覆盖（`p2c_gpu_numfloat.log` 等）；原生 float `.so` 未构建/未验证 |
| `MemoryLedger`/失败路径/设备放置测试 | **CPU/纯 host + 单卡 GPU 完成；真实多卡未跑（v2.1 见 §9）** | CPU/GPU 单卡 1 卡、fake 2/3 卡放置；`evaluate_plan_capacity` 失败注入；`MemoryLedger` 超预算/未记录 exact/未知 region 抛错；真实多卡/集群未跑（G0） |
| G2C 门禁证据（GPU 门禁 / A-B / benchmark） | **单卡 GPU 通过；A-B PASS；benchmark 已重跑；真实多卡/大样本未跑** | 单卡 GPU 12 批 **794 passed / 10 skipped / 1 xfailed**（约 45.8 min，§3.4.1）；GPU golden 4 配置（§3.4.2）；GPU fingerprint 7/7 一致（§3.4.2）；benchmark 4 配置重跑写回（§3.4.3）；M1-M2 A/B（CPU）PASS（§3.4.4）；**未跑**：真实多卡/集群、大样本 G0、原生 float `.so`、CUDA alloc ledger、`test_memory_monitor`（§3.5） |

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
| 真实多卡/集群/大样本未回归 | 仅纯 host fake 2/3 卡放置/拆分；单卡 GPU 门禁/benchmark 已完成 | 集群多卡回归；G0 大样本基线；不得宣称多卡已验证 |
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
| 正式签收边界 | G0/G1/G2A/G2B/G2C 均未由维护者正式签收；G0 仍缺大样本/真实多卡；Phase 2 未全部完成 | 维护者确认；本文件与 PLAN 不代签；G0 缺口补齐前不宣称 Phase 2 完成 |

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
- **PENDING（仅真正未跑项；不宣称）**：真实多卡 GPU/集群、大样本性能基线（G0）、原生
  float `.so`、`CTPWA_ALLOC_LEDGER=1` 的 CUDA 构建、`test_memory_monitor`（~40 GB）；另有
  GPU 覆盖边界（`test_cpu_*` CPU-only、GPU 脚本外个别文件未在 GPU 跑，CPU 已覆盖）与真机
  JIT 泄漏（既有）。
- **正式签收**：由维护者确认；**本文件不代签**。G2C 的实现/CPU/单卡 GPU/A-B/benchmark 证据
  已齐备，但**正式签收仍待维护者**；G0 仍缺大样本基线/真实多卡门禁，G0/G1/G2A/G2B 签收
  边界不变，**不应写成“G2C 已签收”或“Phase 2 全部完成”**。G0/G1 缺口与 M1/M2 历史状态
  见 `ARCHITECTURE_REFACTOR_PLAN.md` 顶部与 `doc/architecture-m2-notes.md` §3.6/§4.4/§5。

---

## 9. Phase 2C 复审加固（v2.1，2026-12-19；session-69ecb397 复审意见）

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
   与 PLAN 不代签，不写成“G2C 已签收”或“Phase 2 全部完成”。G0 仍缺大样本基线/真实多卡门禁；
   G0/G1/G2A/G2B 签收边界不变；M2 初版 G2A/G2B 结论不改写（本轮补齐 G2B helper RAII 残余；
   G2A 未触碰）。
2. **真实多卡硬件未跑**：只做纯 host fake 2/3 卡放置/公式测试与单卡 GPU；多卡实际 P2P/
   reduce、多卡 scan context 峰值、多卡 GPU 内存行为均未在真机验证（多卡结论仅来自计划公式
   与 fake 设备测试）。
3. **GPU 单卡 hybrid 已确认；多卡实际峰值未验证**：CPU build 为 double（`float_amps=false`）；
   本轮 CUDA double `.so` hybrid 档（`floatAmps=True`）已在单卡 RTX 5060 8GB 上实测 4 配置
   （§9.4.5）：`hessian_transient`/`output_full`/`gram_workspace`/`output_workspace`/
   `scan_workspace`/`scan_runtime_cache`/`nll_workspace` 均 `actual ≤ planned`、ledger verify
   通过（free_phsp streaming `gram_workspace` 2,880,256/2,880,256；with_trans interf
   `output_full` 4,640,228/4,640,380）。**真实多卡**的 actual 峰值仍未跑，仍只有 fake 2/3 卡
   公式；不把单卡 GPU/hybrid 证据夸大为多卡已验证。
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
  新增 `doc/architecture-m2-phase2c-hardening.md` 被 `.gitignore` 忽略，提交时需
  `git add -f doc/architecture-m2-phase2c-hardening.md`（lead 处理）。
- `doc/architecture-m2-phase2c-notes.md` 既有 §1–§8 保留为初版历史；§9 为 v2.1 权威更新。
  CHANGELOG 新条目已回填代码/测试 commit `6526b85`；文档本身尚未提交，由 lead 做 docs commit
  （当前工作树仅有文档修改 + ignored 新文档 + 未跟踪备份 `ctpwa/_cuda.so.bak-before-abl`）。
- 既有 Phase 2A/2B 结论不改写；M1/M2 历史文档中“2C 未完成”的时点表述仍由顶部状态与 §9 覆盖。
