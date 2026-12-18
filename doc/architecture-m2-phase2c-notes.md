# Phase 2C 实施记录：Fit/Resident ExecutionPlan、完整内存账本与 Backend 原语（G2C）

> 分支：`refactor/model-runtime-m1`；Phase 2C 代码/测试提交 `ae56cd1`（父提交 `06402a7`），
> 本文档与 benchmark 归档随后的 docs 提交落盘。
> 日期：2026-12-19
> 依据：`ARCHITECTURE_REFACTOR_PLAN.md` §1.3/§3.3.4/§3.3.7/§4/§5 Phase 2C/§7；
> M2 交接：[doc/architecture-m2-notes.md](architecture-m2-notes.md) §1.5/§2.5/§4.4；
> M1 证据：[doc/architecture-m1-notes.md](architecture-m1-notes.md)、
> [doc/architecture-m1-ab.md](architecture-m1-ab.md)、
> [doc/architecture-m1-baseline.md](architecture-m1-baseline.md)。
>
> **当前状态（2026-12-19；GPU/A-B/benchmark 数字已补入）**：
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
   `RegionBudget`（15 个 region）、分块策略、放置与 `buildFitExecutionPlan`；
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
- **`scan_workspace` / `scan_runtime_cache` 未记录实际值**：这两块是
  `BatchIntegrals`/`MatrixErrors` 内部瞬态 `cudaMalloc` 缓冲，当前没有实际字节报告接口；
  `MemoryLedger` 明确保留为未记录 budget，计划预算仍在 `FitExecutionPlan` 中约束（§2.3/§2.8）。
- **`getIntensity`/`generateMC` 的独立 batch 上下文不计入 fit ledger**：它们走 fit runtime
  内部的 1-GPU batch 上下文，不属于 `FitExecutionPlan` 管理的 fit/resident 分配；也不承诺
  多 GPU 分摊（沿用 M2 已知限制，见 M2 notes §2.5 item 2）。
- **AmpCalc JIT 未入账**：默认 JIT 关闭；`buildFitExecutionPlan` 在 `CTPWA_JIT=1` 时显式抛错
  （需先扩展预算公式）；因此**不能声称 JIT 已纳入账本**。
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

### 2.2 Fit/Resident 计划：`FitExecutionPlan` / `GpuMemoryPlan` / `RegionBudget`（P2C.2）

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

### 2.3 MemoryLedger 对账协议（P2C.2/P2C.4，INV-05）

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

### 2.8 明确未纳入账本/未实现项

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

| G2C 条件 | 状态 | 证据/说明 |
|---|---|---|
| 最小 Batch 计划被扩展而非另起一套 Fit 布局 | **实现完成 / CPU + 单卡 GPU 门禁通过** | `RuntimeSpec` v2 在同一 `ExecutionPlan.h/.cu` 中扩展；`BatchExecutionPlan` 保留并由 Phase 2A 测试回归；`FitExecutionPlan` 使用同一 `RuntimeEventLayout`/模型/计划层；无第二套 workspace/布局公式；静态测试禁止 app/fit 残留 `MemoryLayout`/`FitAllocationAdapter`/`buildMemoryLayout`/`planCasKeep`/`gpuEventSplit`/`amplitudeElementBytes`/本地 `PHSP_BATCH`/`writeResultWindowEvents` 等 token（`test_p2c_execution_plan.py`）；`test_runtime_boundaries.py` 校验计划层 host-only、无 virtual、布局只在 ExecutionPlan.cu；CPU/GPU 均通过 |
| Fit 与 batch/ToyMC 场景可以分别构建 `ExecutionPlan`；实际分配消费计划 | **实现完成 / CPU + 单卡 GPU 门禁通过** | `buildBatchExecutionPlan` 拒绝 FitResident；`buildFitExecutionPlan` 仅接受 FitResident；`test_fit_execution_plan` [2]/[3]/[4]/[5]；ToyMC `RuntimeSpec(mode="toymc")` 的 `lastPlan` 行为测试（`test_runtime_boundaries.py::test_runtime_spec_modes_toymc_plan_and_fitresident_guard`）；analysis 分配经 `ExecutionPlanApply`（exact `resident_a`、Gram 按计划、batch A ≤ 计划）；`allocateResidentAmplitudes`/`allocateGram`/`allocateBatchAmplitudes` 对不上计划显式抛错 |
| 分配字节与计划一致（账本对账） | **实现完成 / CPU + 单卡 GPU 门禁通过（有明确未记录项）** | `MemoryLedger`：exact `resident_a` 严格相等；`gram`/`gram_double` 记录 actual==planned（budget 语义）；其余已记录 budget 满足 `actual <= planned`；`test_p2c_execution_plan` 行为用例在 simple/with_trans/constraints_fix/fix_var/free_phsp/eff2/env 覆盖上逐项核对 plan/regions/placement/ledger（CPU final full6 15 + GPU 15 passed）；`initialize` 末尾与 NLL/Hessian/写结果后 `verify()`；**`scan_workspace`/`scan_runtime_cache` 无实际报告接口，保持未记录 budget（明确说明，不冒充已对账）**；**JIT 未入账**（`CTPWA_JIT=1` fail-fast） |
| 设备查询失败显式失败 | **实现完成 / CPU + 单卡 GPU 门禁通过；真实多卡查询未跑** | `query_device_memory` 失败返回 false、不修改输出；`DeviceManager::detect` 置 `free_memory_known=false`；plan 预检（`checkCapacity(plan)`/`evaluate_plan_capacity`）在 unknown/free==0/不可用/缺失时显式 FAIL，消息含 `(free memory query failed)` 等；静态测试禁止 `free_memory>0 ? free : total_memory` 回退；`test_fit_execution_plan` [8] 用 fake `DeviceInfo` 注入查询失败；`test_backend` [8] 验证 query 失败语义；Python `deviceFreeMemoryKnown` 行为测试；GPU 单卡门禁已通过 |
| Phase 2B 临时 Fit 分配适配器已删除，无“唯一全局布局” | **实现完成 / CPU + 单卡 GPU 门禁通过** | `include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h` 及旧 C++/Python 测试已删除；全仓 include/代码 token 静态检查（`test_p2c_execution_plan.py`、`test_m2_boundaries.py`、`test_runtime_boundaries.py`）；`analysis` 不再持有 `memory_layout_`；`DeviceManager` 不再 include `MemoryLayout.h`；`Runtime` 仍不承载唯一全局布局（每个 analysis 一份 plan） |
| 不承诺 CPU/GPU 同时执行 | **保持（未改变）** | 仍为 host 存储 + 分块送 GPU；单进程单后端 `.so`；未引入双后端加载/调度；CPU/GPU 同时执行仍属独立 ADR（PLAN §9 item 4） |
| 完整 `RuntimeSpec` 与后端/精度/模式校验 | **实现完成 / CPU + 单卡 GPU 门禁通过；原生 float `.so` 未跑** | `RuntimeSpec` v2 解析与失败路径（`test_fit_execution_plan` [1]）；Python 只读属性/非法字符串/类型测试（`test_runtime_evaluator.py`、`test_runtime_boundaries.py`）；CUDA double `.so` 的 hybrid/float/double 精度档与 cuda-only 用例由单卡 GPU 门禁覆盖（`p2c_gpu_numfloat.log` 等）；原生 float `.so` 未构建/未验证 |
| `MemoryLedger`/失败路径/设备放置测试 | **CPU/纯 host + 单卡 GPU 完成；真实多卡待补** | CPU/GPU 单卡 1 卡、fake 2/3 卡放置；`evaluate_plan_capacity` 失败注入；`MemoryLedger` 超预算/未记录 exact/未知 region 抛错；真实多卡/集群未跑（G0） |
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

## 7. 工作树文件清单（提交前核对）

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
