# Phase 2C 复审加固（v2.1）评审响应附录

> 日期：2026-12-19（晚）
> 分支：`refactor/model-runtime-m1`（初版 Phase 2C 代码/测试提交 `ae56cd1`；本附录对应的
> v2.1 加固源码/测试提交 **`6526b85`**（`fix(p2c): close Phase 2C review findings
> (G2B RAII + G2C plan/ledger hardening)`，47 files）；文档改动由 lead 做 docs commit）
> 评审来源：session-69ecb397 对 Phase 2A/2B/2C 的独立复审（G2A 可签收；G2B helper 内部 RAII
> 残余；G2C 3.1–3.4 阻断 + 6 类专项测试建议）
> 主记录：[doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md) §9；
> 计划：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md)；
> M2 索引：[doc/architecture-m2-notes.md](architecture-m2-notes.md) §5。
> 本文件在 `.gitignore` 忽略范围内（`doc/` 未整体白名单），**提交时需 `git add -f`**。

## 0. 当前状态（如实）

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
  跑**；真实多卡硬件、`test_memory_monitor`、原生 float `.so`、CUDA alloc ledger 仍未跑。
- **正式签收**：复审意见已实现并附证据，**G2C 正式签收待维护者/剩余硬件门禁**；本文件不代签，
  不写“G2C 已签收”或“Phase 2 全部完成”。G0 仍缺大样本性能基线与真实多卡 GPU 门禁；
  G0/G1/G2A/G2B 签收边界不变；M2 初版 Phase 2A/2B 结论不改写（本轮补齐 G2B helper 残余）。

## 1. 复审结论与关闭矩阵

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

1. **正式签收**：G2C 正式签收待维护者/剩余硬件门禁；G0 仍缺大样本基线/真实多卡；G0/G1/G2A/G2B
   边界不变；Phase 2 整体未宣称完成。
2. **真实多卡硬件未跑**：仅纯 host fake 2/3 卡公式/placement + 单卡 GPU；真实多卡 P2P/reduce、
   多卡 scan context 实际峰值未验证（多卡结论仅来自计划公式与 fake 设备测试）。
3. **GPU 单卡 hybrid 已确认；多卡 actual 未验证**：单卡 RTX 5060 hybrid 4 配置实测
   actual≤planned（§4/notes §9.4.5；free_phsp streaming `gram_workspace`=plan；with_trans
   interf `output_full` 4,640,228/4,640,380）；**真实多卡 actual 峰值未跑**，不把单卡证据
   夸大为多卡已验证。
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
- 提交：源码/测试已提交 `6526b85`；新增 `doc/architecture-m2-phase2c-hardening.md` 被
  ignored，需
  `git add -f doc/architecture-m2-phase2c-hardening.md`；`doc/architecture-m2-phase2c-notes.md`
  已跟踪；`ctpwa/_cuda.so.bak-before-abl` 不提交；本文件作者未 commit，文档由 lead 统一提交。
