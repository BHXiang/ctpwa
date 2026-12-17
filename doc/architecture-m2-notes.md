# M2 实施记录：Phase 2A（G2A）与 Phase 2B（G2B）

> 分支：`refactor/model-runtime-m1`（M2 在 M1 提交 `32803dd`/`a2cbc88` 上继续）
> 日期：2026-12-17
> 依据：`ARCHITECTURE_REFACTOR_PLAN.md` §5 Phase 2A/2B、§3.3.4/§3.3.5、§7；
> M1 交接：[doc/architecture-m1-notes.md](architecture-m1-notes.md) §5；
> G2A/G2B 设计侦察：[doc/architecture-m2-phase2b-design.md](architecture-m2-phase2b-design.md)。

## 1. Phase 2A（G2A）交付摘要

### 1.1 新增接口与文件

| 文件 | 内容 |
|---|---|
| `include/runtime/ExecutionPlan.h` / `src/runtime/ExecutionPlan.cu` | `RuntimeBackend`/`RuntimePrecision`、`RuntimeSpec`、`ResolvedRuntimeSpec`、`BatchExecutionPlan`、`resolveRuntimeSpec()`、`buildBatchExecutionPlan()`；运行期尺寸/偏移/字节预算的唯一来源 |
| `include/runtime/AmpProgram.h` / `src/runtime/AmpProgram.cu` | 不可变 host `AmpProgram`（chain×JP 节点/Amp2BD、共振组合模板、fix_var/free_var/trans/var_equal 绑定、`var_range_override`、final state order、polarization map）；`MomentaBatch` |
| `include/runtime/Runtime.h` / `src/runtime/Runtime.cu` | `RuntimeBuilder`（持有 `shared_ptr<const AmpProgram>`）、`AmplitudeRuntime`（独占 AmpCalc/AmpCasDecay/A 表/workspace）、`AmpEvaluator`（move-only owning PImpl） |
| `src/app/main.cu` | Python 绑定：`RuntimeSpec`、`RuntimeBuilder`、`AmpEvaluator`、`AmplitudeRuntime`、`AmplitudeDerivativeBlock`；`THPVariable_Check` 支持 torch.Tensor 入参 |
| `include/config/Info.cuh` / `.cu` | 只读视图 `configParser()`/`dataOrder()`/`globalMaxL()`（供 `AmpProgram` 读取元数据，不读数据文件） |
| `include/amplitude/AmpGen.cuh` / `.cu` | 支撑接口：`AmpCasDecay::setNGpuTables()`/`prepareModelIndices()`；`nGpuTables()` hint；`computeSLAmps` 清空 `nEvents_` 并校验 prepared 索引；`AmpCalc::invalidateBatchCaches()` 与 `reComputeAmps` 容量不足重分配 |
| `setup.py` | `SOURCES_CORE` 加入三个 runtime TU；CPU/CUDA include 路径加入 `include/runtime` |

### 1.2 合同与语义

- **独立于数据/analysis**：`RuntimeBuilder` 只从 `DecayInfo + ParameterPlan` 构建；不读 data/phsp/bkg、
  不依赖 `EventData`、不构造 `analysis`；`AmpProgram` 为不可变 host 蓝图，不含设备指针。
- **RuntimeSpec / BatchExecutionPlan**：
  - Phase 2A 只支持 `device=0, n_gpus=1, batch_mode=true`；多卡/Fit/Resident 计划留待 2C；
  - CPU 构建：`auto/hybrid/float/double` 均归一到 `double`（`float_amps=false`）；
    CUDA double `.so`：`auto/hybrid`→`hybrid`（`float_amps=true`），`double`→全 double，
    `float` 显式抛错（全 float 档 Phase 2A 未接）；后端不符/多设备/device!=0 显式抛 `RuntimeError`；
  - `batch_size > 0` 为固定上限：`N > batch_size` 显式抛错，不在内部再分块；`N=0` 合法；
  - A 表、强度输出、workspace 的实际分配全部取自 `BatchExecutionPlan` 的字节数/偏移；
  - 偏移口径与旧 `getIntensity` 一致：`events_offsets[0]={0,N}`、`amp_offsets[0]={0,N*n_polar*n_amplitudes}`。
- **Runtime 所有权**：
  - `RuntimeBuilder::makeRuntime/makeEvaluator` 每次创建独立 `AmplitudeRuntime`（独立 AmpCalc/cas/A 表/
    workspace/offset），无进程级 static 缓存/单例；
  - `AmpEvaluator` PImpl + `unique_ptr<AmplitudeRuntime>`，move-only、不可 copy；公共窄接口只有
    `intensity`（+ 只读 spec/plan/program 摘要）；不暴露 workspace/ampCalc/runtime 指针；
  - `AmplitudeRuntime` 另提供内部拟合接口 `evaluateAmplitudes`/`amplitudeDerivatives`/`ampCalc()`：
    区分 ∂A/∂θ 与 NLL gradient/Hessian；`amplitudeDerivatives` 目前返回 block 布局描述，导数数值留在
    runtime workspace（Phase 2B/2C fit 层消费）。
- **跨 batch 正确性**：复用同一 runtime 时每次 evaluate 先 `AmpCalc::invalidateBatchCaches()`
  （清 d_dF/d_prop6/d_T/d_kin/d_static，保留 blocks/slots/JIT 计划），强制按当前 momenta/N 重建；
  不调用 release/重注册。
- **固定相位/耦合向量**：`intensity` 在 host 按 `ParameterPlan::coupling`（`CouplingMap`）重建
  `v_ext`（`v[a]=ratio[a]*p[chain[a]]*Π p[nChainFree+s]`，与 `multiplicativeCouplingKernel` 同序），
  不依赖 `Parameters` 的设备耦合矩阵；float2 A 经 `upcastAmpSegToDouble` 后走 `computeTotalIntensity`。
- **model/plan 一致性**：`AmpProgram::build` 逐项校验 chain/block/site/nSL/free/fix_var/trans/var_equal/
  极化/耦合尺寸；不一致显式抛 `std::runtime_error`（不产生半可用程序）。`Data.order` 为空时显式拒绝
  （运行期需要最终态列序）。

### 1.3 验证结果

环境：Linux/WSL2，16 CPU 线程；GPU = NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；Python 3.12，
torch 2.12.0+cu132，ROOT 6.40.02。

**CPU（`_cpu.so`, backend=cpu, precision=double）**

- `pytest tests/test_runtime_evaluator.py tests/test_runtime_isolation.py tests/test_runtime_boundaries.py tests/test_runtime_core.py tests/test_runtime_program.py -q`
  → **121 passed**（evaluator 55、isolation 6、boundaries 24、core 5、program 31）。
- 回归（AmpGen 修改后）：`test_parameter_plan.py test_state_interleaving.py test_sampling_math.py
  test_static_model_baseline.py test_config_validation.py test_architecture_boundaries.py
  test_model_host_only.py` → **295 passed, 1 skipped, 1 xfailed**（xfail 为既有 B4 strict 路径）。
- 独立构造/parity 覆盖：134/134 有效 `config × plan` 成功构建 RuntimeBuilder+makeRuntime；
  42 个 `Data.order=[Kp,Km,eta]` config 的 runtime.intensity vs `analysis.getIntensity` 全一致
  （多组逐位 0）；4 个 parity config × FREEPARAMS/VSPACE 逐位 0。

**GPU（`_cuda.so`, backend=cuda, precision=double/hybrid）**

- CUDA 构建成功（RTX 5060 sm_120；含 `main.cu` nvcc 绑定修复，见 §1.4）。
- `pytest tests/test_runtime_evaluator.py tests/test_runtime_isolation.py test_runtime_boundaries.py
  test_runtime_core.py test_runtime_program.py -q`（`CTPWA_DEVICE=cuda`）→ **121 passed**
  （耗时 293.5 s；含 hybrid float2 A/upcast、GPU parity、跨 batch 复用、实例隔离）。
- M1 阶段 GPU 门禁：2A 提交时已验证既定 6 批 264 passed / 9 skipped / 1 xfailed、新增 M1 测试
  295 passed、GPU baseline slow 7 配置通过；2B 合并后已用新 `_cuda.so` 完整复跑，见 §3.2。

### 1.4 关键实现决策/兼容性修复

1. **nvcc + pybind11 3 的 `py::init(factory)` 二义性**：`pybind11::enum_` 与 `py::init(function pointer)`
   在 nvcc TU 中均出现模板二义性（CPU g++ 正常）。处理：
   - `ParameterizationSpec` 用轻量值包装 `ParameterizationSpecPy`（保留 FREEPARAMS/VSPACE、`__eq__`/
     `__int__`/`__index__`/`__hash__`）；C++ 侧仍为 `ctpwa::ParameterizationSpec`；
   - `RuntimeSpec` 改用真实字符串构造函数绑定；`RuntimeBuilder` 用重载构造函数
     （`(DecayInfo)`、`(DecayInfo,int)`、`(DecayInfo,ParameterPlan)`、`(DecayInfo,nullptr_t)`）替代
     factory；`ParameterizationSpec` 作为 `int` 经 `__index__` 匹配 `int` 重载。
   - `Runtime.h`/`AmpProgram.h` 中 `DecayInfo`/`AmpCalc` 前向声明位于全局命名空间（它们实际在 `::`）。
2. **torch.Tensor 入参**：`pybind11::isinstance<torch::Tensor>` 对 PyTorch 自定义 type_caster 恒 false；
   改用 `THPVariable_Check`（`<torch/csrc/autograd/python_variable.h>`），nested list 仍支持。
3. **invalidateBatchCaches**：不在 `AnalysisState`/NLL 路径使用；只由 batch runtime 在每次 evaluate 开头调用，
   旧 resident 路径（不调用）行为/数值不变。
4. **AmpCasDecay::prepareModelIndices**：只用节点粒子 ∪ final_state_order 建字母序索引，使
   `AmpCalc::addBlock` 在无 momenta 时可注册；`computeSLAmps` 会在 prepared 后校验粒子集合一致。

### 1.5 已知限制/未覆盖

- **多 GPU**：本机仅 1 张 GPU；runtime Phase 2A 显式拒绝 `n_gpus>1`（2C 扩展）；多卡 GPU 门禁未运行。
- **原生 float `.so`**：未构建/测试；`resolveRuntimeSpec` 已给出映射（auto/hybrid/float→float，
  double→报错），GPU 路径未验证。
- **Phase 2A 不承诺**：Fit/Resident ExecutionPlan、显存预检（2C）、NLL 集成（2B）。
- **M1 旧 GPU 门禁复跑**：AmpGen 支撑改动后已在 2B 合并后完整复跑（结果记录于 §3.2；合计见 §3.3）。
- **M1 复核底座修复（2026-12-17 夜间）**：纯 host 模型层、`setFitMode`/显存预检/K1_1410 等
  小修后的最终构建与门禁复跑由 lead 收口；clean-parent `b901672` vs HEAD 的静态/打印/ROOT A/B
  见 [doc/architecture-m1-ab.md](architecture-m1-ab.md) 与
  [doc/architecture-m1-notes.md](architecture-m1-notes.md) §7；GPU 小样本 benchmark 已归档
  `tests/baselines/benchmark_baseline_gpu_sm120.json`（captured 2026-12-17T17:23:08Z；
  cuda build `60d3296-dirty / 16:54:56Z`；`simple`/`with_trans`/`eff2`/`ident4`；单卡小样本，
  非大样本/多卡 Gate）。**M2 的结论与验证记录不变**。
- 既有非本次引入：`src/model/JITCustom.cu` 的 `jitPrepareGrad` 每次调用 `cudaMalloc` 未释放旧指针
  （CUDA JIT 路径，长期多次调用累积小量泄漏；建议单独修）。

## 2. Phase 2B（G2B）

### 2.1 新增状态层（EventData / AnalysisState / FitSnapshot）

| 文件 | 职责 |
|---|---|
| `include/app/EventData.h` / `src/app/EventData.cu` | 不可变数据侧状态：四动量、设备权重所有权、Σw、resident layout/offsets、`AmplitudeLayout` 几何、data order/particles/data files；`EventDataBuilder` 唯一构造入口；`release()` 幂等且上下文失效只 disarm |
| `include/app/AnalysisState.h` / `src/app/AnalysisState.cu` | θ / 常驻 A（`AmplitudeCache`）/ phsp Gram（`GramCache`）+ epoch/版本/ready；`ensureAmplitudes(theta)`、`ensureGram()`、`snapshot(event_data)`、`invalidateAll()`、`release()`；ops 注入（不直接调 CUDA/kernel，不拥有数据/权重/模型/workspace） |
| `include/app/FitSnapshot.h` | 调用作用域只读视图：非 owning、不可 copy/move、weak token 防 UAF、epoch+θ/A/Gram 版本检查；不进 pybind/Writer；失效后访问器抛 `std::logic_error` |
| `tests/cpu_backend/test_analysis_state.cpp` | host/CPU C++ 单测（假 ops）：17 cases / **539 checks passed** |

同步与失效语义（详见 `AnalysisState.h` 头部表）：

- `ensureAmplitudes(theta)`：nθ>0 时保守重算 A + ∂A/∂θ（不在 NLL 热路径做 D2H 比较），成功后
  `theta_version++/amp_version++/epoch++`、`gram_ready=false`；ops 抛错则全部 ready 清 false、
  `amp_version++/gram_version++/epoch++`，下次 ensure 可原地恢复；nθ==0 已就绪时 no-op。
- `ensureGram()`：仅当 `gram_ready==false` 时重建；成功后 `gram_version++/epoch++`；
  `phsp_freed` 流式模式不能从常驻 A 重建（构造期固定 Gram），显式报错并推进版本。
- `FitSnapshot` 访问器先校验 token/epoch/版本；任何 ensure/invalidate/release 都使旧 snapshot 失效。
- 状态层无 NLL 热路径额外开销：free-θ NLL 只调用 `ensureAmplitudes`，不重建 Gram。

### 2.2 Runtime Fit/Resident 扩展

`include/runtime/Runtime.h` / `src/runtime/Runtime.cu` 在 Phase 2A 基础上新增 **Fit/Resident 内部接口**
（不绑定 Python 公共 API）：

- `RuntimeBuilder::makeFitRuntime(n_gpus, primary_dev=0, precision="auto")`：analysis 专用的**唯一** runtime；
  精度按旧 `Initialize.cu` 完整映射（CPU 全 double；CUDA double `.so`：auto/hybrid→hybrid、double→double、
  float→全 float（A/dF float2）；float `.so`：double→报错）。`spec()/resolvedSpec()` 反映 fit 口径；
  同时保留独立 1-GPU batch API 上下文供 `getIntensity/generateMC`，不触碰 resident A/dF。
- 内部 `RuntimeContext`（AmpCalc + 每 chain AmpCasDecay）工厂：批次 API 上下文、Fit 上下文（多 GPU）、
  按 k 懒建缓存的 batch-scan 上下文（`evaluateBatchAmplitudes`，供 BatchIntegrals/ResultBuilder/MatrixErrors
  的显式批扫描；每次 `invalidateBatchCaches`，与 fit/resident 隔离）。
- `evaluateResidentAmplitudes(ResidentMomentaBatch(View), A_ptrs)`：按 `AmpProgram` 初始模板物化 resident A
  到 AnalysisState 拥有的缓存（runtime 不拥有 A），语义与旧 `calculateAmplitudes` 初始物化一致；
  `ResidentMomentaBatchView` 零拷贝（不复制全量 momenta）；兼容 `readMomentaFromDat` 的额外初态键；
  early static release 按 chain×JP keep 集等价实现，全部完成后统一 `releaseStaticCasData()`。
- `recomputeResidentTheta(theta_dev, A_ptrs, offsets)`：仅按 device θ 指针重算 resident A + ∂A/∂θ 表
  （`AmpCalc::reComputeAmps`），不重建 SL 表、不 D2H；供 free-θ NLL/ensureAmplitudes 热路径。
- `evaluateBatchAmplitudes(...)`：任意 batch 的 A 表写入调用方缓冲（`theta_dev` 可选）；不触碰 fit/resident。
- 多 GPU：本机仅 1 卡；CPU harness 模拟 k=2/k=1 多卡上下文并验证逐 GPU 一致；GPU 多卡门禁未运行。

### 2.3 analysis 集成（G2B 主体）

- **成员归属**：`EventData event_data_`（四动量/权重/Σw/resident layout/几何）、`AnalysisState state_`
  （θ/A/Gram/版本）、`std::unique_ptr<AmplitudeRuntime> runtime_`（唯一 fit runtime）。
  删除 `event_layout_`、`amplitudes_`、`Vp4_all_`、裸权重/Σw、`amp_calc_`、`FitState.theta` 与
  `calculateAmplitudes` 的模型展开（`AmpCasDecay/Amp2BD` 构造已完全移入 runtime）。
- **初始化**：`Initialize.cu` 读数据 → `EventDataBuilder`（geometry/events/momenta/weights）→
  `FitAllocationAdapter` 分配 resident A/Gram → `runtime_->evaluateResidentAmplitudes(...)` →
  构建 Gram（resident `buildPhspGramResident`；`phsp_freed` 流式用局部 layout + batch eval）→
  `state_.adoptCaches(A, Gram, initial_theta_dev, ops)`；`ops` 闭包分别接
  `recomputeResidentTheta`（失败重建）/ `rebuildPhspGram`。
- **唯一同步协议**：
  - `getNLL`：校验 → free-θ `ensureAmplitudes(theta)`（不 ensureGram）；nθ==0 `ensureGram()` →
    `FitSnapshot` + `NLLFunction`（runtime `ampCalc()`；NLLFunction 已删除内部 `reComputeAmps`）。
  - `getHessian`：`ensureAmplitudes(theta)` + `ensureGram()` → `FullHessian`（已删除内部重算/Gram 重建）；
    成功后 state θ/A/Gram 均为 params θ，**不回退旧 θ**（B4 修复）。
  - `reCalcAmp`：`ensureAmplitudes(theta)` + `ensureGram()`。
  - `getFitFractions`/`getEfficiency`：用 state 当前 θ 与 A；缺显式 Hessian 且需要 B̄ 时 `ensureGram()`
    （D3；显式 `hessian_in` 保持快路径但 Gram 不 ready 时也会确保）。
  - `computeMatrixErrors`：先 ensure A/Gram 到 params θ；`MatrixErrors` 的 set/get_theta 改为局部 θ 镜像
    （不写 state/EventData）；批积分走 runtime batch eval + 局部 offsets；结束 state 保持 params θ。
  - `writeResult`/`writeInterfResult`：校验（非法 params/H dtype/shape 在任何状态/文件变更前抛错）→
    ensure A/Gram → `FitSnapshot` 调用作用域内构建 `FitResult`（局部 `EventLayout` 副本 + 非 owning
    `AmplitudeStore` 视图——`DevBuffer::view`/`MultiGpuStorage::set_views`——+ EventData 权重/四动量）→
    MatrixIntegrator/computeMatrixErrors（显式 H）→ 关闭 snapshot → `RootResultWriter` 只写 host `FitResult`；
    ResultBuilder 流式分支的 offset 改写只落在局部副本，EventData 保持不可变。
  - `getIntensity`/`generateMC`：走 fit runtime 的独立 batch 上下文（输入 CPU momenta/params → runtime
    `intensity`），返回 CPU float64 [N]；不触碰 state/A/Gram/EventData layout；保持 θ 依赖与
    writeResult totalweight 同比例。
  - 冷路径优化：`prepareStateAtTheta(allow_skip=true)` 在 state θ_host 与 params 尾段逐值相等且
    A/dF/(需要时)Gram 均 ready 时跳过重算；`getNLL` 热路径不 skip，仍每轮 ensure。
  - `writeInterfResult`：保留功能，C++ 注释与 Python docstring/help 标 `[deprecated]`（删除留 F4 兼容 PR）。
- **分配适配器**：`include/app/FitAllocationAdapter.h`（header-only，`PHASE 2B TEMPORARY`）集中
  resident A/Gram、batch A、事件分卡、流式 phsp 批窗口、`MemoryLayout` 预检公式（原样迁移、不新增公式）；
  删除条件：Phase 2C P2C.2/P2C.4 由 ExecutionPlan 接管后。
- **fit 模块纯化**：`NLLFunction.h` 删除 forward 内 `reComputeAmps`；`FullHessian.cu` 删除内部
  `reComputeAmps` 与 `rebuildPhspGram`（`phsp_freed` 固定 Gram 守卫）；签名与数值计算不变。

### 2.4 G2B 验证结果

> 下列为当前构建结果；最终 GPU 门禁数字见 §3 最终记录。

- **新增 G2B 验收测试**（`tests/test_state_interleaving.py` 改写 + `test_m2_state_protocol.py`、
  `test_m2_write_interf.py`、`test_m2_boundaries.py`，共 35 tests）：CPU **35 passed**。
  - B4 strict xfail 删除并转正：`getNLL(p1)->getHessian(p2)->getFitFractions(cpl1)` 的 A/Gram/θ/FF
    center+error 全部在 θ2；fresh 参考一致。
  - Gram 陈旧（G1/G2/D3）用非零 FF 误差列校准（fresh θ1≈0.01775 / θ2≈0.04605；旧 M1 构建 stale 差
    7.3%/27.8%）；新协议重算后与 fresh 一致。
  - 校验错误先于状态变更；双实例交错隔离；`getIntensity`/`generateMC` 不改 state；流式
    `CTPWA_WR_BATCH`/`free_phsp` 后 resident layout/FF/A 不漂移；writeInterfResult 同口径 + G3 θ 同步 +
    失败恢复；边界静态检查（单 runtime、无模型二次展开、FitSnapshot 私有、Writer 只吃 FitResult、
    deprecated 标记、FitAllocationAdapter 边界等）。
- **既有回归**（G2B 相关 12 文件）：CPU **62 passed, 16 skipped**（skip 为 GPU-only/双卡）。
- **Runtime 2A 回归**：`test_runtime_{evaluator,isolation,boundaries,core,program}.py` → **121 passed**。
- **C++ state 单测**：`test_analysis_state.cpp` → **539 checks passed**（17 cases）。
- **关键数值**：`simple` NLL = `1195.6211628598448`（与 M1 baseline 一致）；B4/Gram/写结果/份额/
  Hessian/效率等回归通过。
- **全量 CPU**（`_cpu.so`, backend=cpu；`pytest -q`，2026-12-17 22:13–22:31）：
  **743 passed, 63 skipped, 1 xfailed**（xfail 为既有 `with_deep_trans`；跳过均为 GPU-only/双卡用例）。
  其中原有 M1 测试与新增 M2 运行期/状态/G2B 测试均在全量内。
- **GPU 门禁**：见 §3 最终记录（CUDA 构建成功，RTX 5060 sm_120；运行中）。

### 2.5 已知限制/交接

1. **多 GPU**：本机仅 1 张 GPU；`makeFitRuntime(n_gpus)` 与 resident/batch-scan 多卡逻辑已用 CPU harness
   模拟 k=2/k=1 验证，真实多卡 GPU 门禁未跑（2C/集群补）。
2. **`getIntensity`/`generateMC` 的 batch 上下文固定 1 GPU**：大 N 全落主卡（旧实现按 n_gpus 分摊）；
   对现有测试与单卡无影响；记入 2C/Phase 3 交接。
3. **`nθ==0` 的初始 Gram 复用**：init 的 `buildPhspGramResident` 与旧 `rebuildPhspGram` 在 nA==1 时
   kernel 路径不同（CGEMM vs 自定义 kernel），存在舍入差异风险；当前 G2B 用例（hess_mult/free_phsp）
   逐值通过；若后续要求严格逐位，可在 2C 统一 Gram builder。
4. **early static release 异常重建**：若 resident 物化在已释放固定 cas 后失败并重建，这些固定 cas 的表会
   驻留到 runtime 销毁（正确性不受影响，仅异常路径内存小回退）。
5. **FitAllocationAdapter 仍为临时**：Phase 2C 由 ExecutionPlan/完整账本接管并删除；不得新增尺寸公式。
6. **writeInterfResult** 保留并 deprecated；删除另开 F4 兼容性 PR。
7. **独立 ToyMC 入口**仍为 Phase 3；当前 `generateMC` 走 analysis 兼容包装 + 同一 runtime batch 上下文；
   `DecayInfo/AmpProgram` 共享规则已固定。
8. **GPU 精度档（`test_float_mode`/`test_precision`/`test_native_float`）** 依赖 fit runtime 的 float/double
   映射；需在 GPU 门禁验证（本机 GPU 轮次结果见 §3）。

## 3. 待办与最终合并前检查

- [x] 全量 CPU 测试与 CUDA GPU 门禁（含 M1 旧批、M1 新测、M2 运行期、G2B 状态/写结果）记录到 §3。
- [x] 更新 `ARCHITECTURE_REFACTOR_PLAN.md` 状态/勾选与 `CHANGELOG.md`。
- [x] 最终提交前确认 tracked 文件无 `_cuda.so.bak`/构建产物；`doc/architecture-m2-*.md` 按需 force-add。

### 3.1 最终验证记录

环境：Linux/WSL2 16 CPU 线程；GPU = NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；
torch 2.12.0+cu132，ROOT 6.40.02。构建：`_cpu.so`（backend=cpu, precision=double）与
`_cuda.so`（backend=cuda, precision=double，运行期 auto→hybrid）均在本工作树重建。

> M1 复核补充证据（2026-12-18）：clean-parent `b901672` vs HEAD 的 7 配置 fingerprint、
> 17 配置静态/打印、4 配置 ROOT 输出 A/B 见 [doc/architecture-m1-ab.md](architecture-m1-ab.md)
> 与 `tests/baselines/ab_m1/`；单卡 RTX 5060 的 GPU 小样本 benchmark 已归档于
> `tests/baselines/benchmark_baseline_gpu_sm120.json`（captured 2026-12-17T17:23:08Z；
> cuda build `60d3296-dirty / 16:54:56Z`；`simple`/`with_trans`/`eff2`/`ident4`；
> **小样本单卡，非大样本/多卡 Gate**）。
> M1 复核底座修复后的最终重建门禁由 lead 收口，本节保留 M2 合并时的最终记录。

| 门禁 | 命令/范围 | 结果 |
|---|---|---|
| 全量 CPU | `cd tests && PYTHONPATH=.. CTPWA_QUIET=1 pytest -q` | **743 passed, 63 skipped, 1 xfailed**（17:54；xfail=既有 `with_deep_trans` NLL 1e30；skip=GPU-only/双卡） |
| G2B 独立验收（CPU） | `test_state_interleaving + test_fit_state_purity + test_m2_state_protocol + test_m2_write_interf + test_m2_boundaries` | **35 + 1 passed**（m2-verify 日志 35 passed；lead 含 fit_state_purity 后 36；见 GPU 40） |
| G2B 独立验收（GPU） | 上述 4 文件 + `test_fit_state_purity.py` | **40 passed**（4:23；含 B4、Gram 陈旧、写结果、getIntensity/generateMC、边界与 fit 纯度） |
| 2A runtime 回归（CPU） | `test_runtime_{evaluator,isolation,boundaries,core,program}.py` | **121 passed**（91s） |
| 2A runtime + M1 基线（GPU） | 上述 5 文件 + `test_sampling_math.py` + `test_static_model_baseline.py` | **213 passed, 1 skipped**（6:48） |
| 精度档（GPU） | `test_float_mode.py test_precision.py test_native_float.py` | 见 §3.2（GPU 旧门禁 batch 2；含 double .so 的 hybrid/float/double 与 native float skip 语义） |
| C++ state host 单测 | `bash scripts/run_state_tests.sh` | **all 539 checks passed**（17 cases） |
| 静态门禁 | `scripts/check_device_calls.sh`、`scripts/check_output_purity.sh` | 通过（0 违规） |
| M1 旧 GPU 门禁（6 批） | `scripts/run_tests_gpu.sh` 各批（手动分批） | 见 §3.2 |

### 3.2 GPU 旧门禁复跑（M1/M2 合并后）

使用 2B 合并后的 `_cuda.so`（backend=cuda, precision=double；运行期 auto→hybrid）手动分批复跑
`scripts/run_tests_gpu.sh` 的旧门禁：

| 批 | 结果 |
|---|---|
| 数值核心（numerical/hessian_diagnostics/hessian_bwr_spec） | 48 passed, 1 xfailed |
| 精度档（float_mode/precision/native_float） | 12 passed, 2 skipped |
| 份额/矩阵/写出（efficiency/identical/matrix_errors/matrix_validation/write_result_robustness/data_weights_write） | 45 passed, 3 skipped |
| 模型/约束（constraints/barrier/custom*/interp/nested_resonances） | 43 passed |
| phsp/干涉（free_phsp*/static_budget/interference/legends/plot_obs） | 22 passed |
| 端到端/其它（endtoend/ownership/.../mc/mc_amplitude/read_interference_example） | 94 passed, 4 skipped |
| **合计** | **264 passed, 9 skipped, 1 xfailed**（与 M1 基线一致） |
| M1 模型/计划（parameter_plan/architecture_boundaries/model_host_only/config_validation） | **200 passed**（8:02） |
| M1 基线/状态 + M2 运行期（runtime 5 文件 + sampling_math + static_model_baseline） | **213 passed, 1 skipped** |
| M2 状态/写结果（G2B 5 文件） | **40 passed** |

备注：

- 第一次把 batch1–4 串在一个 `gpu_run` 进程里时，前 3 批通过、batch4 因**上一段超时任务被杀后
  遗留的 GPU 显存**报 `slamp table exceeds device memory`；该任务结束后单独/完整重跑 batch4
  为 43 passed，最终表以上述重跑为准，不是代码回归。
- 2B 后旧门禁各批耗时较 M1 记录有所增加（如 batch1 79→128 s、batch3 157→329 s、batch5
  127→236 s）；可能与 runtime batch eval 同时准备 ∂A/∂θ 表、GPU 环境负载/频率有关，本轮未做
  单独 profile。NLL 热路径工作量与 M1 相同（ensure 的 `reComputeAmps` 即旧 NLLFunction 内部
  工作）；batch scan 不建 dF 的优化列入 2C/后续交接。

### 3.3 GPU 门禁合计与未覆盖

- 合并后 GPU 门禁合计：**717 passed, 10 skipped, 1 xfailed**（旧 6 批 264/9/1 + M1 计划 200 +
  runtime/M1 基线 213/1 + G2B 40；`test_static_model_baseline.py` slow 7 配置见 §3.4）。
- GPU 小样本 benchmark：**已归档** `tests/baselines/benchmark_baseline_gpu_sm120.json`
  （captured `2026-12-17T17:23:08Z`；cuda build `60d3296-dirty / 16:54:56Z`；RTX 5060 单卡；
  `simple`/`with_trans`/`eff2`/`ident4` 小样本；**非大样本性能基线，也非多卡 Gate**；
  大样本/profiler launch 配置/多卡性能仍待补，见 `doc/architecture-m1-ab.md` §10）。
- 跳过项：GPU-only/双卡/原生 float 构建专属用例（`test_native_float` 在 double `.so` 上 skip 等）；
  `test_memory_monitor` 需 40GB 级显存，按既定门禁未跑。
- 未覆盖/已知风险：真实多 GPU（本机 1 卡，仅 CPU harness 模拟）、原生 float `.so` 构建、真机
  JIT 泄漏、2C 内存账本。

### 3.4 slow baseline（可选）

`CTPWA_BASELINE_SLOW=1 pytest test_static_model_baseline.py -q -k slow`（GPU）→ **1 passed,
86 deselected**（5:11；7 个 slow 配置的静态模型 golden 与 M1 基线一致）。

### 3.5 M1 底座修复重建后最终门禁记录（2026-12-18；不改写 M2 结论）

> 本节只追加 host-model/small-fixes 落盘并重建后的最终门禁记录。最终构建：CPU build_time
> `2026-12-17T16:34:18Z`、CUDA build_time `2026-12-17T16:54:56Z`，`git_revision=60d3296-dirty`
> （先构建后提交；源码树=最终提交树）。**M2 合并时历史记录（CPU 743/63/1、GPU 717/10/1）
> 保留在 §2.4/§3.1–§3.4，不改写**。

- **CPU 全量**：`JOBS=5 bash scripts/run_tests_parallel.sh` → **781 passed, 63 skipped,
  0 failed, 0 errors**；另既有 `tests/test_numerical.py::test_nll_finite_with_deep_trans`
  1 xfailed（不计入 passed；单跑 CPU `test_numerical` 为 37 passed / 1 xfailed）。
- **CPU slow 7 配置**：1 passed（1:47）。
- **C++ host / golden**：纯 host `build_and_run.sh --pure-host-only` → 5940 checks / 0 failures；
  `run_state_tests.sh` → 539 checks；`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；`capture_static_model_baseline.py --check` → 34 configs match。
- **GPU（单卡 RTX 5060，去重）**：**756 passed, 10 skipped, 1 xfailed**（不含 slow 基线
  755/10/1；M2 历史 717/10/1 保留）= 旧 6 批 269/9/1（b1 48+1xfail、b2 12+2skip、b3 45+3skip、
  b4 43、b5 22、b6 99+4skip，b6 含新增 `test_fit_mode` 8）+ M1 模型/计划批 233
  （parameter_plan 96 + arch 10 + model_host 6 + pure_host 27 + precheck 5 +
  config_validation 89；G1a 56 中 fit_mode 8 已计入旧 b6，去重不重复计）+ M1 基线批 92/1
  + M2 运行期 121 + M2 G2B 40 + GPU slow 1（5:16）。CUDA 以常规 bash
  `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6` 构建（`gpu_run` 后台构建会被 ~5 min 信号终止；
  日志 `build/m1_foundation_cuda_build4.log`）。
- **M1 clean-parent A/B final**：PASS，unexpected=0；GPU 小样本 benchmark 已归档（§3.3）。
  详见 `doc/architecture-m1-ab.md` §11、`doc/architecture-m1-baseline.md` §7.2/§11、
  `doc/architecture-m1-notes.md` §7.5。**M2 结论不变；G1 阻断项已关闭、验收条件已具备，
  G0 仍缺大样本性能基线与真实多卡 GPU 门禁，正式签收由维护者确认。**
