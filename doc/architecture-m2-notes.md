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
- M1 阶段 GPU 门禁：既定 6 批 **264 passed / 9 skipped / 1 xfailed**；M1 新增测试 295 passed
  （`test_parameter_plan+architecture+model_host+config_validation` 200 + state/sampling/
  static_model_baseline 95；GPU baseline slow 7 配置亦通过）。AmpGen 修改后需在合并前重跑一次
  旧 GPU 门禁（见 §3 待办/最终验证记录）。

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
- **M1 旧 GPU 门禁复跑**：AmpGen 支撑改动后需再跑一次（合并前执行；结果记录于 §3）。
- 既有非本次引入：`src/model/JITCustom.cu` 的 `jitPrepareGrad` 每次调用 `cudaMalloc` 未释放旧指针
  （CUDA JIT 路径，长期多次调用累积小量泄漏；建议单独修）。

## 2. Phase 2B（G2B）

> 状态：进行中（见文末交接）。

## 3. 待办与最终合并前检查

- [ ] AmpGen 修改后重跑 M1 GPU 旧门禁（6 批）与 M1 新增 GPU 测试；记录结果到 §1.3。
- [ ] 更新 `ARCHITECTURE_REFACTOR_PLAN.md` 状态/勾选与 `CHANGELOG.md`。
- [ ] 合并 2A 提交前确认 tracked 文件无 `_cuda.so.bak`/构建产物。
