# M2 Phase 2B 设计侦察：EventData / AnalysisState / FitSnapshot 最小迁移路径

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

> 角色：m2-design（只读侦察，不改生产代码/测试）
> 日期：2026-12-17
> 代码基线：`refactor/model-runtime-m1` @ `a2cbc88`（M1 GPU 门禁兼容提交；`32803dd` 为 M1 主体）。
> 侦察期间 lead 已把原工作树中的 GPU 适配改动提交为 `a2cbc88`（`src/app/main.cu`、
> `scripts/capture_static_model_baseline.py`、`tests/test_static_model_baseline.py`、`scripts/run_tests_gpu.sh`）；
> 当前工作树仅剩未跟踪的备份文件，本设计不触碰这些改动。
> 依据：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md) §3.2/§3.3.4/§3.3.5/§4/§5 Phase 2B/§10 M2、
> §6.2 并行规则、INV-03/04/05/07；[doc/architecture-m1-notes.md](architecture-m1-notes.md) §5 Phase 2A 交接；
> [doc/architecture-m1-baseline.md](architecture-m1-baseline.md) §4（B4 实测基线）；
> 以及下列生产文件（行号按当前工作树，代码本身未改）：
> `include/app/{Analysis.h,AnalysisContext.h,AmplitudeStore.h,EventLayout.h,FitState.h,AppSupport.h,ResultBuilder.h}`、
> `src/app/{Initialize.cu,AnalysisMethods.cu,AnalysisWrite.cu,ResultBuilder.cu,main.cu}`、
> `include/fit/{NLLFunction.h,FullHessian.h,HessianWorkspace.h,FitWorkspace.h,BatchIntegrals.h,MatrixErrors.h,MatrixIntegrator.h,FitFractions.h,PhspGram.h,PhspGramBuild.h,EventCounts.h}`、
> `src/fit/{FullHessian.cu,MatrixErrors.cu,FitFractions.cu,BatchIntegrals.cu,MatrixIntegrator.cu,PhspGram.cu,PhspGramBuild.cu,CouplingHessian.cu,EventCounts.cu}`、
> `include/output/{FitResult.h,OutputWorkspace.h,RootResultWriter.h}`、`src/output/OutputWorkspace.cu` 等。

> **说明**：计划中不存在 `§3.5`；与 EventData/AnalysisState/FitSnapshot 对应的是 **§3.3.5**（第 346–360 行），
> 分配/执行计划约束在 **§3.3.4**（第 324–344 行）。本文按 §3.3.5 执行。
> 本报告未运行 `setup.py build_ext`、未启动 GPU 任务、未跑测试，以免干扰 lead 正在进行的 M1 GPU 测试；
> 结论来自只读代码核对与既有基线记录。

---

## 0. 结论摘要（供 lead 决策）

1. **B4 不是单一同步点问题，而是“θ 记录、常驻 A、Gram、临时 offsets、`AmpCalc` 缓存”四类状态由多个入口各自改写**。
   已确认的混参路径是 `getNLL(p1) -> getHessian(p2) -> getFitFractions(cpl1)`（`getHessian` 重建 A/Gram 但不更新
   `fit_state_.theta`）；另有 4 条 Gram 陈旧路径（见 §2.3），其中部分当前只能通过拟合份额误差或内部测试观测。
2. **最小 2B 的正确边界**是：`EventData`（不可变数据/权重/布局/积分常量）、`AnalysisState`（θ/A/Gram/版本 + 两级同步）、
   `FitSnapshot`（调用作用域、非 owning、版本检查的只读视图）、`FitResult`（host 结果载体）。
   同步核心规则建议为：
   - `ensureAmplitudes(theta)`：对自由 θ **保守地重算 A+导数表**（避免 NLL 热路径 D2H 同步），成功后 `amp_version++`、
     `gram_ready=false`；失败则整体标记失效（不保留半新半旧）；
   - `ensureGram()`：仅当 `gram_ready==false` 才重建；自由 θ 的 NLL **不调用**它，固定 θ NLL 与 Hessian/输出调用；
   - 任何状态变更 bump `epoch`，旧 `FitSnapshot` 访问器立即报错；不要求回滚旧的大型 A/Gram 缓存。
3. **`getHessian` 推荐改为更新当前记录 θ**（而不是把 A/Gram 恢复回旧 θ）。它本来就会改写 A/Gram；同步记录 θ 后
   `getNLL(p1)->getHessian(p2)->getFitFractions` 的 A/Gram/θ 统一在 θ2，B4 strict xfail 转正并删除。
   备选（恢复旧 A/Gram）与计划“不要为了只读强制恢复旧的大型缓存”冲突，不建议。
4. **`getFitFractions` / `getEfficiency` 在 `hessian_in` 为空时会读常驻 B̄ 计算耦合 Hessian**（`src/fit/CouplingHessian.cu:47`）。
   若之前是 `getNLL(θ2)` 之后调用，当前会中心值在 θ2、误差用旧 Gram；建议在需要读 B̄ 时调用 `ensureGram()`，一次
   Gram 重建换正确性。`hessian_in` 已给出时不需要 Gram，保持快路径。
5. **EventData 不可变意味着要删掉所有对 `event_layout_.events_offsets/amp_offsets` 的临时改写**。
   最小做法是把 batch 布局变成局部值（`EventLayout`/`BatchLayout`），`ResultBuilder`、`BatchIntegrals`、`getIntensity`、
   `writeResult`、`writeInterfResult`、`PhspGramBuild` 都改为显式传 layout；不再需要 save/restore guard。
6. **与 Phase 2A 的关键接口风险**：G2A 的验收文字只要求“无 analysis/数据构建 runtime 并返回强度”，但 P2B.1/G2B 要求
   analysis 使用 runtime 后删除内部模型二次展开，而 NLL/Hessian/输出实际还需要 **常驻 A 重算、∂A/∂θ 导数表、
   梯度/Hessian 贡献** 等 fit-rich 内接口。若 2A 只交付窄 `intensity`，2B 会面临“要么保留第二套模型（违反 INV-01/03/P2B.1），
   要么无法完成”的两难。建议 lead 在 2A 契约中明确要求 `AmplitudeRuntime` 提供 fit-rich 内部接口（`AmpEvaluator` 仍只暴露窄
   `intensity`），或在 2A 任务中预留该扩展；**不允许把旧 `calculateAmplitudes` 物理展开包装成 P2B.7 的 Fit 分配适配器**。
7. **允许的 2B 临时适配器**只有两类应长期存在到对应 gate：
   - `FitAmplitudePort`（2A runtime ↔ 2B state/analysis 的内部桥；最迟 G2B 必须只剩 runtime 一份模型）；
   - `FitAllocationAdapter`（P2B.7；统一预检/分配/工作区入口，不新增尺寸公式，2C 删除）。
   另可为 `getIntensity` 保留一个**不触碰 state/EventData layout** 的临时 intensity 适配器，删除条件是 runtime batch eval 就绪
   或 Phase 3 ToyMC 独立入口落地。
8. **最大风险**：`include/app/Analysis.h`、`src/app/Initialize.cu`、`src/app/AnalysisMethods.cu`、`src/app/AnalysisWrite.cu`、
   `src/app/main.cu`、`src/amplitude/AmpGen.cu`、`include/fit/NLLFunction.h` 都是热文件，必须单 owner、按 gate 串行合并；
   2A/2B 的接口必须**先冻结 header 再并行实现**。

### 需 lead 裁决/确认的事项

| # | 事项 | 建议 |
|---|---|---|
| D1 | 2A runtime 是否包含 fit-rich 内部接口 | 必须包含（或由 2A owner 连续实现到 G2B），否则 P2B.1 无法达标 |
| D2 | `getHessian` 是否更新记录 θ | 建议更新（B4 修复；删除 strict xfail） |
| D3 | `getFitFractions`/`getEfficiency` 缺省 Hessian 时是否 `ensureGram()` | 建议是（正确性优先；不是 NLL 热路径） |
| D4 | `FitResult` 扩展方式 | 在现有 host `FitResult` 上做加法字段；ROOT schema/命名不变；writer 加 overload |
| D5 | `EventData`/`AnalysisState`/`FitSnapshot` 放 `include/app/`、`FitAllocationAdapter` 放 `include/app/` | 新文件；不进入 pybind；fit/output 不反向 include app 状态头 |
| D6 | `with_trans` 首次 forward 后 `getFreeBlockInfo()` 多 block 的既有行为 | 2A/2B 不在 init 调用 `reComputeAmps`，保持基线；若 2A 修正则同步更新 golden |
| D7 | `src/app/main.cu` 的 Python binding（含 `a2cbc88` 的 M1 GPU 适配） | 继续由 lead 持有 `main.cu`；2B 只提交 binding 文案/属性 patch 交 lead 合并 |

---

## 1. 当前可变状态归属与同步点

### 1.1 成员/资源归属表

`analysis` 的成员声明集中在 `include/app/Analysis.h:775-853`。当前归属如下（“2B 目标”见 §3）：

| 状态/资源 | 当前声明/初始化/写入 | 读取/使用 | 释放 | 2B 目标归属 |
|---|---|---|---|---|
| 当前自由 θ `fit_state_.theta` | `include/app/FitState.h:16-17`；`getNLL` 记录 `src/app/AnalysisMethods.cu:205-211`；`reCalcAmp` 254；`writeResult` 94-104；`writeInterfResult` 322-329；`MatrixErrors` 87 | `currentThetaHost()` `Analysis.h:684-693`；批量积分 `BatchIntegrals.cu:114-120`；`MatrixErrors` get/set 回调 | `release` 不单独清（FitState 值成员） | **AnalysisState**（含版本、host 懒缓存；不带权重） |
| 常驻振幅 A | `AmplitudeStore::d_all_amplitudes` `include/app/AmplitudeStore.h:21`；分配/物化 `Initialize.cu:364,390`；`calculateAmplitudes` 927-932 | NLL `NLLFunction.h:127-146`；Hessian `FullHessian.cu:111-124`；`reCalcAmp` 255-258；`writeResult` 98-101；`writeInterfResult` 325-328；`getIntensity` 731-736；输出/调试 getter | `release` `AnalysisMethods.cu:19`；`AmpCalc::release` | **AnalysisState::AmplitudeCache**（storage；runtime 通过 ensure 写入） |
| phsp Gram B̄ | `AmplitudeStore::d_phsp_matrix/d_phsp_matrix_double` `AmplitudeStore.h:24-25`；分配 `Initialize.cu:557-572`；构建 563-616 | NLL 固定 θ `NLLFunction.h:202-204,262-264`；Hessian `FullHessian.cu:146-150,181`；`reCalcAmp` 261；`writeResult` 103；`phspMatrixFromGram` `PhspGram.cu:250-330`；`computeMatrixErrors` 175-206；`computeCouplingHessian` 47 | `release` `AnalysisMethods.cu:22-23` | **AnalysisState::GramCache**（版本 `gram_version`；`ensureGram` 维护） |
| 事件数/偏移 `event_layout_` | `EventLayout.h:14-32`；`initializeMultiGPUs` `AnalysisMethods.cu:131-161`；resident 偏移 `Initialize.cu:320-342`；流式重写 360-387 | 几乎所有 fit/output/kernel 编排；调试 getter | 值成员 | **EventData**（resident layout 不可变）；batch layout 为局部值 |
| 四动量 `Vp4_all_` | `Analysis.h:806`；`Initialize.cu:320` | `ResultBuilder.cu:229-235,271-272`；`AnalysisWrite.cu:134-150,413-419,523-540`；`PhspGramBuild.cu:108-114` | 值成员（host） | **EventData**（host 只读） |
| 样本权重及积分常量 | `data_weights_/phsp_weights_/bkg_weights_` `Analysis.h:793-795`；`bkg_integral_/data_total_weight_` 796-797；加载 `Initialize.cu:493-539` | NLL/Hessian/输出/矩阵/权重调试 getter | `release` `AnalysisMethods.cu:24-33` | **EventData**（拥有设备缓冲 + Σw；不再由 analysis 裸指针管理） |
| `n_polar` 等几何维度 | `AmplitudeStore.h:27-34`：`nSLvectors/n_amplitudes/n_polar/n_polar_total/polarization_map`；`Initialize.cu:658-659`、`initializePolarization` `Analysis.h:871-879` | `calculateAmplitudes`、`ResultBuilder`、`FitFractions`、`PhspGram`、调试 getter | 值成员 | 只读 **AmplitudeLayout**（放 EventData 或 runtime plan；2C 精度字段归 RuntimeSpec） |
| 精度/存储开关 `prec_mode/float_amps/phsp_freed` | `FitState.h:20-21`；`AmplitudeStore.h:37-38`；`Initialize.cu:130-188,217-230,388` | NLL/Hessian/输出/流式分支/前向 | 值成员 | 不可变 traits（EventData layout / RuntimeSpec）；**不进 AnalysisState 可变字段** |
| `fit_mode/frozen_fit_mode` | `FitState.h:25-27`；ctr `Analysis.h:137-138`；`setFitMode` 186-195 | `getNVector/getNFreeTheta/getParamNames` 使用 `frozen_fit_mode`（202-210）；`getFitMode` 用 `fit_mode` | — | 构造期冻结的 `ParameterizationSpec/ParameterPlan`；保留 `fit_mode` 仅作兼容显示字段 |
| `AmpCalc amp_calc_` | `Analysis.h:823`；构造注册 `calculateAmplitudes` 1157-1195、`applyVarEqual` 1209、`releaseStaticCasData` 1202-1203/632 | 重算/梯度/Hessian/调试 getter | `release` `AnalysisMethods.cu:45` | **AmplitudeRuntime**（内部实现；analysis 不再直接持有模型/导数缓存） |
| `params_`（耦合矩阵/名字/θ 数/gauss） | `Parameters` 成员 `Analysis.h:814`；`initializeDecayChains` `Initialize.cu:652-672`；gauss `463-477` | 参数变换、NLL/Hessian、拟合份额、输出 | `release` 36 | 静态参数定义（来自 ParameterPlan）+ runtime 耦合表；**不属于 AnalysisState** |
| NLL 持久工作区 `nll_ws_` | `Analysis.h:836-841`（懒构造） | NLL `NLLFunction.h:55-63,315-336`；Hessian `FullHessian.cu:49-50,566-618` | `release` `AnalysisMethods.cu:39` | **FitWorkspaces / FitAllocationAdapter**（2C ExecutionPlan 接管；不进 snapshot） |
| Hessian 临时工作区 `hess_ws_` | `Analysis.h:826-831`（懒构造） | `FullHessian.cu:42-50` | `release` 41 | 同上 |
| 输出分块工作区 `out_ws_` | `Analysis.h:845-851` | `ResultBuilder.cu:148`；`AnalysisWrite.cu:427` | `release` 42 | 同上 |
| 内存布局/设备管理 `memory_layout_/device_mgr_` | `Analysis.h:800-801`；`Initialize.cu:119-120,232-317` | preflight / print | 值成员 | **FitAllocationAdapter**（P2B.7；2C ExecutionPlan） |
| 静态模型/配置/名称 | `config_parser_` 817、`decay_info_` 819、`particles_` 820、`chains_info_` 822、`amplitude_names_` 809、`resonance_names_` 810、`legends_` 811 | 全程只读 | 值成员 | 保留 analysis 静态只读；`particles_/chains_info_` 可直接从 `DecayInfo` 取值，`resonances_` 821 无使用可删 |
| `initialized` / `primary_dev_` | `FitState.h:23`、`Analysis.h:853`；ctr/init/release | 入口检查、device guard | — | `analysis::initialized_` / 不可变 primary device |

其它事实：

- `n_gls_`（`Analysis.h:775`）只在 `Initialize.cu:81,635-639` 用于日志；可直接从 `n_amplitudes` 派生。
- `chains_info_` 在 `Initialize.cu:657` 从 `decay_info_.chainInfos()` 复制一份；`calculateAmplitudes` 又按名字匹配
  （`Analysis.h:950-957`）——是 P2B.1 要移除的重复模型状态之一。
- `resonances_`（`Analysis.h:821`）没有任何读写点，属遗留成员。
- `memory_layout_` 仅在 `Initialize.cu:246-290` 预检使用；实际分配分别发生在 `calculateAmplitudes`（A 927-932）、
  `Initialize.cu:557-572`（Gram）、`AmpCalc::reComputeAmps` 内部懒分配（`d_dF/d_prop6/d_kin`，`src/amplitude/AmpGen.cu:3266-3305`）、
  `FitWorkspace/HessianWorkspace/OutputWorkspace`。`d_dF/d_prop6/d_kin` 不在 `MemoryLayout` 里（INV-05 既有缺口，2B 不新增公式，2C 统一账本）。
- `DeviceManager::detect()` 在 `cudaMemGetInfo` 失败时把 `free_memory` 置 0（`src/device/DeviceManager.cu:119-123`），
  `checkCapacity` 再回退到 `total_memory`（318-320、365-366），即 B3；2B 的 Fit 分配适配器不得掩盖或修复它，留给 2C。

### 1.2 主要入口的读写/缓存副作用

| 入口 | 写入的状态 | 读取的状态 | 缓存/workspace 副作用 | 异常/恢复注意 |
|---|---|---|---|---|
| `getNLL(params)` `AnalysisMethods.cu:195-218` | `fit_state_.theta`（若 size 匹配，205-211）；free-θ 时经 `NLLFunction` 重算 A（`NLLFunction.h:127-136`）；**不更新 Gram** | A、Gram（fixed-θ 路径）、权重、事件数、`amp_calc`、`params_` | 更新 `nll_ws_` 的 handle/scratch/持久缓冲（`FitWorkspace.h:101-159`）；每次局部 `FitWorkspace` 分配 `d_P_vec` 等 | 无 offset 改写；free-θ 失败（`reComputeAmps`/kernel）在 `NLLFunction::forward` 中途抛错时，A 可能已部分更新，theta 记录仍是旧/新不一致；loss NaN 时只重置 loss/梯度，不失效 A |
| `getHessian(params)` `AnalysisMethods.cu:163-193` → `FullHessian.cu:30-788` | **重建 A**（111-124，若 nt>0）、**重建 Gram**（145-150，若 !phsp_freed）；**不更新 `fit_state_.theta`** | A、Gram、权重、事件数、`amp_calc`、`params_` | 写 `hess_ws_`、`nll_ws_`；局部 `hess_peer_buf` 等 | 若 `reComputeAmps` 成功而 `rebuildPhspGram` 抛错，A 在新 θ、Gram 半旧/旧；旧记录 θ 未变 → 混参 |
| `reCalcAmp(theta)` `AnalysisMethods.cu:244-263` | 先记录 θ（254），再重算 A（255-258），再重建 Gram（261，若 !phsp_freed） | `amp_calc_`、A（重算写） | 无其它持久缓存；`reComputeAmps` 会填充 `amp_calc_` 内部缓存 | 若 `reComputeAmps` 抛错，θ 已更新但 A/Gram 未完成 → 混参；当前无恢复逻辑 |
| `writeResult(params, filename, ...)` `AnalysisWrite.cu:46-277` | coupling 模式下：`fit_state_.theta` + 重算 A + 重建 Gram（94-104，若 nt>0）；流式分支临时改 offsets（55-60 保存，异常还原） | A、Gram、权重、事件数、`Vp4_all_`、config plots、`amp_calc`、`params_` | `out_ws_`；ROOT writer RAII；`MatrixIntegrator` / `computeMatrixErrors` 内会再调 `getHessian`（226-231）与批量积分 | `wr_guard` 恢复 offsets；`computeMatrixErrors` 内部还会保存/恢复 θ；若中途抛错，A/Gram/θ 可能处于新/旧混合，且已创建 ROOT 文件由 writer 析构关闭。`test_write_result_robustness.py` 依赖其关闭与后续恢复 |
| `writeInterfResult(params, ...)` `AnalysisWrite.cu:280-557` | `fit_state_.theta` + 重算 A（322-329），**不重建 Gram**；流式分支临时改 offsets（286-291、407-461） | A、事件数、`Vp4_all_`、权重、`amp_calc_` | 写 `out_ws_`；`FitResult` 子集；ROOT writer | 异常时 `wi_guard` 恢复 offsets；Gram 停留在旧 θ（若 nt>0） |
| `getFitFractions(vector, hessian_in)` `Analysis.h:413-422` → `FitFractions.cu:18-155` | **不写 A/θ/Gram**（仅 `batch_integrals` 临时改 offsets，`BatchIntegrals.cu:131-139` 异常还原） | 记录的 θ（`currentThetaHost`，`BatchIntegrals.cu:116`）、`nSLvectors`、`phsp_truth` 数据/权重；`hessian_in` 为空时 `computeCouplingHessian` 读 A + B̄ | 临时批量 workspace（`BatchIntegrals.cu:151-192`）；`computeCouplingHessian` 临时 cudaMalloc | 无 Gram 依赖的中心值；`hessian_in` 为空时误差用**当前常驻 B̄**（可能陈旧）；早退（无 `phsp_truth`）在读 θ/状态前 |
| `getEfficiency(vector, hessian_in)` `Analysis.h:506-515` → `FitFractions.cu:157-308` | 同上（不写 A/θ/Gram） | 记录 θ、`phsp`/`phsp_truth`、A；`hessian_in` 为空时读 B̄（253） | 批量 workspace；临时 cudaMalloc | 同 `getFitFractions`：缺数据早退；耦合误差可能用陈旧 B̄ |
| `computeMatrixErrors(params, hessian_in)` `AnalysisMethods.cu:96-129` → `MatrixErrors.cu:19-315` | 保存 θ（39-42），`runMatrices` 内 `set_theta`（87）；`hessian_in` 为空时调用 `getHessian(params)`（47-48，**会改 A/Gram**）；出口恢复旧 θ（310） | A、B̄（175-206，直接 D2H）、权重/事件；θ | 批量积分 workspace；Hessian workspace | 若旧 θ ≠ params θ，结束 A/B̄ 在 params θ 而记录 θ 恢复为旧 θ → 潜在混参；当前只有 `writeResult` 调用（通常已先设 θ=params θ），但内部依赖脆弱 |
| `computeCouplingHessian(vector)` `AnalysisMethods.cu:220-242` → `CouplingHessian.cu:19-148` | 不写 A/Gram/θ | A、B̄（`d_phsp_matrix`，47,102）、权重 | 临时 malloc/free（有 `/tmp` 式裸分配） | 依赖调用者保证 A/Gram 同一 θ；`getFitFractions/getEfficiency` 缺省 H 时直接使用 |
| `getIntensity(momenta, params)` `Initialize.cu:674-746` | **临时改 `event_layout_.events_offsets/amp_offsets`**（699-719，try/catch 还原）；构造局部 `AmpCalc` 与振幅表；不写主 state | `params_`、`config_parser_.getDataOrder()`、几何维度 | 临时 `AmpCalc`/device buffer（`restore` 707,742-744） | 异常路径有 restore；但用 `calculateAmplitudes` 二次展开模型；不得与主 state 共享 |
| `generateMC(...)` `AnalysisMethods.cu:265-279` → `ToyMC.cu:12-81` | 经 `getIntensity` 的临时 offset/局部 AmpCalc；不写主 θ/A/Gram | config、params、intensity 回调 | 局部 `PhaseSpaceGenerator`/采样器 | `test_toymc_state.py` 要求 NLL 前后逐位一致；`test_mc_amplitude.py:90-107` 要求不泄漏 |
| `release()` `AnalysisMethods.cu:8-50` | 清空/释放全部设备资源；`initialized=false` | 设备上下文探针（12-17） | 释放 A、Gram、权重、params coupling、nll/hess/out workspace、`amp_calc` | 进程退出上下文失效时只清所有权；`test_ownership.py`/`test_device_leak.py` 守护；新 owner 必须保持幂等与析构安全 |
| 调试 getter（`getPhspTensor/getDataTensor/getBkgTensor/getAllAmpsTensor/getWeightsTensor/getMomentaTensor/getSLAmpsTensor`）`Analysis.h:532-658` | 无 | 当前 A、cas 内 momenta、权重 | 无 | 依赖当前 A 对应 θ；`getPhspTensor` 在 `phsp_freed` 时明确报错（`Analysis.h:602-611`） |
| `getFreeBlockInfo()` `Analysis.h:215-218` | 无 | `amp_calc_.describeFreeBlocks` | 无 | 基线 `with_trans` 首次 forward 后多一个空 block（[baseline §4.3](architecture-m1-baseline.md:330-344)）；2B 不应在 init 触发 `reComputeAmps` |

### 1.3 B4 混参路径与 Gram 陈旧路径（精确到行）

#### 1.3.1 已确认混参（strict xfail 对应）

`tests/test_state_interleaving.py:293-330` 固化：

1. `getNLL(p1)`：`AnalysisMethods.cu:205-211` 把 θ1 写入 `fit_state_.theta`；`NLLFunction.h:127-136` 重算 A@θ1。
2. `getHessian(p2)`：`FullHessian.cu:111-124` 重算 A@θ2；145-150 重建 B̄@θ2；**不写 `fit_state_.theta`**
   （`analysis::getHessian` `AnalysisMethods.cu:163-193` 的 `FullHessianCtx` 根本没有 θ 记录字段）。
3. `getFitFractions(cpl1)`：中心值走 `batch_integrals`，`BatchIntegrals.cu:114-120` 从 `fit_state_.theta` 取 θ1；
   于是 **A/Gram 在 θ2，记录 θ 与份额在 θ1**——B4 实测。

#### 1.3.2 Gram 陈旧路径（即使 A/θ 一致，B̄ 可能旧）

| # | 路径 | 机制 | 当前可观测性 |
|---|---|---|---|
| G1 | `getNLL(θ2)` 后调用 `getFitFractions(cpl1)`（`hessian_in` 为空） | free-θ NLL 走融合扫描，不重建 B̄（`NLLFunction.h:149-150,205-287`）；`FitFractions.cu:106-110` 回退 `coupling_hessian`；`CouplingHessian.cu:47` 用当前常驻 B̄ | 中心值仍用记录 θ2（正确）；**误差**用旧 B̄，口径不一致。测试当前只比较中心值，未暴露；§4 建议新增测试 |
| G2 | `getHessian(θ2)` → `getNLL(θ1)` | Hessian 重建 B̄@θ2；随后 NLL 记录 θ1、A@θ1，但不重建 B̄ | `getHessian(θ2)->getNLL(θ1)->getFitFractions` 同样误差用 θ2 B̄；A getter 可看到 A@θ1，B̄ 不可见 |
| G3 | `writeInterfResult(θ2)` 后 `getFitFractions(cpl1)`（无 H） | `AnalysisWrite.cu:322-329` 更新 θ/A，不重建 B̄ | 同 G1；`writeInterfResult` 已 deprecated |
| G4 | 异常中断：`getHessian`/`writeResult`/`reCalcAmp` 在重算 A 与重建 B̄ 之间抛错 | `FullHessian.cu:111-150`、`AnalysisWrite.cu:94-104`、`AnalysisMethods.cu:254-261` | A 新 / B̄ 旧；记录 θ 取决于阶段；无失效标记 |
| G5 | `computeMatrixErrors` 内部 `getHessian` 回退 + 恢复 θ | `MatrixErrors.cu:39-42,47-48,86-87,310`：A/B̄ 留在 params θ，`fit_state_.theta` 恢复旧值 | 目前仅 `writeResult` 调用（先设过 θ=params θ），但直接复用/未来调用会混参 |
| G6 | `getFitFractions(..., hessian_in)` 传入的 H 与当前 θ 不同 | H 不含 θ 元数据，无法校验 | 调用方责任；记录为接口局限（§9.6 持久化参数化/θ 可作为后续 ADR） |

另外，`computeCouplingHessian` 本身还用 `data_total_weight/bkg_integral`、A、B̄；即便 A 与 θ 对齐，只要 B̄ 陈旧就会影响
`getFitFractions`/`getEfficiency` 的误差。

### 1.4 布局/offsets 的临时改写（EventData 不可变的主要障碍）

当前虽然 `EventLayout.h:26-31` 有 `Snapshot save()/restore()`，但多个路径手写保存/恢复，且并非所有异常路径都安全：

| 位置 | 改写内容 | 是否异常恢复 |
|---|---|---|
| `Initialize.cu:320-342` | 初始化 resident events/events_offsets/amp_offsets | 构造期 |
| `Initialize.cu:360-387` | 进入 `phsp_freed` 时重写 `events_offsets/amp_offsets` 为主表相对约定 | 构造期；失败即构造失败 |
| `Analysis.h:899-1220` `calculateAmplitudes` | 读 `event_layout_.events_offsets/amp_offsets`（1154）；`getAmps` 接收局部偏移参数 | 无改写 |
| `AnalysisMethods.cu:699-719` `getIntensity` | 临时改写 offsets（构建局部布局），`restore` 703-709 | `try/catch` 742-745 恢复 |
| `AnalysisWrite.cu:55-60` `writeResult` | 保存/恢复 offsets（`wr_guard`） | 是 |
| `AnalysisWrite.cu:286-291,407-461` `writeInterfResult` | 保存/恢复 offsets；流式分块内改写 415-421，恢复 460-461 | 外层 guard 是；内层靠外层 |
| `ResultBuilder.cu:223-239,271-272` | 流式分支临时改写 offsets，正常路径恢复 | **无异常 guard**（依赖调用方 `writeResult` 外层 guard） |
| `BatchIntegrals.cu:131-139,239,282-283` | 每批设置 offsets、结束恢复 | 有 `offset_guard` |
| `PhspGramBuild.cu:95,110-116,209-210` | 流式构建 Gram 时临时改写 offsets | **无异常 guard**（构造期；失败即对象构造失败） |
| `src/amplitude/AmpGen.cu:453-457` | `AmpCalc` 缓存上次上传的 offsets，内容变化时重传 | 内部缓存；批扫描若与 resident layout 交错会重传，增加开销 |

**结论**：EventData 要做成不可变/只读，最干净的最小改法是让上述所有 batch 使用**局部 `EventLayout`/`BatchLayout` 值**，
不再改写 `EventData` 持有的 resident layout；`ResultBuilder`/`BatchIntegrals`/`getIntensity`/输出函数不再需要 guard。

### 1.5 其它静态可达风险（2B 需一起处理或记录）

- `fit_state_.theta` 初始未定义：`currentThetaHost()` 在首次 `getNLL/reCalcAmp/writeResult` 前返回空（`Analysis.h:684-693`），
  `BatchIntegrals` 传 `nullptr` 使 `calculateAmplitudes` 用配置初值；语义上等价于“初始 θ = 配置初值”，但状态本身不显式。
  2B 建议 `AnalysisState` 构造时就记录初始 θ，A/Gram 与之一致。
- `writeResult` 在 coupling 模式下 `int nt = params.size(0) - 2*ncf`（`AnalysisWrite.cu:81`），未验证 `nt == nFreeTheta`；
  `reComputeAmps` 按 `nfree` 读 theta 指针（`AnalysisMethods.cu:255-258`）——错误长度参数可能越界/错位。`getNLL` 仅在
  size 恰好匹配时记录 θ（`AnalysisMethods.cu:209`），否则交给 `NLLFunction` 内部行为。2B 状态入口应统一校验 params 长度。
- `writeInterfResult` 同样未校验 `nt == nFreeTheta`（`AnalysisWrite.cu:313-314,322-329`）。
- `getHessian` 重建 Gram 不论 θ 是否变化（`FullHessian.cu:146-150`）；`getNLL` free-θ 不重建；两者语义差异是 B4 的根因之一。
- `NLLFunction.h:134` 在 `reComputeAmps` 后无条件 `cudaDeviceSynchronize()`（本意用于 profiling 计时）；迁移到
  `ensureAmplitudes` 后需决定保留/移除，注意不得改变数值。
- `AmpCalc::reComputeAmps` 的 `d_dF` 是首次调用才懒分配（`src/amplitude/AmpGen.cu:3266-3290`），所以：
  - 不能在 init 把 A 物化后就认为“导数表已就绪”；
  - 也不建议 2B 在 init 主动调用 `reComputeAmps`（会提前触发 `with_trans` 额外 block 元数据，改变基线 golden）；
  - `AnalysisState` 需内部区分 `amp_ready` 与 `df_ready`（见 §3.3）。
- `with_trans` 首次 forward 后 `getFreeBlockInfo()` 多一个 `slot_names=[]` block（[baseline §4.3](architecture-m1-baseline.md:330-344)）：
  2B 不应在 init 调用 `reComputeAmps`；2A 拆分逻辑 block 元数据与运行期 broadcast 时再单独处理并更新 golden。

---

## 2. 现有测试对 2B 行为的约束

下表是设计测试时不能破坏的“现状钉子”（全部只读核对）：

| 测试 | 固定行为 | 对 2B 的含义 |
|---|---|---|
| `tests/test_state_interleaving.py:161-287` | NLL/Hessian/FF 在交错调用后可复现；`reCalcAmp`/`getNLL` 拥有 θ 状态；两实例隔离 | 迁移后必须继续通过；`getHessian` 更新记录 θ 后可保留这些守卫 |
| `tests/test_state_interleaving.py:293-330` | strict xfail：B4 混参 | **2B 完成后必须删除/转正**（G2B 退出条件） |
| `tests/test_write_leaves_state.py:36-59` | `writeResult` 后 NLL/Hessian 不变 | 新顺序仍必须满足（含流式 `free_phsp`） |
| `tests/test_write_result_robustness.py:19-52` | bad Hessian dtype/shape 抛错后 NLL 可恢复 | 2B 新顺序/校验需保持可恢复；异常时不能留下不一致 state |
| `tests/test_write_result_robustness.py:55-144` | 空 truth/空 phsp 正常写出并跳过对应误差；`writeResult` 不崩 | 快照/ensureGram/错误路径需兼容空样本 |
| `tests/test_theta_propagation.py:52-71,91-112,126-173` | θ 必须进入真值/矩阵路径；`getFitFractions`/`writeResult` 使用当前 θ；`writeResult` 原始矩阵用传入 params θ | 批量积分需显式传 snapshot θ；`ensureGram` 不能改变这些数值 |
| `tests/test_matrix_errors.py:174-192` | `writeResult`/误差扫描后记录的 θ 不被扰动 | 删除 `set_theta/get_theta` 回调后应自然满足 |
| `tests/test_mc_amplitude.py:40-107` | `getIntensity` 与 `writeResult` 同比例；θ 有效；不污染 NLL、不泄漏 | 迁移到 runtime batch eval 时必须不触碰 state/EventData layout |
| `tests/test_toymc_state.py:24-52` | `generateMC` 前后 NLL 逐位相同；同 seed 可复现 | `getIntensity` 路径不得改写 state/θ/A/Gram |
| `tests/test_workspace_isolation.py:45-80` | 两 analysis 的 NLL/Hessian workspace 隔离 | 2B 后仍需按实例持有 workspace；snapshot 不持有 workspace |
| `tests/test_free_phsp.py:78-93`、`test_free_phsp_matrix.py:66-94` | 流式 phsp 模式 Gram/矩阵/NLL 一致；`getPhspTensor` 报错；free θ 时开关被忽略 | `phsp_freed` 下 `ensureGram` 不能从常驻表重建；双重矩阵在 init 构建 |
| `tests/test_data_weights_write.py:90-102`、`test_phsp_weights_write.py` | 权重进入 ROOT 输出 | 权重必须由 EventData 传给所有 output/batch 路径，数值不变 |
| `tests/test_device_leak.py:77-141` | 重复 NLL/Hessian/getIntensity/generateMC/writeResult 不增长 live_count；release 后为 0 | EventData 权重、state A/Gram、workspace 的新 owner 必须正确释放；release 后为 0 |
| `tests/test_ownership.py:43-75` | 多轮构造/release/析构不 double free | EventData/AnalysisState/适配器的析构与 release 顺序需满足上下文失效探针 |
| `tests/test_architecture_boundaries.py:108-296` | 反向 include 清理、DecayInfo PImpl、公共模型 API | 2B 新增 include 规则（§3.6）应在此基础上扩展 |
| `tests/test_parameter_plan.py`、`test_static_model_baseline.py` | 静态模型/参数计划/`getFreeBlockInfo` 基线 | 2B 不应改变 `DecayInfo/ParameterPlan` 或 init 触发额外 `reComputeAmps` |
| `tests/test_write_leaves_state.py`、`test_endtoend.py`、`test_numerical.py`、`test_efficiency.py`、`test_interference.py`、`test_matrix_validation.py` 等 | NLL/Hessian/ROOT 输出数值 golden | 数值路径（kernel、归约顺序）应保持不变；若因 `W_total`/`ensureGram` 有差异需逐项定位，不能改容差 |

---

## 3. 最小 Phase 2B 迁移方案

### 3.1 目标 ownership 与数据流

```text
analysis 构造/initialize:
  ConfigParser/DecayInfo (不可变静态模型)
     ├─ ParameterPlan(spec)  (构造期冻结)
     └─ RuntimeBuilder(DecayInfo, ParameterPlan) ──► AmplitudeRuntime (Fit, analysis 独占)
  load momenta + weights ──► EventData (不可变：四动量/权重/Σw/resident layout/几何)
  FitAllocationAdapter (2B 临时) ──► A/Gram 存储 + nll/hess/out workspace + preflight
  runtime.evaluateResident(EventData, 初始 θ) ──► AnalysisState::adoptCaches(A, Gram, θ, ops)

运行期消费者:
  getNLL      : parse θ → ensureAmplitudes(θ) → [fixed-θ: ensureGram()] → NLLFunction(runtime/state/ws)
  getHessian  : parse θ → ensureAmplitudes(θ) + ensureGram() → FullHessian(snapshot/ctx)
  reCalcAmp   : ensureAmplitudes(θ) + ensureGram()
  writeResult : validate → [需要误差且无 H: 先算 H] → ensureAmplitudes(θ)+ensureGram()
                → FitSnapshot → ResultBuilder/MatrixIntegrator/MatrixErrors → FitResult
                → snapshot 作用域结束 → RootResultWriter(FitResult)
  writeInterfResult (deprecated): ensureAmplitudes(θ)+ensureGram() → snapshot → FitResult 子集 → writer
  getFitFractions/getEfficiency : 早退检查 → [无 H 且需要 B̄: ensureGram()] → snapshot → 纯计算
  getIntensity/generateMC : runtime.evaluateBatch(local layout, params θ)；不写 state/EventData
```

关键约束：

- `EventData` 一旦构造完成即只读；resident layout 不再被任何函数改写。
- `AnalysisState` 只拥有 **θ、常驻 A、Gram、版本/ready 标志**；不拥有权重、四动量、workspace、模型或 Gram 尺寸公式。
- `AnalysisState::ensureAmplitudes` 是 **A + 导数表（若 nθ>0）** 的唯一更新入口；`ensureGram` 是 Gram 的唯一更新入口。
- `FitSnapshot` 只由 `AnalysisState` 在同步调用栈内创建，非 owning、不可拷贝/移动、不保存到长期对象；不进入 pybind。
- `RootResultWriter`/`OutputStream` 只消费 host `FitResult`（及 host `SavedWeightInputs`），不持有/包含 `FitSnapshot`/`AnalysisState`。
- 新代码不得新增函数级 static 设备/模型缓存；device 操作使用既有 `DeviceGuard`/`ensure_device` 原语（INV-07）。

### 3.2 `EventData`（建议 `include/app/EventData.h` + `src/app/EventData.cu`）

**职责**：拥有不可变数据侧状态——data/phsp/bkg 四动量（host）、设备权重及其 Σw、事件数、resident 布局、数据侧几何
（`n_amplitudes/n_polar/nSLvectors/polarization_map/phsp_freed`）和数据文件/粒子/顺序的只读副本；不拥有 A/Gram/θ/workspace。

建议签名（名称可调，语义固定）：

```cpp
// include/app/EventData.h
#pragma once
#include <Amplitude.cuh>   // LorentzVector
#include <Config.cuh>      // Particle
#include <EventLayout.h>
#include <EventCounts.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ctpwa {

// 构造期确定的只读几何/存储特性；2C 会把精度相关项迁入 RuntimeSpec/ExecutionPlan。
struct AmplitudeLayout {
    int n_amplitudes = 0;
    int n_polar = 1;
    int n_polar_total = 1;
    std::vector<int> polarization_map;   // output_idx -> tensor_idx（空=未 mask）
    std::vector<int> nSLvectors;         // 每个分波的振幅数（分块边界）
    bool float_amps = false;             // A 存储档位（混合精度）
    bool phsp_freed = false;             // phsp 流式（不驻留）
};

class EventData {
public:
    using MomentaTable = std::map<std::string, std::vector<LorentzVector>>;
    using Vp4All = std::vector<MomentaTable>;

    EventData();
    ~EventData();
    EventData(const EventData&) = delete;
    EventData& operator=(const EventData&) = delete;
    EventData(EventData&&) noexcept;
    EventData& operator=(EventData&&) noexcept;

    // 由 EventDataBuilder（friend）在 analysis::initialize 中构造；成功后全部只读。
    // 约定：resident EventLayout 的 events/events_offsets/amp_offsets 与 data order/
    //       particles/data_files/权重/Σw 在 build() 时一次算好，之后无 setter。

    // ---- resident 布局与数据 ----
    int nGpus() const;
    const std::vector<std::vector<int>>& events() const;         // events[gpu] = {nPhsp,nData,nBkg}
    const std::vector<std::vector<int>>& eventsOffsets() const;
    const std::vector<std::vector<int>>& ampOffsets() const;
    const EventLayout& layout() const;                           // resident layout，只读
    const AmplitudeLayout& amplitudeLayout() const;
    EventCounts counts() const;

    // ---- host 四动量（只读；大数组不复制）----
    const Vp4All& momenta() const;
    const std::vector<std::string>& dataOrder() const;
    const std::vector<Particle>& particles() const;
    const std::map<std::string, std::vector<std::string>>& dataFiles() const;

    // ---- 权重：所有权在本对象；返回裸指针视图供既有 kernel 接口使用 ----
    const std::vector<double*>& dataWeights() const;
    const std::vector<double*>& phspWeights() const;
    const std::vector<double*>& bkgWeights() const;

    // ---- 样本侧积分常量（data Σw / phsp Σw / bkg Σw；构造时算好）----
    double dataTotalWeight() const;
    double phspTotalWeight() const;
    double bkgIntegral() const;

    // 生命周期：由 analysis::release() 调用；幂等；遵守“上下文已销毁则只 disarm”的约定
    void release();
    bool released() const;

private:
    friend class EventDataBuilder;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 可选：把所有加载/移动逻辑收在一处，analysis::initialize 只负责调用
class EventDataBuilder {
public:
    explicit EventDataBuilder(const ConfigParser& config);
    EventDataBuilder& setLayout(AmplitudeLayout geometry,
                                std::vector<std::vector<int>> events);
    EventDataBuilder& setMomenta(Vp4All momenta);
    // 接管设备权重指针的所有权（若传入空/缺省 = 无权重；Σw 按事件数计）
    EventDataBuilder& setWeights(std::vector<double*> data,
                                 std::vector<double*> phsp,
                                 std::vector<double*> bkg);
    EventData build();   // 计算 offsets、Σw、校验维度；之后不可变
    // 若 build 中途失败，析构/abort 负责释放已接管指针
};

}  // namespace ctpwa
```

设计要点：

1. **权重 RAII 与释放语义**：当前权重是裸 `double*`（`Analysis.h:793-795`），`release()` 用上下文探针 + 切设备 `cudaFree`
   （`AnalysisMethods.cu:11-33`）。EventData 接管所有权后，`release()` 必须保留同样的“上下文已销毁则只 disarm/不 free”语义
   （可参考 `include/device/DevBuffer.h:122-129` 的 `disarm()`）；不要依赖析构在 CUDA 上下文销毁后直接 `cudaFree`。
   如后续允许改设备层，可把权重存成 `MultiGpuStorage<double>` 并增加 disarm 路径；最小 2B 可先保留裸指针所有权包装。
2. **Σw 归属**：当前 `data_total_weight_/bkg_integral_` 在 init 算好（`Initialize.cu:494-539`），但 phsp 的 `W_total`
   在 NLL forward（`NLLFunction.h:166-178`）、Gram 构建（`PhspGram.cu:93-106`）、Gram 收缩（`PhspGram.cu:263-276`）
   各自重新 reduce。EventData 可存 `phspTotalWeight`；逐处替换时保持同样的按卡顺序 reduce（`EventCounts.cu:23-39`），
   并在 CPU/GPU 测试中确认 NLL/Hessian/矩阵逐值无漂移。若担心 2B 数值风险，可先只“存”不替换，后续单独 commit。
3. **`AmplitudeLayout` 与 `EventData` 的关系**：`n_amplitudes/n_polar/nSLvectors/polarization_map` 是物理模型+极化几何；
   `float_amps` 是存储/精度选择，`phsp_freed` 是数据驻留布局。2B 为最小改动先随 EventData 只读保存，避免 state 携带几何；
   2C 将 `float_amps/precision` 迁入 `RuntimeSpec/ExecutionPlan`，`AmplitudeLayout` 只保留布局事实。
4. **`Vp4All` 归 EventData 后**：`ResultBuilder.cu`/`AnalysisWrite.cu` 通过 `snapshot.events().momenta()` 读取；
   `PhspGramBuild`（构造期）通过 EventData 传入；analysis 不再有 `Vp4_all_` 成员。
5. **布局不可变**：`EventData` 不暴露可写 `EventLayout*`；任何 batch 使用本地 `EventLayout`/`BatchLayout` 值。
   建议在 `include/app/EventLayout.h` 增加注释并保留其值语义；不要新增 `BatchLayout` 第二类型，除非 runtime 明确需要。

### 3.3 `AnalysisState`（建议 `include/app/AnalysisState.h` + `src/app/AnalysisState.cu`）

**职责**：只拥有当前 θ、常驻 A、Gram、版本/就绪标志；通过注入的 `FitAmplitudeOps` 调用 runtime/Gram 构建，自身不直接
调用 CUDA kernel/分配（便于 host-only 单测，也避免状态层变成第二个设备管理层）。

建议签名：

```cpp
// include/app/AnalysisState.h
#pragma once
#include <ComplexType.h>
#include <DevBuffer.h>
#include <MultiGpuStorage.h>
#include <torch/extension.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ctpwa {

class EventData;
class FitSnapshot;
struct StateEpoch;

// 常驻 A 缓存：state 拥有存储；runtime 通过 ops 写入，不共享给其它消费者。
struct AmplitudeCache {
    MultiGpuStorage<ctComplex> d_all_amplitudes;   // 每卡 A 表（float2 时按字节解释）
    int n_amplitudes = 0;
    int n_polar = 0;
    bool float_amps = false;
    bool phsp_freed = false;
};

// phsp Gram 缓存：state 拥有；d_phsp_matrix_double 仅流式模式非空。
struct GramCache {
    DevBuffer<ctComplex> d_phsp_matrix;
    DevBuffer<cuDoubleComplex> d_phsp_matrix_double;
};

// 2B 注入点（runtime/Gram 构建器在 analysis 装配；state 不反射/不直接调 CUDA API）
struct FitAmplitudeOps {
    // theta_dev: [n_theta] float64，位于 backend/主设备；n_theta==0 时可传空/undefined。
    // 写 state 拥有的 AmplitudeCache（A + 运行时内部 ∂A/∂θ 表须对应同一 θ）。
    // 不得修改 AnalysisState 的版本/标志；抛异常由 state 统一失效处理。
    std::function<void(const torch::Tensor& theta_dev, AmplitudeCache& out)> recompute_resident;
    // 用当前 AmplitudeCache + EventData 权重重建 Gram；写 state 拥有的 GramCache。
    std::function<void(const AmplitudeCache& amps, GramCache& out)> rebuild_gram;
    int n_theta = 0;
};

class AnalysisState {
public:
    AnalysisState();
    ~AnalysisState();
    AnalysisState(const AnalysisState&) = delete;
    AnalysisState& operator=(const AnalysisState&) = delete;
    AnalysisState(AnalysisState&&) = delete;
    AnalysisState& operator=(AnalysisState&&) = delete;

    // analysis::initialize 在 A/Gram 已经物化完成后调用，接管缓存并登记初始 θ。
    // 初始：theta_version=amp_version=gram_version=epoch=1；
    //       theta_valid=amp_ready=gram_ready=true；df_ready=(n_theta==0)。
    void adoptCaches(AmplitudeCache amps, GramCache gram,
                     torch::Tensor initial_theta_dev, FitAmplitudeOps ops);

    bool initialized() const;
    bool hasFreeTheta() const;
    int nTheta() const;

    // ---------- 两级同步 ----------
    // 语义：
    //  * n_theta==0：若 amp_ready/df_ready 则 no-op；失效时调用 ops 重新物化 A（空 theta）。
    //  * n_theta>0 ：输入校验通过后，保守地调用 ops.recompute_resident（避免每轮 NLL D2H
    //                同步；保留现有 free-θ 热路径工作量）；成功后 theta/θ_host 缓存更新、
    //                amp_version++/epoch++、gram_ready=false、amp_ready=df_ready=true；
    //                失败则 caches 标记不可用、epoch++、清 ready 标志后 rethrow。
    // 输入校验失败（numel/dtype）在调用 ops 前完成，旧状态不变。
    // 返回 true 表示 A 被重算。
    bool ensureAmplitudes(const torch::Tensor& theta_dev);

    // 仅当 gram_ready==false 才重建；成功后 gram_version++/epoch++/gram_ready=true。
    // amps 失效时抛 std::logic_error；phsp_freed 且 gram 不 ready 时抛 std::logic_error
    // （流式 Gram 只能在构造期从 phsp 批重建，不能从常驻 A 重建）。
    void ensureGram();

    // ---------- 只读访问（检查 ready/valid；不满足抛 std::logic_error） ----------
    const torch::Tensor& theta() const;
    const std::vector<double>& thetaHost() const;   // lazy D2H；禁止在 NLL 热路径调用
    const AmplitudeCache& amplitudes() const;
    const GramCache& gram() const;
    bool thetaValid() const;
    bool amplitudesValid() const;
    bool derivativesValid() const;
    bool gramValid() const;

    // 版本号：用于 FitSnapshot 检查与状态测试
    uint64_t epoch() const;
    uint64_t thetaVersion() const;
    uint64_t amplitudeVersion() const;
    uint64_t gramVersion() const;

    // 调用作用域只读视图；不拥有/不复制 A/Gram/EventData；仅 analysis 同步调用栈使用
    FitSnapshot snapshot(const EventData& events) const;

    // 显式失效/释放（release/异常收尾用）；epoch++；清空缓存与标志
    void invalidateAll();
    void release();

private:
    friend class FitSnapshot;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ctpwa
```

**版本/失效规则（精确）**：

| 事件 | `theta_version` | `amp_version` | `gram_version` | `epoch` | ready 标志 | 旧 snapshot |
|---|---|---|---|---|---|---|
| `adoptCaches`（A/Gram 已物化，初始 θ） | 1 | 1 | 1 | 1 | theta/amp/gram ready；`df_ready=(nθ==0)` | — |
| `ensureAmplitudes`（nθ>0，成功） | +1（每次成功应用 θ 请求；设备重算路径不做 host 比较） | +1 | 不变（Gram 内容未写） | +1 | amp_ready=df_ready=true；**gram_ready=false** | 全部访问器失效（epoch 不匹配） |
| `ensureAmplitudes`（nθ==0，缓存有效） | 不变 | 不变 | 不变 | 不变 | 不变 | 保持有效 |
| `ensureAmplitudes`（nθ==0，缓存失效，重算成功） | 不变 | +1 | 不变 | +1 | amp_ready=df_ready=true；gram_ready=false | 失效 |
| `ensureAmplitudes` 输入校验失败 | 不变 | 不变 | 不变 | 不变 | 不变 | 保持有效 |
| `ensureAmplitudes` ops 抛错 | 不变（θ 不再可信） | +1（内容可能部分写） | +1（依赖 A，不可信） | +1 | 全部清为 false | 失效；后续只能重新 ensure |
| `ensureGram`（已 ready） | 不变 | 不变 | 不变 | 不变 | 不变 | 保持有效 |
| `ensureGram`（重建成功） | 不变 | 不变 | +1 | +1 | gram_ready=true | 旧 snapshot 失效 |
| `ensureGram` 抛错/前置 amps 无效 | 不变 | 不变（amps 无效时） | +1（可能部分写） | +1 | gram_ready=false（amps 无效则清全部） | 失效 |
| `release/invalidateAll` | +1/清 | +1/清 | +1/清 | +1 | 全部 false | 失效；state 销毁后 weak token 过期亦抛错 |
| 仅创建 `snapshot` | 不变 | 不变 | 不变 | 不变 | 不变 | 新 snapshot 记录当前 epoch/版本 |

补充：`theta_version` 表示“最后一次成功应用到 A 的 θ 请求版本”，不承诺与上一次数值不同（设备入口保守重算，
不做 host 比较）；若调用方在冷路径显式传入同一 θ 张量并希望观测 no-op，可后续增加带 `theta_host` 的显式
`ensureAmplitudes` 重载，但不得进入 NLL 热路径。

- **为什么设备张量重算不比较 θ**：NLL 每次 forward 从 `params` 尾段取得 device θ；若为跳过重算而 `torch::to(CPU)` 比较，会在
  每轮拟合引入 D2H 同步，违背 P2B.3“不得拖慢 NLL 热路径”。因此设备张量 `ensureAmplitudes` 保守重算，工作量与现状
  `NLLFunction` 每轮 `reComputeAmps` 相同；后续若需优化，应在 batch/forward 级别引入专门的“theta 未变”确认，而不是
  state 内部隐式同步。冷路径（如 `reCalcAmp`/`getHessian`）沿用同一保守路径，保持基线行为与数值。
- **`df_ready` 必要性**：构造期只物化 A（`calculateAmplitudes`），`AmpCalc::d_dF` 首次 `reComputeAmps` 才分配
  （`AmpGen.cu:3266-3290`）。若只记 `amp_ready` 并在“同初始 θ”时跳过，首次 `getHessian`/`getNLL` 梯度会读到未初始化
  d_dF。故 state 记录 `df_ready`，`ensureAmplitudes` 要求 A 与导数表都就绪；构造期不主动 `reComputeAmps`（避免
  `with_trans` 元数据提前变化），初始 `df_ready=false`，首次 fit 调用重算补齐。
- **θ host 缓存**：`thetaHost()` 首次调用做一次 D2H 并缓存；`ensureAmplitudes`/失效时清缓存。`getFitFractions`/批量积分需要
  显式 θ；NLL 热路径只用 device θ。与现状 `currentThetaHost()` 的懒 D2H 语义一致（现状 `Analysis.h:684-693` 每次调用都
  从 tensor 拷；缓存后数值相同、减少重复 D2H；若担心逐位差异可先不缓存，只保留懒加载）。
- **异常安全**：`ensureAmplitudes` 先验证 dtype/numel（以及由 analysis wrapper 验证 device）再调用 ops；真正的 device
  kernel 错误通常是异步的，可能在后续同步点抛出；一旦抛出，state 不能再声称缓存有效，必须走 invalid → 重新 ensure 的恢复路径。
  不对旧 A/Gram 做回滚拷贝（符合 §3.3.5“不要为了只读强制恢复旧的大型缓存”）。

### 3.4 `FitSnapshot`（建议 `include/app/FitSnapshot.h`）

**职责**：`AnalysisState` 产生的、同步调用作用域内的只读版本视图；只给 `ResultComputer`/`MatrixIntegrator` 等结果/输出计算
使用；不拥有/不复制 A、Gram 或大缓存；不进入公共 Python API、不保存到长期对象或异步任务。

建议签名：

```cpp
// include/app/FitSnapshot.h
#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace ctpwa {

class AnalysisState;
class EventData;
struct AmplitudeCache;
struct GramCache;

class FitSnapshot {
public:
    FitSnapshot(const FitSnapshot&) = delete;
    FitSnapshot& operator=(const FitSnapshot&) = delete;
    FitSnapshot(FitSnapshot&&) = delete;              // 不允许存入容器/长期对象
    FitSnapshot& operator=(FitSnapshot&&) = delete;
    ~FitSnapshot() = default;

    // 全部访问器先检查 token/epoch/版本；不一致抛 std::logic_error。
    // EventData 自身不可变，但 state 销毁/失效后 snapshot 也不可用。
    const EventData& events() const;

    uint64_t thetaVersion() const;
    uint64_t amplitudeVersion() const;
    uint64_t gramVersion() const;
    uint64_t epoch() const;

    const torch::Tensor& theta() const;
    const std::vector<double>& thetaHost() const;
    const AmplitudeCache& amplitudes() const;   // 要求 amp_ready && amp_version 匹配
    const GramCache& gram() const;              // 要求 gram_ready && gram_version 匹配

    bool valid() const noexcept;                // 仅查 token/epoch；供日志/断言

private:
    friend class AnalysisState;
    FitSnapshot(const AnalysisState& state, const EventData& events);

    // 非 owning 弱令牌：state 拥有 shared_ptr<StateEpoch>，snapshot 持 weak_ptr。
    // 它不延长 AnalysisState 生命周期，只让“state 已销毁”也能报错而不是 UAF。
    std::weak_ptr<const StateEpoch> token_;
    const AnalysisState* state_ = nullptr;
    const EventData* events_ = nullptr;
    uint64_t theta_version_ = 0;
    uint64_t amp_version_ = 0;
    uint64_t gram_version_ = 0;
    uint64_t epoch_ = 0;
};

}  // namespace ctpwa
```

规则与理由：

1. **作用域/生命周期**：`FitSnapshot` 只能由 `AnalysisState::snapshot(events)` 生成；构造函数私有 + friend。禁止拷贝/移动；
   文档明确“仅同步调用作用域有效”；不进入 `main.cu` pybind；`include/output` 与 `RootResultWriter` 不得 include 它。
2. **版本检查**：`epoch` 是总闸（任何 `ensureAmplitudes`/`ensureGram`/失效都会 bump）；`theta_version/amp_version/gram_version`
   用于精确诊断（报错信息指出哪一项变化）。`amplitudes()`/`gram()` 还要检查对应 ready flag。
3. **非 owning**：只存指针 + 弱令牌；不持 A/Gram/EventData 的 `shared_ptr`；不复制大数组。弱令牌很小，不算大缓存，
   解决“state 先析构、snapshot 仍被误用”的 UAF；若 lead 认为弱令牌也属过度设计，可退化为纯 `const AnalysisState*` + 版本检查
   （此时生命周期错误为未定义行为，需在评审/测试纪律上兜底）。
4. **不进入公共 API**：不绑定 pybind；`tests/test_architecture_boundaries.py` 静态断言 `main.cu`/Python 无 FitSnapshot；
   `RootResultWriter.h/.cu`/`include/output` 不出现 `FitSnapshot`/`AnalysisState`。
5. **不跨异步**：没有线程/异步支持；文档标注非线程安全；不在 `std::function` 长期回调中捕获 snapshot；Writer 用 host `FitResult`。
6. **允许输出更新缓存**：`writeResult` 在创建 snapshot 前完成 `ensureAmplitudes/ensureGram` 与需要误差时的 Hessian；snapshot
   创建后只做纯计算，不调用会改状态的函数。结束（snapshot 析构）时 θ/A/Gram 已一致；异常时按 §3.3 的失效规则，不要求恢复旧缓存。

### 3.5 `FitResult`（host 结果载体）与 Writer 边界

现有 `include/output/FitResult.h:15-65` 已是 host-only（逐事件 total/partials、plot、legends、归一化量），writer 只吃
`FitResult const&`（`RootResultWriter.h:30-55`）。2B 最小扩展建议：

```cpp
// include/output/FitResult.h 追加（现有字段保持不变）
namespace ctpwa {
struct FitResult {
    // ... 现有字段 ...

    // ---- 参数元信息（host；用于持久化/复现；2B 不改变 ROOT schema） ----
    std::vector<double> params;              // 统一参数 [Re p, Im p, θ]
    std::vector<std::string> param_names;    // 与 analysis.getParamNames() 同序
    std::string parameterization;            // "FREEPARAMS"/"VSPACE"（可选元数据）

    // ---- 干涉矩阵（与现有 writer 输入布局兼容：diag + 上三角 off + 归一化 divisor） ----
    struct InterferenceMatrix {
        int n = 0;
        std::vector<double> diag;            // n
        std::vector<double> off;             // n*n，仅 i<j 使用
        double scale = 1.0;                  // W_rec/W_gen；0 或空=不写出
        bool valid() const { return n > 0 && !diag.empty() && scale > 0.0; }
    };
    InterferenceMatrix interference_rec;
    InterferenceMatrix interference_gen;

    // ---- 误差矩阵（行主序 n×n；空=不写出） ----
    struct SymmetricMatrix {
        int n = 0;
        std::vector<double> values;
        bool valid() const { return n > 0 && !values.empty(); }
    };
    SymmetricMatrix interference_rec_err;
    SymmetricMatrix interference_gen_err;

    // ---- integrals 树 ----
    struct Integrals {
        double N_rec = 0.0, W_rec = 0.0;
        double N_gen = 0.0, W_gen = 0.0;
        int npartials = 0;
    };
    Integrals integrals;

    // 注：SavedWeightInputs（mom_names + mom_host）仍由 writer 作为第二个 host 入参
    //（RootResultWriter.h:23-28）；它本身是 host 数据，不是 snapshot。若后续要求
    // writer 单入参，可再嵌入 FitResult；2B 不强制。
};
}
```

Writer 侧最小改动：

```cpp
// include/output/RootResultWriter.h（保留现有方法以兼容现有 C++ 测试；新增 overload）
void writeInterferenceMatrix(const std::string& name,
                             const ctpwa::FitResult::InterferenceMatrix& m);
void writeMatrix(const std::string& name,
                 const ctpwa::FitResult::SymmetricMatrix& m);
void writeIntegrals(const ctpwa::FitResult::Integrals& s);
// 其余 writeLegends/writeSavedWeight/writePlot* 保持吃 FitResult（已如此）
```

- **不改变 ROOT 对象名/分支/布局**：matrix 仍按 `diag/off/scale` 写 `TMatrixD`；误差仍行主序；integrals 仍 5 分支。
  `tests/cpu_backend/test_result_writer.cpp` 与所有 uproot 测试是兼容性守卫。
- **Writer 不持有 snapshot**：`RootResultWriter` 头只依赖 `FitResult.h` 与 host `LorentzVector`；静态审计禁止出现
  `FitSnapshot`/`AnalysisState`/`torch::Tensor`（现有 output 纯度脚本 `scripts/check_output_purity.sh` 继续通过）。
- **`writeResult` 推荐顺序**（P2B.4/P2B.5）：
  1. 校验 params/H 的 dtype/device/长度（错误先于状态变更/文件创建）；
  2. 若需要误差且 `hessian_in` 为空：先计算 `H = getHessian(params)`（通过统一 state 协议；必要时会更新记录 θ）；
     若 `hessian_in` 非空：校验其形状/dtype；
  3. `state.ensureAmplitudes(theta)` + `state.ensureGram()`；构造局部 `FitSnapshot snap = state.snapshot(events)`；
  4. 纯计算：ResultBuilder → FitResult（含 plots/legends/saved weight 输入）；MatrixIntegrator → 矩阵；MatrixErrors →
     误差（显式传入 H、theta、snapshot）；全部填入 `FitResult`；
  5. snapshot 作用域结束（不再访问）；
  6. 打开 `RootResultWriter` 并写出 `FitResult`；异常时 RAII 关闭、无 snapshot 残留。
  这样把“状态一致性窗口”缩到纯 host/device 计算阶段，Writer 之前不打开文件；也避免在 snapshot 持有期间调用会改状态的 Hessian。
- **writeResult 异常恢复语义**：步骤 1/2 失败通常不改 A/Gram（或按 state 失效规则）；步骤 3 失败按 §3.3 标记失效；
  步骤 4 失败不回滚 A/Gram（已一致或失效标记），但 snapshot 不再使用，文件未打开；步骤 6 失败由 writer RAII 关闭，
  θ/A/Gram 仍停在 params θ（一致）。后续 `getNLL`/`writeResult` 在需要时重新 ensure 恢复。

### 3.6 与现有模块的适配（最小改动）

#### 3.6.1 `AnalysisContext` / `ResultBuilder`

- **现状**：`AnalysisContext`（`include/app/AnalysisContext.h:25-44`）是含 17 个裸指针的可变视图；`ResultBuilder.cu` 用它读
  A/事件/权重/plots，并在流式分支改写 `ctx.event_layout->events_offsets/amp_offsets`（`ResultBuilder.cu:223-239,271-272`）。
- **2B 目标**：`ResultBuilder.h` 改为消费 `FitSnapshot` + 一个只读 `ResultBuilderConfig`（plot configs/legends）：

```cpp
// include/app/ResultBuilder.h
#include <FitSnapshot.h>
#include <FitResult.h>
#include <OutputWorkspace.h>

namespace ctpwa {
struct ResultBuilderConfig {
    const ConfigParser* config = nullptr;      // 只读 getPlotConfigs()
    const std::vector<std::string>* legends = nullptr;
};
struct ResultBuilderOps {
    using Vp4All = std::vector<std::map<std::string, std::vector<LorentzVector>>>;
    std::function<OutputWorkspace&(int)> output_workspace;
    // 显式 batch layout；不得读/改 analysis 成员布局。2A runtime 就绪后由 runtime batch eval 取代。
    std::function<MultiGpuStorage<ctComplex>(const Vp4All&, const EventLayout& batch_layout)>
        calculate_amplitudes;
};
FitResult buildFitResult(const FitSnapshot& snapshot,
                         const ResultBuilderConfig& config,
                         const ResultBuilderOps& ops,
                         const torch::Tensor& extended_vector,
                         const std::vector<int>& wave_mask,
                         bool has_waves);
}
```

- 流式分支：构造局部 `EventLayout batch_layout`（每卡事件数/offsets），通过 `ops.calculate_amplitudes(Vp4_chunk, batch_layout)`
  调用；**不写 `snapshot.events()`**；不需要保存/恢复。
- `ResultBuilder.cu` 读取：
  - A：`snapshot.amplitudes().d_all_amplitudes`、`n_amplitudes/n_polar/float_amps`；
  - 事件/momenta/权重/Σw/phsp_freed：`snapshot.events()`；
  - nSLvectors：`snapshot.events().amplitudeLayout().nSLvectors`（或 `AmplitudeCache` 附带）；
  - plots/legends：`ResultBuilderConfig`。
- `AnalysisContext` 在 2B 退场（唯一调用点 `AnalysisWrite.cu:114`、`AnalysisMethods.cu:269`）；`generateMC` 直接用
  `config_parser_` 与 state `initialized`；若外部确需兼容，可保留一个只读 shim 到 2C，但不得再被新代码使用。

#### 3.6.2 `NLLFunction`（`include/fit/NLLFunction.h`）

- **最小改动**：`getNLL` 负责解析/校验 θ 并调用 `state.ensureAmplitudes(theta)`；`NLLFunction::forward` **删除**
  `amp_calc->reComputeAmps` 块（`NLLFunction.h:124-146`）。之后 forward 假设 A + d_dF 已就绪：
  - free-θ 分支继续走现有融合扫描（`NLLFunction.h:205-247`），**不调用 `ensureGram`**、不重建 B̄；
  - fixed-θ 分支使用 state 的 Gram（`NLLFunction.h:248-287`），`getNLL` 在 fixed-θ 时先 `ensureGram()`；
  - `phsp_freed` 分支用 state 的 `d_phsp_matrix_double`（`182-204`），无需重建；
  - `amp_calc`/runtime 句柄仍用于 `computeResonanceGradient` 和 `floatOutput()`；2A runtime 内部持有它；
  - 签名/autograd 返回张量个数不变（避免改 backward 返回表，`NLLFunction.h:712-780`）；只需调用方保证 A 已就绪。
- 可选：保留 `ensureAmplitudes` 内与原先 `NLLFunction.h:134` 等价的同步/计时点（若仍需要 profiling 语义）；不影响数值。
- `getNLL(params)` 建议在调用前校验 `params.numel() == getNParams()`，错误参数先报错、不改 state。

#### 3.6.3 `FullHessian`（`include/fit/FullHessian.h` / `src/fit/FullHessian.cu`）

- `analysis::getHessian(params)`：
  1. 校验 params 长度/device；
  2. 取 θ（有自由 θ 时 `params[2*ncf:]`）；
  3. `state.ensureAmplitudes(theta)`；`state.ensureGram()`；
  4. 取 `FitSnapshot snap = state.snapshot(event_data_)`（或直接从 state 取视图构造 ctx）；
  5. 构造 `FullHessianCtx`（A/Gram/权重/事件/几何/runtime 句柄/workspaces），调用 `getHessian`。
- `FullHessian.cu` 的 `reComputeAmps`（111-124）与 `rebuildPhspGram`（145-150）**移出**到 wrapper（或加 `state_prepared` 标志并
  在 2B 设置；推荐移出，使数值函数纯化）。这样 `getHessian(p2)` 结束后记录 θ、A、Gram 都在 θ2，B4 修复。
- 注意：`FullHessian` 在 `phsp_freed` 下不重建 Gram（143-144 注释），wrapper 的 `ensureGram` 在 `gram_ready==true` 时 no-op；
  `phsp_freed` 仅允许无自由 θ，因此不会出现“A 变但 Gram 无法重建”。
- `FullHessianCtx` 构造字段来自 snapshot/EventData（`d_all_amplitudes`、`events`、`offsets`、weights、Gram 指针、
  `data_total_weight`/`bkg_integral`、`n_amplitudes/n_polar/primary_dev/float_amps/phsp_freed`）；`amp_calc` 改为 runtime 提供的
  fit derivative handle；`free_params_to_amplitudes` 仍由参数/耦合映射提供（静态，不属于 state）。

#### 3.6.4 `FitFractions` / `CouplingHessian`（`getFitFractions` / `getEfficiency`）

- `fitFractions`/`efficiency`/`matrixForSample` 保持 fit 层无状态；`FitFractionCtx` 回调由 analysis 用 snapshot 构造：
  - `batch_integrals`：显式 `theta_host` + 局部 layout，不读 `fit_state_.theta`；
  - `phsp_matrix_from_gram`：从 `snapshot.gram()` 构建 `PhspGramInputs`（B̄ + events + weights + nSLvectors）；
  - `coupling_hessian`：从 snapshot A/Gram + params_ 构造 `CouplingHessianCtx`；
  - `free_params_to_amplitudes`：静态耦合映射。
- 分析入口策略：
  - 无 `phsp_truth`（`getFitFractions`）或缺少 `phsp`/`phsp_truth`（`getEfficiency`）：保持现状早退（不要求 Gram/state）；
  - `hessian_in` 非空：不需要 Gram；snapshot 需 θ/A 有效（或允许只有 θ/A；不调用 `gram()`）；
  - `hessian_in` 为空：若需要读 B̄ 计算耦合 Hessian，先 `ensureGram()`，再 snapshot；这样 G1/G2 的误差也基于当前 θ 的 Gram。
- `getFitFractions`/`getEfficiency` 不写 θ/A/Gram；`MatrixErrors` 的 θ 扰动仅是局部参数扫描（见 3.6.5）。

#### 3.6.5 `BatchIntegrals`（`include/fit/BatchIntegrals.h` / `src/fit/BatchIntegrals.cu`）

当前 `BatchIntegralCtx` 的 `events_offsets`/`amp_offsets`（`BatchIntegrals.h:30-31`）只用于保存/恢复，实际批扫描用局部
`t_ev_off/t_amp_off`（`BatchIntegrals.cu:218-223,239`）；`current_theta_host`（39）在每批读全局 `fit_state_.theta`。最小纯化：

```cpp
struct BatchIntegralCtx {
    // 只读配置/数据（EventData + static config）
    const EventData* events = nullptr;
    const ConfigParser* config = nullptr;   // data_files/data_order/particles
    const AmplitudeLayout* layout = nullptr;
    int primary_dev = 0;

    // 显式调用参数（不再读全局 state）
    std::vector<double> theta_host;         // 空 = 无自由 θ / 用配置初值
    // callback：输入 batch 的 Vp4 + 局部 layout + theta，返回每 GPU A 表；不触碰 resident layout
    std::function<MultiGpuStorage<ctComplex>(
        const std::vector<std::map<std::string, std::vector<LorentzVector>>>&,
        const EventLayout& batch_layout, const double* d_theta)> calculate_amplitudes;
};
```

- 删除 `ctx.events_offsets/amp_offsets` 与 `offset_guard`（`BatchIntegrals.cu:131-139,282-283`）、删除 `current_theta_host`
  （`AnalysisMethods.cu:83`、`BatchIntegrals.cu:114-120`）；`BatchIntegrals` 内部构造局部 layout 并传给回调。
- 数值逻辑（文件读取/权重/批大小/`computeTruthIntegrals`）不变；`theta_host` 由 snapshot 提供。
- 2A runtime 就绪后，`calculate_amplitudes` 回调由 runtime batch eval 实现；在 2B 若 runtime 未完全就绪，可暂由 runtime 内部
  legacy 适配器提供，但不得在 app 层重新展开模型。

#### 3.6.6 `MatrixErrors`（`include/fit/MatrixErrors.h` / `src/fit/MatrixErrors.cu`）

- 删除 `set_theta/get_theta` 回调（`MatrixErrors.h:35-36`、`MatrixErrors.cu:39-42,86-87,310`）以及 `hessian` 回退回调
  （或保持为“显式输入 H”要求）；改为：
  ```cpp
  struct MatrixErrorCtx {
      // 只读状态/视图
      const EventData* events = nullptr;
      const AmplitudeLayout* layout = nullptr;
      const GramCache* gram = nullptr;          // 或 d_phsp_matrix / double 指针
      const std::vector<double>* n_slvectors = nullptr;
      std::vector<double> theta_host;           // 显式 θ，供批量积分
      int n_amplitudes = 0;
      int primary_dev = 0;
      bool has_gen = false;

      std::function<int()> n_vector;
      std::function<torch::Tensor(const torch::Tensor&)> free_params_to_amplitudes;
      std::function<void(const std::string&, const torch::Tensor&,
                         const std::vector<torch::Tensor>&,
                         const std::vector<torch::Tensor>&,
                         double*, double*, double*, double*, double*, double*, double*, int)>
          batch_integrals_full;  // 显式 θ/layout 的纯积分
  };
  std::vector<torch::Tensor> computeMatrixErrors(const MatrixErrorCtx& ctx,
                                                 const torch::Tensor& params,
                                                 const torch::Tensor& hessian);
  ```
- `writeResult` 已在上层把 `H` 算好（无 H 时先 `getHessian(params)`；有 H 时校验）；`computeMatrixErrors` 不再调用 `getHessian`，
  不再 `set_theta`；中心矩阵/误差计算与 `theta_host` 使用同一 snapshot θ。这样纯函数、无状态副作用，`test_errors_do_not_leave_theta_perturbed`
  自然成立。
- `MatrixIntegrator` 已经纯（`MatrixIntegrator.cu:11-63`）；只是 `phsp_matrix`/`file_integrals` 闭包改为读 snapshot 并显式
  传 theta/layout；`MatrixIntegratorCtx` 可增加 `has_phsp` 等现有字段即可。

#### 3.6.7 `getIntensity` / `generateMC`

- 现状 `getIntensity`（`Initialize.cu:674-746`）使用局部 `AmpCalc` + `calculateAmplitudes`，并临时改 `event_layout_` offsets。
- 2B 目标：改用 runtime 的 batch 求值（显式局部 `EventLayout`/momentum 表 + `params` 尾段 θ），**不触碰** `EventData` 的
  resident layout/θ/A/Gram，也不创建第二套模型。`generateMC` 继续作为兼容包装（Phase 3 再独立 ToyMC）。
- 若 2A runtime 尚不能提供无副作用的 batch 求值，可暂时保留局部临时 AmpCalc 适配器（`LegacyIntensityAdapter`），但必须：
  - 使用局部 `EventLayout`（不再写 analysis 成员 offsets）；
  - 不共享主 runtime 的 resident A/dF/θ；
  - 明确删除条件（runtime batch eval 就绪）。
- 测试：`test_toymc_state.py` 要求 NLL 逐位不变；`test_mc_amplitude.py:90-107` 要求不泄漏；`test_get_intensity_theta_dependence`
  与 `writeResult` 同比例。迁移后应保持。

#### 3.6.8 `writeInterfResult`（deprecated）

- 保留并保持功能；C++ 侧加注释/`[[deprecated]]` 属性（若编译告警可只加注释+Python docstring），`main.cu` 帮助文本标
  `[deprecated]`（由 lead 协调 `main.cu`）。
- 迁移到统一状态协议：`ensureAmplitudes(theta)` + `ensureGram()` + snapshot；流式分块用局部 layout；输出来自 `FitResult`
  子集；不再手写 offset guard（无 offset 改写）。
- 删除另开兼容性 PR（F4），不在 2B 删除。

#### 3.6.9 `Initialize` / `release` 顺序

建议目标顺序（2B 最小实现；保持数值/内存行为）：

1. 读 config、建 `DecayInfo`、选 `ParameterPlan(spec)`；`decay_info_` 已唯一展开模型。
2. 建 `RuntimeBuilder`/`AmplitudeRuntime`（不读数据；用 `RuntimeSpec` 最小字段；2C 完整 plan 前用 Fit 分配适配器）。
3. 读 momenta（phsp/data/bkg）、设备检测、精度/存储 traits；派生 `AmplitudeLayout`（n_amplitudes/n_polar/nSLvectors/
   polarization_map/float_amps/phsp_freed）。
4. 用 `EventDataBuilder` 构造 `EventData`：
   - 需要先有 `events` 分卡（由 momenta 数量 + n_gpus 决定，`initializeMultiGPUs` 逻辑可移入 builder）；
   - 构造 resident offsets（注意 `phsp_freed` 分支的主表相对约定，`Initialize.cu:344-387` 的规则必须原样保留）；
   - 读取权重并接管所有权，计算 `data_total_weight/bkg_integral/phsp_total_weight`。
5. `FitAllocationAdapter` 依据 `EventData` + `AmplitudeLayout` + `Profile` 做 preflight/尺寸；分配 A/Gram 缓存（移入 state）
   与 workspaces。
6. `runtime` 物化初始 A（等价当前 `calculateAmplitudes` resident 路径，含 `phsp_freed` 的 data+bkg 主表）；随后在
   `phsp_freed` 下分批构建 double/float Gram（等价 `Initialize.cu:563-601`），否则从 resident A 构建 Gram（602-616）。
7. `AnalysisState::adoptCaches(A, Gram, initial_theta_dev, ops)`（初始 θ = 配置初值；`df_ready=(nθ==0)`）。
8. 参数计划/slots 一致性校验、gauss 约束设置、`releaseStaticCasData`、设备恢复（保留现有 `Initialize.cu:423-477,632,648`）。
9. `release()`：`state.invalidateAll()`/释放 state caches、`event_data_.release()`、`adapter.release()`、`runtime` 释放、
   `params_.freeCouplingData()`；保持现有上下文探针与设备恢复；顺序保证任何析构/异常路径不 double free、不泄漏。

> **初始化顺序的数值注意**：`W_total`/weights 必须按与现状相同的顺序和 `1/W` 归一化进入 Gram 与 NLL；`phsp_freed` 下
> Gram 的 float+double 双份、`W_total` 缩放必须与 `Initialize.cu:563-601` 完全一致（`test_free_phsp_matrix.py` 守护）。
> `with_trans` 的额外 block 元数据来自首次 `reComputeAmps`；第 6 步物化 A 不应调用 `reComputeAmps`（保留基线行为）。

### 3.7 各公开/内部 API 的目标行为（P2B.5 迁移矩阵）

| API | 准备/同步 | snapshot | 状态副作用 | 兼容/注意 |
|---|---|---|---|---|
| `getNLL` | 校验 params；`ensureAmplitudes(θ)`；fixed-θ 时 `ensureGram()`；free-θ 不 ensureGram | 否 | 更新记录 θ/A+dF；free-θ 标 `gram_ready=false`；fixed-θ 使用新鲜 Gram | 返回/autograd 不变；NLL 热路径不重建 Gram；失败可恢复 |
| `getHessian` | 校验；`ensureAmplitudes(θ)` + `ensureGram()` | 是（或等价 ctx views） | 更新记录 θ/A/Gram（**B4 修复**：θ 同步到 params θ） | 删除 strict xfail；FullHessian 不再内部重算 |
| `reCalcAmp` | 校验 size/dtype；`ensureAmplitudes(θ)` + `ensureGram()` | 否 | θ/A/Gram 一致（同现状） | 失败后由下一次 ensure 恢复；不恢复旧缓存 |
| `writeResult` | 校验 params/H；需要误差且无 H 先算 H；`ensureAmplitudes` + `ensureGram` | 是（计算阶段） | θ/A/Gram 终态在 params θ；无 offset 改写 | 先算后写；writer 仅吃 FitResult；异常不杀后续调用 |
| `writeInterfResult` | `ensureAmplitudes` + `ensureGram` | 是 | θ/A/Gram 一致（新增 Gram 同步） | 保留功能；标 deprecated；输出树不变 |
| `getFitFractions` | 早退检查；无 H 时 `ensureGram()`；有 H 不需要 Gram | 是 | 不写状态 | 误差不再用陈旧 Gram；中心值/数值不变（除修复误差口径） |
| `getEfficiency` | 同上 | 是 | 不写状态 | 同上 |
| `computeMatrixErrors` | 上层提供 H（或显式传入）；不内部 getHessian/set_theta | 是 | 不写状态 | 纯函数化；`test_errors_do_not_leave_theta_perturbed` 自然通过 |
| `matrixForSample("phsp")` | `ensureGram()`（内部/未绑定） | 是 | 不写状态 | 内部 API |
| `getIntensity`/`generateMC` | runtime batch eval + 显式 θ/layout | 否 | **不写 state/EventData** | NLL 前后逐位一致；不泄漏 |
| 调试 getter | 读 state/snapshot；`phsp_freed` 检查 | 可选 | 无 | 保持返回值/错误语义 |
| `release` | `invalidateAll` + owners release | 否 | 全部释放，`initialized=false` | 幂等；上下文失效安全 |
| `getFreeBlockInfo` | 读 runtime | 否 | 无 | 注意 `with_trans` 首次 forward 后的基线行为 |

### 3.8 与 Phase 2A 的接口边界

#### 3.8.1 状态归属矩阵

| 状态/资源 | 2A/2B 目标 owner | 说明 |
|---|---|---|
| `DecayInfo`（含 `ParameterPlan`/`Profile`） | 共享不可变（`DecayInfo`） | 物理模型只展开一次；analysis 通过 `getDecayInfo()` 共享 |
| `AmpProgram`（host block/slot/模板） | `RuntimeBuilder` 持有 `shared_ptr<const AmpProgram>` | 不包含设备 module/handle/workspace/JIT 运行状态 |
| `AmplitudeRuntime`（Fit 实例） | **analysis 独占**（`std::unique_ptr`） | 模型 block/slot 运行期登记、A 求值、∂A/∂θ 表、batch workspace、JIT 状态、设备资源；不读/不拥有 data/phsp/bkg、权重、Gram；不经由 `shared_ptr` 跨消费者共享 |
| 常驻 A 存储 | **AnalysisState**（`AmplitudeCache`） | fit cache；runtime 在 `ensureAmplitudes` 中写入；不是 runtime 私有副本 |
| ∂A/∂θ 表及 fit-rich 求导/梯度/Hessian 贡献 | **AmplitudeRuntime** 内部（`FitDerivativeHandle` 或暂时 `AmpCalc*` 封闭在 runtime 内） | 属于 runtime 的“振幅/导数求值”；其就绪状态与 `AnalysisState::amp_version` 绑定；不进入 `FitSnapshot`（snapshot 给结果计算用 A/Gram/θ） |
| phsp Gram | **AnalysisState**（`GramCache`） | 需要 EventData 权重；Gram 构建由 ops/gram builder 完成，runtime 不拥有 Gram；2C 可改由 ExecutionPlan/gram module 持有 |
| 四动量、权重、Σw、事件数/布局、几何 | **EventData** | 不可变；runtime 构建/查询不依赖数据；求值调用时消费 EventData/显式 momenta/layout |
| Fit 工作区（NLL/Hessian/Output workspace） | **FitAllocationAdapter/FitWorkspaces**（2B 临时）→ 2C `ExecutionPlan` | 与 A/Gram 解耦；analysis/state 不把 workspace 暴露给公共 API；不进入 snapshot |
| 尺寸/预检/显存布局 | **FitAllocationAdapter**（P2B.7）→ 2C `ExecutionPlan` | 单入口；不得新增布局公式；2C 删除 |
| 耦合参数矩阵/约束/静态参数定义 | 静态 `ParameterPlan` + analysis/`Parameters`（只读定义） | gauss 约束等统计项在 2B 暂留；长期应归 Objective/拟合参数层（Phase 4） |
| 当前 θ / 版本 / ready | **AnalysisState** | 唯一同步协议 |
| `fit_mode` 显示、精度/流式 traits | analysis 不可变 traits / `RuntimeSpec` | 不进入 state 可变字段 |
| `AmpEvaluator`（公共窄接口） | ToyMC/外部消费者独占独立 runtime | analysis 不使用 `AmpEvaluator`；不共享 runtime；`AmpEvaluator` 仍 move-only owning、PImpl 独占 runtime |

#### 3.8.2 2B 需要 2A 冻结的最小接口（建议签名，名称 2A owner 可微调，语义必须固定）

```cpp
// 建议头（2A owner 最终定路径/名）：include/amplitude/AmpProgram.h / AmplitudeRuntime.h / AmpEvaluator.h
namespace ctpwa {

struct RuntimeSpec {                 // 2A 最小字段（2C 再扩展）
    BackendKind backend;             // 编译期/构造期确定
    int device = 0;
    PrecisionMode precision;         // A 存储/计算档位
    int batch_size = 100000;         // 2A 最小 batch 策略输入
};

struct BatchExecutionPlan {          // Profile + ParameterPlan + RuntimeSpec 派生
    int n_amplitudes = 0;
    int n_polar = 0;
    int batch_size = 0;
    std::size_t amplitude_bytes = 0; // 输出 A 尺寸；workspace 归 runtime 持有
    // batch offsets / output sizes 等 2A 最小字段
};

class AmpProgram;                    // 不可变 host block/slot/模板
class AmplitudeRuntime {             // 非线程安全、单消费者；构造不读数据
public:
    // ---- 2A 公共/内部求值（AmpEvaluator 走这里）----
    torch::Tensor intensity(const MomentaBatch&, const std::vector<double>& params) const;
    BatchAmplitudeResult evaluateBatch(const Momenta&, const BatchExecutionPlan&,
                                       const ThetaView&) ;  // 任意数据 batch 求 A；不触碰 resident A/dF

    // ---- 2B fit-rich 内部接口（必须由 2A 提供或由同一 owner 在 P2B 补）----
    // 1) 物化/重算 resident A（写入 caller/state 提供的 AmplitudeCache）
    void evaluateResidentAmplitudes(const EventData&, const torch::Tensor& theta,
                                    AmplitudeCache& out);
    // 2) 上述调用同时准备 runtime 内部 ∂A/∂θ 表；2B state 通过 amp_version 绑定
    const FitDerivativeHandle& derivatives() const;
    // 3) 给 NLL/FullHessian 使用的内部 fit 操作（可暂时暴露 runtime 内部 AmpCalc 句柄）
    //    典型：nFreeResParams(), computeResonanceGradient(...), computeUnifiedHessian(...),
    //          floatOutput(), slots(), casList()（调试）
    FitDerivativeHandle& fitDerivatives();
    const AmplitudeLayout& geometry() const;
    // 4) 生命周期/设备
    void release();
};

class AmpEvaluator {                 // 公共、move-only、owning facade；保持窄接口
    struct Impl; std::unique_ptr<Impl> impl_;
public:
    std::vector<double> intensity(const MomentaBatch&, const std::vector<double>& params) const;
};
}
```

`FitAmplitudePort`（2B 内部适配层，建议放 `include/app/FitAmplitudePort.h`）只做**调用级/批级**桥接（不在逐事件热路径引入 virtual）：

```cpp
struct FitAmplitudePort {
    // 由 runtime owner 实现/或直接使用具体 AmplitudeRuntime
    virtual ~FitAmplitudePort() = default;
    virtual const AmplitudeLayout& geometry() const = 0;
    // 当前 A+dF 重算；写 state 的 AmplitudeCache
    virtual void recomputeResident(const torch::Tensor& theta, AmplitudeCache& out) = 0;
    // 任意 batch 求 A；显式 layout/theta；不触碰 resident A/dF（或使用 runtime 独立 batch workspace）
    virtual void evaluateBatch(const std::vector<std::map<std::string, std::vector<LorentzVector>>>&,
                               const EventLayout& batch_layout,
                               const torch::Tensor& theta,
                               MultiGpuStorage<ctComplex>& out) = 0;
    // fit 层导数/梯度/Hessian 贡献句柄（2B 暂以 runtime 内部句柄暴露）
    virtual FitDerivativeHandle& derivatives() = 0;
};
```

**2A 必须满足的边界条件**（与 G2A/G2B 对齐）：

1. `RuntimeBuilder`/`AmplitudeRuntime` 构造不读 data/phsp/bkg、不依赖 `EventData` 内容；同一 `DecayInfo + ParameterPlan` 下可重复构建独立 runtime。
2. `AmpEvaluator`/`AmplitudeRuntime` 不持有/共享 `shared_ptr<AmplitudeRuntime>`；`AmpEvaluator` move-only owning；无全局单例/函数级 static buffer。
3. `BatchExecutionPlan` 实际用于 batch A 分配与 workspace；2B 直接消费，不再另算 batch 尺寸（P2B.7 只保留 Fit/Resident 分配 adapter）。
4. `evaluateBatch`/`getIntensity` 不修改 resident A/dF/Gram/state，使 `test_toymc_state`/`test_get_intensity_isolated` 可保持。
5. fit-rich 接口必须覆盖当前 NLL/FullHessian 从 `AmpCalc` 用到的能力（`nFreeResParams`、A+dF 重算、`computeResonanceGradient`、
   `computeUnifiedHessian`、`floatOutput` 等）；否则 2B 无法删除 `amp_calc_`/`calculateAmplitudes` 二次展开。
6. `AmpProgram` 只存不可变 host 元数据；`AmpCasDecay` 的 SL 表/四动量/device 缓冲归 runtime（或 runtime 的 batch workspace），
   不得留在 `AmpProgram` 或 analysis。

#### 3.8.3 2B 允许的临时适配器与删除条件（P2B.7）

| 适配器 | 用途 | 放置/写域 | 硬性限制 | 删除条件 |
|---|---|---|---|---|
| `FitAmplitudePort` + `FitRuntimeAdapter` | 把 state/analysis 的 ensure/batch 调用接到 2A runtime；若 2A fit-rich 尚未全部落地，可在 runtime 边界内桥接 `AmpCalc` | `include/app/FitAmplitudePort.h`（2A/2B owner 共同评审）+ runtime 实现 | analysis/app 层不得重新构造 `AmpCasDecay/Amp2BD`；不得有第二份可被共享的 runtime；桥接只在调用/批级；仅一份模型展开 | 2A runtime 直接提供 3.8.2 全部 fit-rich 调用后删除；**最迟 G2B 不得保留 app 层模型展开** |
| `FitAllocationAdapter`（P2B.7） | 统一 A/Gram/Hessian/Output/批窗口的尺寸、预检与 workspace 所有权入口，替代当前散落公式 | `include/app/FitAllocationAdapter.h` + source；analysis owner | **不得新增尺寸公式/隐藏布局**；复用现有 `MemoryLayout`/批策略/分配函数；明确 `PHASE 2B TEMPORARY`；预检与分配引用同一份 plan；不修复/掩盖 B3（2C 负责） | Phase 2C P2C.2/P2C.4 接管 Fit/Resident `ExecutionPlan` 与完整账本后删除；G2C 静态/测试检查无残留 |
| `LegacyIntensityAdapter`（仅当需要） | 2A batch eval 未就绪时给 `getIntensity`/`generateMC` 提供局部 A | analysis 内部（不进入 state） | 必须使用局部 `EventLayout`，不写 EventData resident layout，不触碰 state/A/Gram；无全局缓存；每 analysis 一份；不共享/不重建第二个 resident runtime | runtime `evaluateBatch` 可用后删除；最迟 Phase 3 独立 ToyMC 入口落地时删除 |
| `AnalysisContext`/`FitState`/`AmplitudeStore` 兼容 shim | 过渡期旧调用点 | `include/app/` | 只能作为只读视图/组合，不得成为第二真相；新代码不得使用；不得再含可变 offsets/θ 副本 | P2B 完成后删除（或留到 2C 清理） |

当前散落、`FitAllocationAdapter` 应集中/委托的尺寸/窗口逻辑（便于 2C 接管与避免遗漏）：

- `Analysis.h:697-709` `phspGramBatchEvents()`（512 MiB / free/8 / 150k 上限，`cudaMemGetInfo` 失败显式抛错）
- `Initialize.cu:238-291` 预检 `MemoryLayout` 构造；`573-580` 流式 phsp 批大小（100k / 200MB）
- `ResultBuilder.cu:159-161,215-222` 输出/流式批大小与 200MB 上限
- `AnalysisWrite.cu:399-406` `writeInterfResult` 流式批大小
- `BatchIntegrals.cu:124-130` `batch_size=100000` / `CTPWA_TRUTH_BATCH`
- `src/output/OutputWorkspace.cu:13-47` `writeResultWindowEvents`（100k / 200MB / free/4 / `CTPWA_WR_BATCH`）
- `include/device/MemoryLayout.h:11-122` 现有预检尺寸；`src/device/DeviceManager.cu:119-123,318-320,365-366` 查询/回退（B3）
- `src/amplitude/AmpGen.cu:3266-3305` `AmpCalc` 懒分配的 `d_dF/d_prop6/d_kin`（当前预检未覆盖；2C 账本要纳入）

> 2B 不要求在此时修复 B3 或把所有懒分配纳入预检；只要求 **不引入第二套公式**，并让 adapter 的入口/删除条件可审计。

---

## 4. P2B.1–P2B.5 最小可验证拆分、测试与风险

### 4.1 P2B.1：analysis 拥有 runtime、移除内部重复模型语义

**最小可验证拆分**

1. 冻结 2A runtime 头 + `FitAmplitudePort`（§3.8.2）；`analysis` 增加唯一 runtime 成员（建议 `std::unique_ptr<AmplitudeRuntime>`，
   或 `FitAmplitudePort` 句柄持有 runtime；不再有 `AmpCalc amp_calc_` 成员）。
2. `initializeDecayChains` 只从 `DecayInfo`/`ParameterPlan` 取名称/维度/参数计划；删除 `particles_` 复制（用 `decay_info_.particles()`）、
   `chains_info_` 复制（用 `decay_info_.chainInfos()`）、无用 `resonances_`/`n_gls_`（或保留为局部）。
3. 把当前 `calculateAmplitudes`（`Analysis.h:899-1220`）的所有调用点路由到 runtime：
   - init resident 物化（`Initialize.cu:364,390`）
   - 流式 Gram 构建（`Initialize.cu:595-598` → `PhspGramBuild.cu:119`）
   - `getIntensity`/`generateMC`（`Initialize.cu:711-736`）
   - `computeFileBatchIntegrals`（`AnalysisMethods.cu:84-88`）
   - `ResultBuilder` 流式（`ResultBuilder.cu:240`）与 `writeInterfResult` 流式（`AnalysisWrite.cu:424`）
   然后删除 `Analysis.h` 中的 `calculateAmplitudes` 物理展开。
4. Model/plan 一致性校验保留：ParameterPlan slots vs runtime slots；`getFreeBlockInfo` 改读 runtime 的诊断视图（保持语义）。
5. `AnalysisContext` 不再提供 `amp_calc_`/`calculateAmplitudes` 等可变回调；generateMC 改用 config/state。

**验收/测试**

- 2A runtime 全部测试（无数据构建、两实例隔离、`AmpEvaluator` owning/move-only、最小 `BatchExecutionPlan` 实际使用）。
- `tests/test_architecture_boundaries.py` 新增静态断言：`include/app/Analysis.h` 不再包含 `AmpCasDecay`/`Amp2BD` 构造；
  `src/app/*` 不出现 `make_shared<AmpCasDecay>`/`Amp2BD amp2bd`；analysis 仅有一个 runtime 成员；
  `tests/test_parameter_plan.py`、`test_model_host_only.py`、`test_static_model_baseline.py` 通过（模型不变）。
- 既有 `getNLL/getHessian/getFitFractions/writeResult` 数值回归（`test_numerical.py`、golden、`test_endtoend.py`）。
- `getIntensity`/`generateMC` 隔离/泄漏/θ 依赖测试（`test_mc_amplitude.py`、`test_toymc_state.py`、`test_device_leak.py`）。
- 两个 analysis 实例独立 runtime：交错 NLL/Hessian 不互相污染（`test_workspace_isolation.py` 扩展）。

**风险/冲突文件**

- 高风险：`src/amplitude/AmpGen.cu`（runtime owner 独占）、`include/app/Analysis.h`、`src/app/Initialize.cu`、`AnalysisMethods.cu`、
  `AnalysisWrite.cu`、`ResultBuilder.cu`。
- 风险点：`with_trans` block 元数据、`trans/var_equal` 参数广播、`free_phsp` 流式路径、多卡设备恢复、`getIntensity` 临时 buffer 峰值；
  runtime batch eval 必须支持显式 layout/θ，否则无法替代旧回调。

### 4.2 P2B.2：拆分 EventData / AnalysisState，权重与数据侧常量归 EventData

**最小可验证拆分**

1. 新增 `EventData`/`EventDataBuilder` 与 `AnalysisState` 头/源（§3.2/§3.3）；先不改变公开 API，只替换内部成员归属。
2. 迁移：
   - `Vp4_all_`、`data_weights_/phsp_weights_/bkg_weights_`、`data_total_weight_/bkg_integral_` → `EventData`；
   - `d_all_amplitudes`、`d_phsp_matrix*` → `AnalysisState::AmplitudeCache/GramCache`；
   - `nSLvectors/n_amplitudes/n_polar/n_polar_total/polarization_map/float_amps/phsp_freed` → `AmplitudeLayout`；
   - `memory_layout_`/preflight/工作区 → `FitAllocationAdapter`（可在 P2B.1/2 之间先保留在 analysis，随后移入 adapter）；
   - `FitState`/`AmplitudeStore` 退场或降为只读组合视图。
3. **删除所有 offsets 临时改写**（§1.4 表）：
   - `BatchIntegrals` 不再持有/改 resident offsets；
   - `ResultBuilder` 流式用局部 layout；
   - `getIntensity`/`writeResult`/`writeInterfResult`/`PhspGramBuild` 同样局部 layout；删除 save/restore guard。
4. `release()` 改按 owner 释放；保证 `_alloc_ledger` 在 release 后为 0、重复 release/析构安全；保留 CUDA 上下文探针。

**验收/测试**

- 既有权重/流式/输出回归：`test_data_weights_write.py`、`test_phsp_weights_write.py`、`test_free_phsp*.py`、
  `test_write_leaves_state.py`、`test_write_result_robustness.py`、`test_theta_propagation.py`、`test_endtoend.py`。
- 泄漏/所有权：`test_device_leak.py`（含 release 子进程）、`test_ownership.py`；建议新增带 `data_weights/phsp_weights` 的
  release 零 live_count 子进程用例（验证 EventData 权重所有权）。
- Host C++ 单测（`tests/cpu_backend/test_analysis_state.cpp` 或由 verifier 提供）：
  - EventData 只读访问器/events/totals/layout 构造与 Σw（可用最小编排/fake 权重验证，不依赖 GPU）；
  - AnalysisState 初始 flags/版本、ensure/失效（见 §4.3）；
  - `static_assert` EventData 不可拷贝（move-only）/FitSnapshot 不可拷贝移动。
- 静态审计（`test_architecture_boundaries.py`）：
  - `include/app/AnalysisState.h` 不含权重/四动量/事件数据字段；
  - `include/app/EventData.h` 拥有 momenta/weights/layout；
  - `src/app/ResultBuilder.cu`/`BatchIntegrals.cu` 不再给 `events_offsets`/`amp_offsets` 赋值；
  - `include/output` 不引用 `EventData/AnalysisState`。

**风险/冲突文件**

- `Analysis.h`/`Initialize.cu`/`AnalysisMethods.cu`/`AnalysisWrite.cu`/`ResultBuilder.cu`；`include/app/{EventLayout,AmplitudeStore,FitState,AnalysisContext}.h`；
  `include/fit/{BatchIntegrals,PhspGramBuild,MatrixErrors,FitFractions,FullHessian,NLLFunction}.h`；`src/fit/*`；`include/output/*`（若加矩阵字段）。
- 风险：初始化顺序/`W_total` 数值；`phsp_freed` 主表偏移规则；权重释放与进程退出；多卡 current device；`getIntensity` 临时内存峰值。

### 4.3 P2B.3：两级同步 `ensureAmplitudes` / `ensureGram`，统一状态协议

**最小可验证拆分**

1. 实现 `AnalysisState` 全部规则（§3.3）；注入 `FitAmplitudeOps`：`recompute_resident`（runtime/legacy 适配）与 `rebuild_gram`
   （`PhspGram` + EventData 权重）。
2. 迁移入口（按依赖顺序）：
   - `getNLL`：校验/取 θ → `ensureAmplitudes`；fixed-θ → `ensureGram`；free-θ 不 ensureGram；NLLFunction 删除内部重算。
   - `getHessian`：校验/取 θ → `ensureAmplitudes` + `ensureGram` → 构造 snapshot/ctx → `FullHessian` 删除内部重算/重建。
   - `reCalcAmp`：校验 → `ensureAmplitudes` + `ensureGram`。
   - `getFitFractions`/`getEfficiency`：早退；无 H 时 `ensureGram`；snapshot + 显式 θ/layout；不再使用 `currentThetaHost` 全局。
   - `computeMatrixErrors`：去 `set/get theta`、去内部 `getHessian` 回退；由 `writeResult` 预先给 H。
   - `BatchIntegrals`：显式 θ + 局部 layout，去掉 offset mutation/guard。
   - `writeInterfResult`：`ensureAmplitudes` + `ensureGram`。
3. 异常恢复：按 §3.3 表；`writeResult` 按 §3.5 顺序；`getHessian`/`getNLL` 失败后下一次调用重新 ensure；不恢复旧大缓存。
4. B4 修复：`getHessian` 更新记录 θ；删除 `tests/test_state_interleaving.py:293-330` strict xfail，改写为通过测试，
   更新文件 docstring/状态表（`tests/test_state_interleaving.py:1-41`、[baseline §4](architecture-m1-baseline.md:281-328)）。

**验收/测试**

- 现有状态/数值测试：`test_state_interleaving.py`、`test_theta_propagation.py`、`test_write_leaves_state.py`、
  `test_matrix_errors.py`、`test_mc_amplitude.py`、`test_toymc_state.py`、`test_free_phsp*.py`、`test_workspace_isolation.py`、
  `test_numerical.py`/golden、`test_efficiency.py`、`test_matrix_validation.py`、`test_interference.py`。
- 新增/扩展测试（§4.5）：ensure 语义、失败恢复、B4 转正、stale Gram、NLL 热路径不重建 Gram、多实例隔离。

**风险/冲突文件**

- `include/fit/NLLFunction.h`、`src/fit/FullHessian.cu`、`src/fit/BatchIntegrals.cu`、`src/fit/MatrixErrors.cu`、`src/fit/FitFractions.cu`、
  `src/fit/CouplingHessian.cu`；`src/app/AnalysisMethods.cu`、`AnalysisWrite.cu`、`Initialize.cu`、`Analysis.h`；
  `tests/test_state_interleaving.py`。
- 风险：`getHessian` 行为变更（B4 方案）、`getFitFractions` 误差口径变化/多一次 Gram 重建、NLL 热路径性能（移出重算后的同步/计时）、
  失败路径异步 CUDA 错误、设备恢复、GPU 多卡；需 lead 在 GPU 上跑既定分组并记录。

### 4.4 P2B.4：FitSnapshot + FitResult host/writer 收敛

**最小可验证拆分**

1. 实现 `FitSnapshot`（§3.4）及 C++ host 测试（版本/失效/作用域/不拥有/不可拷贝移动/弱令牌失效）。
2. `ResultBuilder` 改吃 `FitSnapshot` + `ResultBuilderConfig`，不再使用 `AnalysisContext`/不改 layout；
   `MatrixIntegrator`/`MatrixErrors`/`FitFractions` 的 analysis 装配改为 snapshot 视图 + 显式 θ。
3. 扩展 `FitResult`（§3.5）；`RootResultWriter` 加 overload（保持旧方法）；`tests/cpu_backend/test_result_writer.cpp`
   增加 host-only 矩阵/integrals/params 场景并写入 `build_and_run.sh`。
4. `writeResult` 按 §3.5 顺序：校验 → [无 H 时先算 H] → ensure → snapshot → 纯计算填 FitResult → snapshot 结束 → writer；
   `writeInterfResult` 同样用 snapshot + FitResult 子集，保留功能并标 deprecated。
5. 静态审计：`FitSnapshot` 不进 pybind、`main.cu`/`include/output` 不出现；Writer 只吃 `FitResult`/host。

**验收/测试**

- `test_result_writer.cpp` 扩展（ROOT 读回逐项）；`test_legends.py`、`test_plot_obs.py`、`test_data_weights_write.py`、
  `test_phsp_weights_write.py`、`test_efficiency.py`、`test_matrix_validation.py`、`test_interference.py`、
  `test_theta_propagation.py:146-173`、`test_write_result_robustness.py`、`test_free_phsp_matrix.py`。
- 静态：`scripts/check_output_purity.sh`；`test_architecture_boundaries.py` 新断言（FitSnapshot 非公共、Writer 不含 snapshot）。
- 异常：bad Hessian/shape、空 truth/phsp、坏输出路径（建议新增 `test_write_result_bad_path_then_recover`）；
  恢复后 NLL/A/FF 一致且后续 writeResult 成功。

**风险/冲突文件**

- `include/app/ResultBuilder.h`、`src/app/ResultBuilder.cu`、`include/app/Analysis.h`、`src/app/AnalysisWrite.cu`；
  `include/output/{FitResult.h,RootResultWriter.h}`、`src/output/RootResultWriter.cu`；
  `include/fit/{MatrixIntegrator.h,MatrixErrors.h,FitFractions.h}`、`src/fit/{MatrixIntegrator.cu,MatrixErrors.cu,FitFractions.cu}`；
  `tests/cpu_backend/test_result_writer.cpp`、`tests/cpu_backend/build_and_run.sh`。
- 风险：`writeResult` 大函数重排（容易漏 `waves`/saved_weight/plots/weights/流式/空样本路径）；ROOT 输出逐值兼容；
  FitResult 内存峰值（矩阵/误差为 O(npartials²) 小；避免复制逐事件大数组）；`computeMatrixErrors` 预计算 H 使 bad-H 测试时序变化；
  `writeInterfResult` 增加 Gram 重建的开销/行为。

### 4.5 P2B.5：公开/内部入口迁移与 `writeInterfResult` deprecated

**最小可验证拆分**

1. 按 §3.7 矩阵逐项迁移 `getNLL/getHessian/reCalcAmp/writeResult/writeInterfResult/getFitFractions/getEfficiency/
   computeMatrixErrors/getIntensity/generateMC` 与调试 getter；公开签名不变。
2. 验证输入校验：`getNLL/getHessian/writeResult/writeInterfResult` 校验 params 长度/dtype/device；`reCalcAmp` 保留原检查；
   错误发生在状态/文件变更前（或按 §3.3 失效）。
3. `writeInterfResult` 标记 deprecated（C++ 注释/属性 + Python docstring；由 lead 决定是否加运行时 warning，默认不加以免
   破坏现有测试/脚本）；保留 `saved_weight` 树语义（已知与 writeResult 重名属历史问题，不在 2B 改）。
4. 删除 B4 strict xfail、更新状态基线说明；新增测试见 §4.6。
5. 更新 `doc/architecture-m2-notes.md`（由 lead/集成 owner 写；记录行为变化、接口、验证、2C 交接）。

**验收/测试**

- CPU 后端全量 pytest（既有 + 新增；由 lead/verifier 运行）；host C++ 单测；GPU 既定分组（lead 调度）；
  `scripts/check_output_purity.sh`、`scripts/check_device_calls.sh`（新代码不得增加裸 `cudaSetDevice`）。
- 重点验证：交错调用不混参；writeResult 异常恢复；多实例隔离；权重/ROOT 输出；`writeInterfResult` 仍可用且标 deprecated。

**风险/冲突文件**

- 同 P2B.1–P2B.4；`src/app/main.cu`（binding docstring/属性；lead 持有）；`tests/test_state_interleaving.py`（B4 xfail 删除）；
  `tests/test_write_result_robustness.py`、`tests/test_mc_amplitude.py`、`tests/test_toymc_state.py` 等扩展。

### 4.6 建议新增测试清单

| 测试文件/用例（建议名） | 覆盖点 | 类型/阶段 |
|---|---|---|
| `tests/cpu_backend/test_analysis_state.cpp`（新增，链接 `AnalysisState.cu`；fake `FitAmplitudeOps`，host-only） | `ensureAmplitudes` 成功更新版本/标记 Gram 脏；`ensureGram` no-op/重建；`ensureGram` 前置 A 无效报错；`recompute` 异常使 state 失效并可从下一次 ensure 恢复；`rebuild_gram` 异常保留 A 但 Gram/快照失效；NLL-like 仅 ensureAmplitudes 不触发 Gram 重建；snapshot 版本/epoch/accessor 检查；snapshot 非 copy/move、无公共构造；state 销毁后 snapshot 抛错（弱令牌）；两 state 实例隔离 | C++ host；P2B.3/P2B.4 |
| `tests/cpu_backend/test_result_writer.cpp`（扩展） | FitResult 新矩阵/integrals/params 字段经 overload 写出并读回；Writer 只吃 host FitResult；不构造 analysis/不碰 GPU | C++ host；P2B.4 |
| `tests/test_analysis_state.py`（新增） | 公开 API 层面的 B4 修复：`getNLL(p1)->getHessian(p2)->getFitFractions` 的 A/FF 均在 θ2；`getHessian` 后记录 θ/A/Gram 一致；`getHessian(p2)->getNLL(p1)` 后 `getFitFractions` 无 H 误差与 fresh 参考一致（陈旧 Gram 回归；若误差灵敏度不足则标记并补充内部/C++ 断言）；两实例交错隔离；`getHessian` 后 `writeResult`/`getNLL` 可复现 | Python；P2B.3/P2B.5 |
| `tests/test_state_interleaving.py`（修改） | 删除 `test_hessian_leaves_state_consistent_xfail_B4` 的 strict xfail；改为通过的 `test_get_hessian_synchronizes_recorded_theta`；更新 docstring/状态表；保留 3 个守卫测试；新增 stale-Gram 相关断言 | Python；P2B.3（文件归 verifier） |
| `tests/test_write_result_robustness.py`（扩展） | bad H dtype/shape 异常后 NLL、A、FF、Hessian 一致且后续 writeResult 成功；坏输出路径异常后状态一致；空 truth/phsp 仍正常；每次异常后验证 θ/A/Gram 未混参 | Python；P2B.4/P2B.5 |
| `tests/test_architecture_boundaries.py`（扩展） | EventData 拥有 weights/momenta/layout，AnalysisState 不含权重、非可变源；analysis 单一 runtime、无 app 层模型展开；FitSnapshot 不在 pybind/main.cu/output；Writer 吃 FitResult；ResultBuilder/BatchIntegrals 不改 layout；MatrixErrors 无 set/get θ；NLLFunction/FullHessian 不再内部重算（按最终接口）；`FitAllocationAdapter` 有 `PHASE 2B TEMPORARY` 标记；`writeInterfResult` deprecated 标记 | Python 静态；P2B.1–P2B.5 |
| `tests/test_mc_amplitude.py` / `tests/test_toymc_state.py`（扩展） | `getIntensity`/`generateMC` 不改变 NLL（已有）、A/FF（新增）；θ 依赖不变；无泄漏；EventData resident layout 不被改写（用后续 NLL/A 对比） | Python；P2B.2/P2B.3 |
| `tests/test_workspace_isolation.py`（扩展） | 两 analysis 实例 state/runtime/workspace 独立；交错 `getNLL/getHessian/writeResult` 后互相不污染；`FitSnapshot` 不共享 | Python；P2B.1/P2B.3 |
| `tests/test_device_leak.py`（扩展） | 带权重配置 release 后 live_count=0（EventData 权重所有权）；新 runtime/state/adapter 重复操作不增长；析构安全 | Python/C++；P2B.2 |
| `tests/test_parameter_plan.py` / `tests/test_static_model_baseline.py` | 模型/计划不变；`getFreeBlockInfo` 仍符合基线（不得因 init 额外 reCompute 改变）；golden 通过 | 既有回归；P2B.1/P2B.2 |
| `tests/test_runtime*.py`（2A owner 新增） | 无数据构建 runtime；两 runtime 独立；AmpEvaluator owning/move-only；最小 RuntimeSpec/BatchExecutionPlan 实际使用；`evaluateBatch` 不扰动 resident | 2A/G2A |
| `tests/test_write_leaves_state.py`、`test_theta_propagation.py`、`test_matrix_errors.py`、`test_free_phsp*.py`、`test_data_weights_write.py`、`test_phsp_weights_write.py`、`test_efficiency.py`、`test_matrix_validation.py`、`test_interference.py`、`test_endtoend.py`、`test_numerical.py` | 数值/输出/状态 golden 回归（保持通过） | 既有；2B 无行为漂移 |

**测试设计注意**：

- `tests/conftest.py:51-67` 的 `make_analysis` 是 session cache；新状态测试要避免一个测试的 θ/A 状态污染复用实例（沿用
  `reuse=False` 或末尾 `reCalcAmp` 复位，参考 `test_theta_propagation.py:71`）。
- B4 转正后，`tests/test_state_interleaving.py` 的模块 docstring 和 `doc/architecture-m1-baseline.md` 描述的“getHessian 不更新记录 θ”
  是 M1 基线事实，不应改写 M1 文档；在 M2 notes 中记录行为变更并说明严格 xfail 已移除。
- 若 `getFitFractions` 无 H 时 `ensureGram` 改变误差数值，需要先确认现有 `test_matrix_validation`/`test_efficiency` 的参考实现
  也是“当前 θ 的 B̄”，而不是依赖旧的陈旧值；如果发现旧测试隐含陈旧 B̄，属于修 bug，应记录为有意差异并更新测试参考，
  不能改容差硬凑。

### 4.7 预计风险/冲突文件汇总

| 风险 | 影响 | 缓解/负责人 |
|---|---|---|
| 2A runtime 缺 fit-rich 接口 | P2B.1 无法删除模型二次展开；2B 卡住或违反 INV-01/03 | lead 冻结 2A 契约（D1）；`m2-runtime` 与 `m2-analysis` 共同评审 `FitAmplitudePort`；必要时同一 owner 连续实现 |
| 热文件并发写 | 冲突/覆盖 | 严格按 §5 写域与单 owner；`Analysis.h`/Initialize/AnalysisMethods/AnalysisWrite 仅 `m2-analysis`；`AmpGen.cu` 仅 `m2-runtime`；`main.cu`、`scripts/*`、`tests/test_static_model_baseline.py` 归 lead；`tests/test_state_interleaving.py` 仅 verifier |
| B4 方案改变既有 API 副作用 | 调用方/测试预期 | D2 决策；删除 strict xfail；M2 notes 记录；CPU/GPU 回归 |
| `getFitFractions` 误差口径变化 | 数值/测试差异 | 先确认参考口径；D3 决策；必要时只修复“陈旧 Gram”并保留中心路径 |
| `writeResult` 重排漏路径（waves/saved_weight/plots/weights/流式/空样本） | 输出回归 | 拆 P2B.4 子步骤；以 `test_result_writer.cpp`+全部 uproot 测试+C++/Python 回归护航；先做等价重排再加字段 |
| 初始化顺序/W_total/权重变化 | NLL/Hessian 微差或峰值变化 | 保持现有 kernel/归约顺序；`W_total` 存储替换单独可回退 commit；`test_free_phsp_matrix`/`test_memory_monitor`/golden 对比 |
| offsets 不可变化影响流式/Gram/批路径 | 结果错误/崩溃 | 局部 layout 必须显式传；`test_free_phsp*`、`test_toymc_state`、`test_get_intensity_isolated`、`test_free_phsp_matrix` 回归；`PhspGramBuild` no-exception-guard 顺带修复 |
| 异常路径/异步 CUDA 错误 | 状态未失效/后续 UAF | state 失效规则 + fake ops 注入测试；`test_write_result_robustness`；GPU `compute-sanitizer`/lead 测试 |
| 设备/上下文与析构 | 段错误/double free/live_count | 保留 release 探针与顺序；`test_ownership.py`、`test_device_leak.py`、GPU `test_sequential_analyses_restore_primary_device` |
| `with_trans` 元数据基线 | golden/参数计划测试变化 | init 不调用 reComputeAmps；2A 若改 block 元数据另立任务并更新 golden（lead） |
| 2B 临时 adapter 变第二真相 | G2C 债务/布局漂移 | 强制 marker+静态审计+删除条件；P2B.7 不新增公式；2C owner 验收 |
| GPU 验证缺口（本机无卡/lead 正在测） | 只验证 CPU/host | lead 调度 GPU 分组；本设计列出 GPU 风险项：多卡 device 恢复、流式/float 档、`test_get_intensity_isolated`/`test_memory_monitor`/`test_recalc_amp_restores_primary_device` |

---

## 5. 建议 agent 任务拆分（写域、依赖、接口 owner）

> 与计划 §6.2 一致：接口先冻结、热文件单 owner、W4 (2A) → W5 (2B) 按 gate 推进；新增文件/测试可在合同冻结后并行。
> 建议把 M2 拆成以下 6 个协作角色（lead 可合并/调整；每个写域互斥）：

| Agent（建议名） | 角色/阶段 | 写域（互斥） | 依赖 | 接口 owner / 交付 |
|---|---|---|---|---|
| **m2-runtime** | W4 / Phase 2A + runtime fit-rich | `include/amplitude/{AmpProgram,AmplitudeRuntime,AmpEvaluator,RuntimeSpec}.h`（新）、`include/amplitude/AmpGen.cuh`、`src/amplitude/*`（含 `AmpGen.cu`）、`include/app/FitAmplitudePort.h`（新；runtime 接口 owner 写，m2-analysis 评审）、`tests/test_amp_runtime*.py` | M1/G1；接口合同（lead+design） | **runtime 接口 owner**；先交付 2A 最小 runtime + fit-rich 内部接口（D1）；G2A 测试；不写 app/fit/output 其它热文件 |
| **m2-state** | W5a / EventData+AnalysisState+FitSnapshot | `include/app/{EventData,AnalysisState,FitSnapshot}.h`、`include/app/AmplitudeLayout.h`（如需）、`src/app/{EventData.cu,AnalysisState.cu}`（新）、`include/app/EventLayout.h`（仅值语义注释/小幅） | 合同冻结；不依赖 runtime 实现（ops 回调） | **state 接口 owner**；交付 §3.2–§3.4 头/源与 host 可测试实现；不写 `Analysis.h`/`main.cu`/fit/output |
| **m2-fit** | W5b / fit 层状态适配 | `include/fit/NLLFunction.h`、`include/fit/FullHessian.h`、`src/fit/FullHessian.cu`、`include/fit/{BatchIntegrals,MatrixErrors,MatrixIntegrator,FitFractions,CouplingHessian}.h`、`src/fit/{BatchIntegrals,MatrixErrors,MatrixIntegrator,FitFractions,CouplingHessian}.cu`、`include/fit/FitWorkspace.h`（如需要） | state/runtime 接口冻结；与 m2-analysis 对齐 ctx 字段 | fit ctx 接口 owner；交付纯化（显式 θ/layout/H、去 set/get θ、去内部重算）与适配 diff；不写 app/output |
| **m2-output** | W5d / host FitResult + Writer | `include/output/{FitResult.h,RootResultWriter.h,OutputWorkspace.h}`、`src/output/{RootResultWriter.cu,OutputWorkspace.cu}`、`src/output/Figure.cu`（如需）、`tests/cpu_backend/test_result_writer.cpp` | FitResult 合同；不依赖 runtime/state | output 接口 owner；交付 FitResult 加法字段 + writer overload + host-only 测试；不写 app/fit |
| **m2-analysis** | W5c / G2B 集成 owner | `include/app/Analysis.h`、`include/app/{AnalysisContext.h,ResultBuilder.h,AmplitudeStore.h,FitState.h}`、`src/app/{Initialize.cu,AnalysisMethods.cu,AnalysisWrite.cu,ResultBuilder.cu}`、`include/app/FitAllocationAdapter.h`（新）、`src/app/FitAllocationAdapter.cu`（新） | runtime + state + fit + output 接口；按 P2B.1→P2B.5 分片合并 | **G2B 集成 owner + 热文件唯一 owner**；负责接线、删除 `calculateAmplitudes` 二次展开、清理 offsets mutation、适配/删除 `AnalysisContext`/`FitState`、写 P2B.7 适配与 2C 删除条件；`FitAmplitudePort` 由 m2-runtime 写、m2-analysis 集成消费；`main.cu` 改动交 lead 合并 |
| **m2-verify** | 独立验证 / Gate G2B | 新/扩展测试：`tests/test_analysis_state.py`、`tests/test_state_interleaving.py`（删 xfail）、`tests/test_architecture_boundaries.py`、`tests/test_write_result_robustness.py`、`tests/test_mc_amplitude.py`/`test_toymc_state.py`/`test_workspace_isolation.py`/`test_device_leak.py` 扩展、`tests/cpu_backend/test_analysis_state.cpp`、`tests/cpu_backend/build_and_run.sh`（测试条目）；不改 `tests/test_static_model_baseline.py`/`scripts/*`（lead 持有，含 `a2cbc88` M1 GPU 适配） | 合同冻结；按合同先写测试（可先红） | 测试 owner；独立于实现；执行 host/C++/CPU 验证并报告；GPU 分组交 lead |
| **lead** | 接口裁决/合并/Gate | `src/app/main.cu`（含 `a2cbc88` 的 M1 GPU 适配）、`scripts/*`、`tests/test_static_model_baseline.py`、`doc/architecture-m2-notes.md`、最终 golden/计划文档 | — | 最终裁决 D1–D7、批准行为变更、GPU 测试与 G2B 签收 |

**依赖/顺序建议**

1. **Step 0（接口冻结）**：lead + m2-runtime + m2-state + m2-analysis 敲定 §3.2–§3.5/§3.8 的 header 签名与 2A fit-rich 范围；
   产出接口头（可先 stub/编译占位），禁止并行写同一 header。
2. **Step 1（可并行）**：
   - m2-runtime：2A runtime + fit-rich（关键路径）；
   - m2-state：EventData/AnalysisState/FitSnapshot 实现 + host 可测；
   - m2-output：FitResult/writer 扩展；
   - m2-verify：按合同写新测试 + 扩展静态审计（可先失败）。
3. **Step 2**：m2-fit 在 state/runtime 头冻结后实现 fit ctx 纯化；与 m2-analysis 对齐字段；m2-analysis 开始接入 state/EventData/adapter
   的骨架（先不删除旧路径，保持每步可编译）。
4. **Step 3（m2-analysis 分片集成，建议顺序）**：
   - S1 P2B.2：EventData/AnalysisState 接管数据/权重/缓存 + 局部 layout（保持旧求值回调；数值不变）；
   - S2 P2B.1：runtime 接管模型/振幅求值，删除 `calculateAmplitudes` 二次展开与 `amp_calc_`；
   - S3 P2B.3：ensure 协议 + NLL/Hessian/批量积分/误差迁移 + B4 修复；
   - S4 P2B.4/P2B.5：FitSnapshot + FitResult/writeResult 重排 + writeInterfResult deprecated + API 校验；
   - 每个 S 后跑对应回归；m2-verify 同步验收；不得把 S1–S4 堆成一个大 PR（计划 §6.2/§8）。
5. **Step 4**：m2-verify 完整 CPU/C++ 验证；lead 跑 GPU 既定分组、检查 golden/内存/泄漏；G2B 签收；更新 `doc/architecture-m2-notes.md`
   与 2C 交接（FitAllocationAdapter 删除、Fit/Resident ExecutionPlan、B3/账本）。

**并行/写域规则提醒**

- `include/app/Analysis.h`、`src/app/Initialize.cu`、`AnalysisMethods.cu`、`AnalysisWrite.cu`、`ResultBuilder.cu`、`src/amplitude/AmpGen.cu`、
  `src/app/main.cu` 是热文件，按计划只能单 owner 合并；其他 agent 通过新文件/接口/测试贡献，不直接改热文件。
- 若 2A runtime 需要修改 `AmpGen.cu` 而 m2-fit 需要修改 `NLLFunction.h`/`FullHessian.cu`，写域天然分离，但接口字段必须书面冻结；
  任何跨边界的字段增删由接口 owner（runtime/state/analysis）在合同里更新，其他 agent 不自行扩展。
- `tests/cpu_backend/build_and_run.sh` 的编译条目由 verifier 统一加，其他 agent 提供测试源路径；避免并发编辑同一脚本。

---

## 6. 非目标与后续交接（2C/Phase 3/4）

本设计不包含、2B 也不应顺手做：

- Fit/Resident `ExecutionPlan`、完整 `RuntimeSpec`、完整内存账本、设备查询失败修复（B3）→ **2C**；
  `FitAllocationAdapter` 必须在该阶段删除，`P2C.2/P2C.4` 验收。
- Backend 原语集中化（`ExecutionBackend`/peer/transfer/query）→ 2C；2B 新代码不得增加裸 `cudaSetDevice`，沿用现有 device 层。
- 独立 ToyMC/`PhaseSpaceSource`/`TGenPhaseSpace` → Phase 3；`analysis.generateMC` 保留兼容包装。
- `Objective`/`LikelihoodTerm` 抽取、nuisance/profile 参数 → Phase 4；`gauss_constr` 2B 保持现有行为。
- `writeInterfResult` 删除/合并（F4）→ 另开兼容性 PR；2B 只保留 + 标记 deprecated。
- 参数化/θ 持久化元数据（计划 §9.6）→ 后续 ADR；2B 的 `FitResult` 可留 `params/param_names/parameterization` 字段，但不改 ROOT schema。
- 既有 B7 反向 include 清理已完成；2B 新增规则是 `include/output` 不引用状态、`include/fit` 不反向 include app 状态（显式 ctx）、
  `include/app` 状态头不 include `Analysis.h`。
- 本报告不修改 `doc/architecture-m1-baseline.md`/`architecture-m1-notes.md` 的 M1 基线事实；M2 行为变化（B4 修复、状态协议、测试退出条件）
  写入 M2 notes。

### 附：本报告核对但未执行的事项

- 未运行 `setup.py build_ext`（CPU/GPU 构建由 lead 管理）、未运行 pytest/C++ 单测、未启动 GPU 任务。
- 未验证 GPU 多卡/current-device、原生 float 档、流式 phsp 大样本性能与内存峰值；这些需 lead 在 GPU 环境按 §7.2 分组验证。
- 代码级行号基于当前工作树（`git log -1` = `a2cbc88`；`main.cu` 含该提交的 M1 GPU 适配）；若后续整理 `main.cu` 导致行号变化，以函数名/符号为准。
