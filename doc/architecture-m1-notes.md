# M1 实施合同与变更记录（ARCHITECTURE_REFACTOR_PLAN.md）

> 分支：`refactor/model-runtime-m1`（从 `b901672` 创建，代码基线同 `627bb24`）
> 范围：M1 = Phase 0 / G0 + Phase 1 / G1
> 状态：实施中；本文记录接口合同、兼容性决定、验证命令和后续 Phase 2A 交接。

## 1. 本次 M1 的接口合同

### 1.1 ConfigParser（P1.1 / INV-06）

- `ConfigParser` 负责“解析 + 语法/外部引用校验”，不负责数据文件是否存在。
- 新增：
  - `bool isValid() const`：文件加载成功、无解析错误、显式外部文件合法、粒子表非空且基本结构合法。
    不要求 `DecayChains`/`Data` 存在（兼容 `PhaseSpaceGenerator` 使用的最小配置）。
  - `const std::vector<std::string>& errors() const`：构造期收集的所有错误。
  - `bool validateModel(std::vector<std::string>* out = nullptr) const`：模型级校验（供
    `DecayInfo`/`analysis` 调用）；要求 `DecayChains` 非空、每条链有 decay steps、
    `intermediates` 引用的共振态存在、过滤后不空链等。
- 显式声明的外部文件（`Resonances: <file>`、`Constraints.chains: <file>`、
  `Constraints.chains_exact: <file>`）缺失、空或非法 → 记录错误、`isValid()` false。
- 未声明的可选节点缺失仍允许（如未写 `Plot`、未写 `bkg`）。
- 构造器捕获全部解析异常（`YAML::Exception`、`std::runtime_error` 等），不得留下半解析状态。
- 不在 `ConfigParser` 阶段检查 `Data` 指向的 `.dat`/`.root` 是否存在（运行期由 DataReader 检查）。

`analysis` 对无效配置显式抛 `std::runtime_error`（`DecayInfo` 保持可查询的 `isValid()`/`errors()`，
便于 host-only 诊断和 PhaseSpaceGenerator）。这是与旧行为（打印 warning 并返回半初始化对象）的
有意差异，见 §3。

### 1.2 DecayInfo（P1.2 / INV-01）

- `DecayInfo` 是唯一公共静态模型入口：
  - `struct Plan; std::shared_ptr<const Plan> plan_;`（PImpl，构造后不可变）
  - `isValid()`、`errors()`、`profile()`
  - `parameterPlan(ParameterizationSpec)` / `parameterPlan(int fit_mode)` / `defaultParameterPlan()`
- 物理链、共振态、JP/SL、全同组/nSigma、振幅顺序/名字只在构造期展开一次。
- 默认 FREEPARAMS 语义：`print()`、`paramNames()`、`nFreeParams()`、`couplingMatrix()` 保持旧行为
  （`paramNames()` 只返回耦合参数名；`nFreeParams()` = 耦合自由参数数）。
- `resonanceParamNames()` 改为从默认 `ParameterPlan::ThetaBindings` 取真实自由 theta 名，
  修正旧版 Custom 特例、`fix_var`/`free_var`/`var_equal`/`trans` 造成的列表偏差（有意差异，见 §3）。
- `DecayInfo` 不读任何数据文件；数据文件不存在/声明错误只影响 `analysis`/运行期读取。

### 1.3 ParameterizationSpec / ParameterPlan（P1.3 / INV-02）

- `include/config/ParameterPlan.cuh` 定义：
  - `ParameterizationSpec{FREEPARAMS, VSPACE}`
  - `CouplingMap`：`CouplingMatrixResult matrix` + 自由耦合参数名；第一版仅复线性映射。
  - `ThetaBindings`：`ThetaSlot`（name/block/resonance/param/init/lower/upper）、
    `ThetaGhost`（var_equal）、`ThetaConjugateBroadcast`（同名共享/trans 折叠）。
  - `BlockBinding`/`ResonanceBinding`：每块运行期参数元数据（共振态顺序、free 参数、
    free_range、skip/conjugate、site、nSL）。
  - `Profile`：`n_chains/n_waves/n_amplitudes/n_sl_groups/n_sl_total/n_sigma_total/n_theta` 与
    `slcombs_per_jp`/`nsigma_per_jp`。
  - `ParameterPlan`：spec + coupling + theta + blocks + profile。
- `DecayInfo::parameterPlan(spec)` 返回不可变计划；`DecayInfo` 构造时同时派生 FREEPARAMS 与
  VSPACE 两份计划，VSPACE 只重算 `CouplingMap`（保留 trans 折叠），不重新展开物理链/共振组合。
- 参数一致性以实际 `AmpCalc` slots/拟合参数向量为 golden：`ParamPlan.theta` 的槽顺序、名字、
  init/lower/upper、owner/ghost 关系必须与 `analysis.getParamNames()`、`getFreeResParams()` 一致；
  `ParameterPlan::paramNames()` 必须与 `analysis.getParamNames()` 一致。
- `analysis(config, fit_mode)`：0→FREEPARAMS、1→VSPACE；非法 fit_mode 抛 `std::runtime_error`。
  旧 Python API 兼容。

### 1.4 依赖方向（P1.5 / INV-09）

- `src/app/ResultBuilder.cu`、`src/fit/PhspGramBuild.cu` 不再 include `include/app/Analysis.h`。
- 迁出的 helper：
  - `include/app/AppSupport.h`：`jpLabel`、`readWeightsFromFile`、`convertToLorentzVectors`、
    `mergeMaps`、`sanitizeROOTName`
  - `include/fit/PhspStreaming.h`：`castPhspBatchToDoubleKernel`、`scalePhspAmpsDoubleKernel`、
    `scalePhspAmpsDouble`、`scalePhspSByWeightKernel`、`axpyZComplexKernel`、`axpyZComplex`
- `Analysis.h` 只 include 上述头，保留对既有调用者的可见性；行为不变。

## 2. 验证命令（CPU 构建）

```bash
# 仅 CPU 后端增量构建（不要与其它 agent 并行）
CTPWA_BACKEND=cpu MAX_JOBS=4 python3 setup.py build_ext --inplace

# host + CPU 快速测试
bash scripts/run_tests.sh --no-build -k "..."   # 或逐文件 pytest
PYTHONPATH=. CTPWA_QUIET=1 python3 -m pytest tests/test_parameter_plan.py ...

# CPU 后端 C++ 单测
bash tests/cpu_backend/build_and_run.sh
```

> 当前机器无可用 GPU（`torch.cuda.is_available() == False`）；CUDA 路径/多卡用例未在本机验证，
> 报告中必须显式说明未覆盖项。

## 3. 有意行为差异（相对于 b901672 基线）

1. **无效配置 fail-fast**：`analysis(invalid_config)` 旧版打印 warning 并返回 `isValid()==false`
   对象；M1 改为构造期抛 `std::runtime_error`（附带 `DecayInfo.errors()`）。`DecayInfo` 本身仍可构造
   并返回 `isValid()==false` + `errors()`。
2. **外部文件 fail-fast**：显式声明的 `Resonances`/`Constraints.chains`/`chains_exact` 外部文件
   缺失或非法，旧版打印 warning 后继续；M1 记录错误并使模型无效/`analysis` 失败。
3. **DecayInfo theta 名修正**：`DecayInfo.resonanceParamNames()`（以及 `Profile`/`ParameterPlan`）
   现在与真实 `AmpCalc` slots 一致；Custom 不再无条件全自由、fix_var/free_var/var_equal/trans
   正确反映到槽列表。旧错误列表不再作为 golden。
4. **非法 fit_mode**：旧版任意 int 均被接受；M1 仅接受 0/1，其它抛异常。

## 4. 实施中冻结的口径与迁移项

- **Profile 口径（最终）**：
  - `nChains` = 展开链数；`nWaves == nBlocks` = 共振组合/block 数；
  - `nAmplitudes` = `amplitudeNames().size()`（可拟合振幅列数，wave × SL）；
  - `nPartialWaves == nSlGroups` = `nSLvectors.size()` = `ana.getSLVectors()` 长度；
  - `nSlTotal` = `Σ slcombs_per_jp`（chain×JP 级、未乘 nSigma，与 `nSigmaTotal` 配对）；
  - `slcombsPerJp` / `nsigmaPerJp` 按 chain×JP 收集。
- **VSPACE 参数名**：`deriveVSpaceCouplingMap` 对齐旧 `analysis::getParamNames(mode=1)`
  的 owner 语义（优先 `|amp_chain_ratio-1| < 1e-10` 的振幅名；缺失索引回退到全振幅
  last-write），因此 `plan(VSPACE).paramNames == ana.getParamNames()`。VSPACE 的
  `coupling.chainNames` 在 needs_split 分支沿用旧行为保持为空（`paramNames` 是权威名）。
- **CouplingMap 合同澄清（M1 ADR-1）**：Phase 0 实测确认现有 FREEPARAMS 的 `chain×step`
  耦合映射是乘法因子形式 `v[a] = ratio[a] * p[chain[a]] * Π p_step[k]`，不是复线性；
  `VSPACE`（以及 `n_step_free==0` 的配置）才是复线性。为不改变既有 FREEPARAMS 物理/参数
  语义，`CouplingMap` 保留现有 `CouplingMatrixResult` 字段并显式暴露
  `amp_chain/amp_chain_ratio/amp_step_params`，新增 `isComplexLinear()` 与 `kind()`
  （`complex_linear` / `multiplicative_chain_x_step`），Python 同步暴露
  `CouplingMap.isComplexLinear/kind`。这修正了计划中“第一版只支持复线性”的表述与现有
  运行时之间的张力：当前只支持这两类显式结构，不提供通用非线性 DSL；其它非线性映射
  （如特殊振幅基）仍须另立 ADR。Phase 0 golden 的 basis/probe 像与 `kind` 可作为逐值对照。
- **nSigma 暴露**：计划 Profile 已暴露 `nsigmaPerJp`/`nSigmaTotal`（按 chain×JP，全模型
  包括无自由 theta 的 block）；`getFreeBlockInfo()` 只列有自由 theta 的 block 的 API 限制
  仍保留（Phase 2A 的 `AmpProgram/Profile` 统一消费）。
- **已知既有行为（非 M1 引入）**：`with_trans` 首次 forward 后 `getFreeBlockInfo()` 会多出
  一个 `slot_names=[]` 的 block。根因在 `AmpCalc::reComputeAmps` 的 `conjugate_broadcast_`
  传播把 owner 的 `nFree` 复制给 trans 折叠的伙伴 block（`src/amplitude/AmpGen.cu`），
  属于既有运行期注册语义；M1 未改其行为（改它会影响 vθ/Hessian 的广播归属）。Phase 2A
  拆 `AmpProgram`/runtime 时再把“逻辑 block 元数据”与“运行期广播”分离；golden 在构造后
  捕获，不受影响。
- **数据文件 fail-fast（运行期）**：`ConfigParser` 仍只解析路径，不检查 `.dat`/`.root`
  是否存在（`DecayInfo` 可脱离数据构造/打印）；`analysis::initialize` 在读取前检查
  `Data.order` 非空、`Data.data`/`Data.phsp` 已声明且文件可打开（`bkg` 若声明也检查），
  缺失抛 `std::runtime_error`。**空文件仍允许**（`test_empty_phsp_*` / `test_empty_truth_*`
  依赖），0 事例行为不变。
- **PhaseSpaceGenerator**：构造时检查 `ConfigParser::isValid()`，解析/显式外部文件错误
  显式抛错；最小配置（Particles + Data.order，无 DecayChains）仍可用。
- **迁移项**：`example/config.yml` 历史缺失 `K1_1410` 共振态定义（旧版静默丢弃 R_Keta
  整条链），M1 严格校验后由 lead 取消该 BW 块注释；`tests/test_structure.py::
  test_config_load_nonexistent_fails` 更新为期望 `analysis` 抛 `RuntimeError` +
  `DecayInfo` invalid/errors。
- **已知未纳入 M1**：`example/config.yml` chain2 的 pip/pim 不在 Data.order（旧行为保留）；
  `writeInterfResult` 保持 deprecated（F4 另开 PR）；`Objective`/ToyMC 独立入口/ExecutionPlan
  在后续 Phase。

## 5. Phase 2A 交接（下一阶段直接可做的接口/工作）

1. **AmpProgram / RuntimeBuilder**：把 `calculateAmplitudes` 中的“物理 block 注册”
   与“对批四动量求 SL 振幅”拆开。`DecayInfo::ParameterPlan::blocks` 已经给出 block 顺序、
   每块共振态/ free 参数/ site / nSL / trans skip/conjugate 元数据，可直接驱动
   `AmpProgram` 构建；`AmpProgram` 只存不可变 host block/slot/模板。
2. **AmplitudeRuntime / AmpEvaluator**：
   - `RuntimeSpec` 最小字段（backend/device/precision/batch size）；
   - `BatchExecutionPlan`（batch offsets、A/intensity 输出尺寸、workspace）；
   - `AmpEvaluator` 为 move-only owning facade（PImpl/unique_ptr 独占一个 runtime）；
   - 删除 `calculateAmplitudes` 中 `AmpCasDecay/Amp2BD` 的二次物理展开（Phase 1 的显式
     兼容适配器），改由 `AmpProgram` 提供模型模板。
3. **analysis 接线**：`analysis` 持有自己的 runtime；`initialize` 中临时 slot 校验后，
   后续可把运行时 `AmpCalc` 的 slot 元数据迁移为 ParameterPlan 的实际消费者；保留
   `EventData`/`AnalysisState`/`FitSnapshot` 分层（Phase 2B）。
4. **门禁**：保持 `tests/test_parameter_plan.py` 与 `tests/test_config_validation.py` 通过；
   Phase 2A 完成后删除 `calculateAmplitudes` 兼容适配器并复跑全量 CPU 测试与 CUDA 分组测试。

## 6. M1 验证记录（本机 CPU，无可用 GPU）

```bash
# 增量 CPU 构建
CTPWA_BACKEND=cpu MAX_JOBS=4 python3 setup.py build_ext --inplace

# CPU 后端 C++ 单测
bash tests/cpu_backend/build_and_run.sh

# 全量 CPU pytest（逐文件并行）
JOBS=4 bash scripts/run_tests_parallel.sh
```

结果：
- CPU 构建成功；CUDA 构建与 GPU 路径本机未验证（`torch.cuda.is_available()==False`），
  必须由有卡环境补跑后按 §7.2 记录。
- 全量 CPU pytest：`passed=490 failed=0 skipped=62 errors=0`（含新增
  `test_config_validation.py` 89、`test_parameter_plan.py` 95、
  `test_architecture_boundaries.py` 10、`test_model_host_only.py` 6）。
  加入 Phase 0 基线测试后的全量结果：`passed=585 failed=0 skipped=63 errors=0`
  （另含 `test_static_model_baseline.py` 86+1 opt-in、`test_state_interleaving.py`
  3+1 strict xfail(B4)、`test_sampling_math.py` 6；`CTPWA_BASELINE_SLOW=1` 下
  `test_static_model_baseline.py` 87 passed；`test_parameter_plan.py` 约 100s，
  建议单独/低并发运行）。
- 新增 Phase 0 基线测试/golden 见 `doc/architecture-m1-baseline.md` 与
  `tests/baselines/static_model_baseline.json`。
