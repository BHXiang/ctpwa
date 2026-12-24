# M1 实施合同与变更记录（ARCHITECTURE_REFACTOR_PLAN.md）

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

> 分支：`refactor/model-runtime-m1`（从 `b901672` 创建，代码基线同 `627bb24`）
> 范围：M1 = Phase 0 / G0 + Phase 1 / G1
> 状态：**M1 代码/CPU 资产与后续 G2A/G2B 已实施**（M1 提交 `83a4caf`/`32803dd`/`a2cbc88`，
> M2 提交 `090e63a`/`21a5da8`/`60d3296`，M2 hotfix 代码/测试提交 `42a9921`，文档/门禁脚本
> 提交紧随其后）；M1 复核确认的底座修复（纯 host 模型层、`setFitMode`/预检/K1_1410、
> clean-parent A/B 与证据归档）已并入本轮。**G1 阻断项已关闭、验收条件已具备**（纯 host +
> clean-parent/ROOT/print A/B + CPU 全量 781/63/1 + C++ host 门禁 + 单卡 GPU 门禁 756/10/1
> 全过；以上为 M1 底座修复/hotfix 前历史，以 §7.5 最终记录为准）；**G0 仍缺大样本性能基线
> （真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20，job 1216779/1231296；见顶部注），
> G0/G1 尚未正式签收**（正式签收由维护者确认）。复核与收口记录见 §7。
> M2 最新评审 hotfix（2026-12-18，提交 `42a9921`）与 G2A/G2B 当前状态见
> [doc/architecture-m2-notes.md](architecture-m2-notes.md) §4/§3.6：**G2A/G2B 阻断项已修、
> 最终门禁通过**（CPU 全量 794/63/1、纯 host 11975 checks、单卡 GPU 775/10/1、post-hotfix
> M1 A/B PASS）；**正式签收由维护者确认；Phase 2C 未完成**。
> 本文记录接口合同、兼容性决定、验证命令和后续 Phase 2A 交接。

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
- 空 JP 块/空中间态（2026-12-24 调整，替代 M1 初版 fail-fast）：显式空 JP 块只忽略该块，
  同链其它非空 JP 保留；被 chain 实际使用的中间态剪完为空时跳过整条 chain（warning，不进
  `errors()`）；未被使用的空中间态只剪条目。非空 JP 块的真实错误（未知共振、J/P 不匹配、
  类型/粒子连续性等）仍硬报错，被跳过链内的无关硬错误也会被 `validateModel()` 检查；若
  所有 chain 被跳过，模型仍 invalid（`analysis` 抛 `RuntimeError`）。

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

> **历史环境（M1 实施/捕获时）**：本机无可用 GPU（`torch.cuda.is_available() == False`）；
> 当时 CUDA 路径/多卡用例未在本机验证，报告必须显式说明未覆盖项。
>
> **后续状态（M2 轮补测）**：M2 实施期间在单张 NVIDIA RTX 5060（sm_120，CUDA 13.2，8 GB）
> 上补了 CUDA 构建与 GPU 门禁（M2 合并时 717 passed / 10 skipped / 1 xfailed；M2 hotfix 后
> 最终 775 passed / 10 skipped / 1 xfailed）及小样本 GPU benchmark（已归档
> `tests/baselines/benchmark_baseline_gpu_sm120.json`：最新由 M2 hotfix 构建重跑覆盖为
> captured `2026-12-18T13:49:45Z`，cuda build `50b00aa-dirty / 12:42:25Z`；M2 合并时旧值
> captured `2026-12-17T17:23:08Z` / `60d3296-dirty` 仅作历史；`simple`/`with_trans`/`eff2`/
> `ident4`，单卡 RTX 5060；**非大样本/多卡 Gate**）。大样本 GPU Gate 仍未验证；**真实多卡/集群
> 已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；见顶部注）**；详见
> §7、`doc/architecture-m2-notes.md` §3/§4 与 `doc/architecture-m1-ab.md`。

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

## 4. 实施时冻结的口径与迁移项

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

## 6. M1 历史验证记录（实施时本机 CPU，无可用 GPU）

> 本节是 M1 首次实施/Phase 0 捕获时的历史记录，保留时间线；后续 CUDA/GPU 结果与最终
> 门禁数字见 §7 与 `doc/architecture-m2-notes.md` §3。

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
  必须由有卡环境补跑（后续 M2 轮已补单卡 CUDA，见 §7.3）。
- 全量 CPU pytest：`passed=490 failed=0 skipped=62 errors=0`（含新增
  `test_config_validation.py` 89、`test_parameter_plan.py` 95、
  `test_architecture_boundaries.py` 10、`test_model_host_only.py` 6）。
  加入 Phase 0 基线测试后的全量结果：`passed=585 failed=0 skipped=63 errors=0`
  （另含 `test_static_model_baseline.py` 86+1 opt-in、`test_state_interleaving.py`
  3+1 strict xfail(B4，后续 G2B 已修复并移除 xfail)、`test_sampling_math.py` 6；`CTPWA_BASELINE_SLOW=1` 下
  `test_static_model_baseline.py` 87 passed；`test_parameter_plan.py` 约 100s，
  建议单独/低并发运行）。
- 新增 Phase 0 基线测试/golden 见 `doc/architecture-m1-baseline.md` 与
  `tests/baselines/static_model_baseline.json`。

---

## 7. M1 复核与收口记录（2026-12-17 夜间 ~ 12-18）

> 触发：session-69ecb 核验指出 M1 证据链缺口（golden 后置、缺 clean-parent A/B 与默认
> 打印/ROOT A/B、缺 GPU benchmark 归档、文档状态/B4/xfail/CUDA 表述过时）与纯 host 阻断。
> 本轮在不改物理/API 语义（除已记录的有意行为变化）的前提下补齐。

### 7.1 复核确认问题与本轮修复

1. **纯 host 模型层（task-17 / host-model）**：把 `CouplingMatrix` 相关 host 结构从
   `include/parameters/Parameters.cuh` 拆到 `include/config/CouplingMatrix.h`（实现
   `src/config/CouplingMatrix.cu`）；`include/model/Resonance.cuh` 去掉未使用的设备 include；
   `slCombinations` 下沉到 host-only `include/config/DecayDesc.h` / `src/config/DecayDesc.cu`；
   `src/config/Info.cu` 移除对 `AmpGen/AmpCasDecay` 的依赖；新增
   `include/config/ModelHost.h` / `src/config/ModelHost.cu` 作为 host-only Amp2BD/SL/全同组/
   nSigma 单份实现。**M2 hotfix（INV-01，2026-12-18）起**：生产路径仅 `Info.cu` 构造期调用
   `ModelHost`，`AmpProgram` 改为直接消费 `ChainInfo` 已展开数据（`nodes_per_jp`/
   `sl_combinations_per_jp`/`resonance_combos_per_jp`/`identical_groups`），旧表述“DecayInfo 与
   AmpProgram 共用同一份推导（各算一遍）”不再成立；详见
   [doc/architecture-m2-notes.md](architecture-m2-notes.md) §4。新增纯 host C++ 测试
   `tests/cpu_backend/test_model_host_only.cpp`（不链接 torch/CUDA/Backend）与 Python 侧
   静态/行为测试 `tests/test_pure_host_model.py`。
   → G1 的“`DecayInfo`/`ParameterPlan` 纯 host 可编译/可构造”阻断关闭（最终重建后纯 host
   `build_and_run.sh --pure-host-only` 5940 checks / 0 failures；`tests/test_pure_host_model.py`
   纳入 CPU 全量 781 passed；见 §7.5）。
2. **小修（task-18 / small-fixes）**：
   - `analysis::setFitMode` 一致化：fit_mode 构造期由 `ParameterPlan` 固定；同模式为 no-op，
     不同模式或非法值显式抛 `std::runtime_error`（Python `RuntimeError`），`getFitMode()`
     返回冻结值。**这是有意的 API 行为变化**（此前仅打印 warning、仍把 `getFitMode()`
     改成不可生效的模式）；改动见 `include/app/Analysis.h:179,197`、`src/app/main.cu:705`、
     `tests/test_fit_mode.py`、`example/README.md:486`。迁移规则见
     `doc/architecture-m1-baseline.md` §9 与 `CHANGELOG.md`。
   - `FitAllocationAdapter` 显存预检改用 `ParameterPlan`（新增 `planCasKeep`
     `include/app/FitAllocationAdapter.h:192`，由 `Initialize.cu:262` 传
     `runtime_->program().parameterPlan()`）：从 plan 的 blocks/free_params/theta slots/
     var_equal ghosts/conjugate broadcasts 判定每 chain×JP keep 并校验映射（不一致抛错）。
     无 `fix_var` 配置结果与旧一致；`fix_var` 全固定后静态 SL 保留量按 plan 减少（旧
     config-free 规则会多算）。`MemoryLayout` 尺寸公式不变，仍标 `PHASE 2B TEMPORARY`；
     纯 host 单测 `tests/cpu_backend/test_precheck_plan.cpp`（已接入
     `tests/cpu_backend/build_and_run.sh`）与 `tests/test_m2_precheck_plan.py`。
   - `example/config.yml` 的 `K1_1410` 物理确认（注释见 `example/config.yml:129`，README
     `example/README.md:459`，回归 `tests/test_parameter_plan.py:758`）：`J^P=1^-`、
     `[1.414, 0.232]` 对应 K*(1410)-like 态（非 `1^+` 的 K1(1400)）；`R_Keta→K+eta` 两赝标量
     末态要求 `P=(-1)^L`、`J=L` → `L=1, P=-1`，故 `R_Keta` 必为 `1^-`；`J/ψ(1^-)→K(0^-)+R_Keta(1^-)`
     （L=1,S=1）与 `R_Keta(1^-)→K+η`（L=1,S=0）两顶点均可达。`K1_1410`/tex “K_1(1410)”
     为历史命名，保持 name/参数/输出名兼容；旧版 BW 定义被注释导致 `R_Keta` 链被静默丢弃，
     M1 严格校验后有意恢复（A/B 中列为预期差异）。
   - `ParameterPlan.cuh` 顶部“第一版复线性映射”过时注释修正为与 `isComplexLinear()/kind()`
     一致的描述。
3. **A/B 证据与文档**：见 §7.2 与 `doc/architecture-m1-ab.md`。

### 7.2 clean-parent A/B 与数值证据

- parent 在独立 worktree `build/ab_parent`（detached `b901672`）以
  `CTPWA_BACKEND=cpu MAX_JOBS=4 python3 setup.py build_ext --inplace` 构建，得到 clean
  `git_revision=b901672` 的 `_cpu.so`（不污染主工作树）。
- 7 配置数值 fingerprint（`simple/with_trans/flatte/gs/interp/ident2/ident3`）：
  **parent ↔ HEAD 全部一致**（final：CPU NLL max|Δ|=0、grad ≤2.09e-11、hess ≤2.27e-13，
  坏点数 0）；parent 与 HEAD 各自对历史 `fingerprint-baseline-v0.3.27.json` 也全部一致
  （parent：NLL ≤1.14e-13 / grad ≤2.64e-11 / hess ≤2.55e-11；HEAD：NLL ≤1.14e-13 /
  grad ≤3.27e-11 / hess ≤2.55e-11）。此前 v0.3.27 基线也覆盖了 7 配置，clean-parent 进一步
  回应了评审“仅 simple”的覆盖质疑。
- 17 配置静态摘要/默认打印 A/B：公共字段除**预期差异**外完全一致——B2 theta 修正
  （`with_trans`/`no_trans` 6→4、`constraints_fix` 4→3、`constraints_equal` 4→3 的
  `resonanceParamNames` 与对应打印 theta 行）、`print(3)` 末尾新增 `Theta params (N):` 段、
  `example` 的 K1_1410 恢复（parent：R_Keta 链 waves=0 / amps=3 / theta=7 + 构造期
  `未匹配到任何链` 警告；HEAD：waves=1 / amps=5 / theta=9）；**无非预期字段/打印回归**。
- 4 配置（`simple`/`with_trans`/`constraints_equal`/`custom`）`writeResult` ROOT A/B
  （`is_saved_weight=0/1`，固定 seed 参数）：对象名/类名/树分支与类型/`interference_rec`
  矩阵/`legends`/`integrals`/逐事件 `saved_weight` 树**数值逐位相同**（max|Δ|=0，
  branch sha256 全等；文件大小仅差元数据几字节）。B2 是元数据修正，未改变参数向量与物理输出。
- 可复现产物：`scripts/ab_m1_capture.py`、`scripts/ab_m1_parent_vs_head.py`、
  `tests/baselines/ab_m1/`；完整报告 `doc/architecture-m1-ab.md`。**final 捕获已完成**：
  parent `b901672 / 16:08:11Z` vs HEAD `60d3296-dirty / 16:34:18Z`（`git describe
  v0.3.30-22-g60d3296-dirty`；构建日志 `build/m1_foundation_cpu_build.log`）；结果同样为
  fingerprint 7/7、静态 17 配置仅预期差异、ROOT 4 配置逐位相同、unexpected=0。prefinal
  捕获（`090e63a-dirty`）保留在 `build/ab_m1_artifacts/prefinal*/` 不提交。

### 7.3 CUDA / GPU 证据现状

- **历史 M1 捕获时**无可用 GPU（`torch.cuda.is_available()==False`），CUDA 路径/GPU 计时/
  多卡当时均未验证（后续 2×A100-40GB 已验，2026-12-20，见顶部注）；M1 baseline 文档 §7 保留
  该历史边界。
- **后续 M2 轮已补单卡 CUDA**：NVIDIA RTX 5060 8 GB（sm_120，CUDA 13.2，torch 2.12.0+cu132，
  ROOT 6.40.02）。M2 合并时 GPU 门禁合计 **717 passed / 10 skipped / 1 xfailed**（旧 6 批
  264/9/1 + M1 计划 200 + runtime/M1 基线 213/1 + G2B 40；slow 7 配置 GPU 1 passed）；详见
  `doc/architecture-m2-notes.md` §3（历史记录，保留）。
- **最终重建后 GPU 门禁（M1 底座修复，2026-12-18 收口；hotfix 前历史）**：去重后
  **756 passed, 10 skipped, 1 xfailed**（不含 slow 基线 755/10/1；分解见 §7.5）。CUDA
  `_cuda.so` build_time `2026-12-17T16:54:56Z`（`git_revision=60d3296-dirty`，先构建后提交、
  源码树=最终提交树）。**M2 hotfix 后最终 GPU 门禁为 775 passed / 10 skipped / 1 xfailed**
  （build `50b00aa-dirty / 2026-12-18T12:42:25Z`；旧 6 批 269/9/1 + M1 模型/计划 234 + M2
  运行期 126 + M2 状态/写结果 45 + device_leak 8 + M1 基线 92/1 + slow 1；b4 在 8GB 卡上
  拆为 b4a 38+b4b 5，见 m2-notes §3.6/§4.3）。
- **GPU benchmark**：**已归档并由 M2 hotfix 构建重跑覆盖**
  `tests/baselines/benchmark_baseline_gpu_sm120.json`（19,410 B；最新 captured
  `2026-12-18T13:49:45Z`；`backend=cuda`；build_info `git_revision=50b00aa-dirty,
  build_time=2026-12-18T12:42:25Z, has_cuda=true`；单卡 NVIDIA RTX 5060 8 GB / sm_120；
  默认 4 配置 `simple`/`with_trans`/`eff2`/`ident4`；`repeats_nll/grad/hessian=5/5/3`；
  耗时 19.32/38.79/27.61/21.33 s；NLL 中位数 1.188/1.257/1.253/2.046 ms，init
  11.8–31.8 s 含首次 JIT/module 加载；`multi_gpu_boundary={gpu_path_tested:true,
  multi_gpu_tested:false}`，note 已按 backend 区分）。**M1 时首次归档值** captured
  `2026-12-17T17:23:08Z` / `60d3296-dirty`（19,388 B；NLL 中位数 1.259/2.421/1.389/2.086 ms）
  仅作历史。它是**小样本单卡 benchmark**，**不是大样本/多卡 Gate**：未做 profiler 核实的
  完整 launch 配置、未做大统计量/多卡性能基线；多卡只能在真实多卡机器补跑；同口径 GPU vs
  CPU benchmark NLL 相对差 ≤6.8e-9（hybrid float2 vs double；NLL 值与旧 benchmark 一致），
  明细见 `doc/architecture-m1-baseline.md` §6。M2 轮过程版本
  `build/benchmark_baseline_gpu.json`（`32803dd-dirty`, simple/eff2）仅作历史记录。GPU 7
  配置 fingerprint 对 v0.3.27 基线一致（NLL ≤4.5e-13、grad ≤2.7e-12、hess ≤2.5e-10，
  坏点数 0；lead 轮记录）。
- **仍未验证**：原生 float `.so` 构建/测试、大样本性能与显存账本（Phase 2C）、真机 JIT
  泄漏（既有问题）；**真实多 GPU 已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
  见顶部注）**。

### 7.4 xfail / skip 与 B4 现状

- **B4 已修复**：M2 Phase 2B 统一 θ/A/Gram 状态协议后，`getHessian(p2)` 后 A/Gram/记录 θ/FF
  全部落在 θ2；原 strict xfail `test_hessian_leaves_state_consistent_xfail_B4` 已删除并转正为
  普通通过用例（`tests/test_state_interleaving.py`，G2B 35+1 passed）。
- **当前唯一 xfail**：`tests/test_numerical.py::test_nll_finite_with_deep_trans`
  （既有 `with_deep_trans` NLL 恒 1e30 问题，非 M1 引入，不在 M1/M2 范围）。
- **skip**：CUDA-only/双卡/原生 float 构建用例与 slow opt-in
  （`test_analysis_golden_slow_configs_opt_in`，需 `CTPWA_BASELINE_SLOW=1` 才运行）。
  M2 全量 CPU 为 `743 passed, 63 skipped, 1 xfailed`（M2 历史记录）；最终重建后 CPU 全量为
  `781 passed, 63 skipped, 0 failed, 0 errors` + 1 xfailed（既有 `with_deep_trans`，不计入
  passed；见 §7.5）。无已知失败被 skip/xfail 掩盖。M1 阶段“唯一 xfail B4 / 唯一 skip slow”
  的表述已过时，`doc/architecture-m1-baseline.md` §8.1 已按历史时间线改写。

### 7.5 最终门禁与 G0 / G1 签收状态（2026-12-18 收口）

**最终构建**（host-model/small-fixes 生产代码定稿后；先构建后提交，源码树=最终提交树；
代码/测试提交 `364aaaf`，A/B 与文档见后续证据提交）：
- CPU：`_cpu.so` build_time `2026-12-17T16:34:18Z`（本地 00:35:42；5,564,152 B），
  `git_revision=60d3296-dirty`；构建日志 `build/m1_foundation_cpu_build.log`。
- CUDA：`_cuda.so` build_time `2026-12-17T16:54:56Z`（本地 01:05），
  `git_revision=60d3296-dirty`；构建方式为**常规 bash** `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6`
  （`gpu_run` 后台构建会被 ~5 min 信号终止，故改用常规 bash）；日志
  `build/m1_foundation_cuda_build4.log`。

**CPU 门禁（最终）**：
- 全量并行 `JOBS=5 bash scripts/run_tests_parallel.sh` → **781 passed, 63 skipped,
  0 failed, 0 errors**；另有既有 `tests/test_numerical.py::test_nll_finite_with_deep_trans`
  1 xfailed（不计入 passed；单独运行 CPU `test_numerical` 为 37 passed / 1 xfailed）。
- CPU slow 7 配置：`CTPWA_BASELINE_SLOW=1 pytest test_static_model_baseline.py -k slow`
  → **1 passed**（1:47）。
- C++ host：`tests/cpu_backend/build_and_run.sh --pure-host-only` → **5940 checks, 0 failures**；
  `bash scripts/run_state_tests.sh` → **539 checks**；`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）。
- golden：`python scripts/capture_static_model_baseline.py --check` → **CHECK OK: 34 configs
  match**。

**GPU 门禁（最终，单卡 NVIDIA RTX 5060 8 GB / sm_120）**：
去重后 **756 passed, 10 skipped, 1 xfailed**（不含 slow 基线则 755/10/1；M2 合并时历史记录
717/10/1 保留在 m2-notes §3）：
- 旧 6 批：**269 passed, 9 skipped, 1 xfailed**（b1 48+1xfail；b2 12+2skip；b3 45+3skip；
  b4 43；b5 22；b6 99+4skip；b6 含新增 `test_fit_mode` 8）；
- M1 模型/计划批：**233 passed** = parameter_plan 96 + arch 10 + model_host 6 + pure_host 27
  + precheck 5 + config_validation 89（G1a 56 中 fit_mode 8 已计入旧 b6，去重不重复计）；
- M1 基线批：**92 passed, 1 skipped**（sampling 6 + static 86/1）；
- M2 运行期批：**121 passed**；M2 状态/G2B 批：**40 passed**；
- GPU slow 7 配置：**1 passed**（5:16）。
- 计算：269+233+92+121+40=755；+slow 1=756；skip 9+1=10；xfail 1。

**A/B（final）**：clean-parent `b901672` vs HEAD final：fingerprint 7/7、17 配置静态/打印仅
预期差异、ROOT 4 配置逐位相同、unexpected=0（§7.2；`tests/baselines/ab_m1/`）。
**GPU benchmark**：已归档并由 M2 hotfix 构建重跑覆盖 `tests/baselines/benchmark_baseline_gpu_sm120.json`
（最新 captured `2026-12-18T13:49:45Z`；M1 首次 archived captured `2026-12-17T17:23:08Z` 仅作
历史；§7.3）。

**签收状态**：
- **G1**：纯 host 阻断已关闭（`Info`/`ParameterPlan` 去 torch/CUDA、纯 host 单测）；clean-parent
  静态/打印/ROOT A/B、CPU 全量 781/63/1、C++ host 门禁、golden 34 配置 `--check` 均通过
  → **G1 阻断项已关闭、验收条件已具备**（正式签收由维护者确认）。
- **G0**：仍缺**大样本性能基线**（当前仅单卡小样本 GPU benchmark）；**真实多卡 GPU 门禁已由
  2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results
  PASS，见顶部注）**；**G0/G1 尚未正式签收**，正式签收由维护者确认。
- **其他未验证**：原生 float `.so` 构建/测试、真机 JIT 泄漏（既有）、`test_memory_monitor`
  （~40 GB 显存）；**真实多卡 Gram/Hessian/归约已由 2×A100-40GB 验证（2026-12-20，见顶部注）**。
- **M2 最新评审 hotfix（2026-12-18，晚于本节 M1 记录；代码/测试提交 `42a9921`）**：
  G2A INV-01/INV-05、G2B 写结果异常路径 RAII/FitSnapshot 内层作用域/FitResult 统一/EventData
  生命周期令牌/API 定位已修；**G2A/G2B 阻断项已修、最终门禁通过**：CPU 全量 794 passed/
  63 skipped/0 failed/0 errors + 1 xfailed、纯 host 11975 checks/0 failures、state 611 checks、
  `build_and_run.sh` 全量 rc=0、golden 34 configs match、单卡 GPU 775 passed/10 skipped/
  1 xfailed；**post-hotfix M1 回归 PASS**（`build/m2_post_hotfix_ab/out`：fingerprint 7/7、
  静态 expected=57/unexpected=0、ROOT 4/4 逐位一致；历史 `tests/baselines/ab_m1/` 归档不变）。
  **正式签收由维护者确认；Phase 2C 未完成**（见
  [doc/architecture-m2-notes.md](architecture-m2-notes.md) §3.6/§4）；M1 历史 A/B 证据不受影响。
