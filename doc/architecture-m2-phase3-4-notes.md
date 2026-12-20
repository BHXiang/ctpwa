# Phase 3/4 实施记录：独立 ToyMC / PhaseSpaceSource（G3）与 Objective / LikelihoodTerm（G4）

> **旧测试路径/层名注记（2026-12-20）**：本文为历史归档；文中 `tests/test_*.py` 均为重构前旧根目录路径，
> 旧 L0/L1/L2（结构/数值/端到端）测试分层也已退役。现行 pytest 按三层目录组织在 `tests/debug/`、
> `tests/functional/`、`tests/scenarios/`（静态/架构合同在 `tests/contracts/`，硬件专项在 `tests/hardware/`），
> 设计见 `doc/pytest-development-guide.md`，旧→新逐项映射见 `tests/migration_map.yaml`，实施记录见
> `doc/pytest-migration-report.md`。历史数字、结论与签收边界不变。

> 分支：`refactor/model-runtime-m1`；Phase 3（G3）与 Phase 4（G4）初版代码/测试提交
> **`739340e`**（`feat(p34): implement Phase 3 standalone ToyMC/PhaseSpaceSource and Phase 4
> Objective/LikelihoodTerm`；30 files，+6669 / -213），初版文档提交 **`0dc4a4c`**；
> **复审修复（turn-17）** 代码/测试提交 **`458fa2c`**（`fix(p34): address turn-17 review
> findings (paramNames order, Objective keep_alive, RuntimeContext guard, ToyMC metadata
> validation)`；14 files，+760 / -81），文档提交紧随代码 `458fa2c`（2026-12-19 晚；本文件已在
> `0dc4a4c` 纳入跟踪）。
> 日期：2026-12-19
> 依据：`ARCHITECTURE_REFACTOR_PLAN.md` §1.3（决定 3/5/7/8/16）、§3.3.6、§3.3.8、§4、§5 Phase 3/
> Phase 4、§6 W7/W8、§7、§10 M3/M4；M2 交接：[doc/architecture-m2-notes.md](architecture-m2-notes.md)
> §5；Phase 2C 证据：[doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)。
>
> **当前状态（2026-12-19 晚；含 turn-17 复审修复；正式签收待维护者）**：
> - **初版已归档（`739340e` / 文档 `0dc4a4c`）**：P3.1–P3.6、P4.1–P4.5 实现；初版门禁见 §4
>   （CPU 全量 883/0/63/1、C++ host RC=0、GPU 13 批 858/10/1 等效、golden/fingerprint/A-B、
>   兼容 49/7、扩展 185/1/1 等）。以下 §1–§9 的“初版最终证据”保留为该基线。
> - **复审修复（turn-17，审查基线 `0dc4a4c`）已实现并完成最终门禁归档（提交 `458fa2c`）**：
>   ① `Objective.paramNames` 布局修正为 **`[全部 Re | 全部 Im | θ]`**（初版 `Re/Im` 交错是
>   bug；`AnalysisModelBackend::paramNames()` 已改为 `Re(raw[0..n-1]) + Im(raw[0..n-1]) +
>   raw[n..]`；新增多耦合顺序+坐标映射回归）；② Python Objective 生命周期：`analysis.getObjective`
>   绑 `keep_alive<0,1>`、`ctpwa._internal.Objective(ana,...)`（原 `ctpwa.Objective`；公共 API
>   精简后仅 `_internal`，§11）构造 `keep_alive<1,2>`，Python 侧 Objective
>   持住 analysis（C++ `AnalysisModelBackend` 仍非 owning）；③ Phase 2C 建议修复：
>   `RuntimeContext` 构造中途异常 guard（`release_amp_calc_if_context_ok` +
>   `RuntimeContextConstructionGuard`；仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`）；
>   ④ Phase 3 非阻断加固：共享 `validatePhaseSpaceSourceMetadata`/
>   `validatePhaseSpaceReferenceFrame`/`kMotherRestFrameName`，仅支持 `mother_rest`；
>   `RejectionSamplerCtx` 每批校验 expected order/frame；TGen `setSeed` 自比较测试修正
>   （`b4` vs `b`，实现行为不变）。新测试数：Phase 3 **20**、Phase 4 **27**（objective 16 +
>   fit_driver 11）、audit **6**、`test_runtime_boundaries` 33、总收集 **953**（+6）。最终门禁：
>   **CPU 全量 `rev_cpu_full_final2.log` → 889 passed / 0 failed / 63 skipped / 1 xfailed
>   （685.16 s / 11:25，`CPU_FULL_RC=0`）**；首轮并发 `rev_cpu_full_final.log` 2 F（Hessian FD
>   容差）已弃用，空闲单跑两例 2 passed/3.66 s；**C++ host RC=0**；**GPU 13 批等效 863 passed /
>   10 skipped / 1 xfailed**（新批 Phase 3 20 + Phase 4 27 = **47 passed/266.90 s**；计入 GPU 上
>   CPU-only audit 6 skipped 则 863/16/1）；**GPU golden 4 配置 CHECK OK**、**fingerprint 7/7
>   一致 0 坏点**（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤9.040e-10）、**CPU A/B PASS
>   （expected differences only，42.6 s）**；Phase 3 CPU 20/83.45 s、GPU 20/253.66 s；
>   Phase 4 CPU 27/10.58 s、GPU 27/41.82 s。详见 §10。
> - **公共 Python API 精简（2026-12-19 晚；用户要求；2026-12-20 `devicemanager`→`dev` 更名；提交 `f16697d`（43 files，+650/-406）+ `3df118b` + `43da714`（更名；8 files，+26/-24）；详见 §11）**：顶层公共
>   仅 4 个小写类 `ctpwa.decayinfo`/`dev`/`analysis`/`toymc` + `ctpwa.backend()`/
>   `ctpwa.build_info()`（`__all__` 精确 6 名；设备管理器 2026-12-20 起为 `dev`，此前短期为
>   `devicemanager`）；`Objective`/`LikelihoodTerm`/
>   `QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation`、`PhaseSpaceSource`/
>   `GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/`PhaseSpaceBatch`/`writeMC`、`RuntimeBuilder`/
>   `AmpEvaluator`/`AmplitudeRuntime` 等全部移入 `ctpwa._internal`（非公共 API；保留 `DecayInfo`/
>   `DeviceManager`/`devicemanager`/`ToyMC` 别名与 `BACKEND`/`FALLBACK_REASON`）；`toymc` 来源用
>   `source="genbod"|"genbod-weighted"|"tgen"`；公共目标经 `analysis.getObjective()` + 便捷
>   `addGaussianConstraint`/`addQuadraticPenalty`。**最终门禁已回填**：CPU `_cpu.so` 20:22
>   （`api_cpu_build3.log` RC=0）、CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；
>   27,709,232 B）；**最终 CPU 干净全量 `api_cpu_full_final.log` → 890 passed / 0 failed /
>   63 skipped / 1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**（`api_cpu_full2.log`
>   787.32 s 同结果旁证；`api_cpu_full1.log` 废弃）；**C++ host RC=0**；**GPU 13 批 864 passed /
>   10 skipped / 1 xfailed**（新批 48/307.40 s；+audit 6 skipped → 864/16/1）；**golden 4 配置
>   CHECK OK、fingerprint 7/7 一致 0 坏点、CPU A/B PASS（48.0 s；首跑 `api_ab.log` 失败由
>   `3df118b` 修复）**（上列为 `f16697d` 时代门禁）；**`43da714` 更名轮已回填**：CPU `_cpu.so`
>   00:36（`dev_cpu_build2.log` RC=0；**6,841,928 B**；`git_revision=43da714-dirty`、
>   `build_time=2026-12-19T16:36:25Z`）、CUDA `_cuda.so` 00:37（`dev_cuda_build1.log` RC=0；
>   **27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）、定向 `dev_test1.log` **103 passed/
>   9 skipped/110.86 s**（test_cpu_api 9 pass+1 skip、runtime_boundaries、phase3、phase4_objective、
>   structure、precision；收集 954）；**CPU 最终全量 `build/dev_cpu_full_final.log` → 890 passed /
>   0 failed / 63 skipped / 1 xfailed in 785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；**GPU 13 批
>   （CUDA 00:37，RTX 5060）唯一汇总 864 passed / 10 skipped / 1 xfailed**（新批
>   `dev_gpu_p34_batch.log` **48 passed/303.37 s**；+audit 6 skipped → 864/16/1；part1/2/3 见
>   §11.6）；**golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点（hess ≤3.347e-10）、CPU A/B
>   PASS 48.5 s**；**C++ host 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；文档提交紧随
>   `43da714`。
>   §1–§10 的既有证据/数字与签收边界不变（公共面以 §11 为准；更名见 §11.8）。
> - **残余（不夸大）**：**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
>   全量 pytest 888/65/1/0、multigpu parity/results PASS；见 §12）**；大样本 G0、原生 float
>   `.so`、CUDA alloc ledger、`test_memory_monitor`（40GB）、GPU benchmark、GPU A-B、统一
>   `job_validate_all.sh` 新资源/`run_tests_gpu.sh` 新接入的集群端到端复验仍未跑；Python 自定义
>   source/term 子类不支持；
>   nuisance/profile 拟合留 F1；`fit.py` 非目标接口仍用 analysis；TGen 全局 `gRandom` 单线程、
>   ≤18 末态；**Phase 3 参考系仅支持 `mother_rest`**（非 `mother_rest`/空 frame/order 不匹配/
>   nFinal/weightMax 非法显式拒绝）；C++ `AnalysisModelBackend` 非 owning（Python 由
>   `keep_alive` 持住 analysis）；`analysis.generateMC` 候选 seed 派生改为 source 连续推进
>   （不保证与旧实现逐事件逐位相同）；**公共 API 精简为破坏性变更**（旧顶层
>   `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`Objective`/`PhaseSpaceGenerator` 等已移除，迁移见 §11
>   与 CHANGELOG 顶部；`_internal` 非公共、不承诺兼容）。
> - **正式签收待维护者**；本文件不代签，不写成“G3/G4 已签收”或“Phase 3/4 全部完成”；G0/G1/
>   G2A/G2B/G2C 既有结论与签收边界不变。
> - **不夸大**：本文件只把已归档的测试/日志写作证据；未跑/未复核项集中列在 §4.4/§8，不写成
>   “GPU 全仓无遗漏”。Phase 3/4 不改物理模型、NLL、梯度、Hessian、ROOT 输出命名与参数向量布局
>   （§3.7/§5/§6），既有 G0/G1/G2A/G2B/G2C 结论与签收边界不变。

## 1. 交付摘要

### 1.1 目标与范围（已完成实现）

Phase 3（G3）把 ToyMC 从 `analysis` 与内建相空间生成器中解耦：

1. 新增显式批次相空间来源 `PhaseSpaceSource`/`PhaseSpaceBatch`（`momenta`/`base_weights`/
   `final_state_order`/`frame`/`trials`）与内建 `GenbodPhaseSpaceSource`（flat / weighted
   proposal 两种模式）；共享元数据校验 helper（`kMotherRestFrameName`/
   `validatePhaseSpaceReferenceFrame`/`validatePhaseSpaceSourceMetadata`）要求显式
   `final_state_order` 与参考系，**当前仅支持 `mother_rest`**（turn-17 加固）；
2. 新增 ROOT `TGenPhaseSpace` 适配器 `TGenPhaseSpaceSource`：保留 `Generate()` 返回的 proposal
   权重到 `base_weights`，接管/恢复全局 `gRandom`，≤18 末态；
3. 扩展 `RejectionSampler`：统一 `w_eff = base_weight × intensity` 语义（weighted 输出 `w_eff`；
   unweighted 接受概率 ∝ `w_eff/Imax`）、批次来源回调 `generate_next`、`base_weights`/`trials`
   追踪，同时保留 legacy `generate_flat` 路径逐位行为与 C++ 单测；
4. 新增独立 `ToyMC`（PImpl/move-only）：持有自己的 `AmpEvaluator`（独占 runtime），从
   `DecayInfo + ParameterPlan` 构建，不构造 `analysis`、不读 data/phsp/bkg、不建 Gram；提供
   `intensity`/`generate`/`write` 与只读元信息；构造与 `generate` 共用元数据校验（source 的
   `final_state_order`/`nFinal()`/`frame`/`weightMax` 必须与 evaluator 期望一致，frame 仅
   `mother_rest`），不一致/非法时显式抛错；
5. `analysis.generateMC` 保留旧签名/stats 键/事件语义，内部改走同一 `GenbodPhaseSpaceSource +
   RejectionSampler` 编排（`ctpwa::generateMC(ToyMCContext)`，intensity 回调），与独立 ToyMC
   在同一 plan/seed/batch/source 下事件一致；
6. 新增 `EventWriter`（`writeEventFile`）；`PhaseSpaceGenerator::write` 与 `ToyMC.write`/
   `writeMC` 统一委托，写出只依赖末态顺序与最终态信息，不依赖 analysis/模型/数据；
7. 新增 Python 绑定：**公共** `ctpwa.toymc`（PImpl/move-only；`source="genbod"|"genbod-weighted"|
   "tgen"` 字符串选内建来源）；`PhaseSpaceBatch`/`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/
   `TGenPhaseSpaceSource`/模块级 `writeMC` 与旧 `ToyMC` 名仅在 `ctpwa._internal`（非公共 API；
   2026-12-19 晚公共 API 精简，见 §11）。

Phase 4（G4）把拟合目标抽成统一 `Objective`/`LikelihoodTerm` 接口：

1. 新增纯 fit 层接口（`include/fit/Objective.h`/`src/fit/Objective.cu`）：`ObjectiveEvalContext`、
   `LikelihoodTerm`、`ModelObjectiveBackend`、`NLLTerm`、`QuadraticPenaltyTerm`、
   `GaussianConstraintTerm`、`ObjectiveEvaluation`、`Objective`；
2. 参数布局固定为 `[model params (2*nVector + nTheta) | nuisance params]`，`paramNames` 给出完整
   目标参数名（**`[全部 Re | 全部 Im | θ]`** + nuisance 名；即 `Re(raw[0..nVector-1])`、
   `Im(raw[0..nVector-1])`、`raw[nVector..]`；**不是**逐耦合交错；turn-17 修正），
   `QuadraticPenaltyTerm`/`GaussianConstraintTerm` 的 `indices` 为 Objective 全局下标；
3. `value` 保持可微 torch 图；`gradient`/`hessian` 给出目标参数导数；合成项解析可加；term 可
   `addTerm`/`removeTerm`/`clearTerms`；`include_nll=false` 时纯合成目标也可求值；无 term 显式报错；
4. 新增 `AnalysisModelBackend`（`include/app/AnalysisObjective.h`/`src/app/AnalysisObjective.cu`）：
   把 `analysis` 现有 `getNLL`/autograd/`getHessian` 适配为 `ModelObjectiveBackend`；不重建
   runtime/model、不缓存全局 Objective、不改 `Analysis.h`；自由函数 `analysis_get_objective`
   由 `main.cu` 绑定为 `analysis.getObjective`（**公共入口**）；模块级 `ctpwa.Objective(analysis, ...)`
   现为 `ctpwa._internal.Objective`（非公共；§11）；
   **生命周期（turn-17）**：C++ `AnalysisModelBackend` 仍只持非 owning `analysis*`（C++ 调用方
   保证存活）；Python 侧两入口均用 `pybind11::keep_alive`（`<0,1>` / `<1,2>`）让 Objective
   持住 analysis；
5. 新增 Python 绑定（`src/app/ObjectiveBindings.cu`）：`LikelihoodTerm`/`QuadraticPenaltyTerm`/
   `GaussianConstraintTerm`/`ObjectiveEvaluation`/`Objective`（`addTerm`/`addGaussianConstraint`/
   `removeTerm`/`clearTerms`/`value`/`gradient`/`hessian`/`valueAndGrad`/`evaluate` 等）；
   **2026-12-19 晚公共 API 精简后**：目标类仅在 `ctpwa._internal`，公共用法为
   `analysis.getObjective()` + 便捷 `addGaussianConstraint`/`addQuadraticPenalty`（§11）；
6. `example/fit.py` 的 `UnifiedPWAOptimizer` 增加 `objective=None` 参数：默认
   `analysis.getObjective()`，支持注入合成/自定义 Objective；目标求值/梯度/Hessian 全部经
   `self.objective`（`value`+autograd 或 `gradient`、`hessian`），旧对象（无 `getObjective`）退回
   `_LegacyAnalysisObjective` 适配器；带 nuisance 的 Objective 在构造期明确报错（留 F1）；
7. 保持 `analysis.getNLL`/`getHessian`/参数名/ROOT 输出不变；`∂A/∂θ` 仍归 `AmplitudeRuntime`
   内部 API，不进入 `Objective`/`AmpEvaluator` 公共窄接口。

### 1.2 新增/修改/删除文件（概览）

| 文件 | 变化 |
|---|---|
| `include/io/PhaseSpaceSource.h`（新） | `FinalStateOrder`、`ReferenceFrame`、`PhaseSpaceBatch`（含 `validate()`）、`PhaseSpaceSource`、`GenbodPhaseSpaceSource`；**turn-17**：`kMotherRestFrameName`、`formatFinalStateOrder`、`validatePhaseSpaceReferenceFrame`、`validatePhaseSpaceSourceMetadata`（仅 `mother_rest`） |
| `src/io/PhaseSpaceSource.cu`（新） | `GenbodPhaseSpaceSource`（flat/weighted proposal、stateful `mt19937_64`、flat 可行性保护） |
| `include/io/TGenPhaseSpaceSource.h`（新） | ROOT `TGenPhaseSpace` 适配器接口（`kMaxFinalStates=18`、gRandom 诊断字段） |
| `src/io/TGenPhaseSpaceSource.cu`（新） | `TGenPhaseSpaceSource`：`Generate()` 权重、`gRandom` RAII 交换/恢复、seed=0 映射、≤18/≥2 校验 |
| `include/io/EventWriter.h` / `src/io/EventWriter.cu`（新） | `writeEventFile`：DAT（17 位有效数字）/ROOT `mc` 树 + 可选 `weight/D`；从 `PhaseSpaceGenerator::write` 原样抽取 |
| `include/io/ToyMCBindings.h` / `src/io/ToyMCBindings.cu`（新） | Phase 3 Python 绑定入口 `bind_toymc(m)` |
| `include/io/PhaseSpace.cuh` / `src/io/PhaseSpace.cu` | 新增 `masses()`、`generateFlatWithRng`/`generateWeightedWithRng`（stateful RNG）；`generate`/`generateWeighted` 委托保持逐位行为；`write` 委托 `EventWriter`；仍是 `setup.py SOURCES_CORE` 独立翻译单元（旧文件头“由 main.cu include”注释已过时，本轮修正为独立 TU 说明） |
| `include/io/RejectionSampler.h` / `src/io/RejectionSampler.cu` | 新增 `generate_next`、`base_weights`/`n_source_trials`/`n_source_batches`；统一 `w_eff=base*I`；legacy `generate_flat` 逐位保留；accept/reject RNG 连续推进；**turn-17**：`RejectionSamplerCtx.expected_final_state_order`/`expected_frame`，每批 `validate()` 后校验期望 order/frame（未设 expected_frame 也拒绝非 `mother_rest`） |
| `include/io/ToyMC.h` / `src/io/ToyMC.cu` | 新增独立 `ToyMC`（PImpl/move-only，owning `AmpEvaluator`）、统一编排 `runToyMCGenerate`、兼容 `generateMC(ToyMCContext)`/`writeMC`；`ToyMCContext` 增加可选 plan 元信息字段；**turn-17**：构造与 `runToyMCGenerate` 共用 `validatePhaseSpaceSourceMetadata`，`frame()` 返回 `mother_rest` |
| `src/app/AnalysisMethods.cu` | `analysis::generateMC` 兼容包装改走 `ctpwa::generateMC`，填充 plan 元信息（`plan_spec_name`/`n_vector`/`n_theta`），末尾 `refreshMemoryLedger()`；`writeMC` 委托 `ctpwa::writeMC` |
| `include/fit/Objective.h`（新） | `ObjectiveEvalContext`、`LikelihoodTerm`、`ModelObjectiveBackend`、`NLLTerm`、`QuadraticPenaltyTerm`、`GaussianConstraintTerm`、`ObjectiveEvaluation`、`Objective` |
| `src/fit/Objective.cu`（新） | 纯 fit 层实现（只 include `Objective.h` 与 torch/标准库；不触配置/模型/四动量/设备资源） |
| `include/app/AnalysisObjective.h` / `src/app/AnalysisObjective.cu`（新） | `AnalysisModelBackend`（非 owning `analysis*`）、`analysis_get_objective`；**turn-17**：`paramNames()` 改为 `[全部 Re \| 全部 Im \| θ]` 顺序（修正初版交错 bug） |
| `include/app/ObjectiveBindings.h` / `src/app/ObjectiveBindings.cu`（新） | Phase 4 Python 绑定入口 `bind_objective(m)`；含 nvcc/pybind11 factory 兼容的 `__init__` 绑法；**turn-17**：`Objective(ana,...)` 构造加 `keep_alive<1,2>` |
| `example/fit.py` | `UnifiedPWAOptimizer(objective=None)`；`_resolve_objective`/`_objective_value`/`_objective_value_grad`/`_objective_hessian`；`_LegacyAnalysisObjective`；目标/梯度/Hessian 调用点全部改经 Objective（含 polish/reparam/LBFGS/`--ff-only`） |
| `src/app/main.cu` | `analysis.getObjective` 绑定；`bind_toymc(m)`、`ctpwa::bind_objective(m)` 接线（须在既有类型/analysis 注册之后）；**turn-17**：`getObjective` 加 `keep_alive<0,1>` |
| `src/runtime/Runtime.cu`（Phase 2C 建议修复，turn-17） | `release_amp_calc_if_context_ok` + `RuntimeContextConstructionGuard`：构造中途异常时显式 release AmpCalc 持久缓冲；析构复用同一 helper；仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`（blocks+varEqual 后、validate 前抛异常） |
| `setup.py` | `SOURCES_CORE` 增加 7 个新源文件（Py3 `PhaseSpaceSource`/`TGenPhaseSpaceSource`/`EventWriter`/`ToyMCBindings`；Py4 `Objective`/`AnalysisObjective`/`ObjectiveBindings`） |
| `scripts/run_tests_gpu.sh` | 新增第 13 批 **Phase 3/4 ToyMC/Objective**（`test_phase3_toymc.py test_phase4_objective.py test_phase4_fit_driver.py`） |
| `tests/test_phase3_toymc.py`（新） | Phase 3/G3 验收 **20 tests**（初版 19；turn-17 加 `test_phase3_metadata_validation_wiring_static`，并修 TGen `setSeed` 自比较 bug） |
| `tests/test_phase4_objective.py`（新） | Phase 4/G4 验收 **16 tests**（初版 12；turn-17 加多耦合 paramNames 顺序/坐标映射参数化回归 3 + keep_alive/refcount/weakref 生命周期 1） |
| `tests/test_phase4_fit_driver.py`（新） | 拟合器驱动目标替换 11 tests（默认/注入/三种 optimizer、混合/纯合成、polish 首步精确、detached 回退、legacy adapter、nuisance 拒绝、静态 AST 检查） |
| `tests/cpu_backend/test_rejection_sampler.cpp` | 扩充第 6–9 组：`generate_next` 加权/非加权/平权/Imax 重判 + 1-D 玩具 `b(x)=1+x`、`f(x)=1+2x`（目标均值 12/19，忽略 b 为 7/12）；**turn-17**：第 10 组共享 helper 单测 + 第 11 组 fake source 负例（非 `mother_rest`/order 不匹配/空 expected 等） |
| `tests/test_p2c_allocation_audit.py`（初版已存在，turn-17 扩充） | **6 tests**：新增 `test_runtime_context_construction_failure_releases_ampcalc`（CPU 真实台账：失败构造 peak=507,880B、live=0、allocs=3/frees=3；正常 evaluator 后 live=0） |
| `tests/test_runtime_boundaries.py`（初版已存在，turn-17 更新） | 静态 getenv 白名单仅允许 `CTPWA_TEST_FAIL_RUNTIME_CTX`（其余 getenv 仍禁）；33 tests |
| `tests/cpu_backend/build_and_run.sh` | `test_rejection_sampler` 编译增加 `include/config`/`model`/`amplitude`/`device`/`runtime`/`cpu_shims` 与 `PREFIX/include`（因 `PhaseSpaceSource.h` 引用 `runtime/AmpProgram.h`） |

### 1.3 明确未纳入 / 已知边界（不夸大）

- **Python 自定义 `PhaseSpaceSource` 子类不支持**：`PhaseSpaceSource` 以基类绑定（无 pybind11
  trampoline），只能使用内建 `GenbodPhaseSpaceSource` 与 `TGenPhaseSpaceSource`；自定义来源需在
  C++ 继承 `PhaseSpaceSource`（或后续 feature track 增加 trampoline）。
- **TGen 的全局 `gRandom`**：适配器在批次内临时接管并恢复，第一版仍声明非线程安全；同进程其它
  线程若同时使用 ROOT `gRandom`，批次窗口内仍可能互相影响（ROOT 全局状态限制，非适配器可消除）。
- **TGen 末态上限 18**（`TGenPhaseSpace` 固定数组）；内建 GENBOD 无 18 上限，但高末态/近阈值
  的 flat 拒绝接受率可低至 1e-19，`GenbodPhaseSpaceSource` 在预计试抽数 >1e10 时显式报错并建议
  `weighted_proposal=True` 或 `TGenPhaseSpaceSource`（不会静默挂死）。
- **`PhaseSpaceSource`/`RejectionSampler`/`ToyMC` 第一版非线程安全**：不要跨线程共享同一 source/
  sampler/ToyMC；不同 ToyMC 实例各自持有独立 `AmpEvaluator`（runtime 不共享）。
- **参考系仅支持 `mother_rest`（turn-17 加固）**：`kMotherRestFrameName = "mother_rest"`；非
  `mother_rest`/空 frame/期望 order 不匹配/`nFinal` 不一致/`weightMax` 非正非有限均显式抛
  `std::runtime_error`（错误消息含 `where`/批次号与期望/实际值）。第一版不提供 lab/boosted
  等参考系；`analysis.generateMC` 走内建 GENBOD（`mother_rest`）不受影响。
- **`analysis.generateMC` 的候选流 seed 派生与 Phase 2C 时代不同**：旧路径由 sampler 按
  `seed + 0x9E3779B97F4A7C15*(iter+1)` 逐批派生；新路径由 source 自有 RNG 在 `seed` 重置后连续
  推进。旧签名/stats 键/事件语义/同 seed 可复现均保留，但同 seed 的逐事件序列不保证与旧实现
  逐位相同（无既有事件级 golden；语义/统计/可复现回归见 §4.2/§4.3）。C++ legacy `generate_flat`
  路径保留旧派生规则以维持采样器单测逐位兼容。
- **`analysis.generateMC` 仍要求 `params` 位于 analysis 后端设备**（`ctpwa_is_cuda_like`，CPU 构建
  为 CPU 张量；与原 API 一致）；独立 `ToyMC.intensity/generate` 接受 CPU 或后端设备上的 float64
  `params` 并统一转 CPU，`momenta` 必须为 CPU float64 `[N,n_final,4]`。
- **GPU 下兼容包装与独立 ToyMC 的逐事件一致性**：CPU 测试要求逐事件 `torch.equal`；GPU 下因
  analysis 路径与 evaluator 路径的数值路径/精度不同，测试只要求同事件率 >0.99（容差/统计口径）；
  实际 GPU 结果见 §4.3。
- **Phase 4 只支持内建 term**：`LikelihoodTerm` 未绑 trampoline，Python 不能自定义 term 子类或
  自定义 `ModelObjectiveBackend`；可用的 term 为内建 NLL（`include_nll=True`）、
  `QuadraticPenaltyTerm`、`GaussianConstraintTerm`。C++ 侧可通过继承 `LikelihoodTerm` 扩展。
- **nuisance/profile 拟合留 F1**：`Objective` 已支持 nuisance 参数布局、约束项与解析导数；但
  `example/fit.py` 当前仅支持 `nNuisanceParams == 0`，传入带 nuisance 的 Objective 在构造期显式
  报错（提示 F1）；`analysis`/`DecayInfo`/`ParameterPlan` 不包含 nuisance。
- **`fit.py` 仍使用 `analysis` 的非目标接口**：份额/效率/参数名/写结果等仍走 `analysis`；目标
  value/gradient/Hessian 走 `self.objective`。没有 `getObjective` 的旧 analysis/测试桩经
  `_LegacyAnalysisObjective` 回退（内部仍调用旧 `getNLL`/`getHessian`）。
- **`Objective` 的 analysis 生命周期（turn-17 更新）**：C++ `AnalysisModelBackend` 仍只持**非
  owning** `analysis*`，C++ 调用方必须保证 Objective 生命周期内 analysis 存活；**Python 侧**
  `analysis.getObjective` 绑定 `keep_alive<0,1>`、`ctpwa._internal.Objective(ana, ...)`（原
  `ctpwa.Objective`；公共 API 精简后仅 `_internal`，§11）构造
  `keep_alive<1,2>`，让返回的 Objective 持住 analysis（`del ana` 后 Objective 仍可求值；
  所有 Objective 释放后 analysis 可回收）。`analysis_get_objective`/`Objective(ana, …)` 每次
  新建 Objective，仍不缓存全局对象。
- **未重跑项**：GPU benchmark、GPU A/B、大样本 G0、原生 float `.so`、CUDA alloc ledger 等 Phase 2C
  既有未跑项不因 Phase 3/4 改变；**真实多卡/集群后续已由 2×A100-40GB 验证（2026-12-20，job
  1216779/1231296；见 §12）**；golden/fingerprint/A-B 是否重跑见 §4.4。

## 2. Phase 3 实现细节

### 2.1 `PhaseSpaceSource` / `PhaseSpaceBatch` 契约与统一权重语义（P3.1）

`include/io/PhaseSpaceSource.h`：

```cpp
using FinalStateOrder = std::vector<std::string>;
inline constexpr const char* kMotherRestFrameName = "mother_rest";
struct ReferenceFrame { std::string name = kMotherRestFrameName; };

struct PhaseSpaceBatch {
    MomentaBatch momenta;               // [N, n_final, 4]，CPU float64（E, px, py, pz）
    std::vector<double> base_weights;   // 空 = 全部为 1；非空时长度 == N
    FinalStateOrder final_state_order;  // 显式末态顺序（与 Data.order / AmpProgram 同序）
    ReferenceFrame frame;               // 显式参考系（默认 mother_rest）
    int64_t trials = 0;                 // source 内部本次生成消耗的 proposal/试抽次数
};
```

- **四动量约定**：固定 `(E, px, py, pz)`，CPU float64；末态列序必须等于 `final_state_order`。
- **`base_weights`**：空表示全 1；非空时长度必须等于 `N`，元素有限且非负。统一权重语义由
  `RejectionSampler` 实现：
  - `weighted`：`w_eff = base_weight × intensity`，输出 `weights = w_eff`；
  - `unweighted`：接受概率 ∝ `w_eff / max_weight`（`Imax` 自适应抬高与精确重判逻辑不变）。
- **`PhaseSpaceBatch::validate()`**（内联、纯 host）：校验 `momenta` 形状/分量有限、显式非空
  `final_state_order` 且与 `n_final` 一致、末态名非空且无重复、`frame.name` 非空、`trials>=0`、
  `base_weights` 长度/有限性/非负；失败抛 `std::runtime_error`（显式失败，不静默忽略坏批次）。
- **共享元数据校验 helper（turn-17 加固；纯 host inline，C++/ToyMC/sampler 共用）**：
  - `formatFinalStateOrder(order)`：诊断文本 `"[Kp,Km,eta]"`；
  - `validatePhaseSpaceReferenceFrame(frame, expected_frame, where)`：`expected_frame` 必须显式且
    为 `mother_rest`；source batch 的 `frame.name` 必须显式、为 `mother_rest` 且等于
    `expected_frame`；非 `mother_rest`（如 `lab`）/空 frame 显式抛 `std::runtime_error`，消息
    说明仅支持 `mother_rest`；
  - `validatePhaseSpaceSourceMetadata(source_order, source_n_final, source_frame,
    source_weight_max, expected_order, expected_frame, where)`：逐项校验 expected order 非空/
    无空名/无重名、`source_n_final == expected_order.size()`、`source_order == expected_order`、
    frame（仅 `mother_rest`）、`source_weight_max` 正有限；失败抛
    `std::runtime_error`（含 `where` 与期望/实际信息）。便捷重载以 `source_order.size()` 作
    `source_n_final`；
  - 这些 helper 是 **ToyMC 构造/`runToyMCGenerate` 与 `RejectionSampler` 逐批校验**的共同入口
    （见 §2.4/§2.5；`test_phase3_metadata_validation_wiring_static` 守护接线）。
- **`PhaseSpaceSource` 虚接口**：`name()`、`finalStateOrder()`、`frame()`（默认 `mother_rest`）、
  `nFinal()`、`next(int64_t n)`（`n>=0`；`n==0` 返回空批次并保持顺序/参考系元信息）、
  `setSeed(uint64_t)`、`weightMax()`（proposal 权重上界）。
- **RNG 语义**：source 自己持有并推进 RNG 状态；`setSeed` 重置，连续 `next` 在既有状态上继续，
  **不能每批重设同一 seed**；`PhaseSpaceSource`/`RejectionSampler` 第一版明确非线程安全。

`src/io/GenbodPhaseSpaceSource`（实现细节见 §2.2）与 `TGenPhaseSpaceSource`（§2.3）均实现该契约。

### 2.2 内建 `GenbodPhaseSpaceSource`：flat / weighted proposal、RNG 与可行性保护（P3.1/P3.3）

- **构造**：`DecayInfo`（要求 `isValid()`，否则列出 `errors()` 抛错）、config path、或已解析
  `ConfigParser`；内部用 `PhaseSpaceGenerator` 做配置解析/母粒子推断/阈值校验/末态与质量视图。
  只读取 `Particles`/`Data.order`/`DecayChains`，**不读 data/phsp/bkg**。
- **flat（默认，`weighted_proposal=false`）**：`next(n)` 返回 `n` 个平坦 dΦ 候选，`base_weights`
  为空；`trials = lastTrials()`（GENBOD 内部试抽次数，≥n）；`weightMax = GENBOD weightMax`
  （simple.yml 三体 J/ψ→K⁺K⁻η 实测 `0.6393028545698538`，与 ROOT `GetWtMax()` 一致）。同 seed
  与 legacy `PhaseSpaceGenerator.generate(n, seed)` **逐事件一致**。
- **weighted proposal（`weighted_proposal=true`）**：每个候选只做一次 GENBOD 抽样，
  `base_weights = GENBOD 权重`（非空、非恒定、≤`weightMax`；两体相空间权重恒定属物理退化），
  `trials = n`；`name()` 为 `"genbod-weighted"`。同 seed 与
  `PhaseSpaceGenerator.generateWeighted(n, seed)` 逐事件/逐权重一致。
- **stateful RNG**：`GenbodPhaseSpaceSource` 持有 `std::mt19937_64 rng`；`setSeed(seed)` 重置
  RNG 并清 `last_trials`；`next` 调 `PhaseSpaceGenerator::generateFlatWithRng(n, rng)` 或
  `generateWeightedWithRng(n, rng)`（`PhaseSpaceGenerator::generate/ generateWeighted` 已委托到
  同一实现，故 legacy 行为逐位保持）。连续 `next` 候选不同；`setSeed` 后可重放同一序列。
- **flat 可行性保护（仅新增的 source API）**：GENBOD flat 拒绝的接受率 = `E[weight]`；高末态数/
  近阈值时低至 ~1e-19，直接 `generateFlat` 会实际挂死。实现先在 `impl_->rng` 的**副本**
  `probe_rng` 上抽 64 个 weighted 样本估计 `mean_w`，若 `expected_trials = n/mean_w > 1e10`，显式
  抛错并提示改用 `weighted_proposal=True` 或 `TGenPhaseSpaceSource`；probe 不推进主 RNG 状态。
  （19 体配置可构造 source 并读取 `weightMax`，但不做 flat 抽样；见 `test_tgen_rejects_more_than_18_final_states`。）
- 空批次 `next(0)`：返回 `n_events=0`、`n_final=nFinal`、`trials=0` 的批次。

### 2.3 `TGenPhaseSpaceSource` 适配器（P3.3）

`include/io/TGenPhaseSpaceSource.h` / `src/io/TGenPhaseSpaceSource.cu`：

- **构造**：`DecayInfo`/config path/`ConfigParser`；用 `PhaseSpaceGenerator` 做配置解析/母粒子与
  质量视图；要求 `2 <= n_final <= 18`（`kMaxFinalStates=18`；`TGenPhaseSpace` 固定数组上限），
  超限或母粒子质量低于阈值显式抛错；母粒子静止系 `TLorentzVector(0,0,0,m0)`。
- **权重保留**：`next(n)` 对每个候选调用 `TGenPhaseSpace::Generate()`，把返回值原样写入
  `base_weights[i]`（**不丢弃**）；4 动量由 `GetDecay(a)` 收集为 `(E,px,py,pz)`；`trials = n`；
  `weightMax = GetWtMax()`；`frame = mother_rest`；`final_state_order = Data.order`。
- **`gRandom` 接管/恢复**：批次开始时保存调用方 `gRandom` 指针与 `caller->GetSeed()`；RAII
  `GRandomSwapGuard` 把 `gRandom` 临时指向 source 自有的 `TRandom3`；批次结束（含异常）恢复
  `gRandom` 指针并校验调用方 `GetSeed()` 未变。诊断字段：`lastGRandomSwapped()`、
  `lastGRandomRestored()`、`gRandomRestoreCount()`（每次非空 `next` 递增，含异常路径）。
  `next(0)` 不 swap、不改变调用方状态。
- **RNG/seed**：source 自有 `TRandom3` 在 `setSeed` 时重置；**`seed=0` 映射到固定非零种子
  `0x9E3779B97F4A7C15`**（ROOT `TRandom3::SetSeed(0)` 非确定），保证 `seed=0` 同 seed 可复现；
  连续 `next` 持续消费自有 `TRandom3` 状态（不每批重设同一 seed）；`base_seed`/`batch_counter`
  保存用于重置/诊断。同 seed 新实例逐事件/逐权重一致；不同 seed 不同。
- **实测（simple.yml，CPU 专项）**：`weightMax = GetWtMax()` 与 GENBOD `weightMax` 一致
  （测试断言二者差 <1e-9；simple.yml 三体 J/ψ→K⁺K⁻η 的 `GetWtMax()` 断言值为
  `0.6393028545698538`）；`base_weights` 有限、>0、≤`weightMax`、非恒定（min < 0.5·max）；
  `lastGRandomSwapped == True`、`lastGRandomRestored == True`、`gRandomRestoreCount` 按次递增；
  `>18` 末态构造期 `RuntimeError` 含 "18"；`seed=0` 两个实例结果逐位相同、与 `seed=1` 不同。
- **与 GENBOD 的统计一致性**（不要求逐事件相同）：`test_tgen_vs_genbod_weight_and_distribution_consistency`
  在 `constraints.yml`（强度随相空间强变化）比较 12k proposal 权重均值差 <0.01、分位差 <0.02、
  最大差 <0.03；`base_weight` 加权后的 M² 分布与 GENBOD flat 一致（max|Δhist| <0.03），且丢弃
  base weight 的 proposal 分布偏差 >0.04；weighted 输出分布与 flat-加权参考一致（<0.06）；
  unweighted 接受样本分布与参考一致（<0.07）。
- **TGen `setSeed` 测试修正（turn-17；task-44）**：原
  `test_tgen_source_weights_repro_and_grandom_restore` 中 `torch.equal(b.momenta, b.momenta)` /
  `torch.equal(b.base_weights, b.base_weights)` 是**自比较（恒真）**；已改为比较 `b4`
  （`setSeed(123)` 后 `next(2000)`）与 `b` 的 `momenta` 与 `base_weights`。**实现未改**（同 seed
  重放真实相等、不同 seed 不同、`gRandom` 恢复计数不变），初版 19 项行为不变；另新增
  `test_phase3_metadata_validation_wiring_static`（§2.7）。`TGenPhaseSpaceSource::frame()` 仍为
  `mother_rest`（§2.1 参考系限制）。

### 2.4 `RejectionSampler` 扩展（P3.1）

`include/io/RejectionSampler.h` / `src/io/RejectionSampler.cu`：

- **保留**：`generate_flat(n, batch_seed)` legacy 回调与公开字段；`batch_seed = seed +
  0x9E3779B97F4A7C15*(iter+1)`；weighted/unweighted 两分支、`max_weight` 自适应抬高后的精确重判、
  `max_trials` 截断、全零/非有限报错、`n_flat` 统计——原有 C++ 单测 1–5 组继续覆盖，逐位行为不变。
- **新增 `generate_next(n)`**：优先级高于 `generate_flat`；返回 `PhaseSpaceBatch`；每批先
  `b.validate()`，再按 `ctx.expected_final_state_order`/`ctx.expected_frame`（turn-17；可选，
  ToyMC 总会设置）校验期望元数据：
  - **参考系**：`validatePhaseSpaceReferenceFrame(b.frame, expected_frame.value_or(
    kMotherRestFrameName), "runRejectionSampler: batch #k")`——未设置 `expected_frame` 时也
    拒绝非 `mother_rest` 批次；设置时必须与期望一致；
  - **末态顺序**：设置 `expected_final_state_order` 时，每批 `b.final_state_order` 必须逐项
    等于期望（错误消息含批次号与 `[..]` 顺序文本）；
  - 入口先校验期望元数据自身合法（空/重名 expected order、非 `mother_rest` expected frame）
    再消费 source RNG；跨批仍保留 `final_state_order`/`frame` 一致性检查；跨批不得混用平权/
    带权 `base_weights`；返回候选数必须 `1 <= got <= want`（空批次/超量显式报错）；`bw_t` 长度
    必须等于 `got`；source 自身推进 RNG，sampler 不再为候选派生 per-batch seed；
  - legacy `generate_flat` 路径没有批次元数据，忽略 `expected_*` 字段（行为不变）。
- **统一有效权重**：`w_eff = I`（平权/legacy）；`w_eff = base_weights * I`（带权来源）。
  - weighted：要求 `w_eff` 全有限；输出 `events`、`weights = w_eff`、`base_weights`（选中事件，
    平权来源为空）；`want = min(batch, n - total_flat)`，累计到 `n` 截断；`max_weight` 由调用方
    （ToyMC）填为输出权重最大值。
  - unweighted：`bmax = max(w_eff)` 必须有限且 >0；若已知 `max_weight` 为空或
    `bmax*1.05 > Imax`，则 `new_max = max(bmax*1.05, 1e-300)`；若旧 `Imax` 已知且被抬高，则用
    保存的 `u` 对已接受块精确重判 `u*new_max < w_eff`，重算 `accepted_total`（最终判据统一为
    `u*Imax_final < w_eff`，样本无偏）；接受判据 `u_t*Imax < w_eff`；`max_weight` 返回最终 `Imax`。
- **接受/拒绝 RNG**：`std::mt19937_64 urng(ctx.seed ^ 0xD1B54A32D192ED03ULL)`；跨批次连续推进；
  同 seed + 同候选序列可复现，不同批次使用不同 `u`。第一版非线程安全。
- **结果追踪**：`base_weights`（选中事件）、`n_source_trials`（Σ `batch.trials`）、
  `n_source_batches`（`generate_next` 调用次数）、`n_flat`（实际候选总数）、`truncated`、
  `max_weight`；legacy 字段 `n_genbod_trials` 保留但由调用方/ToyMC 补。
- **C++ 1-D 玩具验证（`test_rejection_sampler.cpp` 第 6–9 组）**：候选 `x~U[0,1)` 放在
  `(E,0,0,0)`，`b(x)=1+x`、`f(x)=1+2x`，目标密度 ∝ `b·f`，解析 `E[x]=12/19`；忽略 `b` 为
  `7/12`。weighted：`weights == b*f`（精确）、选中 `base_weights` 对齐、加权均值 ≈12/19 且明显
  偏离 7/12；unweighted：接受率 ≈ `E[b*f]/Imax`（实测 0.4873 vs 预期 0.4872，`Imax=6.5`）、
  接受均值 0.63183（目标 0.63158，忽略 b 为 0.58333）；平权来源 `base_weights` 为空且
  `weights == intensity`；偏低 `max_weight=2.0` 被自适应抬高至 >5 且重判后无偏
  （实测均值 0.63168，n=19920）。
- **C++ 元数据 helper/负例（`test_rejection_sampler.cpp` 第 10–11 组，turn-17）**：第 10 组覆盖
  共享 helper（合法 `mother_rest`/order/weightMax、`formatFinalStateOrder`、拒绝非
  `mother_rest` source/expected frame、空 frame、order 不匹配、`nFinal` 不符、非正/非有限
  weightMax、expected order 空/空名/重名）；第 11 组用 fake source 覆盖 `generate_next` 负例
  （批次 `frame=lab`、order 不匹配、批次间 order/frame 变化、expected frame 非 `mother_rest`
  在进批次前报错、expected order 为空报错）。`build/rev_cpp_host.log` 显示
  `[test_rejection_sampler] all checks passed`（初版 `build/p34_cpp_host.log` 亦同）。

### 2.5 独立 `ToyMC`（P3.2/P3.4）

`include/io/ToyMC.h` / `src/io/ToyMC.cu`：

- **形态**：PImpl、move-only（禁 copy）；持有 `std::shared_ptr<PhaseSpaceSource>` 与
  `std::unique_ptr<AmpEvaluator>`（独占 runtime）；`AmpProgram`/`ParameterPlan` 来自
  `RuntimeBuilder(info, plan).makeEvaluator(spec)`；**不构造 `analysis`、不读 data/phsp/bkg、
  不建 Gram**。
- **构造**：C++ 侧支持 `(DecayInfo, ParameterPlan/ParameterizationSpec/fit_mode/None)`、可选
  `source`、`RuntimeSpec`、`seed`、config path；Python 侧 `ToyMC(decay_or_config, plan=None,
  source=None, seed=0, spec=None)`：
  - `decay_or_config`：`DecayInfo` 或 config path；
  - `plan`：`None`（FREEPARAMS 默认计划）、`int` fit_mode（0/1，其他值报错）、
    `ParameterizationSpec`、`ParameterPlan`；不同 config 的 plan 传入时由 `AmpProgram` 校验并
    显式报错；参数长度与所持 plan 不一致时 `intensity`/`generate` 显式报错（错误消息提示显式
    使用同一 `ParameterPlan`）；
  - `source`：缺省 `GenbodPhaseSpaceSource(info, "", seed, flat)`；构造期调用共享
    `validatePhaseSpaceSourceMetadata(src_order, src_n_final, src_frame, wmax,
    evaluator.finalStateOrder(), kMotherRestFrameName, "ToyMC")`：要求 source 的
    `final_state_order`/`nFinal()` 与 evaluator 期望一致、frame 为 `mother_rest`、
    `weightMax()` 正有限；不一致/非法（含非 `mother_rest`/空 order/空名/重名/order 不匹配/
    nFinal 不符/weightMax 非法）显式抛 `RuntimeError`（turn-17 加固；此前只查 order/nFinal 与
    frame 非空）；
  - `spec`：`RuntimeSpec` 或 dict（键 `backend`/`precision`/`device`/`n_gpus`/`nGpus`/
    `batch_size`/`batchSize`/`mode`/`streaming`；未知键报错；缺省 `mode=toymc`；`fit_resident`
    拒绝）；`RuntimeSpec` 仍受 batch/toymc 单设备限制（`n_gpus=1, device=0`）。
- **`intensity(momenta, params)`**：窄接口；`momenta` 为 `[N,n_final,4]` CPU float64（顺序=
  `finalStateOrder`；Python 绑定也接受嵌套 list，非 CPU 张量报错）；`params` 长度严格等于
  `2*nVector+nTheta`（Python 绑定接受 CPU 或后端设备 float64 并统一转 CPU）；内部调
  `AmpEvaluator::intensity`，返回 CPU float64 `[N]`。与 `RuntimeBuilder.makeEvaluator` 及
  `analysis.getIntensity` 在同一 plan/params 下一致（CPU 专项 `rtol=1e-10`；GPU 容差 1e-5/1e-7）。
- **`generate(n, params, seed=None, mode="unweighted", batch=100000, max_weight=None,
  max_trials=None)`**：参数校验同上；`mode` 仅 `unweighted`/`weighted`；返回
  `{"events", "weights", "stats"}`；编排统一走 `runToyMCGenerate`（source → RejectionSampler →
  stats）。`max_weight`/`max_trials` 语义同 `RejectionSampler`（`None` → 自动 Imax / 不限）。
  `runToyMCGenerate` 在生成前再次用共享 helper 校验 source 元数据（构造与 generate 共用），并把
  `expected_final_state_order = evaluator.finalStateOrder()`、`expected_frame =
  kMotherRestFrameName` 写入 `RejectionSamplerCtx`，由 sampler 逐批校验（§2.4）。
- **`write(events, filename, weights=None)`**：委托 `EventWriter`；末态顺序= `finalStateOrder`；
  `.dat` 不支持逐事件 weights（显式报错）；`.root` 写 TTree `mc` 与可选 `weight/D`。
- **只读视图**：`nVector()`/`nTheta()`/`nParams()`、`finalStateOrder()`、`sourceName()`、
  `frame()`（恒为 `mother_rest`，turn-17 起返回 `impl_->frame_name` 而非再读 source）、
  `parameterization()`（`"FREEPARAMS"`/`"VSPACE"`）、`paramNames()`、`spec()`、
  `resolvedSpec()`、`source()`、`lastSeed()`。
- **stats 键**（`runToyMCGenerate`）：
  - 兼容旧键：`mode`、`n_requested`、`n_events`、`n_flat`、`n_genbod_trials`（= source trials）、
    `n_accepted`、`acceptance`（`n_events/n_flat`）、`flat_acceptance`（`n_flat/n_source_trials`）、
    `max_weight`（unweighted=最终 Imax；weighted=输出权重最大值）、`truncated`、`seed`（本次
    实际使用的接受/拒绝 RNG seed）；
  - Phase 3 元信息：`generator`、`frame`、`final_state_order`、`base_weights`（bool）、
    `base_weight_min/max/mean`（仅有 base weights 时）、`source_weight_max`、`n_source_trials`、
    `n_source_batches`、`batch`、`n_params`、`parameterization`、`n_vector`、`n_theta`。
- **RNG/seed 语义**（`ToyMC` 层）：
  - 构造 `seed`：仅用于缺省 GENBOD source 的初始种子与初始 continuation seed；若显式传
    `source`，构造期不重置该 source（其状态由调用方构造/`setSeed` 决定）；
  - `generate(..., seed=k)`：`source.setSeed(k)` 重置 source RNG，接受/拒绝 RNG 用 `k`，并把
    continuation seed 置为 `k+1`；同 seed 可逐事件复现；
  - `generate(..., seed=None)`：不重置 source，继续其 RNG 状态；接受/拒绝 RNG 使用自增的
    continuation seed（`lastSeed()`/`stats["seed"]` 记录），连续调用不重复；
  - 同一 source 连续 `next()` 持续推进，不重设同一 seed；不同 batch 不重复整批候选；
    （`test_toymc_seed_reset_and_continuation_semantics` 验证 seed=11 重放一致、seed=None 依次
    12/13 且事件不同、weighted batch=30 抽 120 事件 `n_source_batches=4`、120 行互不重复。）
- **P3.2 参数化一致性**：`test_toymc_parameterization_matches_runtime_and_analysis` 对
  `with_trans.yml` 的 FREEPARAMS/VSPACE 验证 `nVector`/`nTheta`/`nParams`/`paramNames` 与
  `ParameterPlan`/`analysis` 一致，`ToyMC.intensity` 与 `RuntimeBuilder` evaluator 及
  `analysis.getIntensity` 一致；`int`/`ParameterizationSpec`/`ParameterPlan`/`None` 构造形式等价；
  参数长度错配显式报错；`test_toymc_vspace_and_freeparams_same_physics_counts` 验证两种模式
  θ 数/振幅数相同而耦合名不同、强度有限为正。
- **Python 绑定形态（`src/io/ToyMCBindings.cu::bind_toymc`；公共面精简见 §11）**：
  - **公共** `ctpwa.toymc(decay_or_config, plan=None, source="genbod", seed=0, spec=None)`：
    `source` 为 `"genbod"`（默认平坦 GENBOD）/`"genbod-weighted"`（GENBOD proposal 权重）/
    `"tgen"`（ROOT `TGenPhaseSpace`，≤18），大小写不敏感、兼容别名
    `genbod-flat`/`flat`/`weighted`/`tgenphasespace`/`tgen-phase-space`；未知值抛 `ValueError`
    （含支持列表）；`toymc(info, source="tgen")` 内部构造 `TGenPhaseSpaceSource`。方法
    `intensity`/`generate`/`write`；只读 `nVector`/`nTheta`/`nParams`、
    `finalStateOrder`/`final_state_order`、`sourceName`、`frame`、`parameterization`、
    `paramNames`、`spec`、`resolvedSpec`、`source`、`lastSeed`；
  - **内部/高级（`ctpwa._internal`，非公共 API）**：对象重载
    `toymc(decay_or_config, plan=None, source=PhaseSpaceSource对象, seed=0, spec=None)`（等价于
    `_internal.ToyMC` 别名）；`ToyMC` 旧 CamelCase 别名；`PhaseSpaceBatch`：只读 `momenta`
    （CPU float64 `[N,n_final,4]`）、`base_weights`（CPU float64 `[N]`，空表示平权）、
    `final_state_order`、`frame`（str）、`trials`、`n_events`、`n_final`；`PhaseSpaceSource`：
    只读 `name`、`finalStateOrder`/`final_state_order`、`frame`、`nFinal`/`n_final`、
    `weightMax`/`weight_max`；方法 `next(n)`、`setSeed(seed)`；`GenbodPhaseSpaceSource(
    decay_or_config, mother="", seed=0, weighted_proposal=False)`：只读
    `weightedProposal`/`weighted_proposal`、`mother`、`motherMass`、`lastTrials`；
    `TGenPhaseSpaceSource(decay_or_config, mother="", seed=0)`：只读 `mother`、`motherMass`、
    `lastGRandomSwapped`、`lastGRandomRestored`、`gRandomRestoreCount`；模块级
    `_internal.writeMC(decay_or_config, events, filename, weights=None)`；`analysis.generateMC`/
    `analysis.writeMC` 公共方法保留、不被覆盖；
  - `sourceName` 字符串：`"genbod"`（flat）/`"genbod-weighted"`/`"tgenphasespace"`；
  - `PhaseSpaceSource` 以基类绑定（无 trampoline），Python 不能继承实现自定义 source
    （见 §1.3/§8）；`PhaseSpaceBatch` 由 `source.next(n)` 返回，不能由 Python 直接构造。

### 2.6 兼容包装 `analysis.generateMC`、`writeMC` 与 `EventWriter`（P3.4）

- **`analysis.generateMC`**（`src/app/AnalysisMethods.cu`）：签名不变（`n, params, seed=0,
  mode='unweighted', batch=100000, max_weight=None, max_trials=None`）；构造 `ToyMCContext`
  （config、参数数、initialized、intensity 回调=`getIntensity(ev, params)`；填入
  `plan_spec_name`/`n_vector`/`n_theta` 供 stats 对齐）；调用
  `ctpwa::generateMC(tc, ...)` → `GenbodPhaseSpaceSource(*config, "", seed=0, flat)` +
  `runToyMCGenerate`（内部 `source.setSeed(seed)`）；末尾 `refreshMemoryLedger()`（Phase 2C v2.2：
  经 `getIntensity` 懒建/分块 batch API 上下文入账）。
- **`ctpwa::generateMC(ToyMCContext)`**：校验 `initialized`/`config`/`intensity`/`n`/params 设备与
  长度/mode；`max_weight`/`max_trials` 透传；返回 `{events, weights, stats}`（stats 同时含旧键
  与 Phase 3 元信息键）。
- **`writeMC`**：`analysis.writeMC(events, filename, weights)` 不变（委托 `ctpwa::writeMC`）；
  模块级 `_internal.writeMC(decay_or_config, events, filename, weights=None)`（公共 API 精简后
  不再顶层暴露；§11）只依赖最终态信息：
  `DecayInfo`（`dataOrder()` 非空则用之，否则 `PhaseSpaceGenerator` 回退）或 config path
  （`PhaseSpaceGenerator::finalStates()`）→ `writeEventFile`；不构造 `analysis`。
- **`EventWriter`**：`writeEventFile(final_state_order, events, filename, weights)`：
  - 校验 `final_state_order` 非空/无空名/无重复、`events` 为 float64 `[n,n_final,4]`、weights
    为 float64 `[n]`；
  - 非 `.root` 后缀按 DAT：每事件 `n_final` 行 `"E px py pz"`，`setprecision(17)`；带 weights 显式
    报错；无法打开报错；
  - `.root`：`TFile(...,"RECREATE")`、TTree `"mc"`（title `ctpwa DIYMC phase-space sample`）、
    每个末态一个 `TLorentzVector` 分支（名=`final_state_order`）、有 weights 时追加
    `weight/D` 分支；与旧 `PhaseSpaceGenerator::write` 格式/分支名/权重一致（`test_write_mc_outputs_compatible_with_old_analysis_write`
    用 uproot 比对三种入口 + 旧 `analysis.writeMC` 的 DAT/ROOT 内容逐项一致，无权重时不写
    `weight` 分支，DAT+weights 报错保留）。
- **兼容性差异（如实）**：`analysis.generateMC` 的候选候选流 seed 派生改为 source 连续推进
  （§1.3）；旧 stats 键/事件语义/可复现性/写出格式保留。既有 `test_mc*.py`/
  `test_sampling_math.py`/`test_toymc_state.py`/`test_m2_state_protocol.py` 相关断言（统计语义、
  可复现、状态隔离、写出 roundtrip）由 §4.3 回归覆盖。
- **独立 ToyMC 与兼容包装一致**：同一 plan/seed/batch/source 下
  `test_analysis_generate_mc_matches_independent_toymc[simple,constraints]`：CPU 下 unweighted
  事件逐事件 `torch.equal`；确定性键（`mode`/`n_requested`/`n_events`/`n_accepted`/`seed`/
  `generator`/`frame`/`final_state_order`/`base_weights`/`parameterization`/`n_params`/
  `n_vector`/`n_theta`/`batch`/`truncated`）一致；在 CPU 或事件逐事件一致时进一步断言
  `n_flat`/`n_genbod_trials`/`acceptance`/`flat_acceptance`/`source_weight_max`/
  `n_source_trials`/`n_source_batches` 一致、`max_weight` 容差一致；weighted 事件逐事件一致、
  weights 容差一致（CPU 1e-12；GPU 1e-5/1e-7）、
  `n_source_batches=3`（batch=30、n=90）；兼容包装保留旧 stats 键。

### 2.7 分层边界（P3.4/P3.5，静态检查）

`tests/test_phase3_toymc.py::test_phase3_io_does_not_depend_on_analysis_or_data_reader` 对
`PhaseSpaceSource.h`/`TGenPhaseSpaceSource.h`/`EventWriter.h`/`ToyMC.h` 与对应 `.cu` 检查：
- 不得 `#include` 匹配 `(^|/)(Analysis\.h|DataReader\.h|IntensityEvaluator\.h|app/)`；
- 去注释后实现内不得出现 `readMomentaFromDat|readMomentaFromRoot|readWeightsFromFile|DataReader|analysis::|EventData|FitSnapshot`。

即：Phase 3 的 source/ToyMC/EventWriter 只依赖配置（`ConfigParser`/`DecayInfo`）、
`RuntimeBuilder`/`AmpEvaluator`、`PhaseSpaceGenerator`、`RejectionSampler` 与 ROOT/torch；
`ToyMC` 与 `analysis` 各自持有独立 runtime，不共享可变 runtime。

**turn-17 接线静态守护**：`test_phase3_toymc.py::test_phase3_metadata_validation_wiring_static`
（第 20 项）检查 `PhaseSpaceSource.h` 含 `validatePhaseSpaceSourceMetadata`/
`validatePhaseSpaceReferenceFrame`/`kMotherRestFrameName` 与“仅支持 mother_rest”错误语义；
`RejectionSampler.h` 含 `expected_final_state_order`/`expected_frame`；`ToyMC.cu`（去注释）中
`validatePhaseSpaceSourceMetadata` 至少出现 2 次（构造与 `runToyMCGenerate` 共用）且设置
`expected_final_state_order`/`expected_frame`/`kMotherRestFrameName`；`RejectionSampler.cu`
含 `expected_final_state_order`/`expected_frame`/`validatePhaseSpaceReferenceFrame`/
`batch_where`/`formatFinalStateOrder`。

**公共面静态守护（2026-12-19 晚公共 API 精简；§11）**：
`test_phase3_toymc.py::test_phase3_public_bindings_exist` 断言顶层有 `ctpwa.toymc`，旧
`ToyMC`/`PhaseSpaceBatch`/`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/
`PhaseSpaceGenerator`/`writeMC` 不在顶层而在 `ctpwa._internal`；`analysis.generateMC`/
`analysis.writeMC` 方法保留、`_internal.writeMC` 可调用；`test_cpu_api.py` 断言 `__all__`
精确 6 名、4 类小写、`devicemanager`/`DeviceManager` 等旧名不在顶层、`_internal` 转发后端
全部非下划线符号且 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 别名指向同一类型
（`DeviceManager`/`devicemanager` 均指向 `ctpwa.dev`）。`test_toymc_constructor_forms_and_generate_options`
覆盖公共 `source="genbod"|"genbod-weighted"|"tgen"`、未知来源 `ValueError` 与对象重载（仅
`_internal.PhaseSpaceSource`/`TGenPhaseSpaceSource`）。

## 3. Phase 4 实现细节

### 3.1 接口总览（P4.1/P4.2）

`include/fit/Objective.h`（纯 fit 层；只 include torch/标准库，不 include 配置/模型/求值/设备头）：

| 类型 | 语义 |
|---|---|
| `ObjectiveEvalContext` | `params` 视图（`n_model_params`/`n_nuisance_params`/`n_vector`/`n_theta`）；`modelParams()`、`nuisanceParams()`、`paramsSlice(begin,end)`；`nParams()`/`hasNuisance()` |
| `LikelihoodTerm` | `name()`、`value(ctx)`（标量、可微）、`gradient(ctx)`（`[nParams]`）、`hessian(ctx)`（`[nParams,nParams]`）、`supportsHessian()`（默认 true） |
| `ModelObjectiveBackend` | 目标参数层的 NLL 后端：`nModelParams()`/`nVector()`/`nTheta()`/`paramNames()`（完整 `[全部 Re \| 全部 Im \| θ]` 布局名）、`value`/`gradient`/`hessian`、`device()`（默认 CPU） |
| `NLLTerm` | `name="nll"`；`value` 调 backend `value`（保留可微图）；`gradient`/`hessian` 调 backend 并在 nuisance 维补零；`hessian` 对 model 参数 detach 后调 backend |
| `QuadraticPenaltyTerm` | `0.5 * Σ_i weight_i (p[idx_i]-center_i)^2`；`indices` 为 Objective 全局下标（model 或 nuisance）；`center` 非空且为标量(长度 1)或逐项；`weight` 省略全 1、可标量/逐项；`value` 可微 torch 运算，`gradient`/`hessian` 解析（`index_add_` 累加，重复下标自动求和；Hessian 对角） |
| `GaussianConstraintTerm` | `0.5 * Σ_i ((p[idx_i]-mean_i)/sigma_i)^2`，`sigma` 有限且 >0（等价 `weight=1/σ²`）；继承 `QuadraticPenaltyTerm`，`name="gaussian"` |
| `ObjectiveEvaluation` | `value`/`gradient`/`hessian`；`hasHessian()`；`need_hessian=false` 时 hessian 未定义（Python 为 `None`） |
| `Objective` | 持有 backend、nuisance 名、model 名、term 列表；提供元信息/求值/term 管理；见 §3.2/§3.3 |

`include/app/AnalysisObjective.h`：`AnalysisModelBackend`（§3.4）、`analysis_get_objective`。
`include/app/ObjectiveBindings.h`：`bind_objective(m)`。

### 3.2 参数布局、完整 `paramNames` 与全局下标

- **公共用法（2026-12-19 晚公共 API 精简；§11）**：`Objective` 不再顶层暴露；公共用户经
  `ana.getObjective(nuisance_names=[], include_nll=True)` 获取目标，并用便捷方法
  `addGaussianConstraint(indices, mean, sigma, name="")` /
  `addQuadraticPenalty(indices, center, weight=1.0, name="")` 追加合成项；`Objective`/
  `LikelihoodTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation` 仅在
  `ctpwa._internal`（非公共，测试/高级）。`Objective.paramNames` 的布局/长度、全局下标与
  Python `keep_alive` 语义不变（§10.2/§10.3）。
- **布局**：`params` 一维 float64，长度 `nParams = nModelParams + nNuisanceParams =
  2*nVector + nTheta + nNuisanceParams`；model 部分沿用既有
  **`[全部 Re(couplings) | 全部 Im(couplings) | θ]`** 顺序（`Re_0..Re_{n-1}, Im_0..Im_{n-1},
  θ...`，与 `analysis.getNLL`/`getHessian` 完全一致；**不是**逐耦合交错
  `[Re0, Im0, Re1, Im1, ...]`）；nuisance 部分追加在其后。
- **`Objective` 构造校验**：backend 非空；`nModelParams == 2*nVector + nTheta`；backend
  `paramNames()` 长度必须等于 `nModelParams`（**完整目标参数布局名**，不接受半截名字），非空且
  无重复；nuisance 名非空、无重复、不与 model 参数名冲突；`paramNames = backend.paramNames() +
  nuisance_names`，长度 = `nParams`。
- **`AnalysisModelBackend::paramNames()` 展开规则（turn-17 修正；task-43）**：
  `ana.getParamNames()` 公共约定为「每个自由复耦合 1 名 + 每个自由 θ 1 名」，长度
  `nVector + nTheta`；适配器按真实布局展开为
  **`Re(raw[0..nVector-1])` + `Im(raw[0..nVector-1])` + `raw[nVector..nVector+nTheta-1]`**
  （长度 = `2*nVector + nTheta`）；若后端已返回长度 `nModelParams` 则直接使用；其它长度显式抛
  `std::logic_error`。示例（`with_trans`，`nVector=4`、`nTheta=2`）：
  `[Re(c0), Re(c1), Re(c2), Re(c3), Im(c0), Im(c1), Im(c2), Im(c3), θ0, θ1]`；
  `nuisance_names=["nuis_a"]` 时再追加 `"nuis_a"`，且 `len(Objective.paramNames) ==
  Objective.nParams`。**注意**：`analysis.getParamNames()` 本身不变（仍为 `nVector+nTheta`
  个名字、按 `c0..c_{n-1}, θ...` 顺序），nuisance 不进入 `DecayInfo`/`ParameterPlan`/
  `getParamNames`。
- **初版 bug 与回归（turn-17）**：初版 `AnalysisModelBackend::paramNames()` 错误地逐耦合交错
  输出 `Re(c0), Im(c0), Re(c1), Im(c1), ...`（与 `[全部 Re | 全部 Im | θ]` 参数布局不符）；
  现已修正。新增 `test_objective_param_names_multi_coupling_order_and_coordinates` 对
  `with_trans`（nVector=4）/`eff2`（nVector=2）/`constraints_free` 多耦合配置校验顺序，并用
  独立 name→全局下标映射与合成项（全局下标 `1`/`nVector+1`/`2*nVector`）的 value/gradient/
  Hessian 校验名字与坐标一一对应（§10.2）。
- **全局下标**：`QuadraticPenaltyTerm`/`GaussianConstraintTerm` 的 `indices` 是完整
  `params` 的全局下标（`0..nParams-1`），可指向 model 参数或 nuisance 参数；构造期拒绝负下标；
  求值期校验 `< nParams`（越界报 "out of range"）。nuisance 下标 = `nModelParams + j`。
- **设备**：`AnalysisModelBackend::device()` 取 `ana.getParams().primaryDevice()`（若 ≥0）经
  `ctpwa_dev` 映射（CPU 构建 CPU；CUDA 构建 `cuda:<primary>`）；`Objective` 每次求值校验
  `params` 的 dtype( float64 )、1-D、长度、设备与 backend 一致，不一致显式报错。

### 3.3 求值语义、term 管理与校验（P4.1/P4.3/P4.4）

- **`value(params)`**：按 term 插入顺序求和，返回标量 float64；NLLTerm 的 `value` 直接把
  model slice 交给 backend（`analysis.getNLL`），保留调用方 torch 图；合成项用 torch 运算
  实现（如 `0.5*(w*diff*diff).sum()`），因此**无 NLL 的纯合成目标也可 `backward()`**。每个
  term 返回值校验：defined、float64、numel==1、同设备。
- **`gradient(params)`**：按 term 求和 `[nParams]`；NLLTerm 调 backend `gradient` 并对 nuisance
  补零；合成项解析（`index_add_` 支持重复下标）；结果 detach；不累积到调用方 `p.grad`。
- **`hessian(params)`**：按 term 求和 `[nParams,nParams]`；要求 `supportsHessian()`；NLLTerm
  调 backend `hessian`（model×model 块）+ 四周补零；合成项解析对角（重复下标权重累加）；
  detach。
- **`valueAndGrad(params)`**：返回 `(value, gradient)`；`value` 保留可微图、`gradient` 已 detach。
- **`evaluate(params, need_hessian=true)`**：一次返回 `ObjectiveEvaluation`；`need_hessian=false`
  时 hessian 未定义。
- **term 管理**：`addTerm(term, name="")`——`name` 为空时用 `term->name()`，重名自动加 `_2/_3/...`
  后缀；显式 `name` 重名抛 `std::logic_error`；null term/空 term 名报错。`removeTerm(name)`——
  不存在抛错。`clearTerms()`——清空全部（含基础 NLL 项）并清 `nll_term_`。`termNames()` 按插入
  顺序；`hasNll()` 按基础 NLL 项身份判断（`removeTerm("nll")` 后为 false；把 `nll` 删掉后加其它
  term 仍可工作）。
- **`include_nll`**：构造时 `true` 会先加入名为 `"nll"` 的 `NLLTerm`；`false` 时初始无 term，
  求值前须 `addTerm`，否则 `value`/`gradient`/`hessian`/`evaluate` 抛 `std::logic_error`
  （Python `RuntimeError`，消息含 "no likelihood terms"）。
- **参数校验**：`defined`、float64、1-D、长度 `nParams`、设备=backend device；非法均显式抛错
  （`TORCH_CHECK` → Python `RuntimeError`）。
- **不改上游**：term 构造/增删/求值不构建/修改 runtime、model、`DecayInfo`、`ParameterPlan`；
  `Objective` 只依赖 backend 抽象。

### 3.4 `AnalysisModelBackend` 与 `analysis_get_objective`（P4.1/P4.2/P4.3）

- **适配器**：C++ 侧仍为**非 owning** `analysis*`（C++ 调用方须保证 analysis 生命周期覆盖
  Objective）；`nModelParams=ana.getNParams()`、`nVector=ana.getNVector()`、
  `nTheta=ana.getNFreeTheta()`、`paramNames` 展开（§3.2）、`device` 见 §3.2；
  `value` → `ana.getNLL(model_params.contiguous())`（保留 `model_params` 图）；
  `gradient` → 内部 `model_params.detach().contiguous().clone().requires_grad_(true)` → `getNLL`
  → `torch::autograd::grad`（不污染调用方图、不要求调用方 `requires_grad`）；
  `hessian` → `ana.getHessian(model_params.detach().contiguous())`（校验 shape/float64/设备）。
- **直接调用现有目标接口**：不重建 runtime/model、不重算模型/计划、不触碰 `Analysis.h` 成员
  列表（自由函数 `analysis_get_objective(analysis&, nuisance_names, include_nll)` 在
  `AnalysisObjective.*` 实现）；每次调用新建 `AnalysisModelBackend` + `Objective`，**不缓存
  全局 Objective**；nuisance 长度只在 Objective 层（`nModelParams` 仍等于 `ana.getNParams()`）。
- **Python 生命周期（turn-17；task-43）**：`AnalysisModelBackend` 的裸指针在 Python 侧由
  `pybind11::keep_alive` 兜底：
  - `analysis.getObjective`（`main.cu`）绑定加 `pybind11::keep_alive<0, 1>()`：返回值
    （Objective）持住 `self`（analysis）——**公共唯一入口**；
  - `ctpwa._internal.Objective(analysis, ...)`（原 `ctpwa.Objective`；`ObjectiveBindings.cu`，
    new-style `__init__` 工厂）构造加 `pybind11::keep_alive<1, 2>()`：`self`(=1) 持住第一个
    用户参数 `analysis`(=2)；公共 API 精简后该类仅在 `_internal`（§11）；
  - 效果：`obj = ana.getObjective(); del ana; obj.value(p)` 仍可求值；多个 Objective 共享同一
    analysis 的引用；全部 Objective 释放后 analysis 可回收（refcount/weakref 测试验证）。
    C++ `AnalysisModelBackend` 仍非 owning（不在 C++ 侧改变所有权语义）；不缓存全局 Objective。
- **绑定与 GIL**：`main.cu` 在 `analysis` 类绑定上挂 `.def("getObjective", &analysis_get_objective,
  nuisance_names={}, include_nll=true, keep_alive<0,1>())`；`bind_objective(m)` 注册 `LikelihoodTerm`/
  `QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation`/`Objective`
  （`Objective(analysis, nuisance_names=[], include_nll=True, keep_alive<1,2>())`，经门面归入
  `ctpwa._internal`，非公共）。`Objective.gradient`/
  `hessian`/`valueAndGrad`/`evaluate` 的 Python 绑定释放 GIL（`AnalysisModelBackend` 内部走 C++
  `torch::autograd::grad`）；`value` 保留 GIL 以保持可微图/回调安全。
- **公共 API 精简（2026-12-19 晚；§11）**：`Objective` 及 term 类不再顶层暴露；公共用户经
  `analysis.getObjective()` 使用目标，合成项用 `addGaussianConstraint` 与新增
  `addQuadraticPenalty(indices, center, weight=1.0, name="")`（`ObjectiveBindings.cu` 内
  `QuadraticPenaltyTerm` 同解析公式，无需 term 类）；`ctpwa._internal.Objective` 等仅供
  测试/高级。`test_phase4_objective.py` 新增 `test_public_objective_via_analysis_only`
  （17 tests）。绑定类别名/签名/keep_alive 语义不变。
- **nvcc/pybind11 兼容**：`ObjectiveBindings.cu` 的 `__init__` 手工走
  `initimpl::construct`（`pybind11::init(factory lambda)` 在 nvcc 13.x + torch 自带 pybind11
  3.0.1 下触发 `initimpl::factory` 偏特化二义性；g++ 正常、nvcc 失败），Python 签名/默认值/
  继承行为不变；`ObjectiveEvaluation` 支持属性与 dict 风格（`__getitem__`/`keys`/
  `__contains__`/`to_dict`）。
- **绑定入口**：`ToyMCBindings` 需在既有类型与 `analysis` 注册之后调用；`bind_objective` 需在
  `analysis` 类型已注册之后调用（当前 `main.cu` 在 `bind_ctpwa` 末尾顺序调用 `bind_toymc(m)`、
  `ctpwa::bind_objective(m)`）。

### 3.5 `example/fit.py` 集成（P4.1/P4.4/P4.5）

- **公共 API 精简（2026-12-19 晚；§11；2026-12-20 更名 `dev`）**：`example/fit.py` 的
  `ctpwa.DeviceManager()` 已改为 `ctpwa.dev()`（f16697d 时曾名 `devicemanager`，`43da714`
  更名 `dev`）；目标接口公共用法仍为 `analysis.getObjective()`（或注入任意实现
  `value`/`gradient`/`hessian` 与 `nParams`/`nNuisanceParams` 元信息的对象；`fit.py` 本身不在
  顶层暴露类）。默认目标对象来自 `analysis.getObjective()`，其类 `Objective` 仅位于
  `ctpwa._internal`，不影响 `UnifiedPWAOptimizer(objective=...)` 的可注入性。
- **`UnifiedPWAOptimizer(..., objective=None)`**：
  - 显式 `objective=` 优先；否则 `analysis.getObjective()`（若提供）；旧 analysis/测试桩无
    `getObjective` 时退回 `_LegacyAnalysisObjective(ana)`（只把旧 `getNLL`/`getHessian` 包装成
    `value`/`gradient`/`hessian`，供 `tests/test_reparam.py` 等桩导入；静态测试保证它是全文件
    唯一调用 `getNLL`/`getHessian` 的位置）；
  - 构造校验：必须实现可调用 `value`/`gradient`/`hessian`；`nParams` 必须等于模型参数数
    `2*nCoup+nRes`；`nNuisanceParams` 必须为 0，否则 `ValueError`，消息含 `nNuisanceParams=…`
    与 "F1"（nuisance/profile 拟合留 F1）；支持属性或零参方法读取只读元信息；
  - `self.analysis` 保留用于非目标查询（份额/效率/参数名/写结果等）。
- **目标求值路径**：
  - `_objective_value(params)` → `objective.value(params)` 规整为 float64 标量（保留图）；
  - `_objective_value_grad(params)` → 确保参数可导（原本 `requires_grad=False` 时
    `detach().clone().requires_grad_(True)`）→ `objective.value(p)`；若 `value` 保留图则
    `torch.autograd.grad`，否则**回退 `objective.gradient(p)`**（`test_fit_driver_detached_value_uses_analytic_gradient`
    验证）；梯度 detach 为 `[nParams]`；
  - `_objective_hessian(params)` → `objective.hessian(params)` 校验 `[n,n]`；
  - 调用点：`compute_loss_and_grad`、reparam 闭包（`nll = self._objective_value(p)`，`loss.backward()`）、
    `optimize_single_run` 的最终 NLL/梯度/Hessian、`polish_damped_newton`（`fg`/H）、
    `_get_hessian_cached`、`report_bound_margins`（边界诊断梯度）、`optimize_reduced`
    （`nll`/`nll_new` 与参数误差/分支比误差输入）、`--ff-only` 的 `_nll_ff`/`_hess_ff`。
  - **静态守护**：`test_fit_py_target_calls_go_through_objective_static` 用 AST 断言
    `getNLL`/`getHessian` 只出现在 `_LegacyAnalysisObjective` 内、不存在
    `*.analysis.getNLL/getHessian` 调用、`UnifiedPWAOptimizer` 通过 `self.objective.{value,gradient,hessian}`
    求值、`__init__` 含默认 `None` 的 `objective` 参数、`_resolve_objective` 含 `getObjective`
    与 `nNuisanceParams`。
- **拟合层项不进 Objective**：`amp_lambda` 幅度罚项仍在优化 loss 中（参考波 idx0 不计；仅进
  优化 loss，报告仍用真实 NLL；`_reduce_refit` 的 `lam_pen` 同理）；固定参考坐标（0 与
  `n_coupling_free`）的梯度清零/投影/边界策略保持原行为。
- **三种 optimizer 路径**：`reparam`/`lbfgs`/`projected` 均由 `test_fit_driver_all_optimizer_kinds_use_objective`
  在 `_GuardedAnalysis`（`getNLL`/`getHessian` 一被调用就抛错）下运行 2 步，断言无直接目标调用、
  返回 NLL/Hessian 与 `objective` 一致、`_fit_plan()` 未变。
- **合成目标驱动**：`test_fit_driver_synthetic_objective_only`（`include_nll=False` + 对角二次型）
  验证 value/gradient/Hessian 解析一致、优化 15 步后目标 < 0.5×初值、终态 Hessian 来自该
  Objective、计划未变；`test_fit_driver_polish_first_step_exact` 验证 `polish_damped_newton`
  首个 LM 步参数/目标值与解析预期一致（`n_hess=2`、`n_evals=2`）；`test_fit_driver_mixed_nll_plus_constraints`
  验证 NLL+高斯约束混合目标只经 Objective 驱动。

### 3.6 分层：`∂A/∂θ` 归 runtime、NLL 导数归 Objective（P4.2）

- `Objective`/`LikelihoodTerm` 只定义目标参数（`params`）上的标量值/一阶/二阶导数；**不暴露
  振幅导数或 ∂A/∂θ**。`∂A/∂θ` 仍由 `AmplitudeRuntime`（内部/不稳定测试 API，`amplitudeDerivatives`
  等）提供；`AmpEvaluator` 公共窄接口仍只有 `intensity`。
- 静态守护（`test_objective_layering_static`）：
  - `include/fit/Objective.h` 与 `src/fit/Objective.cu` 不含 `Analysis`/`analysis`/`AmpGen`/
    `AmpCalc`/`AmpProgram`/`AmpEvaluator`/`AmplitudeRuntime`/`Runtime`/`runtime`/`DecayInfo`/
    `Initialize`/`amplitudeDerivatives`/`computeResonanceGradient`/`dA`/`dθ`/`∂A`；只 include
    torch 与标准库（不含 `app/`、`Analysis`、`AmpGen`、`AmpCalc`、`Runtime`、`runtime/`、
    `Info.cuh`、`Config`）；
  - `AnalysisObjective.h/.cu` 不含 `Initialize`/`RuntimeBuilder`/`AmpProgram`/`AmpGen`/`AmpCalc`/
    `DecayInfo`/`amplitudeDerivatives`/`computeResonanceGradient`；
  - Python 侧：`AmplitudeRuntime.amplitudeDerivatives` 存在；`AmpEvaluator` 不暴露
    `amplitudeDerivatives`；`Objective` 不暴露 `amplitudeDerivatives`/`computeResonanceGradient`/
    `getAmplitudeDerivatives`。
- 保留既有 `analysis.getNLL`/`getHessian`（含其内部 runtime/θ/A 同步与缓存语义）作为兼容 API；
  `Objective` 只是在目标参数层对它们做统一包装/组合，不重新定义 NLL 公式或振幅求值。

### 3.7 兼容性边界（P4.5）

- **公开 API 不变**：`analysis.getNLL`/`getHessian`/`getParamNames`/`getNVector`/`getNFreeTheta`/
  `getNParams`/`writeResult` 等签名与语义不变；`fit.py` 的 CLI/输出/ROOT 输出不变（只加
  `objective=None` 可选参数）。
- **turn-17 兼容性说明**：
  - `Objective.paramNames` 的**顺序修正**属于对初版新 API 的 bug 修复：由错误的
    `[Re0, Im0, Re1, Im1, ...]` 改为与真实布局一致的 `[全部 Re | 全部 Im | θ]`；长度仍 =
    `nParams`。`analysis.getParamNames()` 公共行为/顺序**不变**（仍 `nVector+nTheta` 个名字、
    `c0.., θ..`）；`getNLL`/`getHessian`/参数向量布局不变。依赖初版错误 `Objective.paramNames`
    顺序的代码（若有）需按真实布局调整；本仓库内初版测试 `_full_model_names` 已同步修正。
  - Python 生命周期 `keep_alive` 只改变“Objective 持住 analysis”的引用关系，不改变数值/参数/
    输出；C++ `AnalysisModelBackend` 仍非 owning；`analysis_get_objective` 仍每次新建 Objective。
  - turn-17 未改 NLL/梯度/Hessian/振幅/ROOT 输出语义；初版数值回归与兼容断言继续有效
    （见下方数值证据）。
- **目标数值不变**：`analysis.getObjective()` 默认只有 `nll` term；`value` 直接调
  `getNLL`，`hessian` 直接调 `getHessian`，`gradient` 是对独立叶子 `getNLL` 的 autograd（与旧
  `fit.py` 的 `getNLL`+autograd 同源）。测试断言（`_assert_close` 默认 `rtol=1e-10`；
  CPU：NLL `atol=1e-10`，grad/hessian `atol=1e-9`；GPU：NLL `atol=1e-6`、其余默认
  `atol=1e-6/rtol=1e-7`）：
  - `test_objective_baseline_matches_analysis[simple,eff2]`：`obj.value == getNLL`、
    `obj.gradient == autograd`、`obj.hessian == getHessian`、`valueAndGrad`/`evaluate` 一致，
    且求值后 `getNLL`/`getHessian`/参数名/`_fit_plan()` 不变；
  - `test_fit_driver_default_objective_matches_baseline`：默认 objective 的 NLL/grad/Hessian 与
    旧路径一致；`optimize_single_run` 的 `final_nll`/`hessian_full` 与 objective 一致；
  - `test_objective_module_constructor_and_vspace`：`ctpwa._internal.Objective(ana)`（原
    `ctpwa.Objective`）在 VSPACE 下与基线一致；
  - `test_write_result_compatible_before_after_objective`：Objective 求值/加项前后 `writeResult`
    的 ROOT 键集合与 `interference_rec`/`interference_gen`/`integrals` 在容差内不变；
  - `test_mixed_objective_does_not_change_analysis_or_plan`：NLL+约束混合目标后
    `getNLL`/`getHessian`/参数名/`_fit_plan()` 不变。
  - **数值逐位/实测差（初版证据；turn-17 未改 NLL/Hessian 语义）**：fit 默认路径 **NLL 逐位
    相同、Hessian 逐位相同、grad 最大差 6.4e-12**（另一次测得 7.96e-13）；C++ `Objective.gradient`
    vs Python autograd 最大差 **1.73e-11**；ROOT `writeResult` 键/干涉矩阵/`integrals` 前后一致
    （测试断言）。上述测试容差断言仍保留（CPU NLL `atol=1e-10` 等）。
- **turn-17 新增回归**：`test_phase4_objective.py` 从 12 → **16 tests**：多耦合 paramNames 顺序/
  坐标映射参数化（with_trans/eff2/constraints_free，+3）与 Python keep_alive/refcount/weakref
  生命周期（+1）；`test_phase4_fit_driver.py` 保持 11 tests；Phase 4 合计 **27 passed**
  （`test_phase4_objective.py` 16 + `test_phase4_fit_driver.py` 11；最终构建/GPU 数字见 §10.6）。
- **公共 API 精简新增回归（2026-12-19 晚；§11）**：`test_phase4_objective.py` 16 → **17 tests**
  （新增 `test_public_objective_via_analysis_only`：`ana.getObjective(include_nll=False)` +
  `addGaussianConstraint`/`addQuadraticPenalty` 的 value/gradient/Hessian 与解析预期一致；
  `TermNames` 为 `["g0","q1"]`；默认 `getObjective()` 仍含 NLL）；`test_phase4_fit_driver.py`
  保持 11 tests；Phase 4 合计 **28 passed**（17+11）。`Objective`/term 类仅在 `_internal`
  的断言纳入 `test_phase4_objective.py::test_objective_layering_static`；CPU 定向/全量、GPU/
  golden/A-B 已回填（最终 CPU 全量 `api_cpu_full_final.log` 890/0/63/1，734.00 s）。
- **`fit.py` 旧桩兼容**：`tests/test_reparam.py` 等无 `getObjective` 的桩走
  `_LegacyAnalysisObjective`；`test_fit_driver_legacy_adapter_and_default_getObjective` 验证默认
  `getObjective` 与旧适配器两条路径的 NLL/grad/Hessian 与基线一致。
- **写出/计划不变**：`fit.py` 的拟合结果写出、ROOT 对象/键/参数名未改；Objective 不重建
  runtime/model（`_fit_plan()` 前后一致；离线 `make_analysis` 缓存实例共享同一 analysis，
  `analysis_get_objective` 每次新 Objective）。

## 4. 验证证据

> 证据日志位于 `build/`（ignored）。**本节 §4.1–§4.5 保留初版（代码 `739340e` / 文档
> `0dc4a4c`）的最终门禁归档**：19/23 tests、CPU 全量 883/0/63/1、GPU 13 批 858/10/1 等效、
> golden/fingerprint/A-B、兼容 49/7 与扩展 185/1/1 等。**turn-17 复审修复后的最终证据见 §10.6**
> （CPU 全量 `rev_cpu_full_final2.log` 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效、
> golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS 42.6 s；提交 `458fa2c`）。未重跑项
> 明确写“未重跑”，不引用旧日志充当新证据。

### 4.1 构建信息

- **CPU 最终构建**：`_cpu.so` 2026-12-19 15:19 生成（`build/p34_cpu_build5.log`；含
  `PhaseSpaceSource.cu` 的 flat 可行性保护）；`build_info()`：`git_revision=e981103-dirty`、
  `build_time=2026-12-19T07:18:32Z`、`backend=cpu`、`precision=double`、`has_cuda=False`。
  构建时工作树内容 = 代码/测试提交 `739340e`。
  15:07 的 `build/p34_cpu_build4.log`（`build_time=2026-12-19T07:07:29Z`）为中间构建，
  已含全部 Phase 3/4 源/绑定但不含 15:12 的 `PhaseSpaceSource.cu` 编辑。
  **构建时序注意**：`src/io/PhaseSpaceSource.cu` mtime 为 15:12:42、
  `tests/test_phase3_toymc.py` mtime 为 15:14:48，均晚于 build4（15:07）与
  `p34_phase3_test2.log`（15:09）；因此 15:09 的 19 passed/88.72 s 是**编辑前构建**的归档
  记录；最终构建下 Phase 3 19 tests 已在最终 CPU 全量（883/0/63/1）与 GPU 新批
  （19 passed/269.39 s）中全过。
- **CUDA 最终构建**：`CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 python3
  setup.py build_ext --inplace` → **RC=0**（`build/p34_cuda_build1.log`）；`_cuda.so`
  27,603,120 B，2026-12-19 15:17，`git_revision=e981103-dirty`、
  `build_time=2026-12-19T07:13:27Z`。
- 版本口径：不升 `__version__`（当前 `0.3.30`）；以 **"M2 Phase 3/4（2026-12-19）"** 归档。
- 初版代码/测试提交 **`739340e`**（30 files，+6669 / -213）、初版文档提交 **`0dc4a4c`**
  （本文件已纳入跟踪）；turn-17 复审修复提交 **`458fa2c`**（14 files，+760 / -81；见 §10.6）。

### 4.2 Phase 3/4 专项（已归档；最终构建/GPU 复核见下）

- **Phase 3 专项**：`tests/test_phase3_toymc.py` → **19 passed / 88.72 s**
  （`build/p34_phase3_test2.log`；15:09）。最慢：`test_toymc_parameterization_matches_runtime_and_analysis[FREEPARAMS]`
  31.45 s、`[VSPACE]` 27.26 s、`test_toymc_vspace_and_freeparams_same_physics_counts` 7.83 s、
  `test_tgen_vs_genbod_weight_and_distribution_consistency` 5.33 s、`test_analysis_generate_mc_matches_independent_toymc[constraints]`
  4.01 s、`test_toymc_constructor_forms_and_generate_options` 3.22 s。该次为编辑前构建归档
  （见 §4.1 时序注意）；最终构建下 19 tests 在 CPU 全量与 GPU 新批中全过。
- **Phase 4 专项**：`tests/test_phase4_objective.py`（12）+ `tests/test_phase4_fit_driver.py`（11）
  → **23 passed / 8.62 s**（`build/p34_phase4_test2.log`；15:12；`p34_phase4_test1.log` 亦 23 passed/8.90 s）。
  逐用例清单见 §5/§6 对照表。GPU 首跑 2 个测试侧问题修复后（`test_phase4_objective.py`
  15:32）CPU 复核 **23 passed / 8.42 s**（`test_phase4_objective.py` 单独 **12 passed /
  3.53 s**）；GPU 重跑 **23 passed / 34.35 s**（`build/p34_gpu_part2.log`）；新批整批重跑见
  §4.3。
- **C++ host（最终，已确认）**：`bash tests/cpu_backend/build_and_run.sh` → **RC=0**
  （`build/p34_cpp_host.log`，486 行）：`test_rejection_sampler` 扩展全部通过（legacy 5 组 +
  `base_weights`/Imax/trials 6–9 组）；`test_fit_execution_plan` all passed（含 19 regions/
  batch_api/2–3 卡/fake skip）；`test_fit_workspace_bytes` **142 checks**；
  `test_model_host_only` checks=11975 failures=0（34 golden）；`test_phsp_chunk` **26**、
  `test_result_writer`、`test_event_counts`、`test_output_window`、`test_decay_desc`、
  `test_backend`（`[cpu-backend] ALL PASSED`，含 `[11] AllocLedger live_bytes/peak_live_bytes`）、
  `test_dev_buffer`、`test_perm_topology` 全过。**C++ Objective 专项未入库**（Objective 专项走
  Python 测试；C++ 原型仅临时验证，不归档）。
- **Phase 4 兼容回归**（Phase 4 agent 在 build4/15:07 上定向；最终 build5 全量覆盖）：
  `test_reparam.py test_endtoend.py test_efficiency.py test_matrix_errors.py test_fit_mode.py
  test_write_leaves_state.py test_write_result_robustness.py test_phsp_weights_write.py
  test_data_weights_write.py` → **49 passed / 7 skipped（92.32 s）**。
- **Phase 4 扩展回归**（同上）：`test_numerical.py test_architecture_boundaries.py
  test_m2_boundaries.py test_parameter_plan.py test_m2_write_interf.py test_cpu_api.py` →
  **185 passed / 1 skipped / 1 xfailed（155.54 s）**。

### 4.3 兼容与既有回归、GPU 13 批、golden/fingerprint/A-B（最终证据）

- **CPU 全量（最终测试文件，干净环境）**：`build/p34_cpu_full_final2.log` → **883 passed /
  0 failed / 63 skipped / 1 xfailed in 709.90 s（11:49）**，`CPU_FULL_RC=0`（`947 collected`；
  既有 xfailed 为 `test_nll_finite_with_deep_trans`，不计入 passed；较 Phase 2C v2.2
  841/0/63/0 为 **+42 passed** = 新增 Phase 3 19 + Phase 4 23，skip 63 与 xfailed 1 不变；
  本轮未新增 skip/xfail）。该次全量覆盖**修复后的** `test_phase4_objective.py` +
  `test_phase4_fit_driver.py` 与最终 Phase 3 测试。
  **首次干净全量**：`build/p34_cpu_full_final.log` → 883 passed / 0 failed / 63 skipped /
  1 xfailed（781.52 s / 13:01），含修复前 Phase 4 测试（CPU 断言等价）；修复后
  `test_phase4_objective.py` CPU **12 passed / 3.53 s**、Phase 4 两文件 **23 passed /
  8.42 s** 亦单独复核。两次结果一致。
  **历史说明（15:07 全量已废弃）**：2026-12-19 15:13–15:16 的 `build/p34_cpu_full.log` 在并发
  环境（同时运行 CUDA 构建与 `build_and_run.sh`）下于 22% 处出现 3 个 F，按测试顺序映射为
  `tests/test_cpu_numerics.py` 的 `test_bkg_sign_in_coupling_hessian` /
  `test_phsp_weights_nll_grad_hessian` / `test_data_weights_nll_grad_hessian`。lead 判定为
  **已知 CPU FD/线程抖动**并废弃该次日志；docs 侧复核：3 tests 单独跑 **3 passed**（8.95 s）、
  整文件 **15 passed**（16.84 s）、其前缀全部文件（test_all_configs → test_cpu_numerics，
  168 tests）**161 passed / 7 skipped / 0 failed**（48.75 s），未复现；最终
  `p34_cpu_full_final2.log` 已 **883 passed / 0 failed**。该次日志不作为通过证据。
- **Phase 3/4 涉及的既有测试与兼容回归**：CPU 全量 883/0/63/1 覆盖 `test_mc*.py`/
  `test_sampling_math.py`/`test_toymc_state.py`/`test_m2_state_protocol.py`/`test_efficiency.py`/
  `test_matrix_errors.py`/`test_fit_mode.py`/`test_reparam.py`/`test_endtoend.py` 等；另定向：
  - Phase 4 兼容（build4/15:07 定向，最终 build5 全量覆盖）：`test_reparam.py test_endtoend.py
    test_efficiency.py test_matrix_errors.py test_fit_mode.py test_write_leaves_state.py
    test_write_result_robustness.py test_phsp_weights_write.py test_data_weights_write.py` →
    **49 passed / 7 skipped（92.32 s）**；
  - Phase 4 扩展：`test_numerical.py test_architecture_boundaries.py test_m2_boundaries.py
    test_parameter_plan.py test_m2_write_interf.py test_cpu_api.py` → **185 passed / 1 skipped /
    1 xfailed（155.54 s）**。
- **GPU 13 批（CUDA build 15:17；RTX 5060 单卡；全部 RC=0）**：
  - `build/p34_gpu_part1.log`：M1 基线/状态 **92 passed / 1 skipped（108.24 s）**；Phase2C
    计划/账本 **33 passed（137.68 s）**；M2 运行期 **135 passed（262.70 s）**；M2 状态/写结果
    **58 passed（266.35 s）**；
  - `build/p34_gpu_part2.log`：Phase 4 两文件（修复后重跑）**23 passed（34.35 s）**；数值核心
    **48 passed / 1 xfailed（72.08 s）**；精度档 **12 passed / 2 skipped（44.92 s）**；
    份额·矩阵·写出 **45 passed / 3 skipped（216.81 s）**；模型/约束 **38 passed（52.06 s）**；
    插值/嵌套 **5 passed（26.30 s）**；phsp/干涉 **22 passed（153.85 s）**；
  - `build/p34_gpu_part3.log`：端到端/其它 **99 passed / 4 skipped（156.13 s）**；M1 模型/计划
    **229 passed（251.80 s）**；
  - `build/p34_phase3_gpu.log`：新批 Phase 3 `test_phase3_toymc.py` **19 passed（269.39 s）**
    （`[FREEPARAMS]` 91.70 s、`[VSPACE]` 83.48 s 等；含 GPU 兼容包装 vs 独立 ToyMC 同事件率
    与 TGen 统计断言）；
  - `build/p34_gpu_p34_batch.log`：新批“Phase 3/4 ToyMC/Objective”整批单会话重跑 →
    **42 passed / 285.56 s（4:45），rc=0**（Phase 3 19 + Phase 4 23）；同文件第二段
    `test_p2c_allocation_audit.py` GPU **5 skipped（0.02 s，rc=0；CPU-only 审计）**；
  - **汇总**：最终 13 批（12 旧批 + 新批 42）**858 passed / 10 skipped / 1 xfailed**；
    若把 GPU 上 CPU-only 的 allocation audit 5 skipped 一并计入则 **858/15/1**（与 v2.2 12 批
    **816/15/1** 口径可比）；执行累计（含 part2 重复 Phase 4 23）**881 passed / 10 skipped /
    1 xfailed**（`p34_phase3_gpu.log` 的 Phase 3 19 另一次运行亦通过）。
  - **GPU 兼容/首跑记录**：`build/p34_phase3_gpu_compat.log` → `test_mc.py`+`test_mc_amplitude.py`+
    `test_sampling_math.py`+`test_toymc_state.py`+`test_device_leak.py` **37 passed / 4 skipped /
    67.92 s**（`test_toymc_state.py` 为 `pytestmark = cpu_only`，CUDA 构建整体 skip）；
    `build/p34_phase3_gpu_mc_compat2.log` → `test_m2_state_protocol.py`（generateMC 状态）+
    `test_p2c_hardening.py::test_batch_api_chunking_equivalence_and_generate_mc` +
    `test_efficiency.py` **17 passed / 92.03 s**；`build/p34_phase4_gpu.log`（首跑）**2 failed /
    21 passed / 36.66 s**（① `test_synthetic_terms_only_and_replacement` 的 `q_grad_expected()`
    中 `idx_t` 建在 CPU 而 `g`/`w_t` 在 CUDA，`index_add_` 设备不匹配；②
    `test_objective_gradient_matches_fd` 在固定参考耦合 `[0]` 上 FD 步长 `h=1e-5` 在 GPU
    hybrid 精度下噪声放大：AD=0.12492、FD=0.13996、rel=0.107，CPU 通过；两处均属测试侧问题、
    非 Objective 解析梯度错误）。`tests/test_phase4_objective.py` 15:32 修复（`idx_t` 用
    `device=dev`；固定参考只断言 AD≈合成项解析梯度、自由 θ 按后端选 `h=1e-5/3e-3` 与
    `tol=1e-4/1e-2`），修复后 CPU 12 passed/3.53 s、GPU part2 重跑 23 passed/34.35 s。
- **GPU golden**：`capture_static_model_baseline.py --check --out baselines/static_model_baseline.json
  --configs simple,custom,constraints_fix,hess_mult`（cwd=tests）→ **CHECK OK: 4 configs match**，
  `golden_rc=0`（`build/p34_gpu_evidence2.log`；build_time `2026-12-19T07:13:27Z`）。首次
  `build/p34_gpu_evidence.log`/`p34_gpu_fp.json` 因 cwd 错误（找不到 baseline / 数据文件）无效，
  不作为证据。
- **GPU fingerprint**：`ab_fingerprint.py --out ../build/p34_gpu_fp2.json` + compare vs
  `build/p2c_v22_gpu_fp.json`（cwd=tests）→ **7/7 配置一致、0 坏点**（nll ≤6.821e-13、
  grad ≤3.638e-12、hess ≤8.768e-10；`build/p34_gpu_evidence2.log`、`build/p34_gpu_fp2.json`；
  `cmp_rc=0`）。
- **CPU A/B**：`scripts/ab_m1_parent_vs_head.py --head-note "phase3-4 final (build5 cpu)"` →
  **overall PASS（expected differences only）**，`unexpected_problems: none`，42.4 s
  （`build/p34_ab.log`；fresh 产物 `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/`
  已恢复旧基线未改）。
- **兼容数值差（最终证据）**：fit 默认路径 **NLL 逐位相同、Hessian 逐位相同、grad 最大差
  6.4e-12**（另一次 7.96e-13）；C++ `Objective.gradient` vs Python autograd 最大差 **1.73e-11**；
  ROOT `writeResult` 键/干涉矩阵/`integrals` 前后一致（测试断言）。

### 4.4 未运行/未重跑项与覆盖边界（不夸大）

- **真实多卡 GPU/集群（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
  `c2a761a`）；全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed（1:37:27，B_RC=0；
  总 954）**、`multigpu_parity.py`/`multigpu_results.py` PASS；详见 §12。
- **大样本性能基线（G0）、原生 float `.so`、CUDA alloc ledger 构建、`test_memory_monitor`
  （~40 GB）、GPU benchmark、GPU A-B、统一脚本新接入的集群端到端复验**：沿用 Phase 2C 的未跑项，
  Phase 3/4 未改变其状态，不写成已完成（本次多卡轮仅全量 pytest + parity/results，未做 G0
  大样本/GPU benchmark/GPU A-B）。
- **golden / fingerprint / A-B（本轮已重跑）**：GPU golden 4 配置 CHECK OK、GPU fingerprint
  7/7 一致 0 坏点、CPU A/B PASS（expected differences only）；详见 §4.3。首次 GPU golden/
  fingerprint 尝试（`p34_gpu_evidence.log`/`p34_gpu_fp.json`）因 cwd 错误无效，不作为证据。
- **GPU 覆盖边界**：`test_cpu_*` 为 CPU-only；GPU 脚本外个别文件未在 GPU 跑（CPU 已覆盖）；
  Phase 3/4 新增批在 GPU 上的容差/统计口径与 CPU 不同（兼容包装 vs 独立 ToyMC 同事件率 >0.99；
  权重对比 1e-5/1e-7；TGen/GENBOD 仅统计/权重语义）；`test_p2c_allocation_audit.py` 在 GPU
  构建下 5 skipped（CPU-only 审计），`test_toymc_state.py` 4 skipped（`cpu_only`）；
  `test_phase4_objective.py` 的固定参考坐标 FD 改为解析断言、自由 θ 按后端选步长/容差
  （测试侧修复，非放宽 Objective 语义）。
- **Python 扩展点未覆盖**：`PhaseSpaceSource`/`LikelihoodTerm`/`ModelObjectiveBackend` 无
  trampoline，自定义子类不支持；仅测试内建实现。
- **nuisance/profile 拟合未实现（F1）**：仅目标布局/约束项/解析导数已验证；`fit.py` 不支持
  `nNuisanceParams != 0`；条件似然真实物理公式未实现。

### 4.5 日志索引（`build/`，ignored）

| 文件 | 内容 |
|---|---|
| `build/p34_cpu_build4.log` | 15:07 中间 CPU 构建（RC=0；含全部 Phase 3/4 源/绑定，但不含 15:12 `PhaseSpaceSource.cu` 编辑） |
| `build/p34_cpu_build5.log` | 15:18–15:19 最终 CPU 构建（copy `_cpu.so`；`build_time=2026-12-19T07:18:32Z`；含 flat 可行性保护） |
| `build/p34_cuda_build1.log` | 最终 CUDA 构建 **RC=0**（`_cuda.so` 27,603,120 B，15:17，`build_time=2026-12-19T07:13:27Z`） |
| `build/p34_phase3_test2.log` | Phase 3 专项 `test_phase3_toymc.py` 19 passed / 88.72 s（15:09；**编辑前构建归档**；最终 CPU 全量与 GPU 新批均含本组全过） |
| `build/p34_phase4_test2.log` | Phase 4 专项 `test_phase4_objective.py`+`test_phase4_fit_driver.py` 23 passed / 8.62 s（15:12） |
| `build/p34_cpp_host.log` | `tests/cpu_backend/build_and_run.sh` **RC=0**（486 行；扩展 `test_rejection_sampler` 6–9 组通过、142 workspace checks、11975/0 纯 host 等） |
| `build/p34_cpu_full.log` | 15:13–15:16 CPU 全量（并发环境 3 F，**已废弃**；见 §4.3 历史说明） |
| `build/p34_cpu_full_final.log` | 首次干净 CPU 全量：**883 passed / 0 failed / 63 skipped / 1 xfailed（781.52 s）**；`CPU_FULL_RC=0`（含修复前 Phase 4 测试；修复后已单独复核） |
| `build/p34_cpu_full_final2.log` | **最终测试文件**（干净环境）CPU 全量：**883 passed / 0 failed / 63 skipped / 1 xfailed（709.90 s）**；`CPU_FULL_RC=0`（覆盖修复后 Phase 4 测试与最终 Phase 3 测试） |
| `build/p34_phase3_gpu.log` | GPU Phase 3 新批：**19 passed / 269.39 s** |
| `build/p34_phase3_gpu_compat.log` | GPU MC/amp/sampling/toymc_state/device_leak：**37 passed / 4 skipped / 67.92 s** |
| `build/p34_phase3_gpu_mc_compat2.log` | GPU m2_state_protocol（generateMC）+ p2c_hardening chunking + efficiency：**17 passed / 92.03 s** |
| `build/p34_phase4_gpu.log` | GPU Phase 4 首跑：**2 failed / 21 passed / 36.66 s**（2 个测试侧问题；`test_phase4_objective.py` 15:32 已修；修复后 part2 重跑 23 passed/34.35 s） |
| `build/p34_gpu_part1.log` | GPU 12 旧批之一：M1 基线/状态 **92 passed/1 skipped**；Phase2C **33 passed**；M2 运行期 **135 passed**；M2 状态/写结果 **58 passed** |
| `build/p34_gpu_part2.log` | GPU 12 旧批：Phase 4 重跑 **23 passed**；数值核心 **48 passed/1 xfailed**；精度档 **12 passed/2 skipped**；份额/矩阵/写出 **45 passed/3 skipped**；模型/约束 **38 passed**；插值/嵌套 **5 passed**；phsp/干涉 **22 passed** |
| `build/p34_gpu_part3.log` | GPU 12 旧批：端到端/其它 **99 passed/4 skipped**；M1 模型/计划 **229 passed** |
| `build/p34_gpu_p34_batch.log` | GPU 新批“Phase 3/4 ToyMC/Objective”整批单会话重跑：**42 passed / 285.56 s（rc=0）** + `test_p2c_allocation_audit.py` **5 skipped**（rc=0） |
| `build/p34_gpu_evidence2.log` / `build/p34_gpu_fp2.json` | GPU golden 4 配置 CHECK OK + fingerprint 7/7 一致 0 坏点（最终证据） |
| `build/p34_gpu_evidence.log` / `build/p34_gpu_fp.json` | 首次 GPU golden/fingerprint 尝试（cwd 错误，**无效**；仅历史） |
| `build/p34_ab.log` | CPU A/B：overall PASS（expected differences only），42.4 s；fresh 产物 `build/ab_m1_artifacts/` |
| `build/p34_phase3_test1.log` / `p34_phase4_test1.log` | 更早一次专项尝试（5 字节 / 23 passed 8.90 s；历史） |

**turn-17 复审修复日志（`rev_*` / `p34_t44_*`；最终证据，2026-12-19 晚）**

| 文件 | 内容 |
|---|---|
| `build/rev_cpu_build1.log` | 17:20 CPU 重建 **RC=0**（copy `_cpu.so`；`build_info`: `git_revision=0dc4a4c-dirty`、`build_time=2026-12-19T09:19:58Z`，构建时工作树=`458fa2c` 内容） |
| `build/rev_cuda_build1.log` | 17:25 CUDA 重建 **RC=0**（`_cuda.so` **27,640,800 B**；`build_time=2026-12-19T09:22:26Z`，`git_revision=0dc4a4c-dirty`） |
| `build/rev_cpp_host.log` | `tests/cpu_backend/build_and_run.sh` **RC=0**（`[cpu-backend] ALL PASSED`；`test_rejection_sampler` 含 10–11 组 all checks passed；fit_workspace 142；model_host 11975/0；execution plan all passed；phsp_chunk/result_writer/event_counts/output_window/decay_desc/perm_topology 全过） |
| `build/p34_t44_phase3_cpu.log` | Phase 3 `test_phase3_toymc.py` **20 passed / 83.45 s**（CPU 17:20 build；最终复核通过） |
| `tmp/phase4_task43_cpu_tests.log`（agent 日志） | Phase 4 `test_phase4_objective.py` 16 + `test_phase4_fit_driver.py` 11 = **27 passed / 10.58 s**（最终 CPU/GPU 复核 27 通过，见 `rev_phase4_gpu.log`） |
| `build/rev_runtime_guard_test.log` | `test_runtime_context_construction_failure_releases_ampcalc` **1 passed / 1.26 s**（失败构造台账 peak=507,880B、live=0、allocs=3/frees=3；正常 evaluator 后 live=0） |
| `build/rev_lead_cpu1.log` | `test_p2c_allocation_audit.py`（6）+ `test_runtime_boundaries.py`（33）= **39 passed / 16.60 s** |
| `build/p34_t44_boundaries_cpu.log` | `test_runtime_boundaries.py` + `test_architecture_boundaries.py` + `test_m2_boundaries.py` = **62 passed / 12.71 s** |
| `build/p34_t44_mc_compat_cpu.log` / `p34_t44_mc_compat2_cpu.log` | MC/amp/sampling 等兼容回归：**23 passed / 9 skipped / 7.09 s**；**2 passed / 4.94 s** |
| `build/rev_cpu_full_final.log` | **首轮 CPU 全量（并发环境，已弃用）**：2 failed / 887 passed / 63 skipped / 1 xfailed，717.33 s（RC=1）；2 F 为 `test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]` 与 `test_numerical.py::test_hessian_fd_report_mult_factor`（Hessian FD 容差；并发抖动） |
| `build/rev_fd_flake_rerun.log` | 上述两例空闲单独重跑：**2 passed / 3.66 s**（确认并发/已知 FD 抖动，非本轮改动引入） |
| `build/rev_cpu_full_final2.log` | 无并发干净 CPU 全量：**889 passed / 0 failed / 63 skipped / 1 xfailed（685.16 s / 11:25），`CPU_FULL_RC=0`** |
| `build/rev_phase3_gpu.log` | Phase 3 GPU：**20 passed / 253.66 s**（FREEPARAMS 87.83 s、VSPACE 75.89 s 等） |
| `build/rev_phase4_gpu.log` | Phase 4 GPU：**27 passed / 41.82 s** |
| `build/rev_phase3_gpu_compat.log` / `rev_phase3_gpu_mc_compat2.log` | GPU 兼容：**37 passed / 4 skipped / 67.35 s**；**2 passed / 21.55 s** |
| `build/rev_gpu_part1/2/3.log`、`build/rev_gpu_p34_batch.log` | GPU 13 批：`part1` M1 基线/状态 92+1skip、Phase2C 33、M2 运行期 135、M2 状态/写结果 58；`part2` 48+1xfail/12+2skip/45+3skip/38/5/22；`part3` 99+4skip/229；新批 **47 passed/266.90 s**；等效 **863/10/1** |
| `build/rev_gpu_evidence.log` / `build/rev_gpu_fp.json` | GPU golden **CHECK OK: 4 configs match**（golden_rc=0）；fingerprint vs `p34_gpu_fp2.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤9.040e-10；cmp_rc=0） |
| `build/rev_ab.log` | CPU clean-parent A/B：**overall PASS (expected differences only)**，unexpected none，42.6 s；fresh `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 已恢复旧基线 |
| `build/rev_fd_flake_rerun.log` | 首轮并发 2 F 两例空闲单跑 **2 passed / 3.66 s** |
| `build/rev_lead_cpu1.log` | audit 6 + `test_runtime_boundaries` 33 = **39 passed / 16.60 s** |

### 4.6 真实多卡/集群验证日志索引（2026-12-20；2×A100-40GB；job 1216779/1231296）

| 文件 | 内容 |
|---|---|
| `m1_mgpu_1216779.out`、`job_m1_mgpu.sh` | 作业 **1216779**（Slurm `gpupwa` 分区，`--gres=gpu:a100:2`、`--qos=pwadedicate`；CUDA sm_80；2×A100-40GB，`device_count=2`/`numDevices=2`）：构建 + `multigpu_parity.py` + `multigpu_results.py` + 首轮全量 pytest（修复前 **887 passed / 65 skipped / 1 xfailed / 1 failed**；19 文件多卡子集 **258 passed / 1 failed**） |
| `m1_verify_1231296.out`、`job_m1_verify2.sh` | 作业 **1231296**（修复后）：定向 `test_p2c_hardening.py + test_p2c_execution_plan.py` **33 passed（6:02）**；全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed，1:37:27，B_RC=0**（总 954） |
| `build/mgpu_fix_cpu_targeted.log` | lead 本地单卡回归（CPU）：`test_p2c_hardening.py + test_p2c_execution_plan.py` **33 passed / 45.07 s** |
| `build/mgpu_fix_gpu_targeted.log` | lead 本地单卡回归（GPU RTX 5060，sm_120）：33 passed / 138.25 s；`multigpu_parity.py`/`multigpu_results.py` 单卡 skip rc=0 |

> 集群作业日志（`m1_mgpu_1216779.out`、`m1_verify_1231296.out` 等）与 `job_m1_*.sh` 位于集群
> 侧提交/工作目录，本仓库不跟踪；数值与结论由 lead 在任务说明/消息中归档（见 §12）。

## 5. P3.1–P3.6 与 Gate G3 逐项对照

| 条目 | 计划要求 | 实现（文件/要点） | 测试 | 证据状态 | 残余边界 |
|---|---|---|---|---|---|
| P3.1 | `PhaseSpaceSource`/`PhaseSpaceBatch`：`momenta`/`base_weights`/`final_state_order`/`frame`；统一权重公式和 RNG/seed 语义 | `include/io/PhaseSpaceSource.h`（`PhaseSpaceBatch::validate`、`ReferenceFrame`、`FinalStateOrder`、`PhaseSpaceSource`、**turn-17 共享元数据 helper**）；`GenbodPhaseSpaceSource`（flat/weighted）；`RejectionSampler` 统一 `w_eff=base×I`、`generate_next` 批次来源、接受 RNG 连续、**turn-17 每批 expected order/frame 校验（仅 mother_rest）** | `test_genbod_source_batch_contract_and_stateful_rng`、`test_weighted_mode_weights_equal_base_weight_times_intensity`、`test_toymc_seed_reset_and_continuation_semantics`、`test_phase3_metadata_validation_wiring_static`；C++ `test_rejection_sampler` 6–11 组 | 初版 19 passed；**turn-17：Phase 3 CPU 20 passed/83.45 s、GPU 20 passed/253.66 s；C++ 10–11 组 all checks passed（`rev_cpp_host.log`）；最终 CPU 全量 889/0/63/1、GPU 新批 47/266.90 s** | 第一版非线程安全；Python 自定义 source 子类不支持；**仅支持 `mother_rest` 参考系**；`generate_flat` legacy 保留但不被 ToyMC 使用 |
| P3.2 | runtime 可由 `DecayInfo+ParameterPlan` 构建；ToyMC 持有自己 `AmpEvaluator`（独占 runtime）；仅 `intensity` 窄接口；复用最佳拟合参数须显式同 `ParameterizationSpec/ParameterPlan` | `ToyMC::Impl` 持 `unique_ptr<AmpEvaluator>`；`RuntimeBuilder(info, plan).makeEvaluator(spec)`；`intensity(momenta, params)` 校验 `2*nVector+nTheta`；`plan` 接受 None/int/Spec/Plan；不同 plan 构造报错 | `test_toymc_works_without_analysis_or_data_files`、`test_toymc_parameterization_matches_runtime_and_analysis[FREEPARAMS,VSPACE]`、`test_toymc_vspace_and_freeparams_same_physics_counts`、`test_toymc_constructor_forms_and_generate_options` | 初版 19 passed；turn-17 Phase 3 20 passed/83.45 s；最终 CPU/GPU 见 §10.6 | 参数复用仍需调用方显式提供同一 spec/plan（未持久化 plan 版本，计划 §9.6 仍开放）；ToyMC 单设备（n_gpus=1） |
| P3.3 | 内建 `PhaseSpaceGenerator` 作为 source；TGenPhaseSpace 适配器；`ToyMC` 不内部固定构造生成器 | `GenbodPhaseSpaceSource`（`PhaseSpaceGenerator` flat/weighted stateful RNG）；`TGenPhaseSpaceSource`（ROOT `TGenPhaseSpace`、`Generate()`→`base_weights`、`GetWtMax`、≤18、gRandom RAII、seed=0 映射、frame=`mother_rest`）；`ToyMC` 可注入任意 `PhaseSpaceSource`；**turn-17 修 TGen `setSeed` 自比较测试（`b4` vs `b`，实现未改）** | `test_genbod_source_batch_contract_and_stateful_rng`、`test_tgen_source_weights_repro_and_grandom_restore`、`test_tgen_rejects_more_than_18_final_states`、`test_tgen_vs_genbod_weight_and_distribution_consistency`、`test_genbod_flat_unweighted_vs_weighted_distribution` | 初版 19 passed；turn-17 Phase 3 20 passed/83.45 s；TGen `weightMax=0.6393028545698538` 与 GENBOD 一致；最终 CPU/GPU 见 §10.6 | TGen ≤18；全局 `gRandom` 单线程；**frame 仅 `mother_rest`**；高末态 flat GENBOD 不可行（显式报错，建议 weighted/TGen）；GENBOD flat 每批 64 点 probe 开销 |
| P3.4 | 保留 `analysis.generateMC` 兼容包装；`writeMC` 仅依赖 event writer/最终态；提供独立 Python/C++ ToyMC 入口 | `ToyMC`（C++/Python）；`analysis.generateMC`→`ctpwa::generateMC(ToyMCContext)` 同一编排；`EventWriter::writeEventFile` 从 `PhaseSpaceGenerator::write` 抽取；`ToyMC.write`/模块级 `writeMC`/`analysis.writeMC` 三入口一致；`bind_toymc` | `test_phase3_public_bindings_exist`、`test_phase3_io_does_not_depend_on_analysis_or_data_reader`、`test_analysis_generate_mc_matches_independent_toymc[simple,constraints]`、`test_write_mc_outputs_compatible_with_old_analysis_write` | 初版 19 passed（含 DAT/ROOT uproot 逐项比对）；turn-17 Phase 3 20 passed/83.45 s；最终 CPU/GPU 见 §10.6 | `analysis.generateMC` 候选 seed 派生与 Phase 2C 不同（§1.3）；`analysis.generateMC` params 仍在后端设备；`writeMC` 扩展名判定仅 `.root`（其余按 DAT） |
| P3.5 | 测试不构造 analysis、不读 data/phsp/bkg；同一内建 generator/seed 逐事件一致；TGen 与 GENBOD 比较权重语义和统计分布、不要求逐事件相同 | `test_toymc_works_without_analysis_or_data_files`（缺 data 配置、analysis 抛错、ToyMC 可生成/强度/写出、不创建文件）；GENBOD vs legacy 逐事件；TGen vs GENBOD 权重分布/加权/无权重统计一致；**turn-17 加 metadata wiring 静态测试与 fake source 负例（非 mother_rest/order 不符/批次间不一致）** | 同左 + `test_tgen_vs_genbod_weight_and_distribution_consistency`、`test_phase3_metadata_validation_wiring_static`；C++ 第 10–11 组 | 初版 19 passed；turn-17 Phase 3 20 passed/83.45 s；最终 CPU/GPU 见 §10.6 | GPU 下兼容包装 vs 独立 ToyMC 只要求同事件率 >0.99；TGen/GENBOD 仅统计/权重语义验证；frame 仅 `mother_rest` |
| P3.6 | 测试 RNG 状态推进：不同 batch 不能重复同一 seed；TGen `gRandom` 状态由适配器管理或恢复 | `test_genbod_source_batch_contract_and_stateful_rng`（连续 next 不重复、setSeed 重放）；`test_tgen_source_weights_repro_and_grandom_restore`（swap/restore 计数、调用方 seed 不变、连续 next 推进、`setSeed` 重放、seed=0 固定映射、空批次不 swap；**turn-17 修 `b4` vs `b` 自比较**）；`test_toymc_seed_reset_and_continuation_semantics`（batch=30 抽 120 事件互不重复、`n_source_batches=4`）；C++ accept RNG 连续 | 同左 | 初版 19 passed；turn-17 Phase 3 20 passed/83.45 s；最终 CPU/GPU 见 §10.6 | TGen 全局 `gRandom` 不能防同进程其它线程并发使用；`base_seed`/`batch_counter` 仅诊断/重置，非逐批重播种 |

**Gate G3 对照**（计划 §5 Phase 3）：

| G3 条件 | 证据 | 状态 |
|---|---|---|
| 没有 analysis、没有 data/phsp 文件的进程中可完成一次 ToyMC | `test_toymc_works_without_analysis_or_data_files`（Data 指向不存在文件；反证 `ctpwa.analysis` 抛 RuntimeError；ToyMC 生成/强度/DAT+ROOT 写出；data 文件不存在） | 已确认（专项） |
| `base_weights` 语义正确 | 精确 `weights == base_weight * I`（GENBOD weighted/TGen/平权）；C++ 1-D 玩具 weighted/unweighted 均值 12/19 且显著偏离忽略 base weight 的 7/12；TGen/GENBOD 分布一致 | 已确认（专项 + C++ host） |
| 同一个内建 generator/seed 与兼容包装一致 | `test_analysis_generate_mc_matches_independent_toymc[simple,constraints]`（CPU 逐事件；weighted 权重容差；GPU 同事件率 >0.99）；`test_genbod_source_batch_contract_and_stateful_rng`（vs legacy 逐事件/逐权重） | 已确认（初版 CPU 专项 + GPU 新批 19 passed/269.39 s；turn-17 20 tests：CPU 20/83.45 s、GPU 20/253.66 s，§10.6） |
| 外部 generator 按统计/权重语义验证 | TGen `Weight=Generate()` 保留、`≤GetWtMax`、非恒定；TGen vs GENBOD 权重分布/加权/无权重统计一致；`gRandom` 恢复；>18 报错 | 已确认（专项） |
| fit 与 ToyMC 参数化一致性有测试 | FREEPARAMS/VSPACE 下 `ToyMC` 与 `RuntimeBuilder`/`analysis` 参数数与强度一致；参数长度错配/plan 不匹配显式报错 | 已确认（专项） |
| 旧 `analysis.generateMC` 仍可用 | 兼容包装事件/stats 与独立 ToyMC 一致；旧 stats 键保留；写出 DAT/ROOT 与旧 `analysis.writeMC` 一致；`test_mc*.py`/`test_sampling_math.py`/`test_toymc_state.py` 回归；**turn-17 元数据校验对 GENBOD `mother_rest` 兼容** | 兼容断言已确认（专项）；初版 CPU 全量 883/0/63/1；GPU 兼容小批 37 passed/4 skipped + 17 passed；turn-17 最终见 §10.6 |

**状态**：初版（`739340e`/`0dc4a4c`）证据齐全（CPU 全量 883/0/63/1、GPU 13 批 858/10/1 等效、
golden/fingerprint/A-B 等，§4）；**turn-17 复审修复已完成并归档（提交 `458fa2c`）**：Phase 3
测试 **20**（CPU 20/83.45 s、GPU 20/253.66 s）、元数据校验（仅 `mother_rest`、每批 expected
order/frame、C++ 10–11 组）与 TGen 测试修正；最终 CPU 全量 **889/0/63/1**、C++ host **RC=0**、
GPU 13 批 **863/10/1 等效**（新批 47/266.90 s）、golden 4 配置 CHECK OK、fingerprint 7/7 一致、
CPU A/B PASS（42.6 s）；**正式签收待维护者**。

## 6. P4.1–P4.5 与 Gate G4 逐项对照

| 条目 | 计划要求 | 实现（文件/要点） | 测试 | 证据状态 | 残余边界 |
|---|---|---|---|---|---|
| P4.1 | NLL 抽成 `Objective`/`LikelihoodTerm`；拟合器只依赖统一 value/grad/Hessian；保留 `getNLL`/`getHessian` 兼容 API | `include/fit/Objective.h`/`src/fit/Objective.cu`（`Objective`/`NLLTerm`/`ModelObjectiveBackend`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`）；`AnalysisModelBackend` 包装 `getNLL`/autograd/`getHessian`；`fit.py` 全目标调用经 `self.objective`；`getNLL`/`getHessian` 原样保留；**turn-17 修 `paramNames()` 为 `[全部 Re \| 全部 Im \| θ]` + Python `keep_alive`** | `test_phase4_objective.py` **16**（+多耦合顺序/坐标 3、keep_alive 1）；`test_phase4_fit_driver.py` 11；`test_fit_py_target_calls_go_through_objective_static`；`test_objective_param_names_multi_coupling_order_and_coordinates`；keep_alive 生命周期测试 | 初版 23 passed（12+11）；**turn-17：27 passed（16+11）；CPU 27/10.58 s、GPU 27/41.82 s（§10.6）**；CPU 全量/GPU 13 批含本组全过 | 仅内建 term；Python 自定义 term/backend 不支持；`fit.py` 仍用 analysis 非目标接口；legacy adapter 保留旧 `getNLL`/`getHessian` |
| P4.2 | `∂A/∂θ` 由 `AmplitudeRuntime` 提供；NLL gradient/Hessian 由 `Objective`/拟合层提供；不混为一个接口 | `Objective` 只定义目标参数导数，不 include/引用振幅求值层；`amplitudeDerivatives` 仍在 `AmplitudeRuntime`（内部 API），`AmpEvaluator` 不暴露 | `test_objective_layering_static`（禁词/头文件/API 存在性静态断言） | 已确认（专项） | 内部 `AmplitudeRuntime` 仍为不稳定测试 API；`AmpEvaluator` 公共窄接口未变 |
| P4.3 | nuisance/profile 等统计参数只允许在 Objective/拟合参数层扩展，不放入 `DecayInfo` | `Objective(backend, nuisance_names, include_nll)` 只扩展目标参数布局；`NLLTerm` 对 nuisance 补零；约束项可作用 model/nuisance 全局下标；`AnalysisModelBackend`/`DecayInfo`/`ParameterPlan`/`getParamNames` 不变；`fit.py` 拒绝 `nNuisanceParams != 0`（留 F1）；**turn-17：`paramNames` 顺序修正后 nuisance 名仍追加在 `[全部 Re \| 全部 Im \| θ]` 之后** | `test_objective_nuisance_layout_and_constraints`、`test_objective_nuisance_without_nll_synthetic`、`test_fit_driver_rejects_nuisance_and_mismatch`、`test_mixed_objective_does_not_change_analysis_or_plan` | 已确认（专项）；turn-17 多耦合/坐标回归覆盖（§10.2） | nuisance/profile **拟合**留 F1；当前仅目标布局+解析约束项；`fit.py` 未实现 nuisance 优化 |
| P4.4 | 合成项验证新增 term 不改变 runtime/model 构建；条件似然实际物理公式留后续 feature track | 合成项 `QuadraticPenaltyTerm`/`GaussianConstraintTerm` 可增删/替换、`include_nll=False` 纯合成目标可微可优化；构造/加项/求值前后 `_fit_plan()` 不变；`_GuardedAnalysis` 证明不调用 `analysis.getNLL/getHessian` | `test_synthetic_terms_only_and_replacement`、`test_objective_gradient_matches_fd`、`test_fit_driver_mixed_nll_plus_constraints`、`test_fit_driver_synthetic_objective_only`、`test_fit_driver_polish_first_step_exact`、`test_fit_driver_detached_value_uses_analytic_gradient` | 已确认（专项） | 条件似然/真实物理 `LikelihoodTerm` 留 F1；自定义 Python term 不支持 |
| P4.5 | 兼容现有 `fit.py` 与 `analysis` 输出 | 默认 `getObjective()` 与旧目标同值；`getNLL`/`getHessian`/参数名/`writeResult` 输出不变；旧桩经 legacy adapter；`amp_lambda`/固定参考坐标/投影/边界策略保持拟合层行为；**turn-17：`Objective.paramNames` 顺序修正（`analysis.getParamNames()` 不变）+ Python `keep_alive` 生命周期** | `test_objective_baseline_matches_analysis[simple,eff2]`、`test_fit_driver_default_objective_matches_baseline`、`test_fit_driver_all_optimizer_kinds_use_objective`、`test_fit_driver_legacy_adapter_and_default_getObjective`、`test_write_result_compatible_before_after_objective`；`test_objective_param_names_multi_coupling_order_and_coordinates`；keep_alive 生命周期测试；Phase 4 兼容 49/7 + 扩展 185/1/1；CPU 全量 | 初版 23 passed；turn-17 27 passed（16+11；CPU 27/10.58 s、GPU 27/41.82 s）；初版兼容 49/7、扩展 185/1/1；NLL/Hessian 逐位相同、grad 最大差 6.4e-12；C++ AD 1.73e-11；turn-17 未改 NLL/Hessian | 未重跑 GPU benchmark/GPU A/B（Phase 2C 既有）；`fit.py` 目标之外仍用 analysis；nuisance 拟合留 F1；C++ `AnalysisModelBackend` 非 owning |

**Gate G4 对照**（计划 §5 Phase 4）：

| G4 条件 | 证据 | 状态 |
|---|---|---|
| 同一参数下 NLL/梯度/Hessian 与基线一致 | `test_objective_baseline_matches_analysis[simple,eff2]`、`test_objective_module_constructor_and_vspace`、`test_fit_driver_default_objective_matches_baseline`、`test_fit_driver_all_optimizer_kinds_use_objective`；`getNLL`/`getHessian`/参数名/计划前后不变；turn-17 多耦合 paramNames/坐标回归 | 初版已确认（CPU 全量含 23 tests；GPU 重跑 23/34.35 s）；NLL 逐位相同、Hessian 逐位相同、grad 最大差 6.4e-12；turn-17 未改 NLL/Hessian，最终回归见 §10.6 |
| 拟合器驱动的目标接口可替换一个测试 term | 纯合成目标 + NLL+约束混合目标驱动 reparam/lbfgs/projected；`_GuardedAnalysis` 下无直接 `getNLL`/`getHessian` 调用；polish 首步解析核对；detached-value 回退解析梯度 | 已确认（专项） |
| 现有公开 API/ROOT 输出不变 | `writeResult` 前后键/矩阵一致；`getNLL`/`getHessian`/`getParamNames` 不变；兼容回归；turn-17 只修正 `Objective.paramNames` 顺序/新增 keep_alive | 初版已确认；兼容 49/7、扩展 185/1/1；CPU A/B PASS；turn-17 回归见 §10.6 |
| 模型语义未因目标改动而重新侵入 | 静态禁词/头文件检查；`AnalysisObjective` 不引用 Runtime/AmpProgram/AmpGen/DecayInfo；`Objective` 只依赖 backend；runtime/model 未重建（`_fit_plan()` 不变） | 已确认（专项） |

**状态**：初版（`739340e`/`0dc4a4c`）证据齐全（CPU 全量 883/0/63/1、GPU 13 批 858/10/1 等效、
golden/fingerprint/A-B、兼容 49/7、扩展 185/1/1、NLL/Hessian 逐位、grad 最大差 6.4e-12）；
**turn-17 复审修复已完成并归档（提交 `458fa2c`）**：`paramNames` 布局修正、Python `keep_alive`
生命周期；Phase 4 测试 **27**（CPU 27/10.58 s、GPU 27/41.82 s）；最终 CPU 全量 **889/0/63/1**、
C++ host **RC=0**、GPU 13 批 **863/10/1 等效**（新批 47/266.90 s）、golden 4 配置 CHECK OK、
fingerprint 7/7 一致、CPU A/B PASS（42.6 s）；**正式签收待维护者**。

> **初版证据更新说明（`739340e`/`0dc4a4c`）**：CPU 全量 `p34_cpu_full_final2.log` 883 passed /
> 0 failed / 63 skipped / 1 xfailed（709.90 s，RC=0）；GPU 13 批等效 858/10/1（实际执行累计
> 881/10/1）；golden/fingerprint/A-B 已重跑通过；兼容 49/7、扩展 185/1/1；NLL/Hessian 逐位、
> grad 最大差 6.4e-12；GPU 新批 42 passed/285.56 s。**turn-17 复审修复后的最终证据见 §10.6**
> （CPU 889/0/63/1、C++ host RC=0、GPU 13 批 863/10/1 等效、golden/fingerprint/A-B 已重跑；
> 提交 `458fa2c`）。

## 7. 变更检查单（Phase 3/4 / G3–G4）

> `[x]` = 实现/证据已确认；`[ ]` = 未运行/未复核/待维护者。证据见 §4；未跑项列在 §8。

### Phase 3 / G3 完成检查单（2026-12-19）

- [x] **公共入口（2026-12-19 晚公共 API 精简；§11）**：`ctpwa.toymc`（`source="genbod"|
      "genbod-weighted"|"tgen"` 字符串）；`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/
      `TGenPhaseSpaceSource`/`PhaseSpaceBatch`/`PhaseSpaceGenerator`/`writeMC` 仅在
      `ctpwa._internal`（非公共）；`analysis.generateMC`/`writeMC` 公共方法保留。
- [x] `PhaseSpaceSource`/`PhaseSpaceBatch` 契约（`momenta`/`base_weights`/`final_state_order`/
      `frame`/`trials`；`validate()` 显式失败；四动量 `(E,px,py,pz)` CPU float64）；
- [x] 统一权重语义 `w_eff = base_weight × intensity`：weighted 输出 `w_eff`；unweighted 接受概率
      ∝ `w_eff/Imax`；Imax 自适应抬高+精确重判保留；忽略 base weight 会被 C++ 1-D 玩具检出；
- [x] `GenbodPhaseSpaceSource`：flat/weighted proposal；stateful `mt19937_64`；同 seed 与
      `PhaseSpaceGenerator.generate/generateWeighted` 逐位一致；连批不重复；空批次契约；高末态
      flat 可行性显式报错；
- [x] `TGenPhaseSpaceSource`：`Generate()` 权重保留到 `base_weights`；`GetWtMax()`；≤18/≥2；
      `gRandom` RAII 交换/恢复+调用方 seed 校验；seed=0 固定非零映射；同 seed 可复现/连批推进；
      与 GENBOD 权重/分布统计一致；
- [x] `RejectionSampler` 扩展：legacy `generate_flat` 兼容、`generate_next`、base_weights 校验、
      跨批 order/frame 一致、不混用平权/带权、`n_source_trials`/`n_source_batches` 聚合、接受 RNG
      连续；C++ 6–9 组通过；
- [x] 独立 `ToyMC`：PImpl/move-only owning `AmpEvaluator`（独立 runtime）；不构造 analysis/不读
      data/phsp/bkg/不建 Gram；`intensity`/`generate`/`write`；source order 校验；stats 键；
      RNG/seed 语义与 batch 不变性；FREEPARAMS/VSPACE 参数化一致性；参数长度错配报错；
- [x] `analysis.generateMC` 兼容包装走同一编排并与独立 ToyMC 同 plan/seed/batch/source 事件一致
      （CPU 逐事件；GPU 同事件率 >0.99）；旧 stats 键/事件语义保留；
- [x] `EventWriter` 抽取：`ToyMC.write`/模块级 `writeMC`/`analysis.writeMC` 与旧输出 DAT/ROOT
      一致；DAT+weights 报错；无权重不写 `weight` 分支；
- [x] 静态边界：io ToyMC/source/EventWriter 不依赖 Analysis/DataReader/IntensityEvaluator/app；
- [x] 专项 `test_phase3_toymc.py` 19 passed / 88.72 s（`p34_phase3_test2.log`，编辑前构建归档）；
      C++ host `build_and_run.sh` RC=0（`p34_cpp_host.log`；`test_rejection_sampler` 扩展通过）；
- [x] 最终构建下 Phase 3 测试：最终 CPU 全量 `p34_cpu_full_final2.log` **883 passed / 0 failed /
      63 skipped / 1 xfailed**（709.90 s，`CPU_FULL_RC=0`；含 Phase 3 19 tests 全过；首次干净
      全量 `p34_cpu_full_final.log` 781.52 s 亦 883/0/63/1）；
      GPU Phase 3 新批 **19 passed / 269.39 s**（`p34_phase3_gpu.log`；含 GPU 同事件率/TGen 统计）；
- [x] GPU 13 批：**等效 858 passed / 10 skipped / 1 xfailed**（实际执行累计 881/10/1；新增批
      Phase 3 19 + Phase 4 23 = 42；`p34_gpu_part1/2/3.log`、`p34_phase3_gpu.log`）；
      `p34_gpu_p34_batch.log` 整批重跑 **42 passed/285.56 s**；`test_p2c_allocation_audit.py`
      GPU 5 skipped；
- [x] golden/fingerprint/A-B 已重跑：GPU golden 4 配置 CHECK OK、GPU fingerprint 7/7 一致
      0 坏点、CPU A/B PASS（expected differences only，42.4 s）；
- [ ] 正式签收：G3 正式签收待维护者；本计划不代签；不写成“G3 已签收”或“Phase 3 全部完成”。

### Phase 4 / G4 完成检查单（2026-12-19）

- [x] **公共入口（2026-12-19 晚公共 API 精简；§11）**：公共目标经 `analysis.getObjective()`；
      合成项用 `addGaussianConstraint`/`addQuadraticPenalty`；`Objective`/`LikelihoodTerm`/
      `QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation` 仅在 `ctpwa._internal`
      （非公共）；`Objective` 类不再顶层暴露（`test_public_objective_via_analysis_only`）。
- [x] `Objective`/`LikelihoodTerm`/`ModelObjectiveBackend`/`NLLTerm`/`QuadraticPenaltyTerm`/
      `GaussianConstraintTerm`/`ObjectiveEvaluation`/`Objective` 实现；纯 fit 层不依赖模型/求值；
- [x] 参数布局 `[model params 2*nVector+nTheta | nuisance]`；`paramNames` 完整（`Re/Im` 展开+θ+
      nuisance）；`AnalysisModelBackend` 展开与校验；全局下标；非法名/重复/冲突/长度/dtype/设备校验；
- [x] `value` 可微；`gradient`/`hessian` 与 backend 一致；合成项解析 value/grad/Hessian；term
      增删替换/`clearTerms`/自动去重/显式重名报错/删除不存在报错；`include_nll`；无 term 报错；
      `valueAndGrad`/`evaluate`；
- [x] `AnalysisModelBackend` 直接调 `getNLL`/autograd/`getHessian`；不重建 runtime/model；不缓存
      全局 Objective；`Analysis.h` 未改（自由函数+`main.cu` 绑定）；GIL 释放处理；
- [x] `fit.py`：`objective=None` 默认 `getObjective()`/可注入/legacy adapter；目标求值/梯度/
      Hessian 全经 `self.objective`（AST 静态守护）；`reparam`/`lbfgs`/`projected` 三路径；
      `amp_lambda` 等拟合层项保留；带 nuisance Objective 构造期显式报错（留 F1）；
- [x] 分层：`∂A/∂θ` 归 `AmplitudeRuntime`；`AmpEvaluator` 不暴露；`Objective` 不暴露/不引用
      振幅导数；静态禁词检查；
- [x] 兼容：`getNLL`/`getHessian`/参数名/`writeResult` 输出不变；默认目标与基线一致测试；
- [x] 专项 `test_phase4_objective.py` 12 + `test_phase4_fit_driver.py` 11 → 23 passed / 8.62 s
      （`p34_phase4_test2.log`）；
- [x] Phase 4 兼容回归 **49 passed / 7 skipped**（92.32 s）与扩展回归 **185 passed / 1 skipped /
      1 xfailed**（155.54 s）；最终 build5 全量覆盖；
- [x] 最终构建下 Phase 4 测试：最终 CPU 全量 `p34_cpu_full_final2.log`（883/0/63/1，709.90 s，
      RC=0）覆盖修复后的 Phase 4 23 tests；首次干净全量 `p34_cpu_full_final.log` 亦
      883/0/63/1；测试修复后 CPU 复核 23/8.42 s（objective 12/3.53 s）；GPU part2 重跑
      **23 passed / 34.35 s**；
- [x] GPU 13 批（858/10/1 等效；实际执行 881/10/1）、golden 4 配置 CHECK OK、fingerprint
      7/7 一致 0 坏点、CPU A/B PASS；
- [x] 兼容数值：NLL 逐位相同、Hessian 逐位相同、grad 最大差 6.4e-12（另一次 7.96e-13）；
      C++ `Objective.gradient` vs Python autograd 最大差 1.73e-11；ROOT `writeResult` 键/干涉
      矩阵/`integrals` 前后一致；
- [ ] 正式签收：G4 正式签收待维护者；本计划不代签；不写成“G4 已签收”或“Phase 4 全部完成”。

### 复审修复（turn-17）完成检查单（2026-12-19 晚；审查基线 `0dc4a4c`）

> 状态：`[x]` = 实现/最终证据已确认；`[ ]` = 正式签收待维护者。最终数字与 commit 见 §10.6
> （提交 `458fa2c`）。

- [x] **paramNames 顺序（task-43，必修）**：`AnalysisModelBackend::paramNames()` 改为
      `[全部 Re | 全部 Im | θ]`（`Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[n..]`）；
      `Objective.paramNames` 长度 == `nParams`；`analysis.getParamNames()` 不变；多耦合
      `with_trans`/`eff2`/`constraints_free` 顺序 + 坐标映射回归（合成项全局下标
      `1`/`nVector+1`/`2*nVector`）；
- [x] **Python Objective 生命周期（task-43，建议）**：`analysis.getObjective` 绑
      `keep_alive<0,1>`；`ctpwa._internal.Objective(ana,...)`（原 `ctpwa.Objective`）构造
      `keep_alive<1,2>`；refcount/weakref
      生命周期测试（`del ana` 后 Objective 可求值；全部释放后 analysis 可回收）；C++ 仍非 owning；
- [x] **RuntimeContext 构造异常保护（task-45，Phase 2C 建议）**：`release_amp_calc_if_context_ok`
      + `RuntimeContextConstructionGuard`（异常路径显式 release，成功 disarm；析构复用 helper）；
      仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`（blocks+varEqual 后、validate 前抛异常）；
      `test_runtime_boundaries.py` 静态白名单仅允许该钩子；`test_p2c_allocation_audit.py` 6 tests
      新增构造失败台账（peak=507,880B、live=0、allocs=3/frees=3；正常 evaluator 后 live=0）；
- [x] **Phase 3 元数据校验加固（task-44，建议）**：`PhaseSpaceSource.h` 共享 helper
      （`kMotherRestFrameName`/`formatFinalStateOrder`/`validatePhaseSpaceReferenceFrame`/
      `validatePhaseSpaceSourceMetadata`）；仅 `mother_rest`；`RejectionSamplerCtx`
      `expected_final_state_order`/`expected_frame` 每批校验；ToyMC 构造与 generate 共用；
      C++ `test_rejection_sampler.cpp` 第 10–11 组；`test_phase3_toymc.py` 20 tests；
- [x] **TGen `setSeed` 自比较测试修正（task-44）**：`b` → `b4` vs `b`（momenta + base_weights）；
      实现未改、同 seed 重放仍成立；新增 `test_phase3_metadata_validation_wiring_static`；
- [x] 本地定向证据：Phase 3 **20 passed/83.45 s**（`p34_t44_phase3_cpu.log`）；Phase 4
      **27 passed/10.58 s**（16+11；`tmp/phase4_task43_cpu_tests.log`）；audit 6 +
      `test_runtime_boundaries` 33 = **39 passed/16.60 s**（`rev_lead_cpu1.log`）；
      `test_runtime_context_construction_failure_releases_ampcalc` **1 passed/1.26 s**
      （`rev_runtime_guard_test.log`）；`test_rejection_sampler` 扩展 all checks passed
      （`rev_cpp_host.log`）；`p34_t44_boundaries_cpu.log` 62 passed/12.71 s；
- [x] **最终门禁**：CPU 17:20 重建 RC=0（`_cpu.so`，`build_time=2026-12-19T09:19:58Z`）/
      CUDA 17:25 重建 RC=0（`_cuda.so` 27,640,800 B，`build_time=2026-12-19T09:22:26Z`）；
      C++ host **RC=0**（`rev_cpp_host.log`）；无并发干净 CPU 全量 `rev_cpu_full_final2.log`
      **889 passed / 0 failed / 63 skipped / 1 xfailed（685.16 s，`CPU_FULL_RC=0`）**；
      GPU 新批 **47 passed/266.90 s** + 12 批回归 → **863/10/1 等效**；
      golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点、CPU A/B PASS（42.6 s）；
      代码/测试提交 `458fa2c`，文档提交紧随其后；
- [ ] 正式签收：G3/G4 正式签收仍待维护者；本文件不代签。

### 公共 Python API 精简完成检查单（2026-12-19 晚；2026-12-20 设备管理器更名 `dev`；详见 §11）

> 状态：`[x]` = 证据已确认；`[ ]` = 正式签收待维护者。**f16697d 时代**：
> 代码/测试提交 `f16697d`（43 files，+650/-406）+ `3df118b`、文档 `6ca7bc4`；**最终门禁已回填**
> （CPU/CUDA 构建、最终 CPU 全量 `api_cpu_full_final.log` 890/0/63/1/734.00 s、C++ host RC=0、
> GPU 13 批 864/10/1、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS 48.0 s）。
> **更名轮（2026-12-20）**：代码/测试提交 `43da714`（8 files，+26/-24）；CPU/CUDA 构建/定向、
> CPU 最终全量 `dev_cpu_full_final.log` 890/0/63/1/785.25 s（`DEV_CPU_FULL_RC=0`）、GPU 13 批
> 864/10/1（新批 48/303.37 s；+audit → 864/16/1）、golden 4 配置 CHECK OK、fingerprint 7/7 一致
> 0 坏点（hess ≤3.347e-10）、CPU A/B PASS 48.5 s 均已回填；C++ host 改名轮未重跑（沿用
> `api_cpp_host.log` RC=0）；不改写既有 G0–G4 签收边界。

- [x] 公共顶层仅 4 个小写类 + 2 个函数；`ctpwa.__all__` 精确为 `["decayinfo","dev","analysis",
      "toymc","backend","build_info"]`（`test_cpu_api` 10 tests：精确 6 名、4 类小写、`devicemanager`/
      `DeviceManager` 等旧名不在顶层、`_internal` 转发后端全部非下划线符号 + `DecayInfo`/
      `DeviceManager`/`devicemanager`/`ToyMC` 别名指向同一类型）；`ctpwa.diagnostics` 保留；
- [x] **设备管理器更名（2026-12-20；`43da714`）**：`ctpwa.devicemanager` → **`ctpwa.dev`**；旧顶层
      `devicemanager` 移除；C++ `DeviceManager` 类型不变；`_internal.DeviceManager` 与
      `_internal.devicemanager` 均指向 `ctpwa.dev`；`example/fit.py`、`benchmark_baseline.py`、
      `test_structure`/`test_precision`/`test_runtime_boundaries`/`test_cpu_api` 已迁移；
- [x] 边界测试：`test_architecture_boundaries`（`decayinfo` 公共；计划/绑定类型仅 `_internal`）、
      `test_runtime_boundaries`（新增 `test_python_runtime_api_surface_is_narrow`：顶层仅 4 类；
      `RuntimeSpec`/`RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/`AmplitudeDerivativeBlock`/
      `ParameterizationSpec`/`DecayInfo`/`ParameterPlan` 在 `_internal`；`AmpProgram`/`AmpCalc`/
      `DevBuffer`/`MultiGpuStorage`/`FitSnapshot`/`ExecutionBackend` 不绑定）、
      `test_m2_boundaries`（`_internal` 亦不得绑内部 state/result 类型）更新；
- [x] `toymc` 公共入口：`source="genbod"`（默认）|`"genbod-weighted"`|`"tgen"`（大小写不敏感/
      兼容别名；未知值 `ValueError`）；`toymc(info, source="tgen")` 内部构造 TGen source；
      `_internal` 对象重载保留；`sourceName` 分别 `genbod`/`genbod-weighted`/`tgenphasespace`；
- [x] `Objective` 不再顶层暴露：公共经 `analysis.getObjective()`；便捷
      `addGaussianConstraint` 与新增 `addQuadraticPenalty(indices, center, weight=1.0, name="")`；
      `Objective`/term 类仅 `_internal`；`test_phase4_objective` 17 tests（新增
      `test_public_objective_via_analysis_only`）；
- [x] 示例/脚本迁移：`example/fit.py` → `ctpwa.dev()`；`example/gen_phsp_mc.py` →
      `_internal.PhaseSpaceGenerator`；`scripts/run_tests_gpu.sh` → `_internal.FALLBACK_REASON`；
      `tests/cpu_backend/dump_results.py` → `_internal.BACKEND`；`README.md`/`example/README.md`
      同步；
- [x] **CPU 构建/全量（已回填）**：`api_cpu_build3.log` RC=0（`_cpu.so` 20:22；`git_revision=
      f16697d-dirty`、`build_time=2026-12-19T12:22:06Z`）；**最终 `api_cpu_full_final.log` →
      890 passed / 0 failed / 63 skipped / 1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**；
      `api_cpu_full2.log`（build2，787.32 s）同结果旁证；定向 `api_test3.log` **79 passed/
      1 skipped/104.52 s**（cpu_api 10 = 9 passed + 1 skipped、runtime_boundaries 33、phase3 20、phase4
      objective 17）；`api_cpu_full1.log` 废弃、未作证据；
- [x] **CUDA/C++ host/GPU/golden/A-B（已回填）**：CUDA `_cuda.so` 20:25（`api_cuda_build1.log`
      RC=0；**27,709,232 B**；`build_time=2026-12-19T12:22:57Z`、`git_revision=f16697d-dirty`）；
      C++ host `api_cpp_host.log` **RC=0**；GPU 13 批 **864 passed / 10 skipped / 1 xfailed**
      （新批 `api_gpu_p34_batch.log` **48 passed/307.40 s**；+audit 6 skipped → 864/16/1；
      `api_gpu_part1/2/3.log`）；golden `api_gpu_evidence.log` **CHECK OK: 4 configs match**；
      fingerprint `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、
      hess ≤2.692e-10）；CPU A/B `api_ab2.log` **overall PASS（48.0 s；首跑 `api_ab.log` 失败由
      `3df118b` 修复）**；docs commit 紧随 `f16697d` + `3df118b`；
- [x] **更名轮 CPU/CUDA 构建与定向（已回填）**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；
      **6,841,928 B**；`git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；
      CUDA `_cuda.so` 00:37（`dev_cuda_build1.log` RC=0；**27,704,824 B**；
      `build_time=2026-12-19T16:36:56Z`）；定向 `dev_test1.log` **103 passed / 9 skipped /
      110.86 s**（test_cpu_api 9 pass+1 skip、runtime_boundaries、phase3、phase4_objective、
      structure、precision；收集 954）；
- [x] **更名轮其余门禁（已回填）**：CPU 最终全量 `dev_cpu_full_final.log` → **890 passed /
      0 failed / 63 skipped / 1 xfailed，785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；GPU 13 批唯一
      **864 passed / 10 skipped / 1 xfailed**（新批 `dev_gpu_p34_batch.log` **48 passed/303.37 s**；
      +audit 6 skipped → 864/16/1；`dev_gpu_part1/2/3.log`）；golden `dev_gpu_evidence.log`
      **CHECK OK: 4 configs match**；fingerprint `dev_gpu_fp.json` vs `api_gpu_fp.json` **7/7 一致
      0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤3.347e-10）；CPU A/B `dev_ab.log`
      **overall PASS（48.5 s）**；**C++ host 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；
      文档 commit 紧随 `43da714`；
- [ ] **残余/签收**：`_internal` 非公共/可能随重构调整；`AmpEvaluator`/`AmpEvaluator.intensity`
      docstring 已改为“内部稳定窄接口”（`Runtime.h`/`ExecutionPlan.h`/`ExecutionPlanApply.h`/
      `main.cu` 与 `test_runtime_boundaries` 同步；`Analysis.h` 注释改为“不进入公共 API”）；
      版本号未变（仍 `0.3.30`，发布时按既有流程 bump）；旧顶层名移除为破坏性变更（迁移表见
      §11.5）；G3/G4（及既有 Gate）正式签收仍待维护者。

## 8. 残余边界、风险与后续

1. **签收状态**：初版（`739340e`/`0dc4a4c`）证据已归档（CPU 全量 883/0/63/1、GPU 13 批
   858/10/1 等效、golden/fingerprint/A-B、兼容 49/7/扩展 185/1/1 等）；**turn-17 复审修复
   （4 项）已实现并完成最终门禁归档（提交 `458fa2c`）**：CPU 全量 889/0/63/1、C++ host RC=0、
   GPU 13 批 863/10/1 等效、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS
   （42.6 s）；**公共 Python API 精简（2026-12-19 晚；§11）已实现并完成最终门禁归档（提交
   `f16697d` + `3df118b`；最终 CPU 全量 `api_cpu_full_final.log` 890/0/63/1（734.00 s）、
   C++ host RC=0、GPU 13 批 864/10/1 等效（新批 48）、golden 4 配置 CHECK OK、fingerprint
   7/7 一致、CPU A/B PASS 48.0 s）**；**正式签收待维护者**。
   G0 仍缺大样本性能基线（**真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20，job
   1216779/1231296；见 §12**）；G1/G2A/G2B/G2C 签收边界不变；不写成
   “Phase 2/3/4 全部完成”或“G3/G4 已签收”。
2. **Python 扩展点**：`PhaseSpaceSource`、`LikelihoodTerm`、`ModelObjectiveBackend` 均未绑
   trampoline——Python 侧只能用内建实现；自定义 source/term/backend 需 C++ 继承（或后续 feature
   track 另立接口）。
3. **TGen 全局 `gRandom` 与线程安全**：批次内接管/恢复可保证调用方状态不被改变，但 `gRandom`
   是进程级全局；第一版 `PhaseSpaceSource`/`RejectionSampler`/`ToyMC` 非线程安全；多线程共享
   同一 source 或并发使用 ROOT 全局 RNG 不受保护。
4. **生成器能力边界**：TGen ≤18 末态；内建 GENBOD flat 在高末态/近阈值时接受率可低至 ~1e-19
   （`GenbodPhaseSpaceSource` 用 64 点 probe 估计，>1e10 期望试抽显式报错；probe 只推进 RNG 副本）；
   GENBOD weighted proposal 与 TGen 只保证权重语义与统计分布一致，不要求逐事件相同；
   **参考系仅支持 `mother_rest`（turn-17）**——lab/boosted 等参考系未实现，非 `mother_rest`/
   空 frame/期望 order 不匹配/`nFinal` 不符/`weightMax` 非正非有限显式拒绝。
5. **`analysis.generateMC` 兼容口径**：候选流 seed 派生由 sampler 逐批派生改为 source 连续推进
   （§1.3）；旧签名/stats 键/事件语义/同 seed 可复现保留；无既有事件级 golden；C++ legacy
   `generate_flat` 路径保留逐位行为。`analysis.generateMC` 仍要求 params 在后端设备，独立 ToyMC
   接受 CPU/后端设备 params 并统一转 CPU。
6. **nuisance/profile 拟合留 F1**：`Objective` 已支持 nuisance 布局与解析约束项；`fit.py` 仅
   支持 `nNuisanceParams==0`，构造期显式报错；条件似然/真实物理 `LikelihoodTerm` 未实现。
7. **`fit.py` 仍用 analysis 非目标接口**：份额/效率/写结果等仍经 analysis；无 `getObjective`
   的旧对象经 `_LegacyAnalysisObjective` 回退（仅此适配器内部调用旧 `getNLL`/`getHessian`）；
   **Objective 生命周期（turn-17）**：C++ `AnalysisModelBackend` 仍为非 owning（C++ 调用方保证
   analysis 存活）；Python 侧 `analysis.getObjective`（`keep_alive<0,1>`）与
   `ctpwa._internal.Objective(ana,...)`（原 `ctpwa.Objective`；`keep_alive<1,2>`）让 Objective 持住 analysis，`del ana` 后仍可
   求值、全部 Objective 释放后可回收；不缓存全局 Objective。
8. **Phase 4 参数/设备细节**：`params` 必须 float64 1-D 且位于 backend 设备（CUDA 构建为
   `cuda:<primary>`）；`Objective.gradient/hessian/valueAndGrad/evaluate` 绑定释放 GIL，`value`
   保留 GIL；`Objective` 不缓存 Hessian/NLL（每次求值按需调用 backend，与 analysis 既有缓存
   协作）；`fit.py` 的 `_objective_value_grad` 在 value 保留图时走 autograd，否则回退
   `objective.gradient`。
9. **数值/兼容证据（初版与 turn-17 均已回填）**：fit 默认路径 NLL 逐位相同、Hessian 逐位相同、grad 最大差
   6.4e-12（另一次 7.96e-13）；C++ `Objective.gradient` vs Python autograd 最大差 1.73e-11；
   ROOT `writeResult` 键/干涉矩阵/`integrals` 前后一致；Phase 4 兼容 49/7、扩展 185/1/1；
   GPU 13 批等效 858/10/1（实际执行 881/10/1）；golden/fingerprint/A-B 已重跑通过。
   `test_p2c_allocation_audit.py` GPU 5 skipped（CPU-only 审计）；`test_toymc_state.py` GPU
   4 skipped（`cpu_only`）。turn-17 未改 NLL/Hessian/振幅语义；新测试计数与最终门禁见 §10.6。
10. **未重跑项（沿用 Phase 2C 边界；多卡轮更新）**：GPU benchmark、GPU A/B、大样本 G0、原生
   float `.so`、CUDA alloc ledger、`test_memory_monitor`（40GB）、统一脚本新接入的集群端到端
   复验；**真实多卡/集群已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；全量
   888/65/1/0、parity/results PASS，见 §12）**；**本轮已重跑**：GPU golden（4 配置 CHECK OK）、
   GPU fingerprint（7/7 一致 0 坏点）、CPU A/B（PASS，42.4 s）。Phase 3/4 未改模型/NLL/Hessian/
   ROOT 输出命名，不因本轮新增 API 而宣称这些未跑项已完成。
11. **工作树/提交**：初版代码/测试已提交 **`739340e`**（30 files，+6669 / -213），初版文档
    提交 **`0dc4a4c`**；**turn-17 复审修复代码/测试提交 `458fa2c`**（14 files，+760 / -81），
    文档提交紧随代码 `458fa2c`；**公共 API 精简代码/测试提交 `f16697d`**（43 files，+650/-406；
    移除误入的备份二进制）+ **`3df118b`**（A/B 脚本动态解析 `decayinfo`/`DecayInfo`，兼容旧
    parent）、文档提交紧随 `f16697d` + `3df118b`（2026-12-19 晚；§11；本文件
    `doc/architecture-m2-phase3-4-notes.md` 已在 `0dc4a4c` 纳入跟踪）；未跟踪的临时备份（如
    `ctpwa/_cuda.so.bak-*`）不提交；不修改/
    不提交 Phase 2C 旧归档与 tracked A/B 基线（`tests/baselines/ab_m1/` 已恢复旧基线）。
12. **文档一致性**：本文件与 `ARCHITECTURE_REFACTOR_PLAN.md` 顶部/§10 M3/M4/§11 检查单、
    `doc/architecture-m2-notes.md` §5.4/§5.5、`CHANGELOG.md` 顶部条目互相引用；公共 API 精简
    以 §11 为准；若后续最终数字与本文件不一致，以 lead 最终门禁记录为准并同步更新。
13. **RuntimeContext 测试钩子边界（turn-17）**：`CTPWA_TEST_FAIL_RUNTIME_CTX` 仅用于故障注入
    （任意非空且非 "0" 值触发；在 blocks+varEqual 后、validate 前抛异常）；正常路径/生产代码
    不设置该 env，不参与策略/布局/容量决策；`tests/test_runtime_boundaries.py` 静态白名单
    仅允许该钩子，其余 `Runtime.cu` 内 `getenv` 仍禁止。`RuntimeContext` 构造异常路径由
    guard 释放 AmpCalc 持久缓冲；析构与构造异常共用 `release_amp_calc_if_context_ok`。
14. **`Objective.paramNames` 下游注意（turn-17）**：初版错误的逐耦合交错顺序已修正为
    `[全部 Re | 全部 Im | θ]`；若外部代码依赖初版 `Objective.paramNames` 的（错误）顺序，
    需按真实参数布局调整。`analysis.getParamNames()` 公共顺序不变。
15. **turn-17 残余/未覆盖**：C++ `AnalysisModelBackend` 仍非 owning（C++ 调用方须保证
    analysis 生命周期；Python 由 `keep_alive` 兜底）；`PhaseSpaceSource` 自定义 Python 子类
    仍不支持；仅 `mother_rest` 参考系；`CTPWA_TEST_FAIL_RUNTIME_CTX` 仅测试钩子；**真实多卡/
    集群已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；见 §12）**；其余未跑项
    （大样本 G0/原生 float `.so`/CUDA alloc ledger/`test_memory_monitor`/GPU benchmark/GPU A-B/
    统一脚本集群端到端复验）沿用 Phase 2C 残余。
16. **公共 API 精简（2026-12-19 晚；§11；提交 `f16697d` + `3df118b`；2026-12-20 更名 `dev`：`43da714`）**：
    顶层旧名 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`Objective`/`PhaseSpaceGenerator`
    等已移除（**破坏性变更**；迁移表 §11.5/§11.8、CHANGELOG 顶部）；内部/调试类型在
    `ctpwa._internal`（非公共、不承诺兼容；保留 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`
    别名与 `BACKEND`/`FALLBACK_REASON`）；`toymc` 来源仅 `genbod`/`genbod-weighted`/`tgen`（+兼容
    别名；对象重载仅 `_internal`）；`Objective` 类与 term 类不再顶层暴露（公共经
    `analysis.getObjective()` + `addGaussianConstraint`/`addQuadraticPenalty`）；C++
    `AmpEvaluator`/`AmpEvaluator.intensity` 的 docstring 已改为“内部稳定窄接口”（`Runtime.h`/
    `ExecutionPlan.h`/`ExecutionPlanApply.h`/`main.cu` 与 `test_runtime_boundaries` 同步）；
    `include/app/Analysis.h` 诊断注释改为“不进入公共 API”。最终门禁已归档：最终 CPU 全量
    `api_cpu_full_final.log` 890/0/63/1（734.00 s）、C++ host RC=0、GPU 13 批 864/10/1 等效
    （新批 48）、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B PASS 48.0 s（以上为
    f16697d 时代）。**43da714 更名轮已回填**：CPU/CUDA 构建（`dev_cpu_build2.log`/
    `dev_cuda_build1.log` RC=0）、定向 `dev_test1.log` 103 passed/9 skipped/110.86 s、CPU 最终全量
    `dev_cpu_full_final.log` 890/0/63/1（785.25 s，`DEV_CPU_FULL_RC=0`）、GPU 13 批 864/10/1
    （新批 48/303.37 s；+audit → 864/16/1）、golden/fingerprint/A-B 通过；C++ host 改名轮未重跑
    （沿用 `api_cpp_host.log` RC=0）。历史文档中旧公共 API 描述已加顶部注，历史数字与签收边界
    不变。

## 9. 签收边界与维护者交接

- **已完成（可核查）**：初版 Phase 3（P3.1–P3.6）与 Phase 4（P4.1–P4.5）实现（提交
  **`739340e`**；文档 **`0dc4a4c`**）；
  构建：CPU `_cpu.so` 15:19（`p34_cpu_build5.log` RC=0，`build_time=2026-12-19T07:18:32Z`）、
  CUDA `_cuda.so` 15:17（`p34_cuda_build1.log` RC=0，`build_time=2026-12-19T07:13:27Z`）；
  CPU 全量（最终测试文件）**883 passed / 0 failed / 63 skipped / 1 xfailed（709.90 s，RC=0；
  `p34_cpu_full_final2.log`；首次干净全量 `p34_cpu_full_final.log` 781.52 s 亦 883/0/63/1）**；
  C++ host
  **RC=0**（`p34_cpp_host.log`）；GPU 13 批 **858 passed / 10 skipped / 1 xfailed** 等效
  （实际执行累计 881/10/1）；GPU golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点、CPU A/B
  PASS（42.4 s）；Phase 4 兼容 49/7、扩展 185/1/1；NLL/Hessian 逐位、grad 最大差 6.4e-12；
  静态边界/分层/兼容断言（§5/§6）。
- **turn-17 复审修复（2026-12-19 晚；基线 `0dc4a4c`；提交 `458fa2c`）**：4 项修复已实现并
  完成最终门禁归档（`Objective.paramNames` 布局、Python `keep_alive`、`RuntimeContext` 构造
 异常 guard、Phase 3 元数据校验 + TGen 测试修正）；最终证据：CPU 全量 889/0/63/1、C++ host
  RC=0、GPU 13 批 863/10/1 等效（新批 47）、golden 4 配置 CHECK OK、fingerprint 7/7 一致、
  CPU A/B PASS（42.6 s）；Phase 3 20、Phase 4 27、audit 6（§10.6）。
- **公共 Python API 精简（2026-12-19 晚；用户要求；2026-12-20 更名 `dev`；§11）**：顶层公共仅
  4 个小写类 `ctpwa.decayinfo`/`dev`/`analysis`/`toymc` + `backend()`/`build_info()`（`__all__`
  精确 6 名；设备管理器 2026-12-20 起为 `dev`）；`Objective`/term 类、`PhaseSpaceSource` 族、
  `writeMC`、`RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime` 等移入 `ctpwa._internal`（非公共；
  保留 `DeviceManager`/`devicemanager` 等别名）；`toymc` 用
  `source="genbod"|"genbod-weighted"|"tgen"`；公共目标经 `analysis.getObjective()` +
  `addGaussianConstraint`/`addQuadraticPenalty`。**代码/测试提交**：`f16697d`（标题原文含
  `devicemanager`；43 files，+650/-406）+ **`3df118b`**（A/B 脚本兼容旧 parent）+ **`43da714`**
  （`refactor(api): rename public devicemanager to dev`；8 files，+26/-24），文档提交紧随
  `43da714`（上轮文档 `6ca7bc4`）。**f16697d 时代门禁（历史）**：CPU `_cpu.so` 20:22
  （`api_cpu_build3.log` RC=0）、CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；27,709,232 B）；
  `api_cpu_full_final.log` → 890/0/63/1，734.00 s，`API_CPU_FULL_RC=0`；C++ host RC=0；GPU 13 批
  864/10/1 等效（新批 48/307.40 s；+audit 6 skipped → 864/16/1）；golden 4 配置 CHECK OK、
  fingerprint 7/7 一致 0 坏点、CPU A/B PASS（48.0 s；首跑 `api_ab.log` 失败由 `3df118b` 修复）。
  **43da714 更名轮已回填**：CPU 最终全量 `dev_cpu_full_final.log` 890/0/63/1（785.25 s）、GPU 13 批
  864/10/1（新批 48/303.37 s；+audit → 864/16/1）、golden/fingerprint/A-B 通过、C++ host 未重跑
  （沿用 `api_cpp_host.log` RC=0）；旧顶层名移除为破坏性变更（迁移表 §11.5/§11.8）。
- **初版全部证据已归档**：最终 CPU 全量 `p34_cpu_full_final2.log`（883/0/63/1，709.90 s，RC=0）、
  GPU 新批整批重跑 **42 passed / 285.56 s**、GPU 13 批 858/10/1 等效、golden/fingerprint/A-B、
  兼容 49/7、扩展 185/1/1、逐位数值。
- **真实多卡/集群验证（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
  `c2a761a`）；全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed（1:37:27，B_RC=0；
  总 954）**、`multigpu_parity.py`/`multigpu_results.py` PASS；详见 §12。
- **PENDING（未跑/不宣称）**：大样本 G0、原生 float `.so`、CUDA alloc ledger、
  `test_memory_monitor`（40GB）、GPU benchmark、GPU A-B、统一 `job_validate_all.sh` 新资源/
  `run_tests_gpu.sh` 新接入的集群端到端复验；Python 自定义 source/term、nuisance/profile 拟合
  （F1）、TGen 多线程等残余见 §8。
- **正式签收**：G3/G4 的**正式签收待维护者确认**；本文件不代签，不写成“G3/G4 已签收”或
  “Phase 3/4 全部完成”。G0/G1/G2A/G2B/G2C 签收边界不变；Phase 2C 的 19 regions/账本/GPU 证据
  以 [2C notes](architecture-m2-phase2c-notes.md) 为准，不因 Phase 3/4 改写。
- **维护者交接**：如需复核，按 §4.2 专项命令 + §4.3 回归命令 + §10.6 复审修复命令 + §11.6
  公共 API 精简检查 +
  `tests/cpu_backend/build_and_run.sh` + `scripts/run_tests_gpu.sh`（13 批，第 13 批为新批）复跑；
  接口合同以 §2/§3/§10/§11 与头文件注释为准
  （`include/io/PhaseSpaceSource.h`、`TGenPhaseSpaceSource.h`、`EventWriter.h`、`ToyMC.h`、
  `include/fit/Objective.h`、`include/app/AnalysisObjective.h`/`ObjectiveBindings.h`）。

---

## 10. 复审修复（turn-17，2026-12-19 晚；审查 session-69ecb397 turn 17，基线 HEAD `0dc4a4c`）

> **背景**：初版（代码 `739340e` / 文档 `0dc4a4c`）归档后，独立复审 session-69ecb397 turn 17
> 提出 4 项修复建议：① `Objective.paramNames` 顺序 bug（**必修**）→ task-43；② Python Objective
> 生命周期 `keep_alive`（建议）→ task-43；③ `RuntimeContext` 构造异常清理 guard（Phase 2C
> 建议）→ task-45；④ Phase 3 frame/order 校验加固 + TGen `setSeed` 自比较测试修正（建议）→
> task-44。本轮修复已提交 **`458fa2c`**（14 files，+760 / -81，提交说明
> `fix(p34): address turn-17 review findings (paramNames order, Objective keep_alive,
> RuntimeContext guard, ToyMC metadata validation)`）。**状态：4 项修复已实现并完成最终门禁
> 归档（§10.6）；G3/G4 正式签收待维护者。** 本节不改写 §1–§9 的初版归档结论；与本节冲突处
> 以本节为准（如 `paramNames` 顺序、Objective 生命周期、参考系限制）。

### 10.1 复审意见逐条关闭矩阵

| 复审项 | 类别 / 任务 | 修复实现（文件/要点） | 测试 | 本地证据 | 最终证据 / 残余 |
|---|---|---|---|---|---|
| ① `Objective.paramNames` 顺序 | 必修 / task-43 | `src/app/AnalysisObjective.cu`：`AnalysisModelBackend::paramNames()` 改为 `Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[n..]`（不再逐耦合交错）；`AnalysisObjective.h` 注释同步；`analysis.getParamNames()` 不变 | `test_objective_param_names_multi_coupling_order_and_coordinates`（with_trans/eff2/constraints_free，参数化 3）；`_full_model_names`/baseline 断言同步 | 本地 CPU 定向 **27 passed/10.58 s**（Phase 4 两文件；`tmp/phase4_task43_cpu_tests.log`）；最终 CPU 27/10.58 s、GPU 27/41.82 s（§10.6） | 下游若依赖初版错误顺序需调整；`analysis.getParamNames()` 公共行为不变 |
| ② Python Objective 生命周期 | 建议 / task-43 | `src/app/main.cu`：`analysis.getObjective` 加 `pybind11::keep_alive<0, 1>()`；`src/app/ObjectiveBindings.cu`：`Objective(ana,...)`（现为 `ctpwa._internal.Objective`，原 `ctpwa.Objective`）new-style 构造加 `keep_alive<1, 2>()`；C++ `AnalysisModelBackend` 仍非 owning | `test_objective_keep_alive_analysis_lifetime`（refcount 增量 + weakref：`del ana` 后两入口 Objective 仍可 value/gradient；释放一个仍有另一持有；全释后可回收） | 本地 CPU 定向通过（含在 27 passed 内）；最终见 §10.6 | C++ 调用方仍须保证 analysis 存活；Python 由 keep_alive 持住 |
| ③ `RuntimeContext` 构造异常 guard | Phase 2C 建议 / task-45 | `src/runtime/Runtime.cu`：`release_amp_calc_if_context_ok`（探测 context 有效后释放 AmpCalc 持久缓冲并恢复设备）+ `RuntimeContextConstructionGuard`（构造作用域 guard，异常 release、成功 `disarm`）；析构复用同一 helper；仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`（blocks+varEqual 后、validate 前抛） | `test_runtime_boundaries.py` 静态白名单仅允许该测试钩子；`test_p2c_allocation_audit.py` 第 6 项 `test_runtime_context_construction_failure_releases_ampcalc`（CPU 真实台账） | `rev_runtime_guard_test.log` **1 passed/1.26 s**；失败构造 ledger：**peak=507,880B、live=0、allocs=3/frees=3**；正常 evaluator 后 live=0；`rev_lead_cpu1.log` audit 6 + boundaries 33 = **39 passed/16.60 s** | 仅测试钩子；CUDA 默认 alloc ledger 不跟踪（CPU 真实台账）；Phase 2C 正式签收边界不变 |
| ④ Phase 3 元数据校验 + TGen 测试修正 | 建议 / task-44 | `include/io/PhaseSpaceSource.h`：`kMotherRestFrameName`/`formatFinalStateOrder`/`validatePhaseSpaceReferenceFrame`/`validatePhaseSpaceSourceMetadata`；`include/io/RejectionSampler.h`：`expected_final_state_order`/`expected_frame`；`src/io/RejectionSampler.cu` 逐批校验；`src/io/ToyMC.cu` 构造/generate 共用 helper、`frame()` 返回 `frame_name`；`tests/test_phase3_toymc.py` 修 `b4` vs `b` 自比较 + 新增 metadata wiring static | `test_phase3_toymc.py` **20 tests**；`test_rejection_sampler.cpp` 第 10–11 组（helper 单测 + fake source 负例） | `p34_t44_phase3_cpu.log` **20 passed/83.45 s**；`p34_t44_boundaries_cpu.log` **62 passed/12.71 s**；`rev_cpp_host.log` `[test_rejection_sampler] all checks passed`；最终见 §10.6 | 参考系仅 `mother_rest`；Python 自定义 source 子类仍不支持；legacy `generate_flat` 忽略 expected 字段 |

### 10.2 `Objective.paramNames` 布局修正（task-43，必修）

- **问题**：`params` 的真实布局是 **`[全部 Re | 全部 Im | θ]`**（`Re_0..Re_{n-1}, Im_0..Im_{n-1},
  θ...`，与 `getNLL`/`getHessian` 一致）；初版 `AnalysisModelBackend::paramNames()` 误把每对
  `Re/Im` 交错输出（`Re0, Im0, Re1, Im1, ...`），导致 `Objective.paramNames` 与真实坐标不符。
- **修复**：`src/app/AnalysisObjective.cu` 先循环全部 `Re(raw[i])`、再循环全部 `Im(raw[i])`、
  最后 `raw[nVector..]`；`include/app/AnalysisObjective.h` 头注释同步；`Objective.paramNames`
  长度仍等于 `nParams`；`analysis.getParamNames()` 公共行为/顺序不变（仍 `nVector+nTheta` 个
  名字）。
- **回归**（`test_objective_param_names_multi_coupling_order_and_coordinates`，参数化 3 个
  `nVector>=2` 配置）：
  - `with_trans`（`nVector=4`）、`eff2`（`nVector=2`）、`constraints_free`：显式断言
    `paramNames == [Re(raw[0..n-1])] + [Im(raw[0..n-1])] + raw[n..]`；`paramNames[:n]` 全
    `Re`、`[n:2n]` 全 `Im`、`[2n:]` 为 θ；`ana.getParamNames()` 与默认 `getObjective()` 一致；
  - 独立 name→全局下标映射：`Re(raw_i)→i`、`Im(raw_i)→nVector+i`、`θ_j→nVector+j`，逐下标核对；
  - 合成项坐标验证：在全局下标 `1`（`Re(c1)`）、`nVector+1`（`Im(c1)`）、`2*nVector`
    （首个 θ）上分别挂 `GaussianConstraintTerm`/`QuadraticPenaltyTerm`，核对 value/gradient/
    Hessian 的解析值与非零位置 `[i_re, i_im, i_th]` 对应 `[Re(raw[1]), Im(raw[1]), raw[nv]]`；
  - nuisance 追加在完整 `[Re|Im|θ]` 之后（`paramNames == expected + ["nuis"]`，长度 == `nParams`）；
  - `test_objective_baseline_matches_analysis[simple,eff2]` 的 `_full_model_names` 与顺序断言
    同步改为 `[全部 Re | 全部 Im | θ]`（eff2 的 `nVector=2` 可区分交错与全 Re→全 Im）。
- **影响**：仅修正初版新 API 的 `Objective.paramNames` 顺序；`analysis.getParamNames()`、
  `getNLL`/`getHessian`、参数向量布局不变（`Objective.paramNames` 与真实坐标现在一致）。

### 10.3 Python Objective 生命周期 `keep_alive`（task-43，建议）

- **问题**：`AnalysisModelBackend` 持非 owning `analysis*`；Python 侧若先 `del ana` 而 Objective
  仍存活，backend 会悬空。
- **修复**：
  - `src/app/main.cu` 的 `analysis.getObjective` 绑定加 `pybind11::keep_alive<0, 1>()`：返回的
    Objective 持住 `self`（analysis）；
  - `src/app/ObjectiveBindings.cu` 的 `Objective(analysis, ...)` 构造（**现为
    `ctpwa._internal.Objective`**，原 `ctpwa.Objective`；公共 API 精简后仅 `_internal`，§11；
    手工 `initimpl::construct` 的 new-style ctor 索引约定：1=self、2=第一个用户参数 analysis）加
    `pybind11::keep_alive<1, 2>()`；
  - `include/app/AnalysisObjective.h` 注释：C++ `AnalysisModelBackend` 仍非 owning，C++ 调用方
    保证 analysis 生命周期；Python 由 keep_alive 持住。
- **回归**（`test_objective_keep_alive_analysis_lifetime`）：
  - `sys.getrefcount(ana)`：`ana.getObjective()` 后 +≥1、`ctpwa._internal.Objective(ana)`（原
    `ctpwa.Objective`）后 +≥2（keep_alive 生效的直接证据）；
  - `weakref.ref(ana)` + `del ana; gc.collect()` 后 `ref() is not None`；两入口 Objective 的
    `value`/`gradient` 仍与基线一致（backend 未悬空）；
  - 释放一个 Objective 后 analysis 仍由另一个持有；全部释放 + `gc.collect()` 后 `ref() is None`
    （无 keep_alive 环泄漏）；
  - 覆盖 `analysis.getObjective` 与 `ctpwa._internal.Objective(ana)` 两条 Python 入口。
- **残余**：C++ `AnalysisModelBackend` 仍非 owning（C++ 调用方须自行保证存活）；不缓存全局
  Objective；`analysis_get_objective` 仍每次新建 Objective。

### 10.4 `RuntimeContext` 构造异常保护（task-45，Phase 2C 建议）

- **问题**：`RuntimeContext` 构造中途抛异常时 C++ 不会调用其析构函数；`AmpCalc` 析构按设计不
  释放设备内存，已 `addBlock` 的持久 metadata/aux 会泄漏。
- **修复**（`src/runtime/Runtime.cu`）：
  - `release_amp_calc_if_context_ok(AmpCalc&)`：在 CUDA 上下文仍有效（`cudaGetDevice` +
    `cudaFree(nullptr)` 探测成功）时 `amp_calc.release()` 并恢复设备；失败/退出期则交驱动回收；
  - `RuntimeContextConstructionGuard`：构造作用域 guard，构造异常时析构自动调用上述 helper；
    构造末尾（`validate_context_theta_slots` 通过后）`disarm()`；
  - `RuntimeContext::~RuntimeContext()` 复用 `release_amp_calc_if_context_ok`（与异常路径同一实现）；
  - 仅测试故障注入钩子：`CTPWA_TEST_FAIL_RUNTIME_CTX`（任意非空且非 `"0"` 值启用；在
    `addBlock` + `applyVarEqual` 之后、`validate_context_theta_slots` 之前抛
    `"RuntimeContext: injected construction failure"`）；正常路径不设置该 env；
  - `tests/test_runtime_boundaries.py` 静态检查：仅白名单 `CTPWA_TEST_FAIL_RUNTIME_CTX`，其余
    `Runtime.cu` 内 `getenv` 仍禁止（策略/布局/容量在计划/构造期冻结，不因该钩子放宽）。
- **回归/证据**（`tests/test_p2c_allocation_audit.py::test_runtime_context_construction_failure_releases_ampcalc`）：
  - `RuntimeBuilder(info).makeEvaluator()` 在 `simple.yml`、开启 `CTPWA_TEST_FAIL_RUNTIME_CTX=after_blocks`
    后抛 `RuntimeError`（含 "injected construction failure"）；
  - CPU 真实 AllocLedger 台账：失败构造 **peak=507,880B**（证明异常发生在已分配之后）、
    **live=0 / live_bytes=0**、**allocs=3 / frees=3**；
  - 正常（不设钩子）`makeEvaluator` + 一次 `intensity` + 释放后 `live=0`（guard 不影响正常路径）；
  - `rev_runtime_guard_test.log`：**1 passed / 1.26 s**；audit 6 tests（`rev_lead_cpu1.log` 39
    passed = audit 6 + `test_runtime_boundaries` 33，16.60 s）；
  - `p34_t44_boundaries_cpu.log` = `test_runtime_boundaries` + `test_architecture_boundaries` +
    `test_m2_boundaries` → **62 passed / 12.71 s**。
- **残余**：CPU 真实台账验证（CUDA 默认构建不跟踪 alloc ledger，沿用 Phase 2C 边界）；该 env
  仅测试故障注入，不参与策略/布局/容量；Phase 2C 正式签收边界不变（2C notes 未在本轮写域内，
  构造异常保护以本节为准）。

### 10.5 Phase 3 元数据校验加固 + TGen 测试修正（task-44，建议）

- **问题**：初版 `ToyMC` 只做零散 `source.final_state_order`/`nFinal`/`frame.name` 非空检查；
  `RejectionSampler` 只在批次之间比较 order/frame，不拒绝非 `mother_rest`/期望 order 不符，
  且非 `mother_rest` 参考系语义未明确；TGen `setSeed` 测试把 `b` 与自身比较（恒真）。
- **修复**：
  - `include/io/PhaseSpaceSource.h` 新增共享纯 host 校验：
    `kMotherRestFrameName="mother_rest"`、`formatFinalStateOrder`、
    `validatePhaseSpaceReferenceFrame`、`validatePhaseSpaceSourceMetadata`（含便捷重载）；拒绝
    非 `mother_rest`/空 frame/期望 order 不匹配/`nFinal` 不符/`weightMax` 非正非有限/expected
    order 空/空名/重名；
  - `include/io/RejectionSampler.h`：`RejectionSamplerCtx` 新增可选
    `expected_final_state_order`/`expected_frame`；`src/io/RejectionSampler.cu` 在消费 RNG 前
    预校验期望元数据，每批 `b.validate()` 后逐批校验 frame（未设 `expected_frame` 也拒绝非
    `mother_rest`）与 expected order，保留批次间 order/frame 一致性检查；错误消息含批次号
    `batch #k` 与期望/实际值；
  - `src/io/ToyMC.cu`：构造与 `runToyMCGenerate` 共用 `validatePhaseSpaceSourceMetadata`；
    ToyMC 生成时写 `expected_final_state_order`/`expected_frame` 给 sampler；`ToyMC::frame()`
    返回 `impl_->frame_name`（`mother_rest`）；ToyMC 明确仅支持 `mother_rest`；
  - `tests/cpu_backend/test_rejection_sampler.cpp`：新增第 10 组（共享 helper 合法/非法用例 +
    `formatFinalStateOrder`）与第 11 组（fake source 负例：批次 `frame=lab`、order 不匹配、
    批次间 order/frame 变化、expected frame 非 `mother_rest` 在进批次前报错、expected order 为空）；
  - `tests/test_phase3_toymc.py`：修 `test_tgen_source_weights_repro_and_grandom_restore` 的
    自比较（`b4` vs `b`，momenta + base_weights）；新增
    `test_phase3_metadata_validation_wiring_static`（helper 存在性、ToyMC 两处调用、sampler
    expected 字段/逐批 token、仅 `mother_rest` 语义）。
- **本地证据**：`p34_t44_phase3_cpu.log` **20 passed / 83.45 s**；`rev_cpp_host.log` 中
  `[test_rejection_sampler] all checks passed`（含 10–11 组）；`p34_t44_boundaries_cpu.log`
  62 passed/12.71 s；`p34_t44_mc_compat_cpu.log`（MC/amp/sampling 兼容回归，见 §10.6）。
- **残余**：参考系仅 `mother_rest`（lab/boosted 等未实现）；Python 自定义 source 不能继承
  `PhaseSpaceSource`（无 trampoline）；legacy `generate_flat` 无批次元数据、忽略 expected 字段；
  `analysis.generateMC` 走内建 GENBOD（`mother_rest`）不受影响。

### 10.6 测试与最终门禁矩阵（turn-17；2026-12-19 晚；提交 `458fa2c`）

> 代码/测试提交 **`458fa2c`**（`fix(p34): address turn-17 review findings (paramNames order,
> Objective keep_alive, RuntimeContext guard, ToyMC metadata validation)`；14 files，+760 / -81）；
> 文档提交紧随代码 `458fa2c`。下表均为 turn-17 最终构建/门禁记录。
> **注（2026-12-19 晚公共 API 精简后）**：新增 `test_public_objective_via_analysis_only`，
> `test_phase4_objective.py` 16 → 17、Phase 4 合计 27 → 28、总收集 953 → 954；本轮最终
> 构建/门禁数字见 §11.6（CPU/GPU/golden/A-B 均已回填），本节保留 turn-17 归档数字。

| 项 | 结果 / 说明 |
|---|---|
| 测试收集 | `953 tests collected`（初版 947；+6 = Phase 3 +1、Phase 4 objective +4、audit +1） |
| 代码改动范围 | 14 files，+760 / -81（`Runtime.cu`、`PhaseSpaceSource.h`、`RejectionSampler.*`、`ToyMC.cu`、`AnalysisObjective.*`、`ObjectiveBindings.cu`、`main.cu`、`test_rejection_sampler.cpp`、`test_phase3_toymc.py`、`test_phase4_objective.py`、`test_p2c_allocation_audit.py`、`test_runtime_boundaries.py` 等） |
| CPU 构建 | 17:20 重建 **RC=0**（`build/rev_cpu_build1.log`；`_cpu.so` 17:20；`build_info`: `git_revision=0dc4a4c-dirty`、`build_time=2026-12-19T09:19:58Z`；构建时工作树=`458fa2c` 内容） |
| CUDA 构建 | 17:25 重建 **RC=0**（`build/rev_cuda_build1.log`；`_cuda.so` **27,640,800 B**；`build_time=2026-12-19T09:22:26Z`，`git_revision=0dc4a4c-dirty`） |
| Phase 3 专项 | CPU：`test_phase3_toymc.py` **20 passed / 83.45 s**（`build/p34_t44_phase3_cpu.log`）；GPU：**20 passed / 253.66 s**（`build/rev_phase3_gpu.log`） |
| Phase 4 专项 | CPU：`test_phase4_objective.py` 16 + `test_phase4_fit_driver.py` 11 = **27 passed / 10.58 s**（`tmp/phase4_task43_cpu_tests.log`）；GPU：**27 passed / 41.82 s**（`build/rev_phase4_gpu.log`） |
| audit / boundaries | `test_p2c_allocation_audit.py` **6**（+1 构造异常台账）+ `test_runtime_boundaries.py` 33 = **39 passed / 16.60 s**（`build/rev_lead_cpu1.log`）；boundaries 组合（runtime/architecture/m2）**62 passed / 12.71 s**（`p34_t44_boundaries_cpu.log`） |
| RuntimeContext 构造失败台账 | peak=**507,880B**、live=0、allocs=**3**/frees=**3**；正常 evaluator 后 live=0（`rev_runtime_guard_test.log` **1 passed/1.26 s**） |
| C++ host | `tests/cpu_backend/build_and_run.sh` **RC=0**（`build/rev_cpp_host.log`）：`[cpu-backend] ALL PASSED`；`test_rejection_sampler` all checks passed（含 helper 单测 + fake-source 负例）；`test_fit_workspace_bytes` all 142 checks passed；`test_model_host_only` checks=11975 failures=0；`test_fit_execution_plan` all passed；`test_phsp_chunk`/`test_result_writer`/`test_event_counts`/`test_output_window`/`test_decay_desc`/`test_perm_topology` 全过 |
| CPU 全量（最终，无并发干净） | `build/rev_cpu_full_final2.log` → **889 passed / 0 failed / 63 skipped / 1 xfailed，685.16 s（11:25），`CPU_FULL_RC=0`**；较初版 +6 = Phase 3 +1 + Phase 4 objective +4 + audit +1，skip/xfail 不变 |
| CPU 全量（首轮并发，已弃用） | `build/rev_cpu_full_final.log` → **2 failed / 887 passed / 63 skipped / 1 xfailed，717.33 s（RC=1）**；失败仅 `test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]` 与 `test_numerical.py::test_hessian_fd_report_mult_factor`（均 Hessian FD 容差；与 GPU 批并发期间抖动）；空闲单跑两例 **2 passed / 3.66 s**（`build/rev_fd_flake_rerun.log`）；**不作为通过证据** |
| GPU 13 批（唯一汇总） | `rev_gpu_part1.log`：M1 基线/状态 92+1skip（97.79 s）、Phase2C 33（130.67 s）、M2 运行期 135（239.34 s）、M2 状态/写结果 58（256.09 s）；`rev_gpu_part2.log`：数值核心 48+1xfail（71.82 s）、精度档 12+2skip（44.66 s）、份额/矩阵/写出 45+3skip（213.45 s）、模型/约束 38（51.56 s）、插值/嵌套 5（26.58 s）、phsp/干涉 22（152.11 s）；`rev_gpu_part3.log`：端到端/其它 99+4skip（154.98 s）、M1 模型/计划 229（250.91 s）；新批 `rev_gpu_p34_batch.log` **47 passed / 266.90 s**（Phase3 20 + Phase4 27）+ `test_p2c_allocation_audit.py` **6 skipped**（CPU-only，rc=0）。**唯一 13 批等效 = 863 passed / 10 skipped / 1 xfailed**（12 旧批 816/10/1 + 新批 47）；计入 GPU 上 CPU-only audit 6 skipped 则 **863/16/1** |
| GPU 补充（重叠，不计入唯一汇总） | `rev_phase3_gpu_compat.log` 37 passed/4 skipped/67.35 s；`rev_phase3_gpu_mc_compat2.log` 2 passed/21.55 s；`rev_phase3_gpu.log` 20；`rev_phase4_gpu.log` 27 |
| golden / fingerprint / A-B | **已重跑通过**：GPU golden `rev_gpu_evidence.log` → **CHECK OK: 4 configs match**（golden_rc=0）；fingerprint `rev_gpu_fp.json` vs `p34_gpu_fp2.json` → **7/7 配置一致、0 坏点**（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤9.040e-10；cmp_rc=0）；CPU clean-parent A/B `rev_ab.log` → **overall PASS (expected differences only)**，unexpected_problems none，42.6 s；fresh `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 已恢复旧基线 |
| 兼容/扩展回归 | 初版兼容 49/7 与扩展 185/1/1 保留；turn-17 后由最终 CPU 全量（889/0/63/1）覆盖；`p34_t44_mc_compat_cpu.log` 23 passed/9 skipped/7.09 s；`p34_t44_mc_compat2_cpu.log` 2 passed/4.94 s |
| 日志索引 | `rev_cpu_build1.log`、`rev_cuda_build1.log`、`rev_cpp_host.log`、`rev_lead_cpu1.log`、`rev_runtime_guard_test.log`、`p34_t44_phase3_cpu.log`、`p34_t44_boundaries_cpu.log`、`p34_t44_mc_compat*.log`、`rev_fd_flake_rerun.log`、`rev_cpu_full_final.log`、`rev_cpu_full_final2.log`、`rev_phase3_gpu*.log`、`rev_phase4_gpu.log`、`rev_gpu_part1/2/3.log`、`rev_gpu_p34_batch.log`、`rev_gpu_evidence.log`、`rev_gpu_fp.json`、`rev_ab.log` |

### 10.7 turn-17 残余边界与签收状态

- **CPU 全量并发抖动记录**：首轮 `build/rev_cpu_full_final.log` 与 GPU 批并发运行，出现 2 个
  Hessian FD 容差失败（`test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]`、
  `test_numerical.py::test_hessian_fd_report_mult_factor`；2 failed / 887 passed / 63 skipped /
  1 xfailed，717.33 s，RC=1）；空闲单独重跑两例 **2 passed/3.66 s**
  （`build/rev_fd_flake_rerun.log`），与已知 CPU FD/线程抖动一致；**该次全量已弃用**，
  不作为通过证据。最终证据为无并发干净重跑 `build/rev_cpu_full_final2.log`：
  **889 passed / 0 failed / 63 skipped / 1 xfailed（685.16 s，`CPU_FULL_RC=0`）**。
- **残余**：C++ `AnalysisModelBackend` 仍非 owning（Python 由 keep_alive 兜底）；参考系仅
  `mother_rest`；`CTPWA_TEST_FAIL_RUNTIME_CTX` 仅测试钩子；Python 自定义 source/term 子类不
  支持；nuisance/profile 拟合留 F1；**真实多卡/集群已由 2×A100-40GB 验证（2026-12-20，job
  1216779/1231296；全量 888/65/1/0、parity/results PASS，见 §12）**；大样本 G0/原生 float
  `.so`/CUDA alloc ledger/`test_memory_monitor`/GPU benchmark/GPU A-B/统一脚本集群端到端复验
  仍未跑。
- **签收状态**：turn-17 4 项修复已实现并完成最终门禁归档（提交 `458fa2c`）；**G3/G4 正式签收
  仍待维护者**，本文件不代签；G0/G1/G2A/G2B/G2C 签收边界不变。

---

## 11. 公共 Python API 精简（2026-12-19 晚；用户要求；2026-12-20 设备管理器更名 `dev`）

> **背景**：用户要求 main/顶层接口简化——公共只保留 4 个小写类 + 必要的 `backend()`/
> `build_info()`；其余实现/测试/调试类型移入 `ctpwa._internal`（下划线、**非公共 API**，仅供
> 测试/高级/调试；保留旧 CamelCase 别名）；`toymc` 来源用 `source=` 字符串；`Objective` 不再
> 顶层暴露。**更名历史（2026-12-20 凌晨；用户要求）**：`f16697d` 初始公共简化时设备管理器
> 公共名为 `ctpwa.devicemanager`；**`43da714`**（`refactor(api): rename public devicemanager
> to dev`；8 files，+26/-24）进一步更名 **`ctpwa.dev`**（`__all__` 更新；旧顶层
> `ctpwa.devicemanager` 移除；`_internal` 保留 `DeviceManager`/`devicemanager` 别名；C++ 内部
> `DeviceManager` 类型不变）。**状态：实现已提交 `f16697d`**（`refactor(api): simplify public
> facade to decayinfo/devicemanager/analysis/toymc`——f16697d 原文提交标题，当时公共名含
> `devicemanager`；43 files，+650/-406；移除误入的备份二进制）+ **`3df118b`**
> （`fix(ab): keep ab_m1_capture compatible with pre-simplification parent`；仅 A/B 脚本）+
> **`43da714`**（更名），文档提交紧随 `43da714`（上轮文档 `6ca7bc4`）；**f16697d 时代最终门禁
> （历史）已回填**：CPU `_cpu.so` 20:22
> （`api_cpu_build3.log` RC=0）、CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；
> 27,709,232 B）；**最终 CPU 干净全量 `api_cpu_full_final.log` → 890 passed / 0 failed /
> 63 skipped / 1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**（`api_cpu_full2.log`
> 787.32 s 同结果旁证）；C++ host `api_cpp_host.log` **RC=0**；GPU 13 批 **864 passed /
> 10 skipped / 1 xfailed**（新批 48/307.40 s；+audit 6 skipped → 864/16/1）；golden
> `api_gpu_evidence.log` **CHECK OK: 4 configs match**；fingerprint `api_gpu_fp.json` **7/7
> 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤2.692e-10）；CPU A/B `api_ab2.log`
> **overall PASS（expected differences only，unexpected none，48.0 s）**（首跑 `api_ab.log` 因
> head 新 capture 脚本用 `ctpwa.decayinfo` 驱动旧 parent `.so` 失败，已由 `3df118b` 修复）。
> **43da714 更名轮已回填**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；**6,841,928 B**；
> `git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37
> （`dev_cuda_build1.log` RC=0；**27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；定向
> `dev_test1.log` **103 passed/9 skipped/110.86 s**（test_cpu_api 9 pass+1 skip 等 6 文件；收集
> 954）；**CPU 最终全量 `build/dev_cpu_full_final.log` → 890 passed / 0 failed / 63 skipped /
> 1 xfailed in 785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；**GPU 13 批唯一 864 passed / 10 skipped /
> 1 xfailed**（新批 `dev_gpu_p34_batch.log` **48 passed/303.37 s**；+audit 6 skipped → 864/16/1；
> part1/2/3 见 §11.6）；**golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点（hess ≤3.347e-10）、
> CPU A/B PASS 48.5 s**；**C++ host 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；文档提交紧随
> `43da714`；G3/G4（及既有 Gate）正式签收待
> 维护者。本节不改写 §1–§10 的既有证据/数字与签收边界；**公共面以本节为准**（与历史描述冲突
> 处按本节，更名细节见 §11.8）。

### 11.1 公共面（`ctpwa.__all__` 精确 6 名）

| 公共名字 | 类型 | 用途 |
|---|---|---|
| `ctpwa.decayinfo(config)` | 类（pybind 名 `decayinfo`） | 静态模型/配置解析/参数视图（不读 data/phsp/bkg） |
| `ctpwa.dev()`（2026-12-20 前短期为 `devicemanager()`） | 类（pybind 名 `dev`） | 设备探测、精度/显存查询、容量估算 |
| `ctpwa.analysis(config, fit_mode=0)` | 类（pybind 名 `analysis`） | 分析组合根：数据/NLL/Hessian/输出/兼容 MC；`getObjective()` 返回拟合目标 |
| `ctpwa.toymc(decay_or_config, plan=None, source="genbod", seed=0, spec=None)` | 类（pybind 名 `toymc`） | 独立 ToyMC；`source` 选内建来源 |
| `ctpwa.backend()` | 函数 | 当前后端 `'cuda'`/`'cpu'` |
| `ctpwa.build_info()` | 函数 | 构建信息字典 |

`ctpwa.__all__ == ["decayinfo","dev","analysis","toymc","backend","build_info"]`；
`dir(ctpwa)` 中非下划线公共名与此一致（`__version__` 是包元数据）。`ctpwa.diagnostics` 仍是
独立公开子模块（`from ctpwa.diagnostics import analyze_hessian`），不在 4 类之列。旧
`ctpwa.DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`RuntimeBuilder`/`Objective`/
`PhaseSpaceGenerator` 等**不再**是顶层公共 API（`devicemanager` 为 f16697d–6ca7bc4 期间公共名，
`43da714` 更名 `dev`）。

### 11.2 `ctpwa._internal`（非公共 API，测试/高级/调试）

- `ctpwa/__init__.py` 创建 `_types.ModuleType("ctpwa._internal")` 并注册到 `sys.modules`；
  转发选中后端模块的**全部非下划线符号**，并保留别名 `DecayInfo`/`DeviceManager`/
  `devicemanager`/`ToyMC`（与公共小写类指向同一 pybind 类型；`DeviceManager` 与
  `devicemanager` 均指向 `ctpwa.dev`）以及 `BACKEND`/`FALLBACK_REASON`；
- 含 `RuntimeBuilder`/`RuntimeSpec`/`AmpEvaluator`/`AmplitudeRuntime`/
  `AmplitudeDerivativeBlock`/`ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/
  `ThetaBindings`/`ThetaSlot`/`Profile`/`PhaseSpaceGenerator`/`PhaseSpaceSource`/
  `GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/`PhaseSpaceBatch`/`Objective`/
  `LikelihoodTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/`ObjectiveEvaluation`/
  `writeMC`/`ChainView` 等；**不在公共文档/公共用法中承诺兼容，可能随重构调整**；
- `AmpProgram`/`AmpCalc`/`DevBuffer`/`MultiGpuStorage`/`FitSnapshot`/`ExecutionBackend`
  仍不绑定（既非公共也非 `_internal`）；`ModelPlan`/`Plan` 不导出；
- `test_cpu_api.py` 断言 `__all__` 精确 6 名、4 类均为小写、`devicemanager`/`DeviceManager`
  等旧名不在顶层、`_internal` 转发后端全部非下划线符号且 `DecayInfo is ctpwa.decayinfo`、
  `DeviceManager is ctpwa.dev`、`devicemanager is ctpwa.dev`、`ToyMC is ctpwa.toymc`。

### 11.3 `toymc` 公共来源字符串

`ctpwa.toymc(decay_or_config, plan=None, source="genbod", seed=0, spec=None)`（`decayinfo` 或
config path；`plan` 接受 `None`/int `fit_mode`/内部 `ParameterizationSpec`/`ParameterPlan`；
`spec` 接受 `None`/dict/内部 `RuntimeSpec`）：

| `source=` | 行为 | `sourceName` | `stats.generator` |
|---|---|---|---|
| `"genbod"`（默认；别名 `genbod-flat`/`flat`/空） | 内建 GENBOD 平坦候选 | `genbod` | `genbod` |
| `"genbod-weighted"`（别名 `genbod_weighted`/`weighted`） | GENBOD proposal 权重作 `base_weights` | `genbod-weighted` | `genbod-weighted` |
| `"tgen"`（别名 `tgenphasespace`/`tgen-phase-space`） | ROOT `TGenPhaseSpace`（≤18 末态；`Generate()` 权重保留） | `tgenphasespace` | `tgenphasespace` |

- 大小写不敏感；未知 `source` 显式 `ValueError`（消息含 `unknown source` 与支持列表）；
- `toymc(info, source="tgen")` 内部构造 `TGenPhaseSpaceSource`；`toymc(info, source="genbod")`
  等价默认；`toymc(info, source="genbod-weighted")` 等价 `weighted_proposal=True`；
- 高级/内部仍可经 `ctpwa._internal.PhaseSpaceSource` 对象重载传来源
  （`toymc(info, source=_internal.GenbodPhaseSpaceSource(...))`；等价旧 `ToyMC` 别名）；
- `mother_rest` 元数据校验、非线程安全、`gRandom` 接管/恢复、`base_weights`/`trials`/`Imax`
  语义均不变（§2/§10.5）；`analysis.generateMC`/`writeMC` 公共方法保留，内部走同一编排。

### 11.4 `Objective` 公共用法（不再顶层暴露）

- 公共用户只经 `ana.getObjective(nuisance_names=[], include_nll=True)` 获取目标对象
  （`value`/`gradient`/`hessian`/`valueAndGrad`/`evaluate`/`termNames`/`nParams` 等）；
- 合成项用便捷方法（无需构造 term 类）：
  - `obj.addGaussianConstraint(indices, mean, sigma, name="")`（`0.5 * Σ ((p[i]-mean)/sigma)²`）；
  - **新增** `obj.addQuadraticPenalty(indices, center, weight=1.0, name="")`
    （`0.5 * Σ weight_i (p[i]-center_i)²`；`weight` 可标量或逐项；其余 term 管理方法
    `addTerm`/`removeTerm`/`clearTerms`/`termNames` 仍可用）；
- `Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/
  `ObjectiveEvaluation` 仅在 `ctpwa._internal`（非公共；测试/高级）；`Objective` 构造与
  `keep_alive<1,2>` 仍存在但只经 `_internal`；公共 `getObjective` 的 `keep_alive<0,1>` 不变；
- 新增公共面回归 `test_phase4_objective.py::test_public_objective_via_analysis_only`：
  `ana.getObjective(include_nll=False)` + 两个便捷 `add*` 的 value/gradient/Hessian 与解析
  预期一致、`termNames == ["g0","q1"]`、默认 `getObjective()` 仍含 NLL；`test_phase4_objective.py`
  由 16 → **17 tests**，Phase 4 合计 **28**（17+11；§11.6）；`Objective` 类不在顶层的断言并入
  `test_objective_layering_static`。

### 11.5 迁移表与破坏性变更

**破坏性变更**：旧顶层 `ctpwa.DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`Objective`/
`PhaseSpaceGenerator`/`RuntimeBuilder`/`AmpEvaluator` 等已移除；依赖它们的脚本/测试需按表迁移
（`_internal` 保留 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 别名与全部后端符号作为
测试/高级应急入口，但不承诺兼容）。C++ 类名/接口（含 `DeviceManager`）、CLI、ROOT 输出与数值
语义不变；设备管理器公共名 2026-12-20 起为 `ctpwa.dev`（`43da714`）。

| 旧顶层用法 | 新公共用法 | `ctpwa._internal`（测试/高级） |
|---|---|---|
| `ctpwa.DecayInfo(cfg)` | `ctpwa.decayinfo(cfg)` | `DecayInfo`（别名） |
| `ctpwa.DeviceManager()` | `ctpwa.dev()` | `DeviceManager`/`devicemanager`（别名） |
| `ctpwa.devicemanager()`（f16697d–6ca7bc4 期间公共名） | `ctpwa.dev()` | `devicemanager`（别名） |
| `ctpwa.ToyMC(info, ...)` | `ctpwa.toymc(info, ...)` | `ToyMC`（别名） |
| `ctpwa.ToyMC(info, source=ctpwa.TGenPhaseSpaceSource(...))` | `ctpwa.toymc(info, source="tgen")` | `TGenPhaseSpaceSource` |
| `ctpwa.ToyMC(info, source=ctpwa.GenbodPhaseSpaceSource(..., weighted_proposal=True))` | `ctpwa.toymc(info, source="genbod-weighted")` | `GenbodPhaseSpaceSource` |
| `ctpwa.PhaseSpaceGenerator(cfg)` | 公共不暴露（用 `toymc`/`analysis.generateMC`） | `PhaseSpaceGenerator` |
| `ctpwa.Objective(ana, ...)` | `ana.getObjective(...)` | `Objective` |
| `ctpwa.QuadraticPenaltyTerm` / `ctpwa.GaussianConstraintTerm` | `obj.addQuadraticPenalty(...)` / `obj.addGaussianConstraint(...)` | `QuadraticPenaltyTerm`/`GaussianConstraintTerm` |
| `ctpwa.RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/`AmplitudeDerivativeBlock`/`ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/`Theta*`/`Profile` | — | 同名 `_internal.*` |
| `ctpwa.writeMC`（模块级） | `toy.write(...)` 或 `analysis.writeMC(...)` | `writeMC` |
| `ctpwa.BACKEND` / `ctpwa.FALLBACK_REASON` | `ctpwa.backend()` / `ctpwa.build_info()` | `BACKEND` / `FALLBACK_REASON` |

### 11.6 测试/示例/脚本迁移与证据（最终）

- **公共面与边界测试**：`test_cpu_api.py` 10 tests（`test_public_facade_is_minimal_and_internal_namespace_forwards_backend`、
  `test_documented_api_present` 等）；`test_architecture_boundaries.py` 10 tests
  （`test_public_model_api_surface`：`decayinfo` 公共、计划/绑定类型仅 `_internal`）；
  `test_runtime_boundaries.py` 33 tests（新增 `test_python_runtime_api_surface_is_narrow`）；
  `test_m2_boundaries.py` 19 tests（`_internal` 不得绑内部 state/result 类型）；
- **Phase 3/4**：`test_phase3_toymc.py` 20 tests（`test_phase3_public_bindings_exist`、
  `test_toymc_constructor_forms_and_generate_options` 的 `source` 字符串/未知来源/对象重载）；
  `test_phase4_objective.py` **17**（+`test_public_objective_via_analysis_only`）+
  `test_phase4_fit_driver.py` 11 = **28**；
- **C++/Python docstring 同步**：`include/runtime/Runtime.h`、`include/runtime/ExecutionPlan.h`、
  `include/app/ExecutionPlanApply.h`、`include/app/Analysis.h`、`src/app/main.cu` 把
  `AmpEvaluator`/`AmpEvaluator.intensity` 从“稳定公共窄接口”改为“**内部稳定窄接口**/内部稳定
  move-only owning facade”；`Analysis.h` 诊断注释改为“不进入公共 API”；
  `test_runtime_boundaries::test_internal_runtime_api_is_marked_unstable_in_python_docs` 断言
  同步更新（`test_python_runtime_api_surface_is_narrow` 仍守护顶层 4 类/内部命名空间）；
- **示例/脚本**：`example/fit.py` 用 `ctpwa.dev()`；`example/gen_phsp_mc.py` 用
  `ctpwa._internal.PhaseSpaceGenerator`；`scripts/run_tests_gpu.sh` 用 `_internal.FALLBACK_REASON`；
  `tests/cpu_backend/dump_results.py` 用 `_internal.BACKEND`；
  `scripts/ab_m1_capture.py` 动态解析 `decayinfo`/`DecayInfo`（`3df118b`，兼容旧 parent A/B）、
  `capture_static_model_baseline.py` 用 `ctpwa.decayinfo`；`tests/baselines/benchmark_baseline.py`
  用 `ctpwa.dev()`；`README.md`（公共 API 表/示例/内部说明）与 `example/README.md`
  （`_internal.BACKEND`/`FALLBACK_REASON`、`dev()`、`gen_phsp_mc.py` 的
  `_internal.PhaseSpaceGenerator`）已同步；
- **测试收集**：当前 **954 tests**（turn-17 的 953 + 新增 `test_public_objective_via_analysis_only`
  = +1）；`test_cpu_api` 10、`test_phase3_toymc` 20、`test_phase4_objective` 17、
  `test_phase4_fit_driver` 11、`test_architecture_boundaries` 10、`test_runtime_boundaries` 33、
  `test_m2_boundaries` 19（collect 计数）；
- **定向（build2）**：`test_cpu_api + test_runtime_boundaries + test_phase3_toymc +
  test_phase4_objective` → **79 passed / 1 skipped in 104.52 s**（`build/api_test3.log`；cpu_api
  9 passed + 1 skipped、runtime_boundaries 33、phase3 20、phase4 objective 17）；`test_phase4_fit_driver`
  11 含在 CPU 全量内；
- **CPU 最终构建**：`build/api_cpu_build3.log` **RC=0**（`_cpu.so` 20:22；`git_revision=
  f16697d-dirty`、`build_time=2026-12-19T12:22:06Z`，dirty 仅因 docs 未提交）；
- **CPU 干净全量（最终 build3）**：`build/api_cpu_full_final.log` → **890 passed / 0 failed /
  63 skipped / 1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**（旧 889 + 新 public
  objective test）；`build/api_cpu_full2.log`（build2，787.32 s）同结果旁证；`api_cpu_full1.log`
  在 build 中废弃、未作证据；
- **CUDA 构建**：`build/api_cuda_build1.log` **RC=0**（`_cuda.so` 20:25；**27,709,232 B**；
  `build_time=2026-12-19T12:22:57Z`、`git_revision=f16697d-dirty`）；
- **C++ host**：`build/api_cpp_host.log` **RC=0**（`[cpu-backend] ALL PASSED`；
  `test_rejection_sampler` all checks passed；`test_fit_workspace_bytes` all 142 checks passed；
  `test_model_host_only` checks=11975 failures=0；`test_fit_execution_plan` all passed；
  `test_phsp_chunk`/`result_writer`/`event_counts`/`output_window`/`decay_desc`/`perm_topology`
  全过）；
- **GPU 13 批（唯一汇总）**：**864 passed / 10 skipped / 1 xfailed**（12 旧批 816 + 新批
  `api_gpu_p34_batch.log` **48 passed in 307.40 s** = Phase3 20 + Phase4 17+11；`api_gpu_part1.log`
  M1 基线/状态 92+1skip 110.92 s、Phase2C 33 147.00 s、M2 运行期 135 273.90 s、M2 状态/写结果
  58 287.70 s；`api_gpu_part2.log` 数值核心 48+1xfail 79.65 s、精度档 12+2skip 48.49 s、
  份额/矩阵/写出 45+3skip 240.19 s、模型/约束 38 56.22 s、插值/嵌套 5 28.15 s、phsp/干涉 22
  171.95 s；`api_gpu_part3.log` 端到端/其它 99+4skip 173.04 s、M1 模型/计划 229 287.01 s）；
  `test_p2c_allocation_audit.py` GPU 6 skipped 另计 → **864/16/1**；
- **golden/fingerprint/A-B（已重跑）**：golden `api_gpu_evidence.log` **CHECK OK: 4 configs
  match**（golden_rc=0）；fingerprint `api_gpu_fp.json` vs `rev_gpu_fp.json` **7/7 一致 0 坏点**
  （nll ≤4.547e-13、grad ≤4.547e-12、hess ≤2.692e-10；cmp_rc=0）；CPU A/B `api_ab2.log`
  **overall PASS（expected differences only，unexpected none，48.0 s）**——首跑 `api_ab.log` 因
  head 新 capture 脚本用 `ctpwa.decayinfo` 驱动旧 parent `.so` 失败，已由 `3df118b`（动态解析
  `decayinfo`/`DecayInfo`）修复；tracked `tests/baselines/ab_m1/` 已恢复旧基线；
  **turn-17 基线（889/0/63/1、863/10/1 等效、golden/fingerprint/A-B 等）不是本轮最终数字**。
- **43da714 更名轮（2026-12-20 凌晨；最终证据）**：更详细内容见 §11.8；CPU `_cpu.so` 00:36
  （`dev_cpu_build2.log` RC=0；**6,841,928 B**；`git_revision=43da714-dirty`、
  `build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37（`dev_cuda_build1.log` RC=0；
  **27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；定向 `dev_test1.log` **103 passed /
  9 skipped / 110.86 s**（`test_cpu_api` 9 pass+1 skip、runtime_boundaries、phase3、
  phase4_objective、structure、precision；收集 954）；**CPU 最终全量 `dev_cpu_full_final.log` →
  890 passed / 0 failed / 63 skipped / 1 xfailed in 785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；
  **GPU 13 批唯一 864 passed / 10 skipped / 1 xfailed**（新批 `dev_gpu_p34_batch.log` **48 passed
  in 303.37 s**；+audit 6 skipped → 864/16/1；`dev_gpu_part1/2/3.log` 明细见 §11.8）；golden
  `dev_gpu_evidence.log` **CHECK OK: 4 configs match**；fingerprint `dev_gpu_fp.json` vs
  `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤3.347e-10；
  cmp_rc=0）；CPU A/B `dev_ab.log` **overall PASS（48.5 s）**；tracked `tests/baselines/ab_m1/`
  已恢复旧基线；**C++ host 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；文档提交紧随
  `43da714`。

### 11.7 残余与签收

- `ctpwa._internal` 非公共、不承诺兼容；旧顶层名移除为破坏性变更（§11.5）；
- `AmpEvaluator`/`AmpEvaluator.intensity` 的 docstring 已改为“内部稳定窄接口”（类型位于
  `_internal`，供内部隔离测试；`Runtime.h`/`ExecutionPlan.h`/`ExecutionPlanApply.h`/`main.cu`
  与 `test_runtime_boundaries` 同步）；`include/app/Analysis.h` 诊断注释改为“不进入公共 API”；
- **版本号**：本轮不 bump（仍 `0.3.30`）；破坏性变更记入 §11.5/CHANGELOG 迁移表，发布时按既有
  流程统一 bump；
- C++ 侧类名/接口、CLI、ROOT 输出、NLL/Hessian 数值语义不变；`analysis.generateMC`/`writeMC`
  公共方法保留；`ctpwa.diagnostics` 保留；
- 历史文档（`doc/architecture-m1-*.md`、`doc/architecture-m2-*.md`）顶部已加“公共 API 已精简”
  说明；历史数字与 G0–G4 签收边界不变；
- **签收状态**：公共 API 精简已提交 `f16697d` + `3df118b`，设备管理器更名 `dev` 已提交
  `43da714`，测试/示例/README 已迁移；f16697d 时代最终门禁已归档（CPU 全量 890/0/63/1/734.00 s、
  C++ host RC=0、GPU 13 批 864/10/1 等效、golden 4 配置 CHECK OK、fingerprint 7/7 一致、CPU A/B
  PASS 48.0 s）；**43da714 更名轮全部门禁已回填**（CPU 最终全量 `dev_cpu_full_final.log`
  890/0/63/1/785.25 s、GPU 13 批 864/10/1、golden/fingerprint/A-B 通过；C++ host 未重跑、沿用
  `api_cpp_host.log` RC=0）；**G3/G4（及既有 Gate）正式签收仍待维护者**，本文件不代签。

### 11.8 后续更名：`devicemanager`→`dev`（2026-12-20 凌晨；用户要求；`43da714`）

- **需求/实现**：用户要求把公共设备管理器 `ctpwa.devicemanager` 进一步更名 `ctpwa.dev`（更短、
  与 `decayinfo`/`analysis`/`toymc` 一致）。代码/测试提交 **`43da714`**
  （`refactor(api): rename public devicemanager to dev`；8 files，+26/-24）；pybind 类名 `"dev"`；
  `ctpwa.__all__ == ["decayinfo","dev","analysis","toymc","backend","build_info"]`；顶层
  `ctpwa.devicemanager` 移除。文档提交紧随 `43da714`（上轮文档 `6ca7bc4` 为 f16697d 时代归档）。
- **内部/兼容**：`ctpwa._internal` 保留 `DeviceManager` 与 `devicemanager` 两个别名
  （`_internal.DeviceManager is ctpwa.dev`、`_internal.devicemanager is ctpwa.dev`）；
  `_internal.DecayInfo`/`ToyMC` 不变；C++ 内部类型 `DeviceManager`、源文件
  `src/device/DeviceManager.*` 与全部 C++ 接口不变。
- **迁移**：`ctpwa.devicemanager()` → `ctpwa.dev()`（f16697d–6ca7bc4 期间公共名）；
  `ctpwa.DeviceManager()` → `ctpwa.dev()`（内部替代 `_internal.DeviceManager`/
  `_internal.devicemanager`）；`example/fit.py`、`tests/baselines/benchmark_baseline.py`、
  `tests/test_structure.py`、`tests/test_precision.py`、`tests/test_runtime_boundaries.py`、
  `tests/test_cpu_api.py` 已迁移；`test_cpu_api` 断言新 `__all__`、`devicemanager`/`DeviceManager`
  不在顶层、两个 `_internal` 别名均指向 `ctpwa.dev`。
- **历史提交标题保留**：`f16697d` 标题原文含 `devicemanager`（`refactor(api): simplify public
  facade to decayinfo/devicemanager/analysis/toymc`），更名由 `43da714` 完成；`3df118b`（A/B 脚本
  兼容旧 parent）不变；上述第 11 节 f16697d 时代门禁（890/0/63/1、864/10/1、golden/fp/A-B 等）
  仍为历史证据。
- **证据（全部已回填）**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；**6,841,928 B**；
  `git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37
  （`dev_cuda_build1.log` RC=0；**27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；CPU 定向
  `dev_test1.log` **103 passed / 9 skipped in 110.86 s**（`test_cpu_api`、`test_runtime_boundaries`、
  `test_phase3_toymc`、`test_phase4_objective`、`test_structure`、`test_precision`；`test_cpu_api`
  9 pass + 1 skip）；收集仍 954；**CPU 最终全量（提交后 build，干净无并发）
  `dev_cpu_full_final.log` → 890 passed / 0 failed / 63 skipped / 1 xfailed in 785.25 s（13:05），
  `DEV_CPU_FULL_RC=0`**；**GPU 13 批（CUDA 00:37，RTX 5060）唯一汇总 = 864 passed / 10 skipped /
  1 xfailed**（12 旧批 816 + 新批 `dev_gpu_p34_batch.log` **48 passed in 303.37 s** = Phase3 20 +
  Phase4 17+11；`test_p2c_allocation_audit.py` 6 skipped 另计 → 864/16/1；`dev_gpu_part1.log`
  M1 基线/状态 92+1skip 111.04 s、Phase2C 33 146.92 s、M2 运行期 135 273.37 s、M2 状态/写结果
  58 285.06 s；`dev_gpu_part2.log` 数值核心 48+1xfail 79.55 s、精度档 12+2skip 47.65 s、份额/
  矩阵/写出 45+3skip 236.44 s、模型/约束 38 57.28 s、插值/嵌套 5 28.29 s、phsp/干涉 22 170.48 s；
  `dev_gpu_part3.log` 端到端/其它 99+4skip 171.43 s、M1 模型/计划 229 286.10 s）；golden
  `dev_gpu_evidence.log` **CHECK OK: 4 configs match**（golden_rc=0）；fingerprint `dev_gpu_fp.json`
  vs `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤3.347e-10；
  cmp_rc=0）；CPU A/B `dev_ab.log` **overall PASS（expected differences only，unexpected none，
  48.5 s）**；tracked `tests/baselines/ab_m1/` 已恢复旧基线；**C++ host 改名轮未重跑**（仅改
  pybind 注册名/测试/示例，未改 C++ 逻辑），沿用上一轮 `api_cpp_host.log` RC=0；文档提交紧随
  `43da714`；`__version__` 仍 `0.3.30`（未 bump；发布时按既有流程）。
- **残余/签收**：API 名称变更不影响物理模型/数值语义/ROOT 输出；`_internal` 非公共、不承诺
  兼容；G3/G4（及既有 Gate）正式签收仍待维护者，本文件不代签。

---

## 12. 真实多卡/集群验证（2026-12-20；2×A100-40GB；job 1216779/1231296）

> **背景**：G0/Phase 2C 多卡残余收口。Slurm `gpupwa` 分区（`--gres=gpu:a100:2`、
> `--qos=pwadedicate`；CUDA sm_80；`backend=cuda`、`device_count=2`/`numDevices=2`）；V100 `gpu`
> 分区 100+ pending，改用空闲 A100-40GB。代码/测试提交 **`e67e767`**（`test(multigpu): batch API
> cap 断言按 nGpus 派生（2 卡 eff2=5000）`）与 **`c2a761a`**（`chore(multigpu): wire parity scripts
> into GPU gate; fix SLURM resources`）；文档提交紧随 `c2a761a`。

### 12.1 作业与结果

- **作业 1216779**（`m1_mgpu_1216779.out`、`job_m1_mgpu.sh`）首轮：构建 + `multigpu_parity.py` +
  `multigpu_results.py` + 全量 pytest；修复前全量 **887 passed / 65 skipped / 1 xfailed /
  1 failed**，19 文件多卡相关子集 **258 passed / 1 failed**。
- **唯一失败与修复（`e67e767`）**：`test_p2c_hardening.py::test_batch_api_chunking_equivalence_and_generate_mc`
  把 `batchApiMaxEvents` 硬编码 10000；实际 `cap=max_g(batch_a_events_gpu)`，2 卡 eff2 按卡切分 =
  **5000**。改为从 `batchScanEvents`/`nGpus`/每卡 streaming chunk 复算并与计划对齐（与
  `ExecutionPlan.cu` 同公式），分块/尾块（`cap+cap//2`）动态切；单卡仍断言 10000。lead review
  通过；本地单卡回归：CPU 33 passed/45.07 s（`build/mgpu_fix_cpu_targeted.log`）；单卡 GPU
  （RTX 5060，sm_120，HEAD `e67e767`+`c2a761a`）33 passed/138.25 s，且 multigpu_parity/results
  单卡均 skip rc=0（`build/mgpu_fix_gpu_targeted.log`）。
- **作业 1231296**（`m1_verify_1231296.out`、`job_m1_verify2.sh`）修复后：定向
  `test_p2c_hardening.py + test_p2c_execution_plan.py` **33 passed（6:02）**；全量 pytest
  **888 passed / 65 skipped / 1 xfailed / 0 failed，1:37:27，B_RC=0**（总 954）。
- **`multigpu_parity.py` PASS**：static_nodes NLL rel=0/grad 1.67e-8；with_trans NLL 1.04e-15/
  grad 1.18e-7；ident4 NLL rel=0/grad 3.18e-8；worst rel 1.175e-7（阈值 nll 1e-8、grad 2e-7）。
- **`multigpu_results.py` PASS**：eff2_weighted 1.07e-11、free_phsp_weighted 2.61e-13、
  small_truth 0、auto_hessian 3.03e-15。
- **双卡下原本 skip 的 3 个用例实际执行并通过**：`test_truth_batch_smaller_than_gpu_count`、
  `test_recalc_amp_restores_primary_device`、`test_sequential_analyses_restore_primary_device`。

### 12.2 门禁脚本接入（`c2a761a`）

- `scripts/run_tests_gpu.sh`：在 13 个单卡批之后自动调用 `multigpu_parity.py` 与
  `multigpu_results.py`（单卡自动 skip rc=0；≥2 卡实际断言；单卡门禁不变，仅 skip 行）。
- `scripts/cluster/job_validate_all.sh`：资源改 `--cpus-per-task=16 --mem=50000` + `MAX_JOBS=8`
  并补 A100 override 说明（旧 `--mem-per-cpu=50000 --ntasks=1` 在 `MaxMemPerCPU=40960` 下实际
  仅 2 CPU，CUDA 构建 9 min 才 8/62；新资源约 11 min 编完）；`scripts/cluster/README.md` 同步
  （文档侧未改 scripts/）。
- **未复验项**：统一 `job_validate_all.sh` 的新资源参数与 `run_tests_gpu.sh` 新接入的
  parity/results 尚需集群端到端复验（本次两个作业用 `job_m1_mgpu.sh`/`job_m1_verify2.sh` 覆盖
  了构建 + parity/results + 全量 pytest）。

### 12.3 残余与签收

- **已归档**：真实多卡/集群（2×A100-40GB，job 1216779/1231296；`e67e767`+`c2a761a`）——全量
  pytest 888/65/1/0、`multigpu_parity`/`multigpu_results` PASS、双卡下 3 个原 skip 用例执行通过。
- **仍待**：G0 大样本性能基线 / GPU benchmark / GPU A-B（本次仅全量 pytest + parity/results，未做
  G0 大样本 benchmark/GPU A-B）；原生 float `.so`；CUDA alloc ledger 构建；`test_memory_monitor`
  （40GB）；统一 `job_validate_all.sh` 新资源参数与 `run_tests_gpu.sh` 新接入的集群端到端复验；
  **G3/G4（及既有 Gate）正式签收待维护者**，本文件不代签；历史数字与签收边界不变。
