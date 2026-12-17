# CTPWA 模型-运行期架构演进计划

> 状态：Draft v0.1（面向后续实现与 DSH 多智能体协作）  
> 日期：2026-12-17  
> 起点代码基线：`627bb24`（`modularization/workspace-ownership`）  
> 前置文档：[MODULARIZATION.md](MODULARIZATION.md)  
> 目标读者：CTPWA 维护者、后续重构开发者、协作智能体

本文是 [MODULARIZATION.md](MODULARIZATION.md) 的后续实施计划。它不推翻此前已经完成的
Resource/Workspace 模块化，而是把后续工作收敛到三条主线：

1. **模型只静态展开一次**：`ConfigParser -> ModelPlan/DecayInfo`；
2. **振幅运行时独立于数据与拟合**：`ModelPlan -> AmplitudeRuntime`；
3. **拟合、ToyMC、输出成为运行时的消费者**：`analysis`、`ToyMC`、`output`。

同时为四类明确需求预留接口：

- 条件似然 / 通用目标函数；
- CPU-GPU 混合执行和显存分级；
- 辐射衰变等具有更少参数或不同振幅基的专用振幅实现；
- 外部相空间生成器（如 `TGenPhaseSpace`）和独立 ToyMC。

---

## 1. 目标与非目标

### 1.1 目标

- 一个物理模型只编译一次，所有消费者共享同一份静态模型。
- `DecayInfo`/模型查看可以脱离 `analysis`、数据文件和 GPU 使用。
- 振幅模型的构建与“对某批四动量求振幅”分离；模型可只构建一次，批量复用。
- `analysis` 只负责事件数据、拟合状态、目标函数和输出编排，不重复解释模型。
- ToyMC 只依赖“振幅/强度接口 + 相空间来源 + 舍选器”，不依赖 `analysis`。
- 设备切换、内存分配、跨设备复制、kernel launch 由统一 backend/plan 管理。
- 拟合/模型状态有唯一所有者；θ、常驻 A、Gram 的更新规则统一且可测试。
- 配置解析失败必须显式失败，不能生成“有效但空”的分析对象。
- 后续新增条件似然、CPU-GPU 混合执行、特殊振幅基时，不改动无关层。
- 保持公开 Python API、YAML 语义、ROOT 输出命名和当前物理结果不变，除非有明确评审的变更。

### 1.2 非目标

- 不做一次性大重写；不要求立即删除现有类。
- 第一阶段不引入完整插件框架；先提供少数稳定扩展点和静态/动态策略。
- 不为“文件更小”而拆开性能关键 kernel；先修语义、所有权和边界。
- 不把 ToyMC 变成新的拟合框架，也不要求它依赖任何数据样本。
- 不在本计划中顺便修改物理模型、默认精度策略或参数默认语义。
- 不用放宽测试容差、自动更新 golden 或跳过失败用例来替代根因分析。

---

## 2. 当前基线与问题摘要

以下是在当前基线已经核对的事实；Phase 0 要把它们转成可持续回归测试，Phase 1/2 逐项消除。

| 编号 | 当前事实 | 直接后果 |
|---|---|---|
| B1 | `DecayInfo` 独立展开 JP/SL/共振组合；`analysis::calculateAmplitudes` 又重新构造 AmpCasDecay、Amp2BD、全同组和共振组合 | 物理语义有两份实现，修改一处可能漏另一处 |
| B2 | `DecayInfo` 对 Custom 忽略 `free` 并列出全部 theta；fix_var/var_equal/trans 也会让 `DecayInfo.resonanceParamNames` 与实际 slots 不一致 | 诊断参数、AI/脚本参数索引与实际拟合向量不一致；最终 analysis 名字靠二次重建才正确 |
| B3 | A/phsp/SL 的实际分配仍各自算尺寸；`cudaMemGetInfo` 失败在 DeviceManager 被记成 0，容量检查又回退到总显存 | 预检不是唯一真相；设备查询错误被掩盖成正常容量 |
| B4 | θ/A/Gram 的同步规则散落在 `getNLL`、`getHessian`、`writeResult`、`writeInterfResult` 等处；交错调用可以造成状态不一致 | 常规单一路径不一定出错，但 API 组合会返回混合参数点的结果 |
| B5 | `ConfigParser` 捕获后段 YAML 异常后只打印 warning；`isValid()` 只检查粒子表非空 | 可以构造出 `isValid()==true` 但 0 条链、0 个振幅的半配置 |
| B6 | ToyMC 底层编排已与 `analysis` 解耦，但公开入口只有 `analysis.generateMC`；`ToyMC` 内部固定创建 `PhaseSpaceGenerator`；`getIntensity` 每批临时创建 AmpCalc | ToyMC 仍需初始化完整 analysis、读 data/phsp/bkg、建 Gram；无法直接注入 TGenPhaseSpace；模型可能每批重建 |
| B7 | `ResultBuilder`/`PhspGramBuild` 仍通过 include `Analysis.h` 获取 helper；`AmpGen.cu` 仍混合 host 资源、block 注册、重算、梯度、Hessian | 文件拆了，依赖方向和编译耦合没有真正收口 |
| B8 | 静态模型主要围绕 LS 链展开；没有一等公民的振幅基、参数线性映射和目标函数接口 | 辐射衰变、条件似然、CPU-GPU 混合等扩展容易重新侵入分析/拟合层 |

这些问题的共同点是：**同一个语义或同一份状态有多个解释点/修改点**。本计划不是逐个打补丁，
而是为这些语义和状态建立唯一归属。

---

## 3. 目标架构

### 3.1 总数据流

```text
config.yml + 外部文件
        │
        ▼
ConfigParser + Validator
        │  fail-fast
        ▼
ModelPlan / DecayInfo（静态、不可变、仅 host）
  ├─ 链、共振态、JP/SL、全同组/nSigma
  ├─ AmplitudeBasis（LS / helicity / multipole / 自定义）
  ├─ ParameterPlan（耦合矩阵、free/fixed、trans/fix_var/var_equal、
  │                  线性映射、自由 theta slots/范围/名字）
  ├─ 振幅顺序/命名
  └─ ModelProfile（nAmp、nSL、nSigma 等静态计数）
        │
        ├── DecayInfo.print() / ChainView / exactchains
        │
        ├── RuntimeBuilder + ExecutionBackend
        │        │
        │        ▼
        │   AmplitudeRuntime / AmpEvaluator
        │     ├─ build model blocks/slots once
        │     ├─ evaluate(momenta, params) -> amplitudes
        │     ├─ parameter/derivative/workspace API
        │     └─ intensity view（给 ToyMC/输出）
        │        │
        │        ├── Analysis
        │        │     ├─ EventData（data/phsp/bkg/weights）
        │        │     ├─ Objective（NLL/Hessian/条件项）
        │        │     ├─ AnalysisState（theta/A/Gram/显式同步）
        │        │     └─ Output service
        │        │
        │        └── ToyMC
        │              ├─ PhaseSpaceSource（TGenPhaseSpace / 内建生成器）
        │              ├─ RejectionSampler
        │              └─ event writer
        │
        └── ModelProfile + events + precision + backend + mode
                   │
                   ▼
             ExecutionPlan / MemoryLayout
                   │
                   ▼
             实际分配与 workspace
```

### 3.2 模块职责

| 模块 | 负责 | 不负责 |
|---|---|---|
| `ConfigParser` / `Validator` | 读取 YAML/外部文件、默认值、结构校验、错误报告 | 数据读取、GPU、振幅计算 |
| `ModelPlan`（内部 canonical；`DecayInfo` 是只读视图） | 物理模型、振幅基、参数化方案、静态计数 | 事件、设备、Gram、拟合状态 |
| `ParameterPlan` | 耦合矩阵、free/fixed/约束/线性映射、theta slots/范围/名称 | 数据积分、设备分配 |
| `DecayInfo` | 只读查看/打印链、振幅名、参数 ID；独立于 analysis | 运行期状态、隐式默认值 |
| `RuntimeBuilder` | 从 `ModelPlan` 构建运行时 block/slot/模型对象；选择振幅策略 | 拟合目标、数据样本、输出文件 |
| `AmplitudeRuntime` / `AmpEvaluator` | 对任意 momenta+params 评估振幅/导数/强度；管理工作区 | 读 data/phsp、构建 Gram、定义 NLL |
| `ExecutionBackend` | 设备能力、分配、复制、同步、kernel launch、device guard、错误处理 | 物理解释、参数语义 |
| `ExecutionPlan` / `MemoryLayout` | 事件放置、分块、串流、A/SL/workspace 尺寸、CPU-GPU 调度 | 物理模型展开 |
| `Analysis` | 组合根；加载事件样本、持有 `AmplitudeRuntime`/`AnalysisState`、装配 `Objective` 和输出 | 重复模型展开、直接管理低层设备细节 |
| `AnalysisState` | theta、A、Gram、权重、缓存版本和显式 materialization | 配置解析、物理模型定义 |
| `Objective` / `LikelihoodTerm` | NLL、Hessian、条件似然项、约束项；拟合器调 value/grad/Hessian | 模型构建、设备切换 |
| `ToyMC` | 外部相空间源、强度回调、舍选/加权、统计和写出 | 初始化 `analysis`、读 data/phsp/bkg/Gram |
| `Output` | ResultBuilder、MatrixIntegrator、RootResultWriter | 重新推导模型、隐式改共享状态 |
| `PhaseSpaceSource` | `generate_flat(n, seed)`；等权平坦相空间候选 | 振幅、拟合、输出策略 |

> 命名可以调整，但语义边界不能合并。特别是：`ModelPlan` 与 `AmplitudeRuntime` 分离，
> `AmplitudeRuntime` 与 `Objective` 分离，`AmplitudeRuntime` 与 `analysis` 状态分离。

### 3.3 未来扩展应落在哪里

| 未来变化 | 应修改/新增 | 不应修改 | 验证 |
|---|---|---|---|
| 条件似然、profile likelihood、nuisance 参数 | `Objective`/`LikelihoodTerm`、`ParameterPlan`、必要的 `EventData` 特征列 | `AmplitudeRuntime` 的模型语义 | 与参考公式/旧 NLL 对照、梯度/Hessian 检查 |
| CPU-GPU 混合、显存压缩 | `ExecutionBackend`、`ExecutionPlan`、放置/分块策略 | `ModelPlan`、`Objective`、`ToyMC` 接口 | CPU/GPU 放置测试、数值 parity、性能基准 |
| 辐射衰变等特殊振幅基/较少参数 | `AmplitudeBasis`、`ParameterPlan`、`AmplitudeStrategy` | `AnalysisState`、fit 驱动、输出层 | 通用 LS 与专用策略对照、参数数/导数/性能测试 |
| 用 TGenPhaseSpace 或用户自定义生成器 | `PhaseSpaceSource` 适配器 | 模型、amp runtime、analysis | 无 data 文件、无 analysis、分布/权重测试 |
| 新数据格式/权重列 | `DataSource`/reader | 模型、拟合目标、ToyMC 采样 | reader 单测、集成回归 |
| 新输出格式 | `Output` 后端/Writer | 模型、runtime、ToyMC | 既有 ROOT 对象名/内容兼容 |

---

## 4. 必须固化的不变量

这些不变量优先于文件布局；每个 PR 都必须保持它们，Phase 0 负责把已有行为转成测试。

| 编号 | 不变量 | 执行/测试方式 |
|---|---|---|
| INV-01 | 同一物理模型只有一份静态展开；`ModelPlan` 构造后，`DecayInfo` 查看、预检、参数生成、runtime 构建和输出都从它读取 | 扫描/审计模型构造点；golden plan；禁止 `calculateAmplitudes` 重新推导 SL/共振组合 |
| INV-02 | 参数数量、名字、free/fixed 状态、theta slots、bounds、约束在所有接口一致；Custom、fix_var、var_equal、trans、chains_exact 都不例外 | `DecayInfo`/`analysis`/`ParameterPlan` 对照测试；参数名长度不变量 |
| INV-03 | 构建振幅运行时不需要 data/phsp/bkg 文件；ToyMC 不需要 `analysis` 或 Gram | 无数据文件构造 runtime；独立 ToyMC 测试 |
| INV-04 | θ/A/Gram 有唯一状态所有者；所有 API 使用同一显式同步协议，交错调用不会混合不同 theta 的缓存 | 交错调用回归；状态版本/脏标记测试；`writeResult` 后状态检查 |
| INV-05 | 预检和实际分配使用同一份计划尺寸；`cudaMemGetInfo` 等设备查询失败必须显式失败，不能二次猜测 | 内存账本测试；失败路径注入/fake query；实际字节记录比对 |
| INV-06 | 配置解析/校验失败时构造失败；不允许出现 `isValid()==true` 的空/半配置 | 负例配置测试；检查链/振幅/粒子连续性 |
| INV-07 | 设备切换、跨设备复制、kernel launch、显存查询只在 backend 内；buffer 记录设备；跨设备访问必须显式 | device guard 审计、debug 断言、CPU/fake backend、compute-sanitizer |
| INV-08 | 模型静态层与设备/事件/目标函数解耦；`AmplitudeRuntime` 与 Objective/输出解耦；ToyMC 与 `analysis` 解耦 | include/依赖方向检查；接口编译约束；独立构造测试 |
| INV-09 | 拟合、输出、ToyMC 等上层 feature 不依赖 `Analysis.h` 的实现私有细节；下层模块不反向 include 上层 | 构建依赖检查/CI include 规则；新文件边界审查 |
| INV-10 | 公开 Python API、config 语义和物理结果保持兼容；行为变化必须有明确设计决定和回归基线更新 | 全量 suite、golden NLL/Hessian、`fit.py` 与 `gen_toy_mc.py` 冒烟 |

关键补充：

- `ModelPlan` 不能直接包含模型解析后的 `ConfigParser` 可变引用；它应是不可变数据，
  或至少提供严格只读视图。
- `ParameterPlan` 必须能表达“独立参数 → 振幅系数”的一般线性关系，不能只支持
  free/fix/equal；否则辐射衰变的参数减少会被迫在 fit 或 kernel 里特判。
- `AmplitudeRuntime` 不能只暴露 `intensity()`；拟合/Hessian 需要振幅级输出、参数绑定、
  导数路径和工作区接口。`intensity` 是 ToyMC/输出使用的窄视图。
- `PhaseSpaceSource::generate_flat` 生成的是等权平坦候选；如果 TGenPhaseSpace 给出
  proposal 权重，必须在适配器/采样器中显式处理权重，不能假装是平坦样本。

---

## 5. 分阶段迁移

每个阶段都必须可编译、可测试、可回退；阶段之间不得靠长期未合并的大分支衔接。

### Phase 0 — 建立基线（Gate G0）

目标：先固定当前行为，把已知问题变成可重复测试；生产代码原则上不动（除了测试需要的
小范围 hook）。

任务：

- P0.1 对现有 `tests/configs` 建立 host-only `ModelPlan` 摘要 golden：
  链数、完整链串、振幅名、参数名、free/free_theta slots、trans 分组、nSigma、SL 数。
- P0.2 增加配置负例测试：合法 YAML 但后段类型错误、缺失/非法外部文件、空链等，
  明确 `isValid` 和构造失败的期望。
- P0.3 增加参数一致性测试：Custom 未声明/部分声明 `free`、`fix_var`、`free_var`、
  `var_equal`、`chains_exact` + `trans`，对照实际 `AmpCalc` slots。
- P0.4 增加运行时交错状态测试：`getNLL -> getHessian -> getFitFractions`、
  `writeResult`/`reCalcAmp`/`getHessian` 不同 θ 点交错。
- P0.5 增加 ToyMC 核心测试：解析 intensity、外部 `generate_flat` 回调、无 analysis、
  无数据文件；舍选无偏性和 weighted 模式统计检查。
- P0.6 记录大样本 benchmark 基线：代表 config 的事件数、nAmp、nPolar、kernel launch
  配置、初始化时间、NLL/梯度耗时和峰值内存；与快速单元测试分开。
- P0.7 记录多 GPU/单 GPU 测试边界；只有单卡的环境不得把多卡用例当作已验证。

Gate G0：新增测试能捕获 B1–B6 的当前行为；已知缺陷用显式 issue/xfail 标记并在计划中
保留跟踪；既有 CPU/CUDA/测试基线记录完成；未修复项不静默消失。

### Phase 1 — Validated config + ModelPlan/ParameterPlan（Gate G1）

目标：静态模型成为唯一来源，参数语义从模型层直接得出；配置错误 fail-fast。

任务：

- P1.1 把 ConfigParser 的“解析”和“验证”分开；后段异常/非法结构返回失败结果或抛异常，
  `isValid` 不得只看粒子表。外部 Resonances、Plot/Constraints 等路径同样检查。
- P1.2 抽出 canonical `ModelPlan`，至少包含链、共振态、JP/SL、全同组/nSigma、
  振幅顺序/名字、静态资源计数。`DecayInfo` 变成只读封装/视图（保留现有 `print()`、
  `chains()`、`exactchains()` 等入口）。
- P1.3 抽出 `ParameterPlan`：耦合矩阵、free/fixed、`trans`/`fix_var`/`free_var`/
  `var_equal`、theta slots/范围/名称，以及可扩展的独立参数到振幅系数的线性映射。
- P1.4 `DecayInfo`、预检、参数名生成统一使用 `ModelPlan/ParameterPlan`；修正 Custom
  和 fix_var/var_equal/trans 下的 theta 列表偏差；不再保留第二个“人类可读参数表来源”。
- P1.5 把 Phase 0 的对应 xfail 用例转为常规回归，并新增 ModelPlan golden 的差异审查。

Gate G1：所有现有 config 的振幅名、耦合矩阵、参数数量、free theta 与基线一致；
负例 config 在构造期失败；`DecayInfo` 与实际参数 slots 一致；未读取任何数据文件即可
构造/打印模型信息。此阶段允许 `calculateAmplitudes` 通过显式兼容适配器继续使用旧
运行时构造路径，但该适配器的移除必须列为 Phase 2 的验收项，不能成为新真相来源。

### Phase 2 — RuntimeBuilder / AmplitudeRuntime / AnalysisState（Gate G2）

目标：运行时模型从 `ModelPlan` 构建一次，批次求值可复用；θ/A/Gram 同步规则统一；
内存/设备/执行计划可验证。

任务：

- P2.1 拆分 `calculateAmplitudes` 中“模型 block/slot 注册”和“对一批四动量的 SL
  振幅求值”；`RuntimeBuilder` 从 `ModelPlan` 构造模型对象，`AmplitudeRuntime`
  提供批量振幅/导数/强度/workspace 接口。
- P2.2 让 `analysis` 使用 `AmplitudeRuntime`，删除其内部重复的模型语义推导；
  `calculateAmplitudes` 只保留为 runtime 求值适配/兼容入口。
- P2.3 建立 `AnalysisState`（或同等的唯一状态对象）：拥有 theta、常驻 A、Gram、
  权重和缓存版本；`getNLL`、`getHessian`、`reCalcAmp`、`writeResult`、
  `getFitFractions`、`computeMatrixErrors` 等走统一 materialize/sync 协议。
- P2.4 定义 `ModelProfile -> ExecutionPlan/MemoryLayout` 的计算链；A、SL、phsp
  Gram、workspace 的实际分配使用同一个 plan；`cudaMemGetInfo` 失败显式报错。
- P2.5 设备/缓冲契约：device guard、带设备标签的 buffer、集中 transfer/reduce、
  kernel launch policy；清理物理/输出层直接 set device 的调用。
- P2.6 保留 `analysis` 的公开 API；若签名需要扩展，只新增接口并在旧接口中适配。

Gate G2：可以在不读任何数据样本的情况下构建 runtime；同一模型和参数下
NLL/梯度/Hessian 与基线一致；交错状态测试通过；内存账本与实际分配一致；设备查询失败
显式失败；ToyMC 可以只依赖 AmpRuntime 完成一次独立强度评估（正式 ToyMC API 仍在
Phase 3）。

### Phase 3 — ToyMC 独立 + Objective 扩展缝（Gate G3）

目标：ToyMC 不再初始化 analysis，也不依赖内建相空间生成器；普通 NLL 被放到
`Objective` 边界后，条件似然有明确落点。

任务：

- P3.1 定义 `PhaseSpaceSource`/`generate_flat` 注入；内置 `PhaseSpaceGenerator`
  只是一个实现，TGenPhaseSpace 可以是另一个 adapter；`ToyMC` 不再固定构造自身生成器。
- P3.2 提供独立 `ModelRuntime`/`AmplitudeRuntime` Python/C++ 入口，给任意 momenta+
  params 计算强度；公开入口默认不需要 data/phsp/bkg；ToyMC 只使用 intensity 视图。
- P3.3 写 `ToyMC` 无 analysis 路径；保留 `analysis.generateMC` 作为兼容包装；
  `writeMC` 只依赖 event writer/最终态信息，不再重建相空间生成器。
- P3.4 将现有 NLL 抽成 `Objective`/`LikelihoodTerm`；`fit.py` 只依赖统一的
  value/grad/Hessian 接口；保留 `getNLL/getHessian` 兼容 API。
- P3.5 用合成项验证新增 likelihood 扩展不会改 `AmplitudeRuntime`/模型编译路径；
  对条件似然只要求接口和测试示例，实际物理公式由后续 feature track 实现。

Gate G3：不构造 analysis、不读任何 data/phsp 文件可完成一次 ToyMC；
同一 generator/seed 下与兼容包装结果一致；NLL/梯度/Hessian 与基线一致；
新增一个不改变模型的似然项不需要修改 runtime；旧 `analysis.generateMC` 仍可用。

### Phase 4 — 扩展轨道（可按优先级并行）

这些轨道共享前面的接口，不应各自绕开 `ModelPlan`、`AmplitudeRuntime` 或
`ExecutionPlan`。

#### F1：条件似然 / 一般目标函数

- 增加 `EventData` 的条件变量/类别/特征列（按需）。
- `LikelihoodTerm` 组合：普通 NLL、条件归一化、profile/nuisance、约束项。
- `ParameterPlan` 支持 nuisance/conditioning 参数和约束。
- 验收：与解析参考/旧实现比较；梯度/Hessian 检查；条件项不修改 toy/输出公共语义。

#### F2：CPU-GPU 混合执行和显存分级

- `ExecutionBackend` 保留 CUDA/CPU 两种实现；`ExecutionPlan` 负责放置、分块、
  传输、同步和 workspace。
- 先支持“host 存储/分块送入 GPU”与大矩阵窗口策略；再评估真正的 CPU+GPU 同时计算。
- 验收：与当前 GPU 路径数值一致；内存峰值降低；设备错配/fake backend 测试；
  真实多卡在集群上补回归。

#### F3：辐射衰变等专用振幅基和参数简化

- `AmplitudeBasis` 支持 LS / helicity / multipole / 自定义基的描述。
- `ParameterPlan` 支持一般线性映射、独立参数和约束；`AmplitudeStrategy` 提供专用
  实现（例如专用多极/闭式 kernel），并保留通用实现作为参考/fallback。
- 验收：相同物理条件下专用 vs 通用逐点比对；参数数量/名字/Hessian 一致；
  大样本性能基准；不允许只在 fit/输出里修正结果。

#### F4：ToyMC 外部生成器、输出与清理

- TGenPhaseSpace adapter（帧、最终态顺序、proposal/权重语义明确）。
- 清理 `writeInterfResult` 等死路径：删除或隔离到 compatibility 层。
- 把 `ResultBuilder`/`PhspGramBuild` 所需的 helper 移出 `Analysis.h`；
  拆分 `AmpGen.cu` 的 host runtime model、block/slots、kernel、gradient/Hessian 部分。
- 建立 include 依赖/编译边界的 CI 检查。

---

## 6. 智能体团队执行方式

### 6.1 工作流与依赖

| 工作流 | 主要任务 | 依赖 | 主要文件/目录（示例） |
|---|---|---|---|
| W0 | 基线、golden、负例、benchmark harness | 无 | `tests/`、`build/` 记录 |
| W1 | Config 校验 fail-fast | W0 接口确定后可并行 | `src/config/Config.cu`、`include/config/Config.cuh` |
| W2 | `ModelPlan` / `ParameterPlan` / `DecayInfo` view | W0；W1 只共享配置接口 | `src/config/Info.cu`、`include/config/Info.cuh`、新 model/parameter 文件 |
| W3 | RuntimeBuilder / AmplitudeRuntime | G1 的 ModelPlan 接口 | `src/amplitude/AmpGen.cu`、`include/app/Analysis.h`、`src/app/Initialize.cu` |
| W4 | AnalysisState / sync / 输出适配 | W3 runtime 接口 | `src/app/AnalysisMethods.cu`、`AnalysisWrite.cu`、fit/统计文件 |
| W5 | ExecutionPlan / MemoryLayout / device backend | W3 runtime plan 接口 | `src/device/`、`include/device/`、分配点 |
| W6 | ToyMC / PhaseSpaceSource / 独立强度入口 | G2 runtime 接口 | `src/io/ToyMC.cu`、`PhaseSpace.cuh`、`RejectionSampler.*`、bindings |
| W7 | Objective / LikelihoodTerm | G2 runtime + ParameterPlan | `include/fit/NLLFunction.h`、fit/统计相关文件 |
| W8 | 扩展轨道 F1–F4、依赖清理 | 各自接口 gate | 按 feature 拆分 |

### 6.2 并行规则

- **先合同后并行**：`ModelPlan`、`AmplitudeRuntime`、`PhaseSpaceSource`、`Objective`
  的接口先由接口 owner 写成 header/ADR，其他 agent 只针对固定接口实现。
- **关键路径串行**：`ModelPlan/ParameterPlan -> AmplitudeRuntime -> AnalysisState`
  是核心关键路径；不要同时让多个 agent 修改 `Analysis.h`、`Initialize.cu`、
  `AmpGen.cu` 中的同一批函数。
- **热文件单 owner**：`include/app/Analysis.h`、`src/app/Initialize.cu`、
  `src/app/AnalysisMethods.cu`、`src/amplitude/AmpGen.cu`、`src/app/main.cu`、
  `example/fit.py` 在并行期间只能由集成 owner/接口 owner 合并修改。其他 agent
  优先新增文件、测试和独立 feature 模块，通过 PR 交给集成 owner 接线。
- **可并行任务**：测试/golden 按 config/feature 分片；只读模型查询；新 backend
  策略在独立文件中的原型；F1/F2/F3 的 feature 轨道在接口冻结后并行。
- **集成 owner**：每个 gate 指定一个集成 owner，负责接口裁决、冲突合并、跨 agent
  的验证和最终 gate 运行；没有 owner 的跨层改动不能直接进入主线。

### 6.3 Agent 任务卡模板

每次把下面内容连同本计划交给一个 agent：

```text
任务 ID / 名称：
目标（一句话）：
必读章节：本文件的 §3、§4、§5 中对应 Gate，以及接口 header/ADR
依赖：已完成的工作流与接口版本
允许修改的文件/目录：
明确禁止修改的文件/目录：
必须保持的不变量：INV-xx、...
实现要点：
验收测试（命令与预期）：
非目标：
交付格式：变更摘要 / 运行结果 / 风险与未决问题 / 下一步需要的接口
```

### 6.4 Agent 交付要求

- 改变生产代码的 agent 必须给出 CPU 编译/测试结果；涉及 GPU 的必须说明实际跑过的
  GPU 路径和未覆盖项。
- 任何新增/修改的模型语义必须附带 golden/差分测试；不能只更新 golden 使测试通过。
- 任何接口变化必须给出旧接口适配策略；不允许在多个 feature 中分别特判。
- 发现既有失败或 flaky 先用最小复现记录，不能通过 skip/xfail 让新 PR 看似全绿。
- 不提交临时文件、调试输出、个人集群路径或未声明的环境变量默认行为。

---

## 7. 测试与 Gate 策略

### 7.1 测试分层

1. **模型层（host-only）**：配置负例、ModelPlan/ParameterPlan golden、精确链串、
   free/fixed/trans/var_equal/linear map。
2. **运行时层**：无数据构建、AmpRuntime 批量求值、同参数与旧实现对照、
   导数/Hessian 对照、CPU/CUDA 与常驻/流式对照。
3. **状态层**：θ/A/Gram 交错调用、异常路径后的恢复、对象交替使用、
   多 analysis 实例隔离。
4. **feature 层**：独立 ToyMC/外部 generator、条件 likelihood 项、输出格式和
   fit.py/gen_toy_mc.py 冒烟。
5. **服务层**：device/query 失败路径、fake backend、单卡/多卡、sanitizer、
   大规模统计性能基准。

### 7.2 必跑 Gate

- CPU 后端全量测试；
- CUDA 后端的既定分组测试（使用独立进程/批次，避免 session 级 analysis 缓存把
  8 GiB 卡撑爆；不能把 OOM 当通过或静默跳过）；
- host CPU-backend C++ 单测；
- 本阶段新增的界面/状态/golden 测试；
- 大样本性能基准（可在 nightly/集群运行，但结果必须归档并与基线比较）；
- 多 GPU 用例在真实多卡机器上补跑；单卡环境只允许验证接口与假设备逻辑，
  不能宣称多 GPU 已通过。

### 7.3 兼容性门槛

- 公开 Python API 名称和调用方式不破坏；
- 现有 config 不因严格校验被静默拒绝；若确需破坏兼容，先记录迁移规则并加兼容测试；
- ROOT 输出对象名、参数顺序、图例与已有 plot 脚本保持兼容；
- 数值结论、NLL、梯度/Hessian 和 fit fraction 在未声明变更时符合 golden 容差。

---

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 大重构周期长、合并困难 | 阶段化、每阶段可回退；旧 API/适配器保留；禁止一次性重写 |
| 性能退化 | Phase 0 先建大样本 benchmark；每个 runtime/strategy 改动对标；保留通用实现作为 fallback |
| 模型语义漂移 | 单一 ModelPlan；golden plan；旧/新差分测试；参数一致性测试 |
| 隐藏设备错误和跨卡错误 | backend 集中设备 guard/transfer/query；buffer 记录设备；fake backend + compute-sanitizer + 集群多卡 |
| 多智能体互相覆盖代码 | 合同先行；热文件单 owner；独立 worktree/分支；集成 owner 只按接口合并 |
| 条件似然/物理专用基实现错误 | 先参考公式和解析极限；通用/专用对照；梯度/Hessian 有限差分；不先改公共物理语义 |
| CPU-GPU 混合调度复杂度过高 | 先做 Placement/Streaming plan 和内存分级，不直接做分布式调度；小步可验证 |
| 严格校验破坏旧配置 | 用现有 config 和外部文件做兼容扫描；明确报错位置和修复建议；必要时兼容开关 |
| 测试环境显存不足、session cache 干扰 | GPU 测试按文件/批次隔离；避免跨测试长生命周期 analysis 缓存；记录实际可用设备 |
| 抽象过度、开发变慢 | 只保留 ModelPlan/AmplitudeRuntime/Objective/Execution 四个必要扩展点；先静态工厂后 registry |

---

## 9. 待决策问题

在进入 Phase 1/2 前，至少需要明确以下问题：

1. `DecayInfo` 保留为公开只读视图、内部 canonical 对象叫 `ModelPlan`，还是反过来合并名称？
2. Config 校验是否对所有后段异常一律 fail-fast；是否有必须保留的“容错 external file”
   兼容行为？
3. 条件似然的第一版边界：按类别/区域条件、nuisance/profile，还是其他 conditioning；
   哪些条件变量进入 EventData？
4. CPU-GPU 混合 first stage 的目标：只做 host 存储/GPU 计算的分块，还是允许 CPU 与 GPU
   同时执行 kernel？两者的调度和数值一致性要求不同。
5. 辐射振幅基的最小表示：LS/helicity/multipole 是否都要一等公民支持，还是先支持
   `AmplitudeBasis` + 自定义 strategy？
6. `writeInterfResult` 等旧接口保留、隔离还是删除；是否允许为了清理破坏公开 API？
7. 第一批 feature track 的优先级：ToyMC 独立、条件似然、CPU-GPU 混合、辐射专用振幅；
   它们不应同时占用同一批关键文件。

---

## 10. 第一个里程碑与建议顺序

建议把第一阶段拆成两个可验收里程碑：

### M1（Phase 0 + G0，随后 W1/W2）

1. 写基线测试和负例/参数一致性/toy 核心测试；
2. 修 Config fail-fast；
3. 写 `ModelPlan`/`ParameterPlan` 接口和 golden；
4. 让 `DecayInfo` 成为视图，修正 Custom/fix_var/var_equal/trans 参数语义。

做完后的可检验结果：

- `DecayInfo.print()` 不需要 analysis、不需要数据文件；
- 所有 config 的静态模型摘要有 golden；
- 参数名/实际 slots 一致；
- 非法配置不会构造出有效分析对象。

### M2（Phase 2 + G2，随后 W3/W5/W6/W7）

1. 抽 `RuntimeBuilder`/`AmplitudeRuntime`，模型只构建一次；
2. `AnalysisState` 统一 θ/A/Gram 同步；
3. `ExecutionPlan`/memory/device 约定；
4. 独立 ToyMC 和 Objective 缝；
5. 之后按需求启动 F1–F4。

做完后的可检验结果：

- analysis 与 ToyMC 共享同一份 runtime，但分别拥有自己的状态/数据；
- 不读事件就能构建振幅模型；
- 交错 API 调用不再混合 θ；
- 仪器查询失败、内存账本、设备放置都可测试；
- 条件似然/CPU-GPU/辐射支线只增加相应层，不需要重复修改模型语义。

---

## 11. 变更检查单

### 新增/修改物理模型、振幅基或参数语义时

- [ ] 改的是 `ModelPlan`/`ParameterPlan` 还是在 runtime 中偷偷重新解释？
- [ ] 是否更新了 ModelPlan golden、参数名前/数量测试、旧/新对照？
- [ ] 是否影响 `DecayInfo.print()`、fit 向量、Hessian、ToyMC 参数和 ROOT 输出？
- [ ] 是否引入只在 fit/输出层修补的系数或特例？

### 新增/修改 kernel 或设备路径时

- [ ] 是否经 `ExecutionBackend`，没有在业务层直接 set device/copy/query？
- [ ] buffer 所属设备、跨设备传输和 launch policy 是否显式？
- [ ] 是否有小输入正确性测试、CPU/GPU parity、性能基准和失败路径测试？

### 新增拟合目标或统计量时

- [ ] 是否新增 `LikelihoodTerm`/Objective，而不是修改 AmpRuntime？
- [ ] 是否支持通用参数向量（含 nuisance/约束）和 Hessian 检查？
- [ ] 是否保持现有 NLL/Hessian/ROOT 输出兼容？

### 新增 ToyMC/相空间功能时

- [ ] 是否使用 `PhaseSpaceSource`，没有在 ToyMC 内部绑定某个生成器？
- [ ] 是否确认等权平坦候选的约定、参考系、最终态顺序和权重语义？
- [ ] 是否能在没有 analysis、没有 data/phsp/bkg 的进程里运行？

### 修改文件结构时

- [ ] 是否引入下层 include `Analysis.h` 或上层 include 私有实现？
- [ ] 是否在独立文件里能编译和测试？
- [ ] 是否保留旧 API 的适配层，而不是一次性切断外部脚本？
