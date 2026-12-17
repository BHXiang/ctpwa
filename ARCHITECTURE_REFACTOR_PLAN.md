# CTPWA 模型-运行期架构演进计划

> 状态：Draft v0.2（按 2026-12-17 架构评审修订；面向后续实现与 DSH 多智能体协作）
> 日期：2026-12-17  
> 起点代码基线：`627bb24`（`modularization/workspace-ownership`）  
> 前置文档：[MODULARIZATION.md](MODULARIZATION.md)  
> 目标读者：CTPWA 维护者、后续重构开发者、协作智能体

本文是 [MODULARIZATION.md](MODULARIZATION.md) 的后续实施计划。它不推翻此前已经完成的
Resource/Workspace 模块化，而是把后续工作收敛到三条主线：

1. **模型只静态展开一次**：`ConfigParser -> DecayInfo`；
2. **振幅运行时独立于数据与拟合**：`DecayInfo -> AmpProgram -> AmplitudeRuntime`；
3. **拟合、ToyMC、输出成为运行时的消费者**：`analysis`、`ToyMC`、`output`。

同时为四类明确需求预留接口：

- 条件似然 / 通用目标函数；
- CPU-GPU 混合执行和显存分级；
- 辐射衰变等具有更少参数或特殊振幅实现的扩展；
- 外部相空间生成器（如 `TGenPhaseSpace`）和独立 ToyMC。

本版相对 v0.1 的关键修订：

- 公共静态模型概念统一为 `DecayInfo`；内部 PImpl 才叫 `Plan`/`ModelPlan`，不再作为第二个公共入口；
- `analysis` 与 `ToyMC` 共享不可变的 `DecayInfo`/`AmpProgram`，但不会共享可变 `AmplitudeRuntime`；
- `ExecutionPlan` 按 Fit/ToyMC 场景分别构建；
- ToyMC 的相空间接口改为带 `base_weights`/顺序/参考系的 `PhaseSpaceBatch`；
- `AnalysisState` 不再拥有权重；θ/A/Gram 拆成 `ensureAmplitudes` 与 `ensureGram` 两级同步；
- 阶段拆成 Phase 2A/2B/2C，ToyMC 与 Objective 分离；helper 清理和 AmpGen 拆分提前；
- 明确 xfail 的临时准入条件和退出条件。

---

## 1. 目标、非目标与已定设计决定

### 1.1 目标

- 一个物理模型只编译一次，所有消费者共享同一份静态模型。
- `DecayInfo` 作为纯静态模型，可脱离 `analysis`、数据文件和 GPU 使用。
- 静态模型可以共享；可变振幅运行时不能跨消费者共享。
- 振幅模型的构建与“对某批四动量求振幅”分离；模型可只构建一次，批量复用。
- `analysis` 只负责事件数据、拟合状态、目标函数和输出编排，不重复解释模型。
- ToyMC 只依赖振幅强度窄接口、相空间来源和舍选器，不依赖 `analysis`。
- 设备切换、分配、跨设备复制/归约和设备查询由统一 backend 原语提供；物理 kernel 留在各自数值模块。
- 拟合/模型状态有唯一所有者；θ、常驻 A、Gram 的同步分层且可测试。
- 配置解析/校验失败必须显式失败，不能生成“有效但空”的分析对象。
- 后续新增条件似然、CPU/GPU 内存分级、特殊振幅基时，不改动无关层。
- 保持公开 Python API、YAML 语义、ROOT 输出命名和当前物理结果不变，除非有明确评审的变更。

### 1.2 非目标

- 不做一次性大重写；不要求立即删除现有类。
- 第一阶段不引入完整插件框架；先提供少数稳定扩展点和静态/动态策略。
- 不为“文件更小”而拆开性能关键 kernel；先修语义、所有权和边界。
- 不把 ToyMC 变成新的拟合框架，也不要求它依赖任何数据样本。
- 不在本计划中顺便修改物理模型、默认精度策略或参数默认语义。
- 不承诺第一版支持 CPU 与 GPU **同时执行** kernel；第一阶段只做 host 存储 + 分块送 GPU 计算。
- 不立即把 helicity/multipole 等物理形式化作为公共一等接口；先保留扩展点，真实需求出现时单独立 ADR。
- 不用放宽测试容差、自动更新 golden 或跳过失败用例来替代根因分析。

### 1.3 已确定设计决定（2026-12-17 评审）

1. 公共静态模型统一叫 `DecayInfo`。内部用不可变 PImpl `Plan`；内部实现名可叫 `ModelPlan`，
   但不再作为第二个公共模型或另一套入口。`DecayInfo` 内包含 `ParameterPlan` 和 `Profile`。
2. `analysis` 与 `ToyMC` 共享 `DecayInfo`，以及内部不可变的 `AmpProgram`（block/slot/模板）；
   **各自持有一份独立的 `AmplitudeRuntime` 和 workspace**。禁止共享可变 runtime。
3. `AmplitudeRuntime` 的设备 buffer、batch offsets、振幅输出、求导临时区和异步状态属于单个
   消费者。runtime 第一版声明为不可重入/非线程安全；不同 runtime 实例之间不得共享函数级
   static buffer。
4. 对外运行期窄接口仅为 `AmpEvaluator::intensity(momenta, params)`；拟合所需的
   `evaluateAmplitudes`、`amplitudeDerivatives`、batch/workspace 管理属于内部接口。
   `AmpEvaluator` 不是第二套 runtime/模型。
5. `∂A/∂θ` 属于 `AmplitudeRuntime`；NLL gradient/Hessian 属于 `Objective`/拟合内部层。
   两者不能混称为“梯度”。
6. `ParameterPlan` 分成两类映射：
   - `CouplingMap`：独立耦合参数 → 振幅系数（第一版以线性映射为主）；
   - `ThetaBindings`：自由 θ → 各共振态参数槽，含共享/owner/ghost、上下界。
   nuisance/profile 等统计参数由 `Objective`/拟合层扩展，不放入 `DecayInfo`。
7. `EventData` 拥有四动量、权重和数据侧积分常量（不可变）；`AnalysisState`/FitCache 只拥有
   当前参数/θ、常驻 A、Gram 和版本号。同步拆成 `ensureAmplitudes(theta)` 与 `ensureGram()`。
   输出通过版本一致的 `FitSnapshot` 工作；允许更新缓存，但不得让 θ、A、Gram 处于不同参数点。
8. `ExecutionPlan` 按运行场景构建：Fit 和 ToyMC 各自从
   `DecayInfo::Profile + RuntimeSpec` 生成，不存在唯一的全局布局。
9. Backend 统一提供 device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH` 等
   可移植原语以及 grid/batch/placement 策略；物理 kernel 保留在 amplitude/fit 等数值模块，
   不搬进 `src/device`，也不在逐事件热路径引入 virtual dispatch。
10. 第一版 CPU-GPU 只支持 host 存储 + 分块送 GPU；真正的 CPU/GPU 同时执行需要另立 ADR，
    解决当前单进程只加载一个后端 `.so` 的约束。
11. 当前阶段只实现现有 LS 振幅基。保留 strategy/formalism 扩展点和一般线性 `CouplingMap`；
    helicity/multipole 等不在本计划中承诺实现。

---

## 2. 当前基线与问题摘要

以下为当前基线的已核对事实与风险。B4 目前按**静态可达风险**管理：开发验证中已有交错调用
不一致线索，Phase 0 会把它固化成回归后再升级为确定缺陷。

| 编号 | 当前事实 | 直接后果 |
|---|---|---|
| B1 | `DecayInfo` 独立展开 JP/SL/共振组合；`analysis::calculateAmplitudes` 又重新构造 AmpCasDecay、Amp2BD、全同组和共振组合 | 物理语义有两份实现，修改一处可能漏另一处 |
| B2 | `DecayInfo` 对 Custom 忽略 `free` 并列出全部 theta；fix_var/var_equal/trans 也会让 `DecayInfo.resonanceParamNames` 与实际 slots 不一致 | 诊断参数、AI/脚本参数索引与实际拟合向量不一致；最终 analysis 名字靠二次重建才正确 |
| B3 | A/phsp/SL 的实际分配仍各自算尺寸；`cudaMemGetInfo` 失败在 DeviceManager 被记成 0，容量检查又回退到总显存 | 预检不是唯一真相；设备查询错误被掩盖成正常容量 |
| B4 | θ/A/Gram 的同步规则散落在 `getNLL`、`getHessian`、`writeResult`、`writeInterfResult` 等处 | 静态可达状态一致性风险；常规单一路径不一定出错，但 API 组合可能返回混合参数点结果 |
| B5 | `ConfigParser` 捕获后段 YAML 异常后只打印 warning；`isValid()` 只检查粒子表非空 | 可以构造出 `isValid()==true` 但 0 条链、0 个振幅的半配置 |
| B6 | ToyMC 底层编排已与 `analysis` 解耦，但公开入口只有 `analysis.generateMC`；`ToyMC` 内部固定创建 `PhaseSpaceGenerator`；`getIntensity` 每批临时创建 AmpCalc | ToyMC 仍需初始化完整 analysis、读 data/phsp/bkg、建 Gram；无法直接注入 TGenPhaseSpace；模型可能每批重建 |
| B7 | `ResultBuilder`/`PhspGramBuild` 仍通过 include `Analysis.h` 获取 helper；`AmpGen.cu` 仍混合 host 资源、block 注册、重算、梯度、Hessian | 文件拆了，依赖方向和编译耦合没有真正收口 |
| B8 | 静态模型主要围绕 LS 链展开；没有可替换的振幅策略、参数映射分层和目标函数接口 | 辐射专用振幅、条件似然、内存分级等扩展容易重新侵入分析/拟合层 |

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
DecayInfo（唯一公共静态模型；内部不可变 PImpl Plan）
  ├─ 链、共振态、JP/SL、全同组/nSigma
  ├─ ParameterPlan
  │    ├─ CouplingMap（独立耦合参数 → 振幅系数）
  │    └─ ThetaBindings（自由 θ → 共振参数槽/共享/bounds）
  ├─ 振幅顺序/命名
  └─ Profile（nAmp、nSL、nSigma 等静态计数）
        │
        ├── DecayInfo.print() / ChainView / exactchains
        │
        ├── RuntimeBuilder
        │     ├─ AmpProgram（内部不可变 block/slot/模板，可共享）
        │     └─ RuntimeSpec{Fit|ToyMC} + Profile → ExecutionPlan{...}
        │            │
        │            ├── Analysis
        │            │     ├─ AmplitudeRuntime@Fit（独立设备资源/workspace）
        │            │     ├─ EventData（四动量/权重/积分常量，不可变）
        │            │     ├─ AnalysisState（当前 θ/A/Gram/version，可变）
        │            │     ├─ Objective（NLL/Hessian；将来条件项）
        │            │     └─ FitSnapshot → ResultComputer/MatrixIntegrator → Writers
        │            │
        │            └── ToyMC
        │                  ├─ AmplitudeRuntime@ToyMC（独立设备资源/workspace）
        │                  ├─ PhaseSpaceSource → PhaseSpaceBatch
        │                  └─ RejectionSampler → writer
        │
        └─ 公共窄视图：AmpEvaluator.intensity（只暴露强度）
```

> `AmpProgram`、`AmpEvaluator` 的内部/公共层次必须明确：AmpProgram 是内部不可变实现细节；
> AmpEvaluator 是对外只读强度视图，不是第二个 runtime 或第二个模型对象。

`DecayInfo` 内部 PImpl 形式示意：

```cpp
class DecayInfo {
    struct Plan;                       // 内部实现名可叫 Plan/ModelPlan
    std::shared_ptr<const Plan> plan_;
public:
    bool isValid() const;
    // 只读查看/打印接口
};
```

### 3.2 模块职责

| 模块 | 负责 | 不负责 |
|---|---|---|
| `ConfigParser` / `Validator` | 读取 YAML/外部文件、默认值、结构校验、错误报告 | 数据读取、GPU、振幅计算 |
| `DecayInfo` | 公共静态模型；内部持有 `ParameterPlan`、`Profile`、链/共振/JP/SL/全同组、振幅顺序/名字 | 事件、设备、Gram、拟合状态、可变 runtime |
| `DecayInfo::ParameterPlan` | `CouplingMap`（耦合参数→振幅）、`ThetaBindings`（θ→共振参数槽）、free/fixed、约束/线性映射 | 统计 nuisance 参数、数据积分、设备分配 |
| `DecayInfo::Profile` | 由模型推导的静态资源计数（nAmp/nSL/nSigma 等） | 事件数/精度/设备/执行策略 |
| `RuntimeBuilder` | 从 `DecayInfo` 构建内部 `AmpProgram`；按 `RuntimeSpec` 生成 `ExecutionPlan` | 数据积分、拟合目标、输出文件 |
| `AmpProgram` | 不可变 block/slot/模板；内部可共享 | 可变设备 buffer、batch offset、workspace、异步状态 |
| `AmplitudeRuntime` | 每个消费者独立持有一份：设备资源、batch/workspace、振幅/导数求值；拟合富接口内部使用 | 多消费者共享、解析配置、构建 Gram、定义 NLL |
| `AmpEvaluator` | 对外窄视图；只暴露 `intensity(momenta, params)`；不暴露 workspace | 第二套模型/第二套 runtime |
| `ExecutionBackend` | device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH` 原语、grid/batch/placement 策略 | 物理解释、参数语义；不要求把所有物理 kernel 搬入 |
| `RuntimeSpec` + `ExecutionPlan` / `MemoryLayout` | 按场景描述 backend/device/precision、resident/batch、batch/streaming、EventLayout；生成实际分配和 workspace 计划 | 全局唯一布局、物理模型展开 |
| `EventData` | 不可变四动量（data/phsp/bkg）、样本权重、样本侧积分常量 | 当前 θ/A/Gram 等可变拟合缓存 |
| `Analysis` | 组合根；加载事件、持有本对象的 `AmplitudeRuntime`、`AnalysisState`、装配 `Objective` 和输出 | 重复模型展开、直接管理低层设备细节 |
| `AnalysisState` / FitCache | 当前 params/θ、常驻 A、Gram、版本号；`ensureAmplitudes`/`ensureGram` | 权重、配置解析、物理模型定义 |
| `FitSnapshot` | 参数版本一致的只读快照供输出/派生结果使用；允许缓存更新，但不允许混合版本 | 第二份长期驻留的大缓存 |
| `Objective` / `LikelihoodTerm` | NLL、Hessian、约束项、未来的条件/ profile 项；拟合器调 value/grad/Hessian | 模型构建、设备切换；统计 nuisance 参数的正确归属在其扩展参数层 |
| `ToyMC` | 相空间源、强度窄接口、舍选/加权、统计和写出；持有本对象 runtime | 初始化 `analysis`、读 data/phsp/bkg/Gram |
| `PhaseSpaceSource` | 返回 `PhaseSpaceBatch`；显式 base weight、末态顺序、参考系和 RNG 状态 | 振幅、拟合、输出策略 |
| `ResultComputer` / `MatrixIntegrator` | 从一致的 `FitSnapshot` 计算派生结果 | 直接写文件、改变共享状态 |
| `RootResultWriter` / `MCWriter` | 只消费 host 结果并写文件 | 重算振幅、重新解释模型 |

### 3.3 关键接口约束

#### 3.3.1 静态模型唯一入口

- 对外只有一个静态模型对象 `DecayInfo`。
- 内部 Plan 用不可变 PImpl 共享；多个 `analysis`/`ToyMC` 可以共享同一个 `DecayInfo`。
- `DecayInfo::print()`、`chains()`、`exactchains()` 等只读视图不再触发第二套展开。
- 如果代码中仍出现 `ModelPlan`，只能是 `DecayInfo::Plan` 的内部别名，不能新增公开类型/入口。

#### 3.3.2 共享静态模型，不共享可变 runtime

- 共享：`DecayInfo`、内部只读 `AmpProgram`。
- 不共享：`AmplitudeRuntime` 的设备 buffer、当前 batch offset、振幅表、求导临时区、workspace、异步状态。
- `analysis` 和 `ToyMC` 可以各自通过 `RuntimeBuilder` 从同一个 `DecayInfo` 构建独立 runtime。
- 这样既避免重复模型构建，也避免重新引入 `getIntensity` 临时修改 `EventLayout` 的问题。
- Runtime 第一版明确声明“单实例不可重入、非线程安全”；不同实例之间不能共享函数级 static buffer。

#### 3.3.3 公共窄接口与拟合内部接口

对外（以及 ToyMC/简单模型查询）只暴露：

```text
AmpEvaluator::intensity(momenta, params) -> CPU float64 [N]
```

内部拟合接口：

```text
evaluateAmplitudes(...)
amplitudeDerivatives(...)        // ∂A/∂θ 等
batch / workspace management
```

- 公众 API 不暴露 workspace 和内部设备 buffer。
- `∂A/∂θ` 由 `AmplitudeRuntime` 提供；NLL gradient/Hessian 由 `Objective`/拟合层提供。
- 不为了“统一接口”把 workspace 或批次状态拿到 `DecayInfo` 上。

#### 3.3.4 ExecutionPlan 按场景构建

`RuntimeSpec` 至少包括 backend/device、精度、resident 或 batch 模式、batch size/streaming 策略、
可选 `EventLayout`。Fit 和 ToyMC 各自创建自己的 `ExecutionPlan`：

- Fit：data/phsp/bkg + 常驻 A + Gram + Hessian workspace；
- ToyMC：当前 batch、局部 A、强度输出，不含 Gram。

`DecayInfo::Profile` 只提供静态项（如 nAmp、nSL、nSigma），不能单独决定实际分配。

#### 3.3.5 EventData、AnalysisState 与 FitSnapshot

- `EventData`（不可变）：data/phsp/bkg 四动量、样本权重、数据侧积分常量。
- `AnalysisState` / FitCache（可变）：当前 params/θ、常驻 A、Gram、version/脏标记。
- 同步至少分两级：`ensureAmplitudes(theta)`、`ensureGram()`。不能因为“统一状态”就让每次
  `getNLL` 都重建 Gram；现有 free-θ NLL 热路径必须保留。
- 输出不必恢复到“纯只读、绝不改缓存”的理想状态；它通过 `FitSnapshot` 读取参数版本一致的
  派生所需状态。允许缓存更新，但不允许 θ、A、Gram 分别停留在不同参数点。

#### 3.3.6 PhaseSpaceSource / PhaseSpaceBatch

不要只定义 `generate_flat`。接口直接传批次：

```cpp
struct PhaseSpaceBatch {
    MomentaBatch momenta;              // [N, nFinal, 4]
    std::vector<double> base_weights;  // 空表示全部为 1
    FinalStateOrder final_state_order;
    ReferenceFrame frame;
};

class PhaseSpaceSource {
public:
    virtual PhaseSpaceBatch next(std::int64_t n) = 0;
};
```

- 统一权重语义：`weighted: w_eff = base_weight × intensity`；
  `unweighted: 接受概率 ∝ base_weight × intensity / max_weight`。
- 内建 GENBOD 如果已经产生等权平坦候选，`base_weights` 为空即可。
- TGenPhaseSpace 必须保留自己的 proposal/phase-space weight，不能隐式丢弃。
- 四动量约定固定为 `(E, px, py, pz)`，默认 CPU float64；末态顺序和参考系必须显式给出。
- `PhaseSpaceSource` 自己管理 RNG 状态；每个 batch 不能重设为同一 seed，否则候选会重复。
  TGenPhaseSpace 内部使用 `gRandom` 时，适配器必须管理或显式恢复/推进其状态。
- `PhaseSpaceSource` 与采样器分离；TGenPhaseSpace 与内建 GENBOD 只要求权重语义和统计分布一致，
  不要求逐事件相同。

#### 3.3.7 Backend 边界

- 保留物理 kernel 在 `amplitude`、`fit` 等数值模块中；不把它们搬进 `src/device`。
- 统一的是底层原语：device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH`、
  grid/batch/placement 策略。
- Backend 不解释物理模型，`ExecutionPlan` 不实现物理公式。
- 不在逐事件热路径引入 virtual dispatch；后端选择放在编译/构造期或批量入口。
- 当前单进程只加载一个后端 `.so`；真正 CPU/GPU 同时执行属于后续独立 ADR，不在第一阶段承诺。
  第一阶段只支持 host 存储 + 分块送 GPU。

#### 3.3.8 ParameterPlan 分两类映射

- `CouplingMap`：独立耦合参数 → 全部振幅系数；第一版以一般线性映射为主。
- `ThetaBindings`：自由 θ → 各共振态参数槽，含共享、owner/ghost、bounds。
- `trans` / `fix_var` / `free_var` / `var_equal` 等物理参数约束分别落在两类映射的语义处，
  不能用一个“通用线性映射”覆盖所有参数语义。
- nuisance/profile 参数由 `Objective`/拟合层扩展，不放进 `DecayInfo`。

### 3.4 未来扩展应落在哪里

| 未来变化 | 应修改/新增 | 不应修改 | 验证 |
|---|---|---|---|
| 条件似然、profile likelihood、nuisance 参数 | `Objective`/`LikelihoodTerm`、拟合参数层；必要的 `EventData` 特征列 | `DecayInfo` 的物理参数、`AmplitudeRuntime` 的模型语义 | 与参考公式/旧 NLL 对照、梯度/Hessian 检查 |
| CPU-GPU 内存分级/张量放置 | `ExecutionPlan`、`RuntimeSpec`、后续 ADR；第一阶段 host 存储 + 分块 GPU | `DecayInfo`、`Objective`、`ToyMC` 接口 | 数值 parity、内存峰值、放置/fake backend 测试 |
| 辐射衰变等特殊振幅/较少独立参数 | `CouplingMap` 的线性参数映射、内部 `AmplitudeStrategy` 扩展；必要时新增 ADR | `AnalysisState`、fit 驱动、输出层 | 通用 LS 与专用策略对照、参数数/导数/性能测试 |
| 用 TGenPhaseSpace 或自定义生成器 | `PhaseSpaceSource` 适配器 | 模型、runtime、analysis | 无 data 文件、无 analysis、权重/分布测试 |
| 新数据格式/权重列 | `DataSource`/reader；`EventData` 扩展 | 模型、拟合目标、ToyMC 采样 | reader 单测、集成回归 |
| 新输出格式 | `ResultComputer` 之外的 writer | 模型、runtime、ToyMC | 既有 ROOT 对象名/内容兼容 |

---

## 4. 必须固化的不变量

| 编号 | 不变量 | 执行/测试方式 |
|---|---|---|
| INV-01 | 公共静态模型只有 `DecayInfo`；内部不可变 Plan；模型只静态展开一次，所有消费者从它读取 | 审计模型构造点；golden 摘要；禁止 runtime 重新推导 SL/共振组合 |
| INV-02 | 参数数量、名字、free/fixed 状态、θ slots、bounds、耦合映射在所有接口一致；Custom、fix_var、var_equal、trans、chains_exact 都不例外 | 以实际 `AmpCalc` slots/拟合行为为参考；DecayInfo/analysis/ParameterPlan 对照测试 |
| INV-03 | `analysis` 与 `ToyMC` 共享不可变 `DecayInfo`/`AmpProgram`；各自持有独立 `AmplitudeRuntime` 与 workspace；runtime 不依赖 data/phsp/bkg | runtime 能从 DecayInfo 无数据构建；两个 runtime 实例隔离；无共享 static buffer |
| INV-04 | `EventData` 拥有权重和样本积分；`AnalysisState` 只拥有 θ/A/Gram/version；同步按 `ensureAmplitudes`/`ensureGram`；输出使用一致的 `FitSnapshot` | 权重归属测试；交错调用；异常路径恢复；输出后版本一致性 |
| INV-05 | 预检和实际分配使用同一份 per-runtime `ExecutionPlan` 尺寸；设备查询失败必须显式失败 | 内存账本测试；失败路径注入/fake query；Fit/ToyMC 计划分别验证 |
| INV-06 | 配置解析/校验失败时构造失败；不允许 `isValid()==true` 的空/半配置 | 负例配置测试；检查链/振幅/粒子连续性 |
| INV-07 | Backend 只集中 device guard、alloc/copy/query、peer transfer/reduce、可移植 launch 原语和 placement 策略；物理 kernel 留在数值模块；无逐事件 virtual dispatch | backend 依赖审计；debug 设备断言；sanitizer；CPU/fake backend |
| INV-08 | 静态模型、amp runtime、Objective、ToyMC、执行计划边界清楚；统计 nuisance/profile 不进入 DecayInfo；当前只实现 LS basis | include/接口审查；独立构造测试；通用 LS 参考测试 |
| INV-09 | 拟合、输出、ToyMC 等上层 feature 不依赖 `Analysis.h` 的实现私有细节；下层模块不反向 include 上层 | 构建依赖检查/CI include 规则；新文件边界审查 |
| INV-10 | 公开 Python API、config 语义和物理结果保持兼容；行为变化必须有明确设计决定和回归基线更新 | 全量 suite、golden NLL/Hessian、`fit.py` 与 `gen_toy_mc.py` 冒烟 |

关键补充：

- `DecayInfo` 的内部 Plan 必须 truly immutable；共享给多个消费者时不能通过 const_cast 或
  共享可变缓存破坏只读性。
- `AmpProgram` 只能包含不可变 block/slot/模板；设备特定编译结果/JIT 缓存若存在，应属于
  runtime/backend 并单独验证生命周期，不得成为共享可变状态。
- `CouplingMap` 和 `ThetaBindings` 的职责分开；未来统计参数不要偷渡到物理静态模型。
- `AmplitudeRuntime` 的富接口是内部 API；workspace 不进入公开接口；`AmpEvaluator` 只负责
  强度。
- `PhaseSpaceSource` 的权重、顺序、参考系和 RNG 状态必须显式；不能悄悄丢 TGenPhaseSpace
  proposal weight。
- `ExecutionPlan` 是每个 runtime 的分配事实，不是全局单例；`MemoryLayout` 只能由它派生。

---

## 5. 分阶段迁移

每个阶段都必须可编译、可测试、可回退；阶段之间不得靠长期未合并的大分支衔接。

### Phase 0 — 行为基线、失败复现与性能基线（Gate G0）

目标：先固定当前行为，把已知问题变成可重复测试；生产代码原则上不动（除了测试所需 hook）。

任务：

- P0.1 建立以**实际 AmpCalc slots / 拟合参数向量 / ROOT 输出**为参考的静态摘要 golden：
  链数、完整链串、振幅名、耦合映射、参数数量、free θ slots、trans 分组、nSigma、SL 数。
  当前 `DecayInfo` 对 Custom/fix_var/var_equal 的错误 theta 列表要记录为“待修正差异”，
  不得作为正确 golden 锁定。
- P0.2 增加配置负例测试：合法 YAML 但后段类型错误、缺失/非法外部文件、空链等，明确
  `isValid` 和构造失败的期望。
- P0.3 增加参数一致性测试：Custom 未声明/部分声明 `free`、`fix_var`、`free_var`、
  `var_equal`、`chains_exact` + `trans`，对照实际 `AmpCalc` slots。
- P0.4 增加运行时交错状态测试：`getNLL -> getHessian -> getFitFractions`、
  `writeResult`/`reCalcAmp`/`getHessian` 不同 θ 点交错。B4 目前按静态风险记录，测试固化
  后再决定是否升级为确定缺陷。
- P0.5 为舍选数学建立测试：解析 intensity、外部相空间来源、无权/带权概率和加权模式；
  接口实现前可用测试 stub 明确 `base_weight × intensity` 语义。
- P0.6 记录大样本 benchmark 基线：代表 config 的事件数、nAmp、nPolar、kernel launch
  配置、初始化时间、NLL/梯度耗时和峰值内存；与快速单元测试分开。
- P0.7 记录多 GPU/单 GPU 测试边界；只有单卡的环境不得把多卡用例当作已验证。
- P0.8 按 §7.4 建立 xfail 规则和 issue 跟踪。

Gate G0：新增测试能捕获 B1–B6 的当前行为；已知缺陷按 §7.4 用带 issue 的 strict xfail
跟踪；CPU/CUDA 基线和性能基线记录完成；未修复项不静默消失。

### Phase 1 — Config fail-fast、纯 host DecayInfo/ParameterPlan 与依赖清理（Gate G1）

目标：`DecayInfo` 成为唯一静态模型入口，参数语义从模型层直接得出；配置错误 fail-fast；
移除当前最明显的反向依赖。

任务：

- P1.1 把 ConfigParser 的“解析”和“验证”分开；后段异常/非法结构返回失败结果或抛异常，
  `isValid` 不得只看粒子表。外部 Resonances、Plot/Constraints 等路径同样检查。
- P1.2 统一静态模型为 `DecayInfo`（不可变 PImpl Plan）；包含链、共振态、JP/SL、全同组/
  nSigma、`CouplingMap`、`ThetaBindings`、振幅顺序/名字和 `Profile`。保留现有
  `print()`、`chains()`、`exactchains()` 等入口。
- P1.3 把 `ParameterPlan` 拆成 `CouplingMap` 与 `ThetaBindings`；修正 Custom 和
  fix_var/var_equal/trans 下的 theta 列表偏差；不再用一套通用线性映射覆盖所有参数语义；
  nuisance/profile 不进入 `DecayInfo`。
- P1.4 `DecayInfo`、预检、参数名生成统一从模型层读取；以实际 `AmpCalc` slots/拟合行为为
  参考 golden。`calculateAmplitudes` 在本阶段可通过显式兼容适配器继续使用旧 runtime 构造
  路径，但该适配器必须在 Phase 2A 移除。
- P1.5 移除 `ResultBuilder` 和 `PhspGramBuild` 对 `Analysis.h` 的反向 include；把所需 helper
  移到独立 support/小型 header，保持行为和公开 API 不变。
- P1.6 把已修复的 xfail 移除；新增对 `DecayInfo` 输出与旧错误输出的预期差异说明。

Gate G1：物理上等价的振幅名、耦合矩阵、参数数量、自由 θ slots 与基线一致；Custom/
fix_var/var_equal/trans 的 `DecayInfo` 输出与实际 slots 一致（这是有意的修正，不要求等于旧
错误输出）；负例 config 在构造期失败；未读取任何数据文件即可构造/打印模型信息；
`ResultBuilder`/`PhspGramBuild` 不再 include `Analysis.h`；旧公开 API 仍可用。

### Phase 2A — AmpProgram / AmplitudeRuntime 独立于数据与 analysis（Gate G2A）

目标：有一个完全不读 data/phsp/bkg、也不依赖 `analysis` 的振幅运行时；模型 block/slot
只构建一次，可对任意 momenta/params 求强度。

任务：

- P2A.1 `RuntimeBuilder` 从 `DecayInfo` 构建内部不可变 `AmpProgram`（block/slot/模板），
  不依赖数据样本或 `EventLayout` 内容。
- P2A.2 拆分“模型 block/slot 注册”和“对一批四动量的 SL 振幅求值”；`AmplitudeRuntime`
  持有自己的设备 buffer、batch offset、振幅输出、求导临时区和 workspace。
- P2A.3 定义公共窄接口 `AmpEvaluator::intensity` 与内部拟合接口
  (`evaluateAmplitudes` / `amplitudeDerivatives` / batch/workspace 管理)；区分 ∂A/∂θ 与
  NLL gradient/Hessian；不暴露 workspace。
- P2A.4 把 `AmpGen.cu` 的 host 侧 runtime 模型/block 注册从 kernel/求值/梯度/Hessian 中
  拆出到足以支持上述接口的边界；这是为运行时边界服务，不是纯文件搬家。
- P2A.5 确保不同 `AmplitudeRuntime` 实例不共享可变缓冲；runtime 明确不可重入/非线程安全。

Gate G2A：可在没有 `analysis`、没有 data/phsp 文件的情况下从 `DecayInfo` 构建 runtime
并对任意四动量返回强度；同一模型/参数下与基线强度一致；两个 runtime 实例交替使用不互相
污染；workspace 不暴露在公开接口。NLL 的集成留到 Phase 2B。

### Phase 2B — analysis 使用 Runtime；EventData/AnalysisState/FitSnapshot（Gate G2B）

目标：`analysis` 使用自己的 runtime，不再重复推导模型；θ/A/Gram 的状态协议统一但保留
NLL 热路径；权重归 `EventData`。

任务：

- P2B.1 `analysis` 拥有本对象的 `AmplitudeRuntime`（从共享 `DecayInfo/AmpProgram` 构建），
  移除内部重复的模型语义推导；`calculateAmplitudes` 只保留必要适配。
- P2B.2 拆分 `EventData`（不可变）与 `AnalysisState`/FitCache（可变）：权重、四动量、
  样本积分常量进入 `EventData`；`AnalysisState` 只保留当前 params/θ、常驻 A、Gram、
  version/脏标记。
- P2B.3 实现两级同步：`ensureAmplitudes(theta)`、`ensureGram()`。free-θ NLL 继续使用现有
  融合扫描，不要求每轮重建 Gram；不得为了统一状态拖慢 NLL 热路径。
- P2B.4 输出和派生结果通过版本一致的 `FitSnapshot` 读取；允许缓存更新，但输出前后不得
  出现 θ、A、Gram 处于不同参数点。不要为了“只读”强制恢复旧的大型缓存。
- P2B.5 `getNLL`、`getHessian`、`reCalcAmp`、`writeResult`、`getFitFractions`、
  `computeMatrixErrors` 等迁移到统一状态协议；清理或隔离 `writeInterfResult` 等死路径。
- P2B.6 保留 `analysis` 公开 API；签名扩展只新增接口并适配旧接口。

Gate G2B：同一模型/参数下 NLL/梯度/Hessian/fit fraction 与基线一致；不同 θ 点的交错调用
不再混合状态；`EventData` 权重不可变、`AnalysisState` 无权重；`analysis` 只持有一份自己的
runtime；`ToyMC` 的正式独立入口仍在 Phase 3，但模型共享规则已经固定。

### Phase 2C — ExecutionPlan / RuntimeSpec / Backend 原语（Gate G2C）

目标：每个 runtime 按场景拿自己的计划；实际分配、设备查询和内存对账有可验证的唯一依据。

任务：

- P2C.1 定义 `RuntimeSpec`：backend/device/precision、resident/batch、batch size/streaming、
  可选 `EventLayout`；Fit 与 ToyMC 分别创建。
- P2C.2 `RuntimeBuilder`/`ExecutionPlan` 从 `DecayInfo::Profile + RuntimeSpec` 计算 A、SL、
  Gram、workspace、分块和放置；实际分配只使用该计划；`cudaMemGetInfo` 失败显式报错，
  不能再回退到“未知=总显存”。
- P2C.3 Backend 统一 device guard、alloc/copy/query、peer transfer/reduce、`CTPWA_LAUNCH`
  和 placement 策略；物理 kernel 留在各自数值模块，不迁移到 backend；逐事件热路径不引入
  virtual dispatch。
- P2C.4 加内存账本/失败路径/设备放置测试；真实多卡在集群补回归，单卡只验证接口和假设备
  逻辑。
- P2C.5 第一阶段只实现 host 存储 + 分块送 GPU；CPU/GPU 同时执行需要独立 ADR，不能在本
  阶段顺带引入双后端加载和类型注册方案。

Gate G2C：Fit 与 batch/ToyMC 场景可以分别构建 `ExecutionPlan` 和实际分配；分配字节与计划
一致；设备查询失败显式失败；无“唯一全局布局”；不承诺 CPU/GPU 同时执行。

### Phase 3 — 独立 ToyMC + TGenPhaseSpace（Gate G3）

目标：ToyMC 不再初始化 analysis，也不依赖内建相空间生成器；外部生成器经显式批次接口接入。

任务：

- P3.1 实现 `PhaseSpaceSource`/`PhaseSpaceBatch`：`momenta`、`base_weights`、
  `final_state_order`、`frame`；统一权重公式和 RNG/seed 语义。
- P3.2 `AmplitudeRuntime` 可以在独立进程中由 `DecayInfo` 构建；ToyMC 持有自己的 runtime，
  只需 `AmpEvaluator::intensity` 窄接口。
- P3.3 内建 `PhaseSpaceGenerator` 作为一个 `PhaseSpaceSource` 实现；TGenPhaseSpace 写适配器；
  `ToyMC` 不再内部固定构造生成器。
- P3.4 保留 `analysis.generateMC` 作为兼容包装；`writeMC` 仅依赖 event writer/最终态信息；
  提供独立 Python/C++ ToyMC 入口。
- P3.5 测试不构造 analysis、不读 data/phsp/bkg：同一内建 generator/seed 可逐事件一致；
  TGenPhaseSpace 与内建 GENBOD 比较权重语义和统计分布，不要求逐事件相同。
- P3.6 测试 RNG 状态推进：不同 batch 不能重复同一 seed；TGenPhaseSpace 的 `gRandom`
  状态由适配器管理或恢复。

Gate G3：在没有 analysis、没有 data/phsp 文件的进程中可完成一次 ToyMC；`base_weights`
语义正确；同一个内建 generator/seed 与兼容包装一致；外部 generator 按统计/权重语义验证；
旧 `analysis.generateMC` 仍可用。

### Phase 4 — Objective / LikelihoodTerm 接口抽取（Gate G4）

目标：固定外部拟合目标接口，使条件似然等统计模型将来可以独立扩展，不侵入振幅模型。

任务：

- P4.1 将现有 NLL 抽成 `Objective`/`LikelihoodTerm`；拟合器只依赖统一
  value/grad/Hessian 接口；保留 `getNLL/getHessian` 兼容 API。
- P4.2 明确 ∂A/∂θ 由 `AmplitudeRuntime` 提供，NLL gradient/Hessian 由 `Objective`/拟合
  层提供；不把两类导数混为一个接口。
- P4.3 nuisance/profile 等统计参数只允许在 Objective/拟合参数层扩展，不放入 DecayInfo。
- P4.4 用合成项验证新增 term 不改变 runtime/model 构建；条件似然实际物理公式留到后续
  feature track。
- P4.5 兼容现有 `fit.py` 与 `analysis` 输出。

Gate G4：同一参数下 NLL/梯度/Hessian 与基线一致；拟合器驱动的目标接口可替换一个测试
term；现有公开 API/ROOT 输出不变；模型语义未因目标改动而重新侵入。

### 后续 feature track（对应接口稳定后另行 ADR）

- **F1 条件似然**：在 G4 之后实现具体 `LikelihoodTerm`、条件变量/类别和 nuisance/
  profile 参数；不需要修改 `DecayInfo` 的物理模型语义。
- **F2 CPU-GPU 混合/显存分级**：在 G2C 之后先做 host 存储 + 分块 GPU 计算；真正 CPU/GPU
  同时执行需要独立 ADR，覆盖后端 `.so` 加载与类型注册问题。
- **F3 特殊振幅基/辐射衰变**：在 G2A 之后评估 `AmplitudeStrategy` 和 `CouplingMap` 的
  扩展；当前只实现 LS；helicity/multipole 等物理形式化必须另立 ADR。
- **F4 旧接口清理**：`writeInterfResult` 等死路径的删除/隔离不作为功能前置；可以在
  G2B 后单独小 PR 处理。helper 清理和 AmpGen 拆分已分别并入 Phase 1/Phase 2A。

---

## 6. 智能体团队执行方式

### 6.1 工作流与依赖

| 工作流 | 阶段/Gate | 主要任务 | 依赖 | 主要文件/目录（示例） |
|---|---|---|---|---|
| W0 | Phase 0 / G0 | 基线、golden、负例、benchmark harness | 无 | `tests/`、测试记录 |
| W1 | Phase 1 / G1 | Config 校验 fail-fast | W0 | `src/config/Config.cu`、`include/config/Config.cuh` |
| W2 | Phase 1 / G1 | `DecayInfo` 统一静态模型/PImpl、`ParameterPlan` | W0 | `src/config/Info.cu`、`include/config/Info.cuh`、新 model 文件 |
| W3 | Phase 1 / G1 | helper 反向依赖清理 | W0 | `src/app/ResultBuilder.cu`、`src/fit/PhspGramBuild.cu`、support header |
| W4 | Phase 2A / G2A | `AmpProgram`、`AmplitudeRuntime`、`AmpEvaluator`、AmpGen 边界拆分 | G1 | `src/amplitude/AmpGen.cu`、runtime builder、bindings |
| W5 | Phase 2B / G2B | `analysis` 接入 runtime；`EventData`/`AnalysisState`/`FitSnapshot` | G2A | `src/app/AnalysisMethods.cu`、`AnalysisWrite.cu`、fit/统计文件 |
| W6 | Phase 2C / G2C | `RuntimeSpec`/`ExecutionPlan`/memory/backend 原语 | G2B | `src/device/`、`include/device/`、分配点 |
| W7 | Phase 3 / G3 | 独立 ToyMC、`PhaseSpaceSource`、TGenPhaseSpace 适配器 | G2A + G2C | `src/io/ToyMC.cu`、`PhaseSpace.cuh`、`RejectionSampler.*`、bindings |
| W8 | Phase 4 / G4 | `Objective`/`LikelihoodTerm` 抽取 | G2B + G2C | `include/fit/NLLFunction.h`、fit/统计相关文件 |
| W9 | 后续 | F1–F4 ADR/feature track | 各自 gate | 按 feature 拆分 |

### 6.2 并行规则

- **先合同后并行**：`DecayInfo`、`AmpProgram`、`AmplitudeRuntime`、`PhaseSpaceSource`、
  `Objective` 的接口先由接口 owner 写成 header/ADR，其他 agent 只针对固定接口实现。
- **关键路径串行**：`DecayInfo/ParameterPlan -> AmpProgram/AmplitudeRuntime ->
  AnalysisState -> Objective` 是核心关键路径；不要同时让多个 agent 修改
  `Analysis.h`、`Initialize.cu`、`AmpGen.cu` 中的同一批函数。
- **热文件单 owner**：`include/app/Analysis.h`、`src/app/Initialize.cu`、
  `src/app/AnalysisMethods.cu`、`src/amplitude/AmpGen.cu`、`src/app/main.cu`、
  `example/fit.py` 在并行期间只能由集成 owner/接口 owner 合并修改。其他 agent
  优先新增文件、测试和独立 feature 模块，通过 PR 交给集成 owner 接线。
- **可并行任务**：W1/W2/W3 在接口冻结后可并行；W4→W5→W6 按 gate 串行推进，但它们新增的
  文件/测试可以在接口冻结后并行开发；W7 与 W8 在 G2C 后可以按文件边界并行，不能同时修改
  相同热文件。
- **运行时共享规则**：agent 不得让两个消费者共享同一个可变 `AmplitudeRuntime`；只可共享
  `DecayInfo` 和内部 `AmpProgram`。不得新增函数级 static 缓存。
- **集成 owner**：每个 gate 指定一个集成 owner，负责接口裁决、冲突合并、跨 agent 验证和
  最终 gate 运行；没有 owner 的跨层改动不能直接进入主线。

### 6.3 Agent 任务卡模板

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

- 改变生产代码的 agent 必须给出 CPU 编译/测试结果；涉及 GPU 的必须说明实际跑过 GPU 路径和
  未覆盖项。
- 任何新增/修改的模型语义必须附带 golden/差分测试；不能只更新 golden 使测试通过。
- 任何接口变化必须给出旧接口适配策略；不允许在多个 feature 中分别特判。
- 不允许在多个消费者间共享可变 `AmplitudeRuntime`/workspace；不允许新增共享函数级 static。
- 发现既有失败或 flaky 先用最小复现记录，不能通过 skip/xfail 让新 PR 看似全绿；
  xfail 必须遵守 §7.4。
- 不提交临时文件、调试输出、个人集群路径或未声明的环境变量默认行为。

---

## 7. 测试与 Gate 策略

### 7.1 测试分层

1. **模型层（host-only）**：配置负例、`DecayInfo` 静态摘要 golden、`CouplingMap`/
   `ThetaBindings`、精确链串、free/fixed/trans/var_equal。
2. **运行时层**：无数据构建 runtime、`AmpEvaluator` intensity、独立 runtime 实例隔离、
   振幅/导数和 NLL/Hessian 对照、CPU/CUDA、常驻/流式。
3. **状态层**：`EventData` 权重归属、`ensureAmplitudes`/`ensureGram`、`FitSnapshot`、
   不同 θ 交错调用、异常路径恢复、多 analysis 实例隔离。
4. **feature 层**：独立 ToyMC/外部 generator、带权相空间、输出格式、fit.py 与
   gen_toy_mc.py 冒烟。
5. **服务层**：device/query 失败、fake backend、单卡/多卡、sanitizer、大样本性能基准。

### 7.2 必跑 Gate

- CPU 后端全量测试；
- CUDA 后端的既定分组测试（使用独立进程/批次，避免 session 级 analysis 缓存把
  8 GiB 卡撑爆；不能把 OOM 当通过或静默跳过）；
- host CPU-backend C++ 单测；
- 本阶段新增的接口/状态/golden 测试；
- 大样本性能基准（可在 nightly/集群运行，但结果必须归档并与基线比较）；
- 多 GPU 用例在真实多卡机器上补跑；单卡环境只允许验证接口和假设备逻辑，
  不能宣称多 GPU 已通过。

### 7.3 兼容性与 golden 来源

- 公开 Python API 名称和调用方式不破坏；
- 现有 config 不因严格校验被静默拒绝；若确需破坏兼容，先记录迁移规则并加兼容测试；
- ROOT 输出对象名、参数顺序、图例与已有 plot 脚本保持兼容；
- 数值结论、NLL、梯度/Hessian 和 fit fraction 在未声明变更时符合 golden 容差；
- **G1/G2 的 golden 以实际 `AmpCalc` slots / 拟合参数行为 / ROOT 输出为基准**，不得以
  当前已知错误的 `DecayInfo` theta 列表为基准；
- `DecayInfo` 对 Custom/fix_var/var_equal 的修正属于有意差异，需写入预期差异记录并提供
  对应测试，不能要求新旧输出逐项相同。

### 7.4 已知失败与 xfail 规则

- Phase 0 可以用 xfail 记录已确认的基线失败，但必须：
  - 带明确 issue/计划条目编号；
  - 使用 strict xfail（`xfail_strict=True` 等价语义）；
  - 修复 PR 同步移除 xfail；
- 后续阶段原则上不得新增 xfail；确需临时标记时也必须绑定 issue、使用 strict 模式，并在
  修复 PR 中移除，不能留下无期限 xfail；
- 不允许用 skip 或 xfail 把新 PR 伪装成全绿；所有已知失败必须有显式跟踪。

---

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 大重构周期长、合并困难 | 阶段化、每阶段可回退；旧 API/适配器保留；禁止一次性重写 |
| 性能退化 | Phase 0 先建大样本 benchmark；每个 runtime/strategy 改动对标；保留通用实现作为 fallback |
| 模型语义漂移 | 唯一公开静态模型 DecayInfo；golden/旧新差分测试；参数一致性测试 |
| 两个消费者误共享可变 runtime | 不变量 INV-03；接口只共享 DecayInfo/AmpProgram；runtime 构造/隔离测试 |
| 把多个阶段混在一个 PR | 使用 G0/G1/G2A/G2B/G2C/G3/G4 独立 gate；每个 PR 只承诺一个 gate |
| 隐藏设备错误和跨卡错误 | backend 集中设备 guard/transfer/query；buffer 记录设备；fake backend + compute-sanitizer + 集群多卡 |
| 多智能体互相覆盖代码 | 合同先行；热文件单 owner；独立 worktree/分支；集成 owner 只按接口合并 |
| 条件似然/物理专用基实现错误 | 先参考公式/解析极限；通用 LS 与专用实现对照；梯度/Hessian 有限差分；不在 fit/输出特判 |
| CPU-GPU 混合调度复杂度过高 | 第一阶段严格限制为 host 存储 + 分块送 GPU；真正同时执行另立 ADR |
| 严格校验破坏旧配置 | 用现有 config/外部文件做兼容扫描；报告位置和修复建议；必要时兼容开关 |
| 测试环境显存不足、session cache 干扰 | GPU 测试按文件/批次隔离；避免跨测试长生命周期 analysis 缓存；记录实际可用设备 |
| 抽象过度、开发变慢 | 只保留 `DecayInfo`、`AmpProgram`/`AmplitudeRuntime`、`Objective`、`ExecutionPlan` 等必要边界；先静态工厂后 registry |
| 共享设备编译/JIT 状态 | AmpProgram 只存不可变 host block/slot/模板；设备编译缓存和 runtime 资源归属明确、逐实例测试 |
| 公共命名再次分裂 | 公共静态模型只叫 DecayInfo；内部 Plan/ModelPlan 不导出；接口评审按本计划术语 |

---

## 9. 待决策问题

以下问题不是本计划的阻塞项，但在进入对应阶段前需要明确：

1. **Config fail-fast 范围**：所有后段异常一律 fail-fast，还是保留某些外部 resonance 文件的
   容错行为？如果保留，必须给出明确语义和测试。
2. **条件似然第一版边界**（F1，G4 后）：按类别/区域条件、nuisance/profile，还是其他
   conditioning；哪些条件变量进入 `EventData`？
3. **`CouplingMap` 的通用程度**：第一版是线性（复矩阵）映射还是允许更一般的映射？
   这影响 F3 特殊振幅/参数减少的表达方式。
4. **`FitSnapshot` 的生命周期/持有方式**：只读引用、轻量拷贝，还是版本戳 + 访问器？
   是否进入公共 API？不能因此复制大型 A/Gram 缓存。
5. **`writeInterfResult` 的去留**：删除、隔离到 compatibility 层，还是保留为明确废弃 API；
   会影响公开 API 兼容策略。
6. **真正 CPU/GPU 同时执行的 ADR**：当前单进程只加载一个后端 `.so`，需要决定未来是否支持
   双后端加载、类型注册和调度；第一阶段不做。
7. **后续 feature track 的优先级**：F1 条件似然、F2 CPU-GPU 内存分级、F3 特殊振幅基；
   它们不应同时占用同一批关键文件。
8. **设备特定编译/JIT 缓存**：它属于 runtime、backend 还是共享缓存？需要明确生命周期与
   并发/多对象隔离。

---

## 10. 第一个里程碑与建议顺序

### M1 — G0 + G1（Phase 0 + Phase 1）

1. 基线测试、负例测试、参数一致性和状态交错测试；
2. Config fail-fast；
3. `DecayInfo` 统一静态模型（PImpl），`ParameterPlan`（`CouplingMap` + `ThetaBindings`）；
4. 修正 Custom/fix_var/var_equal/trans 的 theta 语义；
5. 移除 `ResultBuilder`/`PhspGramBuild` 对 `Analysis.h` 的反向依赖。

可检验结果：

- `DecayInfo.print()` 不需要 analysis、不需要数据文件；
- 所有 config 的静态模型摘要与参数 golden 有记录；已知错误输出标为有意修正；
- 参数名/实际 slots 一致；
- 非法配置不会构造出有效分析对象；
- 公共 API/物理结果未变。

### M2 — G2A + G2B（Phase 2A + Phase 2B）

1. 独立 `AmpProgram`/`AmplitudeRuntime`/`AmpEvaluator`；
2. `analysis` 使用自己的 runtime，删除内部模型二次展开；
3. `EventData` 拥有权重和样本积分，`AnalysisState` 只拥有 θ/A/Gram/version；
4. `ensureAmplitudes`/`ensureGram` 两级同步；
5. `FitSnapshot` 和输出一致性。

可检验结果：

- 无 analysis、无数据文件可以构建 runtime 并求强度；
- analysis 与 ToyMC 共享 `DecayInfo`/`AmpProgram` 的设计清晰，但各自持有独立 runtime 的
  不变量可测试；
- 交错 API 调用不再混合 θ；
- NLL/梯度/Hessian 保持基线；
- 输出获取版本一致的 `FitSnapshot`。

### M3 — G2C + G3（Phase 2C + Phase 3）

1. 每场景 `ExecutionPlan`/`RuntimeSpec`；
2. 实际分配使用计划，设备查询失败显式报错；
3. backend 原语集中化但不搬物理 kernel；
4. 独立 ToyMC + `PhaseSpaceSource` + TGenPhaseSpace 适配器。

可检验结果：

- Fit/ToyMC 计划分开；
- 内存账本/失败路径/设备放置有测试；
- ToyMC 不构造 analysis、不读 data/phsp/bkg；
- 相空间权重/顺序/参考系/RNG 语义明确；
- 同一内建 generator 同 seed 可复现，外部 generator 按统计语义验证。

### M4 — G4（Phase 4）

1. `Objective`/`LikelihoodTerm` 抽取；
2. 通用拟合目标接口；
3. nuisance/profile 参数归属拟合层。

后续 feature track（F1/F2/F3/F4）在对应接口稳定后另立 ADR；不阻塞 M1–M4。

---

## 11. 变更检查单

### 新增/修改物理模型、参数语义或振幅基时

- [ ] 改的是 `DecayInfo`（内部 Plan）还是 runtime 在偷偷重新解释？
- [ ] `CouplingMap` 与 `ThetaBindings` 是否分开？是否把统计 nuisance 塞给了 DecayInfo？
- [ ] golden 是否以实际 `AmpCalc` slots/拟合行为为参考？有意输出差异是否记录？
- [ ] 是否影响 `DecayInfo.print()`、fit 向量、Hessian、ToyMC 参数和 ROOT 输出？
- [ ] 是否只在 fit/输出层修补系数或特例？

### 新增/修改 runtime 或状态路径时

- [ ] 是否只共享不可变 `DecayInfo`/`AmpProgram`，每个消费者有独立 `AmplitudeRuntime`/workspace？
- [ ] 是否引入函数级 static buffer 或共享可变设备状态？
- [ ] runtime 的公共窄接口是否仍只有 `intensity`？workspace 是否被误暴露？
- [ ] θ/A/Gram 是否通过 `ensureAmplitudes`/`ensureGram` 更新？输出是否使用一致 `FitSnapshot`？
- [ ] 是否区分 ∂A/∂θ 与 NLL gradient/Hessian？

### 新增/修改 kernel 或设备路径时

- [ ] 是否使用 backend 原语处理 device guard、alloc/copy/query、transfer/reduce 和 launch，
      没有在业务层直接 set device/copy/query？
- [ ] 物理 kernel 是否仍在对应数值模块，没有被错误搬进 backend？
- [ ] 是否避免逐事件 virtual dispatch？
- [ ] buffer 所属设备、跨设备传输和 launch/grid/batch 策略是否显式？
- [ ] 是否有小输入正确性测试、CPU/GPU parity、性能基准和失败路径测试？
- [ ] `ExecutionPlan` 是否按 Fit/ToyMC 场景构建，而非全局单例？

### 新增拟合目标或统计量时

- [ ] 是否新增 `LikelihoodTerm`/Objective，而不是修改 AmpRuntime？
- [ ] 是否区分振幅导数与目标函数导数？
- [ ] 统计 nuisance/profile 参数是否留在 Objective/拟合层？
- [ ] 是否保持现有 NLL/Hessian/ROOT 输出兼容？

### 新增 ToyMC/相空间功能时

- [ ] 是否使用 `PhaseSpaceSource`/`PhaseSpaceBatch`，保留 base weights、顺序、参考系和 RNG 状态？
- [ ] 是否明确 weighted/unweighted 的权重公式，并测试 base weight 不为空的情况？
- [ ] 是否避免每批重置同一 seed？
- [ ] 是否能在没有 analysis、没有 data/phsp/bkg 的进程里运行？
- [ ] 同一 seed 的逐事件一致性是否只针对同一个生成器；跨生成器是否只做权重/统计验证？

### 修改文件结构时

- [ ] 是否引入下层 include `Analysis.h` 或上层 include 私有实现？
- [ ] 是否在独立文件里能编译和测试？
- [ ] 是否保留旧 API 的适配层，而不是一次性切断外部脚本？
- [ ] xfail/skip 是否遵守 §7.4，并已绑定 issue 与修复退出条件？
