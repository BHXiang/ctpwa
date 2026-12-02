# CTPWA 多 GPU、显存生命周期与 analysis 解构方案

> 状态：设计建议 **v0.2**（2026-12 修订，见下方"修订要点"）
> 初版：v0.1，2026-11-27
> 适用范围：`refactor/modular` 后续开发
> 核心目标：**多卡资源归属明确、显存峰值可复核、`analysis` 只做编排，不再成为连锁 bug 的来源。**
>
> **v0.2（2026-12）修订要点**：
> 1. §5.3 的"`analysis` 内不出现 `cudaMalloc`"改成**分层规则 + 棘轮**——基础分配函数不需要重新设计，
>    要治的是"业务代码直接管内存"（详见 §5.3 的事故表）。
> 2. 阶段 4 从描述性目标改成四条可验收子步骤（4.1–4.4）。
> 3. 阶段 3b 的原假设（phsp 振幅算了两遍）**被实测推翻**，改为换掉病态 cuBLAS 调用。
> 4. 新增 "§11 经验教训 → 设计规则"，把本轮的实测教训固化成判据。

## 1. 为什么只做这两条主线

当前 `analysis` 仍同时掌握多类可变状态：事件 offset、振幅和 SL 表、当前 theta、
多卡临时 buffer、NLL/Hessian、积分输出、ROOT 文件以及设备状态。结果是一次局部修改
可能影响不相关的路径：

- 改显存释放，后续 Hessian 继续使用旧指针；
- 改 `writeResult`，改变 theta、offset 或当前设备，随后 NLL 出错；
- 改多卡归约，积分或拟合分数使用另一套样本口径；
- 预检和实际分配使用不同的显存计算方式；
- 首个 CUDA 错误被后续的 OOM、非法参数或段错误掩盖。

本方案只优先处理两个问题：

1. **多 GPU 分配、复制、同步和释放必须有明确所有权；**
2. **`analysis` 必须解构为薄的组合入口。**

不追求把所有 CUDA 基础函数包装成 manager，也不重写成另一套拟合框架。

## 2. 设计原则

### 2.1 基础 CUDA 调用不需要抽象

`cudaMalloc`、`cudaMemcpy`、`cudaFree`、`cudaSetDevice` 可以保留。需要抽象的是：

- buffer 在哪张卡；
- 分配多少字节；
- 谁负责释放；
- 何时允许释放；
- kernel 是否仍在使用；
- 多卡如何分片、广播和归并。

普通的 `CTPWA_CHECK(...)` 检查返回码已经足够，不需要 `CudaManager::malloc()` 这类空包装。

### 2.2 先明确所有权，再拆模块

每块设备内存必须能回答：

```text
在哪张卡？多少字节？谁分配？谁释放？哪个布局项对应？何时失效？
```

优先用 RAII 和 workspace 管理生命周期，不靠调用者记住在某个函数末尾手动 free。

### 2.3 显存布局只有一个真相来源

预检、实际分配、offset、日志和测试必须读取同一份 `MemoryLayout`。禁止：

- 预检按总振幅数估算 SL，实际分配却按独立 JP/cas；
- 预检按编译期 complex 大小估算 A，实际按运行期 float2 存储；
- 一个函数按单卡事件数计算，另一个函数按全样本计算；
- 构造期、拟合期和 Hessian 期的临时空间混为一个总数。

### 2.4 `analysis` 只组合，不实现所有细节

`analysis` 是用户 API 和内部模块的组合根。它不应直接管理裸指针、逐卡循环、ROOT 文件或
每个临时 buffer。方法名和公开签名保持不变，但内部应尽量只做参数检查和委派。

### 2.5 显式状态，减少隐藏副作用

耦合、theta、振幅版本、事件 offset 和设备状态必须显式传递。特别要避免：

```text
getNLL 改变隐藏 theta → writeResult 又依赖该 theta → 调整调用顺序后结果改变
```

如果保留缓存，必须用参数版本说明缓存何时有效。

### 2.6 渐进迁移，保持物理语义

不改 YAML、Python API、参数顺序、振幅名、ROOT 对象名和默认数值约定。每一阶段都应可
编译、可回归、可回退，不做一次性大重写。

## 3. 目标结构

```text
用户 Python API
      ↓
analysis（薄编排层）
      ↓
AnalysisContext
  ├── DecayModel          只读物理模型
  ├── DeviceContext       主卡、设备集合、stream、错误上下文
  ├── MemoryLayout        每卡布局与显存账本
  ├── AmplitudeStorage    A、SL、动量、置换表等常驻资源
  └── FitWorkspace        NLL/Hessian 临时工作区
      ↓
NLL / Hessian / Integrals / ResultBuilder（自由函数或小型算法模块）
      ↓
FitResult（普通数据对象）
      ↓
RootResultWriter（只负责 ROOT I/O）
```

依赖规则：

- 物理算法不直接操作 ROOT；
- 输出模块不修改拟合状态；
- `MemoryLayout` 不启动 kernel；
- backend 不解释共振态或衰变链；
- `analysis` 不拥有无归属的静态设备缓冲。

## 4. 多 GPU 与显存生命周期设计

### 4.1 `DeviceBuffer`：单块设备内存的所有权

建议最小接口：

```cpp
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(int device, std::size_t count);
    ~DeviceBuffer();                    // 正常生命周期内释放

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&&) noexcept;

    T* get() const { return ptr_; }
    int device() const { return device_; }
    std::size_t bytes() const { return bytes_; }

    void release();                     // 显式提前释放，幂等
    void disarm();                      // 进程退出期仅放弃所有权，不再调用 CUDA
private:
    T* ptr_ = nullptr;
    int device_ = -1;
    std::size_t bytes_ = 0;
};
```

要求：

- 禁止拷贝，防止同一指针被释放两次；
- 移动后只保留一个所有者；
- `release()` 在分配它的设备上执行，且可重复调用；
- 部分多卡分配失败时，已分配部分必须全部回收；
- 析构函数不抛异常，退出阶段可选择 `disarm()`；
- 不把 `cudaSetDevice` 隐藏在析构函数里，必要时用 `DeviceGuard` 或 `ensure_device`。

`DeviceBuffer` 只负责所有权，不负责 SL、振幅或 Hessian 公式。

### 4.2 `MultiGpuStorage`：多卡分片和归并

```cpp
template <typename T>
class MultiGpuStorage {
public:
    void allocate(const BufferLayout& layout);
    void broadcast(int primary, const T* source);
    void reduceTo(int primary, ReduceOp op);
    void clear();

    std::size_t bytes(int gpu) const;
    DeviceBuffer& at(int gpu);
    const DeviceBuffer& at(int gpu) const;
private:
    std::vector<DeviceBuffer> per_gpu_;
};
```

职责：

- 每卡分片分配；
- 主卡广播；
- 跨卡复制和归并；
- 统一释放；
- 记录每卡实际分配字节数。

它不应决定物理分波和事件定义，这些由 `MemoryLayout` 输入。

### 4.3 `MemoryLayout`：唯一布局与显存账本

建议至少包含：

```cpp
struct MemoryLayout {
    int n_amplitudes = 0;
    int n_polar = 1;

    std::size_t amplitude_element_bytes = 0;
    std::size_t derivative_element_bytes = 0;

    std::vector<int> resident_events;   // 每卡 phsp+data+bkg；流式时不含 phsp
    std::vector<int> slcombs_per_jp;   // 独立 JP/cas，不按共振组合重复
    std::vector<int> nsigma_per_jp;    // 全同粒子置换项数

    std::size_t amplitudeBytes(int gpu) const;
    std::size_t slTableBytes(int gpu) const;
    std::size_t momentaBytes(int gpu) const;
    std::size_t derivativeBytes(int gpu) const;
    std::size_t residentBytes(int gpu) const;
};
```

另设阶段账本：

```text
constructor_peak  构造期 A + 当前 JP/SL + 已保留自由 SL + 临时上转
fit_resident      A + 自由 SL + 常驻权重/动量/dF
nll_workspace     NLL/梯度临时 buffer
hessian_peak      vv/vθ/θθ + 上转窗口 + 多卡归并
output_workspace  writeResult 上转、直方图、矩阵和 ROOT 临时空间
```

要求：

- `estimate()` 与 `allocationRecord()` 可以逐项比较；
- 常驻和临时峰值分开，不把不同生命周期的表简单相加；
- `q0`、JP 和共振组合只能来自 `DecayModel`，不由 DeviceManager 重新推导。

### 4.4 `FitWorkspace`：临时资源的边界

按算法划分工作区：

```text
NllWorkspace       NLL forward/backward 复用缓冲
HessianWorkspace   Hessian vv/vθ/θθ、上转窗口、归并缓冲
OutputWorkspace    writeResult 临时上转和结果缓冲
```

要求：

- 工作区随 `AnalysisContext` 或一次算法调用存在；
- 不再使用没有明确所有者的进程级静态设备缓冲；
- 临时上转窗口根据当前空闲显存和 `nPolar×nAmp` 限制；
- 多次调用可复用，但不能跨 analysis 对象共享未定义版本的缓存；
- 每个窗口大小和当前设备在日志中可诊断。

## 5. `analysis` 解构方案

### 5.1 保留的公开接口

以下接口不变：

```python
ana = ctpwa.analysis(config, fit_mode)
ana.getNLL(params)
ana.getHessian(params)
ana.reCalcAmp(theta)
ana.writeResult(...)
```

内部只保留少量组合状态：

```cpp
class analysis {
    std::shared_ptr<const DecayModel> model_;
    DeviceContext device_;
    MemoryLayout layout_;
    AmplitudeStorage amplitudes_;
    FitWorkspace fit_workspace_;
    FitState fit_state_;
};
```

`FitState` 至少包含耦合、theta 和振幅版本。若 offset 也影响缓存，必须纳入版本判断。

### 5.2 方法只做编排

示例：

```cpp
torch::Tensor analysis::getHessian(torch::Tensor params)
{
    checkParams(params, device_.primary());
    return computeFullHessian(
        params, model_->desc(), amplitudes_, fit_workspace_, fit_state_, device_);
}
```

```cpp
void analysis::writeResult(torch::Tensor params, const std::string& filename, ...)
{
    FitResult result = buildFitResult(
        params, model_->desc(), amplitudes_, fit_workspace_, fit_state_, device_);
    RootResultWriter writer(filename);
    writer.write(result);
}
```

公开方法只负责：

- 参数设备、dtype、维度检查；
- 选择正确的 `FitState`；
- 调用自由函数或小型算法模块；
- 返回结果。

### 5.3 `analysis` 不再承担的职责

| 职责 | 新归属 |
|---|---|
| 事件划分和 offset | `EventLayout` |
| 显存估算和分配记录 | `MemoryLayout` |
| A/SL/动量等常驻表 | `AmplitudeStorage` |
| NLL/Hessian 临时表 | `FitWorkspace` |
| 振幅重新计算 | `AmplitudeBuilder` |
| 积分、效率和拟合分数 | `MatrixIntegrator` |
| 直方图和结果收集 | `ResultBuilder` |
| ROOT 文件操作 | `RootResultWriter` |
| 参数名、slot、约束 | `Parameters` |

**硬约束（v0.2 修订）**

初版写的是"`analysis` 内不直接出现 `cudaMalloc/cudaFree`"。实施到阶段 3 后要修正这条：
**`cudaMalloc/cudaFree` 是正确的基础原语，不需要重新设计**；有问题的是"业务代码直接管内存"。
那条计数只是**代理指标**，照它做全量清扫收益很低。改成分层规则 + 棘轮：

| # | 约束 | 判据（可自动检查） | 现状 |
|---|---|---|---|
| 1 | `cudaMalloc/cudaFree` 只允许出现在**所有权原语**（`DevBuffer`、各 workspace）与 `device/` 后端层 | 棘轮脚本：`src/`+`include/` 里裸分配计数**只许降**（同 `scripts/check_device_calls.sh` 的做法） | 约 60 处待收敛，**不做全量清扫**，新代码不许新增 |
| 2 | 设备缓冲必须能回答"在哪张卡、多大、谁释放" | 类型即答案：`DevBuffer`/workspace 成员 | 阶段 3 已覆盖 NLL/Hessian/输出三条路径 |
| 3 | 输出函数不改变 NLL 依赖的 theta/offset/设备状态 | `tests/test_write_leaves_state.py`（已通过） | ✅ 已满足 |
| 4 | 不允许无归属的静态设备缓冲 | `grep 'static .*DevBuffer'`；NLL 单例已改按对象 | ✅ 已满足 |
| 5 | `analysis` 不读 SL 表内部字节布局 | `grep d_slamp\|slamp_tab\|slCombs src/app include/app` = 0 | ✅ 已满足 |
| 6 | ROOT 不出现在拟合计算路径 | 拟合路径（NLL/Hessian）不 include ROOT | ✅ 已满足（ROOT 只在 `output/`） |
| 7 | 多卡循环只出现在 storage/backend/workspace | 未实现 | 🟡 仍散在 `app/`、`output/` |

**为什么第 1 条改成棘轮而不是清零**——三类真实事故都不是"分配函数"本身的问题：

| 症状 | 根因 | 实测后果 |
|---|---|---|
| 每轮 forward 重新 `cudaMalloc` | **大小账本与指针分开存**（`w_buf_sizes` / `alloc_sz` 与实际缓冲不同步） | GPU NLL 4.03 → **1.7 ms**（改成读 `DevBuffer::size()` 后） |
| `deep_4pi0` 构造失败 | `DevBuffer(0)` 返回空指针，而旧代码依赖 `cudaMalloc(0)` 返回非空 | 整个配置构造不出来，且当时没有任何测试覆盖它 |
| 三份手写回滚 | 多错误路径 + 手工 `cudaFree` | 漏释放风险；换成 workspace 后代码少 ~30 行 |

所以规则落在"**谁拥有**"，不是"**别用哪个函数**"。真正要优先处理的是这三类：
① 每轮/每次调用重新分配；② 多错误路径；③ 尺寸计算重复。一次性初始化、末尾单点释放的
（如 `d_momenta_i`）属低价值，**碰到再改**。

## 6. ToyMC：从 `analysis` 中独立

### 6.1 为什么 ToyMC 不需要完整 analysis

ToyMC 的物理流程是：

```text
平坦 phsp MC → 计算每个候选事件的振幅强度 → 舍选抽样 → 保留事件和统计信息
```

它真正依赖的只有：

- 只读 `DecayModel`：粒子、衰变链、JP、SL、共振组合和极化；
- 明确的 `FitState`：拟合后的耦合与 theta；
- `DeviceContext + Workspace`：批量计算和后端资源；
- 随机种子、批次大小、舍选上限和输出配置。

它不需要事件划分、NLL、Hessian、拟合分数、ROOT 拟合结果树，也不应读取或修改
`analysis` 的隐藏状态。因此 ToyMC 应与拟合入口解耦，而不是继续放在 `analysis` 内。

### 6.2 推荐模块边界

```text
DecayModel（只读）
   ↓
PhaseSpaceGenerator（只负责平坦相空间运动学与候选事件）
   ↓
IntensityEvaluator（只负责 I(x)=Σ_pol|Σ_i A_i(x)·v_i|²）
   ↓
RejectionSampler（舍选、随机数、max/truncation 和统计）
   ↓
ToyMCResult（四动量、权重、接受率、max、截断率、seed）
```

各模块职责：

| 模块 | 负责 | 不负责 |
|---|---|---|
| `PhaseSpaceGenerator` | 平坦 phsp、母粒子/末态运动学、候选四动量 | 拟合参数和振幅强度 |
| `IntensityEvaluator` | 按 DecayModel+FitState 批量计算强度 | 舍选、ROOT 输出、NLL |
| `RejectionSampler` | 随机数、保留/拒绝、max/truncation 和统计 | 振幅公式和设备内存分配 |
| `ToyMCResult` | 接受事件、权重和诊断元数据 | 拟合状态或设备指针 |

`ToyMCResult` 同样可以携带生成时的 `FitState` 摘要，便于追踪样本对应的物理参数。

### 6.3 推荐接口

```cpp
struct ToyMCRequest {
    std::size_t n_candidates = 0;
    std::size_t batch_size = 100000;
    std::uint64_t seed = 0;
    double max_intensity = 0.0;   // <=0 时先估计；必须记录估计来源和有效性
};

class ToyMCGenerator {
public:
    ToyMCGenerator(std::shared_ptr<const DecayModel> model,
                   const DeviceContext& device);

    ToyMCResult generate(const FitState& state,
                         const ToyMCRequest& request);
};
```

`IntensityEvaluator` 只接收模型、显式 `FitState` 和一批候选四动量，不接收 `analysis`。
现有 `analysis.getIntensity()` 可以迁移为该模块的薄封装，避免改变底层振幅计算语义。

### 6.4 舍选抽样的必要约束

1. **max 必须有效**：估计值必须不小于候选批次真实强度上界；无法保证时只能扩大样本
   或采用安全的上界，不能把未知 max 当作 1。
2. **拒绝概率**：`accept = (u * max_intensity <= I(x))`。
3. **全零或 NaN 强度**：必须显式报错，不能无限循环或把 NaN 事件保留下来。
4. **截断可见**：候选数、接受数、接受率、最大强度和截断率必须记录。
5. **显存分批**：phsp 候选、强度上转和舍选缓冲均按批次分配，不按总样本一次性驻留。
6. **拟合状态不可变**：生成过程中不得改变 NLL/Hessian 后续使用的 theta、振幅或 offset。
7. **可复现**：同一模型、FitState、seed、批次和后端配置应产生相同结果；多卡只改变分片，
   不改变舍选逻辑。

### 6.5 与 `analysis` 的关系

保留一个兼容包装即可：

```cpp
ToyMCResult analysis::generateMC(const ToyMCRequest& request)
{
    return ToyMCGenerator(model_, device_).generate(fit_state_, request);
}
```

这样老用户无需改接口，但 `analysis` 不再实现相空间生成、逐事件强度和舍选循环。
如果已有 `FitResult`，也允许直接：

```cpp
ToyMCGenerator(model, device).generate(fit_result.fitState(), request);
```

从拟合结果生成 ToyMC，而不构造 `analysis`。

### 6.6 ToyMC 独立测试

- 常数强度模型：接受率与理论值一致，候选分布与平坦 phsp 一致；
- 全零强度或 NaN：立即给出明确错误，不死循环；
- max 检查：所有接受事件的强度均不超过记录的 max；
- seed 可复现：同 seed 相同结果，不同 seed 可区分；
- CPU/CUDA 与单卡/多卡一致；
- 生成前后 NLL、theta、offset 和 current device 不变；
- 大样本分批不会超显存，截断和接受统计完整。

## 7. `FitResult` 与 ROOT 输出解耦

先由 `ResultBuilder` 生成普通数据对象：

```cpp
struct FitResult {
    std::vector<double> parameters;
    Matrix interference_rec;
    Matrix interference_gen;
    Matrix interference_rec_err;
    Matrix interference_gen_err;
    HistogramSet histograms;
    IntegralMeta meta;
};
```

`RootResultWriter` 只负责：

- 创建/关闭文件；
- 写矩阵、树和直方图；
- 保持既有对象名和布局；
- 报告 I/O 错误。

收益：

- `output/` 不再需要 `analysis`；
- 输出可以用固定样本独立测试；
- 修改 ROOT 格式不会影响 NLL/Hessian；
- 结果构建和文件写出可以分别优化。

## 8. 错误处理与设备纪律

基础 CUDA 调用可以直接使用，但必须遵守：

1. 分配、复制、查询和 kernel launch 检查返回码；
2. 错误信息包含操作、设备、布局项和调用位置；
3. 首个 CUDA 致命错误后，不继续用同一进程诊断后续错误；
4. `cudaMemGetInfo` 失败不能翻译成“剩余 0 MiB”；
5. 正常返回和异常路径都恢复调用者设备状态；
6. 不在析构阶段假定 CUDA 上下文一定存在。

`compute-sanitizer` 只运行最小复现，不用整套拟合日志代替首个错误。

## 9. 分阶段实施顺序

> **状态总览（2026-12）**：阶段 0/1/2/3/3b 已完成；阶段 4 重新定义为下面 4.1–4.4；
> 阶段 5（`FitResult`）与 4.4 高度重叠，建议合并做；阶段 6（ToyMC）未动。

### 阶段 0：建立基线

- 保存当前 CPU/CUDA/多卡数值回归；
- 固定公开 API、参数顺序和 ROOT 对象名；
- 记录典型模型的显存阶段账本。

验收：后续每次迁移都能比较 NLL、梯度、Hessian 和输出矩阵。

**状态：已完成。** 工具：`scripts/ab_fingerprint.py`（三档判据）、`scripts/bench_fitloop.py`
（median + load1 警告 + `--compare` 1.25× 阈值）、`doc/parity/` 下的基线指纹。

### 阶段 1：`DeviceBuffer` 与释放责任

- 从 `AmpCasDecay`、phsp matrix 等边界清晰的资源开始；
- 改为 move-only 所有权；
- 处理部分分配失败、提前释放和退出期 disarm。

验收：无 double free、跨卡释放、释放后使用；当前设备不变。

**状态：已完成**（多数由用户在 `b58281f`…`1e14511` 落地，本轮补齐 Hessian/NLL/输出）。
`include/device/DevBuffer.h` + `tests/cpu_backend/test_dev_buffer.cpp`。

### 阶段 2：`MemoryLayout` 与 `MultiGpuStorage`

- 统一 A/SL/事件 offset 和预检；
- 将多卡分配和复制集中；
- 预检与实际分配逐项对照。

验收：多链、多共振态、多卡配置不再因重复估算被误拒。

**状态：已完成**（用户提交 `652ec51`）：`include/device/MemoryLayout.h`、
`include/device/MultiGpuStorage.h`。

### 阶段 3：`FitWorkspace`

- 清理 NLL/Hessian/输出的静态工作区；
- 上转窗口按空闲显存动态限制；
- 工作区按 analysis 或调用作用域隔离。

验收：多个 analysis 交替调用不互相影响；大样本 NLL/Hessian 不再因无预算窗口失败。

**状态：已完成（2026-12）。** 证据表：

| 路径 | 改动 | 验证 |
|---|---|---|
| Hessian | `HessianWorkspace`（`include/fit/`）收纳 θ 分支、耦合分支、约束投影、phsp 归一化、二次型 matvec、合并权重；每卡累加缓冲用 `DevBuffer`。`src/fit/FullHessian.cu` 裸 `cudaMalloc/cudaFree` **归零** | 门禁 259/0/63；CPU/GPU A/B 一致；GPU bench hess ×0.92 |
| NLL | `NLLPersistentWorkspace` 从裸指针+size 变量改成 `DevBuffer`（复用判据改成 `size()`）；**从函数内静态单例改为 analysis 持有** | GPU NLL 4.03 → **1.69~2.29 ms**（原 size 变量与实际缓冲不同步 → 每轮重复 cudaMalloc） |
| 输出 | `OutputWorkspace`（每卡一份，挂在 analysis 上）；`writeResult` 的驻留/流式两个分支 + `writeInterfResult` 都走它；批窗口 = min(200MB, 空闲显存/4)，可用 `CTPWA_WR_BATCH` 覆盖，`CTPWA_PROF` 打印来源 | GPU `write_result_robustness`+`efficiency`+`ownership` 23 passed |
| 隔离 | `test_workspace_isolation.py`：A→B→A，NLL/Hessian 必须一致（3 组配对） | 3 passed |

四条判据（CPU 门禁 / bench ≤1.25× / CPU+GPU A/B / PROF 分段不退化）每步都过。

### 阶段 3b（性能）：phsp Gram 的重建（原"单遍融合"计划已作废）

> 结论先行：**原计划的"phsp 振幅被算两遍"这个前提是错的**，融合两遍遍历没有收益。
> 真正的瓶颈是 cuBLAS 在退化形状上的病态实现。下面是实测与最终做法。

**原假设（错）**：`rebuildPhspGram`（28.7 ms）与 Hessian 的 phsp 段（21 ms）各算一遍
phsp 振幅 → 融合可省 20 ms。
**实测**：两者都读**常驻**的 `d_all_amplitudes`，没有重复计算。分段计时显示：

| 段 | 耗时 |
|---|---|
| copy | 2.3 ms |
| scale | 0.05 ms |
| **gemm（cuBLAS cgemm）** | **24.5 ms** |

nA=1、K=30000 的 cgemm 要 24.5 ms，而 K=300000（10 倍数据）只要 0.035 ms——
cuBLAS 启发式选到了灾难性 kernel（`torch.mm` 同样复现：nA=1/K=30k 384 ms，
nA=8 同 K 0.66 ms）。

**做法**：nA==1 时改用自建两段式 Gram（部分和 + 固定顺序合并，双后端可跑、结果
可复现），并把权重直接乘进累加、不再拷 scratch：

| 指标 | 前 | 后 |
|---|---|---|
| `rebuildPhspGram` | 28.4 ms | **3.0 ms** |
| **Hessian（GPU bench）** | **82.6 ms** | **52.9 ms（×0.64）** |

**分块窗口**（目标的硬约束之一）：调用方给的只是上限，内部再按
`空闲显存/4 ÷ (2×nPolar×nA×16B)` 收窄（下限 2000 事件），并在 `CTPWA_PROF` 下打印
`[PROF] phspGram chunk: <n> events (caller cap|free-mem bound)`。

**未做**：nA>1 仍走 cuBLAS（布局假设不成立，实测 with_trans 的 Hessian 会差 1e-1）；
以及原 2a（"phsp 振幅 chunk 源"接口）——前提证伪后它没有性能收益，**不再实施**。

**四条判据的最终状态**：

| 判据 | 结果 |
|---|---|
| CPU 门禁 | 262 passed / 0 failed / 63 skipped |
| bench（GPU） | nll ×0.89 / grad ×1.14 / **hess ×0.64**（52.9 ms，目标 ~56） |
| CPU + GPU A/B | 均一致 |
| CTPWA_PROF 分段 | `rebuildPhspGram` 28.4 → **3.0 ms**；copy/scale 归零 |

### 阶段 4：`analysis` 薄编排化（重新定义）

初版只写了"清理静态工作区、上转窗口、按 analysis 隔离"这类描述。按实施到现在的结论，
**阶段 4 的目标不是把某个计数器清零，而是让 `analysis` 只做编排**。四条可验收的子步骤：

**4.1 成员分组（可测：成员数 42 → 39，进行中）**

现在 `analysis` 有 42 个成员（22 标量 + 15 `std::vector` + 2 `DevBuffer` + 2 `unique_ptr`
+ 1 tensor），236 个方法声明。按 §5.1 分成：

```cpp
struct EventLayout   { events_, events_offsets_, amp_offsets_, n_gpus_ };
struct AmplitudeStore{ d_all_amplitudes_, nSLvectors_, n_amplitudes_, n_polar_, d_phsp_matrix_ };
struct FitState      { theta_cur_, fit_mode_, initialized_, ... };
```

验收：构造/释放顺序不变（`test_ownership` + `test_workspace_isolation` 全过），
A/B 与 bench 均不变。

**进度**：

| 结构体 | 收纳的成员 | 成员数 |
|---|---|---|
| `EventLayout` | `events_` / `events_offsets_` / `amp_offsets_` / `n_gpus_` | 42 → 39 |
| `AmplitudeStore` | `d_all_amplitudes_` / `d_phsp_matrix_` / `d_phsp_matrix_double_` / `nSLvectors_` / `n_amplitudes_` / `n_polar_` / `n_polar_total_` / `polarization_map_` / `float_amps_` / `phsp_freed_` | 39 → **30** |
| `FitState` | `theta_cur_` / `fit_mode_` / `frozen_fit_mode_` / `initialized_` / `prec_mode_` | 30 → **26** |

顺带把 writeResult/Initialize 里手写的 `saved_ev/saved_amp` 换成 `EventLayout::save()/restore()`。

**4.1 到此收尾**：42 → 26 个成员，三个结构体（`EventLayout` / `AmplitudeStore` / `FitState`）
都落地。剩下 26 个是异质的（权重指针、配置、粒子表、workspace 句柄…），继续分组的收益递减，
**不再往下切**。真正的架构收益在 4.4（`FitResult` 改变模块接口，满足 §7.3 硬判据）。

**改名踩坑（两次）**：① 必须长名优先（`d_phsp_matrix_double_` 先于 `d_phsp_matrix_`，
`events_offsets_` 先于 `events_`），否则前缀被拆；② 声明行会被正则误伤成
`ctpwa::DevBuffer<...> amplitudes_.d_phsp_matrix;` 这种半改状态——**先改声明、再改引用**，
或改完后 grep `^\s*\w.*\.\w+;` 找残留。

**4.2 裸分配棘轮（可测：脚本退出码）— ✅ 已完成**

`scripts/check_alloc_calls.sh`：统计 `src/`+`include/` 里的 `cudaMalloc/cudaFree`
（跳过注释；允许清单 = `DevBuffer.h`、`Backend.h`、`BackendHelpers.h`、`Backend.cpp`、
`DeviceManager.cu`、`cpu_shims/`），预算写在 `scripts/alloc_call_budget.txt`，**只许降**。

当前基线：**172 处裸分配**（只统计 `cudaMalloc`；`cudaFree` 不进预算——多写一个 free
永远是改进，不该被"只许降"惩罚。2026-12 集群的泄漏修复新增 2 个 free 曾把旧口径从
350 顶到 352，因此改了统计口径，基线随之重定为 172）。已接进 CI 的 `gate-cpu` 与
`scripts/verify_all.sh`，新代码再加裸分配就红。

**4.3 多卡循环下沉（§5.3 第 7 条）— 进行中**

把 `app/` 里的 per-GPU 循环收进下层模块。**只做不改变语义的搬移**，且——

> ⚠ **仅单卡验证**：本机只有 1 张 RTX 5060，多卡语义（每卡缓冲、P2P 归并、
> 循环结束后的 current device）无法在这里验证，与 P0-B 是同一个限制。
> 已搬的部分靠"逐位不变的 A/B + 单卡门禁"保证没动语义，但**多卡正确性未经证实**。

已完成的第一步：`include/fit/EventCounts.h` + `src/fit/EventCounts.cu`

| 函数 | 原来在哪 |
|---|---|
| `countEvents(events) -> {phsp, data, bkg, n_gpus}` | `AnalysisWrite.cu` 里一段 per-GPU 累加 |
| `totalPhspWeight(events, phsp_weights)`（跨卡 Σw） | `Initialize.cu` 里一段 per-GPU reduce（含 `ensure_device` 切换） |
| `totalWeightSum(events, weights, slot)` | `Initialize.cu` 里 data/bkg 权重的两段 per-GPU reduce |
| `absentWeights(n_gpus)` | 三处"逐卡 push nullptr"的循环 |
| `residentEventsPerGpu(events, phsp_streamed)` | `Initialize.cu` 里算每卡常驻事件数的循环（显存预检用） |

纯 host（`totalWeightSum`/`totalPhspWeight` 只在有 per-GPU 权重时切设备做 thrust reduce），
有 `tests/cpu_backend/test_event_counts.cpp` 覆盖单卡/多卡求和、缺字段、空布局、
权重的 slot 区分、以及流式/全驻留两种常驻事件数。

`Initialize.cu` 里 `for (gpu ...)` 从 **7 → 2**。剩下的两处都是真正的设备计算
（流式 phsp Gram 分块构建、驻留 phsp Gram 构建），不是"循环味道"的问题，
要搬得先有 `PhspGramBuilder` 之类的模块，属于后续独立一步。

**4.4 `writeResult` 拆成编排 + 写入器（= 阶段 5 的前半）— ✅ 已完成**

实施结果（`ResultWriter.cu` 1829 → 1078 行，且已搬到 `src/app/AnalysisWrite.cu`）：

| 迁入 `output/RootResultWriter` 的部分 | 输入 |
|---|---|
| ROOT 文件生命周期 + `legends` 树 | `std::vector<std::string>` |
| `saved_weight` 树（权重 + 动量） | `FitResult` + `SavedWeightInputs` |
| `saved_weight` 树（权重 + 干涉对 + 动量） | `FitResult` + 干涉对 |
| 干涉矩阵 `interference_rec/gen` | host 数组 + 缩放因子 |
| `integrals` 树 | `IntegralsSummary` |
| obs 1D/2D 直方图 hdata/hbkg/hfit + 分波形状 | `FitResult::FitPlot`（bin 数组） |
| 参数误差矩阵 | host 数组（行主序） |
| 观测目录 + xlabel/ylabel | 目录名 + display |

门禁：`scripts/check_output_purity.sh`（已接 CI 与 `verify_all.sh`）——output/ 的代码行
里出现 `analysis` 就红。`mass/angle/dalitz` 三套遗留直方图已按用户确认删除（被 1D/2D obs 覆盖）。

### 设备泄漏监测（2026-12，集群泄漏事故后补）

**问题**：`BlockTemp::d_res_off/d_res_cnt` 每个事件窗口 × 每个 block × 每张 GPU
分配一次却从不释放。一次只漏 8 字节——`cudaMemGetInfo` 的噪声是 MB 级，完全看不出；
但真实分析一次 Hessian 有成千上万个窗口/block，几次调用后就是持续的碎片与 OOM。
这类 bug **小统计量测试必然漏网**。

**方案**：按"存活分配**个数**"判定，而不是按字节。

| 组件 | 作用 |
|---|---|
| `include/device/AllocWrap.h` | 编译期把 `cudaMalloc/cudaFree` 改名为记账版本，用 `-include` / `--pre-include` **强制**加在每个 TU 最前面 |
| `src/device/AllocLedger.cu` | 记账实现：`live_count / alloc_bytes / total_allocs / total_frees`，开销是一次原子读+分支 |
| `src/device/Backend.cpp` | CPU 后端的 `ctpwa::alloc/dealloc` 是唯一入口，在这里也记一笔 —— **于是没有 GPU 的 CI 同样能跑这条用例**（漏释放是纯逻辑错误，与后端无关） |
| `ctpwa.analysis._alloc_ledger(enable=None)` | Python 侧开关与查询（`None` = 只查询，不改开关） |
| `tests/test_device_leak.py` | 5 条用例：`getNLL` / `getHessian` / `getIntensity` / `generateMC` / `writeResult`，热身 2 次后重复 5 次，要求存活分配**不增长**。**CPU 构建下也跑**（门禁 269 → 274 passed） |

**发布前必须全绿**：`bash scripts/run_tests_parallel.sh`（CI 的 `gate-cpu` 跑同一套）。
泄漏用例不再依赖 GPU，所以"发布前 pytest 通过"就等价于"没有新增漏释放"。

**为什么不用现成工具**：
- `compute-sanitizer --leak-check full` 在本机**不可用**——RTX 5060（sm_120）不在支持列表，
  实测报 `Device not supported`（集群的 V100/A100 上可以用，可作为补充）；
- 链接期 `-Wl,--wrap=cudaMalloc` 对 **nvcc 编出来的 TU 无效**（实测：`getIntensity`
  每卡都有 `cudaMalloc`，台账却一条都没记到），所以改用编译期改名；
- 不能用 `-DcudaMalloc=...`：nvcc 会在源文件前自动包含 `cuda_runtime.h`，那时宏已生效，
  `cuda_device_runtime_api.h` 里的 device 版 `cudaMalloc` 也被改名 → 与记账实现撞车。

**有效性验证（关键）**：把集群修好的那两行 `cudaFree` 重新注释掉，重建后
`test_device_leak.py` **确实变红**，而且是在**无 GPU 的 CPU 构建**上红的：

```
getHessian:   重复 5 次后存活分配 +20（38 → 58）
writeResult:  重复 3 次后存活分配 +12（64 → 76）
```

恢复代码后重新变绿。这条链路（改坏 → pytest 红 → 修好 → pytest 绿）就是发布前的守门人。

### 阶段 5 / 6 最终验收（2026-12）

| 项 | 结果 |
|---|---|
| CPU 门禁 | **269 passed / 0 failed / 63 skipped** |
| GPU 全套（`scripts/run_tests_gpu.sh`，6 批） | **263 passed / 9 skipped / 1 xfail** |
| CPU A/B vs v0.3.27 | **全部一致**（`doc/parity/fingerprint-refactor-stage56-cpu.json`） |
| GPU A/B vs GPU 基线 | **全部一致**（`…-stage56-gpu.json`） |
| bench（GPU，flatte） | grad ×1.00 / **hess ×0.62（50.8 ms）** |
| bench（CPU，simple） | hess ×1.08（阈值 1.25× 内） |
| host 单测 | **7 个可执行文件**全过（新增 `test_result_writer` / `test_rejection_sampler` / `test_event_counts`） |

**仍然只有单卡验证**：本机 1 张 RTX 5060。P2P 归并、每卡缓冲、多卡 offsets 这些路径
在单卡上跑不到，需到集群验证。

### 阶段 4 小结（2026-12）

| 子步骤 | 状态 | 证据 |
|---|---|---|
| 4.1 成员分组 | ✅ 42 → **26** | `EventLayout` / `AmplitudeStore` / `FitState`；每步门禁 + A/B 逐位一致 |
| 4.2 裸分配棘轮 | ✅ 预算 **172**（仅分配），只许降 | `scripts/check_alloc_calls.sh`，已接 CI 与 `verify_all.sh` |
| 4.3 多卡循环下沉 | ✅ `Initialize.cu` **7 → 0**（⚠ 仅单卡验证） | `fit/EventCounts`（5 个纯 host 函数）+ `fit/PhspGramBuild`（流式/驻留两种 B̄ 构建） |
| 4.4 writeResult 拆分 | ✅ | `ResultWriter` 1829 → 1078 行；ROOT 写入全在 `output/RootResultWriter`；`scripts/check_output_purity.sh` 绿 |

**4.3 的最后一块**：`fit/PhspGramBuild`（`buildPhspGramResident` / `buildPhspGramStreaming`）
——每卡 cublas 句柄、逐批上转+GEMM、跨卡 P2P 归并，逻辑逐行照搬。流式版本还会临时改写
`EventLayout` 的 offsets 来驱动 `calculateAmplitudes`（函数内保存/恢复）。

**阶段 4 的最终验收（2026-12）**：

| 项 | 结果 |
|---|---|
| CPU 门禁 | **265 passed / 0 failed / 63 skipped** |
| GPU 全套（`scripts/run_tests_gpu.sh`，6 批） | **263 passed / 9 skipped / 1 xfail** |
| CPU A/B vs v0.3.27 | **全部一致**（`doc/parity/fingerprint-refactor-stage4-cpu.json`） |
| GPU A/B vs GPU 基线 | **全部一致**（`…-stage4-gpu.json`） |
| bench（GPU） | nll —／grad ×0.80／**hess ×0.61（50.6 ms）** |
| bench（CPU） | grad ×1.04／hess ×1.14（阈值 1.25× 内；本机 load1 高时会抖） |
| host 单测 | 5 个可执行文件全过 |
| `cudaSetDevice` 棘轮 `--strict` | 通过（违规 0） |
| 裸分配棘轮 | 172/172 通过（仅分配口径） |
| `output/` 纯度 | 通过（无 `analysis`） |

**唯一实质遗留：多卡语义未验证。** 本机只有 1 张 RTX 5060，P2P 归并分支
（`gpu != primary`）与每卡缓冲的交互在单卡上根本跑不到；代码里已逐处标注 ⚠，
`doc/fitloop-performance.md` 与本节都记了这一限制。

### 阶段 5：`FitResult` 与 `RootResultWriter`

- 抽出结果数据对象；
- ROOT 输出不再依赖 analysis；
- 保持 ROOT 对象名和内容兼容。

验收：`output/` 无 `analysis` 依赖；固定结果可独立写出并读回比较。

**状态：已完成。**
- `output/` 无 `analysis`：由 `scripts/check_output_purity.sh` 守住（接 CI），当前绿。
- 独立写出/读回：`tests/cpu_backend/test_result_writer.cpp` —— **不构造 analysis、不碰 GPU**，
  手工构造 `FitResult` 后用 `RootResultWriter` 写出，再逐项读回校验：legends /
  saved_weight / interference_rec（TMatrixD，含对称性）/ integrals（分支值）/ 
  `<obs>/hdata|hbkg|hfit` / 分波形状 `h_<波名>`，共 18 项断言。
- ROOT 对象名与内容兼容：`test_write_result_robustness` / `test_identical` /
  `test_plot_obs` 仍在跑同一批 key（`interference_rec`、`integrals`、`hfit`…）。

### 阶段 6：ToyMC 独立化

- 将 `getIntensity` 抽成 `IntensityEvaluator(DecayModel + FitState)`；
- `PhaseSpaceGenerator` 只负责平坦候选事件；
- 用独立 `RejectionSampler` 实现舍选和统计；
- `analysis::generateMC` 仅保留兼容包装。

验收：不构造 analysis 也能由模型和拟合参数生成 ToyMC；生成前后拟合状态不变。

## 10. 测试与验收矩阵

### 所有权与设备

- 单块 buffer 释放、移动、重复 release；
- 多卡部分分配失败后的回收；
- 提前释放后不再使用；
- 正常/异常返回时 current device 不变；
- 多 analysis 交替调用无资源串用。

### 数值与多卡

- CPU vs CUDA；
- 1 卡 vs N 卡 NLL、梯度和派生量；
- auto/hybrid/double 三档；
- 多共振态共享 SL 表；
- `n_batch < n_gpus`、空分片和非均匀权重；
- 大振幅数 Hessian 和 off-shell BWR。

### 显存与诊断

- 预检与分配记录逐项一致；
- 构造、拟合、Hessian、输出分别记录峰值；
- OOM 时报告实际分配项和剩余显存；
- 最小 sanitizer 用例可复现首个设备错误。

### 行为与输出

- 公开 Python API 无签名变化；
- 参数顺序、振幅名、ROOT 对象名不变；
- 输出前后 NLL、theta、offset 和 current device 不变；
- 相同 seed 下重构前后 NLL/Hessian 在既定容差内一致。

## 11. 开发检查单

### 新增长驻设备资源

- [ ] 是否由 DeviceBuffer/MultiGpuStorage 持有？
- [ ] 是否记录设备、字节数、owner 和布局项？
- [ ] 是否明确释放时机和部分失败回收？
- [ ] 是否加入 MemoryLayout？

### 新增临时工作区

- [ ] 是否有明确作用域？
- [ ] 是否限制窗口大小？
- [ ] 是否避免跨 analysis 的未命名静态缓存？
- [ ] 是否纳入对应阶段峰值？

### 修改 analysis 公开方法

- [ ] 是否只做参数检查和委派？
- [ ] 是否引入新的隐藏状态或设备循环？
- [ ] 是否改变输出顺序或 theta/offset 的隐式副作用？
- [ ] 是否有独立回归测试？

### 修改输出

- [ ] 是否只改变 FitResult 或 RootResultWriter？
- [ ] 是否保持 NLL/Hessian 和设备状态不变？
- [ ] 是否保持 ROOT 对象名和归一化口径？

## 12. 反模式

- 为 `cudaMalloc/cudaMemcpy` 再包一层无意义的 manager；
- 用另一个 `AnalysisManager` 取代当前 god class；
- 所有临时 buffer 继续放在进程级 static；
- 为了通过测试只放宽数值容差；
- 先拆物理公式，再补资源所有权；
- 把“目录建好了”当成“生命周期和模块契约完成了”。

## 13. 完成定义

这两条主线完成时，应满足：

1. 每块设备内存都有明确 owner 和释放路径；
2. 显存预检与真实分配使用同一布局；
3. `analysis` 公开方法只负责编排，没有裸设备和 ROOT 细节；
4. 输出顺序和多个 analysis 的交替调用不改变数值结果；
5. CPU/CUDA/多卡回归通过，首个 CUDA 错误可直接定位。

最终目标不是文件数量或类数量，而是：

> **设备状态可证明、显存峰值可复核、资源释放可预测、修改一个功能不再连锁破坏其他模块。**

---

## 11. 经验教训 → 设计规则

这一节记录本轮实施中**被实测推翻的判断**和**由此产生的规则**，避免后人重犯。

### 11.1 性能类

| 教训 | 证据 | 规则 |
|---|---|---|
| "大小变量与指针分离"是 bug 温床 | `w_buf_sizes`/`alloc_sz` 与实际缓冲不同步 → 每轮 forward 重新 `cudaMalloc` → GPU NLL 4.03 → 1.7 ms | 复用判据一律读 `DevBuffer::size()` |
| 基础库在小形状上可能病态 | cuBLAS `cgemm` nA=1/K=30000 = 24.5 ms，而同数据量 K=300000 只要 0.035 ms | 关键路径上对小形状要单独量；必要时上自建内核 |
| 分段计时必须先确认标签 | `CTPWA_PROF` 的 `H.reAmp` 实际测的是 `rebuildPhspGram`，误导了一整轮 | 加计时时必须同时校准名字与区间，并让"准备类"开销单独可见 |
| 单机 CPU bench 会被负载污染 | 同一构建连跑 5 次 hess 16.8–18.9 ms；与 pytest 并行时 1.25→1.74 ms | bench 记录 `load1`，差值 >2 时拒绝比较；GPU 数字为准 |
| 优化前先证伪前提 | 2b 假设"算了两遍"，实测根本没有 | 任何"省掉重复"的优化，先用分段计时证明那部分是重复的 |

### 11.2 正确性类

| 教训 | 证据 | 规则 |
|---|---|---|
| 分配器的边界语义会被依赖 | `cudaMalloc(0)` 返回非空，`DevBuffer(0)` 返回空 → `deep_4pi0` 构造失败，且无测试覆盖 | 所有权类型必须保持底层原语的边界语义，并为它写回归 |
| 加裸参数要改 backward | autograd `Function::forward` 多一个参数后，"expected 16, got 15" → 19 个数值用例红 | 改 autograd 签名时同步改 `backward` 的返回个数 |
| 变量遮蔽编译器不报 | `double* d_g_v = ws.gradVec(...)` 遮蔽外层同名变量 → `hess_mult` 的 FD 判据挂 | 换缓冲所有权时用**赋值**不用声明；靠 FT 测试兜底 |
| 测试自己也会错 | `test_reparam` 桩没跟上 `example/fit.py` 的新 import；`test_dev_buffer` 用了已删除的字段 | 重构删字段时必须全仓 grep 测试引用 |

### 11.3 判据类（A/B 比较器演进）

三代判据，每次都是被具体数据打回来才改的：

| 版本 | 判据 | 被什么击穿 |
|---|---|---|
| v1 | 整条向量 `max\|Δ\|/‖v‖∞` | `interp` 有个 ≈0 的梯度分量，绝对差 9e-13 算成 7.9e-8 |
| v2 | 逐元素 `atol + rtol·max(\|a\|,\|b\|)`，atol=1e-12 | `grad[0]`（固定参考振幅方向，解析为 0）逐次抖动 ~1e-12 |
| **v3** | `max(1e-8·‖v‖∞, 1e-10) + 1e-7·max(\|a\|,\|b\|)` | —— |

**规则**：A/B 报不一致时，先判断"这个量物理上应该是多少"，再决定是代码问题还是判据问题。
`interp` 的 Hessian 整个矩阵是 1e-12 量级的噪声——对它用相对判据没有意义。
