# v0.3.29 — Forward AD for Built-in Line Shapes

## 1. 本版升级

- **Flatte / GS 的 F/dF 改为 forward-mode AD**，默认启用；`CTPWA_AD=0` 可回退到原字节码路径。
- Flatte 支持 1–4 个耦合道（`P = 1 + n_channels ≤ 5`）；GS 支持 `P = 2`；两者均要求 `L ≤ 3`。
- Custom 的 F/dF/NLL 参数上限由 16 提升到 **32**；Hessian 仍为 16。
- 修复 P>16 时跨共振 q0/Bf 扰动与梯度 kernel 中残留的 16 元素数组越界。
- 新增 `tests/test_forward_ad.py`；CPU / GPU 全量门禁均通过。
- 本版的 AD 优化**仅覆盖 Flatte/GS**；Custom 不启用 AD，仍走符号微分 + 字节码/JIT，
  性能不变（Custom 的改动只有参数上限 16→32 和越界修复）。

## 2. 背景：从 AD 到符号微分，再到混合路径

CTPWA 早期使用 AD 计算模型导数。引入 Custom DSL 后，模型必须支持用户在配置文件中
任意编写表达式，无法为每个公式预先实现 C++ 导数；因此求值链路改为：

```
表达式 → AST → 符号微分 → 字节码 aux[] → 逐事例解释器（CUDA 上另有 NVRTC JIT）
```

这一选择保证了通用性：任何合法 DSL 表达式都能在运行期编译并求值。代价是内置模型
（Flatte、GS）也被纳入同一路径：符号导数被展开成多段字节码，每个事例、每个 SL 由
`evalCustomSeg` 逐指令执行。GS 的 `sqrt/log/pow/q0` 使其符号展开后的段数和解释开销
进一步增加，成为 F/dF 的主要成本。

v0.3.29 不撤销 Custom 的符号微分路径，而是按模型类型选择求值方式：

| 模型 | 求值路径 | 原因 |
|---|---|---|
| Flatte、GS | forward AD（`Dual<P>`） | 公式固定，可在 C++ 中写一次并由编译器生成直线代码 |
| Custom | AST → 符号微分 → 字节码/JIT | 用户公式在运行期才确定，必须保留通用编译路径 |
| BWR | 原生 `bwrSpecEval` | 已有闭式特化，无需 AD |
| 其他 / 嵌套自由子质量 / P 或 L 越界 | 原字节码路径 | 保守回退，保证数值不变 |

因此，本版提升的是**内置模型的求值性能**，不是替换用户公式机制。AD 与符号微分在
架构中是并存的，选择粒度是单个共振态（`DeviceResonance::ad_flag`）。

## 3. 实现

### 3.1 Dual 数

`include/model/ForwardAD.cuh` 定义：

```cpp
template <int P> struct Dual {
    double2 v;       // 复数值
    double2 g[P];    // 对 P 个自由参数的切向量
};
```

`+ - * / sqrt log pow3` 等原语按链式法则同时计算值和切向量。对 Flatte，
`P = 1 + n_channels`（m0 与各道耦合）；对 GS，`P = 2`（m0、Γ0）。一次求值同时得到
`F` 与全部 `∂F/∂p_i`，供振幅组装和梯度表使用。

### 3.2 模型接入

- Flatte：`A`、`B`、`ρ_i`、顶点 Bf 与 `q0(m0)` 链均在 `Dual` 下计算；
- GS：`q0`、`hm`、`d`、`h0`、`dh0`、`Γ`、`f`、`Num/Den` 及 Bf 在同一 `Dual` 表达式内完成；
- `DeviceResonance::ad_flag` 在 host 端按共振态设置，随后随 `DeviceResonance` 拷贝到每个 GPU；
- 主 kernel 在 target/match 两条路径上按 `ad_flag` 分派，未命中条件的共振态继续调用
  `evalCustomAll`。

### 3.3 为什么 forward AD 快

字节码路径的成本主要不在算术，而在**逐事例的解释开销**：

1. `aux[]` 的取指、译码与 `COP_*` 分支；
2. 复数栈的 push/pop 与 CSE 槽 load/store；
3. 符号导数展开带来的表达式膨胀，GS 尤其明显；
4. 每个事例重复上述过程，无法被编译器整体优化。

forward AD 将同一公式写成直线代码：

- 每个原语只做一次值运算和 P 次切向量运算，没有解释器分派；
- `q0`、`log`、`Den` 等公共中间量只计算一次；
- 编译器可对内联后的代码做常量传播、公共子表达式消除和指令调度；
- `Dual<P>` 的状态位于每线程寄存器/local，不引入额外全局内存或跨事例同步。

因此加速来自**消除解释与符号展开开销**，而不是减少物理公式本身的算术量。

### 3.4 为什么没有牺牲用户公式能力

Custom 路径完全保留：

- DSL 解析、AST、符号微分、`aux[]` 字节码、CUDA NVRTC JIT 均未改动；
- `ad_flag` 仅对 Flatte/GS 置位，Custom 仍走原路径；
- 非 Flatte/GS、`P` 越界、`L > 3`、嵌套自由子质量的节点自动回退，数值与旧版一致。

`Dual<P>` 本身是表达式层机制，不依赖具体模型；本版先在 Flatte/GS 上落地，Custom 的
AST 仍由符号微分处理。二者共享同一套物理定义与数值校验；AD 公式与 AST 路径分别实现
同一物理模型。用户仍然只需在 config 中写表达式，AD 的引入不会改变 Custom 的写法，
也不要求用户接触 C++ 或 `Dual`。因此不存在“为了速度放弃自定义公式”的取舍。

需要明确的是：**Custom 不会从本版 forward AD 获得加速**。它的 F/dF 成本仍由符号导数
展开与字节码/JIT 决定；本版对 Custom 只做了参数上限提升和越界修复。

### 3.5 Hessian 的边界

本版只将 **F/dF** 切换到 forward AD。Hessian 的 θθ 块仍使用符号 `aux2` 生成的 d²F：

- 二阶 forward AD（Taylor 模式）需要 `1 + P + P(P+1)/2` 个分量，寄存器和计算量显著高于一阶；
- Hessian 不是每次 NLL 求值的热路径，当前瓶颈在 `vv`/`phsp` 而非 θθ；
- 保持符号 d²F 可确保 Hessian 数值与旧版逐项一致。

## 4. 性能

测试条件：120k 事例、单个自由共振态、1 个 SL、RTX 5060、double。

| 模型 | 旧路径 NLL+grad | 默认（AD） | 加速 |
|---|---:|---:|---:|
| Flatte 2ch | 7.22 ms | 2.71 ms | 2.7× |
| Flatte 4ch（P=5） | 23.14 ms | 3.18 ms | 7.3× |
| GS | 151.81 ms | 3.40 ms | 44.7× |

`reComputeAmps` 单项：

| 模型 | 旧路径 | AD | 加速 |
|---|---:|---:|---:|
| Flatte | 4.9–5.6 ms | 1.19 ms | 4.1× |
| GS | 140.9–142.1 ms | 1.84–1.91 ms | 75× |

GS 的收益最大，因为其旧路径同时承担了最长的符号展开和最重的解释执行；Flatte 的
F/dF 本身较短，收益主要来自去掉逐事例解释。

## 5. 正确性与测试

默认 AD 与 `CTPWA_AD=0` 的 A/B（120k）：

| 模型 | NLL 相对差 | 梯度 maxabs |
|---|---:|---:|
| Flatte 2ch | 0–1.4e-16 | 8.7e-11 |
| Flatte 4ch | 7.4e-16 | 5.8e-11 |
| GS | 3.1e-16 | 7.3e-11 |

CPU 后端：Flatte 1.8e-16 / 2.7e-12；GS 0 / 1.9e-11。

新增 `tests/test_forward_ad.py`：

- Flatte / GS / 4 通道 Flatte / nested_free：默认 AD vs `CTPWA_AD=0`（子进程隔离，
  因 `CTPWA_AD` 在 `addBlock` 中为 static）；
- Custom P=32 数值有限；P=33 拒绝；P=32 梯度有限差分校验；P=17 Hessian 显式报错。

全量门禁（`scripts/run_tests.sh --no-build`）：

- GPU：282 passed, 63 skipped, 1 xfailed；
- CPU：282 passed, 63 skipped, 1 xfailed。

## 6. 兼容性与限制

- Flatte：`P = 1 + n_channels`，生产分派支持 `P ≤ 5`；
- GS：`P = 2`；
- 两者均要求 `L ≤ 3`；
- 嵌套自由子质量：按节点回退，`nested_free` 与旧路径逐值一致；
- Custom：F/dF/NLL 上限 32，Hessian 上限 16；本版未接 AD，仍走符号微分 + 字节码/JIT；
- BWR、Interp、ONE 等模型路径不变；
- Hessian 的 d²F 仍为符号路径；
- `AmpGen.cu` 与 `AmpKernel.cuh` 仍各有一份 kernel 定义，属于后续维护项，不影响本版行为。

## 7. 多 GPU

forward AD 仅替换每个共振态的模型 F/dF 求值，不改变多 GPU 的数据划分：

- `ad_flag` 在 host 端按共振态设置，随后按 GPU 拷贝到每个 `DeviceResonance`；
- 每个 GPU 使用本 device 的 `d_res` / `d_all_channels`，没有跨 GPU 的 AD 状态；
- `CTPWA_AD` 为进程级开关，所有 GPU 一致；
- 事件划分、dF 表布局、梯度/Hessian 归约均未修改；
- 梯度 kernel 的 `shm/acc` 为 per-block 数组，不涉及跨 GPU 通信。

本机仅配备单卡，未进行多卡运行时验证；代码路径按 device 独立，未发现与 GPU 数量相关的
分支。

## 8. 升级说明

- 无需修改配置或 API；Flatte/GS 默认使用 forward AD。
- 需要与旧路径对比或排查时设置 `CTPWA_AD=0`。
- `ctpwa.__version__` 为 `0.3.29`。
