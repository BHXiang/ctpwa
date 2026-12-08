# v0.3.29 — Forward AD for Flatte / GS

本版把 **forward-mode automatic differentiation（前向自动微分）** 接到 Flatte 和
GS 的模型求值上，默认开启；Custom、BWR、Interp、嵌套自由子质量节点保持原有路径。

## 一句话

以前每个事例要在字节码解释器里逐条执行符号求导展开出来的 F/∂F/∂²F 指令；现在用
`Dual<P>`（值 + P 个切向量）把公式**只写一遍**，导数是每条 `+ - * / sqrt log`
的链式法则顺带算出来的，编译成直线代码直接跑。GS 尤其明显：**151.8 ms → 3.4 ms**
（120k 事例，NLL+梯度）。

## 为什么比字节码快

### 旧路径：符号微分 + 字节码解释器

`buildModelAST` 把模型写成 AST，`deriv` 对每个参数求一阶/二阶导，`compileNode`
把值、∂F/∂p_i、∂²F/∂p_i∂p_j 各编成一段字节码 `aux[]`。每个事例、每个 SL 调
`evalCustomSeg`：

- 取指/译码（`COP_*` 一长串 switch）、栈 push/pop、CSE 槽 load/store；
- GS 的 AST 本身有嵌套的 `sqrt/log/pow/q0`，符号导数会展开成很长的表达式，
  二阶段段数随 P² 增长（P=2 也有 6 段）；
- 解释器是逐指令的，编译器很难把它优化成一条直线数学；
- 结果：120k 事例 GS 的 `reAmp` 约 142 ms。

### 新路径：Dual 数 + 链式法则

`ForwardAD.cuh` 里：

```cpp
template<int P> struct Dual { double2 v; double2 g[P]; };
// add/sub/mul/div/sqrt/log 的链式法则
```

Flatte/GS 的公式各写一遍，`Dual` 自动传播一阶导。对编译器来说它就是一段
`sqrt/log/div/mul` 的直线代码：

- 没有字节码取指/栈操作；
- 中间量共享（同一个 `q0`、`log`、`Den` 只算一次）；
- 没有“符号导数表达式爆炸”，GS 的复杂公式只算一次；
- `Dual<P>` 状态在每线程寄存器/local，不额外占全局内存，也不改多 GPU 的数据划分。

代价是每个节点存 `1+P` 个复数；P 大时寄存器压力上升，但 Flatte P=5（4 通道）
仍然很轻。

## 实测（120k 事例，单自由共振态，1 SL）

| 模型 | 旧路径 NLL+grad | 默认（AD） | 加速 |
|---|---:|---:|---:|
| Flatte 2ch | 7.22 ms | **2.71 ms** | 2.7× |
| Flatte 4ch（P=5） | 23.14 ms | **3.18 ms** | 7.3× |
| GS | 151.81 ms | **3.40 ms** | **44.7×** |

`reAmp` 单项：Flatte 4.9–5.6 → 1.19 ms（4.1×）；GS 140.9–142.1 → 1.84–1.91 ms（75×）。

数值对拍（默认 AD vs `CTPWA_AD=0` 字节码）：

- Flatte：NLL 相对 0–1.4e-16，梯度 maxabs 8.7e-11；
- Flatte 4ch：NLL 7.4e-16，梯度 5.8e-11；
- GS：NLL 3.1e-16，梯度 7.3e-11；
- CPU 后端：Flatte 1.8e-16 / 2.7e-12，GS 0 / 1.9e-11。

## 范围与回退

- **Flatte**：`P = 1 + n_channels`，生产分派支持 P≤5（1–4 个道）；L≤3；
- **GS**：P=2（m0, Γ0）；L≤3；
- **自动回退**：非 Flatte/GS、P 越界、L>3、当前节点的子粒子是本块内自由共振态
  （嵌套自由质量）→ 走原字节码，数值不变；
- **BWR** 继续用原生 `bwrSpecEval`，不经过 AD；
- **Hessian** 仍用符号 `aux2` 的 d²F（这一版只换了 F/dF）；Hessian 数值不变；
- **Custom** 没有接 AD；Custom 的 F/dF/NLL 参数上限从 16 放宽到 **32**
  （P=33 明确拒绝），Hessian 仍限 16（d²F 是 16×16）。这属于本版的附带改动。

## 多 GPU

AD 只替换每个共振态的模型 F/dF 求值：

- `DeviceResonance::ad_flag` 在 host 端按共振态设置，随后按 GPU 拷贝到每个 device；
- 每个 GPU 用自己 `B.d_res`/`B.d_all_channels` 求值，没有跨 GPU 的 AD 状态；
- `CTPWA_AD` 是进程级开关，所有 GPU 一致；
- 事件划分、dF 表布局、梯度/Hessian 归约都没变。

本机只有一张 GPU，未做多卡运行时实测；代码路径按 device 独立，未发现 GPU 数相关分支。

## 测试

- 新增 `tests/test_forward_ad.py`：
  - Flatte/GS/4ch/nested：默认 AD vs `CTPWA_AD=0`（子进程，NLL/梯度）；
  - Custom P=32 有限、P=33 拒绝、P=32 梯度 FD、P=17 Hessian 显式报错。
- 全量门禁（`scripts/run_tests.sh --no-build`）：
  - GPU：**282 passed, 63 skipped, 1 xfailed in 3:45**
  - CPU：**282 passed, 63 skipped, 1 xfailed in 3:44**

## 升级提示

- 默认就是 AD；不需要改配置。
- 想复现旧路径或做 A/B：`CTPWA_AD=0`。
- 想看当前走哪条：Flatte/GS 在 `CTPWA_AD=0` 下与 AD 数值一致；性能差异即路径差异。
- 没有 API 变更；`ctpwa.__version__` = `0.3.29`。

## 已知边界

- 嵌套自由子质量的 q0/Bf 链还没进 AD，按节点回退（`nested_free` 精确一致）；
- Custom 的通用 AST→AD 还没做；
- Hessian 的 θθ 仍走符号 d²F，未用 AD 二阶；
- `AmpGen.cu` 与 `AmpKernel.cuh` 仍各有一份 kernel 定义（维护项，非本版行为）。
