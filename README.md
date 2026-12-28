# CTPWA

[English](README.en.md) | **简体中文**

**CTPWA（CUDA-Torch Partial Wave Analysis）是一个面向高能物理的协变张量分波分析工具包。**

它通过 YAML 配置定义粒子、衰变链和共振态，根据实验数据与相空间样本构建振幅，
计算负对数似然（NLL）、梯度和 Hessian，并输出拟合投影、分波权重、干涉矩阵及
Monte Carlo 样本。核心计算由 C++/CUDA 实现，通过 PyTorch 提供 Python 接口。

同一个 wheel 同时包含 CUDA 和 CPU 后端：有可用 GPU 时使用 GPU，否则自动回退到
CPU 并打印原因，便于在本地、集群和 CI 环境中使用同一套分析配置。

## 主要功能

- **协变张量振幅**：两体衰变、级联衰变链、自旋-轨道耦合、势垒因子及全同粒子处理。
- **共振态模型**：支持 BWR、BW、Flatté、Gounaris–Sakurai、ONE、Interp 和 Custom。
- **拟合计算**：NLL、PyTorch autograd 梯度、Hessian、fit fraction 和效率修正。
- **CUDA 与多 GPU**：振幅、似然及结果投影的核心计算可在 GPU 上并行执行。
- **CPU 后端**：使用 OpenMP，不依赖 CUDA GPU，适合调试、小样本和无卡环境。
- **结果输出**：保存 ROOT 直方图、逐事件权重、指定波对的干涉项和末态四动量。
- **Monte Carlo**：生成平坦多体相空间，以及按当前振幅加权的 MC 样本。
- **大样本支持**：提供 phsp 流式模式和多种精度档位，降低显存占用。

## 环境要求

| 组件 | 要求 | 说明 |
|---|---|---|
| 操作系统 | Linux x86_64，glibc ≥ 2.34 | 适用于 AlmaLinux/RHEL 9、Ubuntu 22.04 等 |
| Python | 3.12 | 当前 PyPI wheel 的构建环境 |
| PyTorch | 2.12+ | 发布流程使用 `2.12.0+cu126` |
| ROOT | 6.40 / 6.42（已验证） | 仅 `.root` 数据/结果与 `tgen` 的 rootio 后端使用；主扩展不编译、不链接 ROOT。首次 I/O 时需要 `root-config`、ROOT 头文件与 g++（或预编译同 root 身份的 rootio，见下文） |
| C++17 编译器（g++） | 源码构建 / 运行期编译 rootio 时需要 | 无预编译 rootio 缓存时，rootio 按目标 ROOT 现场编译并缓存 |
| NVIDIA GPU | 可选，sm_70 及以上 | 无 GPU 时可使用 CPU 后端 |
| CUDA Toolkit | 源码构建 CUDA 后端时需要 | 发布构建使用 CUDA 12.9 |

> PyPI wheel 已静态链接 yaml-cpp，使用 wheel 时不需要单独安装 yaml-cpp。
> 源码编译则需要 C++17 编译器、yaml-cpp；构建 CUDA 后端还需要 CUDA Toolkit。
> 主扩展本身**不需要** ROOT 头文件或 ROOT 库即可构建；ROOT I/O 由随包分发的
> rootio 源码在运行期按目标 ROOT 编译（默认在干净的 helper 子进程中加载）。

## 安装

### 方式一：从 PyPI 安装

安装与当前 wheel 匹配的 PyTorch 和 CTPWA 即可；导入 `ctpwa` 不要求预先
`source thisroot.sh`（使用 `.root` 文件或 `tgen` 时才需要 rootio）：

```bash
python -m pip install torch==2.12.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install ctpwa
```

GPU 用户还需要与 GPU 架构匹配的 NVIDIA 驱动和 CUDA 运行环境。仅使用 CPU 后端时，
不需要可用的 NVIDIA GPU。

检查安装和实际选择的后端：

```python
import ctpwa

print(ctpwa.__version__)
print(ctpwa.backend())     # "cuda" 或 "cpu"
print(ctpwa.build_info())  # 精度、复数类型和 CUDA 支持等构建信息
```

### 方式二：从源码构建

```bash
git clone https://github.com/BHXiang/CTPWA.git
cd CTPWA

# 源码构建不需要 ROOT；示例：用 conda 提供 yaml-cpp
conda install -c conda-forge yaml-cpp=0.8
```

在仓库中编译开发用扩展：

```bash
# 只构建 CPU 后端，不需要 CUDA Toolkit 或 GPU
CTPWA_BACKEND=cpu MAX_JOBS=4 python setup.py build_ext --inplace

# 只构建 CUDA 后端
CTPWA_BACKEND=cuda MAX_JOBS=4 python setup.py build_ext --inplace

# 同时构建两个后端（发布 wheel 时使用）
CTPWA_BACKEND=both MAX_JOBS=4 python setup.py build_ext --inplace
```

`MAX_JOBS` 用于限制 C++/CUDA 并行编译数；内存不足时可改为 `1`。

## 后端选择

```bash
# 默认：探测并优先使用 CUDA，不可用时回退 CPU 并打印原因
export CTPWA_DEVICE=auto

# 强制 CUDA；不可用时直接报错
export CTPWA_DEVICE=cuda

# 强制 CPU
export CTPWA_DEVICE=cpu
```

`CTPWA_DEVICE` 是**运行期**选项，`CTPWA_BACKEND` 是**构建期**选项。CPU 后端适合调试
和小样本；生产规模拟合通常仍建议使用 GPU。

## rootio 与 ROOT I/O

CTPWA 主扩展（`_cpu.so` / `_cuda.so`）不包含 ROOT 头文件、不链接 ROOT 库；所有
`.root` 读取/写出与 `TGenPhaseSpace` 采样都经 `rootio` C ABI 完成。rootio 源码随包
分发（`ctpwa/rootio_src/`），运行期按当前 `root-config` 指向的目标 ROOT 现场编译并
缓存；ROOT 升级后缓存 key 变化会自动重编，主包无需重发。

默认运行模式是**常驻 helper 子进程**（`ctpwa-rootio-helper`，随 wheel 分发；只
`dlopen` rootio，不链接 ROOT/Python/torch）：

```text
主进程（无 ROOT） ── fd/UDS RPC ──► helper（干净目标 ROOT 环境） ──► rootio.so ──► ROOT
```

因此宿主 Python 的 OpenSSL / GLIBCXX / 已导入 PyROOT 与目标 ROOT 不匹配时，I/O 仍在
隔离的 helper 中完成；主进程不会加载 ROOT。helper 的 stderr 日志在
`<cache>/logs/helper-*.log`，失败时会附日志尾部。

常用环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `CTPWA_ROOT_CONFIG` | 自动发现 | 指定 `root-config`（严格模式；按 `ROOTSYS`/`CONDA_PREFIX`/`PATH` 查找） |
| `CTPWA_ROOTIO_CACHE` | `~/.cache/ctpwa/rootio` | rootio 编译产物/helper 日志缓存目录 |
| `CTPWA_ROOTIO_MODE` | `helper` | `helper`（默认、最稳定）或 `inprocess`（显式 opt-in：同 ABI 栈时省 RPC；启用前必须通过真实环境探针） |
| `CTPWA_ROOTIO_SO` | — | 指定同目标 ROOT 身份的已编译 rootio（共享缓存/紧急补丁；仍做 ABI/SONAME/RPATH/GLIBC 准入校验） |
| `CTPWA_ROOTIO_IO_TIMEOUT` | `120` | 批 I/O RPC 超时（秒） |
| `CTPWA_ROOTIO_BUILD_TIMEOUT` | `300` | 构建 / 自检 / 探针超时（秒） |
| `CTPWA_ROOTIO_MAX_FRAME_BYTES` | `536870912` | helper 单帧上限（超出自动分块传输） |

说明：

- **首次使用**需要可用的 `root-config`、ROOT 头文件与 g++（TGenPhaseSpace 还需要
  `libMathCore`）；结果缓存后后续进程直接复用。若计算节点没有编译器/头文件，可在
  **同目标 ROOT 环境**的登录节点预热共享缓存，或用 `CTPWA_ROOTIO_SO` 指向同 root
  身份的 `.so`；这不是跨 ROOT 版本的预编译矩阵，目标 ROOT 变化必须重编。
- **产物自检在最小 C++ helper 的干净目标 ROOT 环境中执行**（不经宿主 Python
  `ctypes`，避免宿主 Python 可执行文件的 `DT_RPATH` 把间接依赖 `libcrypto` 抢解析到
  宿主 OpenSSL，从而误杀“宿主与目标 ROOT 库栈不同”的正确构建）。
- **in-process 仅显式 opt-in**：设置 `CTPWA_ROOTIO_MODE=inprocess` 后，runtime 会先在
  与主进程环境一致的子进程中加载 rootio 并通过真实环境探针（复现已加载的
  OpenSSL/GLIBCXX/libCore 等库）；探针失败会明确报错，不会在主机进程内冒险
  `dlopen`；若宿主已映射的 `libssl`/`libcrypto` 与目标 ROOT 自带的同名库不同，探针会
  拒绝 in-process 并提示使用默认 helper。默认 helper 不受宿主已加载 PyROOT 影响。
- **输出 schema v1.0 冻结**：默认 `writeResult` / `writeInterfResult` 的对象名、分支
  顺序/类型、直方图 bin（逐卡 float 量化）、矩阵与 `integrals` 语义与旧实现一致；
  `writeResult(..., schema_profile="1.0")` 为可选参数，目前仅支持 `"1.0"`，未知版本
  在改状态/写文件前拒绝。
- **写盘失败可感知**：正常路径显式 `close()` 并检查落盘/`flush` 错误（如满盘、
  `/dev/full`）；失败会抛异常且不打印成功日志，不会静默产出残缺文件。
- 公开 Python API 与 `.dat` 输入/输出格式不变；`ROOT` 输入 `fileinfo` 仍支持
  `[ROOT, 文件, TTree, 分支...]`（分支覆盖需要 `>= 3 + N` 项；畸形短列表回退到粒子名默认分支）。

## 快速开始

### 1. 编写分析配置

下面是 `J/ψ → π⁺π⁻π⁰`，经 `ρ(770) → π⁺π⁻` 衰变的最小配置示例：

```yaml
Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  pip:  {J: 0, P: -1, mass: 0.13975}
  pim:  {J: 0, P: -1, mass: 0.13975}
  pi0:  {J: 0, P: -1, mass: 0.13495}

Data:
  order: [pip, pim, pi0]
  data: [dat, "data.dat"]
  phsp: [dat, "phsp.dat"]

DecayChains:
  chain1:
    Jpsi: [[pi0, R_pipi]]
    R_pipi: [pip, pim]
    intermediates:
      R_pipi:
        - [J: 1, P: -1]: [rho770]

Resonances:
  rho770:
    J: 1
    P: -1
    model: BWR
    parameters: [0.775, 0.149]
    free: [0, 1]
```

其中 `data` 是实验或模拟数据，`phsp` 是用于拟合归一化的相空间样本；数据文件中的
末态粒子顺序必须与 `Data.order` 一致。完整配置和拟合脚本见 [example](example/)。

三个样本都支持逐事件权重（可选），写法一致：

```yaml
Data:
  data_weights:        [dat, "data_w.dat"]          # 每行一个权重
  phsp_weights:        [ROOT, "phsp.root", "tree", "weight"]
  phsp_truth_weights:  [2.0]                        # 常数权重
```

有权重时归一化用 `Σw` 而不是事件数，`NLL = -Σ w·log f`；`phsp_truth`（无效率
MC truth，用于拟合分数与分波效率）的积分变为 `Σ w|A|²`，MC 统计误差的二阶矩
取 `Σ(w|A|²)²`。所以**带模型产生的 MC 样本**（例如 `generateMC(mode="weighted")`
的输出）只要给出 `w ∝ 1/|M_gen|²`，就能当平坦 PHSP MC 提供给拟合分数/效率。

### 2. 计算 NLL 和梯度

```python
import torch
import ctpwa

ana = ctpwa.analysis("config.yml")
device = torch.device(ctpwa.backend())

n_vec = ana.getNVector()
n_theta = ana.getNFreeTheta()
params = torch.zeros(2 * n_vec + n_theta, dtype=torch.float64, device=device)

# 固定一个参考耦合以消除整体相位和模长规范自由度
params[0] = 1.0

# 自由共振态参数使用配置中的标称值
if n_theta:
    params[2 * n_vec:] = ana.getFreeResParams()[0].to(
        device=device, dtype=torch.float64
    )

params.requires_grad_(True)
nll = ana.getNLL(params)
grad = torch.autograd.grad(nll, params)[0]

print("NLL:", nll.item())
print("gradient:", grad)
```

参数布局为 `[全部 Re | 全部 Im | 共振参数]`（即 `Re_0..Re_{n-1}, Im_0..Im_{n-1}, θ...`）。
实际拟合可使用
PyTorch 优化器，或参考 [example/fit.py](example/fit.py) 中的完整流程。

### 3. 保存拟合结果

```python
ana.writeResult(params.detach(), "weight_best.root", 0)
```

输出文件包含模型与数据的投影、各分波权重、图例，以及**两张原始（未归一）积分矩阵**：

| 对象 | 内容 |
|---|---|
| `interference_rec` | 重建侧（带效率 MC）干涉矩阵 ÷ `W_rec`：`diag = Σw\|A_i\|²/W_rec`，`off = Σw·2Re(A_iA_j*)/W_rec` |
| `interference_gen` | 产生侧（`phsp_truth`，无效率 MC）干涉矩阵 ÷ `W_gen`，同一套定义 |
| `interference_rec_err` / `interference_gen_err` | 同形状的**参数误差**矩阵（线性化传播 `sqrt(J·H⁻¹·Jᵀ)`，含耦合与 θ 的全部自由方向，不含 MC 统计） |
| `integrals` | 树：`N_rec`/`N_gen`（Σw）、`W_rec`/`W_gen`（相干总额 `trace+Σ_{i<j}`）、`npartials` |

两张表都已归一（`trace + Σ_{i<j} = 1`，元素 O(1)）；权重口径与拟合 NLL 一致
（`phsp_weights` / `phsp_truth_weights` 生效）。于是：

```
文献拟合分数 F_i = interference_gen[i][i]      干涉项 I_ij = interference_gen[i][j]
非相干份额   FF_i = diag / Σ diag               （getFitFractions 的口径）
平均效率     ε̄ = W_rec / W_gen                 （两样本同源产生时）
每波效率     ε_i = (P_ii/N_rec)/(T_ii/N_gen)    （P = 矩阵 × W_rec）
原始积分     M_ij = interference_*[i][j] × W_*
```

要原始积分就乘回 `W`。分支比换算按同一积分口径处理；历史说明见
[CHANGELOG.md](CHANGELOG.md)。
读取这两张表：`python3 example/read_interference.py weight_best.root`（逐波 F_i±σ、
完整矩阵、闭合检验、ε̄/ε_i，`--bf-total` 还能直接算 BF_i）。

误差矩阵由 `writeResult(params, file, flag, waves, hessian=H)` 的 `hessian` 传播（不传则内部
算一次 `getHessian`）：`J` 的列 = 自由耦合方向（去掉参考方向） + 全部 θ，协方差取
联合 Hessian 自由块的全逆。耦合导数用 Gram 二次型解析计算（不再逐方向 ±ε 差分），
θ 导数用 `dA/dθ` 交叉 Gram（`BatchIntegrals` 的同一趟 `phsp_truth` 扫描 + resident
已有 `∂A/∂θ` 表），因此成本约等于 `phsp_truth` 一趟扫描，而不是 `2·n_free` 趟；
CUDA 上 Gram 累加走 `FastGram` 融合核（确定性 partial reduce；nA≤31 时省掉
float2→double 临时上转表），原生 float `.so` / 容量不足 / 形状超出时保留旧
BF/差分/cuBLAS 回退。
`CTPWA_WR_NO_INTEGRALS=1` 跳过矩阵与 `integrals`，`CTPWA_WR_NO_ERR=1` 只跳过误差矩阵。

SL 振幅（每个事例的角动量/运动学因子）只保留 `FastSLAmp` 一条实现，CUDA 与 CPU
共用同一核：把节点运动学/几何量按事例 hoist、预计算 Wigner-D/CG/球谐表、对恒等
变换走捷径并做直接单轴缩并；每批 scratch 在批末释放，表仅在 `computeSLAmps`
调用期间存活。旧的 `computeSLAmpKernel`/`pwa_amp` 与 `CTPWA_FAST_SLAMP` 开关已删除，
避免两套 SL 计算路径在公式变化时失配。

## 公共 Python 接口

顶层公共 API 刻意保持精简，只有 **4 个小写类** 加 2 个查询函数（`ctpwa.__all__ ==
["decayinfo", "dev", "analysis", "toymc", "backend", "build_info"]`）：

| 接口 | 用途 |
|---|---|
| `ctpwa.decayinfo(config)` | 解析配置、静态模型视图与参数计划（不读数据文件） |
| `ctpwa.dev()` | 设备探测、精度/显存查询与容量估算 |
| `ctpwa.analysis(config, fit_mode=0)` | 读取配置并初始化振幅、数据和设备缓冲区；拟合/结果/兼容 MC 入口 |
| `ctpwa.toymc(decayinfo_or_config, ...)` | 独立 ToyMC：不构造 `analysis`、不读数据文件；`source="genbod"\|"genbod-weighted"\|"tgen"` |
| `ctpwa.backend()` / `ctpwa.build_info()` | 当前后端（`cuda`/`cpu`）与构建信息 |

`analysis` 的常用方法：

| 方法 | 用途 |
|---|---|
| `getNLL(params)` | 计算负对数似然，支持 PyTorch autograd |
| `getHessian(params)` | 计算耦合及自由共振态参数的 Hessian |
| `getObjective(...)` | 统一拟合目标（`value`/`gradient`/`hessian`；可追加合成约束项） |
| `getFitFractions(...)` | 计算分波份额（非相干分母，`Σ_i FF_i = 1`） |
| `getFitFractionMatrix(vector, sample="truth"\|"phsp")` | 原始积分矩阵 `M[i][i]=Σw\|A_i\|²`、`M[i][j]=Σw·2Re(A_iA_j*)`；`W=trace+Σ_{i<j}M_ij` 归一后即文献口径（`FF_i`、`FF_ij`），两样本 `W` 之比 = 模型加权平均效率 |
| `getEfficiency(...)` | 计算效率修正 |
| `writeResult(...)` | 输出 ROOT 拟合结果、投影和干涉矩阵 |
| `writeInterfResult(...)` | 输出指定波对的逐事件干涉项（deprecated，保留兼容） |
| `getIntensity(momenta, params)` | 计算任意四动量样本的逐事件强度 |
| `generateMC(...)` / `writeMC(...)` | 兼容包装：生成并保存振幅加权 MC 样本（内部走与 `toymc` 同一编排） |

> **内部/调试接口**：`RuntimeBuilder`、`AmpEvaluator`、`AmplitudeRuntime`、
> `PhaseSpaceGenerator`/`PhaseSpaceSource`/`TGenPhaseSpaceSource`、`Objective` 及
> `QuadraticPenaltyTerm`/`GaussianConstraintTerm` 等旧调试/实现类型不再出现在顶层，
> 统一放在 `ctpwa._internal`（下划线命名空间，**非公共 API**，可能随重构调整；
> 仅测试/高级/调试用途）。`ctpwa.__all__` 精确为上述 6 个公共名字；`_internal` 转发后端
> 全部非下划线符号，并保留旧 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 别名（指向
> 同一类型）与 `BACKEND`/`FALLBACK_REASON`。历史 `ctpwa.DecayInfo`/`DeviceManager`/`ToyMC`
> 已更名为小写公共名 `decayinfo`/`dev`/`toymc`；设备管理器公共名在 `2026-12-19` 晚期曾为
> `ctpwa.devicemanager`，`2026-12-20` 起进一步更名为 **`ctpwa.dev`**（旧顶层
> `ctpwa.devicemanager` 已移除，仅 `_internal.devicemanager` 保留别名）。`ctpwa.diagnostics`
> 仍是独立子模块。

## 大样本与精度

对于大 phsp 样本，可在配置中启用流式模式，避免全部 phsp 振幅驻留显存：

```yaml
Constraints:
  free_phsp_amplitudes: true
```

该模式要求所有共振态参数固定。`precision: auto | hybrid | float | double` 用于控制
振幅存储和计算精度；需要节省显存时可先使用混合精度，最终再使用 double 检查。

## Monte Carlo 样本

```python
# 独立 toymc：默认内建 GENBOD flat 相空间 + 振幅舍选/加权
toy = ctpwa.toymc(ctpwa.decayinfo("config.yml"), source="genbod")
events = toy.generate(100_000, params, seed=42, mode="unweighted")["events"]
toy.write(events, "mc.root")

# 按当前振幅舍选，生成等权 MC
result = ana.generateMC(10_000, params.detach(), seed=42, mode="unweighted")
ana.writeMC(result["events"], "mc.root")

# 按当前振幅加权（逐事件权重），配合 config 的 phsp_truth_weights 使用
weighted = ana.generateMC(10_000, params.detach(), seed=42, mode="weighted")
ana.writeMC(weighted["events"], "mc_weighted.root", weighted["weights"])
```

相空间样本必须足以分辨模型中最窄的共振态，否则归一化统计涨落会影响拟合和 Hessian。

## 独立 ToyMC 与统一拟合目标（Phase 3/4）

### 独立 `toymc` 与来源选择（`source=`）

`toymc` 可以完全脱离 `analysis` 与数据文件运行（`decayinfo` + 可选 `source` 字符串）：

```python
info = ctpwa.decayinfo("config.yml")          # 只展开静态模型，不读数据文件
params_cpu = params.detach().cpu()            # [2*nVector + nTheta]，与所持 plan 一致

# 默认：FREEPARAMS + 内建 GENBOD flat 候选；也可显式 source="genbod"
toy = ctpwa.toymc(info, source="genbod")
res = toy.generate(10_000, params_cpu, seed=42, mode="unweighted", batch=10_000)
toy.write(res["events"], "mc.root")           # 或 .dat；只依赖末态顺序

# 外部来源：ROOT TGenPhaseSpace（保留 Generate() 的 proposal 权重到 base_weights；
# ≤18 末态；gRandom 由适配器接管并恢复）
toy_tgen = ctpwa.toymc(info, source="tgen")
res = toy_tgen.generate(10_000, params_cpu, seed=42, mode="weighted", batch=10_000)

# GENBOD proposal 权重作 base_weights（非平坦来源语义）
toy_gw = ctpwa.toymc(info, source="genbod-weighted")
```

统一权重语义：`w_eff = base_weight × intensity`。`mode="weighted"` 输出 `weights = w_eff`；
`mode="unweighted"` 接受概率 ∝ `w_eff / Imax`。`toymc`/来源第一版非线程安全；Python 侧
只支持内建来源（`source="genbod"|"genbod-weighted"|"tgen"`；自定义来源需 C++ 继承或经
`ctpwa._internal` 的 `PhaseSpaceSource` 对象）。旧
`analysis.generateMC/writeMC` 仍可用，内部走同一编排。

当前参考系仅支持 **`mother_rest`**：来源的 `final_state_order`/`nFinal()`/`frame`/
`weightMax()` 在 `toymc` 构造、`generate` 与每批抽样时校验，非 `mother_rest`、空 frame、
order 不匹配、`nFinal`/`weightMax` 非法均显式报错。

### 统一拟合目标（`analysis.getObjective()`）

`analysis.getObjective()` 返回统一目标（默认只含 NLL 项），`value` 保持可微，`gradient`/
`hessian` 给出目标参数导数；兼容 API `getNLL`/`getHessian` 不变：

```python
obj = ana.getObjective()                      # 默认含 NLL
val = obj.value(params)                       # 标量，可 backward
grad = obj.gradient(params)                   # [nParams]
H = obj.hessian(params)                       # [nParams, nParams]
# obj.paramNames 布局为 [全部 Re | 全部 Im | θ]（+ nuisance），与 params 坐标一致

# 追加合成约束项（indices 为 Objective 全局下标；注意 params 需在分析设备上）
obj.addGaussianConstraint([0, 2], mean=[0.5, 1.6], sigma=[2.0, 0.5], name="prior")
obj.addQuadraticPenalty([1], center=0.0, weight=1.0, name="q")

# nuisance 只扩展 Objective 参数布局（不进入 decayinfo / 内部 ParameterPlan / getParamNames）
obj_nuis = ana.getObjective(nuisance_names=["nuis_a"])
```

`example/fit.py` 的 `UnifiedPWAOptimizer(objective=...)` 可注入自定义目标对象，目标
value/gradient/Hessian 全部经该接口；当前拟合器要求 `nNuisanceParams == 0`（nuisance/profile
拟合留待后续 feature track）。Python 侧 `analysis.getObjective()` 返回的目标对象会持住
`analysis`（`keep_alive`），`del ana` 后仍可求值；C++ 的 `AnalysisModelBackend` 仍为非
owning（C++ 调用方需保证 analysis 存活）。`Objective`/`LikelihoodTerm` 及自定义 term 类属于
`ctpwa._internal`（非公共 API）；公共用法只需 `analysis.getObjective()` 与上述便捷方法。
完整合同、验证证据与残余边界见 [CHANGELOG.md](CHANGELOG.md) 顶部条目。

## 开发与测试

测试按三层目录组织（速查与 triage 表见 [tests/README.md](tests/README.md)）：

| 目录 | 层 | 用途 |
|---|---|---|
| `tests/debug/` | debug（L1） | 每次编辑/定位：最小复现、单一故障模式。`-m debug_core` 为核心子集（目标 ≤60 s），完整 debug ≤2 min |
| `tests/functional/` | functional（L2） | 每提交/PR：公共 API、数值核心、写出/ToyMC/Objective、宽松 perf/kernel 健康（`-m perf`） |
| `tests/scenarios/` | scenario（L3） | 合并前/nightly：3/4 体、trans、identical、chains_exact、fit fraction、state/write/plan 等过程 |
| `tests/contracts/` | contract | 三层之外：静态源码/架构/构建/文档合同、kernel 资源与迁移不变量（秒级；C++ host 重编合同标 `slow`） |
| `tests/hardware/` | hardware | opt-in 硬件门禁：多卡、40GB、audit、native float、真实数据 |

后端选择统一用**排除法**（不用 `-m gpu` 正选）：不标 `cpu_only`/`cuda_required` 的测试是后端通用的；
CPU 用 `not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data`，
CUDA 用 `not cpu_only and ...`。全部命令从仓库根执行：

```bash
# 发布/全量入口（编译 + pytest tests）
bash scripts/run_tests.sh

# 已编译时只运行测试
bash scripts/run_tests.sh --no-build

# profile 快速入口（完整列表见 scripts/run_tests.sh --help）
bash scripts/run_tests.sh --no-build --profile contracts       # 静态/架构/文档合同
bash scripts/run_tests.sh --no-build --profile debug-core     # debug 核心子集（≤60s，CPU）
bash scripts/run_tests.sh --no-build --profile debug-extended # 完整 debug（≤2min，CPU）
bash scripts/run_tests.sh --no-build --profile functional     # functional CPU（不含 slow）
bash scripts/run_tests.sh --no-build --profile scenarios      # scenarios CPU（不含 slow）
bash scripts/run_tests.sh --profile functional-cuda          # 需 CUDA 构建 + 真卡
bash scripts/run_tests.sh --profile scenarios-cuda
bash scripts/run_tests.sh --profile perf                     # 宽松性能/kernel 健康 canary
bash scripts/run_tests.sh --profile hardware                 # hardware/ 专项（环境不满足自动 skip）

# 直接 pytest（排除法与 profile 等价；示例为 debug-core）
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/debug \
  -m "debug_core and not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data" \
  -q --tb=short

# 并行逐文件 CPU 门禁（debug/functional/scenarios/contracts；失败/超时/崩溃保留完整日志与 meta）
bash scripts/run_tests_parallel.sh

# 单卡 GPU 门禁（按当前卡架构重编；marker/目录驱动分批；含 parity/results）
bash scripts/run_tests_gpu.sh
SKIP_BUILD=1 bash scripts/run_tests_gpu.sh
GPU_INCLUDE_SLOW=1 bash scripts/run_tests_gpu.sh

# 多卡常规门禁（单卡报告 NOT_EVALUATED exit 0；CI 双卡节点用 --require-multigpu）
bash scripts/run_tests_multigpu.sh
bash scripts/run_tests_multigpu.sh --require-multigpu

# 原生 CTPWA_COMPLEX=float 构建回归（会覆盖现有 _cuda.so，跑完按提示重编 double）
bash scripts/run_tests_float.sh

# 一键验收：CPU 门禁 + 设备纪律/分配/纯度 + A/B（加 --with-gpu 追加 GPU/多卡门禁与 GPU A/B）
bash scripts/verify_all.sh
bash scripts/verify_all.sh --with-gpu
```

- **失败现场/产物**：`build/pytest-artifacts/`（`parallel-<run>/failures/` 完整日志 + meta、
  `gpu-<run>/`、`multigpu-<run>/summary.json`、`verify-<run>/`）；`build/test-artifacts/`
  （失败上下文、`perf_smoke.json`）。通过的文件/批次日志会清理，失败/超时/崩溃保留。
- **性能三态**：`perf` 用例输出 `PASS`/`FAIL`/`NOT_EVALUATED`（环境不满足不算通过）；
  `CTPWA_PERF_STRICT=1` 收紧阈值并要求 perf 为 `PASS`。
- **合同层 `slow`**：`--profile contracts` 默认 `-m "not slow"`（<10 s）；C++ host 编译合同
  （`test_host_model_boundaries.py`）标 `slow`，首次重编约 1–3 min，完整 `pytest tests/contracts` 会执行。
- **多卡退出语义**：单卡跑 `run_tests_multigpu.sh` 报 `NOT_EVALUATED` 并退出 0（不得当成多卡通过）；
  双卡 CI 必须 `--require-multigpu`（卡数不足或 `multigpu` 用例 skip>0 均非零失败）；
  软预算默认 20 min，超预算/阶段超时记 `TIMEOUT` 并保留阶段现场与完整日志。
- **旧测试迁移**：原 `tests/test_*.py` 已按映射迁移/拆分到上述目录并退役（73 个旧文件）；
  逐项映射与不变量见 `tests/migration_map.yaml`，测试体系速查见
  [tests/README.md](tests/README.md)；历史设计/实施文档不随 main 发布。
- 开发约定、双后端实现和调试方法见仓库中的源码与测试。
  提交发布前应在 CUDA 和 CPU 后端上分别完成相应测试。2×A100-40GB 真实多卡验证已归档
  （job 1216779/1231296，见 [CHANGELOG.md](CHANGELOG.md) 顶部条目）。
  版本变化记录见 [CHANGELOG.md](CHANGELOG.md)。

## License

MIT License
