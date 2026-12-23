# CTPWA 主程序 ROOT 去依赖与 rootio.so 重设计

> 状态：**Draft v0.2.1（评审修订稿，尚未实施）**
> 日期：2026-12-24
> 适用范围：CTPWA 主扩展（`ctpwa._cpu` / `ctpwa._cuda`）、pybind 公共 API、输入/输出/事件/ToyMC 模块、rootio C ABI、运行期加载与部署、测试与 CI
> 前置依据：[README.md](README.md)（L01–L11、X01–X09 原型验证）、session `cc0f6d47` 评审、X06 固定宿主矩阵、X09 C++ 宿主对照
> 代码基线：基于 `refactor/model-runtime-m1`（`ac92fb9`）源码逐项核对；Draft v0.1 原样导入基线提交后，Draft v0.2 修订项见 §13.2，Draft v0.2.1 小修（Fit 架构与触发范围）见 §13.3

---

## 0. 一页结论

1. **目标状态**：CTPWA 主扩展不再 `#include` 任何 ROOT 头文件、不再链接任何 ROOT 库；`readelf -d` / `nm -u` 看不到 ROOT 依赖。所有 ROOT 文件 I/O 通过一个按目标环境编译的 **rootio.so v2**（C ABI）完成。
2. **rootio v2 定位**：只做序列化/反序列化与 ROOT 文件对象操作；**物理计算、归一化、直方图分 bin、矩阵构造、误差传播仍留在 CTPWA 的纯 host C++ 代码里**。不要把 physics/算法搬进 rootio。
3. **ABI 重新设计**：从原型 v1 的“少量自由函数”升级为 v2 的 **句柄式 C ABI**（`rootio_reader` / `rootio_result` / `rootio_tgen`），补齐：
   - 输入：TTree 打开、entries、多分支 `TLorentzVector` 批量读、double/权重分支读；
   - 输出：`mc` 事件树、`saved_weight`（total/partial/干涉对/动量）、`legends`、1D/2D 直方图、矩阵、轴标签、`integrals`；
   - `TGenPhaseSpace` 状态句柄（含 `TRandom3`/`gRandom` 语义）；
   - 明确的 ABI 版本、错误码、所有权与线程约束。
4. **主程序改造**：
   - `setup.py` 删除 ROOT 查找/链接；
   - `include/app/Analysis.h`、`include/output/Figure.cuh` 去掉 ROOT include；
   - 直方图分 bin 改为纯 host 数组/`FitPlot`，`Figure.cu` 不再创建 `TH1F/TH2F`；
   - `DataReader`/`BatchIntegrals`/`EventWriter`/`RootResultWriter`/`TGenPhaseSpaceSource` 改成调用 rootio C++ facade；facade 在真正进入 ROOT 分支时通过 `ensure_bound()` **惰性自举**（只有完全无 `.root` 读写/`tgen` 的路径不触发；`.dat` 输入本身不触发，但 Fit 的 `writeResult` 写 `.root` 仍会触发；不依赖 Python 预先手动 bind）；
   - `RootResultWriter` 保留现有公共方法（便于 `AnalysisWrite.cu` 与测试迁移），内部改成 host 编码 + rootio 写入；
   - 公共 Python API 与默认输出 schema 尽量保持不变。
5. **部署必须分模式**：X06 已证明“固定 CTPWA Python 宿主 + 任意系统 ROOT 切换”不能用当前 in-process 方式无条件保证（OpenSSL 3.5/3.6 混配）。建议：
   - **同 ABI 栈 in-process**：CTPWA Python 与目标 ROOT 在同一 conda/系统库栈，或由 wrapper 在 `exec python` 前设好环境；
   - **异 ABI 栈 / 已导入 PyROOT / 系统 ROOT 不可控：helper 子进程**（每主进程一个常驻 helper，干净目标 ROOT 环境启动，通过管道/shared memory 传批量数据，带孤儿退出保护）；
   - 不允许依赖加载时改 `os.environ` 去修 glibc 的 `DT_NEEDED` 冲突（X06/L11/X08）。
6. **验收硬指标**：主 wheel 无 ROOT、输出 schema 逐项兼容、真实小样本 fit + `writeResult` 与旧实现一致、6.40/6.42 跨版本 + 固定宿主矩阵 + C++ 宿主测试通过、集群计算节点 `cluster_precheck.sh` 通过。
7. **本文档不是已实现状态**：rootio v2、helper 模式、C++ 主拆分均需后续实现；下面给出接口、改造清单、测试与分阶段计划，供评审后开工。

---

## 1. 背景与问题重述

### 1.1 现状

当前 CTPWA 主扩展（`_cpu.so` / `_cuda.so`）通过 `setup.py` 的 `get_root_flags()` 直接加入 ROOT include/libdir/libraries，并在以下模块中直接使用 ROOT 类型：

- `src/io/DataReader.cu`：`TFile`/`TTree`/`TLorentzVector` 读输入；
- `src/fit/BatchIntegrals.cu`：用 `TFile`/`TTree` 取事件数；
- `src/io/EventWriter.cu`：写 `mc` 树；
- `src/output/RootResultWriter.cu` 与 `src/app/AnalysisWrite.cu`：写直方图、矩阵、树；
- `src/app/ResultBuilder.cu` 与 `src/output/Figure.cu`：临时创建 `TH1F`/`TH2F` 做分 bin；
- `src/io/TGenPhaseSpaceSource.cu`：`TGenPhaseSpace`、`TLorentzVector`、`TRandom3`/`gRandom`；
- `include/app/Analysis.h`、`include/output/Figure.cuh` 等公共头文件还包含 ROOT 头文件。

结果是：
- 主 wheel 的 ABI 与 ROOT 版本绑定，ROOT 升级可能要求重发主包；
- build 依赖 `root-config` 与 ROOT 头文件；
- 集群系统 ROOT 与 CTPWA 自带 conda 库栈不一致时，可能产生 OpenSSL/GLIBCXX 类 ABI 冲突。

### 1.2 前期验证已经证明什么

`tmp/rootio_autobuild` 的原型 v1（约 46 KB `_rootio.so`）已经验证：

- 冷启动现场编译、缓存 key、`flock` 并发、原子发布、暖缓存自检、死缓存重编、加载门禁；
- 真实 conda-forge ROOT 6.40.02/6.42.02 双向文件读写、原地升级、跨版本切回缓存复用；
- 环境污染下 `ROOTSYS`/`LD_LIBRARY_PATH`/`ROOT_INCLUDE_PATH` 的处理；
- 同版本 PyROOT 共存、异版本 PyROOT 拒绝；
- X03 全 ROOT 库 maps 强断言、X07 PyROOT lazy import 门禁、X08/L11 环境归因、X09 C++ 宿主 wrapper/污染对照；
- **X06 固定宿主矩阵的部署风险**：固定 CTPWA Python + rootio_640 plain 因 OpenSSL 3.5/3.6 混配失败；6.42 plain 可加载；先 `import ssl`/`torch` 可让 6.40 复用宿主 OpenSSL 对；20 组合中 14 成功、4 跨版本 PyROOT 被门禁拒绝、2 个 OpenSSL 风险。

这些结果支持“rootio 机制可行”，但原型 v1 只覆盖了 TFile/TTree、`TLorentzVector`、权重/合成写入的很小表面，不能直接接主程序。本设计把原型升级为 **生产用 rootio v2**，并规划主程序改造。

### 1.3 为什么不能只保留现有方案

- 主程序当前仍直接链接 ROOT；原型 rootio 只服务一个独立小测试，并未改变主 wheel。
- 主流 ROOT 对象的完整输出（`TMatrixD`、`std::vector<std::string>` 分支、`TH1F/TH2F`、`TGenPhaseSpace`）尚未在 rootio 覆盖。
- 固定宿主的 OpenSSL 风险与 C++ loader 的环境收敛/门禁尚未进入主程序。
- 现有静态架构测试（如 `tests/contracts/test_architecture.py` 对 `RootResultWriter`、`AnalysisWrite` 的约束）也会随边界变化需要同步更新。

---

## 2. 目标、非目标与约束

### 2.1 目标

1. **主 wheel 零 ROOT 构建依赖**：`setup.py` 不再调用 `root-config`、不添加 ROOT include/libdir/libraries；CPU/CUDA 扩展在无 ROOT 的构建环境可编译。
2. **主 wheel 零 ROOT 运行依赖**：`readelf -d ctpwa/_cpu.so ctpwa/_cuda.so` 无 ROOT 库；`nm -u` 无 ROOT C++ 符号；纯数值路径（无 `.root` 输入/输出）不需要 ROOT 存在。
3. **完整覆盖当前 ROOT 使用面**：输入、权重、entries、`mc` 写出、全部结果对象、`tgen` 相空间。
4. **输出兼容**：默认输出文件的顶层对象名、目录结构、TTree 分支名/类型/顺序、直方图 bin 内容、矩阵数值与现有实现一致（至少对 CPU/GPU 现有 golden 逐项一致）。
5. **ABI 隔离**：主程序不接触任何 ROOT C++ 类型；跨边界只传 POD/原始缓冲区/不透明句柄；rootio 内部 `catch (...)`。
6. **可部署**：支持同栈 in-process、wrapper 前置 env、helper 子进程兜底；固定宿主矩阵和集群 precheck 有明确门禁。
7. **可测试**：每个 rootio API 都有正/负向测试；支持跨 6.40/6.42、固定宿主、C++ 宿主、故障注入、并发与死缓存测试。

### 2.2 非目标

- 不把 ROOT 打包进 wheel（前期已评估：`TFile` 触发 Cling，最小可用运行时约 267 MB 未压缩/118 MB gzip，完整 prefix 约 810 MB，不合适）。
- 不做通用 ROOT/PyROOT 绑定；只实现 CTPWA 实际用到的 ROOT 子集。
- 不提供任意 C++ 类字典/解释器功能；不保留旧 `MassHistConfig` 等没有调用方的 ROOT 接口（除非确认外部使用）。
- 不让同一进程安全混用两版 ROOT，或同时运行两版 PyROOT；异版本继续拒绝或走 helper。
- 不把物理归一化/误差传播/直方图 binning 算法搬进 rootio。
- 本文档不修改当前仓库跟踪代码，也不替代 `tests/` 中现有契约测试的更新。

### 2.3 约束

- CTPWA 是 Python 包 + C++/CUDA 扩展；Python 端 `ctpwa/__init__.py` 负责后端选择，`Analysis`/`ToyMC`/`writeResult` 等是公开入口。
- CTPWA 支持 CPU 与 CUDA 双后端；主扩展必须继续能在无 GPU 的 CPU 机器上运行。
- 主机端 I/O 数据量可能达到数百万事件；`saved_weight`/干涉矩阵相关数组可能很大，需保持批量读取和流式/分块能力。
- 现有输出会被脚本、测试和用户分析代码直接读取；schema 不能随意变化。
- 目标计算节点可能没有 `g++`/ROOT 头文件，也可能系统 ROOT 与 CTPWA conda 栈不同；需要 precheck 与 fallback，不能把运行时编译当作无条件保证。
- 过渡期主扩展可能仍链接 ROOT，而 rootio 也加载目标 ROOT；必须保证两者是同一版本/同一库栈，避免同进程双版本。

---

## 3. 当前主程序 ROOT 使用面盘点

> 说明：以下按当前源码静态扫描整理；“现状”列为当前直接 ROOT 用法，“目标”列为 rootio v2 的对应能力。

| 文件/模块 | 现状 ROOT 用法 | 目标 rootio 能力 |
|---|---|---|
| `setup.py` | `get_root_flags()` 查 `root-config --incdir/--libdir/--libs`，把 ROOT include、libdir、库加入 `_cpu.so`/`_cuda.so` | 删除；主扩展不再查/链 ROOT；rootio 由运行期 loader 按目标 ROOT 编译 |
| `include/app/Analysis.h` | `#include <TFile.h> <TLorentzVector.h> <TMatrixD.h> <TObjString.h> <TTree.h>`；当前头内无直接 ROOT 类型字段（疑似历史残留） | 删除这些 include；必要时改为纯 host 类型/前向声明 |
| `include/output/Figure.cuh` | include `TFile.h`、`TH1F.h`、`TH2F.h`、`TLorentzVector.h`、`TROOT.h`；函数签名带 `std::vector<TH1F*>`/`TH2F*`；`MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` | 只保留 `LorentzVector` 与纯 host 直方图数组/累加器；移除 ROOT 头与 `TH1F/TH2F` 参数 |
| `src/output/Figure.cu` | `CalculateMassHist`/`AngleHist`/`DalitzHist`（当前无源码调用方，疑似旧路径）；活跃的 `CalculateObsHist` 在 kernel 填充设备 bin 后写入临时 `TH1F/TH2F` | 活跃路径直接输出 host bin 数组；旧 `Calculate*` 改为纯 host 或删除；禁止 ROOT 类型 |
| `src/app/ResultBuilder.cu` | 为数据/本底/模型/分波形状创建大量临时 `TH1F/TH2F`，再 `acc1d/acc2d` 复制进 `FitResult::FitPlot`（已有 1D 部分走数组） | 去掉所有临时 `TH1F/TH2F`，直接累加进 `FitPlot`/host histogram；保持 bin 边界、累加顺序与数值 |
| `src/io/DataReader.cu` | `TFile::Open`/`TTree::Get`/`SetBranchAddress` 读 `TLorentzVector` 分支；支持 `fileinfo` 分支名覆盖、`offset`/`nEvents`；`readWeightValuesFromFile` 读 TTree double 权重分支 | `rootio_reader`：打开 TTree、entries、多分支 TLV 批量读、double 分支读；主程序保留 `fileinfo` 语义与错误行为 |
| `src/fit/BatchIntegrals.cu` | 直接 `TFile`/`TTree` 仅用于 `GetEntries()` 计数；批量四动量与权重通过 `DataReader` 的 `readMomentaFromDat`/`readWeightValuesFromFile` 分块读取 | `rootio_reader_entries` 计数；四动量/权重随 `DataReader` 迁移走 `rootio_reader_read_tlv_block`/`read_double` |
| `src/io/EventWriter.cu` | `TFile`/`TTree`/`TLorentzVector` 写 `mc` 树；可选 `weight/D`；DAT 路径已纯 host | rootio `write_mc_events`；DAT 格式不变 |
| `src/output/RootResultWriter.cu` | `TFile`/`TDirectory`/`TH1F`/`TH2F`/`TMatrixD`/`TObjString`/`TTree`；写 legends、saved_weight、干涉树、直方图、矩阵、integrals | rootio `rootio_result` 句柄 + `write_*` 函数；`RootResultWriter` 保留为 host 编码/facade，不直接 include ROOT |
| `src/app/AnalysisWrite.cu` | 构造 `RootResultWriter` 并调 write*；构造 `SavedWeightInputs`；其余数值来自 `FitResult` | 基本不变；通过 facade 写；错误路径/RAII 保持 |
| `src/io/TGenPhaseSpaceSource.cu` + `.h` | `TGenPhaseSpace`、`TLorentzVector`、`TRandom3`、`gRandom` 临时切换/恢复；weightMax、18 末态限制；`seed=0` 固定非零种子 | `rootio_tgen` 状态句柄，C++ `TGenPhaseSpaceSource` 只做配置/元数据封装 |
| `src/io/ToyMC.cu` / `ToyMCBindings.cu` | 使用 `TGenPhaseSpaceSource` + `EventWriter`；Python 绑定暴露 `TGenPhaseSpaceSource` 诊断字段 | 不变（通过 source/EventWriter 迁移）；Python 公共 API 不变 |
| `src/output/FitResult.h` | 已经是纯 host 数据载体；注释提到 TH1F/TMatrixD 仅作为输出目标描述 | 保留；注释改为 rootio 输出；可作为 `FitPlot` 唯一数据源 |
| `include/output/RootResultWriter.h` | 前向声明 `TFile`；`TFile* file()`；private `TFile* file_` | 去掉 `TFile`；改为不透明 rootio 结果句柄/RAII；`file()` 建议删除（当前源码无外部使用） |
| `tests/cpu_backend/test_result_writer.cpp` | 直接 include ROOT 头并用 `TFile`/`TH1F`/`TMatrixD`/`TTree` 读回验证 | 拆成：rootio 输出测试（可用 PyROOT/uproot 读回）+ rootio C++ facade 测试；不再要求主测试二进制链 ROOT |
| `tests/contracts/test_architecture.py` | 静态约束 `RootResultWriter` 只消费 host `FitResult`、`AnalysisWrite` 不直接使用 ROOT 类等 | 更新契约：仍禁止 ROOT 类型出现在 app/output 公共接口；允许/要求 `RootResultWriter` 只通过 `rootio` facade 写 |
| `src/app/main.cu` 等帮助文本 | 多处解释 `.root` 输出/`tgen`/ROOT 行为 | 更新为“由 rootio 提供 I/O”；公开 API 名与参数不变 |

补充观察：

- `include/amplitude/Amplitude.cuh` 的 `LorentzVector` 已经是纯 host/device 结构，公式与 ROOT 对齐，**不需要也不应替换**；后续只把它作为主程序侧四动量类型。
- `include/app/AppSupport.h` 的 `sanitizeROOTName` 是纯 host 字符串处理，仍然需要（分支/对象名安全），可保留。
- `src/io/DataReader.cu` 的分支覆盖条件与下标有 off-by-one：当前判断是 `fileinfo.size() >= 2 + particleNames.size()`，随后访问 `fileinfo[3 + i]`（合法上界要求至少 `fileinfo.size() >= 3 + N`）。**建议在 I/O 迁移 PR 之前作为独立小 commit 先行修复**，并配参数化测试锁定合法/畸形 `fileinfo` 组合，避免行为变化混入 I/O 重构的 A/B 归因。
- **`DataReader.h` 头注释与实现的角色相反（实现为准）**：注释写 `particleNames` 为全部粒子名、`particlelists` 为待读粒子名；但实现（`DataReader.cu:22-52, 76, 99, 184`）中**参数 2 `particleNames` 决定每事件行数、行→粒子映射与默认分支名**（调用方 `Initialize.cu`/`BatchIntegrals.cu` 传的是 `data_order`），**参数 3 `particlelists` 提供返回 map 的基础键，其中不在参数 2 里的名字被当作初态合成总动量**（调用方传全部粒子名 `particles_names`）。迁移必须保留实现的真实约定，并同步修正 `DataReader.h` 注释。
- **`readWeightValuesFromFile` 的 `expected` 参数实际只在常量权重分支生效**（`DataReader.cu:261-274`）；`.dat` 与 `ROOT` 分支返回文件内全部权重（不截断/补零），长度由调用方 `BatchIntegrals.cu:97` 的 `TORCH_CHECK(h_weights.size() == total_events)` 校验。迁移保留实现语义，不照头注释改行为。
- `tests/contracts/test_write_state_static.py`、`tests/contracts/test_architecture.py` 等对 `RootResultWriter`/`AnalysisWrite` 的静态检查是迁移时最容易漏改的地方，需同步更新契约而不是删除保护。

---

## 4. 目标架构

### 4.1 总览

```text
Python 入口（ctpwa/__init__.py、analysis、toymc、rootio_runtime）
        │  pybind11 / C++ 公共入口
        ▼
CTPWA 主扩展 _cpu.so / _cuda.so（无 ROOT include / 无 ROOT DT_NEEDED）
  ├─ 数值核（CUDA/CPU）
  ├─ 纯 host 数据层（FitResult、LorentzVector、FitPlot、SavedWeightInputs）
  ├─ rootio C++ facade（include/rootio/RootIO.h，无 ROOT 类型）
  └─ rootio 运行期 loader / backend（见 4.3）
        │  C ABI（POD、不透明句柄、错误码）
        ▼
_rootio.so（针对目标 root-config 编译、缓存）
  ├─ rootio_reader / rootio_result / rootio_tgen
  └─ 目标 ROOT 库（libCore/libRIO/libTree/libCling/libNet/...）
```

> 以一次 Fit + `writeResult` 为例的旧链路 / 新链路对照见 §4.4。

### 4.2 主程序与 rootio 的职责边界

| 归属 | 内容 |
|---|---|
| CTPWA 主程序（纯 host/CUDA，无 ROOT） | 配置解析、物理模型、数值核、四动量语义、权重语义、直方图分 bin、归一化/缩放、矩阵/误差构造、FitResult、SavedWeightInputs、错误上下文、公共 Python API |
| rootio.so（ROOT 依赖） | TFile/TTree 打开/关闭、分支寻址、TLorentzVector 读写、double 分支读写、TTree 填充与分支创建、直方图/矩阵/目录/对象写入、`TGenPhaseSpace` 采样与 RNG、ROOT 库初始化/运行时版本检查 |
| rootio loader（无 ROOT，Python/C++） | root-config 发现、缓存 key、编译、并发锁、原子发布、自检、ABI 检查、环境收敛/门禁、进程级单例、helper 启动 |

关键原则：

1. rootio **不计算物理量**：`totalweight`、`weight_i`、干涉矩阵归一化、直方图缩放等都在 CTPWA host 算好后传给 rootio 写入；这样可直接复用现有数值测试，避免把物理逻辑散落到两个 `.so`。
2. rootio **不决定业务策略**：是否写 `saved_weight`、是否写 `hbkg`、是否写 `interference_gen` 等由 `AnalysisWrite` / `RootResultWriter` 根据配置决定；rootio 只按请求执行。
3. 输出对象创建顺序/覆盖策略由 host 层控制；rootio 需要可预测地执行。

### 4.3 运行期组件与模式

建议把运行期分成三层：

1. **构建/缓存层（Python，先复用已验证实现）**
   - 位置：`ctpwa/rootio_runtime.py`（从 `tmp/rootio_autobuild/auto_rootio.py` 演进）。
   - 负责：找 `root-config`、校验头文件、计算 key、用 `g++` 编译 rootio.cpp、`flock` 并发保护、临时文件+`os.replace`、暖缓存自检、死缓存清理、返回描述符 `{so_path, root_prefix, root_libdir, root_version, abi}`。
   - 第一阶段不重复造 C++ 构建逻辑；已测试的 Python loader 先投产。若未来需要非 Python 的 C++ 主程序/无 Python 测试，再把构建/缓存迁到 C++ 或独立 `ctpwa-rootio-build` CLI。
2. **加载/门禁层（C++ facade + Python 预检）**
   - **C++ facade 惰性自举（`ensure_bound()`，核心机制）**：rootio 的所有 C++ 调用点（`.root` 读取、`.root` 写出、`tgen` 采样）在真正进入 ROOT 分支时先调用 `ensure_bound()`；只有不涉及任何 `.root` 读写/`tgen` 的纯内存或 `.dat` 路径不调用（注意 `.dat` 输入本身不触发，但 Fit 的 `writeResult` 写出 `.root` 仍会触发，见 §4.4）。`ensure_bound()` 用 `std::call_once`/原子状态保证每进程最多初始化一次：
     - 若 Python 已注册 builder 回调（`import ctpwa` 时通过 pybind 注册，回调内完成下述 Python 预检、构建层 `ensure`、backend 选择与环境收敛，返回 `BuildDescriptor`），在持有 GIL 的调用上下文执行该回调；
     - 若未注册 Python 回调（如独立 C++ `main()` 测试二进制，不链 `libpython`），C++ 直接 `fork`/`exec`（不用复杂 pre-exec 回调）运行 `<python> -m ctpwa.rootio_runtime --ensure --json` 子进程获取描述符。`<python>` 优先取环境变量 `CTPWA_PYTHON_EXE`（由 `ctpwa/__init__.py` 在 import 时写入 `sys.executable`），其次取 `python3`；不链 `libpython`、不涉及 GIL。
   - Python builder/回调在构建或 `dlopen` 前完成：
     - 检查 `sys.modules` 中 `ROOT`/`cppyy`/`cppjit` 是否来自目标 prefix（沿用 X07 门禁）；
     - 调用构建层拿到 rootio 描述符；
     - 选择 in-process 或 helper backend；
      - 对 in-process：在 `dlopen`/首次 `TROOT` 初始化前完成环境收敛（`ROOTSYS`、目标 `LD_LIBRARY_PATH`、删 `ROOT_INCLUDE_PATH`；作用边界与局限见 §7.2），并明确其进程级副作用（见 §7.2）；
      - 通过 pybind 绑定接口把描述符交给 C++ facade（或显式调用 `bind(desc)` 直接注入，供 CI/测试指定预编译 `.so` 使用）。
   - C++ facade 在 `dlopen`/首次调用前：
     - 校验 ABI 主版本、rootio build/runtime 版本；
     - 扫描 `/proc/self/maps` 中已加载的 `libCore`（以及可选的其他 ROOT 库）是否来自目标 libdir；不一致拒绝；
     - 做进程级一次性初始化/自检，之后 memoize。
   - 加载失败必须给出明确错误：ABI 不匹配、rootio 缺失、已加载异版 ROOT、缺 OpenSSL/GLIBCXX 等。
3. **执行后端（二选一，共用同一 C++ 接口）**
   - **In-process backend**：C++ facade 直接 `dlopen` rootio.so 并调用 C ABI；适用于 Python 与目标 ROOT 在同一 ABI 栈（如同一 conda env），或 wrapper 已把库路径设成兼容组合。
   - **Helper backend**：独立 `ctpwa-rootio-helper` **常驻**进程（**每个主进程一个长生命周期 daemon，禁止按单次 I/O 调用 spawn 短进程**，否则多步 `result_open/write/close`、reader 句柄和 `tgen` 跨批 RNG 状态无法保持），使用干净目标 ROOT 环境启动；主进程通过 pipe/Unix socket + shared memory 传命令/批量数组；rootio 在 helper 内加载。
     - 首选用于：固定 CTPWA 宿主与系统 ROOT 的 OpenSSL/GLIBCXX 不匹配、已导入异版本 PyROOT、需要强隔离的集群作业；
     - 也可通过 `CTPWA_ROOTIO_MODE=helper` 强制；
     - I/O 都是批量操作（整块读取、整棵树写、整批 tgen），helper 通信成本可接受；不在每条事件/微秒级回调路径上使用。
   - 两种 backend 对上层提供相同的 `ctpwa::rootio::Reader/ResultWriter/TGenPhaseSpace` 接口；业务层不感知模式。

> 建议的默认策略：**同 ABI 栈默认 in-process；preflight 失败或显式请求时使用 helper；不要把 in-process 当作“系统 ROOT 任意切换都可用”的承诺。** X06 已证明固定宿主 + 6.40 plain 会失败，这不是调整 loader 代码能消除的（详见 §7.2–§7.3）。

### 4.4 以 Fit 为例：旧链路与新链路

> 这一节把“主程序去 ROOT”映射到现有 Fit 调用链上。用户视角的旧链路可简写为
> `ConfigParams(ConfigParser) → DecayInfo → Runtime → Analysis → result.root`；
> 代码中 Runtime 的 `RuntimeSpec/ResolvedRuntimeSpec/FitExecutionPlan/AmplitudeRuntime`
> 与 `EventData` 的装配在 `analysis::initialize()` 内完成，下面按装配顺序展开。

#### 4.4.1 旧链路（当前代码；主扩展直接链 ROOT）

```text
config.yml
  → ConfigParser（ConfigParams：配置/参数）
  → DecayInfo（静态模型、ParameterPlan）
  → analysis::initialize()
        ├─ 读 data / phsp / bkg / *_weights
        │    DataReader → TFile/TTree/TLorentzVector
        │    readWeightValuesFromFile → TTree（double）
        ├─ EventData（host：四动量/权重/Σw/resident 布局）
        ├─ RuntimeSpec → ResolvedRuntimeSpec → FitExecutionPlan
        │    → RuntimeBuilder/AmplitudeRuntime（模型展开、常驻 A）
        └─ AnalysisState（θ/A/Gram）
  → Fit（getNLL/getHessian/…；数值计算）
  → writeResult(...)
        ├─ ResultBuilder/MatrixIntegrator/MatrixErrors → FitResult（host）
        │    （当前 ResultBuilder 内临时创建 TH1F/TH2F；RootResultWriter 直接建 ROOT 对象）
        └─ RootResultWriter：TFile/TTree/TH1F/TH2F/TMatrixD/TObjString
             → result.root
```

- 旧主扩展 `_cpu.so`/`_cuda.so` 同时承载数值核与全部 ROOT 代码：`setup.py` 注入 `root-config --incdir/--libdir/--libs`，公共头/`.cu` 直接 include ROOT。
- 外围同样直接依赖 ROOT：`BatchIntegrals`（entries）、`DataReader`（ROOT 四动量/权重）、`EventWriter`（`mc`）、`TGenPhaseSpaceSource`（`TGenPhaseSpace`/`TRandom3`）、`RootResultWriter`（全部结果对象）。
- 即使输入是 `.dat`，主扩展仍链接 ROOT，且 `writeResult` 仍要写 `.root`。

#### 4.4.2 新链路（rootio 化后的 Fit）

```text
config.yml
  → ConfigParser → DecayInfo → RuntimeSpec/FitExecutionPlan/AmplitudeRuntime
        │                       （不变；纯 host/CUDA，无 ROOT）
        ▼
  analysis（主扩展 _cpu/_cuda：无 ROOT include、无 ROOT DT_NEEDED）
        ├─ 输入 .dat：DataReader 纯 host（不触发 rootio）
        ├─ 输入 .root：DataReader → rootio::Reader ── C ABI ──► rootio.so
        │               （四动量、权重、entries 同一边界）
        ├─ Fit：AnalysisState/AmplitudeRuntime（不变）→ FitResult
        │       （host：FitPlot/矩阵/树数组/legends；float 量化见 §6.2）
        ├─ writeResult：RootResultWriter（host 编码，无 TFile）
        │     → rootio::ResultWriter ── C ABI ──► rootio.so ──► result.root
        ├─ writeInterfResult / writeMC / ToyMC.write(.root)
        │     → rootio_result_saved_weight / rootio_write_mc_events
        └─ TGenPhaseSpaceSource → rootio_tgen ── C ABI ──► rootio.so
  rootio 运行期（无 ROOT）：rootio_runtime（构建/缓存/preflight）+ ensure_bound()
        ├─ in-process：主进程 dlopen rootio.so（同 ABI 栈，一进程一套 ROOT）
        └─ helper：干净目标 ROOT 的常驻 helper；主进程不加载 ROOT，RPC 传句柄/批量数组
```

- **不变的部分**：`ConfigParser → DecayInfo → RuntimeSpec/FitExecutionPlan/AmplitudeRuntime → analysis` 及 Fit 数值路径不变；`FitResult` 仍是 host-only 数据契约。
- **变化的部分**：`analysis` 不再 include/链接 ROOT；输入/输出的 ROOT 操作由 rootio C ABI 承担；结果 schema 不变。
- **Fit 的读写边界**：
  - 读：`.dat` 输入（且权重为常数/`.dat`）不触发 rootio；`.root` 数据/phsp/bkg/权重在 `analysis::initialize()` 或 `BatchIntegrals` 读取时触发。
  - 写：`writeResult`/`writeInterfResult` 无论输入是 `.dat` 还是 `.root`，都会写 `.root`，因此在 writer 打开结果文件前触发 rootio。
  - MC：`writeMC`/`ToyMC.write` 写 `.root` 时走 rootio；写 `.dat` 不触发；`TGenPhaseSpaceSource` 构造/采样走 `rootio_tgen`。
  - 纯数值 API（`getNLL`/`getHessian`/`getFitFractions` 等）不触发 rootio。
- **Float 量化/2D 布局**仍由 host 保持（§6.2）；`RootResultWriter` 只做 host 编码与 rootio 调用；rootio 不做分 bin/归一化。
- **In-process vs helper**：输出 schema 相同；in-process 由主进程内 rootio 写文件；helper 把 `FitResult` 数组/参数传到干净 helper 进程，由 helper 内 rootio 写同一 `result.root`（reader/tgen 同样在 helper）。`ensure_bound()` 只在真正进入上述 ROOT 分支时触发。

旧/新链路逐层对照：

| Fit 阶段 | 旧链路 | 新链路 |
|---|---|---|
| 配置/模型 | `ConfigParser` → `DecayInfo` | 不变 |
| Runtime | `RuntimeSpec` → `FitExecutionPlan` → `AmplitudeRuntime` | 不变（主扩展无 ROOT） |
| 输入 | `DataReader`/`BatchIntegrals` 直接 `TFile/TTree` | `rootio::Reader`；`.dat` 输入旁路 |
| Fit | `AnalysisState`/`AmplitudeRuntime` | 不变 |
| 结果组装 | `FitResult` + 临时 `TH1F/TH2F` | `FitResult`（host；逐卡 float→`FitPlot`，§6.2） |
| 写出 | `RootResultWriter` 直接建 ROOT 对象 | `RootResultWriter` host 编码 → `rootio_result` |
| 主扩展 | 含 ROOT include/DT_NEEDED | 无 ROOT；loader/backend 负责 rootio |

触发时机速查（Fit 场景）：

| 调用 | 输入 `.dat` | 输入 `.root` | 触发点 |
|---|---|---|---|
| `ctpwa.analysis(config)` | 读入不触发（权重非 ROOT 时） | `analysis::initialize()` 读数据时触发 | 输入 |
| `getNLL`/`getHessian`… | 不触发 | 不触发 | — |
| `writeResult` | 写出 `.root` 时触发 | 写出 `.root` 时触发 | 输出 |
| `writeInterfResult` | 输出触发 | 输出触发 | 输出 |
| `writeMC`/`ToyMC.write` | `.dat` 不触发；`.root` 触发 | 同左 | 输出 |
| `TGenPhaseSpaceSource` | 构造/采样触发 | 构造/采样触发 | tgen |

> 因此“纯 `.dat` 路径绝不触发 rootio”只适用于**没有任何 `.root` 读写/tgen** 的流程；
> 对 Fit 而言，`.dat` 输入只是省掉读入侧 rootio，`writeResult` 仍会在写出侧触发。

---

## 5. rootio.so v2 ABI 设计

> 以下为接口设计草案（命名/参数可在评审后微调，但 ABI 结构、所有权、错误模型、schema 语义应固定）。实现语言仍为 C++，导出 `extern "C"`。

### 5.1 设计原则

- **句柄化**：一次打开文件/TTree/结果文件/相空间源，后续复用，避免重复打开和取地址；句柄均为不透明指针。
- **只传 POD/缓冲区**：不跨边界传 `std::string`、`std::vector`、异常、ROOT 类型；字符串用 `const char*`/`char*` + 长度，数组用 `double*`/`int64_t*` + 长度。
- **调用方拥有内存**：输入/输出数组由调用方分配；rootio 不返回需 `free` 的内部指针（除错误字符串写入调用方缓冲）；句柄由 rootio 分配并由 `*_close`/`*_destroy` 释放。
- **错误模型统一**：
  ```c
  int rc = rootio_...(...);
  // 0 = 成功；负值为错误码；err/errcap 写入 NUL 结尾错误文本（可截断）。
  ```
  错误码建议：
  ```c
  enum {
      ROOTIO_OK = 0,
      ROOTIO_EINVAL = -1,       // 参数/布局非法
      ROOTIO_EIO = -2,          // 文件/ROOT I/O 失败
      ROOTIO_ENOTFOUND = -3,    // 文件/树/分支/对象不存在
      ROOTIO_ETYPE = -4,        // 分支/类型不匹配
      ROOTIO_EWRITE = -5,       // 写文件/对象失败
      ROOTIO_ERUNTIME = -6,     // 其他运行期错误（含内部异常转译）
      ROOTIO_EABI = -7          // ABI/版本/已加载 ROOT 冲突
  };
  ```
  全部 `extern "C"` 函数内部 `try/catch (...)`；错误信息由 rootio 填写，不跨边界抛异常。
- **ABI 版本**：导出 `rootio_abi_version()`（如 `"rootio-abi/2.0"`）和 `rootio_abi_major()`；C++ facade 只接受已知主版本，cache key 包含 ABI 标识。rootio 升级接口必须 bump ABI 并重编缓存。
- **线程与进程约束**：
  - ROOT 的 `gROOT`/Cling/TFile/TTree 不保证线程安全；建议 rootio 只在主线程使用，单进程一次初始化。
  - 同一句柄不得跨线程并发调用；不同句柄是否可并行由实现明确限制（建议第一版禁止并行调用，文档写清楚）。
  - **防御性串行化**：rootio 导出函数入口内部统一加进程级互斥锁（如 `std::recursive_mutex`）串行化对 `gROOT`/`gDirectory`/Cling/`gRandom` 等全局状态的访问（避免内部回调重入死锁），保证即便宿主误从多线程调用也不会损坏 ROOT 全局状态；接口契约层仍声明第一版不提供并行吞吐。
  - `rootio_tgen` 的 `gRandom` 是进程全局；第一版非线程安全，同进程多 source 不并行。
- **单位/布局**：
  - 四动量固定 `(E, px, py, pz)`，float64。
  - 树读取多分支输出布局 `[event][branch][4]`；单 double 输出 `[event]`。
  - 矩阵行主序 `[row][col]`。
  - 直方图 2D 内容 `[x][y]`，`y` 变化最快（与现有 `FitPlot` 和 `RootResultWriter` 一致）。
  - saved_weight 的分波/干涉对布局沿用现有 p-major/q-major，见 §5.5。

### 5.2 版本、健康检查与句柄生命周期

```c
const char* rootio_abi_version(void);          // "rootio-abi/2.0"
int         rootio_abi_major(void);            // 2
const char* rootio_root_build_version(void);   // 编译时 ROOT 版本
const char* rootio_runtime_root_version(void); // 运行时 gROOT 版本
int rootio_runtime_libcore_path(char* out, size_t cap,
                                char* err, size_t errcap);
int rootio_check(char* err, size_t errcap);    // 显式触发 TROOT/Cling 初始化并自检
```

- `rootio_check` 用于在正式 I/O 前确认目标 ROOT/Cling 能初始化；成功后可缓存结果。
- 版本/ABI/路径错误由 C++ facade 转成明确 `std::runtime_error`。
- `rootio_check` 不应隐式改变 host 的库栈；环境准备由 loader 在 `dlopen` 前完成。

### 5.3 输入读取 API（`rootio_reader`）

```c
typedef struct rootio_reader rootio_reader;

// path 由 C++ facade 在进入 rootio 前规范化为绝对路径。
int rootio_reader_open(const char* path, const char* tree,
                       rootio_reader** out,
                       char* err, size_t errcap);
int rootio_reader_entries(rootio_reader* r, int64_t* out_entries,
                          char* err, size_t errcap);

// 从 TTree 批量读取 n_branches 个 TLorentzVector 分支。
// branches[i] 为分支名；out 布局 [event][branch][4]，顺序 (E,px,py,pz)。
// offset/count 为事件范围；count 必须 >= 0 且 <= entries - offset（由调用方按 entries 截断）。
int rootio_reader_read_tlv_block(rootio_reader* r,
                                 const char* const* branches, int n_branches,
                                 int64_t offset, int64_t count,
                                 double* out,
                                 char* err, size_t errcap);

// 读取一个数值分支并输出为 double（用于权重）。
// 实现建议按 TLeaf 数值类型（Double_t/Float_t/Int_t 等）读取转换，兼容 Float_t 权重分支；
// 不要照搬原型 v1 的 GetTypeName()=="double" 硬拦截导致 Float_t 权重被拒，也不要裸用 double*
// SetBranchAddress 去接 Float_t leaf（地址尺寸不匹配有风险）。
int rootio_reader_read_double(rootio_reader* r, const char* branch,
                              int64_t offset, int64_t count, double* out,
                              char* err, size_t errcap);

// 指针的指针形式实现幂等关闭：内部关闭资源、释放句柄并把 *r 置 NULL；
// 传 NULL 或 *r == NULL 均为安全 no-op，杜绝“显式 close 后析构再 close”的 double-free。
void rootio_reader_close(rootio_reader** r);
```

映射现有行为：
- `DataReader` 的 `fileinfo` 语义、分支名覆盖（以参数 2 `particleNames` 即 `data_order` 为默认分支列表和行 stride，参数 3 `particlelists` 决定返回 map 键与初态合成，见 §3 补充观察）、`offset`/`nEvents` 截断、初始粒子动量合成都放在 C++ `DataReader` 层；rootio 只负责按请求读分支。`fileinfo` 越界 off-by-one 在迁移前独立 commit 修复（见 §3）。
- **reader 句柄跨分块复用**：`BatchIntegrals` 按 `batch_size` 循环调用 `readMomentaFromDat`（`BatchIntegrals.cu:222-227`）时，应在 C++ `DataReader` 层按 `(path, tree)` 缓存/复用打开的 `rootio_reader` 句柄（避免每个 batch 重新 `TFile::Open`），并在读取 `double` 权重与 `TLorentzVector` 分支之间正确重置分支地址/状态（`SetBranchStatus("*", 0)` + 按需开启）。
- `BatchIntegrals` 的 `entries` 计数走 `rootio_reader_entries`（或便捷函数 `rootio_tree_entries(path, tree)`），并与 C++ 层的四动量/权重读取共享 `rootio_reader`。
- **错误行为按调用点保持现状**（不一刀切全改成抛异常）：
  - `BatchIntegrals` 直接打开 TTree 失败/缺树时原本抛 `TORCH_CHECK`（`BatchIntegrals.cu:66-71`）→ facade/rootio 返回 `ROOTIO_EIO`/`ROOTIO_ENOTFOUND` 后仍映射为抛异常；
  - 权重读取长度不等于 `total_events` 时由 `BatchIntegrals.cu:97` 的 `TORCH_CHECK` 抛异常；
  - `readMomentaFromDat` 原本打不开文件/树时是打印 `cerr` 并返回已读部分/预置空 vector 的 map（不抛异常，见 `DataReader.h:27` 与实现）→ `DataReader` 包装层应保留该非抛异常返回约定（除非单独 PR 明确升级行为并同步测试），不要因 facade 默认把错误码转成 `std::runtime_error` 而改变上层控制流。
- 类型错误（分支不是 `TLorentzVector`/非数值叶）返回 `ROOTIO_ETYPE`；C++ `DataReader` 层按上述调用点约定转译。
- 多分支一次调用避免逐分支重复 `GetEntry`；若调用方希望逐分支读，可用多次 `read_*`，但应保持同一 reader 的 entries 语义。

### 5.4 事件写出 API（`mc` 树）

```c
// 写 TTree（通常 name="mc", title="ctpwa DIYMC phase-space sample"）。
// branches[i] 为末态分支名；momenta 布局 [event][branch][4] (E,px,py,pz)。
// weights 为 NULL 则不写 weight 分支；非 NULL 时写 [n_events] double。
int rootio_write_mc_events(const char* path,
                           const char* tree_name, const char* tree_title,
                           const char* const* branches, int n_branches,
                           int64_t n_events, const double* momenta,
                           const double* weights,
                           char* err, size_t errcap);
```

- 保留现有 `EventWriter` 的 `.dat` 路径（纯 C++ host，不进 rootio）；`.root` 路径统一委托 rootio。
- 分支顺序必须等于 `final_state_order`；每个末态写 `TLorentzVector` 分支；可选 `weight/D`。
- `n_events == 0` 仍创建空树/文件（保持现有行为）；非法 shape/非有限值检查由 host 先做，rootio 再做轻量校验。
- 写入 `.root` 时若目标文件无法打开/目录不存在，返回错误；C++ 层抛 `std::runtime_error`（与现有一致）。

### 5.5 结果文件 API（`rootio_result`）

```c
typedef struct rootio_result rootio_result;

typedef struct rootio_saved_weight {
    uint32_t struct_size;          // = sizeof(rootio_saved_weight)，便于 ABI 演进
    uint32_t flags;                // 备用，0：按字段存在性决定写哪些分支
    const char* tree_title;        // "fitting result weights" / "interference shapes per event"
    int64_t n_events;
    const double* total_weight;    // [n_events]，已按现有语义算好
    int n_partials;
    const char* const* partial_branch_names; // [n_partials] 完整 partial 分支名（由 host 拼好，rootio 不改名）
    const double* partials;           // [n_partials][n_events]，p-major
    int n_pairs;
    const char* const* pair_branch_names; // [n_pairs] 完整干涉对分支名，或 NULL
    const double* pair_weights;       // [n_pairs][n_events]，q-major 或 NULL
    int n_mom;
    const char* const* mom_names;     // [n_mom]
    const double* momenta;            // [n_events][n_mom][4]，event-major
} rootio_saved_weight;

int rootio_result_open(const char* path, rootio_result** out,
                       char* err, size_t errcap);
// 幂等 close + 释放并置 *f = NULL（重复调用安全；错误码用于显式 close 时上报 flush/写盘失败）。
int rootio_result_close(rootio_result** f, char* err, size_t errcap);

int rootio_result_write_legends(rootio_result* f,
                                const char* const* legends, int n_legends,
                                char* err, size_t errcap);

int rootio_result_write_saved_weight(rootio_result* f,
                                     const rootio_saved_weight* sw,
                                     char* err, size_t errcap);

int rootio_result_write_axis_labels(rootio_result* f,
                                    const char* dir,
                                    const char* xlabel, const char* ylabel,
                                    char* err, size_t errcap);

int rootio_result_write_hist1(rootio_result* f,
                              const char* dir, const char* name,
                              int nbins, double lo, double hi,
                              const double* contents,
                              char* err, size_t errcap);

// contents 布局与 FitPlot 一致：索引 k = ix * ny + iy（iy 变化最快），
// 不是 TH2F 内部线性 fArray 布局，也不是 [iy * nx + ix]；rootio 内循环 h2->SetBinContent(ix+1, iy+1, contents[ix*ny+iy])。
int rootio_result_write_hist2(rootio_result* f,
                              const char* dir, const char* name,
                              int nx, double lox, double hix,
                              int ny, double loy, double hiy,
                              const double* contents_row_major,
                              char* err, size_t errcap);

int rootio_result_write_matrix(rootio_result* f,
                               const char* name, int n,
                               const double* values_row_major,
                               char* err, size_t errcap);

int rootio_result_write_integrals(rootio_result* f,
                                  double N_rec, double W_rec,
                                  double N_gen, double W_gen,
                                  int n_partials,
                                  char* err, size_t errcap);
```

语义与约束：

- **句柄/结构体安全**：`rootio_result_open` 与所有文件路径在 C++ facade 进入 rootio 前转换为**绝对路径**（`std::filesystem::absolute` 规范化，避免主进程 `chdir` 或 helper 工作目录差异导致读写错文件）。rootio 读取 `sw` 前必须校验 `sw != nullptr && sw->struct_size >= sizeof(rootio_saved_weight)`，不满足返回 `ROOTIO_EINVAL`，防止 ABI 演进时越界读尾部字段。
- **目录上下文隔离（`gDirectory` 保护）**：每个 `rootio_result_write_*` 函数入口用 RAII 保存当前 `gDirectory`，显式调用 `f` 对应 `TFile->cd()`（写子目录对象时先 `dir->cd()`；**`new TTree(...)` 之前也必须显式切到目标目录**，因为 TTree 在构造时绑定 `gDirectory`——现有 `writeLegends`/`writeSavedWeight`/`writeInterfWeights` 靠调用顺序碰巧停在根目录，在 PyROOT 同进程共存场景下不安全），写完后恢复先前的 `gDirectory`。不得把对象写进调用方/PyROOT 碰巧打开的目录。
- **legends**：写 TTree `legends`，title `Amplitude Legends`，单分支 `legend`，类型为 `std::vector<std::string>`（与当前 `TTree::Branch("legend", &std::vector<std::string>)` 产物兼容）。rootio 内部自行持有临时 vector 直到 Fill/Write 完成；传入的 `legends` 在调用期间有效即可。
- **saved_weight**：两种现有变体统一由该函数表达：
  - 分支命名规则由 host（`RootResultWriter`）决定并生成完整名字传入（符合 §4.2“rootio 不做业务命名”）：变体 A 的 `partial_branch_names[p]` 传 `"weight_" + std::to_string(p)`，变体 B 传 `"weight_" + partial_names[p]`；`pair_branch_names` 直接传现有 `pair_names[q]`。
  - `writeSavedWeight`（变体 A）：`pair_branch_names==NULL`、`pair_weights==NULL`，title=`fitting result weights`，分支顺序 `totalweight`、`partial_branch_names[0..P-1]`、每个 mom 的 `_px/_py/_pz/_E`；
  - `writeInterfWeights`（变体 B）：title=`interference shapes per event`，分支顺序 `totalweight`、`partial_branch_names[0..P-1]`、`pair_branch_names[0..n_pairs-1]`、mom 的 `_px/_py/_pz/_E`。
  - 分支名、顺序、叶类型必须与旧文件一致；`totalweight` 与各权重分支为 double leaf（`/D`），mom 四个分量为 double 分支（现有 `Branch((nm+"_px").c_str(), &mom_vals[...])` 默认即 `/D`）。
  - 数值归一化（`total/phsp_integral*data_integral`、`partial*norm_factor`、`pair*norm_factor`）由 CTPWA host（`RootResultWriter`）算好再传入；rootio 不改变数值。
- **直方图**：`write_hist1/2` 在目录 `dir` 下写 `TH1F`/`TH2F`（float bin，与现有 `TH1F`/`TH2F` schema 一致，不改成 `TH1D`/`TH2D`），title 保持空（`""`），bin 范围 `(lo, hi)` / `(lo_x, hi_x, lo_y, hi_y)` 与现有 `FitPlot` 字段一致；rootio 只按索引写 `SetBinContent`（`TH1F`/`TH2F` 会自动做最终 float 转换），不需要也不调用 `SetBins`（尺寸已由构造参数设定）。`axis_labels` 无条件写 `TObjString` `xlabel`/`ylabel` 两个对象，**是否调用由 host 决定**（`RootResultWriter::writePlotTitles` 仅在 `display.size() >= 2` 时调用）。`hdata`/`hbkg`/`hfit`/`h_<partial>` 的命名和写入顺序由 `RootResultWriter` 调用决定（`partial_names` 在 `ResultBuilder` 中已做过 `sanitizeROOTName`，保持现状即可）。
- **矩阵**：`write_matrix` 写顶层 `TMatrixD`（行主序），用于 `interference_rec`/`interference_gen`/`interference_*_err` 等；调用方负责先把 `diag/off` 归一化/对称展开成完整 `n×n` 矩阵。
- **integrals**：写 TTree `integrals`，title 精确为 `"sum of weights and coherent totals of the interference matrices"`，分支名/类型/顺序与现有完全一致（`N_rec/D`、`W_rec/D`、`N_gen/D`、`W_gen/D`、`npartials/I`），1 条 entry；`result.integrals.present` 判断由 host 做。
- **对象名/目录**：rootio 接收已 `sanitizeROOTName` 的名字；是否进一步校验由实现决定，但不得静默改名，以免 schema 漂移。
- **文件生命周期**：`rootio_result_open` 以 `RECREATE` 语义创建文件；`rootio_result_close` 负责 flush/close、释放句柄并置 `*f = NULL`（幂等，返回关闭阶段的错误码）。C++ facade 用 RAII 包装：显式 `close()` 在失败时抛 `std::runtime_error`，析构调用幂等 `rootio_result_close` 并吞掉异常（绝不抛出析构），任何路径都不会重复 close 同一已释放指针。
- **写入 option（逐类固定，保持与现行代码一致）**：
  - `TH1F`/`TH2F` 与 `xlabel`/`ylabel`（`TObjString`）：使用 `TObject::kOverwrite`（对应 `RootResultWriter.cu:149, 261-262`）；
  - `TTree`（`legends`/`saved_weight`/`integrals`）与 `TMatrixD`：使用与现行一致的默认 `Write()` / `Write(name.c_str())`（默认 option `""`，ROOT 默认 cycle 语义，对应 `RootResultWriter.cu:48, 103, 130, 297, 316, 333`）；**不要图省事全部改成 `kOverwrite`**；
  - 上层 `RootResultWriter` 对同一对象只调用一次，并保持 `AnalysisWrite` 现有调用各 `write_*` 的先后顺序不变（ROOT 目录 key 列表顺序与创建/写入顺序相关，部分脚本按 key 列表遍历）。测试覆盖重复调用的行为约定。

### 5.6 `TGenPhaseSpace` 句柄 API（`rootio_tgen`）

```c
typedef struct rootio_tgen rootio_tgen;

int rootio_tgen_create(double mother_mass,
                       const double* daughter_masses, int n_daughters,
                       uint64_t seed,
                       rootio_tgen** out,
                       char* err, size_t errcap);

int rootio_tgen_set_seed(rootio_tgen* h, uint64_t seed,
                         char* err, size_t errcap);
int rootio_tgen_weight_max(rootio_tgen* h, double* out_max,
                           char* err, size_t errcap);

// 生成 n_events 个候选；momenta [n_events][n_daughters][4] (E,px,py,pz)；
// base_weights [n_events]（TGenPhaseSpace 的 proposal 权重，不可丢弃）；
// trials 返回本次消耗的 Generate 次数（当前实现为 n_events）。
int rootio_tgen_generate(rootio_tgen* h, int64_t n_events,
                         double* out_momenta, double* out_base_weights,
                         int64_t* out_trials,
                         char* err, size_t errcap);

// 诊断接口，供 C++/Python 绑定与测试验证 gRandom 恢复语义
int rootio_tgen_diagnostics(const rootio_tgen* h,
                            int* last_swapped, int* last_restored,
                            uint64_t* restore_count,
                            char* err, size_t errcap);

// 释放句柄并把 *h 置 NULL；重复调用安全。
void rootio_tgen_destroy(rootio_tgen** h);
```

必须保持的语义（来自现有 `TGenPhaseSpaceSource` 契约）：

- 仅生成母粒子静止系 `mother_rest`；四动量布局 `(E,px,py,pz)`；
- 2..18 个末态；>18 显式报错；`n_events==0` 合法；
- `weight_max` 返回 **create 时计算并缓存的 `GetWtMax()`**（与 `TGenPhaseSpaceSource.cu:113, 198` 一致，不在 `rootio_tgen_weight_max` 里每次重新查询），create 时同样校验 `wtmax > 0` 且有限、`GetNt() == n_daughters`；`base_weights` 非空且为正（测试断言 `> 0`）、有限，不能丢弃；
- **`seed` 精确映射（不可换常量，否则 `torch.equal` 重放测试全挂）**：`eff_seed = (seed == 0 ? 0x9E3779B97F4A7C15ULL : seed)`，传给 `TRandom3::SetSeed` 时按 ROOT 原型 `UInt_t`（32 位无符号整型）**截断为低 32 位**（因此 `seed=0` 实际种子是 `0x7F4A7C15`，对应 `TGenPhaseSpaceSource.cu:35, 135`）；`set_seed` 后重置该 `TRandom3`，连续 `generate` 跨批次推进同一个 `TRandom3`；
- **`rootio_tgen_generate` 批次流程（对齐 `TGenPhaseSpaceSource.cu:251-306`）**：
  - `n_events == 0`：不 swap `gRandom`、不调用 `SetDecay`/`Generate`，`out_trials = 0`，记录 `last_swapped = 0`、`last_restored = 1`，**`restore_count` 不增加**，直接返回 `ROOTIO_OK`；
  - `n_events > 0`：保存调用方 `gRandom` 指针与 `GetSeed()`，临时把全局 `gRandom` 指向本句柄自有 `TRandom3`（RAII guard）；在 guard 内**先调用一次 `gen->SetDecay(p4, n_daughters, masses)`**（与现行每个非空批次行为一致），再循环 `Generate()` 与 `GetDecay(a)` 填 `(E,px,py,pz)`；`out_trials = n_events`；结束时显式恢复 `gRandom` 并校验指针与调用方 `GetSeed()` 未变；
  - `last_swapped`/`last_restored` 记录本批结果，**无论成功还是异常路径 `restore_count` 都递增 1**（现行 success 与 `catch (...)` 分支都自增），异常路径返回非零错误码且不跨边界抛异常。
- 第一版非线程安全；
- 主程序侧 `TGenPhaseSpaceSource` 保留现有构造/方法/诊断字段，内部改为组合 rootio handle；`mother`/末态顺序/参考系等元数据仍在主程序配置层处理（`Impl` 继续用主程序内部 `PhaseSpaceGenerator` 类解析配置、提供 `motherMass()`/`masses()`/`finalStates()`——注意它与 Python 侧自研 GENBOD 类同名，不要混淆），rootio 只收质量数组与 seed。
- **Helper 模式下的 `gRandom` 诊断语义**：在 helper 子进程模式下，上述 `gRandom` swap/restore 作用于 **helper 进程内**的 `gRandom`（主进程的 `gRandom` 完全不被触碰，天然更安全），`lastGRandomSwapped`/`lastGRandomRestored`/`gRandomRestoreCount` 透传 helper 侧计数；跨批次 `TRandom3` 连续性由常驻 helper 内的句柄状态保证。测试验证“主进程 `gRandom` 未被修改”时，在 helper 模式下天然成立，同时用诊断字段确认 helper 内部确实执行了 swap/restore。

> 备选方案（需评审确认）：把 `tgen` 改为内部 GENBOD，不再支持 ROOT `TGenPhaseSpace` 路径；但会改变现有 `tgen` 语义与可复现结果，默认**不建议**。保持 C ABI 句柄是兼容性最好的方案。

### 5.7 C++ facade（主程序内）

建议新增（不引入 ROOT 头文件）：

```cpp
// include/rootio/RootIO.h
namespace ctpwa::rootio {

struct BuildDescriptor {
    std::string so_path;
    std::string root_prefix;
    std::string root_libdir;
    std::string root_version;
    std::string abi_version;
};

// 由 Python 构建层在首次 ROOT I/O 前调用；完成环境预检、ABI 检查与句柄绑定。
void bind(const BuildDescriptor& desc);

// 惰性自举：未显式 bind 时自动完成构建/加载（Python 回调或子进程 CLI fallback，见 §4.3）。
// 所有 Reader/ResultWriter/TGenPhaseSpace 方法内部在访问 rootio 前自动调用 ensure_bound()，
// 调用方无需手动 bind；只有无任何 ROOT I/O 的路径不触发（Fit 的 writeResult 因写 .root 仍会触发，见 §4.4）。
void ensure_bound();

// 访问入口（纯 C++ STL 类型，绝不依赖 pybind11 / torch 头或符号，方便纯 C++ 测试直接链接）
class Reader { ... };        // open/entries/read_tlv_block/read_double
class ResultWriter { ... };  // open/write_* / close
class TGenPhaseSpace { ... };// create/set_seed/weight_max/generate/diagnostics

}  // namespace ctpwa::rootio
```

- facade 负责：`dlopen`/`dlsym`、ABI 主版本校验、`rootio_check`、错误码→`std::runtime_error` 的映射、RAII 关闭、可选进程门禁（已加载 libCore 检查）。
- facade 全局句柄表（已 `dlsym` 的 C 函数指针表）在 `ensure_bound()` 成功后初始化一次并保持常驻，进程退出时**不主动 `dlclose` 已加载的 rootio**（避免 ROOT/Cling 全局析构顺序崩溃），由 OS 在进程退出回收。
- facade 的所有文件路径参数在传入 rootio C ABI 前统一转为绝对路径；`ResultWriter::close()` 幂等（内部用 rootio 的 `close(&handle)` 置空语义），析构不抛异常。
- `RootResultWriter`（`include/output/RootResultWriter.h`）保留当前公共方法，内部由 `ctpwa::rootio::ResultWriter` 实现；不再出现 `TFile*`。
- `DataReader`/`EventWriter`/`TGenPhaseSpaceSource` 通过 facade 调用；头文件保持纯 C++ 标准库类型。

---

## 6. 主程序改造设计

### 6.1 构建系统

目标 `setup.py` 改造：

- 删除 `get_root_flags()`、`root_flags` 及其在 include_dirs/library_dirs/libraries 中的引用；`ROOTSYS`、`root-config` 不再是构建前提。
- `_cpu.so`/`_cuda.so` 只链接 torch/CUDA/yaml-cpp（现有非 ROOT 依赖）。
- 新增纯 host C++ 文件：`src/rootio/RootIO.cpp`（facade；无 ROOT 头）等；不要将 `rootio.cpp` 编译进主扩展，它只由运行期 loader 编译为 `_rootio.so`。
- **打包源码的位置与 wheel 包含规则（必须显式配置 `package_data`）**：当前 `setup.py` 写死 `packages=["ctpwa"]` 且没有 `package_data`，`MANIFEST.in` 对 `ctpwa/` 也只包含 `*.py`（`include/`、`src/` 不在 wheel 的 `ctpwa` 包内）。因此：
  - rootio 源码固定放在包内：`ctpwa/rootio_src/rootio.cpp`、`ctpwa/rootio_src/rootio_abi.h`；
  - `setup.py` 显式添加 `package_data={"ctpwa": ["rootio_src/*.cpp", "rootio_src/*.h"]}`；
  - `MANIFEST.in` 添加 `recursive-include ctpwa/rootio_src *.cpp *.h`（保证 sdist 与 wheel 都有）；
  - `rootio_runtime.py` 放在 `ctpwa/rootio_runtime.py`（`.py` 自动进包）。
- **CI 打包验证**：① `unzip -l dist/ctpwa-*.whl` 断言包含 `ctpwa/rootio_src/rootio.cpp` 与 `rootio_abi.h`；② 将 wheel 安装到干净临时目录后，从 `site-packages/ctpwa/rootio_src/rootio.cpp` 路径现场编译一次并跑通最小读写（防止测试一直误用源码树里的文件）。
- 运行期 `rootio_runtime.py` 负责按目标 ROOT 编译；安装期不要求 ROOT。
- 可选：提供 `CTPWA_ROOTIO_SO`（或等价环境变量）让用户/CI 指定预编译 rootio，绕过现场编译。
- 验收：无 ROOT 的干净构建环境中 `pip wheel`/构建 CPU 扩展成功；`readelf -d` 无 ROOT；`nm -u` 无 ROOT 符号。

### 6.2 纯 host 数据与直方图

保留 `include/output/FitResult.h` 的 host 架构（已经是纯 host 载体），并补充/确认：

- `FitPlot` 继续作为 1D/2D 直方图 bin 数组唯一载体；
- **不新增 CPU 重新分 bin 的 `HistogramAccumulator`、不改任何设备分 bin kernel**：现有 `CalculateObsHist`（`Figure.cu:623-741`）已经在 GPU 上由 `fillHistogramKernel` / `fill2DValuesKernel` 完成分 bin 并得到 `std::vector<double> hb`（设备 bin 宽公式 `(x - x_min) / x_bin_width`、范围外直接忽略均在 kernel 内，不要改成 host 重算）。只需把 `CalculateObsHist` 的输出参数从 `std::vector<TH1F*>&`/`std::vector<TH2F*>&` 换成 host 数组输出（如 `std::vector<std::vector<double>>& out_hb`），**把原本准备 `SetBinContent` 的 `hb` 原样拷贝出来即可**（删掉临时的 `TH1F/TH2F` 创建、`Reset`、`SetBinContent`、`SetBins` 与 `delete`）。
- `Figure.cuh` 删除 ROOT include 与 `TH1F/TH2F` 参数；旧 `CalculateMassHist`/`AngleHist`/`DalitzHist` 当前无源码调用，评审后可删除或改为 host 接口。
- **保留逐卡 `float` 量化与 `FitPlot` 累加映射（决定 A/B 能否逐位一致的关键）**：
  - 旧链路是：每卡 `hb`（double）→ `TH1F/TH2F` 的 `SetBinContent`（**量化为 float**）→ `acc1d/acc2d` 把各卡 `float` 值在 `double` `FitPlot` 中累加（`ResultBuilder.cu:568-579`）→ 乘 `normFactor` → 输出 `TH1F`/`TH2F`（float）。
  - 若去掉中间 `TH1F` 后直接累加 `double` `hb`，多卡结果会与旧基线产生 ~`1e-7` 相对差。因此 `ResultBuilder` 保留现有逐卡循环、`fp.fit` 与 `fp.partials` 在 double 数组上乘 `normFactor` 的顺序，仅把累加语句替换为：
    - 1D：`dst[b] += static_cast<float>(hb[b]);`
    - 2D：`dst[bx * nb_y + by] += static_cast<float>(hb[by * nx + bx]);`（**注意从 `hb` 的 `x` 最快 `[yb*nx+bx]` 映射到 `FitPlot` 的 `y` 最快 `[bx*nb_y+by]`**，`Figure.cu:729-732` 的 `hb` 是 `hb[yb*x_bins+xb]`，直接顺序拷贝会把 2D 图 X/Y 转置）。
  - 用上述公式后，`FitPlot` 与旧实现 A/B 可做到**逐位一致（误差 0.0）**；最终文件 bin 仍由 rootio 写 `TH1F`/`TH2F`（float），schema 不变。
- 顺带清理 `ResultBuilder.cu:633-674` 中已不写入结果的遗留 `obs1d_bkg`/`obs2d_bkg` 临时对象与 `else if (obs2d_bkg[j]) ...` 死分支（只删死代码，不动 `acc1d/acc2d` 到 `fp.bkg` 的累加）。
- `RootResultWriter` 负责把 `FitPlot`/矩阵/树数组编码为 rootio 写入请求；归一化/缩放保持当前公式与调用顺序。

### 6.3 模块改造清单

| 模块 | 改造动作 | 验收 |
|---|---|---|
| `DataReader` | 用 `rootio::Reader` 替换 `TFile/TTree/TLorentzVector`；保留 `.dat` 路径；保留实现中参数 2/参数 3 的真实角色（§3 补充观察）与初始粒子动量合成、按分块复用 reader 句柄；`fileinfo` 越界修复独立前置 commit；错误返回/异常策略按 §5.3 调用点映射 | ROOT 输入读取与旧实现逐位一致；分支覆盖、offset/count、空树、缺分支、错误权重测试 |
| `BatchIntegrals` | 直接 TFile/TTree 的 entries 计数改用 reader entries；同时验证经 `DataReader` 迁移的分块四动量与权重读取；保留现有 `TORCH_CHECK` 校验（缺树/权重长度不一致抛异常） | 事件数、权重长度检查与旧实现一致；空 ROOT 文件/错误树/权重数不符行为明确 |
| `EventWriter` | `.root` 走 `rootio_write_mc_events`；`.dat` 保持；校验与错误文案兼容 | `mc` 树分支名/类型/顺序/权重与旧一致；toymc/writeMC 测试更新 |
| `ResultBuilder` / `Figure.cu` / `Figure.cuh` | 去掉 `TH1F/TH2F` 与 ROOT include；host bin 累加；保留多 GPU 归并顺序 | golden 直方图 bin 与旧一致；无 ROOT 编译通过 |
| `RootResultWriter` | 保留方法签名；移除 `TFile`/`file()`；内部改 rootio facade（close 幂等）；保留 host 编码/归一化/干涉矩阵对称展开 | `test_result_writer`（无 ROOT 链接的纯 C++ 测试）+ Python/uproot/PyROOT 读回；schema/value 与旧一致 |
| `AnalysisWrite` | 继续只组装 `FitResult` + 调 `RootResultWriter`；异常路径/RAII；错误信息；过渡期兼容 `writeInterfResult` | `writeResult`/`writeInterfResult` CPU/GPU 回归；输出 schema；失败注入 |
| `TGenPhaseSpaceSource` | `Impl` 改为 rootio_tgen handle；保留构造、`setSeed`、`next`、`weightMax`、诊断接口 | 与旧 `TGenPhaseSpace` 结果/种子/批量序列/gRandom 诊断一致；18 末态/错误路径 |
| `ToyMC` / `ToyMCBindings` | 验证通过新 source/EventWriter 的工作；无需改 Python 公共 API；更新 help/文案 | `toymc`、`writeMC`、`tgen` Python 测试通过 |
| `Analysis.h`/公共头 | 删除 ROOT include；确保公共头只含标准库/纯 host 类型；`RootResultWriter.h` 无 `TFile` | 静态契约/头文件无 ROOT token；无 ROOT 构建通过 |
| `main.cu`/文档 | 更新关于 ROOT I/O、rootio 可用性、错误提示的文字；必要时加 `rootio_info()` 诊断接口 | CLI 帮助/README/doc 与行为一致 |

### 6.4 过渡策略

为避免一次性大爆炸，建议按阶段切换，但注意双栈窗口：

1. 在现有主扩展仍链接 ROOT 的阶段，新增 rootio v2 与 facade，先用独立测试程序/隐藏入口验证 rootio 输出与原 writer 一致；此时**必须保证 rootio 目标 ROOT 与主扩展链接的 ROOT 是同一版本/同一库栈**，避免同进程两个 libCore。
   - 对比测试拆成**跨进程比对**：旧 writer（主扩展内）与新 writer（rootio）分别在不同进程或先后生成文件，用 `uproot`/PyROOT 读取比对；新建的纯 C++ `RootResultWriter` 单测（改造后的 `test_result_writer`）**自身不再链接任何 ROOT 库**（从 `tests/cpu_backend/build_and_run.sh` 删掉 `$(root-config --libs)` 与 `-lCore/-lRIO/...`），测试读回通过 `uproot` 子进程或 `ctypes` 调 rootio 完成，使测试进程内天然只有 rootio 一套 ROOT。
2. 迁移 `DataReader`/`BatchIntegrals`（读取侧）后，仍保留 ROOT 链接直到输出/绘图路径全部迁移；逐项跑 CPU/GPU 回归。
3. 迁移 `ResultBuilder`/`Figure`/`RootResultWriter`/`AnalysisWrite`/`EventWriter`/`TGenPhaseSpaceSource`。
4. 最后删除 `setup.py` ROOT flags、删除所有 ROOT include，执行“无 ROOT 构建 + 无 ROOT 运行”验收。
5. 在过渡期可以加静态门禁：不允许新增 ROOT include 到公共头；记录每个模块的迁移状态。

---

## 7. 加载、构建、部署与环境策略

### 7.1 构建/缓存（rootio_runtime）

从原型 `auto_rootio.py` 演进，生产需要补的点：

- **链接库清单与编译期缺库检查（v2 必须更新）**：原型 v1 的 `DEFAULT_LIBS` 是 `("Core", "RIO", "Tree", "Physics")`；v2 新增 `TH1F`/`TH2F`（`libHist`）与 `TMatrixD`（`libMatrix`），必须把链接库基线更新为 **`("Core", "RIO", "Tree", "Hist", "Matrix", "Physics")`**（实现后按 `nm -u` 核对微调），链接参数加 **`-Wl,-z,defs`**，确保缺库在**编译期**失败而非拖到 `dlopen(RTLD_NOW)` 才报 undefined symbol。`--disable-new-dtags,-rpath,<libdir>` 放在链接参数末尾保持 `DT_RPATH`。相应更新 `L03` 的直接 `DT_NEEDED` 断言（允许 `libHist`/`libMatrix` 出现，继续验证 `--as-needed` 未带入未直接使用的 `Imt/MultiProc` 等）。
- **编译/自检时间预算**：v2 单 TU 包含 `Hist/Matrix/TGenPhaseSpace` 等头后，现场冷编译预计 **3–6 秒**、峰值内存约数百 MB（不再是原型 v1 的 ~1.6s），首次自检含 Cling 初始化约再加 0.3–1 秒。CI 与集群作业超时阈值按此量级设置，避免把正常编译时间误判为卡死。
- 缓存 key：
  - ABI 版本（`rootio-abi/2`）、rootio.cpp/hash、编译器版本、`root-config --version`、prefix/incdir/libdir realpath、cflags、链接库列表；
  - **新增**：目标 `libCore` build-id（或 `RVersion.hxx`/`RVersion.h` 内容 hash + libCore 文件 hash/stat），用于捕获“同版本号、同路径、同 cflags 的原地补丁”；这是评审指出的现有 key 缺口。
- 锁与自检：
  - 编译/发布仍需 `flock` + 临时文件 + `os.replace`；
  - 暖缓存自检移出排他锁（锁内只核对 key/元数据/文件完整性；锁外只读 `dlopen` 无需互斥），并在每进程内 memoize，避免每次 `ensure_rootio` 或每次构造 `analysis` 都 spawn 子进程。
  - **自检失败后的双重检查重建（double-checked locking）**：锁外自检失败时去抢写锁；**抢到写锁后先重新读取 `build.json` 的构建标识（如 `build_id`/`created_at`/内容 hash），若已被其他进程修好则直接采用新缓存，绝不重复删除重编**；只有确认仍是原来的坏缓存时才清理并重建一次。防止多作业并发遇到死缓存时在锁内串行重复重编 N 次。
  - 自检在子进程中执行（不影响主进程映射；注意自检环境代表“干净环境可加载”，主进程实际加载前的 `LD_PRELOAD`/已加载库冲突仍由加载门禁在加载前/后检查），覆盖主程序实际需要的初始化（至少 `TROOT`/Cling + 读一个最小树 + `TLorentzVector` 分支），并在失败时清理死缓存。
- 错误：root-config 缺失、缺 TFile.h、编译失败、g++ 缺失、ABI 不匹配、缓存不可写均需明确错误；不要静默 fallback 到其他 ROOT。
- 可复现/可审计：build.json 记录所有 key 输入、编译命令、rootio hash、root 身份、编译耗时；loader 返回这些信息，便于日志记录。

### 7.2 环境与 ABI 门禁

基于 X03/L11/X06/X08/X09 的结论：

1. **一个进程只使用一套 ROOT**。rootio 目标 ROOT 必须与进程内已加载的 ROOT 同版本/同库栈；已加载异版 `libCore`（或 PyROOT 异前缀模块）直接拒绝。
2. **环境收敛必须在 `dlopen`/TROOT 初始化前做**：
   - 设置 `ROOTSYS=目标 prefix`；把目标 libdir 放到 `LD_LIBRARY_PATH` 最前；删除 `ROOT_INCLUDE_PATH`；
   - 机理边界（L11/X08 已验证）：glibc `ld.so` 在进程启动时缓存了 `LD_LIBRARY_PATH`，运行期改环境变量对 `ld.so` 按 `DT_NEEDED`/裸名 `dlopen` 的查找**不生效**；这里设 `LD_LIBRARY_PATH` 起作用是因为 **ROOT 内部的懒加载器（`libCling`/插件路径解析）在运行期动态读取环境变量**。因此它**不能**修复 `libssl/libcrypto/GLIBCXX` 等 `DT_NEEDED` 冲突，也不能保证挡住未启动前设定的 `LD_PRELOAD`。
   - C++ facade 若走 in-process 自举也必须在 `TROOT` 初始化前用 `setenv` 完成等价设置（放在 rootio 初始化入口早期），不能假设 Python 已经设过；需知悉 `setenv` 修改的是**进程全局环境且不自动恢复**，会传递给本进程之后 `subprocess`/SLURM 拉起的子进程（“一进程一套 ROOT”约束的一部分）。若希望完全不污染宿主环境或子进程环境，在作业 wrapper 里 `exec python` 之前设好环境或改用 helper。
3. **Python 侧 lazy PyROOT 门禁**：在绑定 rootio 前检查 `sys.modules` 中的 `ROOT`/`cppyy`/`cppjit` 路径是否属于目标 prefix；异 prefix 直接拒绝（X07）。C++ 独立宿主无法检查 Python modules，需通过文档/入口约束或 helper。
4. **OpenSSL/GLIBCXX 等传递依赖**：
   - rootio 的 `libTree → libNet → libssl/libcrypto` 会拉取目标 ROOT 环境的 OpenSSL；
   - X06 表明固定 CTPWA Python（OpenSSL 3.5）加载 6.40 rootio（libssl 需 OPENSSL_3.6）plain 会失败；先 `import ssl`/`torch` 可让宿主 OpenSSL 3.5 对先映射从而规避，但这依赖 import 顺序，不可作为保证；
   - 因此需要 wrapper/helper 或统一 ABI 栈；precheck 必须检查 `libssl/libcrypto` 的符号版本。
5. **pybind/Python 入口的检查顺序**：
   - 先做 `sys.modules` PyROOT 检查；
   - 再调用构建层 ensure/编译；环境准备；再绑定 C++ facade；最后才允许 C++ 首次 `dlopen`/TROOT 初始化；
   - 如果已经加载异版 ROOT，直接抛错，不尝试“修复”。

### 7.3 部署模式与选择

| 模式 | 适用场景 | 关键要求/风险 | 建议 |
|---|---|---|---|
| **In-process + 同 ABI 栈** | CTPWA conda env 自己提供 ROOT，或系统 ROOT 与宿主库栈 ABI 兼容 | Python 与 ROOT 的 GLIBCXX/OpenSSL 等匹配；环境在加载前设置；一进程一套 ROOT | 开发/CI/匹配环境默认；必须跑 X06 类矩阵和 precheck |
| **Wrapper 前置环境** | 作业 wrapper 可在 `exec python` 前设置环境，且目标 ROOT 与宿主 ABI 兼容 | wrapper 必须正确设置 `LD_LIBRARY_PATH/ROOTSYS`，不能只靠 rootio 运行时修；仍须防 PyROOT 异版 | 集群作业可选；与 in-process 配合；测试用 X09 模式 |
| **Helper 子进程** | 固定 CTPWA Python + 系统 ROOT 的 ABI 不匹配（如 X06 的 OpenSSL 3.5/3.6）、已导入异版 PyROOT、需要强隔离 | 需实现进程协议/共享内存；tgen/RNG 状态、错误与文件句柄都在 helper；增加序列化/复制开销 | **生产兜底/异 ABI 栈推荐**；当 preflight 失败或 `CTPWA_ROOTIO_MODE=helper` 时启用 |
| **预编译 rootio 矩阵** | 计算节点无 g++/ROOT 头文件，无法现场编译 | 需按 root 版本/ABI/编译器维护多个 `_rootio.so`；仍有库 ABI 依赖，不能替代 precheck | 无编译工具链节点的 fallback，和私有 conda ROOT 方案并列评估 |

> 不建议默认假设“系统 ROOT 从 6.40 升到 6.42，CTPWA 现有 conda 宿主无感”；X06 已展示反例。该能力要么通过统一 ABI 栈/私有 ROOT 解决，要么通过 helper 隔离实现。

### 7.4 Helper 子进程协议草案

- **常驻模型（硬性要求）**：每个主进程最多一个**常驻 helper daemon**（所有 `reader`/`result`/`tgen` 句柄以整数 ID 挂在该 helper 的句柄表上）。**严禁**“每次 API 调用起一个短 helper 进程”——那会让多步 writer、reader 句柄与跨批 RNG 状态失效，并把现场编译/自检开销放大到每次调用。
- 启动与孤儿回收：
  - 用 `posix_spawn` 或直接 `fork`+`execve` 立即 `exec` 一个 helper 可执行入口（`ctpwa-rootio-helper` 或 `<python> -m ctpwa.rootio_helper`；避免在已初始化 CUDA 的多线程进程里执行复杂 Python pre-exec 回调）；helper 内构建/加载目标 rootio；
  - **SLURM `SIGKILL` 下不产生孤儿**：helper 主循环同时监听 socket/pipe **EOF（父进程管道写端关闭即退出）**，并在启动早期设置 Linux `prctl(PR_SET_PDEATHSIG, SIGKILL)`（设置后立刻检查 `getppid()` 与启动前记录是否一致，防竞态漏杀）；主进程正常析构/`atexit` 主动发 shutdown 命令并回收子进程；
  - 环境：helper 的 `ROOTSYS`/`LD_LIBRARY_PATH` 由 launcher 在 `exec` 前设置为**干净的目标 ROOT 环境**（不继承宿主进程运行期临时拼装的 `LD_LIBRARY_PATH` 残留，OpenSSL/GLIBCXX 因此走目标 ROOT 自身一致的一套库）。
- 传输：
  - 控制：Unix domain socket / stdin-stdout，用长度前缀 JSON 或 msgpack（命令、参数、错误、句柄 ID）；
  - 批量数据：POSIX shared memory 或 `memfd`/pipe（事件数组、`saved_weight`、直方图/矩阵）；带版本号与字节长度；
  - 句柄：reader/result/tgen 用整数 ID 在 helper 侧维护，主进程释放时发 close/destroy。
- 命令语义对应 §5 的 C ABI（`reader_open/entries/read_*`、`result_open/write_*`、`write_mc`、`tgen_*`）；错误码与错误文本透传。
- **路径与文件系统**：所有文件路径在主进程侧转换为绝对路径后再发给 helper（helper 与主进程同节点共享文件系统视图；跨容器/跨节点挂载视图不同的部署需显式声明不在本协议支持范围）。`writeResult` 的临时文件名（若上层选择临时文件+rename）也要在主进程侧确定绝对路径传给 helper。
- **生命周期与崩溃语义**：主进程退出/异常时关闭 socket，helper 退出并清理自己的临时文件；不要将 TTree/ROOT 对象跨进程传指针。
  - **helper 意外退出/通信断开时**：主进程 facade 立即将后续请求失败为明确的 `RootIOError`（“rootio helper died”，附退出码/stderr 尾部），不做盲目重连后假装句柄还在；
  - **writer 句柄中途断连不可自动续写**：由于文件可能已写了一半，不允许自动新建 helper 续写同一 `TFile`；上层捕获异常后重新执行一次完整的 `writeResult`（它本身从 `FitResult` 全量重算重写，天然幂等重生成）或向用户报错；
  - `reader`/`tgen` 句柄若需重建，必须显式告知用户或按确定语义重新 `open`/`set_seed`（`tgen` 中途换 helper 会丢 RNG 流位置，重建后不得当作连续序列继续使用而不提示）。
- 测试：helper 模式跑与 in-process 相同的 rootio 功能与 schema 回归；确认 X06 的固定宿主 OpenSSL 风险组合通过 helper 成功（helper 用干净目标环境启动，无需宿主 `import ssl` 碰巧先映射）；模拟主进程 `SIGKILL` 验证 helper 不残留；模拟 writer 写到一半 kill helper 验证主进程报错且不损坏输出语义；测量大样本复制/延迟开销。

### 7.5 集群 precheck 与回退

在现有 `cluster_precheck.sh` 基础上增加/确认：

- g++、TFile.h、RVersion.h/RVersion.hxx、root-config、libCore SONAME；
- GLIBCXX 上限 + 目标 `libNet/libssl/libcrypto` 的 `ldd` 与 `OPENSSL_*` 符号需求；
- 宿主 Python 已加载的 `libcrypto`/`libssl` 与目标要求是否兼容（至少记录并要求人工确认）；
- 缓存目录可写性、`flock`、空间；
- 现场编译 rootio 冒烟 + 无 LD_LIBRARY_PATH 下加载；
- 若任一关键项失败：私有 conda 固定 ROOT、预编译 rootio 矩阵或 helper 模式。

---

## 8. 输出 schema 契约与兼容性

这是主程序去 ROOT 后最容易“功能能跑但分析脚本读错”的部分。建议把当前 `RootResultWriter`/`EventWriter` 的输出列为**冻结契约**，新增测试逐项比对。以下为当前实现的契约（实现 rootio v2 时必须保持一致）：

### 8.1 `writeResult` 文件

| 对象 | 类型/结构 | 内容 |
|---|---|---|
| `legends` | TTree，title `Amplitude Legends` | 单分支 `legend`，类型 `std::vector<std::string>`，1 条 entry |
| `saved_weight` | TTree，title `fitting result weights` | 分支：`totalweight`、`weight_0..weight_{P-1}`、每个 mom 的 `<name>_px/<name>_py/<name>_pz/<name>_E`；每 phsp 事件 1 entry |
| `interference_rec` | TMatrixD `P×P`（顶层） | `P_ij / W_rec`，diag 为对角，off 对称 |
| `interference_gen` | TMatrixD `P×P`（顶层） | `T_ij / W_gen`（仅 `have_truth && W_gen>0`） |
| `interference_rec_err` / `interference_gen_err` 及其他 | TMatrixD（顶层，name 由 `FitResult::error_matrices` 给出） | 行主序误差矩阵；空不写 |
| `integrals` | TTree | `N_rec/D`, `W_rec/D`, `N_gen/D`, `W_gen/D`, `npartials/I`，1 条 entry |
| `<plot.name>/hdata`、`/hbkg`、`/hfit` | TH1F 或 TH2F（目录下） | 数据/本底/模型 bin 内容；`hbkg` 仅在 bkg>0 时写 |
| `<plot.name>/h_<partial_name>` | TH1F/TH2F | 分波形状 bin（只写非空 partials）；`partial_names` 在 `ResultBuilder` 中已 `sanitizeROOTName`，writer 直接拼 `"h_" + partial_names[q]`，不二次改名 |
| `<plot.name>/xlabel`、`/ylabel` | TObjString | 仅当 `display.size()>=2` 时写（plot titles） |

### 8.2 `writeInterfResult` / 其他

- `writeInterfResult` 文件：TTree `saved_weight`，title `interference shapes per event`；分支 `totalweight`、`weight_<partial_names>`、`pair_names`、mom 的 `_px/_py/_pz/_E`；与 `writeResult` 的 saved_weight 树同名但不同文件（当前实现）。
- `EventWriter` `.root`：TTree `mc`，title `ctpwa DIYMC phase-space sample`；每个末态一个 `TLorentzVector` 分支（名=`final_state_order`），可选 `weight/D`。
- `.dat` 输出格式保持现有精度/列序。

### 8.3 验证要求

- 用 PyROOT 和 uproot 两种读取器分别检查：顶层对象名、TTree 分支名/顺序/类型、对象类名、目录结构、bin 数/范围/内容、矩阵维度/元素、空值/缺失对象条件。
- **2D 直方图比对方式**：按物理 bin 坐标 `(x=ix+1, y=iy+1)` 调 `GetBinContent(ix+1, iy+1)`（PyROOT）或对应二维坐标索引（uproot）逐格比对，**不要直接拿裸一维扁平缓冲与 `FitPlot` 数组比**（`TH2F` 内部 `fArray` 含 under/overflow 且 `x` 最快，`FitPlot` 是 `y` 最快），否则会产生假失败或漏掉转置错误。
- 对同一份 `FitResult`/输入，比较旧 ROOT-linked writer 与新 rootio writer 的输出数值：
  - **整数/结构/对象名/目录/分支顺序**逐项一致；
  - **直方图 bin 与 `FitPlot`**：在严格保留 §6.2 的“逐卡 `static_cast<float>` 量化 + `FitPlot` double 累加 + `normFactor` 缩放顺序”前提下，要求**逐位一致（误差 0.0）**；若未来评审决定去掉中间 float 量化改为纯 double 累加，需单独立项说明，此时直方图比较容差单独改为 `float` 精度量级（如 `rel ≤ 1e-6`），不得沿用 `1e-12`；
  - **其余非直方图浮点量**（动量、权重、矩阵、误差矩阵、`integrals`）：建议 `≤ 1e-12` 或逐位一致；`tgen` 同 seed 重放测试沿用现有的 `torch.equal` **逐位相等**。
- 任何 schema 变化必须单独版本化/opt-in，不能在默认 `writeResult` 中静默改变；旧脚本与 `tests/` 是硬约束。

---

## 9. 测试与验收计划

### 9.1 测试分层

1. **rootio C ABI 单元测试**（新的测试程序/`tests/rootio/`）：
   - 读：TLV 多分支、double/权重、entries、offset/count、分支名覆盖、空树/缺树/类型错误；
   - 写：mc、legends、saved_weight 两种变体、integrals、hist1/2（含空/多目录/2D 行主序）、matrix、axis labels；
   - tgen：seed=0/固定 seed、跨批 RNG 连续、weightMax、base_weights、18 末态限制、gRandom 诊断；
   - 错误路径：非法参数、无法打开文件、缺对象、写失败、未知 ABI。
2. **C++ 主程序 facade 测试**：
   - 无 ROOT include、无 ROOT 链接、无 `libpython` 链接的主测试二进制（含改造后的 `test_result_writer`）通过 `ensure_bound()` 自动自举（不手动调 `bind`）动态加载 rootio；成功/失败错误类型与上下文；
   - C++ 宿主 wrapper/污染对照（扩展 X09）：正确 env 成功、污染 env 明确 abort/拒绝、无静默混用；
   - Python 入口 `sys.modules` lazy PyROOT 门禁。
3. **输出 schema 回归**：
   - 使用现有 `FitResult`/示例，与旧 `RootResultWriter` 输出逐项比对；PyROOT/uproot 双读；
   - 覆盖 `writeResult`、`writeInterfResult`、`writeMC`/`ToyMC.write`；
   - 覆盖空 bkg、无 truth、无 error、空 partials、2D/1D、多目录。
4. **端到端**：
   - 小样本 CPU/GPU fit → `writeResult` → 读回校验；与旧实现 A/B；
   - ROOT 数据输入、权重（常数/dat/ROOT 分支）、phsp 读取；
   - `toymc`/`tgen` 生成与写出；
   - 失败注入（写失败、缺 rootio、ABI 不匹配、缓存损坏）。
5. **跨版本 / 部署矩阵**（延续原型测试）：
   - 6.40.02 ↔ 6.42.02 文件互读、切换、原地升级、死缓存；
   - X03 全 ROOT 库 maps 强断言；
   - X06 固定 CTPWA Python 宿主矩阵（含 `plain`/`ssl`/`torch`/PyROOT lazy/init）；
   - X07 lazy PyROOT 门禁；
   - X08/L11 环境归因；
   - wrapper/helper 模式下 X06 的风险组合应成功或明确失败（helper 应成功）；
   - 并发冷/暖启动、缓存 key/ABI bump、libCore build-id 变更。
6. **构建/静态门禁**：
   - 无 ROOT 环境构建 `_cpu.so`/`_cuda.so` 成功；
   - `readelf -d` 无 ROOT `DT_NEEDED`；`nm -u` 无 ROOT 符号；
   - 公共头/`src` 无 ROOT include（允许 rootio 目录和测试专用 ROOT 读取工具）；
   - 主 wheel 在 6.40/6.42 环境下 sha256 一致（“主包不随 ROOT 版本重发”）。
7. **集群 precheck**：
   - 登录节点 + 计算节点；g++/头文件、SONAME、GLIBCXX、OpenSSL、flock/缓存、rootio 现场编译/加载；
   - 若失败，按 §7.5 走 fallback。

### 9.2 与现有 L/X 测试的关系

- `tmp/rootio_autobuild` 的 L/X 测试保留为 rootio 原型/loader 验证夹具，迁移到生产测试时可拆成 `tests/rootio/` 下的 C++/Python 测试；核心用例（缓存、并发、死缓存、污染、跨版本、固定宿主、C++ host、lazy PyROOT）都要保留并适配 v2。
- 新增 rootio v2 功能测试必须覆盖本文件 §5/§8 的每个 API/对象；不要只测“能加载”。
- 过渡期同时更新 `tests/cpu_backend/test_result_writer.cpp`、`tests/contracts/test_write_state_static.py`、`tests/contracts/test_architecture.py` 等测试/静态契约，保持“app 不碰 ROOT、writer 只消费 host FitResult”的约束，同时改为允许/要求 rootio facade。

### 9.3 验收门槛（建议写入 PR 检查表）

| 门槛 | 通过条件 |
|---|---|
| 主 wheel 零 ROOT | 无 ROOT 构建环境可编译；`_cpu.so`/`_cuda.so` 无 ROOT DT_NEEDED/undefined 符号；公共头无 ROOT include；相关纯 C++ 测试二进制自身也不链 ROOT |
| wheel 源码打包 | wheel 内包含 `ctpwa/rootio_src/rootio.cpp` 与 `rootio_abi.h`；在干净环境从安装后 wheel 内的源码现场编译成功 |
| 功能覆盖 | 输入/权重/entries/mc/全部结果对象/tgen 均有测试通过 |
| Schema | 旧/新输出对象名、分支、类型、目录、数值逐项一致（PyROOT+uproot） |
| 数值回归 | 小样本 CPU/GPU fit + writeResult 与旧实现 A/B 一致；既有 CPU/GPU 测试不回归 |
| 跨版本 | 6.40.02/6.42.02 互读、切换、原地升级、死缓存均通过 |
| 环境安全 | X03/X06/X07/X08/X09 适配版通过；无静默混用；异版 PyROOT/异版 libCore 被拒绝 |
| 部署 | 固定宿主矩阵结果记录；可用的 wrapper/helper 路径通过；集群 precheck 通过或明确 fallback |
| 文档/接口 | 公开 API 兼容（或明确版本化变更）；help/README/doc 与行为一致 |

---

## 10. 分阶段实施计划（建议）

> 时间为粗略估计，含实现/测试/评审，不含外部等待；可按维护者优先级裁剪。

| 阶段 | 内容 | 主要交付 | 退出条件 | 估计 |
|---|---|---|---|---|
| **P0 设计与契约冻结** | 评审本文档；冻结 ABI v2 与 §8 schema；确认 `TGenPhaseSpace`/helper/in-process 策略；前置独立 commit 修复 `DataReader` `fileinfo` 越界并加单测；新增 `rootio_abi.h` 草案与 facade 骨架 | 设计批准、契约测试清单、`fileinfo` 越界独立修复 commit | 维护者确认接口/模式；schema 冻结 | 2–3 天 |
| **P1 rootio v2 + facade** | 实现 `rootio_reader`/`rootio_result`/`rootio_tgen`/`write_mc`；C++ facade（含 `ensure_bound()` 惰性自举与子进程 CLI fallback）；rootio v2 单元测试（含 README 的 L/X 适配）；链接库更新 `Hist`/`Matrix` 并加 `-z defs`；`package_data` 打包与 wheel 检查；不再使用原型 v1 API | `ctpwa/rootio_src/` 下源码、`rootio_abi.h`、`RootIO.h/.cpp`、`rootio_runtime.py`、测试 | 所有 API 功能/负向测试通过；v2 在真实 6.40/6.42 环境编译/跨版本通过；纯 C++ 无 Python 测试自动自举通过 | 5–8 天 |
| **P2 输入/输出迁移** | `DataReader`（含 reader 句柄跨批复用）/`BatchIntegrals`/`EventWriter` 切 rootio；`RootResultWriter` host 编码+rootio；`AnalysisWrite` 适配；schema 回归 | 迁移代码、golden 测试 | 旧/新输出 schema/数值一致；CPU/GPU 回归；改造后的 `test_result_writer`（不链 ROOT、不链 Python）通过 | 5–8 天 |
| **P3 直方图与 host 解耦** | `Figure.cuh/.cu`/`ResultBuilder` 去 `TH1F/TH2F`（保留 GPU 分 bin kernel，host 侧逐卡 `float` 量化与布局映射）；公共头去 ROOT（tgen 相关除外，见 P4）；旧未用接口清理/改造；`RootResultWriter` 去除 TFile | host bin 输出与累加、契约更新 | 已迁移模块及公共头无 ROOT include/可编译（`TGenPhaseSpaceSource`/`ToyMC` 除外，留待 P4）；直方图 bin 与旧逐位一致 | 4–6 天 |
| **P4 tgen/ToyMC + 环境/部署** | `TGenPhaseSpaceSource` 切 rootio handle；`ToyMC`/bindings 回归；loader 环境收敛、C++ host 门禁、pybind 绑定、helper/wrapper 支持；cache key build-id/自检锁优化 | tgen 迁移、loader/backend、helper 或 wrapper、CI 矩阵 | tgen 语义/测试通过；X06 风险有明确部署路径；C++ host 测试通过 | 5–8 天 |
| **P5 收尾验收** | `setup.py` 删 ROOT；无 ROOT 构建/运行；完整 CPU/GPU pytest + golden；真实小样本 fit/writeResult；集群 precheck；文档 | 可发布候选、验收报告 | **主扩展整体无 ROOT include/编译/链接**；§9.3 全部门槛 | 4–6 天 |

依赖关系：P0 → P1 → P2/P3（P3 部分可并行）→ P4 → P5。注意 `TGenPhaseSpaceSource.cu`/`ToyMCBindings.cu` 在 P4 之前仍含 ROOT 头与 ROOT 符号，**P3 只能要求“已迁移模块和公共头无 ROOT”，主扩展整体零 ROOT 编译/链接的硬门槛必须在 P4 完成后的 P5 验收**。过渡期注意 §6.4 的双栈窗口；P5 前必须完成 ROOT include/link 清理，否则“主包零 ROOT”不成立。

---

## 11. 风险、开放问题与待决策项

1. **默认运行模式（最重要，需维护者决策）**
   - 选项 A：同 ABI 栈 in-process 为默认，helper 为显式 fallback；开发成本低、性能好，但系统 ROOT 不可控时用户必须切换。
   - 选项 B：helper 为生产默认，in-process 作为优化；对系统 ROOT 兼容性最稳，但需先完成 helper 协议/性能验证。
   - 建议先按 A 实施并同时提供 helper；集群 precheck 显示宿主/ROOT OpenSSL 不匹配时，在作业模板中明确采用 helper 或统一 conda ROOT。
2. **loader 放置（v0.2 已给出默认方案，确认是否接受）**：采用 Python 构建层（`rootio_runtime.py`）+ C++ facade 的 `ensure_bound()` 惰性自举：有 Python 回调走回调，无 Python 环境（纯 C++ 测试 `main()`）自动 `fork/exec` 调 `<python> -m ctpwa.rootio_runtime --ensure` CLI 子进程，**不把 detection/build/cache 用 C++ 重写一遍**。待确认：集群环境是否接受纯 C++ 测试在首次需要 ROOT I/O 时拉起一个 Python 子进程做编译/自检（仅首次，非每次 I/O）。
3. **helper 协议细节**：JSON/msgpack vs 自定义二进制、shared memory vs pipes、错误/超时/取消、大数组零拷贝/分块、helper 进程生命周期与并发（每进程一 helper 还是每作业一个）。需要在实现前做一次小原型与性能测量。
4. **`TGenPhaseSpace` 策略**：保持 rootio 句柄（兼容现有 `tgen` 语义，推荐）还是改内部 GENBOD（性能/依赖更可控但语义/可复现性变化）。需要确认 `tgen` 是否必须长期保留及 18 末态限制是否仍要保留。
5. **输出 schema 版本化**：是否允许在新版本中增加 schema 元数据/改变对象标题？建议默认严格保持；如要改动，另设版本化字段/opt-in，避免破坏分析脚本。
6. **旧 `MassHistConfig` 等接口**：当前无源码调用；确认是否对外承诺后决定删除或保留为纯 host API。
7. **RootResultWriter 公共界面**：保留现有类名/方法（推荐，减少 `AnalysisWrite` 与测试迁移量）还是重命名为 `ResultWriter`/拆成 host encoder + rootio backend？`file()` 访问器是否有外部使用者（当前源码未发现）？
8. **rootio 缓存身份**：加入 libCore build-id/RVersion 头 hash 后，同一版本补丁能触发重编；需确认 `readelf`/hash 的跨平台实现与开销。
9. **无编译器节点的 fallback**：预编译 rootio 矩阵与私有 conda ROOT 的优先级、维护成本；是否要求 CI 产出预编译 artifact。
10. **原子输出**：现有 writer 直接 `RECREATE` 目标文件；失败可能留下半成品。临时文件 + 原子 `rename` 可避免半成品覆盖旧好文件，但会**改变符号链接语义**（替换 symlink 本身而非写入其指向的目标）并受目录写权限影响（目录不可写时，即便目标文件本身可写也会失败）。默认建议保持 `RECREATE` 直接写以兼容现有路径/符号链接行为，可选 `CTPWA_ATOMIC_WRITE=1` 开启临时文件 + rename；请维护者确认默认策略。
11. **静态契约测试更新**：`tests/contracts/test_architecture.py` 等会因 `RootResultWriter`/`AnalysisWrite` 改动而失败；需同步更新而非删掉保护。
12. **真实集群 precheck 尚未执行**：本文所有部署建议基于本机/conda 环境；上集群前必须完成 `cluster_precheck.sh`（含 OpenSSL/GLIBCXX/libCore）和至少一次真实作业验证。

---

## 附录 A：当前 ROOT 使用文件清单与迁移优先级

| 优先级 | 文件 | 说明 |
|---|---|---|
| P1 | `src/output/RootResultWriter.cu` / `include/output/RootResultWriter.h` | 输出最全、schema 最多；先实现 rootio result API + golden 测试 |
| P1 | `src/app/AnalysisWrite.cu` | 结果写出协调；依赖 RootResultWriter；错误路径/RAII |
| P1 | `src/app/ResultBuilder.cu`、`src/output/Figure.cu`、`src/output/Figure.cuh` | 去 TH1F/TH2F，host bin；影响输出数值 |
| P1 | `src/io/DataReader.cu`、`src/fit/BatchIntegrals.cu` | 输入/entries 最基础；先打通 ROOT 数据读取 |
| P1 | `src/io/EventWriter.cu` | mc 写出；相对独立 |
| P2 | `src/io/TGenPhaseSpaceSource.cu` / `.h`、`src/io/ToyMC.cu`、`src/io/ToyMCBindings.cu` | tgen 状态/RNG 复杂；在 rootio_tgen 完成后迁移 |
| P2 | `src/io/DataReader.cu` 权重分支、`include/app/AppSupport.h` | 权重与 sanitize 等 helper；确认纯 host |
| P3 | `include/app/Analysis.h`、`include/output/Figure.cuh` 等公共头 | 最后清理 ROOT include，配合无 ROOT 构建门禁 |
| P3 | `tests/cpu_backend/test_result_writer.cpp`、`tests/contracts/*` | 更新测试/契约；增加无 ROOT 静态门禁 |
| P3 | `setup.py`、`MANIFEST.in`、`ctpwa/__init__.py`（loader 接入） | 构建与运行期初始化；最后移除 ROOT flags |

---

## 附录 B：根因与已有证据索引

- `tmp/rootio_autobuild/README.md`：
  - L01–L11：缓存、RPATH/RUNPATH、并发、自检、死缓存、门禁、glibc 机制基线；
  - X01–X09：真实 6.40/6.42 互读、切换、原地升级、PyROOT、矩阵、归因、C++ 宿主；
  - §5.4：X06 固定宿主矩阵结果与 OpenSSL 机理；
  - §7.1：session `cc0f6d47` 评审落地状态。
- `tmp/rootio_autobuild/results/X06.json`：20 个组合的完整 cells/risk。
- `tmp/rootio_autobuild/results/report_cross.md`：当前原型 X 组汇总。
- 当前工作区代码（2026-12-24）：`setup.py` ROOT flags；`include/app/Analysis.h`/`include/output/Figure.cuh` ROOT includes；`src/output/RootResultWriter.cu` 对象 schema；`src/io/TGenPhaseSpaceSource.cu` tgen 语义；`tests/contracts/test_architecture.py` 契约。

> 备注：`envs/pkgs` conda 包缓存已按用户要求删除，已建好的 `envs/root640` / `envs/root642` 环境仍保留，现有 env 可直接复跑测试；只有重建/重装 env 时才需要按 README §5.1 重新下载包。

---

## 13. Draft v0.2 评审修订记录（2026-12-24）

### 13.1 文档归档与回溯方式

- Draft v0.1 原样从 `tmp/rootio_autobuild/MAIN_PROGRAM_ROOTIO_REDESIGN.md` 导入到 `doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md`，作为 git 基线提交（`docs(rootio): import MAIN_PROGRAM_ROOTIO_REDESIGN Draft v0.1 baseline`）。
- 本文件后续修订作为独立 commit 提交，正式版本以 `doc/` 下跟踪版本为准（`tmp/` 下的原始副本保持未改动，仅作历史参考）。
- 逐行查看 v0.1 → v0.2 差异：

  ```bash
  git diff 918292b HEAD -- doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md   # 或将 918292b 换为对应基线 commit
  ```

### 13.2 v0.2 相对 v0.1 的修订清单

本次修订对照当前分支（`refactor/model-runtime-m1`，`ac92fb9`）源码逐项核对得出，共 7 个阻塞项修正与 6 组契约细节补强：

| 编号 | 涉及小节 | 修订内容 | 依据（源码事实） |
|---|---|---|---|
| B1（阻塞） | §10 | **修正阶段顺序矛盾**：P3 退出条件改为“已迁移模块及公共头无 ROOT include”（不含 tgen/ToyMC），“主扩展整体无 ROOT 编译/链接”放到 P4 完成后的 P5 验收 | `TGenPhaseSpaceSource.cu:15-18`、`ToyMCBindings.cu` 到 P4 才迁移，v0.1 的 P3 无法达成全扩展无 ROOT 编译 |
| B2（阻塞） | §7.1、§10 P1 | **补齐 v2 链接库 `Hist`、`Matrix` 与 `-Wl,-z,defs`**；说明 v2 现场编译耗时预算 3–6s 并更新 CI 超时与 `L03` NEEDED 断言 | v1 `DEFAULT_LIBS` 只有 `Core/RIO/Tree/Physics`，v2 新增 `TH1F/TH2F`（`libHist`）与 `TMatrixD`（`libMatrix`） |
| B3（阻塞） | §6.1、§9.3 | **明确 wheel `package_data` 打包**：源码放 `ctpwa/rootio_src/`，`setup.py` 加 `package_data`、`MANIFEST.in` 同步，CI 检查 wheel 内容与从安装后 wheel 源码编译 | 现有 `setup.py:484` 写死 `packages=["ctpwa"]` 且无 `package_data`；`MANIFEST.in` 不含 `ctpwa` 下的 `.cpp/.h` |
| B4（阻塞） | §4.3、§5.7、§6.4、§9.1、§10、§11 | **将手动 `bind()` 改为 C++ `ensure_bound()` 惰性自举**：仅在真正进入 ROOT 路径触发（只有无任何 `.root` 读写/`tgen` 的路径不触发；`.dat` 输入不触发，但 Fit 的 `writeResult` 写 `.root` 仍触发）；有 Python 回调走回调，无 Python 环境走 `fork/exec` 子进程 `<python> -m ctpwa.rootio_runtime --ensure`（用 `CTPWA_PYTHON_EXE`），facade 不依赖 pybind/torch；改造后的 `test_result_writer` 自身不链 ROOT | `analysis` 经 pybind `pybind11::init` 直接在 C++ 构造内读数据；现有 `test_result_writer` 是不链 `libpython`/`libtorch` 的独立 C++ `main()`（`tests/cpu_backend/build_and_run.sh:233-246`），v0.1 的“未 bind 报错”会挂 |
| B5（阻塞） | §6.2、§5.5、§8.3、§9/§10 | **保留直方图逐卡 `float` 量化与 2D 布局映射**：不新写 CPU 分 bin，直接复用 GPU `hb`；`dst[bx*nb_y+by] += float(hb[by*nx+bx])`；`write_hist2` 写明 `contents[ix*ny+iy]`；A/B 直方图在保留量化时要求逐位一致，去掉量化须改容差为 ~1e-6；2D 按 `(x,y)` 坐标比对 | `Figure.cu:711,729-732` 先 `SetBinContent` 进 float `TH1F/TH2F` 再被 `acc2d`（`ResultBuilder.cu:573-579`）累加进 `y` 最快的 `FitPlot`；v0.1 去掉中间量化后在多卡下会有 ~1e-7 误差，直接撞 `1e-12` 判据 |
| B6（阻塞） | §5.6、§7.4 | **补全 `tgen` 精确状态契约**：`seed=0` 常量为 `0x9E3779B97F4A7C15ULL` 且截断到 `UInt_t`（`0x7F4A7C15`）；`n==0` 时 `restore_count` 不增、`last_swapped=false`、`last_restored=true`；非空批 guard 内先 `SetDecay` 再 `Generate`，`restore_count` 成功/异常均 +1；`weight_max` 用缓存值；说明 helper 模式 `gRandom` 诊断作用于 helper 内 | `TGenPhaseSpaceSource.cu:35,135,244-307` 与 `tests/scenarios/test_toymc_process.py:175-215` 的 `torch.equal` / `gRandomRestoreCount` 断言 |
| B7（阻塞） | §4.3、§7.4、§5.6 | **Helper 生命周期与崩溃安全硬约束**：每主进程一个常驻 daemon（严禁每次调用 spawn）；`posix_spawn`/`exec` 立即启动；`PR_SET_PDEATHSIG` + socket EOF 双保险防 SLURM `SIGKILL` 孤儿；所有路径主进程转绝对路径；helper 崩溃不盲目重连续写，writer 需整体重写 `writeResult` | SLURM 强杀不执行 Python `atexit`；句柄式 `result_open/write/close` 与跨批 `tgen` 依赖持久状态 |
| C1（契约） | §5.3、§5.5、§5.6 | **幂等 close 采用指针的指针 `T**` 并置 `NULL`**（传 `NULL` 为 no-op），C++ 析构吞错、显式 close 上报错误，杜绝 double-free（呼应 `AnalysisWrite.cu:493` 历史教训） | C 接口若 `close(f)` 已 `free(f)` 再读 `closed` 字段是 UB；`T**` 置空从机制上安全幂等 |
| C2（契约） | §5.5 | **`saved_weight` 传 host 拼好的完整分支名**（`partial_branch_names`/`pair_branch_names`），校验 `struct_size`；补 `integrals` 精确 title；`write_axis_labels` 由 host 决定是否调用 | 现有 `writeSavedWeight` 分支是 `weight_0..`，`writeInterfWeights` 是 `weight_<partial_name>`，两套命名不应塞进 rootio |
| C3（契约） | §5.5 | **写入 option 逐类写死**（`TH1F/2F`、`TObjString` 用 `kOverwrite`；`TTree`/`TMatrixD` 用默认 `Write()`），保持 `AnalysisWrite` 调用顺序 | `RootResultWriter.cu:48,103,130,149,261-262,297,316,333` |
| C4（契约） | §5.5 | **所有写函数显式 `cd()` + RAII 保护 `gDirectory`**（含 `new TTree` 之前） | 现行 `writeLegends`/`writeSavedWeight` 依赖 `gDirectory` 恰好停在根目录；与 PyROOT 共存时可能误写用户文件 |
| C5（契约） | §3、§5.3、§6.3、§10 P0 | **`DataReader` 参数 2/3 真实角色写清**（以 `.cu` 实现为准修正 `.h` 注释）、`expected` 参数真实语义、reader 跨分块复用、错误行为按调用点映射（`BatchIntegrals` 抛 `TORCH_CHECK` vs `DataReader` 非抛返回部分结果）、`read_double` 兼容 `Float_t` 叶、off-by-one 独立前置 commit | `DataReader.h:25-26,35` 注释与 `DataReader.cu:22-52,261-337` 实现不一致；`BatchIntegrals.cu:66-71,96-99,226` |
| C6（契约） | §7.1、§7.2、§5.1 | **锁外自检的双重检查重建**（抢写锁后先确认是否已被他进程修好）；明确运行时改 `LD_LIBRARY_PATH` 只对 ROOT 懒加载有效、对 glibc `DT_NEEDED` 无效及 `setenv` 进程全局副作用；rootio 入口内部进程级互斥锁保护 `gROOT`/`gDirectory` | L11/X08 实验结论（`L11` 实测裸名 `dlopen` 不受运行期 `LD_LIBRARY_PATH` 影响）与共享缓存并发正确性 |

### 13.3 Draft v0.2.1 小修（2026-12-24）

| 编号 | 涉及小节 | 修订内容 |
|---|---|---|
| A1（架构） | §4.1、§4.4 | 新增“以 Fit 为例”的旧/新端到端链路、逐层对照表与触发时机速查表；明确 `ConfigParser → DecayInfo → RuntimeSpec/FitExecutionPlan/AmplitudeRuntime → analysis → FitResult → RootResultWriter → rootio → result.root` 的职责边界 |
| A2（触发范围） | §0、§4.3、§5.7、§13.2 B4 | 修正“纯 `.dat` 路径绝不触发”的表述：只有**无任何 `.root` 读写/`tgen`** 的路径不触发；`.dat` 输入不触发，但 Fit 的 `writeResult` 写 `.root` 仍会触发 rootio |

> 本小修只补架构与触发范围，不改变 v0.2 已冻结的 ABI / schema 设计；上一轮 review 中涉及的 helper 入口、GIL、`BuildDescriptor`、`PR_SET_PDEATHSIG` 与 close 错误传播等接口问题仍待决策（见 §11）。
