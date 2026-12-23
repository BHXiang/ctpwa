# CTPWA 主程序 ROOT 去依赖与 rootio.so 重设计

> 状态：**Draft v0.2.7（评审修订稿，尚未实施）**
> 日期：2026-12-24
> 适用范围：CTPWA 主扩展（`ctpwa._cpu` / `ctpwa._cuda`）、pybind 公共 API、输入/输出/事件/ToyMC 模块、rootio C ABI、运行期加载与部署、测试与 CI
> 前置依据：[原型验证记录 README](../tmp/rootio_autobuild/README.md)（L01–L11、X01–X09；位于本机未入库的 `tmp/` 目录，不在 git 仓库内）、session `cc0f6d47` 评审、X06 固定宿主矩阵、X09 C++ 宿主对照
> 代码基线：基于 `refactor/model-runtime-m1`（`ac92fb9`）源码逐项核对；Draft v0.1 原样导入基线提交后，Draft v0.2 修订见 §13.2，v0.2.1 小修（Fit 架构与触发范围）见 §13.3，v0.2.2 修订（close/GIL/探针/helper 协议与一致性）见 §13.4，v0.2.3 优化（独立入口/探针库指纹/helper 归属与事实勘误）见 §13.5，v0.2.4 决策（**helper 默认**/保持 rootio 句柄/删除旧未用接口）见 §13.6，v0.2.5 决策（**默认输出不变/严格 schema 版本化/Python 层灵活性/本地优先**）见 §13.7，v0.2.6 决策（**否决预编译 rootio 版本矩阵；按目标 ROOT 现场编译/缓存**）见 §13.8，v0.2.7 评审修正（helper 加载/构建解耦、UDS/HELLO、bind 幂等、schema profile/UPDATE、产物准入、日志/帧校验）见 §13.9

---

## 0. 一页结论

1. **目标状态**：CTPWA 主扩展不再 `#include` 任何 ROOT 头文件、不再链接任何 ROOT 库；`readelf -d` / `nm -u` 看不到 ROOT 依赖。所有 ROOT 文件 I/O 通过一个按目标环境编译的 **rootio.so v2**（C ABI）完成。
2. **rootio v2 定位**：只做序列化/反序列化与 ROOT 文件对象操作；**物理计算、归一化、直方图分 bin、矩阵构造、误差传播仍留在 CTPWA 的纯 host C++ 代码里**。不要把 physics/算法搬进 rootio。唯一例外是 §5.6 的 ROOT 原生 `TGenPhaseSpace` 采样器：它仅为保持现有 `tgen` 语义而保留，不包含 CTPWA 模型/归一化/误差传播/分 bin。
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
   - `RootResultWriter` 保留现有公共方法（便于 `AnalysisWrite` 与测试迁移），内部改成 host 编码 + rootio 写入；`AnalysisWrite` 正常路径显式 `close()` 上报写盘错误，杜绝析构吞错导致静默产出残缺文件；
   - 公共 Python API 与默认输出 schema 尽量保持不变。
5. **部署模式（v0.2.4 已决：默认 helper，最稳定优先）**：X06 已证明“固定 CTPWA Python 宿主 + 任意系统 ROOT 切换”不能用 in-process 方式无条件保证（OpenSSL 3.5/3.6 混配）。因此：
   - **默认：helper 子进程**（每主进程一个常驻 helper，干净目标 ROOT 环境启动，通过管道/共享内存传批量数据，带孤儿退出保护）；**所有生产/一般使用/端到端默认走 helper**，主进程不加载 ROOT，不依赖宿主 ROOT/PyROOT/OpenSSL/GLIBCXX 兼容性；
   - **rootio 交付形态（v0.2.6）**：随包分发 **rootio 源码**，按用户目标 ROOT 的版本/身份现场编译并缓存；**不维护预编译 rootio 版本矩阵**。ROOT 升级 → cache key 变化 → 自动重编 rootio，无需新 CTPWA 版本（主扩展 C ABI 不变）；
   - **in-process 仅显式 opt-in**（`CTPWA_ROOTIO_MODE=inprocess`，用于同 ABI 栈性能优化/开发调试）；启用前必须通过与主进程真实环境一致的探针子进程验证（防止 ROOT `Fatal/abort()` 直接杀掉主进程），且不能当作“系统 ROOT 任意切换都可用”的保证；
   - 不允许依赖加载时改 `os.environ` 去修 glibc 的 `DT_NEEDED` 冲突（X06/L11/X08）。
6. **验收硬指标（v0.2.5：本地优先）**：主 wheel 无 ROOT、输出 schema v1.0 逐项兼容、真实小样本 fit + `writeResult` 与旧实现一致、6.40/6.42 跨版本 + 固定宿主矩阵 + C++ 宿主测试通过；**本地/本机环境完整验收完成后再进入集群统一测试**，集群 `cluster_precheck.sh` 与集群作业验证作为后续独立阶段，不阻塞本地 P0–P5。
7. **本文档不是已实现状态**：rootio v2、helper 模式、C++ 主拆分均需后续实现；下面给出接口、改造清单、测试与分阶段计划，供评审后开工。
8. **稳定性与灵活性分层（v0.2.5 原则）**：CTPWA 的 C++/CUDA 计算内核与 rootio 默认 I/O 路径以**稳定、默认行为冻结**为第一优先；灵活性（schema 版本选择、默认输出之外的原子写、超时、输出选项等）优先放在 **Python/config 层**，配置变化尽量不触发内核/rootio 重编译，也不改变内核/rootio 的默认行为。默认输出保持当前直写（`RECREATE`）与 schema v1.0。

---

## 1. 背景与问题重述

### 1.1 现状

当前 CTPWA 主扩展（`_cpu.so` / `_cuda.so`）通过 `setup.py` 的 `get_root_flags()` 直接加入 ROOT include/libdir/libraries，并在以下模块中直接使用 ROOT 类型：

- `src/io/DataReader.cu`：`TFile`/`TTree`/`TLorentzVector` 读输入；
- `src/fit/BatchIntegrals.cu`：直接 `TFile`/`TTree` 取事件数，并经 `DataReader` 分块读四动量与权重；
- `src/io/EventWriter.cu`：写 `mc` 树；
- `src/output/RootResultWriter.cu`：直接创建并写直方图、矩阵、树；`src/app/AnalysisWrite.cu` 调用 `RootResultWriter` 且当前依赖其析构落盘；
- `src/output/Figure.cu`：设备 kernel 分 bin 后中转写入临时 `TH1F`/`TH2F`；`src/app/ResultBuilder.cu` 为每卡/每波创建大量临时 `TH1F`/`TH2F` 再读回数组累加；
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
6. **可部署**：**默认 helper（最稳定）**；rootio 随包源码、按目标 ROOT 现场编译/缓存，**不维护预编译版本矩阵**；支持显式 opt-in 的同栈 in-process、可选 wrapper 前置 env；固定宿主矩阵有本地门禁；集群 precheck/作业验证在本地完成后的集群统一测试阶段执行。
7. **可测试**：每个 rootio API 都有正/负向测试；支持跨 6.40/6.42、固定宿主、C++ 宿主、故障注入、并发与死缓存测试。
8. **稳定性与灵活性分层（v0.2.5）**：计算内核/rootio 默认行为稳定冻结；schema 版本、原子输出、超时等输出/运行选项由 Python/config 层配置，配置变化尽量不触发内核/rootio 重编译；默认不变。

### 2.2 非目标

- 不把 ROOT 打包进 wheel（前期已评估：`TFile` 触发 Cling，最小可用运行时约 267 MB 未压缩/118 MB gzip，完整 prefix 约 810 MB，不合适）。
- 不做通用 ROOT/PyROOT 绑定；只实现 CTPWA 实际用到的 ROOT 子集。
- 不提供任意 C++ 类字典/解释器功能；**删除**旧 `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` 与 `CalculateMassHist`/`CalculateAngleHist`/`CalculateDalitzHist` 等无调用方的 ROOT 接口（v0.2.4 已确认；连同只服务它们的私有 helper 一并删除）。
- 不让同一进程安全混用两版 ROOT，或同时运行两版 PyROOT；异版本继续拒绝或走 helper。
- 不把物理归一化/误差传播/直方图 binning 算法搬进 rootio。
- 本文档不修改当前仓库跟踪代码，也不替代 `tests/` 中现有契约测试的更新。

### 2.3 约束

- CTPWA 是 Python 包 + C++/CUDA 扩展；Python 端 `ctpwa/__init__.py` 负责后端选择，`Analysis`/`ToyMC`/`writeResult` 等是公开入口。
- CTPWA 支持 CPU 与 CUDA 双后端；主扩展必须继续能在无 GPU 的 CPU 机器上运行。
- 主机端 I/O 数据量可能达到数百万事件；`saved_weight`/干涉矩阵相关数组可能很大，需保持批量读取和流式/分块能力。
- 现有输出会被脚本、测试和用户分析代码直接读取；schema 不能随意变化。
- 目标计算节点可能没有 `g++`/ROOT 头文件，也可能系统 ROOT 与 CTPWA conda 栈不同；需要 precheck 与 fallback，不能把运行时编译当作无条件保证。
- 过渡期主扩展可能仍链接 ROOT。**默认 helper 模式下** rootio 在独立 helper 进程，主扩展与 rootio 不要求同版本/同库栈（只需文件级互读兼容）；仅当显式 in-process opt-in，或测试二进制自身链接 ROOT 且 in-process 调 rootio 时，才必须保证两者同版本/同一库栈，避免同进程双版本。

---

## 3. 当前主程序 ROOT 使用面盘点

> 说明：以下按当前源码静态扫描整理；“现状”列为当前直接 ROOT 用法，“目标”列为 rootio v2 的对应能力。

| 文件/模块 | 现状 ROOT 用法 | 目标 rootio 能力 |
|---|---|---|
| `setup.py` | `get_root_flags()` 查 `root-config --incdir/--libdir/--libs`，把 ROOT include、libdir、库加入 `_cpu.so`/`_cuda.so` | 删除；主扩展不再查/链 ROOT；rootio 由运行期 loader 按目标 ROOT 编译 |
| `include/app/Analysis.h` | `#include <TFile.h> <TLorentzVector.h> <TMatrixD.h> <TObjString.h> <TTree.h>`；当前头内无直接 ROOT 类型字段（疑似历史残留） | 删除这些 include；必要时改为纯 host 类型/前向声明 |
| `include/output/Figure.cuh` | include `TFile.h`、`TH1F.h`、`TH2F.h`、`TLorentzVector.h`、`TROOT.h`；函数签名带 `std::vector<TH1F*>`/`TH2F*`；`MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` | 只保留 `LorentzVector` 与纯 host 直方图数组/累加器；移除 ROOT 头与 `TH1F/TH2F` 参数；**删除旧 `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig`** |
| `src/output/Figure.cu` | `CalculateMassHist`/`AngleHist`/`DalitzHist`（无源码调用方）；活跃的 `CalculateObsHist` 在 kernel 填充设备 bin 后写入临时 `TH1F/TH2F` | 活跃路径直接输出 host bin 数组；**删除旧 `CalculateMassHist`/`CalculateAngleHist`/`CalculateDalitzHist` 及私有 helper**；禁止 ROOT 类型 |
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

1. rootio **不计算 CTPWA 物理量**：`totalweight`、`weight_i`、干涉矩阵归一化、直方图缩放等都在 CTPWA host 算好后传给 rootio 写入；这样可直接复用现有数值测试，避免把物理逻辑散落到两个 `.so`。唯一例外是 `TGenPhaseSpace` 的 ROOT 原生相空间采样（§5.6），不属于 CTPWA 模型计算。
2. rootio **不决定业务策略**：是否写 `saved_weight`、是否写 `hbkg`、是否写 `interference_gen` 等由 `AnalysisWrite` / `RootResultWriter` 根据配置决定；rootio 只按请求执行。
3. 输出对象创建顺序/覆盖策略由 host 层控制；rootio 需要可预测地执行。

### 4.3 运行期组件与模式

建议把运行期分成三层：

1. **构建/缓存层（Python，先复用已验证实现）**
   - 位置：`ctpwa/rootio_runtime.py`（从 `tmp/rootio_autobuild/auto_rootio.py` 演进）。
   - **可执行入口约束（v0.2.7）**：runtime/探针的 CLI 入口必须是**不 import `ctpwa` 包**的独立脚本或独立 console 命令（如 `ctpwa-rootio-runtime`）；禁止使用 `python -m ctpwa.rootio_runtime`；**helper 入口固定为最小 C++ 可执行 `ctpwa-rootio-helper`**（不采用 Python helper，见 §6.1/§7.4）。原因：`-m`/Python 包入口会先执行 `ctpwa/__init__.py`，立即 import torch、探测/加载 `_cpu`/`_cuda` 并把宿主 OpenSSL/torch/扩展映射进子进程——这既让构建/探针子进程变重，也让 helper 失去“干净目标 ROOT 环境”的隔离。若 `rootio_runtime.py` 仍放在包内，它必须自包含、不使用相对导入，仅通过文件路径作为脚本执行；若做成 console command，其 entry point 目标模块也**不得位于 `ctpwa` 包内**（否则 `entry_points` 仍会先 import `ctpwa`），必须指向顶层模块/独立脚本。C++ 侧通过 `CTPWA_ROOTIO_RUNTIME` 指向脚本，或依赖 PATH 上的独立 `ctpwa-rootio-runtime` 命令。
   - 负责：找 `root-config`、校验头文件、计算 key、用 `g++` 编译 rootio.cpp、`flock` 并发保护、临时文件+`os.replace`、暖缓存自检、死缓存清理、返回描述符 `{so_path, root_prefix, root_libdir, root_version, abi, backend, endpoint}`。
   - 不重复造 C++ 构建逻辑：已测试的 Python loader 先投产；纯 C++ 宿主/不链 `libpython` 的测试二进制通过独立入口 `<python> <rootio_runtime script> --ensure --json` 或 `ctpwa-rootio-runtime --ensure --json` 复用这一层构建/缓存逻辑（见下方 `ensure_bound` 自举），**不在 C++ 里重写 detection/build/cache，也不另设 C++ `ctpwa-rootio-build` CLI**。
2. **加载/门禁层（C++ facade + Python 预检）**
   - **C++ facade 惰性自举（`ensure_bound()`，核心机制）**：rootio 的所有 C++ 调用点（`.root` 读取、`.root` 写出、`tgen` 采样）在真正进入 ROOT 分支时先调用 `ensure_bound()`；只有不涉及任何 `.root` 读写/`tgen` 的纯内存或 `.dat` 路径不调用（注意 `.dat` 输入本身不触发，但 Fit 的 `writeResult` 写出 `.root` 仍会触发，见 §4.4）。
   - **`ensure_bound()` 的接口与链接隔离（避免把 Python 依赖泄进纯 C++ facade）**：
     - **`RootIO.cpp`（纯 C++ STL，无 `libpython`/pybind 依赖）只持有 C 函数指针回调**：形如 `int (*py_builder_cb)(BuildDescriptor* out, char* err, size_t errcap)`。回调通过填充 `out` 参数返回描述符，**不在回调内部反向调用 `bind()`**（消除“`ensure_bound` 持状态锁 → Python → pybind `bind()` → 再抢同一把锁”的同线程重入死锁）。
     - **pybind 胶水单独放独立 TU**（只编进 `_cpu`/`_cuda` 扩展，如 `src/app/RootIOPyBindGlue.cu`）：在 `import ctpwa` 时通过 pybind 接口把 C 回调地址注册进 `RootIO.cpp`。该胶水回调的**第一行执行 `pybind11::gil_scoped_acquire gil;`**（无论外层是否释放过 GIL 都安全，兼容现有 `ObjectiveBindings.cu` 使用 `gil_scoped_release` 的习惯），再执行 Python builder。`RootIO.cpp` 自身不出现任何 `pybind11` 类型或 Python C API 符号，纯 C++ `main()` 测试可独立链接。
     - **未注册 Python 回调时（如独立 C++ `main()` 测试二进制）**：默认 backend=helper 时，纯 C++ 路径没有 Python builder/helper endpoint 可用，`ensure_bound()` 应**明确报错**并提示“由测试 harness 启动 helper 后 `bind(desc)` 注入 endpoint，或显式 `CTPWA_ROOTIO_MODE=inprocess`”；**不得默认自动改走 in-process**。仅当用户显式设置 `CTPWA_ROOTIO_MODE=inprocess` 时，才允许用 `posix_spawn`/直接 `fork`+`exec`（立即 `exec`，不用复杂 pre-exec 回调）运行**独立 runtime 入口** `<python> <rootio_runtime script> --ensure --json --parent-pid <pid>` 或 `ctpwa-rootio-runtime --ensure --json --parent-pid <pid>` 获取 in-process 描述符。`<python>` 优先取环境变量 `CTPWA_PYTHON_EXE`（由 `ctpwa/__init__.py` 在 import 时写入 `sys.executable`），其次取 `python3`；脚本路径优先 `CTPWA_ROOTIO_RUNTIME`（由 `ctpwa/__init__.py` 在 import 时写入，若可定位独立脚本），其次 PATH 上的 `ctpwa-rootio-runtime`。`--parent-pid` 用于让 CLI 的探针读取**父 C++ 进程**的 `/proc/<pid>/maps` 复现已加载 ABI 库；若读不到父 maps/无法复现，CLI 必须返回错误而不是给出 in-process 描述符（纯 C++ 测试需显式 `bind(desc)` 或由 harness 启动 helper）。**该 fallback 只返回 in-process 描述符**：helper 需要 Python builder 或测试 harness 注入 endpoint（见 §7.4）；不链 `libpython`、不涉及 GIL。若 C++ 宿主已初始化 CUDA 或多线程，不得在进程内 `fork`：应在 CUDA/线程启动前触发自举，或改用显式 `bind(desc)`/helper harness。
   - **初始化状态机、幂等 `bind()` 与失败节流（不用裸 `std::call_once` 抛异常即重试）**：用 `std::mutex` 保护枚举状态 `{Unbound, Binding, Bound, Failed}` 与进程级唯一的 backend 实例：
     - 并发首次进入时只有一个线程进入 `Binding` 执行自举，其余线程在条件变量上等待结果；
     - **成功才进入 `Bound` 并终身缓存 backend**；一旦 `Bound`，同一进程内不再切换到另一种 backend 或另一份 rootio（避免同一进程混用两套 I/O 栈或两套 ROOT）；
     - 显式 `bind(desc)`：可在 `Unbound` 或 `Failed`（当前无并发 `Binding`）时生效并进入 `Bound`；若另一线程正在 `Binding`，等待其完成后按同键幂等/异键拒绝规则处理。**幂等键按 backend 区分**：`inprocess` 比较 `backend + so_path + root_version + abi_version`；`helper` 比较 `backend + endpoint + root_version + abi_version`（helper 模式下 `so_path` 不是会话身份，同一 `.so` 可对应新旧不同 helper，不能作为幂等键）。同键幂等返回，异键拒绝并报错；`Failed` 状态允许显式 `bind()` 清错自救；不触发 Python 回调、不抢初始化执行权；
     - **失败节流**：进入 `Failed` 记录错误信息，并关联当前“顶层操作代次”（`operation_generation`）；同一顶层操作内再次调用 `ensure_bound()` 立即重抛同一个错误、**绝不重复 fork 编译子进程**，避免批次/重试循环中反复触发 5 秒级编译风暴；下一顶层操作可重新尝试初始化一次（或环境变量 `CTPWA_ROOTIO_RETRY=0` 禁止重试）。`operation_generation` 由 C++ facade 的 RAII `RootIOOperationScope` 在顶层入口（`analysis` 构造/`initialize`、`BatchIntegrals`、`writeResult`/`writeInterfResult`、`writeMC`、`ToyMC`、`TGenPhaseSpaceSource` 构造/`next` 等）设置/递增，**不依赖 Python 侧**；同一顶层作用域内多次 rootio I/O 共享 generation。
   - Python builder/回调在构建或 `dlopen` 前完成：
     - 检查 `sys.modules` 中 `ROOT`/`cppyy`/`cppjit` 是否来自目标 prefix：**这是 in-process 门禁**。异 prefix 时禁止 in-process，但**不阻止 helper**（主进程保留用户 PyROOT，rootio 只在干净 helper 加载目标 ROOT）；只有用户强制 `CTPWA_ROOTIO_MODE=inprocess` 或 helper 不可用时才报错（沿用 X07 语义并扩展到 helper，见 §7.2 第 1/3/5 项）。
     - 调用构建层拿到 rootio 描述符；
     - 选择 backend：**默认 `helper`**（最稳，不依赖宿主 ROOT/PyROOT/OpenSSL/GLIBCXX）；仅当用户显式 `CTPWA_ROOTIO_MODE=inprocess` 且 §7.2 真实环境探针通过时才选 `inprocess`；把 backend 选择与 endpoint 一并写进 `BuildDescriptor`（§5.7）；默认 helper 不运行 in-process 探针；
     - **helper 构建/加载解耦 + 启动归属（v0.2.7）**：**rootio 由启动方在启动 helper 之前构建**，helper 只加载 launcher 传入的 `--rootio-so <abs>`，自己不编译、不链接 ROOT/Python/torch/编译器。正常 Python 路径：Python builder 先调用独立 runtime 构建 rootio，再创建 `socketpair`、用干净目标环境启动 helper（`--rootio-so/--parent-pid/--fd`），把父端写入 `endpoint="fd:<n>"`；纯 C++ 测试：harness 先调用独立 runtime CLI `--ensure --json --parent-pid <pid>` 构建/定位 rootio，再启动 helper（`--rootio-so/--parent-pid/--uds <path>`），然后 `bind(desc)` 注入 `endpoint="uds:<path>"`。C++ helper backend 只负责接管 fd 或主动 `connect()` UDS（§7.4）。父端 fd 在 Python callback 返回前不得关闭，由 C++ 接管后负责关闭；子端只交给 helper。无 Python 回调的自动 CLI fallback 只支持显式 opt-in 的 in-process。
     - 对 in-process：在 `dlopen`/首次 `TROOT` 初始化前完成环境收敛（`ROOTSYS`、目标 `LD_LIBRARY_PATH`、删 `ROOT_INCLUDE_PATH`；作用边界与局限见 §7.2），并明确其进程级副作用（见 §7.2）；
     - 返回填充好的 `BuildDescriptor` 给 `ensure_bound()`（**不在回调内反向调 `bind()`**，由 `ensure_bound()` 统一交给 C++ facade 绑定）。
   - C++ facade 加载/连接前（按 backend 分流，v0.2.7）：
     - **in-process**：校验 ABI 主版本、rootio build/runtime 版本；扫描 `/proc/self/maps` 中已加载的 `libCore`（及可选其他 ROOT 库）是否来自目标 libdir，不一致拒绝；做进程级一次性初始化/自检并 memoize；
     - **helper**：按 `endpoint` 接管 fd 或主动 `connect()` UDS；完成 `HELLO` 握手，校验 `protocol_version`、rootio ABI major、目标 ROOT 版本与 helper/expected parent PID；**主进程不扫描 ROOT maps**（libCore/RPATH/GLIBCXX 准入由 helper 侧加载 rootio 时执行，§7.6）；握手失败立即断开并报错。
   - 加载/握手失败必须给出明确错误：ABI 不匹配、rootio 缺失、端点不可达、HELLO 不匹配、已加载异版 ROOT（in-process）、缺 OpenSSL/GLIBCXX 等。
3. **执行后端（默认 helper；in-process 仅 opt-in；共用同一 C++ 接口）**
   - **Helper backend（默认，最稳定）**：独立 `ctpwa-rootio-helper` **常驻**进程（**每个主进程一个长生命周期 daemon，禁止按单次 I/O 调用 spawn 短进程**，否则多步 `result_open/write/close`、reader 句柄和 `tgen` 跨批 RNG 状态无法保持），使用干净目标 ROOT 环境启动；helper 是**最小 C++ 可执行**，自身不链接 ROOT/Python/torch、不编译，只 `dlopen` launcher 传入的 `--rootio-so`；主进程通过 fd/UDS 二进制协议传命令/批量数组。**默认所有 CTPWA 进程（生产、pytest 端到端、toymc）走 helper**。
     - 默认覆盖所有场景（包括固定 CTPWA 宿主与系统 ROOT 的 OpenSSL/GLIBCXX 不匹配、已导入异版本 PyROOT、需要强隔离的集群作业）；
     - I/O 都是批量操作（整块读取、整棵树写、整批 tgen），helper 通信成本可接受；不在每条事件/微秒级回调路径上使用。
   - **In-process backend（仅显式 opt-in）**：C++ facade 直接 `dlopen` rootio.so 并调用 C ABI；仅当 `CTPWA_ROOTIO_MODE=inprocess` 且真实环境探针通过时启用，适用于同 ABI 栈性能优化/开发调试；不自动作为默认或 fallback。
   - 两种 backend 对上层提供相同的 `ctpwa::rootio::Reader/ResultWriter/TGenPhaseSpace` 接口；业务层不感知模式。

> **已决（v0.2.4）：默认 backend = helper。** 以最稳定为第一优先：helper 在干净目标 ROOT 进程运行，不依赖宿主 ROOT/PyROOT/OpenSSL/GLIBCXX 兼容性；**in-process 仅作显式 opt-in**（`CTPWA_ROOTIO_MODE=inprocess` + 真实环境探针通过），不自动 fallback 到 in-process。探针指**在与主进程真实环境一致的子进程里试加载**（复现已加载库），而不是在主进程里先 `dlopen` 试试再 `try/catch`（ROOT `Fatal` 会直接 `abort()`）。X06 已证明固定宿主 + 6.40 plain 会失败，这是 helper 默认的直接依据（详见 §7.2–§7.3）。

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
        │     → rootio_result_write_saved_weight / rootio_write_mc_events
        └─ TGenPhaseSpaceSource → rootio_tgen ── C ABI ──► rootio.so
  rootio 运行期（无 ROOT）：rootio_runtime（构建/缓存/preflight）+ ensure_bound()
        ├─ helper（默认）：干净目标 ROOT 的常驻 helper；主进程不加载 ROOT，RPC 传句柄/批量数组
        └─ in-process（仅 opt-in）：用户显式 CTPWA_ROOTIO_MODE=inprocess 且 probe 通过时 dlopen rootio.so
```

- **不变的部分**：`ConfigParser → DecayInfo → RuntimeSpec/FitExecutionPlan/AmplitudeRuntime → analysis` 及 Fit 数值路径不变；`FitResult` 仍是 host-only 数据契约。
- **变化的部分**：`analysis` 不再 include/链接 ROOT；输入/输出的 ROOT 操作由 rootio C ABI 承担；结果 schema 不变。
- **Fit 的读写边界**：
  - 读：`.dat` 输入（且权重为常数/`.dat`）不触发 rootio；`.root` 数据/phsp/bkg/权重在 `analysis::initialize()` 或 `BatchIntegrals` 读取时触发。
  - 写：`writeResult`/`writeInterfResult` 无论输入是 `.dat` 还是 `.root`，都会写 `.root`，因此在 writer 打开结果文件前触发 rootio。
  - MC：`writeMC`/`ToyMC.write` 写 `.root` 时走 rootio；写 `.dat` 不触发；`TGenPhaseSpaceSource` 构造/采样走 `rootio_tgen`。
  - 纯数值 API（`getNLL`/`getHessian`/`getFitFractions` 等）不触发 rootio。
- **Float 量化/2D 布局**仍由 host 保持（§6.2）；`RootResultWriter` 只做 host 编码与 rootio 调用；rootio 不做分 bin/归一化。
- **Helper（默认）vs in-process（opt-in）**：输出 schema 相同；默认 helper 把 `FitResult` 数组/参数传到干净 helper 进程，由 helper 内 rootio 写同一 `result.root`（reader/tgen 同样在 helper）；仅用户显式 opt-in 且 probe 通过时才由主进程内 rootio 写文件。`ensure_bound()` 只在真正进入上述 ROOT 分支时触发。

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
- **reader 句柄复用的严格作用域**：`BatchIntegrals` 按 `batch_size` 循环调用 `readMomentaFromDat`（`BatchIntegrals.cu:222-227`）时，在 C++ `DataReader` 层**按 `(path, tree)` 用栈上 RAII 对象在当前单次顶层积分/读取调用的作用域内**复用打开的 `rootio_reader`（避免每个 batch 重新 `TFile::Open`），调用结束立即 `close`。**禁止做跨顶层 API 调用的全局 `static` 文件句柄缓存**——否则会导致文件描述符持续累积（`Too many open files`），且用户在两次调用之间替换同名 `.root` 文件后还会读到已 unlink 的旧 inode 数据。
- **分支地址/状态互不泄漏**：`rootio_reader` 的 `read_tlv_block` 与 `read_double` 每个函数内部开头都显式执行 `SetBranchStatus("*", 0)`、只开启并绑定本次需要的分支（函数结束前将绑定过的分支地址复位或确保下次调用重新绑定），防止同一 reader 先读 `TLorentzVector*` 地址再读 `double` 权重时发生地址串用。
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

// mode: "RECREATE"（默认；新建/覆盖）或 "UPDATE"（打开已存在文件，用于 Python 层追加/更新版本元数据等）。
// 传 NULL 等价 "RECREATE"；"UPDATE" 找不到文件必须报错，不得静默创建；一次只允许一个 writer 句柄。
int rootio_result_open(const char* path, const char* mode,
                       rootio_result** out,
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
                              const double* contents_y_fast,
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
- **文件生命周期与写盘错误感知（防止静默产出残缺文件）**：`rootio_result_open(path, mode, ...)` 默认 `"RECREATE"` 创建/覆盖文件；`"UPDATE"` 打开已存在文件用于追加/更新（**v0.2.7**，供 Python 层追加版本元数据/后处理，避免 Python `import ROOT`；文件不存在报错、不得静默新建；同一文件同一时刻只允许一个 writer 句柄）。`rootio_result_close` 负责 flush/close、释放句柄并置 `*f = NULL`（幂等）。**close 必须检测写盘阶段的错误并返回非零错误码（`ROOTIO_EWRITE`），不能只查打开时的 `IsZombie()`**：TTree/直方图的 buffered baskets 往往在 `Close()` 时才真正落盘（磁盘满/quota 超限/NFS 写回失败都发生在这里），而 ROOT 默认只向 stderr 打 `Error` 不抛 C++ 异常。实现要求：rootio 在 `Write`/`Close` 调用外层用一个 RAII 的 **ROOT error handler 捕获 guard**（保存并临时接管 `SetErrorHandler`，收集 `kError`/`kSysError` 及以上级别的错误消息与数量，离开作用域恢复原 handler，线程局部计数，且与 §5.1 的全局串行锁配合），一旦捕获写错误、`f->TestBit(TFile::k...)`/文件句柄状态异常或显式 `Write()` 报告失败，`close` 返回 `ROOTIO_EWRITE` 并把错误摘要写入 `err`。
- **正常路径必须显式 `close()`（修改 `AnalysisWrite` 习惯）**：现有 `AnalysisWrite.cu` 靠 `RootResultWriter` 析构关文件，甚至先打印完成日志（`AnalysisWrite.cu:492`、`:913-916`）。若析构吞掉 close 错误，正常路径就会把坏文件当成功交付。因此：
  - C++ facade 的 `ResultWriter::close()` 与 `RootResultWriter::close()` 保持**幂等**（已关闭直接返回成功）；
  - `AnalysisWrite` 在**正常成功路径上、于打印“写出完成”日志和 `refreshMemoryLedger()` 之前显式调用 `writer.close()`**，失败时抛出异常；
  - 析构（`~ResultWriter`/`~RootResultWriter`）仅在未显式 close 或异常栈展开时兜底调用幂等 close 并吞掉异常（绝不抛析构），由于 `close()` 幂等，显式 `close()` 后析构**不会 double-free**（同步修改 `AnalysisWrite.cu:492-493` 那条针对旧版裸 `TFile` 双重释放的过时注释）。
- **写入 option（逐类固定，保持与现行代码一致）**：
  - `TH1F`/`TH2F` 与 `xlabel`/`ylabel`（`TObjString`）：使用 `TObject::kOverwrite`（对应 `RootResultWriter.cu:149, 261-262`）；
  - `TTree`（`legends`/`saved_weight`/`interf saved_weight`/`integrals`）与 `TMatrixD`：使用与现行一致的默认 `Write()` / `Write(name.c_str())`（默认 option `""`，ROOT 默认 cycle 语义，对应 `RootResultWriter.cu:48, 103, 205, 297, 316, 333`；`205` 为 `writeInterfWeights` 的 `tree->Write()`）；**不要图省事全部改成 `kOverwrite`**；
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
- **`seed` 精确映射（不可换常量，否则 `torch.equal` 重放测试全挂）**：`eff_seed = (seed == 0 ? 0x9E3779B97F4A7C15ULL : seed)`；`TRandom3::SetSeed` 的签名是 `SetSeed(ULong_t)`（6.40/6.42 在 x86_64 上为 8 字节），但 ROOT 内部状态为 `UInt_t`，**实际只用低 32 位**。6.40.02/6.42.02 实测 `SetSeed(0x9E3779B97F4A7C15)` 与 `SetSeed(0x7F4A7C15)` 的 `Rndm()` 序列逐位相同，因此 `seed=0` 的有效种子是 `0x7F4A7C15`（对应 `TGenPhaseSpaceSource.cu:35, 135`）；`set_seed` 后重置该 `TRandom3`，连续 `generate` 跨批次推进同一个 `TRandom3`；
- **`rootio_tgen_generate` 批次流程（对齐 `TGenPhaseSpaceSource.cu:251-306`）**：
  - `n_events == 0`：不 swap `gRandom`、不调用 `SetDecay`/`Generate`，`out_trials = 0`，记录 `last_swapped = 0`、`last_restored = 1`，**`restore_count` 不增加**，直接返回 `ROOTIO_OK`；
  - `n_events > 0`：保存调用方 `gRandom` 指针与 `GetSeed()`，临时把全局 `gRandom` 指向本句柄自有 `TRandom3`（RAII guard）；在 guard 内**先调用一次 `gen->SetDecay(p4, n_daughters, masses)`**（与现行每个非空批次行为一致），再循环 `Generate()` 与 `GetDecay(a)` 填 `(E,px,py,pz)`；`out_trials = n_events`；结束时显式恢复 `gRandom` 并校验指针与调用方 `GetSeed()` 未变；
  - `last_swapped`/`last_restored` 记录本批结果，**无论成功还是异常路径 `restore_count` 都递增 1**（现行 success 与 `catch (...)` 分支都自增），异常路径返回非零错误码且不跨边界抛异常。
- **错误路径 diagnostics 读取（v0.2.3 补）**：`rootio_tgen_generate` 返回非零前必须已更新句柄内的 `last_swapped`/`last_restored`/`restore_count`；C++ facade 在抛出 `std::runtime_error` 前先调用 `rootio_tgen_diagnostics`，把这些字段同步回 `TGenPhaseSpaceSource` 的同名接口（helper 模式从 helper 回传），确保失败批次的诊断语义与现行 `catch` 分支一致；测试覆盖 `SetDecay`/生成失败路径的字段值。
- 第一版非线程安全；
- 主程序侧 `TGenPhaseSpaceSource` 保留现有构造/方法/诊断字段，内部改为组合 rootio handle；`mother`/末态顺序/参考系等元数据仍在主程序配置层处理（`Impl` 继续用主程序内部 `PhaseSpaceGenerator` 类解析配置、提供 `motherMass()`/`masses()`/`finalStates()`；它是 C++ 类、亦通过 pybind 暴露给 Python，不是“Python 侧自研”类，勿与 `GenbodPhaseSpaceSource` 混淆），rootio 只收质量数组与 seed。
- **Helper 模式下的 `gRandom` 诊断语义**：在 helper 子进程模式下，上述 `gRandom` swap/restore 作用于 **helper 进程内**的 `gRandom`（主进程的 `gRandom` 完全不被触碰，天然更安全），`lastGRandomSwapped`/`lastGRandomRestored`/`gRandomRestoreCount` 透传 helper 侧计数；跨批次 `TRandom3` 连续性由常驻 helper 内的句柄状态保证。测试验证“主进程 `gRandom` 未被修改”时，在 helper 模式下天然成立，同时用诊断字段确认 helper 内部确实执行了 swap/restore。

> **已决（v0.2.4）：保持 rootio 句柄（`rootio_tgen` / `TGenPhaseSpace` 路径），不切换内部 GENBOD。** 现有 `tgen` 语义、18 末态限制、seed/`gRandom` 诊断与可复现结果保持不变；GENBOD 仅作为独立 `GenbodPhaseSpaceSource` 保留，不替换 `TGenPhaseSpaceSource`。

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
    std::string backend;    // "inprocess" 或 "helper"（决定 facade 实例化哪个后端，见下）
    std::string endpoint;   // backend == "helper" 时的连接端点：默认 "fd:<n>"（n 在调用进程内有效，由 Python builder 启动 helper 时建立；纯 C++ harness 可用 "uds:<path>"）
};

// 显式注入描述符（幂等，见 §4.3 状态机）。Python builder 回调不走本函数反向调用，
// 而是通过 C 回调参数直接返回填充好的 BuildDescriptor 给 ensure_bound()。
void bind(const BuildDescriptor& desc);

// 惰性自举：未显式 bind 时，有 Python 回调则默认走 helper（或显式 opt-in inprocess）；
// 无 Python 回调的纯 C++ 路径默认报错（需 harness 启动 helper 并 bind，或显式 opt-in inprocess）。
// 所有 Reader/ResultWriter/TGenPhaseSpace 方法内部在访问 rootio 前自动调用 ensure_bound()。
// 只有无任何 ROOT I/O 的路径不触发（Fit 的 writeResult 因写 .root 仍会触发，见 §4.4）。
void ensure_bound();

// 访问入口（纯 C++ STL 类型，绝不依赖 pybind11 / torch 头或符号，方便纯 C++ 测试直接链接）
class Reader { ... };        // open/entries/read_tlv_block/read_double
class ResultWriter { ... };  // open/write_* / close
class TGenPhaseSpace { ... };// create/set_seed/weight_max/generate/diagnostics

}  // namespace ctpwa::rootio
```

```cpp
// 纯 C++ STL 回调类型（RootIO.cpp 内不引入 pybind/libpython）：
using RootIOBuilderFn = int (*)(BuildDescriptor* out, char* err, size_t errcap);
void register_builder_callback(RootIOBuilderFn fn);  // 由 pybind 胶水在 import ctpwa 时注册一次
```

- **facade 后端抽象**：`Reader`/`ResultWriter`/`TGenPhaseSpace` 内部按 `BuildDescriptor.backend` 委托给一个进程级后端实例；**默认 `"helper"`**：
  - `"helper"`：走 C++ 实现的常驻 helper RPC 客户端（纯 POSIX socket/二进制协议，无 Python/msgpack 依赖，见 §7.4）；对上层类接口与 in-process 完全一致；**默认后端**；
  - `"inprocess"`（仅显式 opt-in）：C++ `dlopen(RTLD_NOW | RTLD_LOCAL)` + `dlsym` 直接调 rootio C 函数表；负责 `rootio_check`、ABI 主版本校验、已加载 `libCore` 进程门禁、错误码→`std::runtime_error` 映射；
- facade 全局句柄表（已 `dlsym` 的 C 函数指针表）在 `ensure_bound()` 成功后初始化一次并保持常驻，进程退出时**不主动 `dlclose` 已加载的 rootio**（避免 ROOT/Cling 全局析构顺序崩溃），由 OS 在进程退出回收。
- facade 的所有文件路径参数在传入 rootio C ABI / helper RPC 前统一转为绝对路径；`ResultWriter::close()` 幂等（内部用 rootio 的 `close(&handle)` 置空语义，失败返回异常），正常路径必须显式调用，析构兜底不抛异常。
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
  - `rootio_runtime.py` 放在 `ctpwa/rootio_runtime.py`（`.py` 自动进包）。但按 §4.3 的入口约束，**CLI/探针入口必须是不 import `ctpwa` 包的独立脚本或独立 console 命令**（如安装 `ctpwa-rootio-runtime`；脚本自身不使用相对导入），禁止 `python -m ctpwa.rootio_runtime`；**helper 入口固定为最小 C++ 可执行 `ctpwa-rootio-helper`**（不采用 Python helper，避免宿主 Python/torch/OpenSSL 污染），禁止 `python -m ctpwa.rootio_helper`。`setup.py` 打包时须确保 runtime 独立入口与 `ctpwa-rootio-helper` 进入 wheel，并在 CI 断言 `ctpwa-rootio-runtime --help` 可用。
  - **helper 可执行（v0.2.7）**：随 wheel/安装提供最小 C++ `ctpwa-rootio-helper`；它**不链接 ROOT/Python/torch、不调用编译器、不构建 rootio**，只接收 launcher 传入的 `--rootio-so <abs>` 并 `dlopen` 执行 RPC（§7.4）。CI 用 `ldd` 断言其仅依赖基础系统库（libc/libstdc++/libm/libgcc_s/libdl 等）；路径由 `CTPWA_ROOTIO_HELPER` 或 PATH 定位。helper 二进制本身与 ROOT 版本无关，可跨 ROOT 升级复用。
- **CI 打包验证**：① `unzip -l dist/ctpwa-*.whl` 断言包含 `ctpwa/rootio_src/rootio.cpp` 与 `rootio_abi.h`；② 将 wheel 安装到干净临时目录后，从 `site-packages/ctpwa/rootio_src/rootio.cpp` 路径现场编译一次并跑通最小读写（防止测试一直误用源码树里的文件）。
- 运行期 `rootio_runtime.py` 负责按目标 ROOT 编译；安装期不要求 ROOT。
- 可选：提供 `CTPWA_ROOTIO_SO`（或等价环境变量）让用户/CI 指定**与当前目标 root 身份一致**的已编译 rootio（CI 产物/共享缓存/紧急补丁），绕过现场编译；它是同一 root 身份的缓存/产物入口，**不是**跨 ROOT 版本的预编译矩阵。无论缓存命中、共享预热还是 `CTPWA_ROOTIO_SO`，都必须通过 §7.6 的产物准入校验（ABI、build 版本、SONAME、DT_RPATH、GLIBC/GLIBCXX 下限）；不能自证身份或校验失败时**拒绝加载**，不得静默使用错版 `.so`。
- 验收：无 ROOT 的干净构建环境中 `pip wheel`/构建 CPU 扩展成功；`readelf -d` 无 ROOT；`nm -u` 无 ROOT 符号。

### 6.2 纯 host 数据与直方图

保留 `include/output/FitResult.h` 的 host 架构（已经是纯 host 载体），并补充/确认：

- `FitPlot` 继续作为 1D/2D 直方图 bin 数组唯一载体；
- **不新增 CPU 重新分 bin 的 `HistogramAccumulator`、不改任何设备分 bin kernel**：现有 `CalculateObsHist`（`Figure.cu:623-741`）已经在 GPU 上由 `fillHistogramKernel` / `fill2DValuesKernel` 完成分 bin 并得到 `std::vector<double> hb`（设备 bin 宽公式 `(x - x_min) / x_bin_width`、范围外直接忽略均在 kernel 内，不要改成 host 重算）。只需把 `CalculateObsHist` 的输出参数从 `std::vector<TH1F*>&`/`std::vector<TH2F*>&` 换成 host 数组输出（如 `std::vector<std::vector<double>>& out_hb`），**把原本准备 `SetBinContent` 的 `hb` 原样拷贝出来即可**（删掉临时的 `TH1F/TH2F` 创建、`Reset`、`SetBinContent`、`SetBins` 与 `delete`）。
- `Figure.cuh` 删除 ROOT include 与 `TH1F/TH2F` 参数；**删除**旧 `CalculateMassHist`/`CalculateAngleHist`/`CalculateDalitzHist`、`MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` 及只服务它们的私有 helper（已确认无源码调用方，v0.2.4 决策）。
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
| `ResultBuilder` / `Figure.cu` / `Figure.cuh` | 去掉 `TH1F/TH2F` 与 ROOT include；host bin 累加；保留多 GPU 归并顺序；**删除旧 `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` + `CalculateMassHist`/`CalculateAngleHist`/`CalculateDalitzHist` 与死 helper** | golden 直方图 bin 与旧一致；无 ROOT 编译通过；旧接口无残留引用 |
| `RootResultWriter` | 保留方法签名；移除 `TFile`/`file()`；内部改 rootio facade（close 幂等）；保留 host 编码/归一化/干涉矩阵对称展开 | `test_result_writer`（无 ROOT 链接的纯 C++ 测试）+ Python/uproot/PyROOT 读回；schema/value 与旧一致 |
| `AnalysisWrite` | 继续只组装 `FitResult` + 调 `RootResultWriter`；**正常路径在打印完成日志/`refreshMemoryLedger()` 前显式 `close()`**（同步更新 492 行过时注释），析构仅异常兜底；过渡期兼容 `writeInterfResult` | `writeResult`/`writeInterfResult`/`writeMC` CPU/GPU 回归；输出 schema；写盘失败（满盘/`/dev/full`/故障注入）必须抛异常且不打印成功 |
| `TGenPhaseSpaceSource` | `Impl` 改为 rootio_tgen handle；保留构造、`setSeed`、`next`、`weightMax`、诊断接口 | 与旧 `TGenPhaseSpace` 结果/种子/批量序列/gRandom 诊断一致；18 末态/错误路径 |
| `ToyMC` / `ToyMCBindings` | 验证通过新 source/EventWriter 的工作；无需改 Python 公共 API；更新 help/文案 | `toymc`、`writeMC`、`tgen` Python 测试通过 |
| `Analysis.h`/公共头 | 删除 ROOT include；确保公共头只含标准库/纯 host 类型；`RootResultWriter.h` 无 `TFile` | 静态契约/头文件无 ROOT token；无 ROOT 构建通过 |
| `main.cu`/文档 | 更新关于 ROOT I/O、rootio 可用性、错误提示的文字；必要时加 `rootio_info()` 诊断接口 | CLI 帮助/README/doc 与行为一致 |

### 6.4 过渡策略

为避免一次性大爆炸，建议按阶段切换，但注意双栈窗口：

1. 在现有主扩展仍链接 ROOT 的阶段，新增 rootio v2 与 facade，先用独立测试程序/隐藏入口验证 rootio 输出与原 writer 一致。
   - **默认 helper 下不需要同进程双栈**：旧 writer（主扩展内）与新 writer（helper 内 rootio）分属不同进程，不要求两进程 ROOT 同版本；仅当显式 in-process opt-in，或测试二进制自身链接 ROOT 又 in-process 调 rootio 时，才要求 rootio 目标 ROOT 与主扩展/测试二进制链接的 ROOT 同版本/同库栈，避免同进程两个 libCore。
   - 对比测试拆成**跨进程比对**：旧 writer 与新 writer 分别在不同进程或先后生成文件，用 `uproot`/PyROOT 读取比对；新建的纯 C++ `RootResultWriter` 单测（改造后的 `test_result_writer`）**自身不再链接任何 ROOT 库**（从 `tests/cpu_backend/build_and_run.sh` 删掉 `$(root-config --libs)` 与 `-lCore/-lRIO/...`），默认通过 helper 访问 rootio，使测试进程自身不链 ROOT、也不默认加载 rootio；仅显式 in-process opt-in 才要求同版本。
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
- **ROOT 升级的策略（v0.2.6）**：rootio 随包分发源码，按目标 ROOT 身份现场编译并缓存，**不维护“ROOT 版本 → 预编译 rootio”矩阵**。用户/集群的 ROOT 升级（版本号、prefix、libCore build-id 等变化）→ cache key 变化 → 自动为新 ROOT 重编 rootio；主扩展 C ABI 不变、无需重发 CTPWA。rootio 只依赖 `TFile/TTree/TH1F/TH2F/TMatrixD/TGenPhaseSpace` 等少量稳定 ROOT API；若未来 ROOT 出现源码级破坏性变更，只需更新/补丁 rootio 源码（不影响主扩展 ABI），而不是预先预测所有 ROOT 版本。
- 缓存 key：
  - ABI 版本（`rootio-abi/2`）、rootio.cpp/hash、编译器版本、`root-config --version`、prefix/incdir/libdir realpath、cflags、链接库列表；**`libdir` realpath 必须保留在 key 中**（`DT_RPATH` 在编译期写死路径，跨挂载点不能复用，§7.6）；
  - **新增**：目标 `libCore` build-id（或 `RVersion.hxx`/`RVersion.h` 内容 hash + libCore 文件 hash/stat），用于捕获“同版本号、同路径、同 cflags 的原地补丁”；这是评审指出的现有 key 缺口。
- 锁与自检：
  - 编译/发布仍需 `flock` + 临时文件 + `os.replace`；
  - 暖缓存自检移出排他锁（锁内只核对 key/元数据/文件完整性；锁外只读 `dlopen` 无需互斥），并在每进程内 memoize，避免每次 `ensure_rootio` 或每次构造 `analysis` 都 spawn 子进程。
  - **自检失败后的双重检查重建（double-checked locking）**：锁外自检失败时去抢写锁；**抢到写锁后先重新读取 `build.json` 的构建标识（如 `build_id`/`created_at`/内容 hash），若已被其他进程修好则直接采用新缓存，绝不重复删除重编**；只有确认仍是原来的坏缓存时才清理并重建一次。防止多作业并发遇到死缓存时在锁内串行重复重编 N 次。
  - 自检在子进程中执行（不影响主进程映射；注意自检环境代表“干净环境可加载”，主进程实际加载前的 `LD_PRELOAD`/已加载库冲突仍由加载门禁在加载前/后检查），覆盖主程序实际需要的初始化（至少 `TROOT`/Cling + 读一个最小树 + `TLorentzVector` 分支），并在失败时清理死缓存。
- **与“主进程环境探针”区分（两个自检不要混为一谈）**：上面的暖缓存自检在**剥离 `LD_LIBRARY_PATH`/`LD_PRELOAD` 的干净环境**里跑，目的是判断**缓存 `.so` 自身是否损坏/依赖是否消失（死缓存）**，它通过**不能**证明主进程当前环境加载安全。决定是否允许在主进程内 in-process `dlopen` 用的是 §7.2 第 6 项的**真实环境探针**（继承主进程环境并复现主进程已加载的 ABI 敏感库）。两者各管一件事，互不替代。
- 错误：root-config 缺失、缺 TFile.h、编译失败、g++ 缺失、ABI 不匹配、缓存不可写均需明确错误；不要静默 fallback 到其他 ROOT。
- **产物准入检查（v0.2.7）**：缓存命中、共享缓存预热、`CTPWA_ROOTIO_SO`、helper `--rootio-so` 均须通过 §7.6 的校验；失败时缓存可重编、外部指定产物直接拒绝，绝不带病 `dlopen`。
- 可复现/可审计：build.json 记录所有 key 输入、编译命令、rootio hash、root 身份、编译耗时；loader 返回这些信息，便于日志记录。

### 7.2 环境与 ABI 门禁

基于 X03/L11/X06/X08/X09 的结论：

1. **一个进程只使用一套 ROOT（in-process 约束）**。in-process 模式下，rootio 目标 ROOT 必须与进程内已加载的 ROOT 同版本/同库栈；已加载异版 `libCore`（或 PyROOT 异前缀模块）禁止 in-process。**helper 模式下 rootio/目标 ROOT 只存在于独立 helper 进程**，主进程可保留自己的 PyROOT/库；但主进程不得同时 in-process 加载另一套 ROOT。
2. **环境收敛必须在 `dlopen`/TROOT 初始化前做**：
   - 设置 `ROOTSYS=目标 prefix`；把目标 libdir 放到 `LD_LIBRARY_PATH` 最前；删除 `ROOT_INCLUDE_PATH`；
   - 机理边界（L11/X08 已验证）：glibc `ld.so` 在进程启动时缓存了 `LD_LIBRARY_PATH`，运行期改环境变量对 `ld.so` 按 `DT_NEEDED`/裸名 `dlopen` 的查找**不生效**；这里设 `LD_LIBRARY_PATH` 起作用是因为 **ROOT 内部的懒加载器（`libCling`/插件路径解析）在运行期动态读取环境变量**。因此它**不能**修复 `libssl/libcrypto/GLIBCXX` 等 `DT_NEEDED` 冲突，也不能保证挡住未启动前设定的 `LD_PRELOAD`。
   - C++ facade 若走 in-process 自举，必须在 **`dlopen(rootio.so)` 之前**用 `setenv` 完成等价设置（由 loader/facade 本身完成，不能等进入 rootio 初始化后才做；X08/X09 已验证运行期改 `LD_LIBRARY_PATH` 只对 ROOT 懒加载有效，修不了 `DT_NEEDED` 冲突），不能假设 Python 已经设过；需知悉 `setenv` 修改的是**进程全局环境且不自动恢复**，会传递给本进程之后 `subprocess`/SLURM 拉起的子进程（“一进程一套 ROOT”约束的一部分）。若希望完全不污染宿主环境或子进程环境，在作业 wrapper 里 `exec python` 之前设好环境或改用 helper。
3. **Python 侧 lazy PyROOT 门禁（in-process 适用）**：在绑定 rootio 前检查 `sys.modules` 中的 `ROOT`/`cppyy`/`cppjit` 路径是否属于目标 prefix；**异 prefix 禁止 in-process 并路由 helper**（X07 的“拒绝”指拒绝 in-process 混用，不是拒绝整个进程使用 helper）。helper 模式不加载主进程 rootio，不受此门禁影响；只有强制 in-process 时才直接抛错。C++ 独立宿主无法检查 Python modules，需通过文档/入口约束或 helper。
4. **OpenSSL/GLIBCXX 等传递依赖**：
   - rootio 的 `libTree → libNet → libssl/libcrypto` 会拉取目标 ROOT 环境的 OpenSSL；
   - X06 表明固定 CTPWA Python（OpenSSL 3.5）加载 6.40 rootio（libssl 需 OPENSSL_3.6）plain 会失败；先 `import ssl`/`torch` 可让宿主 OpenSSL 3.5 对先映射从而规避，但这依赖 import 顺序，不可作为保证；
   - 因此需要 wrapper/helper 或统一 ABI 栈；precheck 必须检查 `libssl/libcrypto` 的符号版本。
5. **pybind/Python 入口的检查顺序**：
   - 先做 `sys.modules` PyROOT 检查；
   - 再调用构建层 ensure/编译；环境准备；再绑定 C++ facade；最后才允许 C++ 首次 `dlopen`/TROOT 初始化；
   - **若已经加载异版 ROOT/PyROOT**：禁止 in-process（直接抛错，不尝试“修复”），但允许改走 helper（主进程不再加载 rootio；helper 用干净环境独立加载目标 ROOT）；只有用户强制 in-process 或 helper 不可用才失败。
6. **In-process（仅显式 opt-in）启用前的“真实环境探针子进程”（强制，防止主进程被 `abort()` 杀死）**：
   - 背景：in-process 加载失败分两类——可捕获的 `OSError`（如 `libcrypto`/`GLIBCXX` 缺符号版本）与**不可捕获的 ROOT `Fatal` → `abort()`（`SIGABRT`，实测 X08 退出码 `-6`）**。一旦在主进程里 `dlopen` 并触发 `abort()`，进程直接死亡，文档里的“preflight 失败自动 fallback helper”根本来不及执行。
   - **规则**：**默认 helper 不运行本探针**（helper 在独立进程，启动失败不会杀掉主进程，只影响自身并可明确报错）。仅当用户显式 `CTPWA_ROOTIO_MODE=inprocess`、决定 backend = `inprocess` 之前，Python builder/回调（或纯 C++ fallback 调起的 runtime 子进程）必须先用 `subprocess.run`（一次性、带超时如 60s）起一个**不 import `ctpwa` 包、且复现主进程真实库状态**的独立探针子进程：
     - 继承主进程当前环境变量（`LD_LIBRARY_PATH`、`LD_PRELOAD`、`ROOTSYS`、`ROOT_INCLUDE_PATH`，不清掉 `LD_LIBRARY_PATH`；`sys.modules` 异前缀 PyROOT 由父进程先查）。Python builder 回调路径下探针由父进程直接 `subprocess` 启动；纯 C++ 的 CLI fallback 路径下，runtime 子进程通过 `--parent-pid` 读取父 C++ 进程的 `/proc/<pid>/maps`（并可使用从父进程继承的环境变量），不要把自己（CLI 子进程）的 maps 当作主进程 maps；
     - **必须复现主进程（Python 回调路径）或父 C++ 进程（CLI fallback 路径）maps 中已加载的 ABI 敏感库**：至少 `libcrypto`、`libssl`、`libstdc++`、`libgcc_s` 等（`libc` 只记录/校验版本，不应通过 `LD_PRELOAD` 替换），以及该进程已加载的 ROOT/torch/Python 扩展库；按映射顺序通过 `LD_PRELOAD` 预加载，或在 Python 宿主中先导入主进程 `sys.modules` 里已加载的同名第三方模块（如 `torch`/`ssl`；**不导入 `ctpwa`/`_cpu`/`_cuda` 本身**，只复现它们已加载的 ABI 库）再收敛环境。**只继承环境变量不够**：X06 固定宿主 `ctpwa_host|none|6.40` 中主进程仅映射了宿主 `libcrypto` 3.5（未映射宿主 `libssl` 3.5），新子进程若不预加载该 `libcrypto` 会改用目标 3.6 而误判“探针通过”，随后主进程 in-process 仍因目标 `libssl` 3.6 找不到 `OPENSSL_3.6.0` 而失败；反过来，`import ssl`/`torch` 使宿主 `libcrypto`+`libssl` 3.5 都映射时，探针也必须复现两者才能与主进程一样成功。探针必须复现该已加载库集合，而不是只挑其中一部分。
     - 在探针内按主进程将采用的环境收敛策略设置 `ROOTSYS`/`LD_LIBRARY_PATH`/删除 `ROOT_INCLUDE_PATH`，然后执行 `dlopen(_rootio.so)` + `rootio_check()` + 最小 TTree 读写。
   - **判定**：
     - 探针退出码 == 0 → 允许主进程走 in-process（主进程 `dlopen` 前仍过一遍 `sys.modules`/`maps` 门禁兜底）；
     - 探针退出码 != 0（**包括被信号杀死的 `returncode < 0`，如 `-6` 表示 `SIGABRT`、`-11` 表示 `SIGSEGV`**）→ **禁止主进程亲自尝试 in-process**；默认 helper 路径不受影响，非强制 in-process 时可路由 helper（把探针 stderr 尾部与退出码记入日志），显式 `CTPWA_ROOTIO_MODE=inprocess` 时报错并附探针日志。
     - **无法复现主进程库状态时**（如主进程已加载**异 prefix/异版** `ROOT`/`cppyy`、已有 CUDA 上下文，或无法安全复现同版本 ROOT/PyROOT 已映射库）→ 视为探针不可信，**禁止 in-process**（默认 helper 不受影响；显式 inprocess 报错）；不要让主进程冒险尝试。**同 prefix 同版本 PyROOT 共存仍是要求的基线**（§1.2 / X06）：若探针能复现其 ROOT 库且门禁确认同 prefix，应允许 in-process，不能一刀切拒绝。
   - **结果缓存**：探针结果按 `(cache_key, LD_LIBRARY_PATH, LD_PRELOAD, ROOTSYS, 主进程已加载 ABI 敏感库指纹, sys.modules 中 PyROOT/cppyy 前缀集合)` 在进程内 memoize（同一环境组合只探一次）；库指纹至少包含路径 + build-id（不可得时用 realpath+size+mtime）。若之后主进程新加载了异版库、懒导入 PyROOT，或改写了 `LD_PRELOAD` 相关状态，由加载门禁负责拒绝/重新探测。

### 7.3 部署模式与选择

| 模式 | 适用场景 | 关键要求/风险 | 建议 |
|---|---|---|---|
| **Helper 子进程** | **默认模式（v0.2.4 已决）**：所有生产/端到端/一般使用；固定 CTPWA Python + 系统 ROOT 的 ABI 不匹配（如 X06 的 OpenSSL 3.5/3.6）、已导入异版 PyROOT、需要强隔离的集群作业 | 需实现进程协议/共享内存；tgen/RNG 状态、错误与文件句柄都在 helper；增加序列化/复制开销 | **默认（最稳定）**；所有生产与默认测试走 helper；P0 spike 验证性能/协议 |
| **In-process + 同 ABI 栈** | 同 ABI 栈性能优化/开发调试；CTPWA conda env 自己提供 ROOT 或系统 ROOT 与宿主 ABI 兼容 | Python 与 ROOT 的 GLIBCXX/OpenSSL 等匹配；环境在加载前设置；一进程一套 ROOT；**必须通过真实环境探针** | **仅显式 opt-in**（`CTPWA_ROOTIO_MODE=inprocess`）；必须跑 X06 类矩阵和 precheck；不作为默认/自动 fallback |
| **Wrapper 前置环境** | 作业 wrapper 可在 `exec python` 前设置环境，且目标 ROOT 与宿主 ABI 兼容 | wrapper 必须正确设置 `LD_LIBRARY_PATH/ROOTSYS`，不能只靠 rootio 运行时修；仍须防 PyROOT 异版 | 可选；仅在明确选用 in-process 时配合；默认 helper 不需要 |
| **共享缓存预热（可选运维手段，不是版本矩阵）** | 计算节点无 g++/ROOT 头文件：在**同目标 ROOT 环境**的登录节点/构建容器编译 rootio 到共享缓存，或产出同 root 身份的 `.so` 由 `CTPWA_ROOTIO_SO` 指定 | 仍必须按目标 root 身份（版本/build-id/ABI/库栈）匹配；ROOT 升级 → 缓存 key 变化 → 重新编译；不随 wheel 维护多版本矩阵 | **可选**（v0.2.6）；无编译器节点的运维手段，不能替代工具链/precheck，也不作为跨版本 fallback |

> **默认 helper 的结论（v0.2.4）：** 不默认假设“系统 ROOT 从 6.40 升到 6.42，CTPWA 现有 conda 宿主无感”；X06 已展示反例。默认用 helper 隔离解决；in-process 需统一 ABI 栈/私有 ROOT + 探针，仅作 opt-in。

### 7.4 Helper 子进程协议草案

- **默认后端（v0.2.4 已决）**：helper 是 CTPWA 的默认 rootio 后端；以下协议/生命周期/安全约束是默认路径的硬要求，in-process 只是显式 opt-in 的优化路径。
- **常驻模型（硬性要求）**：每个主进程最多一个**常驻 helper daemon**（所有 `reader`/`result`/`tgen` 句柄以整数 ID 挂在该 helper 的句柄表上）。**严禁**“每次 API 调用起一个短 helper 进程”——那会让多步 writer、reader 句柄与跨批 RNG 状态失效，并把现场编译/自检开销放大到每次调用。
- 启动与孤儿回收：
  - **构建/加载解耦与启动归属（v0.2.7）**：**rootio 必须在启动 helper 之前由启动方构建**，helper 自身**不编译、不链接 ROOT/Python/torch、不调用 g++**，只加载 launcher 传入的 `--rootio-so`（`ldd` 只允许基础系统库）。正常 Python 路径：Python builder 先用独立 runtime 构建 rootio，再创建 `socketpair`、用干净目标环境启动 helper，传 `--rootio-so <abs> --parent-pid <pid> --fd <n>`，父端写入 `BuildDescriptor.endpoint = "fd:<n>"`。纯 C++ harness：先调用独立 runtime CLI（`ctpwa-rootio-runtime --ensure --json --parent-pid <pid>`）构建/获取 rootio 路径，再启动 helper（`--rootio-so <abs> --parent-pid <pid> --uds <path>`）并等待就绪，然后 `bind(desc)` 注入 `endpoint = "uds:<path>"`。无 Python 回调的自动 CLI fallback 仅支持**显式 opt-in 的 in-process**（§4.3），不用于 helper。
  - 启动契约固定为：`ctpwa-rootio-helper --rootio-so <abs> --parent-pid <pid> (--fd <n> | --uds <path>) [--log-file <path>]`；launcher 用 `posix_spawn` 或直接 `fork`+`execve` 立即 `exec`（优先 `posix_spawn`；避免在已初始化 CUDA 的多线程进程里做复杂 pre-exec）；helper 启动后先做最小初始化，再进入 RPC 循环/监听；
  - **SLURM `SIGKILL` 下不产生孤儿**：launcher 在 argv/env 中传入 **expected parent PID**（如 `CTPWA_ROOTIO_HELPER_PARENT_PID=<主进程 pid>`）；helper 启动早期设置 Linux `prctl(PR_SET_PDEATHSIG, SIGKILL)` 后立刻检查 `getppid() == expected`，不一致立即退出（覆盖父进程在 `prctl` 前已死的竞态）；helper 主循环同时监听 socket/pipe **EOF（父进程写端关闭即退出）**。注意 Linux 的 `PR_SET_PDEATHSIG` 绑定的是**父线程**而非整个父进程，因此必须由常驻主线程 spawn helper（不要从短命 worker 线程 spawn；否则该线程退出会误杀 helper），或把 socket EOF 作为主机制。**若 Python builder 是在非主线程/短命 C++ 线程上被回调**（例如 GIL 释放后由 worker 线程触发 `ensure_bound`），不得依赖 `PR_SET_PDEATHSIG`：要么把 helper 启动调度到主线程/常驻线程，要么只使用 socket EOF + 主进程存活检测。主进程正常析构/`atexit` 主动发 shutdown 命令并回收子进程；
  - 环境：helper 的 `ROOTSYS`/`LD_LIBRARY_PATH` 由 launcher 在 `exec` 前设置为**干净的目标 ROOT 环境**（不继承宿主进程运行期临时拼装的 `LD_LIBRARY_PATH` 残留，OpenSSL/GLIBCXX 因此走目标 ROOT 自身一致的一套库）；`--rootio-so` 必须在当前环境通过 §7.6 准入校验。helper 为最小 C++，避免宿主 Python/OpenSSL/扩展被意外映射。
  - **stdout/stderr 去向（v0.2.7）**：RPC 只走专用 fd/UDS，绝不用 stdin/stdout 传协议。launcher 启动 helper 时把 helper 的 **stdout 重定向到 stderr 或日志文件**、**stderr 重定向到独立日志文件**（如 `<cache>/logs/helper-<pid>.log`；不用 pipe，避免 64KB 管道未 drain 阻塞 helper）；报错“附 stderr 尾部”时从该日志文件读最后 64KB 拼入错误信息。launcher/helper 退出时清理或轮换旧日志，避免小文件堆积。
- **RPC 客户端实现位置与依赖（写死）**：helper 的 RPC 客户端作为 facade 的 C++ 后端实现，放在 `src/rootio/RootIOBackendHelper.cpp`（纯 C++ STL + POSIX `socket`/`read`/`write` API，**不依赖 Python/pybind，也不引入 msgpack 等第三方库**——`setup.py` 当前只链 `yaml-cpp`/torch，没有 msgpack）。in-process 后端（`dlopen` 函数表）与 helper 后端（RPC 客户端）在 `src/rootio/RootIO.cpp` 内实现同一内部后端接口，对上层暴露完全相同的 `Reader/ResultWriter/TGenPhaseSpace` 类；因此无 Python 的纯 C++ 测试二进制同样可以使用 helper 模式。
- **传输与协议编码**：
  - 通道与端点（v0.2.7 两种都支持）：
    - `"fd:<n>"`：父子进程间 `socketpair(AF_UNIX, SOCK_STREAM)`，Python builder 创建、子端 fd 交给 helper、父端由 C++ 接管（同进程 fd 有效）；
    - `"uds:<path>"`：helper 在 launcher 指定的私有临时目录（`0700`，路径唯一）`bind()/listen()` Unix domain socket；C++ 客户端用带超时重试的 `connect()` 主动连接；就绪以“connect 成功 + HELLO 成功”判定，不需要额外 readiness 文件；退出时由 launcher/helper 清理 socket 文件（stale socket 不得静默复用，路径冲突直接报错）。
  - **HELLO 握手（两种端点都执行）**：连接后首帧为 `HELLO`（客户端发 `protocol_version`、期望 `rootio_abi_major`、期望 root build version；helper 回 `HELLO_ACK`，带实际 protocol/ABI/root build/runtime 版本、helper PID、expected parent PID）。任一项不匹配立即断开并报错；HELLO 通过前不得发送 `open/write/tgen` 等业务命令。
  - **协议格式（自研极简二进制 framing，不用 JSON/msgpack）**：固定长度小端定宽 header（**32 字节**：`magic` 4B、`protocol_version` 2B、`msg_type` 2B、`flags` 4B、`payload_len` 8B、`request_id` 8B、`reserved` 4B = 32B；`reserved` 当前必须为 0，为后续校验和/扩展预留）+ 显式逐字段编码的 payload（定宽整型/浮点 + `[len:u32][bytes]` 字符串，**不直接 memcpy 带指针的 C 结构体内存**，避免对齐/padding 差异）；`request_id` 用于校验响应配对与错误报告；
  - **帧校验（v0.2.7）**：接收端分配缓冲前必须校验 `magic`、`protocol_version`、`msg_type` 合法与 **`payload_len <= max_frame_bytes`**（建议默认 512MB，可由 Python/config 配置）；不合法立即断开并报协议错误，绝不按不可信长度分配内存；超过上限的批量数据必须分块（chunk）传输。
  - **批量数组传输策略（默认简单直接）**：第一版直接在 socket 上做**整批二进制字节流一次写/读**（每次 `read_tlv_block`/`write_saved_weight`/`tgen_generate(n)` 对应一次 RPC，块内事件数组作为连续字节 payload，绝不做逐事件 RPC）。`tgen` 一次 `generate(n)` 整批返回 `[n][nf][4]` 与 `weight`，天然是批量调用。仅当 P0/P1 spike 实测表明 socket 拷贝占单次 I/O 时间 >20% 时，再为超大数组（如 >64 MB）增加 `memfd_create` + `SCM_RIGHTS` 传 fd 的零拷贝选项（默认不开，避免共享内存生命周期与泄漏复杂度）；
  - 句柄：reader/result/tgen 用整数 ID 在 helper 侧维护，主进程释放时发 close/destroy（收到响应后才释放主进程侧句柄 ID；网络/管道写失败时不重复 close）。
- 命令语义对应 §5 的 C ABI（`reader_open/entries/read_*`、`result_open/write_*`、`write_mc`、`tgen_*`）；错误码与错误文本透传。
- **路径与文件系统**：所有文件路径在主进程侧转换为绝对路径后再发给 helper（helper 与主进程同节点共享文件系统视图；跨容器/跨节点挂载视图不同的部署需显式声明不在本协议支持范围）。`writeResult` 的临时文件名（若上层选择临时文件+rename）也要在主进程侧确定绝对路径传给 helper。
- **生命周期与崩溃语义**：主进程退出/异常时关闭 socket，helper 退出并清理自己的临时文件；不要将 TTree/ROOT 对象跨进程传指针。
  - **helper 意外退出/通信断开时**：主进程 facade 立即将后续请求失败为明确的 `RootIOError`（“rootio helper died”，附退出码与 `<cache>/logs/helper-<pid>.log` 尾部），不做盲目重连后假装句柄还在；
  - **writer 句柄中途断连不可自动续写**：由于文件可能已写了一半，不允许自动新建 helper 续写同一 `TFile`；上层捕获异常后重新执行一次完整的 `writeResult`（它本身从 `FitResult` 全量重算重写，天然幂等重生成）或向用户报错；
  - `reader`/`tgen` 句柄若需重建，必须显式告知用户或按确定语义重新 `open`/`set_seed`（`tgen` 中途换 helper 会丢 RNG 流位置，重建后不得当作连续序列继续使用而不提示）。
- 测试：helper 模式跑与 in-process 相同的 rootio 功能与 schema 回归；**helper 二进制 `ldd` 无 ROOT/Python/torch；纯 C++ harness 走“runtime CLI 构建 rootio → 启动 helper（UDS）→ HELLO → bind”**；HELLO 版本/ABI/root 不匹配必须拒绝；UDS stale/连接超时/清理、日志文件与 stderr 尾部、非法帧长度/损坏 header 均需负向测试；确认 X06 固定宿主风险组合通过 helper 成功；确认主进程已导入异 prefix PyROOT 时 in-process 被拒、helper 成功；模拟主进程 `SIGKILL` 验证 helper 不残留；模拟 writer 写到一半 kill helper 验证主进程报错且不损坏输出语义；测量大样本复制/延迟开销。

### 7.5 集群 precheck 与回退

> **v0.2.5 本地优先**：本节属于**本地 P0–P5 完成后的集群统一测试阶段**；不阻塞本地程序完善与验收，但 precheck 脚本与检查项应在本地阶段准备好。

在现有 `cluster_precheck.sh` 基础上增加/确认：

- g++、TFile.h、RVersion.h/RVersion.hxx、root-config、libCore SONAME；
- GLIBCXX 上限 + 目标 `libNet/libssl/libcrypto` 的 `ldd` 与 `OPENSSL_*` 符号需求；
- 宿主 Python 已加载的 `libcrypto`/`libssl` 与目标要求是否兼容（至少记录并要求人工确认）；
- 缓存目录可写性、`flock`、空间；
- 现场编译 rootio 冒烟 + 无 LD_LIBRARY_PATH 下加载；
- 若任一关键项失败：私有 conda 固定 ROOT 或 helper 模式；若计算节点无编译器/头文件，优先在**同目标 ROOT 环境**的登录节点/构建容器预编译 rootio 到共享缓存（按 root 身份校验，ROOT 升级即重编），不维护预编译版本矩阵。

### 7.6 rootio 产物准入校验（v0.2.7）

**适用范围**：本地缓存命中、共享缓存预热产物、`CTPWA_ROOTIO_SO` 指定、helper `--rootio-so`——任何 `.so` 被 `dlopen` 之前。它与 §7.2 in-process 探针、§7.1 干净环境暖缓存自检是三件事，互不替代。

**必须逐项通过的检查**：

1. **ABI/版本**：`rootio_abi_major()` 与期望主版本一致；`rootio_root_build_version()` 与目标 `root-config --version` 一致。
2. **SONAME/直接依赖**：`readelf -d` 的 `DT_NEEDED` 中 `libCore.so.*` 的 SONAME 与目标 libdir 的 `libCore` 一致（防有/无版本后缀、cross-major 串库）；关键 ROOT 库必须来自目标 libdir。
3. **`DT_RPATH`/`DT_RUNPATH`**：必须非空，且包含的路径在**当前主机/容器文件系统**解析到目标 libdir。`DT_RPATH`（本项目用 `--disable-new-dtags` 生成）优先级高于 `LD_LIBRARY_PATH`，若写死的是不可达的构建路径或另一路径下的 ROOT，**直接拒绝**：缓存命中也要重编，`CTPWA_ROOTIO_SO`/共享产物直接报错。共享缓存预热必须在**与计算节点相同挂载路径**的目标 ROOT 环境编译；跨挂载路径一律重编（§7.1 cache key 保留 `libdir` realpath）。
4. **GLIBC/GLIBCXX 下限**：从 `.so` 的版本需求（`objdump -T`/`readelf --version-info`）取最高 `GLIBC_*`、`GLIBCXX_*`，必须 ≤ 当前 helper/目标环境的 `libc.so.6`、`libstdc++.so.6` 提供版本；不满足直接拒绝（要求本地重编，不硬加载）。
5. **身份/元数据**：缓存命中核对 `build.json` 的 key/build-id/hash；`CTPWA_ROOTIO_SO` 无 sidecar/`build.json` 时必须至少通过 1–4 的运行时检查，无法确认则拒绝，不默认信任外部路径。
6. **实现**：项目平台为 Linux x86_64 + glibc ≥ 2.34（README 已限定）；优先 `readelf`/`objdump`，缺失时用纯 Python ELF 解析 fallback（`.note.gnu.build-id`、`DT_NEEDED`/`DT_RPATH`、版本符号），不依赖跨平台未定义接口；`libCore` build-id 缺失时回退 `sha256` 或 `size+mtime`（顺序写死并记录在 `build.json`）。

**失败处置**：

- 缓存命中失败 → 隔离/删除该缓存项，按当前目标 ROOT 重编一次（双重检查重建 §7.1）；不得回退到其他 ROOT 版本的缓存。
- 共享缓存或 `CTPWA_ROOTIO_SO` / helper `--rootio-so` 失败 → 直接报错并列出失败项；**不静默换成其他 `.so`**。仅当用户未指定 `CTPWA_ROOTIO_SO` 时，共享缓存 miss 可按本地来源现场编译。
- helper `--rootio-so`：launcher 先做准入检查；helper 启动后通过 HELLO 报告实际 rootio build/runtime 版本与 ABI，主进程再次核对；不一致立即关闭并报错。

---

## 8. 输出 schema 契约与兼容性

这是主程序去 ROOT 后最容易“功能能跑但分析脚本读错”的部分。建议把当前 `RootResultWriter`/`EventWriter` 的输出列为**冻结契约**，新增测试逐项比对。以下为当前实现的契约（实现 rootio v2 时必须保持一致）：

### 8.1 `writeResult` 文件

> 下表以默认 `waves=[]`（全部分波）与 `is_saved_weight=0` 为例；`waves` 子集只影响 plot 分波内容，需另做 golden 回归（§9.1）。

| 对象 | 类型/结构 | 内容 |
|---|---|---|
| `legends` | TTree，title `Amplitude Legends` | 单分支 `legend`，类型 `std::vector<std::string>`，1 条 entry |
| `saved_weight` | TTree，title `fitting result weights` | 分支：`totalweight`、`weight_0..weight_{P-1}`、每个 mom 的 `<name>_px/<name>_py/<name>_pz/<name>_E`；每 phsp 事件 1 entry；**仅当 `is_saved_weight == 1` 时写**（Python 绑定默认 `0`） |
| `interference_rec` | TMatrixD `P×P`（顶层） | `P_ij / W_rec`，diag 为对角，off 对称（仅 `have_rec && W_rec>0 && n_partials>0`） |
| `interference_gen` | TMatrixD `P×P`（顶层） | `T_ij / W_gen`（仅 `have_truth && W_gen>0 && n_partials>0`） |
| `interference_rec_err` / `interference_gen_err` 及其他 | TMatrixD（顶层，name 由 `FitResult::error_matrices` 给出） | 行主序误差矩阵；空不写 |
| `integrals` | TTree | `N_rec/D`, `W_rec/D`, `N_gen/D`, `W_gen/D`, `npartials/I`，1 条 entry（仅 `result.integrals.present` 时写） |
| `<plot.name>/hdata`、`/hbkg`、`/hfit` | TH1F 或 TH2F（目录下） | 数据/本底/模型 bin 内容；`hbkg` 仅在 bkg>0 时写 |
| `<plot.name>/h_<partial_name>` | TH1F/TH2F | 分波形状 bin（只写非空 partials）；`partial_names` 在 `ResultBuilder` 中已 `sanitizeROOTName`，writer 直接拼 `"h_" + partial_names[q]`，不二次改名 |
| `<plot.name>/xlabel`、`/ylabel` | TObjString | 仅当 `display.size()>=2` 时写（plot titles） |

> `saved_weight` 不是 `writeResult` 的固定产物：默认 `is_saved_weight=0` 不写，测试/用户显式传 `1` 才写；`writeInterfResult` 则始终写同名树（§8.2）。

### 8.2 `writeInterfResult` / 其他

- `writeInterfResult` 文件：TTree `saved_weight`，title `interference shapes per event`；分支 `totalweight`、`weight_<partial_names>`、`pair_names`、mom 的 `_px/_py/_pz/_E`；与 `writeResult` 的 saved_weight 树同名但不同文件（当前实现）。
- **`writeInterfResult` 的分波分支名当前未 sanitize**：`AnalysisWrite.cu:879-880` 把 `resonance_names_`（原始拓扑名，可能含 `→`、`+`）直接作为 `weight_<partial_name>` 后缀；而 `ResultBuilder.cu:718` 的 `h_<partial>` 已做 `sanitizeROOTName`。rootio 必须原样保留 host 传入的完整分支名、不得二次改名；P2 前用 golden 锁定这一既有差异。若将来要统一 sanitize，需单独做 schema 变更，不能在 rootio 实现里顺手改。
- `EventWriter` `.root`：TTree `mc`，title `ctpwa DIYMC phase-space sample`；每个末态一个 `TLorentzVector` 分支（名=`final_state_order`），可选 `weight/D`。
- `.dat` 输出格式保持现有精度/列序。

### 8.3 验证要求

- 用 PyROOT 和 uproot 两种读取器分别检查：顶层对象名、TTree 分支名/顺序/类型、对象类名、目录结构、bin 数/范围/内容、矩阵维度/元素、空值/缺失对象条件。
- **2D 直方图比对方式**：按物理 bin 坐标 `(x=ix+1, y=iy+1)` 调 `GetBinContent(ix+1, iy+1)`（PyROOT）或对应二维坐标索引（uproot）逐格比对，**不要直接拿裸一维扁平缓冲与 `FitPlot` 数组比**（`TH2F` 内部 `fArray` 含 under/overflow 且 `x` 最快，`FitPlot` 是 `y` 最快），否则会产生假失败或漏掉转置错误。
- 对同一份 `FitResult`/输入，比较旧 ROOT-linked writer 与新 rootio writer 的输出数值：
  - **整数/结构/对象名/目录/分支顺序**逐项一致；
  - **直方图 bin 与 `FitPlot`**：在严格保留 §6.2 的“逐卡 `static_cast<float>` 量化 + `FitPlot` double 累加 + `normFactor` 缩放顺序”前提下，要求**逐位一致（误差 0.0）**；若未来评审决定去掉中间 float 量化改为纯 double 累加，需单独立项说明，此时直方图比较容差单独改为 `float` 精度量级（如 `rel ≤ 1e-6`），不得沿用 `1e-12`；
  - **其余非直方图浮点量**（动量、权重、矩阵、误差矩阵、`integrals`）：建议 `≤ 1e-12` 或逐位一致；`tgen` 同 seed 重放测试沿用现有的 `torch.equal` **逐位相等**。
- **Schema 版本化（v0.2.5 已决，详见 §8.4）**：当前默认输出冻结为 **v1.0**；任何变化必须显式升版/opt-in，不能在默认 `writeResult` 中静默修改；旧脚本与 `tests/` 是硬约束。
- **默认输出与原子写（v0.2.5 已决）**：默认保持 `RECREATE` 直写与现有输出路径语义；原子写/临时文件+rename 作为 **Python/config 层选项**（Python 层传临时路径、close 后 rename），不进入 rootio C++ 默认路径；v1.0 默认 golden 不变。
- **写盘失败不得静默成功**：对 `writeResult`、`writeInterfResult`、`writeMC`（`.root`）做写故障注入（如目标指向 `/dev/full`、目录配额满模拟或 close 阶段错误注入），验证 `close()` 返回 `ROOTIO_EWRITE`、`AnalysisWrite` 在正常路径显式 `close()` 时**抛出异常且不打印“写出完成”日志**（同时验证异常析构兜底不会二次释放崩溃）。

### 8.4 Schema 版本化与默认输出冻结（v0.2.5 已决）

- **默认 schema v1.0 冻结**：§8.1/§8.2 的当前输出即 **v1.0**；对象名/类型/分支/顺序/目录/标题/数值语义全部冻结，默认 writer 不新增对象或字段，也不在 v1.0 中写入额外版本元数据（保持现有脚本与 golden 兼容）。
- **版本规则**：`MAJOR.MINOR`；MAJOR 为破坏性变更，MINOR 为向后兼容的增量（新增可选对象/分支/元数据）。任何 schema 变更必须显式升版、opt-in、同步文档与契约测试；**禁止在 v1.0 默认输出中静默修改**。
- **版本归属与传递链（v0.2.7 修正）**：`schema_profile`（默认 `"1.0"`）从 **Python/config 层**传入，作为 `writeResult`/`writeInterfResult` 的**可选 kwarg**（向后兼容，旧调用行为不变；具体 API 名实现时定）；C++ **host 组装层 `AnalysisWrite`** 按显式 `schema_profile` 决定写出哪些业务对象/元数据（这本来就是它负责的业务策略，见 §4.2）；`RootResultWriter` 只编码 host 结果，rootio C ABI 只按请求序列化对象、**不内置 schema 版本分支**；默认 profile 始终指向 v1.0，直到维护者显式提升。
- **>1.0 元数据/后处理（v0.2.7）**：`rootio_result_open` 增加 `mode="UPDATE"`（§5.5），供 Python/config 层在已写出文件上追加/更新版本元数据或做后处理，**无需 Python `import ROOT`**；>1.0 的版本元数据写接口/对象格式随该版本冻结。v1.0 默认路径仍单次 `RECREATE`、无额外对象。
- **自描述与兼容**：v1.0 保持无额外版本对象，**无版本标记的文件按 v1.0 解析**；任何 >1.0 的输出必须显式自描述（输出中写入版本元数据对象，如 `ctpwa_schema` TTree/TObjString，或经评审确定的 sidecar，具体形式随该版本冻结），Python 层负责读取/校验/版本适配；不做隐式自动升级。
- **原子写/默认输出**：默认 C++/rootio 保持 `RECREATE` 直写，不改为临时文件+rename；原子写作为 **Python/config 层选项**（Python 传入临时路径、`close()` 成功后 rename，并自行处理符号链接/目录权限语义）；默认输出与 v1.0 schema 不变。
- **测试**：v1.0 golden 永久回归；任何 MINOR/MAJOR 有独立 golden 与 schema 契约测试；覆盖版本元数据存在性、无标记按 v1.0 解释、Python 层版本选择/兼容、Python 层原子写选项；默认输出不变。

> 说明：若要求 **v1.0 默认输出本身也写入版本对象**，会改变默认文件结构并影响现有脚本/golden；本版按“默认输出不变 + 无标记按 v1.0 解释 + >1.0 自描述”执行。若需要 v1.0 自描述，应作为单独版本决策（例如新增 v1.1），不静默改动 v1.0。

---

## 9. 测试与验收计划

### 9.1 测试分层

1. **rootio C ABI 单元测试**（新的测试程序/`tests/rootio/`）：
   - 读：TLV 多分支、double/权重、entries、offset/count、分支名覆盖、空树/缺树/类型错误；
   - 写：mc、legends、saved_weight 两种变体、integrals、hist1/2（含空/多目录/2D 行主序）、matrix、axis labels；
   - tgen：seed=0/固定 seed、跨批 RNG 连续、weightMax、base_weights、18 末态限制、gRandom 诊断（含失败路径 `rootio_tgen_diagnostics` 回读与 `TGenPhaseSpaceSource` 字段一致）；
   - 错误路径：非法参数、无法打开文件、缺对象、写失败、未知 ABI。
2. **C++ 主程序 facade 测试**：
   - 无 ROOT include、无 ROOT 链接、无 `libpython` 链接的主测试二进制（含改造后的 `test_result_writer`）：**默认 helper 下由测试 harness 先用独立 runtime CLI 构建/定位 rootio，再启动最小 C++ helper（UDS 或 fd），完成 HELLO 后显式 `bind(desc)` 注入 endpoint**；in-process 仅显式 opt-in（`CTPWA_ROOTIO_MODE=inprocess`）且 probe 通过时才允许通过独立 runtime 入口 `ensure_bound()` 自举；无回调且未 opt-in 时 `ensure_bound()` 必须明确报错（不自动走 in-process）；成功/失败错误类型与上下文；
   - **helper 二进制与连接契约**：`ctpwa-rootio-helper` 的 `ldd` 不含 ROOT/Python/torch/编译器；helper 只加载 `--rootio-so`；UDS 主动 `connect()`/超时/stale socket 清理、HELLO 的 protocol/ABI/root build 版本/PID 校验、stdout/stderr 日志重定向与尾部读取、非法 header/`payload_len > max_frame_bytes` 拒绝，均有正/负向测试；
   - `ensure_bound()` 状态机与并发：多线程同时首次调用只自举一次；Python 回调走 C 回调返回值交付（不反向调 `bind()`）无重入死锁；初始化失败后**同一顶层操作内只尝试一次**（编译子进程调用次数计 1，不重试风暴）；**`bind()` 幂等键**：inprocess 按 `backend+so_path+root_version+abi`、helper 按 `backend+endpoint+root_version+abi`；同键幂等、异键拒绝（同 `so_path` 不同 helper endpoint 必须拒绝）；`Failed` 状态可显式 `bind()` 清错自救；正在 `Binding` 时等待完成后按规则处理；
   - **GIL 释放环境测试**：在 `pybind11::gil_scoped_release` 作用域内触发 rootio `ensure_bound()`，由 pybind 胶水的 `gil_scoped_acquire` 正确重新拿 GIL 调 Python builder，不 segfault；
   - C++ 宿主 wrapper/污染对照（扩展 X09）：正确 env 成功、污染 env 明确 abort/拒绝、无静默混用；
   - Python 入口 `sys.modules` lazy PyROOT 门禁：异 prefix PyROOT 时 in-process 被拒、helper 成功（“拒绝”不扩大成拒绝 helper）。
3. **输出 schema 回归**：
   - 使用现有 `FitResult`/示例，与旧 `RootResultWriter` 输出逐项比对；PyROOT/uproot 双读；
   - 覆盖 `writeResult`、`writeInterfResult`、`writeMC`/`ToyMC.write`；
   - 覆盖空 bkg、无 truth、无 error、空 partials、2D/1D、多目录。
   - **Schema 版本化（§8.4）**：v1.0 默认 golden 永久回归；无版本标记文件按 v1.0 解析；构造 >1.0 版本（含显式版本元数据）验证版本选择/读取/拒绝不兼容；确认默认输出对象/分支/顺序与 v1.0 完全不变（默认输出不加版本对象）；`schema_profile` 默认 1.0、未知版本拒绝、`UPDATE` 追加/文件不存在报错；`waves` 子集 golden 回归。
   - **默认输出/原子写**：默认 `RECREATE` 直写行为与失败语义不变；Python 层原子写选项（临时路径 + close 后 rename、符号链接/目录权限处理）独立测试，不纳入默认 v1.0 golden。
4. **端到端**：
   - **默认 helper 全链路**：不设置 `CTPWA_ROOTIO_MODE`（或显式 `helper`），所有 fit / `writeResult` / `writeInterfResult` / `writeMC` / `toymc` / `tgen` 测试在 helper 上通过；断言主进程 `/proc/self/maps` 未加载 `libCore`/目标 ROOT，helper 为干净目标 ROOT；
   - 小样本 CPU/GPU fit → `writeResult` → 读回校验；与旧实现 A/B；
   - ROOT 数据输入、权重（常数/dat/ROOT 分支）、phsp 读取；
   - `toymc`/`tgen` 生成与写出；
   - 失败注入（写盘/close 失败必须显式抛错且不打印完成日志、缺 rootio、ABI 不匹配、缓存损坏）；
   - **真实环境探针（§7.2 第 6 项，仅 in-process opt-in）**：构造会让 ROOT 初始化触发 `Fatal`/`abort()`（`SIGABRT`）或 OpenSSL 不兼容的污染环境，断言探针子进程返回非零/负信号退出码而**主进程全程存活**；显式 `CTPWA_ROOTIO_MODE=inprocess` 请求必须报错并建议改用默认 helper；默认 helper 路径不运行探针且正常读写。
   - **探针库复现（新增）**：① 在 X06 `ctpwa_host|none|6.40` 场景（宿主仅映射 `libcrypto` 3.5）下，探针必须按父进程 maps 复现该 `libcrypto` 后失败（不能因新子进程改用目标 3.6 而假通过）；② 在 `import ssl`/`torch` 使宿主 `libcrypto`+`libssl` 3.5 都映射的 X06 场景下，探针复现两者后应得到与主进程一致的**成功**结果（不能误杀 in-process）；③ 若主进程已加载异 prefix/异版 `ROOT`/`cppyy`，或探针无法安全复现已加载库，则 in-process 不可用（默认 helper 正常；显式 in-process 报错）；同 prefix 同版本 PyROOT 共存仍按 X06 基线允许（需探针复现其库并通过门禁）。
   - **helper 干净环境**：helper 进程注入 test hook，断言其 `/proc/self/maps` 不含宿主 `torch`/`_cpu`/`_cuda`/`ctpwa` 包及宿主 `libcrypto`（仅目标 ROOT 自己的库）；静态检查禁止 `python -m ctpwa.rootio_helper`/`rootio_runtime` 入口。`TGenPhaseSpaceSource` 错误路径的诊断字段（`lastGRandomSwapped`/`Restored`/`gRandomRestoreCount`）在 in-process 与 helper 下都必须保留。
5. **跨版本 / 部署矩阵**（延续原型测试）：
   - 6.40.02 ↔ 6.42.02 文件互读、切换、原地升级、死缓存；
   - X03 全 ROOT 库 maps 强断言；
   - X06 固定 CTPWA Python 宿主矩阵（含 `plain`/`ssl`/`torch`/PyROOT lazy/init）；
   - X07 lazy PyROOT 门禁；
   - X08/L11 环境归因；
   - **默认 helper 路径**下 X06 风险组合（`plain`/`ssl`/`torch`/同版本 PyROOT 等）必须全部成功；in-process opt-in 路径必须由探针按库复现结果成功或明确报错，绝不静默错绑；
   - 并发冷/暖启动、缓存 key/ABI bump、libCore build-id 变更。
6. **构建/静态门禁**：
   - 无 ROOT 环境构建 `_cpu.so`/`_cuda.so` 成功；
   - `readelf -d` 无 ROOT `DT_NEEDED`；`nm -u` 无 ROOT 符号；
   - `ctpwa-rootio-helper` 的 `ldd` 无 ROOT/Python/torch；rootio 缓存命中/共享预热/`CTPWA_ROOTIO_SO`/helper `--rootio-so` 均执行 §7.6 准入校验（RPATH 可达、SONAME、GLIBC/GLIBCXX）；负向用例能拒绝错版 `.so`；
   - 公共头/`src` 无 ROOT include（允许 rootio 目录和测试专用 ROOT 读取工具）；
   - 主 wheel 在 6.40/6.42 环境下 sha256 一致（“主包不随 ROOT 版本重发”）。
7. **集群 precheck**：
   - **本地 P0–P5 完成后的集群统一测试阶段执行**（v0.2.5 本地优先）；本地阶段仅准备/校验脚本与检查项，不作为本地完成阻塞项；
   - 登录节点 + 计算节点；g++/头文件、SONAME、GLIBCXX、OpenSSL、flock/缓存、rootio 现场编译/加载；若失败，按 §7.5 走 fallback。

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
| Schema | v1.0 默认输出对象名、分支、类型、目录、数值逐项一致（PyROOT+uproot）；>1.0 版本显式自描述/opt-in，默认输出不变；`schema_profile` 默认 1.0/未知版本拒绝、`UPDATE` 追加/文件不存在报错、`waves` 子集 golden 通过 |
| 数值回归 | 小样本 CPU/GPU fit + writeResult 与旧实现 A/B 一致；既有 CPU/GPU 测试不回归 |
| 跨版本 | 6.40.02/6.42.02 互读、切换、原地升级、死缓存均通过 |
| 环境安全 | **默认 helper** 下 X03/X06/X07/X08/X09 适配版通过；无静默混用；helper `ldd` 无 ROOT/Python/torch，maps 不含宿主 torch/ctpwa/宿主 libcrypto，runtime/helper 入口均非 `python -m ctpwa.*`；helper 经 §7.6 准入校验；in-process opt-in 时异版 PyROOT/libCore 被拒绝、同 prefix 同版本 PyROOT 允许、探针按父 maps 复现已加载 ABI 库（覆盖 X06 `none`/`ssl`/`torch` 三态） |
| 部署（本地） | 固定宿主矩阵结果记录；**默认 helper 全链路通过**；可用的 wrapper/in-process opt-in 路径额外验证；**本地环境完整验收通过**；集群 precheck/作业验证留到后续集群统一测试阶段 |
| 文档/接口 | 公开 API 兼容（或明确版本化变更）；help/README/doc 与行为一致 |

---

## 10. 分阶段实施计划（建议）

> 时间为粗略估计，含实现/测试/评审，不含外部等待；可按维护者优先级裁剪。

| 阶段 | 内容 | 主要交付 | 退出条件 | 估计 |
|---|---|---|---|---|
| **P0 设计与契约冻结（含 helper spike）** | 评审本文档；冻结 ABI v2、§8 schema **v1.0** 与 §8.4 schema 版本化/默认输出规则；前置独立 commit 修复 `DataReader` `fileinfo` 越界并加单测；**用纯 C++ 极简二进制协议做 1–2 天 helper spike**（验证默认 helper 的 `open/write/close` 多步句柄、10⁵–10⁶ 事件批量读写耗时、孤儿回收与 32B header 方案；性能不达标则优化 helper，不切换默认模式）；确定独立 runtime/helper 入口、helper 启动归属与 in-process opt-in 探针方案（§4.3/§7.2/§7.4）；新增 `rootio_abi.h` 草案与 facade 骨架 | 设计批准、契约测试清单、`fileinfo` 越界独立修复 commit、helper spike 性能/协议结论、独立入口与 opt-in 探针方案、schema v1.0 冻结/版本化方案 | 维护者确认接口/schema；**默认 helper 已定（v0.2.4），spike 只验证可行性与性能目标** | 3–4 天 |
| **P1 rootio v2 + facade + helper 默认后端** | 实现 `rootio_reader`/`rootio_result`（含 `RECREATE/UPDATE`）/`rootio_tgen`/`write_mc`；C++ facade（`ensure_bound()` 状态机 + **按 backend 的 bind 幂等键/Failed 恢复**、pybind 胶水独立 TU、**default helper backend**：RPC 客户端、**最小 C++ helper（只 dlopen `--rootio-so`，不链 ROOT/Python/torch）**、fd+UDS 双端点、HELLO 握手、32B 协议 + 帧长度上限、日志文件、clean env、expected parent PID/`PDEATHSIG`/EOF）；独立 runtime 入口先构建 rootio；helper 干净环境/ldd 测试；链接库 `Hist`/`Matrix` + `-z defs`；`package_data`/wheel 检查；不再使用原型 v1 API。**in-process backend/探针留给 P4（opt-in）；P1 只留接口骨架** | `ctpwa/rootio_src/`、`rootio_abi.h`、`RootIO.h/.cpp`、`RootIOBackendHelper.cpp`、最小 C++ `ctpwa-rootio-helper`、独立 runtime 入口、pybind 胶水、测试 | 所有 API 功能/负向测试在**默认 helper** 下通过；helper `ldd`/干净环境/HELLO/帧校验/日志测试通过；纯 C++ 测试用 harness（runtime CLI 构建 → helper UDS → bind）通过；无回调未 opt-in 时 `ensure_bound()` 明确报错；v2 在 6.40/6.42 helper 跨版本通过 | 7–10 天 |
| **P2 输入/输出迁移** | `DataReader`（含单次调用作用域内 reader 句柄复用）/`BatchIntegrals`/`EventWriter` 切 rootio；`RootResultWriter` host 编码+rootio；`AnalysisWrite` 显式 `close()` 与错误处理适配；`rootio_result_open` mode/UPDATE；schema v1.0 回归；**Python/config 层 `schema_profile`（可选 kwarg，默认 1.0）/输出选项（原子写包装）默认不变**；`waves` 子集回归 | 迁移代码、golden 测试、Python 输出选项/ schema profile 接口 | 旧/新输出 schema/数值一致；写盘失败负向测试通过；CPU/GPU 回归在**默认 helper** 下执行；改造后的 `test_result_writer`（不链 ROOT、不链 `libpython`；runtime CLI 构建 → helper harness → `bind(desc)`）通过 | 5–8 天 |
| **P3 直方图与 host 解耦** | `Figure.cuh/.cu`/`ResultBuilder` 去 `TH1F/TH2F`（保留 GPU 分 bin kernel，host 侧逐卡 `float` 量化与布局映射）；**删除旧 `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` + `CalculateMassHist`/`AngleHist`/`DalitzHist` 与死 helper**；公共头去 ROOT（tgen 相关除外，见 P4）；`RootResultWriter` 去除 TFile | host bin 输出与累加、契约更新、旧接口删除 | 已迁移模块及公共头无 ROOT include/可编译（`TGenPhaseSpaceSource`/`ToyMC` 除外，留待 P4）；直方图 bin 与旧逐位一致；旧接口无残留引用（默认 helper 回归） | 4–6 天 |
| **P4 tgen/ToyMC + in-process opt-in/部署** | `TGenPhaseSpaceSource` 切 **rootio_tgen 句柄**（保持句柄，不做 GENBOD 替换）；`ToyMC`/bindings 回归；**in-process opt-in backend + 真实环境探针**（X06 `none`/`ssl`/`torch` 三态、同版本 PyROOT、异 prefix→helper）、wrapper 支持；helper 生产加固；**§7.6 产物准入校验（DT_RPATH/SONAME/GLIBC/GLIBCXX）与共享缓存预热**；cache key build-id/自检锁优化；准备集群 precheck 脚本（本地阶段不执行集群验收） | tgen 迁移、in-process opt-in/probe、wrapper、helper 加固、§7.6 准入校验、CI 矩阵、集群 precheck 脚本 | tgen 语义/测试通过；默认 helper X06 风险组合成功；§7.6 负向准入测试通过；in-process opt-in probe 拦截测试通过；C++ host 测试通过；集群 precheck 脚本就绪 | 5–8 天 |
| **P5 本地收尾验收** | `setup.py` 删 ROOT；无 ROOT 构建/运行；完整 CPU/GPU pytest + golden；真实小样本 fit/writeResult；schema v1.0/版本化与 Python 输出选项测试；本地文档 | 本地可发布候选、本地验收报告 | **主扩展整体无 ROOT include/编译/链接**；§9.3 本地门槛通过；本地程序完善 | 4–6 天 |

依赖关系：P0 → P1 → P2/P3（P3 部分可并行）→ P4 → P5。**默认 helper 在 P1 落地**，P2/P3 回归与端到端默认走 helper；**in-process opt-in backend 与真实环境探针在 P4 落地**，P2/P3 不依赖 in-process。注意 `TGenPhaseSpaceSource.cu`（以及调用它的 `ToyMC`/`ToyMCBindings` 路径）在 P4 之前仍依赖 ROOT 实现；`ToyMCBindings.cu` 本身不直接 include ROOT 头。**P3 只能要求“已迁移模块和公共头无 ROOT”，主扩展整体零 ROOT 编译/链接的硬门槛必须在 P4 完成后的 P5 验收**。过渡期注意 §6.4 的双栈窗口；P5 前必须完成 ROOT include/link 清理，否则“主包零 ROOT”不成立。

> **本地优先（v0.2.5）**：P0–P5 以本机/本地环境完善与验收为目标；**集群登录/计算节点 precheck、X06 集群矩阵、集群作业 smoke 作为 P5 之后的独立“集群统一测试”阶段**（§7.5/§9.1 第 7 项/§11 第 12 项），不阻塞本地收尾；本地阶段只准备 precheck 脚本与检查项。

---

## 11. 风险、开放问题与待决策项

1. **默认运行模式（v0.2.4 已决：helper 默认，最稳定优先）**
   - 决定：默认 **helper**（原选项 B）；helper 在干净目标 ROOT 进程运行，不依赖宿主 ROOT/PyROOT/OpenSSL/GLIBCXX 兼容性；**in-process 仅显式 opt-in**（`CTPWA_ROOTIO_MODE=inprocess` + 真实环境探针通过），不作为默认或自动 fallback。
   - P0 helper spike 只验证默认 helper 的性能/协议/孤儿回收；若 helper 批量 I/O 开销偏大，优先优化 helper（批量/连接复用/大数组 `memfd`），**不因此把默认切回 in-process**。
   - 集群/CI/端到端默认全部走 helper；仅显式 opt-in 时验证 wrapper/in-process 路径。
2. **loader 放置（v0.2.7，配合 helper 默认）**：采用 Python 构建层（`rootio_runtime.py`）+ C++ facade 的 `ensure_bound()` 惰性自举：**默认 helper** 由 Python builder 先构建 rootio，再创建 socketpair/启动最小 C++ helper；纯 C++ 测试默认由 harness 先调用独立 runtime CLI（`ctpwa-rootio-runtime --ensure --json --parent-pid <pid>`，**不得 `python -m ctpwa.*`**）构建/定位 rootio，再启动 helper（UDS 或 fd）并 `bind(desc)` 注入 endpoint；无 Python 回调且未显式 opt-in inprocess 时 `ensure_bound()` 明确报错（不自动 in-process）。仅显式 `CTPWA_ROOTIO_MODE=inprocess` 时，才通过独立 runtime 入口获取 in-process 描述符，**不把 detection/build/cache 用 C++ 重写一遍**。helper 自身不构建 rootio，只加载 `--rootio-so`（§7.4）。
3. **helper 协议细节（v0.2.7 已闭环；默认后端）**：常驻模型/编码/启动归属已定（§7.4）；新增/收紧：**最小 C++ helper 只加载 `--rootio-so`、不链 ROOT/Python/torch**；**`fd:<n>` 与 `uds:<path>` 双端点 + 主动 connect**；**HELLO 握手**校验 protocol/ABI/root 版本/PID；**stdout/stderr 重定向日志文件**与错误尾部读取；**帧头/`payload_len` 上限校验**；**超时**暂按建议默认（读/write 批 120s、build/check 300s，经 Python/config 可配；超时杀 helper、明确报错、不自动续写）。helper 崩溃/超时后的用户可见错误与重试策略在本地完善阶段用测试锁定，集群阶段按性能数据调优。
4. **`TGenPhaseSpace` 策略（v0.2.4 已决：保持 rootio 句柄）**：保持 `rootio_tgen`/`TGenPhaseSpace` 路径，不切换内部 GENBOD；现有 `tgen` 语义、18 末态限制、seed/`gRandom` 诊断与可复现结果保持不变；`GenbodPhaseSpaceSource` 仅作为独立生成器保留，不替换 `TGenPhaseSpaceSource`。
5. **输出 schema 版本化（v0.2.5 已决，v0.2.7 补齐传递链）**：默认输出冻结为 **v1.0**（§8.1/§8.2 完全不变，默认输出不新增版本对象）；任何变更显式 `MAJOR.MINOR` 升版 + opt-in；Python/config 层通过可选 `schema_profile`（默认 `"1.0"`）传入，C++ host 组装层 `AnalysisWrite` 按 profile 选择业务对象，rootio C ABI 只序列化、不内置版本分支；>1.0 输出必须自描述，无标记文件按 v1.0 解析；Python 层需要追加/更新时可经 `rootio_result_open(mode="UPDATE")` 走 helper/rootio（不 `import ROOT`）；详见 §8.4/§5.5。若要求 v1.0 默认输出本身也带版本对象，属于单独版本决策，需先确认。
6. **旧 `MassHistConfig` 等接口（v0.2.4 已决：删除）**：`MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` 与 `CalculateMassHist`/`CalculateAngleHist`/`CalculateDalitzHist` 无源码调用方，P3 直接删除（连同只服务它们的私有 helper）；不保留纯 host 兼容层，不保留 ROOT 版本。
7. **RootResultWriter 公共界面（已决）**：按推荐默认执行——保留类名与现有公共方法签名（减少 `AnalysisWrite` 迁移量），删除 `file()` 访问器（当前源码无外部使用）；仅增加正常路径显式 `close()` 调用习惯（§5.5/§6.3）。
8. **rootio 缓存身份（v0.2.7 收窄）**：项目平台固定为 Linux x86_64 + glibc ≥ 2.34（README 已限定），不需要跨 macOS/Windows 抽象。缓存 key 保留 `libdir` realpath（`DT_RPATH` 写死路径）；加入 `libCore` build-id（优先纯 Python 解析 ELF `.note.gnu.build-id`，不依赖外部 `readelf`）或 `RVersion.h`/`libCore` hash；缺失时回退 `sha256` 或 `size+mtime`（顺序写死在 `build.json`）。外部 `readelf`/`objdump` 仅作可选交叉校验；产物准入按 §7.6。
9. **预编译 rootio 矩阵 fallback（v0.2.6 已否决：不做版本矩阵）**：**不维护“ROOT 版本 → rootio 二进制”的预编译矩阵**。原因：ROOT 会持续更新且无法预测；CTPWA 稳定版可能长期不更新，用户升级 ROOT 后应当**按当前目标 ROOT 重新编译 rootio**，而不是寻找某个预编译版本。当前方案：随包分发 rootio **源码** + 按目标 root 身份（版本/prefix/libCore build-id/库栈）现场编译并缓存；ROOT 变化 → cache key 变化 → 自动重编；主扩展 C ABI 不变、无需重发 CTPWA；rootio 只依赖少量稳定 ROOT API，若未来出现源码级破坏性变更，只需更新/补丁 rootio 源码，不动主扩展。无编译器的特殊节点可选用“**同目标 ROOT 环境**的登录节点/构建容器预编译到共享缓存”（仍按 root 身份校验、ROOT 更新即重编），或提供工具链/私有 conda ROOT；不维护版本矩阵，也不作为跨版本 fallback。
10. **原子输出（v0.2.5 已决：默认输出不变，Python 层可选）**：默认保持 `RECREATE` 直写，不改 C++/rootio 默认路径（兼容现有路径/符号链接语义）；如需要原子写，由 **Python/config 层选项**实现（Python 传临时路径、`close()` 成功后 rename，并自行处理符号链接/目录权限）；默认 v1.0 输出与 golden 不变（§8.4/§8.3）。
11. **静态契约测试更新**：`tests/contracts/test_architecture.py` 等会因 `RootResultWriter`/`AnalysisWrite` 改动而失败；需同步更新而非删掉保护。
12. **集群统一测试（v0.2.5：本地完成后进行）**：本文部署建议基于本机/conda 环境；**先把本地程序完善并通过 P0–P5 本地验收**，再在集群统一测试阶段执行 `cluster_precheck.sh`（含 OpenSSL/GLIBCXX/libCore）、X06 集群矩阵和至少一次真实作业验证；集群结果不阻塞本地收尾。

---

## 附录 A：当前 ROOT 使用文件清单与迁移优先级

| 对应阶段（§10） | 文件 | 说明 |
|---|---|---|
| P1（API）/ P2（迁移） | `src/output/RootResultWriter.cu` / `include/output/RootResultWriter.h` | P1 实现 rootio result C API；P2 迁移 writer host 编码与 schema golden 测试（去 `TFile`/`file()`） |
| P2 | `src/app/AnalysisWrite.cu` | 结果写出协调；调用 `RootResultWriter`；正常路径显式 `close()`、错误路径/RAII、写盘失败抛错 |
| P3 | `src/app/ResultBuilder.cu`、`src/output/Figure.cu`、`src/output/Figure.cuh` | 去临时 TH1F/TH2F，复用 GPU `hb` 并保留逐卡 `float` 量化与布局映射；删除旧 `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` 与 `CalculateMassHist`/`AngleHist`/`DalitzHist` 及死 helper；影响直方图 bin 数值 |
| P2（`fileinfo` 越界修复在 P0 独立 commit） | `src/io/DataReader.cu`、`src/fit/BatchIntegrals.cu` | 输入四动量/权重/entries；保留参数 2/3 真实角色、单次作用域 reader 复用与错误映射 |
| P2 | `src/io/EventWriter.cu` | mc 写出；`.dat` 不动，`.root` 走 `rootio_write_mc_events` |
| P4 | `src/io/TGenPhaseSpaceSource.cu` / `.h`、`src/io/ToyMC.cu`、`src/io/ToyMCBindings.cu` | tgen 状态/RNG 复杂；在 rootio_tgen 完成后迁移 |
| P2 | `src/io/DataReader.cu` 权重分支、`include/app/AppSupport.h` | `AppSupport.h` 调用 `readWeightValuesFromFile`，随 DataReader 在 P2 完成迁移（`sanitizeROOTName` 纯 host 保留） |
| P3（非 tgen 头）/ P5（全量） | `include/app/Analysis.h`、`include/output/Figure.cuh` 等公共头 | P3 删除非 tgen 公共头的 ROOT include；P5 全量无 ROOT 构建门禁 |
| P2–P3 | `tests/cpu_backend/test_result_writer.cpp`、`tests/contracts/*` | `test_result_writer` 在 P2 改为不链 ROOT/无 Python 自举；契约测试随对应模块迁移同步更新 |
| P1（打包）/ P5（去 ROOT flags） | `setup.py`、`MANIFEST.in`、`ctpwa/__init__.py`（loader 接入） | P1 加 `package_data` 打包 `ctpwa/rootio_src` 并在 `__init__.py` 注册 builder 回调/写 `CTPWA_PYTHON_EXE`；P5 最后从 `setup.py` 移除 ROOT 构建 flags |

---

## 附录 B：根因与已有证据索引

> 说明：下列 `tmp/rootio_autobuild/...` 路径为本机实验目录（`tmp/` 已被 git 忽略、未入库）。在其他 clone 机器上阅读时，这些实验记录需从原实验机获取；源码路径（`setup.py`、`src/...`、`include/...`、`tests/...`）均在仓库内。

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

> **历史表勘误（v0.2.3，原文保留）**：B1 中 `ToyMCBindings.cu` 本身没有 ROOT include（ROOT 依赖经 `TGenPhaseSpaceSource` 实现）；B4/C7 中的 `python -m ctpwa.rootio_runtime` 入口方式已改为不 import `ctpwa` 包的独立入口（避免子进程加载 torch/后端）；B6 的 `SetSeed` 签名是 `ULong_t`（低 32 位生效来自内部 `UInt_t` 状态）；B7 的 `PR_SET_PDEATHSIG` 补充了 launcher 传入 expected parent PID 与“绑定父线程”语义；B10 的探针还需复现主进程已加载的 ABI 敏感库，不能只继承环境变量；B11 的 32B header 补齐了 `reserved` 4B；C3 的 `RootResultWriter.cu:130` 应为 `:205`（`writeInterfWeights` 的 `tree->Write()`）。对应正文与 §13.5 已修正。

### 13.3 Draft v0.2.1 小修（2026-12-24）

| 编号 | 涉及小节 | 修订内容 |
|---|---|---|
| A1（架构） | §4.1、§4.4 | 新增“以 Fit 为例”的旧/新端到端链路、逐层对照表与触发时机速查表；明确 `ConfigParser → DecayInfo → RuntimeSpec/FitExecutionPlan/AmplitudeRuntime → analysis → FitResult → RootResultWriter → rootio → result.root` 的职责边界 |
| A2（触发范围） | §0、§4.3、§5.7、§13.2 B4 | 修正“纯 `.dat` 路径绝不触发”的表述：只有**无任何 `.root` 读写/`tgen`** 的路径不触发；`.dat` 输入不触发，但 Fit 的 `writeResult` 写 `.root` 仍会触发 rootio |

> 本小修只补架构与触发范围，不改变 v0.2 已冻结的 ABI / schema 设计；上一轮 review 中涉及的 helper 入口、GIL、`BuildDescriptor`、`PR_SET_PDEATHSIG` 与 close 错误传播等接口问题仍待决策（见 §11）。

---

### 13.4 Draft v0.2.2 修订记录（2026-12-24）

> **勘误与历史保留说明**：为保持修订历史可追溯，上方 §13.3 保留 `8abfd64` 提交时的原文未改。其末尾备注中“……仍待决策（见 §11）”在 v0.2.1 里是**悬空引用**（当时 §11 并未列出 helper 入口、GIL、`BuildDescriptor`、`PR_SET_PDEATHSIG` 与 close 错误传播这几条）。本版（v0.2.2）已在正文解决 GIL、`BuildDescriptor`、close 错误传播与 `PR_SET_PDEATHSIG` 设计，并把真正剩余的 helper 超时参数问题明确写进 §11 第 3 项。

本版对照最新源码复核，解决 **5 个实质问题** 与 **6 处一致性/历史兼容问题**：

| 编号 | 涉及小节 | 修订内容 | 依据 / 解决问题 |
|---|---|---|---|
| B8（数据安全） | §0、§5.5、§5.7、§6.3、§8.3、§9.1 | **正常路径显式 `close()` 并捕获写盘错误**：rootio `rootio_result_close` 用临时 `SetErrorHandler` guard 捕获 `kError`/`kSysError` 级写错误并返回 `ROOTIO_EWRITE`；`AnalysisWrite` 在打印完成日志/刷新账本前显式 `close()`；析构仅在异常/未关时兜底（幂等，绝不 double-free）；更新 `AnalysisWrite.cu:492` 旧注释 | 现有 `AnalysisWrite.cu:492` 与 `:913-916` 正常路径完全靠析构关文件且先打印成功日志；v0.2 规定“析构吞错”会在磁盘满/quota 超限时静默产出残缺文件却报成功 |
| B9（自举安全） | §4.3、§5.7、§9.1 | **`ensure_bound()` 两 TU 隔离 + C 回调返回值 + 状态机与失败节流**：`RootIO.cpp` 只持纯 C 函数指针回调（不含 `py::function`）；pybind 胶水单独 TU 并在回调首行 `gil_scoped_acquire`；回调通过 `BuildDescriptor*` 出参返回、**不反向调 `bind()`**；用互斥锁状态机替代“抛异常即重试”的裸 `std::call_once`；失败在**同一顶层操作代次内只尝试一次**；`Bound` 后锁定 backend 与 `so_path` | 旧写法若回调存 `py::function` 会迫使无 Python 的 `RootIO.cpp` 依赖 `libpython`（`test_result_writer` 链不上）；外层若 `gil_scoped_release`（仓库 `ObjectiveBindings.cu:312-333` 已有此用法）调 Python 会 segfault；回调内调 `bind()` 会重入死锁；`std::call_once` 失败后下次重调会造成批内编译重试风暴 |
| B10（进程存活） | §4.3、§7.1、§7.2 第 6 项、§9.1、§10 P1 | **新增强制“真实环境探针子进程”**：继承主进程 `LD_LIBRARY_PATH`/`LD_PRELOAD`/`ROOTSYS`（不剥离）在独立子进程试 `dlopen + rootio_check + 最小读`；退出码 0 才允许主进程 in-process；非零（含信号 `-6`/`SIGABRT`）直接路由 helper，主进程绝不亲自试 `dlopen`；与剥离环境的“缓存文件自检”职责区分 | X08 实测 ROOT 初始化失败为 `abort()`（`rc=-6`），主进程内 `try/catch` 拦不住，无法“主进程先试再 fallback helper”；而干净环境的暖缓存自检通过不代表主进程污染环境可加载 |
| B11（helper 落地） | §5.7、§7.4、§10 P0–P3、§11 第 1/3 项 | **定死 helper RPC 客户端与协议**：RPC 客户端在 C++ `RootIOBackendHelper.cpp`（无 pybind/msgpack 依赖，纯 C++ 测试也能用）；通道默认 `socketpair` fd 继承；协议定为自研 32B 定长小端 header + 显式 POD 字段编码（**不引 msgpack**）；大数组默认整批字节流（spike 证明拷贝瓶颈后再开 `memfd`）；P0 加入 1–2 天 helper spike 提前拍板 §11 默认模式；P2/P3 回归注明“同 ABI 栈或 wrapper 环境”前提 | v0.2 写“JSON 或 msgpack”会引入未链接的 msgpack 依赖，RPC 客户端归属与实现语言未定义；§11 把默认模式决策押到 helper 性能上，却到 P4 才实现 helper |
| C7（一致性） | §4.3 Layer 1 | 删除“未来把构建迁到 C++ / 另设 `ctpwa-rootio-build` CLI”旧句，明确纯 C++ 宿主也复用 `python -m ctpwa.rootio_runtime` CLI | 与本节同段“无 Python 测试走 `python -m ...` CLI 子进程”表述自洽 |
| C8（句柄生命周期） | §5.3 | reader 句柄复用严格限制在**单次顶层调用作用域内的栈上 RAII 对象**，禁止跨调用全局 `static` 缓存；`read_tlv_block`/`read_double` 每次调用独立设置 `SetBranchStatus`/地址防串用 | 防止 fd 泄漏（`Too many open files`）、同名文件替换后读已 unlink 旧 inode，以及 `TLorentzVector*` 与 `double*` 分支地址串用 |
| C9（文档引用/笔误） | 头部第 6 行、§4.4、§1.1、附录 B | `[README.md](README.md)` 改为 `../tmp/rootio_autobuild/README.md` 并注明未入库；§4.4 函数名 `rootio_result_saved_weight` 改为 `rootio_result_write_saved_weight`；§1.1 概述与 §3/§4.4 对齐；附录 B 注明 `tmp/` 路径仅本机存在 | 文档移入 `doc/` 后原相对链接指向不存在的 `doc/README.md`；函数名与 §5.5 定义不一致 |
| C10（编号与开放项） | §11 第 1/3/7 项、附录 A | 附录 A 列名由易混淆的“优先级 P1/P2/P3”改为“对应阶段（§10）”并与 P0–P5 逐项对齐（拆清 `setup.py` 的 P1 打包与 P5 去 ROOT flags）；§11 第 3、7 项移除已拍板子项，第 1 项绑定 P0 spike 拍板；§13.3 悬空引用在本节明确更正（不改写历史表） | 附录 A 的 P1/P3 与 §10 的 P1–P5 同名不同义；§11 与 §7.4/§6.3 已决结论重复冲突 |

---

### 13.5 Draft v0.2.3 优化记录（2026-12-24）

本版针对 “runtime/helper 入口、探针代表性、helper 启动归属与剩余事实错误” 做收口；不改变 ABI/schema 主体：

| 编号 | 涉及小节 | 优化内容 | 理由 |
|---|---|---|---|
| O1（独立入口） | §4.3、§6.1、§7.4、§9.1、§10、§11 第 2/3 项 | 禁止 `python -m ctpwa.rootio_runtime` / `python -m ctpwa.rootio_helper`；runtime/探针/helper 改为不 import `ctpwa` 包的独立脚本/console 命令（entry point 不得指向 `ctpwa.*`）或独立 C++ helper；纯 C++ CLI fallback 通过 `CTPWA_ROOTIO_RUNTIME` 或 PATH 上的独立入口，并传 `--parent-pid` 供探针读取父进程 maps | `python -m ctpwa.*` 会执行 `ctpwa/__init__.py`，立即 import torch、探测/加载 `_cpu`/`_cuda` 并映射宿主库；对纯 C++ fallback 是重依赖，对 helper 则直接破坏干净目标 ROOT 隔离（C7 的 `-m` 方式修正） |
| O2（探针代表性） | §7.2 第 6 项、§9.1 | 探针除继承环境外，必须复现主进程 `/proc/self/maps` 中已加载的 ABI 敏感库（`libcrypto`/`libssl`/`libstdc++`/`libgcc_s` 等）再 `dlopen`；Python callback 路径由父进程直接传 maps/模块；纯 C++ CLI fallback 通过 `--parent-pid` 读取父 C++ 进程 maps（不能读自己的）；无法复现（异 prefix/异版 ROOT/PyROOT、CUDA、复杂 preload 等）时禁止 in-process；同 prefix 同版本 PyROOT 共存仍按 X06 基线允许；缓存 key 加入已加载库指纹；补 X06 + host `libcrypto` 假阳性测试与 `import ssl`/`torch` 双库复现成功测试 | 仅继承环境变量无法复现主进程已映射的宿主 OpenSSL 3.5；新探针会加载目标 3.6 而假通过，随后主进程 in-process 仍失败/abort（B10 的遗漏）；CLI fallback 子进程的 maps 不等于主进程 maps |
| O3（helper 归属与协议） | §4.3、§5.7、§7.4、§11 第 3 项 | 明确 helper 启动归属：正常 Python builder 创建 `socketpair` 并启动 helper，C++ 只接管 endpoint；纯 C++ helper 测试由 harness 启动并 `bind(desc)` 注入；CLI fallback 仅 in-process。`PR_SET_PDEATHSIG` 增加 expected parent PID 与父线程语义；协议 header 补 `reserved` 4B，字段合计 32B | v0.2.2 未定义谁创建 socketpair/启动 helper；`getppid()` 缺少 expected PID 无法覆盖 prctl 前竞态；Linux PDEATHSIG 绑定父线程；原 header 字段实际只有 28B |
| O4（tgen 事实与错误路径） | §5.6、§9.1 | 修正 `TRandom3::SetSeed` 为 `ULong_t` 签名 + 内部低 32 位（附 6.40/6.42 实测）；新增异常路径 `rootio_tgen_diagnostics` 回读契约 | 结论数值正确但机制表述错误；rootio 错误返回后若不回读 diagnostics，`TGenPhaseSpaceSource` 的 `last_*`/`restore_count` 会丢失 |
| O5（schema 精确化） | §8.1、§8.2 | 注明 `saved_weight` 仅在 `is_saved_weight==1` 时写（默认 0）、`interference_*`/`integrals` 条件；注明 `writeInterfWeights` 的 `partial_names` 当前未 sanitize、rootio 不得改名 | 避免把 `writeResult` 默认产物写错；防止实现时顺手 sanitize 破坏既有分支名 |
| O6（范围措辞） | §0、§4.2、§5.6 | 明确 `TGenPhaseSpace` 是 rootio 内唯一的 ROOT 原生物理算法例外；把 `PhaseSpaceGenerator` 从“Python 侧自研类”更正为“C++ 类（也通过 pybind 暴露给 Python）” | 与“rootio 不做 physics”的原则保持一致、避免与 `GenbodPhaseSpaceSource` 混淆 |
| O7（阶段与引用一致性） | §5.5、§10、§13.2 勘误 | 修正 `RootResultWriter.cu:130→205`；P1/P2 的“无 Python 测试”改为“不链 `libpython` + 依赖独立 runtime 入口/`bind`”；依赖说明中 `ToyMCBindings.cu` 不直接含 ROOT include；补 §13.2 历史勘误注 | 与源码事实和 v0.2.3 入口方案对齐 |
| O8（PyROOT 门禁与 helper 一致化） | §4.3、§7.2 第 1/3/5 项、§7.4、§9.1 | 明确 `sys.modules` 异 prefix PyROOT 门禁只约束 **in-process**：异 prefix 时禁止 in-process、路由 helper；helper 模式主进程保留 PyROOT、rootio 在干净 helper 加载目标 ROOT；只有强制 inprocess 或 helper 不可用才报错；补“异 prefix PyROOT → helper 成功”测试 | v0.2.2 一方面在 §0/§7.3 把“已导入异版 PyROOT”列为 helper 适用场景，另一方面 §7.2 第 1/3/5 项又写“直接拒绝/直接抛错”，自相矛盾；本版按“拒绝 in-process 混用，不拒绝 helper 隔离”统一 |

---

### 13.6 Draft v0.2.4 决策记录（2026-12-24）

> 本节记录维护者 v0.2.4 决策；**默认模式改为 helper**，并把相关阶段顺序、门禁与验收口径同步到全文。

| 编号 | 决策 | 落点与影响 |
|---|---|---|
| D1（默认模式） | **采用 helper 作为默认/最稳定模式**：所有生产、端到端与默认测试走 helper；in-process 仅显式 `CTPWA_ROOTIO_MODE=inprocess` + 真实环境探针通过时 opt-in，不作为默认/自动 fallback。helper 默认在 P1 落地；in-process opt-in/probe 放 P4 | §0 第 5 项；§4.3 执行后端与默认策略；§4.4 运行期图；§7.2 探针仅 opt-in；§7.3 模式表；§7.4 helper 默认；§9.1/§9.3；§10 P0–P4；§11 第 1/2/3 项。P0 helper spike 只验证性能/协议，不再决定默认模式 |
| D2（TGen 句柄） | **保持 `rootio_tgen`/`TGenPhaseSpace` 句柄**，不切换内部 GENBOD；现有 seed、18 末态、`gRandom` 诊断与可复现结果保持不变 | §5.6 去掉“备选 GENBOD”改记已决；§10 P4；§11 第 4 项 |
| D3（旧接口清理） | **删除** `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` 与 `CalculateMassHist`/`CalculateAngleHist`/`CalculateDalitzHist`（及只服务它们的私有 helper）；不保留纯 host 兼容层 | §2.2 非目标；§3 两行盘点；§6.2/§6.3；§10 P3；§11 第 6 项；附录 A P3 行 |

> 历史修订表（§13.2/§13.4）中“默认模式待定（P0 spike 拍板）”“helper 到 P4 才实现”“P2/P3 回归在同 ABI 栈/wrapper 下”“TGenPhaseSpace 策略待定”“MassHistConfig 待定”等旧表述均由本节 D1–D3 覆盖，以正文为准。

---

### 13.7 Draft v0.2.5 决策记录（2026-12-24）

> 维护者方向：**程序最稳定优先；配置更灵活；CTPWA 作为计算内核，输出/运行选项尽量放 Python/config 层**。helper 设计暂按 v0.2.4 方案推进，详细机制留出理解时间；本地程序完善后再做集群统一测试。

| 编号 | 决策 | 落点与影响 |
|---|---|---|
| P1（稳定性/灵活性分层） | C++/CUDA 计算内核与 rootio 默认路径以稳定、默认行为冻结为第一优先；schema 版本选择、默认输出之外的原子写、超时等放 Python/config 层；不改默认行为 | §0 第 8 项；§2.1 第 8 项；§8.3/§8.4；§11 第 3/10 项 |
| P2（默认输出/原子写） | 保持当前默认 `RECREATE` 直写与现有输出路径语义；原子写作为 Python/config 层选项（Python 传临时路径、close 后 rename，自行处理符号链接/权限）；C++/rootio 默认不改、v1.0 golden 不变 | §8.3；§8.4；§10 P2/P5；§11 第 10 项 |
| P3（严格 schema 版本化） | 默认输出冻结为 **v1.0**（不新增对象/字段/版本对象）；任何变更 `MAJOR.MINOR` 显式升版 + opt-in；版本标识/选择/适配在 Python/config 层；>1.0 自描述，无标记按 v1.0 解析；不隐式升级 | §8.3；新增 §8.4；§9.1 第 3 项；§9.3 Schema 行；§10 P0/P2/P5；§11 第 5 项 |
| P4（预编译 rootio 矩阵） | 原“本地阶段不做、集群阶段再评估”的暂缓意见**已被 §13.8 取代**：否决版本矩阵；rootio 随包源码、按目标 ROOT 身份现场编译/缓存；ROOT 升级即重编；共享缓存仅作同 root 身份的运维预热 | 以 §13.8 与 §11 第 9 项为准；§7.3/§7.5/§6.1/§7.1 已同步 |
| P5（本地优先） | 先把本地程序完善并通过 P0–P5 本地验收；集群 precheck、集群 X06 矩阵、真实作业 smoke 作为 P5 之后的独立“集群统一测试”阶段，不阻塞本地收尾；本地阶段只准备脚本/检查项 | §0 第 6 项；§2.1 第 6 项；§7.5；§9.1 第 7 项；§9.3 部署行；§10 P4/P5 与本地优先注；§11 第 12 项 |
| P6（helper 超时暂定） | 暂按建议默认：读/write 批 120s、build/check 300s；超时杀 helper、明确报错、不自动续写；阈值经 Python/config 可配，本地完善阶段用测试锁定，集群阶段按数据调优 | §7.4；§11 第 3 项 |

> 说明：v1.0 默认输出**不新增版本对象**是本次“默认输出不变”的直接结果；若后续要求 v1.0 文件本身也自描述版本，应作为单独版本决策（如 v1.1）评审，不静默改动 v1.0（§8.4 末注）。

---

### 13.8 Draft v0.2.6 决策记录（2026-12-24）

| 编号 | 决策 | 落点与影响 |
|---|---|---|
| D8（否决预编译矩阵） | **不做随包/维护的“ROOT 版本 → rootio 二进制”矩阵**；rootio 随包分发源码，按用户当前目标 ROOT 身份现场编译/缓存；ROOT 升级 → cache key 变化 → 自动重编 rootio，无需重发 CTPWA；主扩展 C ABI 不变。`CTPWA_ROOTIO_SO` 仅用于指定同一 root 身份的已编译产物/紧急补丁，不是跨版本 fallback；无编译器节点可用“同目标 ROOT 环境的登录节点/共享缓存预热”或提供工具链/私有 conda ROOT | 取代 §13.7 P4 行及 §11 第 9 项中“集群阶段再评估预编译矩阵”的旧表述；同步更新 §0 第 5/6 项、§2.1 第 6 项、§6.1、§7.1、§7.3、§7.5、§11 第 9 项 |

> 本节以根因说明为准：ROOT 更新不可预测，CTPWA 稳定版也可能长期不更新，因此**正确方向是“按目标 ROOT 现场重编 rootio”**，而不是维护预编译版本矩阵；共享缓存只缓存“按当前 root 身份编译好的结果”，ROOT 一变即重编。

---

### 13.9 Draft v0.2.7 评审修正记录（2026-12-24）

> 依据 session `cc0f6d47-733e-44c0-a01b-bdee77320cf9` 对 v0.2.6 的复评，逐项核对后修入；**不改变默认输出/schema v1.0 与既有决策**，只补齐 helper 落地闭环、状态机、schema 传递、产物准入与一致性。

| 编号 | 问题 | 修正 |
|---|---|---|
| R1（helper 构建/加载解耦） | “最小 C++ helper”若自己构建 rootio/链 ROOT 会重犯版本绑定；纯 C++ harness 的 UDS 连接未定义 | helper 固定为最小 C++、只 `dlopen` launcher 传入的 `--rootio-so`、不链 ROOT/Python/torch、不编译；启动方（Python builder / 纯 C++ harness 先调独立 runtime CLI）先构建 rootio；补 `fd:<n>`/`uds:<path>` 双端点、主动 connect、HELLO 握手、stale socket/超时清理（§4.3、§6.1、§7.4） |
| R2（`bind()` 幂等与恢复） | helper 模式下按 `so_path` 判幂等会误连旧 helper；`Failed` 状态无法显式 bind 自救 | 幂等键按 backend：inprocess 比 `backend+so_path+root_version+abi`，helper 比 `backend+endpoint+root_version+abi`；`Unbound`/`Failed` 可 bind，`Binding` 时等待完成后按规则处理（§4.3、§9.1） |
| R3（schema 传递链与 UPDATE） | Python 选 profile 但 C++ 不接收，无法控制写出对象；Python 层追加元数据只能 `import ROOT` 或受 RECREATE 清空 | `schema_profile`（默认 `"1.0"`）作为 `writeResult`/`writeInterfResult` 可选 kwarg，传入 host 组装层 `AnalysisWrite` 选择业务对象；rootio ABI 仍只序列化；`rootio_result_open` 增加 `mode="RECREATE|UPDATE"`（默认 RECREATE，UPDATE 用于追加/更新且文件不存在报错，§5.5、§8.4）；补 `waves` 子集 golden |
| R4（产物准入） | 仅核对 root 身份不够：`DT_RPATH` 写死构建路径、SONAME/GLIBC/GLIBCXX 下限、`CTPWA_ROOTIO_SO` 绕过缓存元数据 | 新增 §7.6：缓存命中/共享预热/`CTPWA_ROOTIO_SO`/helper `--rootio-so` 均校验 ABI/build 版本、`libCore` SONAME、`DT_RPATH` 在本机解析到目标 libdir、GLIBC/GLIBCXX 上限、身份元数据；失败：缓存重编、外部指定直接拒绝；共享预热须同挂载路径 |
| R5（过渡期与检查分层） | 默认 helper 下仍要求“主扩展与 rootio 同版本”已过时；facade 的 maps 检查与 helper 混写 | 默认 helper 下主扩展与 helper 不必同版本，仅 in-process/测试二进制链 ROOT 且 in-process 才要求同版本（§2.3、§6.4）；facade 检查拆为 in-process（ABI/maps/自检）与 helper（endpoint/HELLO/PID）两路（§4.3） |
| R6（helper 日志与帧/命名） | 承诺附 stderr 尾部但未定义去向；不可信 `payload_len` 可致 OOM；`contents_row_major` 命名误导 | helper stdout/stderr 重定向独立日志文件、错误时读最后 64KB（§7.4）；帧头/`payload_len <= max_frame_bytes`（默认 512MB，可配）校验，超限分块；`write_hist2` 形参改名 `contents_y_fast`（§5.5） |
| R7（X06/缓存身份口径） | §9.1 对 X06 写“helper 应成功或明确失败”；缓存身份跨平台表述含糊 | 默认 helper 下 X06 风险组合必须全部成功；in-process opt-in 由探针按库复现成功/明确报错；平台限定 Linux x86_64 + glibc ≥2.34，build-id 优先纯 Python ELF note 解析，缺失回退 `sha256`/`size+mtime`（§9.1、§11 第 8 项） |
