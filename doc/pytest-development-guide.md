# CTPWA pytest 测试体系设计与开发指南（三层方案）

> 状态：**设计稿 v1（2026-12-20）**。本文只做设计与盘点，**尚未改动任何测试/脚本**。
> 盘点基线：`refactor/model-runtime-m1` @ `542baa0`（含 2×A100 多卡验证归档）。
> 涉及范围：`tests/` 下 73 个 `test_*.py`、954 个 pytest 用例；C++ host 测试、golden/fingerprint/A-B/benchmark 工具、集群作业脚本作为外围门禁一并定位，但不改变其用途。
> 相关文档：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md) §7（门禁策略）、[architecture-m2-phase3-4-notes.md](architecture-m2-phase3-4-notes.md)（验证证据）、[free-param-test-plan.md](free-param-test-plan.md)（历史性能实验分层，**不是**本文的测试分层）。

---

## 0. 结论摘要

用户提出的三层目标很明确：**L1 方便开始找 bug 的 debug 层 → L2 主要功能与速度（宽泛）验证层 → L3 3 体/4 体/trans/identical/chains_exact/fit fraction 等具体过程验证层**。考察 73 个文件后，本文建议：

1. **用“目录定层 + marker 选维度”**：
   - 目录：`tests/debug/`（L1）、`tests/functional/`（L2）、`tests/scenarios/`（L3）；`tests/contracts/` 放静态/架构/文档合同（**三层之外**）。
   - marker：层 marker 由目录自动附加；正交维度用 `cpu` / `gpu` / `multigpu` / `large_mem` / `native_float` / `real_data` / `perf` / `slow` / `statistical` / `internal` / `hardware` / `audit`。
   - 旧的 `L0/L1/L2` 文案（8 个测试文件、`conftest.py` 注释、`scripts/run_tests.sh` 的 `-k "L0 or L1"`、`free-param-test-plan.md` 的性能实验 L0–L4）**全部退役或改名**，避免与新 L1/L2/L3 混淆。
2. **L1 Debug**：从现有最快、最单一故障模式的用例抽取 + 补 3 个最小 smoke（数值 NLL/grad/Hessian、fit fraction、writeResult），目标 **18–20 个文件、~150 用例、CPU ≤ 90 s（硬上限 2 min）**；单文件/`-k` 秒级到 10 s，默认 CPU 后端，失败信息自带 backend/device/config/seed/shape/最大误差。
3. **L2 Functional + Speed**：覆盖公共 API、主要函数、代表性数值、写出/Objective/ToyMC 合同；新增 `tests/functional/test_perf_smoke.py`（marker `perf`）：**宽松墙钟上限（约当前实测的 10–50×）+ launch/plan 结构检查 + kernel 资源检查 + 事件规模边界/缩放检查**，只抓“block/grid/polMode/occupancy 写错、漏尾块、量级退化”，不追求精确 benchmark；精确 benchmark 仍留在 `scripts/bench_fitloop.py`、`tests/baselines/benchmark_baseline.py`、`scripts/cluster/perf_probe.py`。
4. **L3 Scenarios**：按物理过程与状态生命周期组织，合并现有 `identical`/`efficiency`/`interference`/`matrix_*`/state 测试并去重；**优先补三类缺口**：① 4 体端到端（NLL/梯度/Hessian + writeResult；fit fraction 需新增带 `phsp_truth` 的 4 体配置）；② `chains_exact` 的 analysis 级等价；③ `trans × fit fraction`、非均匀效率、4 体 fit fraction。重统计/40GB 显存/多卡/原生 float/真实数据拆成 `hardware`/`audit`/`special` opt-in 门禁。
5. **静态源码扫描（收益最大的减负项）**：按粗略统计约 35 个测试文件直接读源码/头文件/构建产物；仅 runtime/plan/boundary 三组 24 个文件里就有 64 个静态用例。建议统一迁到 `tests/contracts/`（或 `scripts/check_arch.py` 类工具），不进 L1–L3 的失败归因；`test_mod_kernel_local_mem.py` 的 `cuobjdump` 资源检查保留并扩展，归入 L2 kernel 健康检查。
6. **不进入 pytest 的资产**：golden 捕获/校验（`capture_static_model_baseline.py`）、fingerprint/A-B、完整 benchmark、C++ host 测试、集群多卡 parity/results、40GB memory monitor、allocation audit —— 继续作为工具/发布/硬件门禁；由 L3/nightly 调用，不塞进 L1/L2。
7. 现状里已发现两个应在迁移前修掉的问题：① `JOBS=5 bash scripts/run_tests_parallel.sh` 时 `test_static_model_baseline.py` 有 2 例失败（单独跑 86 passed/1 skipped/35 s 通过），说明该文件存在并行/负载敏感或共享状态问题；② `scripts/run_tests_gpu.sh` 的 13 个手工批次漏了 `test_forward_ad.py`（GPU 数值相关），且新增文件不会自动进入门禁——marker 化后应自动解决。

**待确认决策**见 §10；确认后按 §9.3 分阶段实施（预计 1 周左右，可与 pytest 层迁移同步进行）。

---

## 1. 目标与设计原则

### 1.1 三层各自回答的问题

| 层 | 回答的问题 | 运行时机 | 失败时希望开发者做什么 |
|---|---|---|---|
| **L1 Debug** | “哪一小块坏了？” | 每次改代码/定位 bug，单文件或 `-k` | 直接改，或带最小复现进入下一步 |
| **L2 Functional + Speed** | “主要功能/API 还对吗？有没有量级退化？” | 每次提交/PR、GPU 门禁 | 对照功能矩阵定位；速度失败先查 kernel/launch/分块 |
| **L3 Scenario** | “3 体/4 体/trans/identical/chains_exact/fit fraction 等具体过程还对吗？” | 合并前、nightly、发布前 | 按过程 `-k` 缩小；必要时回到 L1 最小复现 |

三层不是 unit/integration/e2e 的同义词，也不是 CPU/GPU 的同义词：**层 = 目的 + 运行频率 + 失败诊断粒度**；硬件/耗时/统计属性用正交 marker 表达。

### 1.2 设计原则

1. **一个用例只属于一层**（主层）；跨层需要共享逻辑时抽到 `tests/support/` 的 helper/fixture，不复制测试体。
2. **L1 必须能在一分钟内告诉你“大概是哪类问题”**；L2 必须覆盖主要公共函数并给出宽松的 kernel/速度健康信号；L3 必须保留过程深度与物理不变量。
3. **速度阈值要宽**：默认只抓 10×–50× 量级退化、漏算/串行化/错误 launch 形状；严格 benchmark 对比留给独立工具和 release 模式。
4. **公共 API 优先**：L1/L2 尽量只用 `ctpwa.decayinfo` / `dev` / `analysis` / `toymc` / `backend()` / `build_info()`；必须用 `_internal` 或私有诊断（`_fit_plan`、`_memory_ledger`、`_alloc_ledger`）时显式标 `internal`，避免内部改名把 L1/L2 拖红。
5. **不做假绿**：GPU/特殊构建/真实数据/多卡的 skip 要有预算与清单；不能因为 CPU 构建全绿就宣称 GPU 已测。
6. **测试不污染仓库**：输出/临时配置一律 `tmp_path` 或 `build/`；不在 import 期写文件；不留 `tests/outputs`、`configs/_gen_*.yml`。
7. **迁移优先保测试语义**：先映射、抽路径、加 marker，再搬文件/拆合并；不允许以“重写 pytest”为由删除尚未被新用例覆盖的行为断言。

### 1.3 与旧术语的关系（必须先统一）

- `conftest.py` 注释里的 L0/L1/L2 指“合成数据 / 真实数据”数据层级；`test_structure.py` 等 8 个文件 docstring 里的 L0/L1/L2 是旧“结构/数值/端到端”分层；`doc/free-param-test-plan.md` 的 L0–L4 是性能实验分层。三者都与本文三层**无关**。
- 新约定：**目录/层名用 `debug` / `functional` / `scenario`，marker 用同名；禁止再新增 `L1/L2/L3` 字样的旧式注释**；历史文档保留原文但加注“旧层名，已由 pytest-development-guide 取代”；`scripts/run_tests.sh` 的 `-k "L0 or L1"` 是死示例（实测 0 命中），要删除或改为新 marker 示例。

---

## 2. 现状考察（数据与问题）

### 2.1 规模、运行时间与分布

| 口径 | 结果 |
|---|---|
| 收集规模 | **73 个 `test_*.py`，26,267 行，954 个用例**（`--collect-only`，CPU build） |
| CPU 干净全量 | **890 passed / 63 skipped / 1 xfailed**，约 13 min（`scripts/run_tests.sh` 串行） |
| GPU 单卡 13 批 | **864 passed / 10 skipped / 1 xfailed**（另有 CPU-only audit 6 skipped），约 20 min；新 Phase 3/4 批 48 passed / 303 s |
| 2×A100-40GB 全量 | **888 passed / 65 skipped / 1 xfailed / 0 failed**，1:37:27（job 1231296） |
| `JOBS=5 scripts/run_tests_parallel.sh` | **888 passed / 2 failed / 63 skipped**；2 个失败都在 `test_static_model_baseline.py`；该文件单独跑 **86 passed / 1 skipped / 35.05 s** |

按并行表的逐文件 CPU 时间（不含 GPU init）：

- **41 个文件 ≤ 10 s**（344 个用例，串行合计 166 s）；**61 个文件 ≤ 30 s**（511 个用例，531 s）；
- 仅 12 个文件 > 30 s，贡献其余大部分时间。

最慢的 15 个文件：

| 文件 | 用例 | CPU 时间 | 备注 |
|---|---:|---:|---|
| `test_parameter_plan.py` | 96 | 112 s | 28+ analysis 构造；与 static baseline 期望表重复 |
| `test_phase3_toymc.py` | 20 | 107 s | 50 KB 巨石；统计 + 静态扫描混在一起 |
| `test_forward_ad.py` | 10 | 90 s | 10 次子进程；**未进 GPU 门禁批次** |
| `test_runtime_evaluator.py` | 58 | 64 s | 运行时主功能；keys 硬编码 |
| `test_m2_write_interf.py` | 14 | 51 s | 1514 行；行为 + 3 静态 + 故障注入 |
| `test_static_model_baseline.py` | 87 | 41 s | 慢配置另计（CPU 67–102 s / GPU 313 s）；并行失败 2 例 |
| `test_p2c_hardening.py` | 17 | 39 s | 1389 行；静态 + 账本 + 重初始化 |
| `test_efficiency.py` | 15 | 38 s | fit fraction/效率；与 interference/matrix 重复 |
| `test_state_interleaving.py` | 6 | 35 s | 状态协议；与 m2_state_protocol 重复 helper |
| `test_numerical.py` | 38 | 33 s | 含 1 strict xfail；NLL/梯度/Hessian/golden 混排 |
| `test_cpu_numerics.py` | 15 | 32 s | CPU 镜像；4 体 weights 回归 |
| `test_matrix_validation.py` | 5 | 32 s | 60-toy 统计；平台/噪声敏感 |
| `test_m2_state_protocol.py` | 5 | 29 s | 与 state_interleaving 高度重叠 |
| `test_matrix_errors.py` | 7 | 26 s | 误差矩阵 FD；与 validation 重叠 |
| `test_runtime_isolation.py` | 6 | 26 s | 与 core/evaluator batch 语义重叠 |

### 2.2 结构性问题（审计 73 个文件后的结论）

1. **没有可用的分层/选择机制**：`pyproject.toml` 只有 `testpaths = ["tests"]`；无自定义 marker、无 `addopts`、无 `--strict-markers`。当前只有 `parametrize`（74 处）、`skipif`（14 处）、`xfail`（1 处）。选测试只能靠手工文件列表或 `-k`。
2. **文件名按里程碑而非层/领域**：`test_m2_*`、`test_p2c_*`、`test_phase3_*`、`test_phase4_*`、`test_runtime_*` 等；单个超大文件常同时含 L1/L2/L3 内容和静态扫描（`m2_write_interf` 1514 行、`m2_boundaries` 1469 行、`p2c_hardening` 1389 行、`p2c_execution_plan` 1339 行、`runtime_boundaries` 1285 行、`parameter_plan` 1172 行、`runtime_evaluator` 1085 行、`phase4_objective`/`phase3_toymc` 1027 行）。
3. **静态源码/产物扫描过重且与行为测试混放**：粗统计约 35 个文件读取 `include/`、`src/`、`.cu`、`.h` 或构建产物；仅 runtime/plan/boundary 三组 24 个文件中就有 **64 个静态用例**（`m2_boundaries` 16、`runtime_boundaries` 27、`p2c_execution_plan` 8、`p2c_hardening` 5、`fit_state_purity` 4、`m2_write_interf` 3、`runtime_program` 1），另有 `architecture_boundaries`、`pure_host_model`、`mod_kernel_local_mem`、`phase3/phase4` 中的源码/AST/docstring 扫描。它们对精确字符串、空白、docstring 文案、成员声明、include 图敏感，重构即碎，却常与重数值/账本测试共用文件，失败归因差。
4. **内部 API/私有诊断渗透**：18 个文件使用 `ctpwa._internal`（共 195 处）；另有多处直接调用私有 `_fit_plan`、`_memory_ledger`、`_alloc_ledger`、`fit.py` 私有属性。公共 API 只有 6 个顶层名，文档/示例与内部测试若混用很容易误标“公共兼容”。
5. **重复与辅助函数复制**：`_strip_comments` 约 7 份、`_expected_workspace_layout` 3–4 份、`_load_momenta` 4 份、state 测试的 `_params/_coupling/_assert_*` 近乎整段复制 3 份；ROOT 读取在 `conftest` 和 `m2_write_interf` 各一份；trans 折叠计数在 `structure`/`trans_host`/`parameter_plan`/`static_baseline` 重复；fit fraction 归一化/闭合/rec=gen/效率公式在 `efficiency`/`interference`/`matrix_validation`/`read_interference_example` 重复。
6. **环境、设备与 skip 语义不统一**：
   - `dev`（后端自适应）与 `device`（需要真 GPU，CPU skip）混用；`test_plot_obs` 不必要地依赖 GPU；`test_free_phsp` 硬编码 `.cuda()`；`test_device_leak`/`test_float_mode`/`test_precision` 用 `torch.cuda.is_available()` 或只判断 `CPU_BUILD`，在“CPU 构建 + 有 GPU 的机器”上可能误判；`test_mc_amplitude` 的 docstring 与 GPU-only skip 矛盾。
   - `test_write_result_robustness` 的 3 个双卡用例在单卡常态 skip；`test_toymc_state` 整文件 `cpu_only`（CUDA 构建无覆盖）；`test_memory_monitor` 需 40GB 显存；`test_native_float` 需专门 float `.so`；真实数据用例默认 skip。当前没有 skip 预算/清单，GPU 构建“全绿”可能掩盖未覆盖。
   - `test_forward_ad.py`（GPU 数值相关）不在 `run_tests_gpu.sh` 的 13 批里；`test_all_configs`/`test_chains_exact` 是 host-only，但新增文件不会自动进入任何批次。
7. **路径与全局状态**：`conftest.py` 把 cwd 固定到 `tests/`；大量文件用 `Path(__file__).parent`/`parent.parent` 定位 `tests/` 与仓库根，**直接搬目录会静默指错**；环境变量（`CTPWA_*`）、`_alloc_ledger` 进程级重置、`sys.modules` stub、`gc.collect` 析构断言、模块级 analysis 缓存，使测试对顺序/并行/负载敏感——`test_static_model_baseline.py` 并行 2 失败即为实例。
8. **仓库产物污染**：`tests/outputs/`、`tests/outputs/gen/`、`tests/configs/_gen_*.yml` 曾被测试写入或残留；`test_float_mode` 在 import 时 `mkdir`，`test_plot_obs`/`test_precision` 写固定路径，`test_cpu_api` 写 configs；并行/重跑时互相干扰。
9. **速度/kernel 检查几乎空白**：pytest 内没有计时断言、没有 launch/grid/block/polMode 断言、没有事件规模边界/缩放检查；唯一相关的是 `test_mod_kernel_local_mem.py`（`cuobjdump -res-usage` 查单个 kernel 的 STACK）和 `test_memory_monitor.py`（40GB 显存门禁）。精确速度工具全在 pytest 外（详见 §2.4），其中 `perf_probe.py` 还硬编码了本机路径。
10. **文档/脚本与测试现状脱节**：`run_tests.sh` 注释里的 `-k "L0 or L1"` 已无命中；`run_tests_parallel.sh` 仍写“41 个文件”；`run_tests_gpu.sh` 手工维护 13 批；`conftest.py`/8 个测试文件仍用旧 L0/L1/L2 文案。

### 2.3 用户点名的 L3 过程覆盖现状

配置分布（69 个 `tests/configs/*.yml`，按 `Data.order` 末态数）：**三体 54、四体 8、五体 4、六体 1、八体 1、无数据 1**；三体是主战场，4 体已有配置但端到端验证薄，5+ 体主要在链展开/生成器。

| 过程 | 现有直接覆盖 | 评价与缺口 | 目标 |
|---|---|---|---|
| **3 体** | `test_endtoend`（simple/with_trans 拟合+写出）、`test_identical`（ident2/3）、`test_efficiency`、`test_matrix_*`、`test_interference`、`test_precision`、`test_phase3_toymc`、`test_phase4_*`、`test_mc*`、`test_numerical`、`test_cpu_*`、`test_theta_propagation` | 覆盖最全但**重复/过饱和**；深层 trans 仅结构覆盖 | 汇总为 `scenarios/test_process_3body.py`，去重、保留一条完整链路 |
| **4 体** | `test_mc`（仅生成器参数化）、`test_legends`（仅展示）；`test_numerical`/`test_cpu_numerics`/`test_static_budget` 用 `hess_mult`/`static_nodes`；`test_trans_host`/`test_parameter_plan`/`test_static_model_baseline` 用 `trans_multi*`/`hess_mult` | **几乎没有端到端**：无 4 体 fit/writeResult/fit fraction/identical；4 体 trans 只到 host/数值 | 新增 `scenarios/test_process_4body.py`（P0） |
| **trans** | `test_trans_host`（13 例，折叠/片段/环/ONE）、`test_structure`、`test_parameter_plan`、`test_numerical`（with_trans/no_trans）、`test_endtoend`、`test_phase3/4`、`test_legends` | 结构/host 强；但 `with_deep_trans` 的 NLL 已知恒 1e30（strict xfail），**无 trans × fit fraction**，4 体 trans 无 NLL 端到端 | `scenarios/test_trans.py`：数值+FF；deep trans 明确修复或标注；新增 trans×FF（P0） |
| **identical** | `test_identical`（11 例：ident2/3/4 交换对称、hfit 权重、intensity、FD 梯度、Hessian 对称）；`test_cpu_backend`/`test_static_model_baseline` 等间接 | 3 体直接覆盖强；仅 3 体；无 identical×FF / identical×trans / 4 体 identical | `scenarios/test_identical.py`；组合场景按需补（P2） |
| **chains_exact** | `test_chains_exact`（2 例：trans 分组保留、子集不做笛卡尔积，host）；`test_parameter_plan`（等价）、`test_static_model_baseline`（golden）、`test_config_validation`（错误） | **没有 analysis/NLL/梯度/writeResult 端到端等价性**，是最明显的 L3 缺口之一 | `scenarios/test_chains_exact.py` 新增（P0） |
| **fit fraction** | `test_efficiency`（15）、`test_interference`（3）、`test_matrix_errors`（7）、`test_matrix_validation`（5）、`test_read_interference_example`、`test_precision`、`test_phase4_objective` 等 | 覆盖最密，但几乎全是 `eff/eff2` 同文件 `ε≡1`；缺**非均匀效率**、trans×FF、4 体 FF；toy-MC/误差多波覆盖有限；重复多 | `scenarios/test_fit_fraction.py`：汇总+去重；新增非均匀效率（P0）、trans×FF（P0）、4 体 FF（P1） |
| 5+/深层链 | `deep_4pi0`/`ppbar_2pi0`（链展开/构造/展示）、`nested_free`（5 体 FD/Hessian）、`test_mc`（生成器 4/5 体） | 仅链/生成器/数值点状覆盖，无完整流程 | 可选 `scenarios/test_process_5body.py`（P2）；先保留在新 `models_extended` |

### 2.4 速度/核函数检查现状（从“核函数 block 写错”视角）

| 现有工具/测试 | 性质 | 现状/缺口 |
|---|---|---|
| `tests/baselines/benchmark_baseline.py` + JSON 基线 | 手动 benchmark（NLL/grad/Hessian/init/RSS/显存） | 不在 pytest；launch estimate 只是从源码公式**推算**（`blockDim=256`、`gridDim=ceil(nSL*nEv/256)`、polMode），未用 profiler 核验 |
| `scripts/bench_fitloop.py` | 手动 dev 基准，median + 可选 1.25× 对比 | 受机器负载影响；不进 CI；无 GPU launch 检查 |
| `scripts/cluster/perf_probe.py` | 集群三档性能探针 | 硬编码 `/home/whitewash/...` 路径；非 pytest |
| `test_mod_kernel_local_mem.py` | `cuobjdump -res-usage` 静态查 `computeModWithInterference` 的 STACK | 唯一 kernel 资源检查；只覆盖一个 kernel 的局部帧；纯 CPU 构建 skip |
| `test_memory_monitor.py` | 40GB 级显存门禁（nvidia-smi 轮询） | 分钟级、需要 A100-40GB；不进默认层 |
| `test_p2c_allocation_audit.py` | CPU-only 账本/分配次数审计 | 不是速度；上界按特定 build 标定 |
| `test_endtoend.py::test_real_fit_benchmark` | 拟合收敛基准 | 不是速度门禁；默认 skip |
| **缺失** | — | pytest 内无计时断言；无 `gridDim/blockDim/polMode`/occupancy 实际 launch 检查；无事件规模边界/缩放；无 NLL/Hessian 宽松预算；`test_forward_ad` 未进 GPU 门禁 |

实测参考（RTX 5060 8GB，`benchmark_baseline.py` 中位数；CPU 16 线程）：

| 配置（nv/nt） | GPU NLL / grad / Hess | CPU NLL / grad / Hess | GPU init |
|---|---:|---:|---:|
| simple (1/2) | 1.20 / 1.67 / 21.6 ms | 1.03 / 1.06 / 17.1 ms | 9.7 s |
| eff2 (2/4) | 1.16 / 1.58 / 19.2 ms | 1.94 / 2.19 / 34.5 ms | 12.4 s |
| with_trans (4/4) | 1.37 / 2.68 / 21.2 ms | 2.80 / 3.11 / 57.9 ms | 20.0 s |
| ident4 (5/4) | 1.85 / 3.00 / 30.5 ms | 5.09 / 5.38 / 146.9 ms | 11.5 s |

**结论**：GPU init 10–20 s 会完全淹没单次调用；速度断言必须只测稳定态、排除 init；现有数值（1–31 ms）与建议宽松上限之间有 10–50× 余量，正好用于“只抓量级错误”。

---

## 3. 三层模型与边界

### 3.1 三层定义

| 维度 | L1 Debug（`tests/debug/`） | L2 Functional + Speed（`tests/functional/`） | L3 Scenario（`tests/scenarios/`） |
|---|---|---|---|
| 目标 | 快速定位/最小复现 | 主要函数/API 正确 + 宽松速度/kernel 健康 | 具体物理过程与状态/IO 细节 |
| 内容 | 单一故障模式、最小配置/小样本；每个子系统至少一个入口 | 公共 API 合同、主数值路径、写出/Objective/ToyMC、错误路径、perf smoke | 3/4/5 体、trans、identical、chains_exact、fit fraction、state/write/plan/streaming/precision 等 |
| 频率 | 每次编辑 / `-k` | 每提交 / PR / GPU 单卡门禁 | 合并前、nightly、发布前、按过程 `-k` |
| 默认环境 | **CPU 后端**（`CTPWA_DEVICE=cpu`）；GPU 子集可选 | CPU + 单卡 GPU（用 marker 选） | CPU 全量 + GPU 分批 + 硬件 opt-in |
| 时间目标 | 全套 **≤ 90 s**（硬上限 2 min）；单文件 ≤30 s；`-k` ≤10 s | CPU **≤ 8–10 min**；GPU 单卡 **≤ 15–20 min** | CPU **≤ 20–25 min**；GPU 30–45 min；硬件门禁另计 |
| 失败要求 | 一眼看出配置/后端/种子/形状/最大误差 | 指向功能/数值/速度/kernel 类别 | 指向具体过程/状态/配置；可用 `-k` 缩小 |
| 典型文件 | `test_config_errors.py`、`test_numerics_smoke.py`、`test_trans_host.py` | `test_nll_grad_hessian.py`、`test_write_result.py`、`test_perf_smoke.py` | `test_process_4body.py`、`test_fit_fraction.py`、`test_state_lifecycle.py` |

### 3.2 正交维度（全部用 marker，不按目录）

| marker | 含义 |
|---|---|
| `debug` / `functional` / `scenario` | 层；由目录自动附加，迁移期也可显式挂 |
| `contract` | 静态/架构/文档/构建合同（`tests/contracts/`，三层之外） |
| `cpu` / `gpu` / `multigpu` | 运行的设备要求；`gpu` 表示需要真 CUDA 设备，`cpu` 表示 CPU 后端即可 |
| `large_mem` / `native_float` / `real_data` | 40GB+ 显存 / 原生 float `.so` / 集群真实数据子集 |
| `perf` | 速度/资源 canary（默认宽松；`CTPWA_PERF_STRICT=1` 可收紧） |
| `slow` / `statistical` | 耗时较长 / 统计抽样检验（可被 `-m "not slow"` 过滤） |
| `internal` | 使用 `ctpwa._internal` 或私有诊断（`_fit_plan`、`_memory_ledger` 等） |
| `hardware` / `audit` | 只能在特定硬件/独立审计跑（40GB monitor、多卡、alloc audit 等） |

### 3.3 三层之外（保留为外围门禁）

- **`tests/contracts/`**：静态源码/include/架构/公共 API 面/文档合同；<10 s，跑 CI/合同门禁，不再混在重测试里。
- **C++ host 测试**：`tests/cpu_backend/`（`build_and_run.sh`）、`scripts/run_state_tests.sh`；继续独立编译/运行。
- **golden / fingerprint / A-B / benchmark 工具**：`scripts/capture_static_model_baseline.py`、`scripts/ab_fingerprint.py`、`scripts/ab_m1_parent_vs_head.py`、`tests/baselines/`、`scripts/bench_fitloop.py`、`tests/baselines/benchmark_baseline.py`、`scripts/cluster/perf_probe.py`；L2/L3 只调用已验证的 golden 数据，不把 A/B/fingerprint 改成日常 pytest。
- **集群/硬件门禁**：`scripts/run_tests_gpu.sh`、`scripts/run_tests_float.sh`、`scripts/cluster/job_validate_all.sh`、`multigpu_parity.py`、`multigpu_results.py`、`test_memory_monitor.py`（40GB）、`test_p2c_allocation_audit.py`、真实数据/大规模 benchmark。

### 3.4 旧 L0/L1/L2 的处置

- 把 8 个测试文件及 `conftest.py`、脚本、README 中的旧层名改为语义描述（如“结构 smoke”“数值回归”“真实数据 e2e”），不要与新 L1/L2/L3 混淆；
- `doc/free-param-test-plan.md` 顶部加一句“其中 L0–L4 是性能实验分层，与 pytest 三层无关”；历史 notes 不改数字，只在顶部注记。

---

## 4. 目标目录、marker 与命名

```text
tests/
  conftest.py                 # 只放全局环境/路径 fixture、marker 注册、自动层 marker；不放业务 helper
  support/                    # 共享 helper（见 §9.1）
    __init__.py  paths.py  configs.py  params.py  root_io.py  fd.py
    ledger.py  static_audit.py  perf.py  artifacts.py
  debug/                      # L1：按子系统若干小文件
  functional/                 # L2：按功能域
  scenarios/                  # L3：按过程域
  contracts/                  # 三层之外：静态/架构/文档/构建合同
  configs/ data/ golden/ baselines/ cpu_backend/ ...  # 资产与非 pytest 工具保持原处
```

- **层由目录决定**：`conftest.py` 的 `pytest_collection_modifyitems` 按 `item.path` 自动附加 `debug`/`functional`/`scenario`/`contract` marker；迁移期旧位置文件用模块级 `pytestmark` 声明层，搬完后删除。
- **`pyproject.toml`**：

  ```toml
  [tool.pytest.ini_options]
  testpaths = ["tests"]
  addopts = "-ra --strict-markers"
  markers = [
    "debug: L1 debug layer", "functional: L2 functional + speed layer",
    "scenario: L3 process/scenario layer", "contract: static/architecture contract",
    "cpu: runs on CPU backend", "gpu: requires a real CUDA device",
    "multigpu: requires >=2 CUDA devices", "large_mem: >=40GB class GPU",
    "native_float: requires native float build", "real_data: requires cluster real-data subset",
    "perf: broad performance/kernel-health canary", "slow: long-running",
    "statistical: sampling/statistical assertion", "internal: uses ctpwa._internal or private diagnostics",
    "hardware: opt-in hardware gate", "audit: allocation/audit tooling",
  ]
  ```

- **不设默认 `-m`**：`pytest` 跑全量；快速入口用 `pytest tests/debug` / `pytest tests/functional` 或 marker；避免“默认隐藏 L3”。
- **命名**：
  - 文件名 `test_<领域>_<主对象>.py`；不再使用 `p2c`/`m2`/`phase3`/`phase4` 里程碑名；
  - 测试名 `test_<对象>_<条件>_<期望>`；docstring 首行写“层 + 抓什么 bug + 所需环境”；
  - 特殊 xfail 必须带 `reason` + issue/计划条目；`xfail_strict=true`（或 marker `strict=True`）。
- **测试归属**：一个测试函数只落一个主层文件；同一场景在 L1/L2/L3 出现时，L1 只保留最小可复现，L3 保留完整过程并共享 support helper，**不允许复制断言体**。

---

## 5. L1 Debug 层设计

### 5.1 准入条件（L1 只收这些）

- 单一故障模式；失败能直接指向一个文件/函数/配置项；
- 小配置（`simple`/`eff2` 等）、小样本、无统计判定；默认 CPU 可跑（`CTPWA_DEVICE=cpu`）；
- 单个文件 ≤30 s、单 `-k` ≤10 s；无 40GB 显存/多卡/真实数据/C++ 编译/大量 ROOT；
- 不使用精确源码字符串断言（那是 `contracts`）；必要时可用 `_internal`，但标 `internal`。
- 允许失败信息带诊断上下文（backend/device/config/seed/param names/shapes/最大误差）。

### 5.2 目标 L1 套件（约 18–20 个文件、~150 用例、CPU ≤90 s）

| 目标文件 | 来源（旧文件） | 覆盖/调试问题 | CPU 目标 |
|---|---|---|---:|
| `debug/test_build_and_api.py` | `test_cpu_api` 主路径、`test_cpu_backend` 构造 smoke | import、backend/build_info、公共 6 名、`decayinfo`/`dev`/`analysis`/`toymc` 可构造 | ~5 s |
| `debug/test_config_errors.py` | `test_config_validation` 常见负例子集、`test_model_host_only` 缺数据 | YAML/外部文件/模型校验/缺 data fail-fast | ~5 s |
| `debug/test_structure.py` | `test_structure` 的 config/参数/trans 子集（去重） | 配置结构、耦合槽、trans/深层 trans 计数 | ~15 s |
| `debug/test_trans_host.py` | `test_trans_host`（13 例） | trans 折叠/电荷道/片段名/传递/环/ONE | ~2 s |
| `debug/test_chains_exact.py` | `test_chains_exact`（2 例） | chains_exact 保留 trans 分组/不做笛卡尔积 | ~2 s |
| `debug/test_runtime_program.py` | `test_runtime_program`（去 1 静态） | 无数据 24 config 的 program summary/finalStateOrder/profile | ~2 s |
| `debug/test_runtime_core.py` | `test_runtime_core` 轻量子集 | runtime 基本 batch/plan/空批语义 | ~10 s |
| `debug/test_numerics_smoke.py`（新） | 从 `test_numerical`/`test_cpu_numerics` 提 simple/eff2 最小路径 | NLL 有限/可微、autograd grad、简单 FD、Hessian 对称/有限 | ~10 s |
| `debug/test_fit_fraction_smoke.py`（新） | `test_efficiency` simple 路径 | `getFitFractions`/`getEfficiency` 能跑、形状/分母/有限 | ~5 s |
| `debug/test_write_smoke.py`（新） | `test_data_weights_write`/`write_result_robustness` 最小路径 | 小样本 `writeResult` 产生可读 ROOT/关键树/不污染仓库 | ~5 s |
| `debug/test_fit_mode.py` | `test_fit_mode` 行为部分（README 检查移 contracts） | fit_mode 0/1、setFitMode 幂等/fail-fast | ~10 s |
| `debug/test_objective_synthetic.py` | `test_phase4_objective` 合成项/公开入口子集 | Objective 合成项 value/grad/Hessian、`getObjective` | ~5 s |
| `debug/test_generate_mc_state.py` | `test_toymc_state`（+ 必要 GPU 版） | generateMC 前后 NLL/状态不变、seed 复现、weights | ~5 s |
| `debug/test_mc_smoke.py` | `test_mc` 的 metadata/2 体/阈值/dat roundtrip | 相空间生成器最小合同 | ~5 s |
| `debug/test_hessian_diagnostics.py` | `test_hessian_diagnostics` | `ctpwa.diagnostics.analyze_hessian` KKT/边界/错误输入 | ~2 s |
| `debug/test_fd_utils.py` | `test_fd_utils` | FD 工具/判定器自测（改阈值先跑） | ~2 s |
| `debug/test_lifecycle_ownership.py` | `test_ownership` | 释放/析构/重复释放 | ~10 s |
| `debug/test_analysis_isolation.py` | `test_workspace_isolation` + `test_write_leaves_state`（合并） | 两 analysis 交替、write 后状态不串 | ~20 s |
| `debug/test_deep_chains.py` | `test_deep_chains` host 部分（去 stdout/ctypes） | deep_4pi0/ppbar 链展开（数据断言） | ~2 s |
| `debug/test_reparam.py` | `test_reparam` | 重参数化 roundtrip/gradcheck（示例工具） | ~2 s |
| `debug/test_deep_4pi0_smoke.py` | `test_all_configs`（改名） | nSL=0/深层链配置构造 smoke | ~2 s |

> 表中共 21 个候选文件（可按实测合并/裁减到 18–20 个）；按上面耗时估算约 100–120 s，迁移后以实测为准并压到 ≤90 s（可把 `analysis_isolation`/`deep_chains` 标 `slow` 或拆分）。**L1 不放入**：`parameter_plan` 全量、`static_model_baseline`、`phase3_toymc` 统计、FD/Hessian 多配置遍历、`forward_ad`、real-data、40GB、多卡、C++ 编译、源码扫描。

### 5.3 调试工作流与 triage 表

常用命令：

```bash
CTPWA_DEVICE=cpu pytest tests/debug -q --tb=short          # L1 全套，目标 ≤90s
CTPWA_DEVICE=cpu pytest tests/debug/test_numerics_smoke.py -x --tb=long
CTPWA_DEVICE=cpu pytest tests/debug -k "trans or chains_exact" -q
CTPWA_DEVICE=cuda pytest tests/debug -m gpu -q             # 单卡 GPU 调试子集，目标 ≤5min
pytest tests/debug --lf -q --durations=10                  # 只跑上次失败/看慢测试
```

| 症状 | 先跑（L1） | 仍失败时进入 |
|---|---|---|
| import/构建/backend/API 名字 | `test_build_and_api` | 重建 `.so`；查 `ctpwa/__init__.py` / `main.cu` |
| 配置解析/缺文件/缺粒子 | `test_config_errors` | `functional/test_config_validation.py` |
| 参数计划/耦合槽/trans 折叠 | `test_structure`、`test_trans_host` | `functional/test_parameter_plan.py` |
| chains_exact 链选择 | `test_chains_exact` | `scenarios/test_chains_exact.py` |
| NLL/梯度/Hessian 数值 | `test_numerics_smoke` | `functional/test_nll_grad_hessian.py` / `scenarios/` |
| fit fraction/效率 | `test_fit_fraction_smoke` | `functional/test_fit_fraction_api.py` / `scenarios/test_fit_fraction.py` |
| writeResult/权重/ROOT | `test_write_smoke` | `functional/test_write_result*.py` / `scenarios/test_write_state.py` |
| fit_mode/setFitMode | `test_fit_mode` | `functional/test_parameter_plan.py` |
| runtime/evaluator/batch | `test_runtime_program`、`test_runtime_core` | `functional/test_runtime_evaluator.py` |
| ToyMC 状态/seed | `test_generate_mc_state`、`test_mc_smoke` | `functional/test_toymc_contract.py` / `scenarios/test_toymc_process.py` |
| 释放/崩溃/状态串扰 | `test_lifecycle_ownership`、`test_analysis_isolation` | `scenarios/test_state_lifecycle.py` |
| Objective 合成项/公开入口 | `test_objective_synthetic` | `functional/test_objective_api.py` / `scenarios/test_objective_process.py` |
| Deep chain/链展开 | `test_deep_chains`、`test_deep_4pi0_smoke` | `scenarios/test_process_4body.py`（待建） |

### 5.4 失败诊断与产物

- 新增 `tests/support/artifacts.py`：失败时（或 `CTPWA_KEEP_ARTIFACTS=1`）把 `nodeid/backend/device/config/seed/nVec/nTheta/shapes/params/首末几例/最大误差与索引` 写到 `build/test-artifacts/<run>/`；L1 断言统一用 `assert_close`（报 max abs/rel、位置、阈值、参数名）。
- 配置类失败保留解析器原始错误位置；GPU 失败附 `build_info()` 与设备名（不含敏感信息）。
- L1 不写仓库文件；所有 ROOT/临时配置进 `tmp_path`；不依赖 shell stdout（除 `-s` 调试时）。

---

## 6. L2 Functional + Speed 层设计

### 6.1 功能覆盖矩阵

| 功能面 | 目标文件（示意） | 主要来源 | 覆盖要点 |
|---|---|---|---|
| 公共 API/构建/门面 | `functional/test_public_api_contract.py` | `cpu_api`、`runtime_boundaries` 行为 6、`m2_boundaries` live 3、`architecture_boundaries` API 部分 | `__all__` 精确 6 名、小写公共类、旧名不在顶层、`_internal` 转发/别名、`build_info`/`backend` |
| 模型/配置/参数计划 | `functional/test_config_validation.py`、`test_model_host_contract.py`、`test_parameter_plan.py`（host）、`test_constraints.py`（结构）、`test_barrier.py`、`test_legends.py`、`test_static_model_baseline.py`（快 golden） | 对应旧文件 | 配置负例/fail-fast、DecayInfo/参数计划/CouplingMap/ThetaBindings、trans/约束结构、legends、快 golden |
| 运行时 | `functional/test_runtime_evaluator.py`、`test_runtime_semantics.py`、`test_runtime_isolation.py`、`test_runtime_api.py` | `runtime_*`、`runtime_boundaries` 行为 | RuntimeSpec 校验、无数据构建、intensity parity、batch 上限/空批、隔离/move-only |
| 数值核心 | `functional/test_nll_grad_hessian.py`、`test_cpu_numerics.py`、`test_custom.py`、`test_forward_ad.py`、`test_sampling_math.py` | `numerical` 核心、`cpu_numerics`、`custom*`、`forward_ad`、`sampling_math` | NLL/autograd/梯度 FD/基础 Hessian、custom 等价、AD、采样二次型 |
| fit fraction API | `functional/test_fit_fraction_api.py` | `efficiency` 前部、`interference` env/API、`matrix_errors` 非 PD/θ | 签名/早退/权重/env/ROOT schema；过程矩阵留 L3 |
| 写出/权重/Plot | `functional/test_write_result_weights.py`、`test_plot_obs.py`、`test_write_robustness.py` | `data_weights`、`phsp_weights`、`plot_obs`、`write_result_robustness` CPU | 权重进 saved_weight/hfit、1d/2d Plot、坏 Hessian/空样本/释放幂等（多卡 3 例移 hardware） |
| ToyMC / Objective API | `functional/test_mc_generator.py`、`test_toymc_contract.py`、`test_intensity_mc.py`、`test_objective_api.py`、`test_generate_mc_state.py` | `mc`、`phase3` 绑定/构造、`mc_amplitude` intensity、`phase4_objective` API、`toymc_state` | 生成器合同、无 data ToyMC/构造/source 字符串、`getIntensity`、Objective 合成项/coordinate/keep_alive |
| 精度/资源 | `functional/test_precision_modes.py`（GPU）、`test_memory_ledger.py`、`test_perf_smoke.py` | `precision`、`float_mode`、`device_leak`、`mod_kernel_local_mem` | float/hybrid/double 奇偶、泄漏账本、kernel 资源/宽松速度（见 §6.2） |

L2 目标约 20–25 个文件；CPU ≤8–10 min、GPU 单卡 ≤15–20 min。所有 GPU 文件标 `gpu`；`single` GPU 门禁跑 `-m "gpu and (debug or functional)"`，多卡/40GB 只在 hardware 门禁。

### 6.2 宽松速度与 kernel 健康检查（新增 `functional/test_perf_smoke.py`）

**目的**：只抓“明显写错”的量级问题——block/grid/polMode/occupancy/寄存器/局部内存配置错误、漏尾块、串行化、O(N²)、异常显存；不追求精确 benchmark。精确 benchmark 仍由 `bench_fitloop.py`（1.25× 严格对比，开发者本地）、`benchmark_baseline.py`（完整 benchmark + JSON 归档）、`perf_probe.py`（集群三档）负责。

#### 6.2.1 四层判据

1. **launch/plan 结构不变量（最先查，确定性高）**
   - 对固定配置（`simple`、`eff2`、`with_trans`、`hess_mult` 等）断言 `getFreeBlockInfo()` 的 `nSL`/`nEv`/`nPolar`/slot 数与期望表一致（期望表放 `tests/baselines/` 或由模型参数推导，不散落硬编码）；
   - 断言 launch 估算不退化：`blockDim=256`、`gridDim=ceil(nSL*nEv/256)>0`、polMode 按 `nPolar` 分档（A256/A512/A1024/B16）、大配置不是单 block 串行；
   - 现状 `benchmark_baseline._amp_launch_estimate` 只是从源码公式推算，实际 launch 配置未暴露。**建议**二选一（实现时再定）：
     a. 在 `AmpGen.cu` 加 debug-only 的 launch 诊断（如 `CTPWA_LAUNCH_DIAG=1` 记录每个 kernel 的 grid/block/polMode 到 host 结构或 stdout），pytest 读回对账；
     b. 先把公式/参数表放进 C++ host 合同测试（`tests/cpu_backend/`），pytest 只断言暴露的 block 表与计划；真实 launch 用 ncu/nsys 在 nightly 核验。
   - 不是静态源码正则；合同侧只保留最小必要断言。

2. **kernel 资源静态检查（把 `test_mod_kernel_local_mem.py` 迁入并扩展）**
   - `cuobjdump -res-usage` 检查 `STACK`（局部帧）、`REG`、`SHARED`、`MAX_THREADS`；至少覆盖 `computeModWithInterference` 的导出/非导出桶，并逐步覆盖 amp/NLL/Hessian/write 热 kernel；
   - 阈值沿用/收紧现有 STACK 规则（`N_PAIRS=0` 桶 ≤32 KB、`(200,0)` ≤8 KB、导出桶单调且 <64 KB），新增 REG/SMEM 上限（按实测留 2–3× 余量，记录在基线 JSON）；
   - 纯 CPU 构建自动 skip（标 `cuda_artifact`/`gpu`），不靠字符串匹配源码；`test_mod_kernel_local_mem` 可移为 `functional/test_perf_smoke.py` 的一节或 `contracts/test_kernel_resources.py`（推荐后者，属确定性资源合同；运行在 GPU 门禁）。

3. **宽松墙钟上限（只测稳定态，排除 init）**
   - 配置：`simple`、`eff2`、`with_trans`、`ident4`（覆盖 1 个到多个耦合/θ）；事件数沿用测试数据或小样本；每个 analysis 只构造一次（session/模块 fixture），warmup 2 次后取 median（NLL/grad 5–7 次，Hessian 3–5 次）；GPU 用 `torch.cuda.Event`/`synchronize()`；CPU 固定 `torch.get_num_threads()` 并记录；`OMP_NUM_THREADS` 写进证据。
   - **建议默认上限**（按当前 RTX 5060 实测留 ~10–50× 余量；跨硬件取“宽”为准）：

     | 指标 | 当前实测（GPU / CPU） | 默认宽松上限（GPU / CPU） | 严格模式（`CTPWA_PERF_STRICT=1`） |
     |---|---|---|---|
     | NLL（simple/eff2/with_trans/ident4） | 1.0–1.9 ms / 1.0–5.1 ms | **≤ 50 ms / ≤ 100 ms** | ≤ 10× 记录基线 |
     | NLL + autograd grad | 1.4–3.0 ms / 1.1–5.4 ms | **≤ 100 ms / ≤ 200 ms** | ≤ 10× 记录基线 |
     | Hessian | 19–31 ms / 17–147 ms | **≤ 500 ms / ≤ 2000 ms** | ≤ 10× 记录基线 |

     - “记录基线”来自 `tests/baselines/perf_smoke_baseline.json`（按 `backend/precision/GPU 名/架构` 键；缺键时只跑绝对上限并写警告，不 fail）；
     - 默认 PR 门禁只跑绝对宽松上限；strict 模式用于 release/相同硬件回归；
     - 负载保护：`os.getloadavg()[0] > cpu_count*0.8` 或 GPU 显存被占用时 skip 并打印原因（计入 skip 报告）；可选重试一次。
   - 结果写 `build/test-artifacts/perf_smoke.json`（含 build_info、设备名、init 时间、NLL/grad/Hessian median/min、样本数、阈值），用于趋势/回填基线。

4. **事件规模边界、缩放与内存预算（抓 block/grid/尾块错误）**
   - 对 `getIntensity`/`writeResult`/`generateMC`（轻配置）扫事件数边界：`N ∈ {0, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 65535, 70000}`（至少覆盖 warp/block/grid 边界）；断言有限、前缀一致（`I[:k]` 与小 N 一致）、无漏尾；`writeResult` 另测权重 kernel 分桶边界（50/200/1000 分波附近，按现有可用配置/`N_PAIRS` 规则）；
   - 缩放：`N=1k/10k` 的时间比落在宽松带（建议先按实测标定，如 `[0.3, 25]`；只拒绝 O(N²) 或 grid=1 的严重串行化）；Hessian/NLL 时间比有上限（如 ≤200×）；
   - 显存：`torch.cuda.max_memory_allocated()` ≤ 该配置 `_fit_plan`/内存估算的 2× + 固定余量；结合 `device_leak`（live bytes 不增长）；
   - 这些测试用 `perf` + `gpu`/`cpu` marker；重边界可标 `slow`，PR 默认只跑核心集合。

#### 6.2.2 门禁接入

- `pytest tests/functional -m "perf"`（或 `-m "perf and gpu"`）进 GPU 单卡门禁/每 PR；CPU 版进 CPU 门禁；
- `CTPWA_SKIP_PERF=1` 可在极端拥挤 CI 跳过，但必须显式打印 skip，不得默认开启；
- `memory_monitor`（40GB）、`allocation_audit`、完整 benchmark 不进 L2 默认：前者硬件/opt-in，后者工具/nightly；
- `test_forward_ad.py` 补进 GPU 门禁（按 marker 自动进入）；`test_mod_kernel_local_mem.py` 资源检查随 GPU 门禁运行。

### 6.3 L2 迁移与去重重点

- 拆 `test_structure`（DeviceManager/capacity → L2，config/trans → L1）；
- 合并 weight/plot：`data_weights` + `phsp_weights` + `plot_obs`；统一 ROOT 读取 helper；`plot_obs` 改 `dev` 支持 CPU、输出 `tmp_path`；
- 合并精度：`precision` + `float_mode` → `test_precision_modes.py`（GPU/special），`native_float` 独留 special；
- 拆分 `test_numerical`：核心 NLL/autograd/基础 FD → L2；多因子 Hessian/FD/slow golden → L3；
- 拆分 `test_parameter_plan`：host 计划合同 → L2；analysis/AmpCalc 对照 → L3；期望表与 `static_model_baseline` 统一数据源；
- `test_phase3_toymc`：绑定/构造/seed/参数化 → L2；权重/统计/TGen → L3；静态扫描 → contracts；
- `test_phase4_objective`：合成项/API → L1/L2；基线/nuisance/FD/ROOT → L3；
- `test_runtime_*`：去掉跨文件复制的 workspace/plan keys；共享 helper；`test_runtime_boundaries` 只留 6 个行为用例进 L2。

---

## 7. L3 过程验证层设计

### 7.1 过程覆盖矩阵（含用户点名项与新建优先级）

| 目标文件 | 过程/配置 | 主要断言 | 来源/新建 | 现状缺口与优先级 |
|---|---|---|---|---|
| `scenarios/test_process_3body.py` | `simple`、`with_trans`、`eff2`（三体末态） | NLL/梯度/Hessian（有限 + 抽样 FD）；fit fraction/效率；`writeResult` 投影；小步拟合收敛 | `endtoend`、`numerical` 3 体、`efficiency`、`phase4` 3 体 | 覆盖已有但重复高；汇总去重；**P1** |
| `scenarios/test_process_4body.py`（新） | `hess_mult`、`trans_multi_step`/`trans_multi`、`static_nodes`（均为 4 体末态） | NLL/梯度/Hessian FD；4 体 trans/静态节点折叠；`writeResult`；fit fraction/效率需先补带独立 `phsp_truth` 的 4 体配置（现有 `eff/eff2` 仅三体且 ε≡1） | 新建（从 `numerical`/`cpu_numerics`/`static_budget`/`trans_host`/`parameter_plan` 提 4 体部分） | **P0：目前无 4 体端到端 fit/write/FF/identical**；FF 为 P1（需新配置） |
| `scenarios/test_trans.py` | `with_trans`、`with_deep_trans`、`trans_multi*` | NLL/梯度/Hessian、trans 计数/参数名；fit fraction；深层 trans 现状（`with_deep_trans` NLL=1e30 的 strict xfail 要么修要么明确“仅结构覆盖”） | `trans_host`（host 留 L1）、`numerical`、`parameter_plan` analysis 部分、`legend`/`fit_mode` 部分 | 缺 trans×FF、4 体 trans NLL 端到端；**P0** |
| `scenarios/test_identical.py` | `ident2/3/4`（+ swap/phsp_swap） | 交换对称（NLL/强度/权重）、hfit 权重、FD 梯度、Hessian 对称/有限 | `identical`（11 例） | 3 体强；组合/4 体可后补；**P1** |
| `scenarios/test_chains_exact.py`（新） | `trans_multi_step`/`trans_multi` 等 | 同一模型 `chains_exact` 过滤 vs 全链：NLL/梯度/writeResult/fit fraction 等价；参数名/耦合槽对应 | 新建 + `test_chains_exact`（host 留 L1）+ `parameter_plan`/`static_baseline` 去重 | **P0：目前只有 DecayInfo 级，无 analysis 级** |
| `scenarios/test_fit_fraction.py` | `eff2` + 矩阵/误差/效率；新增非均匀效率（cut phsp/truth）、trans×FF、4 体 FF | 归一化/闭合、rec=gen、对角=saved_weight、误差矩阵 vs FD、效率比、ROOT schema；toy-MC 误差标 `statistical/slow` | `efficiency` 大部、`interference`、`matrix_errors`、`matrix_validation`、`read_interference_example` | 去重；**P0**：非均匀效率、trans×FF；**P1**：4 体 FF；toy-MC 移 slow |
| `scenarios/test_process_5body.py`（可选） | `deep_4pi0`（5 体末态）、`ppbar_2pi0`（4π+γ）、`nested_free` | 链展开/构造、嵌套自由 θ FD/Hessian、ToyMC 生成器 4/5 体 | `deep_chains`、`all_configs`、`nested_resonances`、`mc` 4/5 体 | 以链/生成器/数值点状为主；**P2** |

> 说明：按 `Data.order` 核对，`hess_mult`/`trans_multi_step`/`trans_multi`/`static_nodes` 为 4 体末态；`ppbar_2pi0`/`deep_4pi0`/`nested_free` 为 5 体末态（`ppbar_2pi0` 是 4π+γ）。当前只有 `eff/eff2` 带 `phsp_truth`（且与 `phsp` 同文件，ε≡1），4 体/非均匀效率测试需要新增带独立 `phsp_truth` 的配置；没有 truth 的 4 体配置只做 NLL/梯度/Hessian/writeResult。

### 7.2 其他 L3 过程域

| 目标文件 | 覆盖内容 | 来源 | 备注 |
|---|---|---|---|
| `scenarios/test_state_lifecycle.py` | 状态协议/交错调用/异常恢复/两实例隔离/写后状态；`getIntensity`/`generateMC` 不污染 fit 状态 | `m2_state_protocol`、`state_interleaving`、`m2_write_interf` 行为、`fit_state_purity` 动态、`write_result_robustness` 双卡 | 与 L1 的 `analysis_isolation` 互补（L1 最小复现，L3 完整协议） |
| `scenarios/test_write_state.py` | `writeInterfResult` 同口径/错误恢复/流式写/账本 | `m2_write_interf` | 3 个静态扫描移 contracts；故障注入可 opt-in |
| `scenarios/test_plan_ledger.py` | ExecutionPlan/chunk/19 regions/峰值账本/B3/env 冻结/三上下文 | `p2c_execution_plan` 行为、`p2c_hardening` 行为 | 需 `_fit_plan`/`_memory_ledger` 的标 `internal`；audit 单列 |
| `scenarios/test_streaming_phsp.py` | 流式 vs 驻留 NLL/梯度/write；加权 Gram/W_rec；free phsp | `free_phsp`、`free_phsp_matrix`、`static_budget` | `free_phsp` 改 `dev`/tmp；uproot 统一 skip |
| `scenarios/test_models_extended.py` | Interp 表/ROOT 形状、nested 5 体 FD/Hessian、Custom FD/Hessian、gauss/var_equal 数值、barrier 深层 | `interp`、`nested_resonances`、`custom*` Hessian、`constraints` 数值 | 重 FD 标 `slow` |
| `scenarios/test_toymc_process.py` | 权重语义/统计分布/TGen/批/seed/兼容写 | `phase3_toymc` 过程部分、`mc_amplitude`、`mc` 统计、`sampling_math` 统计 | 40k/200k 事件标 `statistical/slow`；TGen 依赖 ROOT |
| `scenarios/test_objective_process.py` | 目标基线/nuisance/FD/writeResult 不变/拟合器接目标 | `phase4_objective` 过程、`phase4_fit_driver` | `fit.py` 通过 Objective 的行为；AST 静态移 contracts；`sys.modules` stub 改 subprocess/串行保护 |
| `scenarios/test_precision_special.py` | BWR 二阶特化、Flatte Hessian、native float、float/hybrid/double 深层 | `hessian_bwr_spec`、`forward_ad` Flatte、`native_float`、`precision` | 需 GPU/float 构建；标 `gpu`/`native_float`/`slow` |
| `scenarios/test_theta_io.py` | θ→FF/真值/ROOT、`reCalcAmp` 状态、read_interference 示例 | `theta_propagation`、`read_interference_example`、部分 `m2_write_interf` | uproot/ROOT；减少重复 analysis 构造 |
| `scenarios/test_real_data.py` | real-data smoke/benchmark | `endtoend` 真实数据部分 | 集群真实数据子集；默认 skip，标 `real_data` |
| `hardware/`（非默认） | `test_memory_monitor.py`（40GB）、`test_allocation_audit.py`（CPU alloc audit）、`test_multigpu.py`（3 个双卡用例 + parity/results 脚本入口说明） | 对应旧文件/脚本 | 标 `hardware`/`audit`/`large_mem`/`multigpu`；不进 L1–L3 默认；集群门禁运行并记录证据 |

### 7.3 L3 规模与预算

- 目标约 12–15 个文件；CPU **≤ 20–25 min**（nightly/release），GPU **30–45 min**（分批/按进程隔离），2×A100 全量可维持在 ~1.5–2 h 或按需分 job；
- 可按过程选择：`pytest tests/scenarios -k "4body or trans" -q`、`pytest tests/scenarios -m "not slow and not statistical"`；
- 一次 L3 失败应能定位到“哪个过程/配置/状态”；重统计与 40GB 项必须显式 opt-in，不计入“L3 全绿”的默认范围（在门禁输出中单独列）。

---

## 8. 文件盘点与迁移映射（73 个旧文件）

统计口径：用例数来自 `--collect-only`（CPU build，合计 954）；CPU 实测来自 `JOBS=5 run_tests_parallel.sh` 逐文件表（GPU-only 文件为 skip 时间；`test_static_model_baseline` 并行 2 失败、单独 86 passed/1 skip；`test_numerical` 含 1 strict xfail）。`L1/L2/L3/contracts` 按**主导归属**分组；同一旧文件可能拆到多层，拆分见“目标与处置”。

### L1 主导/含 L1 入口（17 个来源文件）

| 旧文件 | 用例 | CPU实测 | 目标与处置 |
|---|---:|---:|---|
| `test_all_configs.py` | 1 | 2s | **L1/L3** → `debug/test_deep_4pi0_smoke.py` + `scenarios/`；改名；构造 smoke 留 L1；deep_4pi0 4/5 体流程归 L3 |
| `test_chains_exact.py` | 2 | 2s | **L1 + L3** → `debug/test_chains_exact.py` + `scenarios/test_chains_exact.py`；host 2 例作 L1；L3 新增 analysis 级等价（现缺） |
| `test_cpu_api.py` | 10 | 4s | **L1 + L2/contracts** → `debug/test_build_and_api.py` + `functional/test_public_api_contract.py`；import/backend/build_info/facade smoke → L1；API surface 断言 → L2/contracts |
| `test_cpu_backend.py` | 23 | 24s | **L1 + L2** → `debug/test_cpu_smoke.py` + `functional/test_cpu_determinism.py`；构造/NLL/golden 快速子集 → L1；OMP/bitwise 复现 → L2 |
| `test_deep_chains.py` | 3 | 2s | **L1 + L3** → `debug/test_deep_chains.py` + `scenarios/test_process_4body.py`；host 链展开 L1（改数据断言去 stdout）；5 体链分析归 L3 |
| `test_fd_utils.py` | 8 | 3s | **L1** → `debug/test_fd_utils.py`；FD 工具自测，极快；可移 support 自测 |
| `test_fit_mode.py` | 8 | 22s | **L1 + contracts** → `debug/test_fit_mode.py` + `contracts/test_docs_contract.py`；行为合同 L1；README/docstring 检查 → contracts/lint |
| `test_hessian_diagnostics.py` | 9 | 2s | **L1** → `debug/test_hessian_diagnostics.py`；纯 Python 诊断，秒级；建议解耦 import ctpwa 后端探测 |
| `test_ownership.py` | 3 | 12s | **L1** → `debug/test_lifecycle_ownership.py`；生命周期/释放/析构崩溃入口；与 write_robustness release 幂等去重 |
| `test_phase4_objective.py` | 17 | 14s | **L1 + L2 + L3 + contracts** → `debug/test_objective_synthetic.py` + `functional/test_objective_api.py` + `scenarios/test_objective_process.py`；合成项/公开入口 L1/L2；基线/nuisance/FD/ROOT L3；分层静态 → contracts |
| `test_reparam.py` | 4 | 2s | **L1** → `debug/test_reparam.py`（或 `example/tests/`）；重参数化工具自测；stub 加载 fit.py；改纯函数模块更好 |
| `test_runtime_program.py` | 32 | 2s | **L1 + contracts** → `debug/test_runtime_program.py`；无数据 24 config、2s，理想 runtime 调试入口；1 静态 → contracts |
| `test_structure.py` | 24 | 19s | **L1 + L2** → `debug/test_structure.py` + `functional/test_device_manager.py`；config/参数/trans 结构 L1（去重）；DeviceManager/capacity L2；与 trans_host/config_validation 去重 |
| `test_toymc_state.py` | 4 | 3s | **L1 + L2** → `debug/test_generate_mc_state.py`；generateMC 状态污染快测 L1；修 cpu_only 缺口或显式 CPU-only 合同 |
| `test_trans_host.py` | 13 | 2s | **L1 + L3** → `debug/test_trans_host.py` + `scenarios/test_trans.py`；host 13 例 L1；L3 数值/FF trans 端到端（含 deep trans 现状处理） |
| `test_workspace_isolation.py` | 3 | 14s | **L1** → `debug/test_analysis_isolation.py`；与 write_leaves_state 合并；实例隔离重复收敛；本地 params 改 conftest helper |
| `test_write_leaves_state.py` | 3 | 10s | **L1** → `debug/test_analysis_isolation.py`；并入 analysis isolation；写后状态断言只留一处 |

### L2 主导/含 L2 入口（31 个来源文件）

| 旧文件 | 用例 | CPU实测 | 目标与处置 |
|---|---:|---:|---|
| `test_barrier.py` | 7 | 8s | **L2** → `functional/test_barrier.py`；保留；GPU 标 slow；复用配置/analysis 降低 init |
| `test_config_validation.py` | 89 | 7s | **L2（L1 子集）** → `functional/test_config_validation.py` + `debug/test_config_errors.py`；89 例全量 L2；抽常见失败模式作 L1 config 调试入口；合并不足 |
| `test_constraints.py` | 11 | 9s | **L2 + L3** → `functional/test_constraints.py` + `scenarios/test_constraints_numeric.py`；结构 5 例 L2；var_equal/gauss 数值 6 例 L3 |
| `test_cpu_numerics.py` | 15 | 32s | **L2 + L3** → `functional/test_cpu_numerics.py` + `scenarios/test_weights_write.py`；θ FD/Hessian 主数值 L2；weights 回归 3 例 L3；与 numerical 去重 |
| `test_custom.py` | 12 | 2s | **L2 + L3** → `functional/test_custom.py` + `scenarios/test_custom_hessian.py`；加载/等价基础 L2；FD/Hessian L3；与 custom_models/custom_q0 合并 family |
| `test_custom_models.py` | 5 | 5s | **L2** → `functional/test_custom.py`；并入 custom family（DSL 与内置一致性） |
| `test_custom_q0.py` | 3 | 2s | **L2 + L3** → `functional/test_custom.py` + `scenarios/test_custom_hessian.py`；q0 加载 L2；导数/Hessian L3；去重 custom_models q0 |
| `test_data_weights_write.py` | 2 | 5s | **L2** → `functional/test_write_result_weights.py`；与 phsp_weights/plot_obs 合并；共用 ROOT/配置夹具；tmp_path |
| `test_device_leak.py` | 9 | 21s | **L2** → `functional/test_memory_ledger.py`；账本/泄漏 L2；统一 ledger helper；修 dev 选择 |
| `test_efficiency.py` | 15 | 38s | **L2 + L3** → `functional/test_fit_fraction_api.py` + `scenarios/test_fit_fraction.py`；API/早退/权重合同 L2；矩阵/效率/ROOT 过程 L3；去重 interference/matrix_* |
| `test_float_mode.py` | 4 | 2s | **L2 (GPU/special)** → `functional/test_precision_modes.py`；与 precision 合并；修 skip 条件/写 repo；保留 GPU marker |
| `test_forward_ad.py` | 10 | 90s | **L2 + L3** → `functional/test_forward_ad.py` + `scenarios/test_precision_special.py`；AD 主功能 L2（补入 GPU gate）；Flatte Hessian L3；子进程输出 JSON |
| `test_interference.py` | 3 | 12s | **L2 + L3** → `functional/test_fit_fraction_api.py` + `scenarios/test_fit_fraction.py`；env/API 合同 L2；归一化/rec-gen 过程 L3；删重复断言 |
| `test_legends.py` | 5 | 18s | **L2** → `functional/test_legends.py`；保留 L2；chain_filter 与 config 过滤合并；减少 tex 字符串耦合 |
| `test_matrix_errors.py` | 7 | 26s | **L2 + L3** → `functional/test_fit_fraction_api.py` + `scenarios/test_fit_fraction.py`；非 PD/θ 状态 L2；FD/误差矩阵/多 LS L3；与 validation 合并误差套件 |
| `test_mc.py` | 13 | 3s | **L2 + L3** → `functional/test_mc_generator.py` + `scenarios/test_toymc_process.py`；生成器合同 L2；20 万 Dalitz 统计 → L3/slow |
| `test_mc_amplitude.py` | 9 | 2s | **L2 + L3** → `functional/test_intensity_mc.py` + `scenarios/test_toymc_process.py`；getIntensity/泄漏 L2；generateMC 分布/ROOT L3（GPU）；修 docstring |
| `test_mod_kernel_local_mem.py` | 3 | 2s | **L2/contracts（kernel 资源）** → `functional/test_perf_smoke.py` 或 `contracts/test_kernel_resources.py`；扩展 STACK→REG/SMEM/maxthreads；cuda_artifact marker；去中文源码断言 |
| `test_model_host_only.py` | 6 | 2s | **L2** → `functional/test_model_host_contract.py`；打印快照/缺数据 fail-fast；与 config_validation 合并重复；明确 CUDA 行为 |
| `test_numerical.py` | 38 | 33s | **L2 + L3** → `functional/test_nll_grad_hessian.py` + `scenarios/test_numerical_slow.py`；核心 NLL/autograd/core FD L2；Hessian/FD 多因子/slow golden L3；跟踪 xfail |
| `test_parameter_plan.py` | 96 | 112s | **L2 + L3** → `functional/test_parameter_plan.py` + `scenarios/test_parameter_plan_analysis.py`；host 计划合同 L2；analysis/AmpCalc 对照 L3；与 static baseline 统一期望源 |
| `test_phase3_toymc.py` | 20 | 107s | **L2 + L3 + contracts** → `functional/test_toymc_contract.py` + `scenarios/test_toymc_process.py` + `contracts/`；绑定/无 data/构造/seed L2；权重/统计/TGen L3；2 静态 → contracts |
| `test_phsp_weights_write.py` | 1 | 5s | **L2** → `functional/test_write_result_weights.py`；与 data_weights/plot_obs 合并；共享权重→直方图合同 |
| `test_plot_obs.py` | 5 | 2s | **L2** → `functional/test_plot_obs.py`；改 dev 支持 CPU；输出 tmp_path；_fit_plan 检查移 L3/plan |
| `test_precision.py` | 8 | 2s | **L2 (GPU)** → `functional/test_precision_modes.py`；与 float_mode 合并；去硬编码 cuda/outputs；skip 检查 GPU |
| `test_runtime_core.py` | 6 | 14s | **L2** → `functional/test_runtime_semantics.py`；与 evaluator/isolation batch 语义去重；helper 共享；可留 L1 子集 |
| `test_runtime_evaluator.py` | 58 | 64s | **L2** → `functional/test_runtime_evaluator.py`；保留 L2（可拆 spec/API 与 parity）；keys 改共享契约常量 |
| `test_runtime_isolation.py` | 6 | 26s | **L2** → `functional/test_runtime_isolation.py`；跨 batch 与 core 合并；实例隔离与 state 去重；helper 共享 |
| `test_sampling_math.py` | 6 | 7s | **L2 + L3** → `functional/test_sampling_math.py` + `scenarios/test_toymc_process.py`；core 二次型/生成器 L2；20k 统计 L3；删未实现 stub 或改真测试 |
| `test_static_model_baseline.py` | 87 | 41s | **L2 + L3** → `functional/test_static_model_baseline.py` + `scenarios/test_model_baseline_slow.py`；schema/DecayInfo 快 golden L2；analysis/VSPACE/slow L3；capture 脚本保留；修并行不安全 |
| `test_write_result_robustness.py` | 8 | 15s | **L2 + L3/hardware** → `functional/test_write_robustness.py` + `hardware/test_multigpu.py`；CPU 错误恢复 L2；3 个双卡用例移 GPU 多卡 job；YAML replace 加断言 |

### L3 主导/含 L3 入口（18 个来源文件）

| 旧文件 | 用例 | CPU实测 | 目标与处置 |
|---|---:|---:|---|
| `test_endtoend.py` | 8 | 8s | **L3** → `scenarios/test_process_3body.py` + `scenarios/test_real_data.py`；simple/with_trans 拟合+写出 L3；real-data special job；输出 tmp_path |
| `test_free_phsp.py` | 5 | 6s | **L3** → `scenarios/test_streaming_phsp.py`；与 free_phsp_matrix 合并；改 dev/tmp_path；去硬编码 .cuda() |
| `test_free_phsp_matrix.py` | 2 | 13s | **L3** → `scenarios/test_streaming_phsp.py`；并入 streaming；ROOT/改写 helper 共用 |
| `test_hessian_bwr_spec.py` | 2 | 2s | **L3 (GPU)** → `scenarios/test_precision_special.py`；BWR 二阶特化数值 L3；env 子进程/fixture 隔离 |
| `test_identical.py` | 11 | 15s | **L3** → `scenarios/test_identical.py`；保留 L3；3 体强，后续补组合/4 体 |
| `test_interp.py` | 3 | 3s | **L3** → `scenarios/test_models_extended.py`；Interp 表格/ROOT 形状 L3；options 等价可 L2；统一 importorskip |
| `test_m2_state_protocol.py` | 5 | 29s | **L3** → `scenarios/test_state_lifecycle.py`；与 state_interleaving 合并/共用 helper；硬编码尺寸改动态 |
| `test_m2_write_interf.py` | 14 | 51s | **L3 + contracts** → `scenarios/test_write_state.py` + `contracts/`；3 静态 → contracts；writeInterf/错误恢复/流式 L3；去重 |
| `test_matrix_validation.py` | 5 | 32s | **L3** → `scenarios/test_fit_fraction.py`；不变量/规范/独立路径/60-toy L3；toy 标 statistical/slow；删重复 |
| `test_memory_monitor.py` | 1 | 1s | **L3 hardware/opt-in** → `hardware/test_memory_monitor.py`（或 `scripts/bench_write_memory.py`）；40GB/分钟级，不进默认层；标 hardware/perf；阈值环境化 |
| `test_native_float.py` | 2 | 2s | **L3/special** → `scenarios/test_native_float.py` + float-build job；native float 专用构建；不混入默认层；防假绿 |
| `test_nested_resonances.py` | 2 | 11s | **L3** → `scenarios/test_models_extended.py`；5 体嵌套 FD/Hessian L3；缓存 GENBOD 数据；slow |
| `test_p2c_allocation_audit.py` | 6 | 16s | **L3 audit/opt-in** → `audit/test_allocation_audit.py`；CPU-only 账本审计；标 audit/heavy，默认不跑；上界按 build 标定 |
| `test_phase4_fit_driver.py` | 11 | 10s | **L3 + contracts** → `scenarios/test_fit_driver.py`；fit.py 集成 L3；AST 静态 → contracts；stub/sys.modules 改 subprocess 或串行保护 |
| `test_read_interference_example.py` | 1 | 6s | **L3/example** → `scenarios/test_fit_fraction.py` 或 `example/tests/`；公式回归；可移 example tests；与 efficiency 去重 |
| `test_state_interleaving.py` | 6 | 35s | **L3** → `scenarios/test_state_lifecycle.py`；与 m2_state_protocol 合并/共用 helper；与 write/state 去重 |
| `test_static_budget.py` | 2 | 2s | **L3 (GPU)** → `scenarios/test_static_budget.py`；静态因子优化路径 L3；子进程输出 JSON 化；GPU gate 保留 |
| `test_theta_propagation.py` | 6 | 22s | **L3** → `scenarios/test_theta_io.py`；θ→FF/ROOT 端到端 L3；统一 uproot skip；减少重复 analysis init |

### contracts/静态/构建（7 个来源文件）

| 旧文件 | 用例 | CPU实测 | 目标与处置 |
|---|---:|---:|---|
| `test_architecture_boundaries.py` | 10 | 3s | **contracts + L2** → `contracts/test_architecture.py` + `functional/test_public_api_contract.py`；静态 include/边界审计移 contracts；API 合同留 L2 |
| `test_fit_state_purity.py` | 5 | 5s | **contracts + L3** → `contracts/test_fit_purity.py` + `scenarios/test_state_lifecycle.py`；4 静态移 contracts；1 动态并入 state lifecycle |
| `test_m2_boundaries.py` | 19 | 8s | **contracts + L2** → `contracts/test_architecture.py` + `functional/test_public_api_contract.py`；16 静态 → contracts；3 live API 检查留 L2；去重 |
| `test_p2c_execution_plan.py` | 16 | 22s | **contracts + L3** → `contracts/` + `scenarios/test_plan_ledger.py`；8 静态 → contracts；8 行为/账本 L3；共用 plan/ledger helper |
| `test_p2c_hardening.py` | 17 | 39s | **contracts + L3** → `contracts/` + `scenarios/test_plan_ledger.py`；5 静态 → contracts；12 行为 L3；与 execution_plan 去重 |
| `test_pure_host_model.py` | 28 | 2s | **contracts/build** → `contracts/test_host_model_boundaries.py` + `tests/cpu_backend/`；静态/C++ 编译/ldd 交 contracts 与 C++ host gate；pytest 留薄 API 检查 |
| `test_runtime_boundaries.py` | 33 | 9s | **contracts + L2** → `contracts/test_runtime_boundaries.py` + `functional/test_runtime_api.py`；27 静态 → contracts；6 行为/API 窄面 L2 |

### 8.1 非 pytest 资产/工具（不改变用途，只明确归属）

| 资产 | 归属 | 说明 |
|---|---|---|
| `tests/fd_utils.py` | L1 辅助 + L3 数值 | 有限差分分类器；本身有 `test_fd_utils.py` 自测；应移到 `tests/support/fd.py` 并保留公开的测试适配 |
| `tests/cpu_backend/`（C++ host 测试、`build_and_run.sh`） | 外围构建门禁 | 不并入 pytest；`test_pure_host_model.py` 的真实编译/ldd 部分并入 |
| `tests/baselines/static_model_baseline.json`、`benchmark_baseline*.json`、`ab_m1/`、`fingerprint-*.json` | 发布/硬件门禁 | 继续由 `capture_static_model_baseline.py`、`benchmark_baseline.py`、`ab_fingerprint.py`、`ab_m1_parent_vs_head.py` 维护；pytest 只读快 golden |
| `tests/fit_benchmark.py`、`generate_*_data.py`、`prepare_real_data.py`、`update_golden.py`、`tests/golden/` | 工具/资产 | 保留；`test_endtoend` 真实数据基准由脚本/集群 job 承接 |
| `scripts/run_tests.sh` / `run_tests_parallel.sh` / `run_tests_gpu.sh` / `run_tests_float.sh` | 门禁入口 | 见 §9.2：改为 marker/profile 驱动，保留全量/硬件/float 入口 |
| `scripts/bench_fitloop.py` / `tests/baselines/benchmark_baseline.py` / `scripts/cluster/perf_probe.py` | 精确 benchmark 工具 | 不在 L1/L2 默认；`perf_probe.py` 应去掉硬编码 `/home/whitewash` 路径；与 `test_perf_smoke.py` 分工 |
| `scripts/ab_fingerprint.py` / `ab_m1_*` / `capture_static_model_baseline.py` / `scripts/cluster/multigpu_*` | A/B、fingerprint、多卡 | L3/nightly/发布门禁调用；不进 pytest 收集 |
| `scripts/cluster/job_validate_all.sh`、`debug_tests.sh`、`mem_probe.py` | 集群 | 更新 pytest 选择方式与调试入口；保留多卡/显存/perf 步骤 |

---

## 9. 基础设施、运行入口与迁移计划

### 9.1 `conftest.py`、support 与 fixtures

- `conftest.py` 瘦身：只保留 session 级 `chdir tests/`（过渡期）、路径常量、`dev`/`cuda_device`/`cpu_build`/`native_float`/`real_data`/`multigpu` fixture、marker 自动附加、全局 env 清理（autouse 清理 `CTPWA_*` 白名单或全部测试相关变量）；业务 helper 全部移 `tests/support/`。
- `tests/support/` 模块建议：

  | 模块 | 内容 |
  |---|---|
  | `paths.py` | `REPO_ROOT`、`TESTS_DIR`、`CONFIGS_DIR`、`DATA_DIR`、`GOLDEN_DIR`、`BASELINES_DIR`、`ARTIFACTS_DIR`；所有测试/工具从此导入，不再用 `Path(__file__).parent*` |
  | `configs.py` | 临时 YAML 构造/改写（路径注入、环境覆盖）、最小配置工厂；避免 `.replace` 静默失败（改后断言/解析校验） |
  | `params.py` | `make_params`/耦合向量/θ 名义值/seed；统一 CPU 生成再转设备，避免跨后端 RNG 差 |
  | `root_io.py` | 读取 `interference_*`/`integrals`/`hfit`/`hdata`、权重-直方图合同；conftest 里现有 `_read_root_matrices`/`fit_fraction_matrix` 迁入 |
  | `fd.py` | 从 `tests/fd_utils.py` 迁移，统一 FD 步长/容差/分类器 |
  | `ledger.py` | `_fit_plan`/`_memory_ledger`/`_alloc_ledger` 读取/对账 helper；`internal` 标记与版本断言集中一处 |
  | `static_audit.py` | `_strip_comments`/`_includes`/`_transitive_reaches` 等，供 `contracts/` 与 `test_pure_host_model` 共用 |
  | `perf.py` | warmup/median/GPU Event/sync、负载检测、阈值读取、JSON 记录 |
  | `artifacts.py` | 失败上下文与 diff 写入 `build/test-artifacts/` |

- **设备 fixture 语义**（解决现状混淆）：
  - `dev`：后端自适应（CPU build→cpu，CUDA build→cuda:0），用于两端数值用例；
  - `cuda_device`（替换现 `device`）：真 GPU 必需，无卡 skip，标 `gpu`；
  - `cpu_build`/`native_float`/`real_data`/`multigpu`：显式 skip 条件；所有 skip 计入报告。
- **环境/状态**：autouse 清理 `CTPWA_*`；`clean_plan_env` 类 fixture 用完整白名单/快照恢复；账本/`sys.modules`/全局缓存用例放子进程或串行组；不依赖 `gc.collect()` 时序。
- **产物**：所有写文件用 `tmp_path` 或 `ARTIFACTS_DIR`；禁止写 `tests/outputs`、`tests/configs/_gen_*.yml`；测试结束清理。

### 9.2 运行入口与门禁 profiles

| Profile | 命令（迁移后） | 目标 | 频率 |
|---|---|---|---|
| L1 CPU | `CTPWA_DEVICE=cpu pytest tests/debug -q` | ~90 s（硬上限 2 min） | 每次编辑/提交 |
| L1 GPU 子集 | `CTPWA_DEVICE=cuda pytest tests/debug -m gpu -q` | ≤5 min | 改 GPU 路径时 |
| L2 CPU | `pytest tests/functional -q -m "not gpu and not slow"` | ≤8–10 min | 每 PR |
| L2 GPU 单卡 | `pytest tests/functional -m "gpu and not (hardware or slow)" -q`（含 `perf`） | ≤15–20 min（按文件进程隔离） | GPU 门禁/PR |
| L3 CPU | `pytest tests/scenarios -q -m "not hardware and not slow"` | ≤20–25 min | 合并前/nightly |
| L3 GPU | 按 `-m "scenario and gpu"` 分批（沿用进程隔离） | 30–45 min | nightly/发布前 |
| 硬件门禁 | `python scripts/cluster/multigpu_parity.py`、`multigpu_results.py`、`pytest tests/hardware -m "large_mem or multigpu or audit"`、`run_tests_float.sh`、真实数据 job | 按硬件 | 集群/nightly/发布 |
| Contracts | `pytest tests/contracts -q` | <10 s | 每次提交/CI |
| Full/release | `scripts/run_tests.sh`（CPU 全量）、`scripts/run_tests_gpu.sh`（GPU 门禁，marker 驱动）、`scripts/ab_m1_parent_vs_head.py`、golden/fingerprint | 全量 | 发布/维护者 |

- **脚本迁移**：
  - `run_tests_gpu.sh`：把 13 个手工 `BATCHES` 换成 `-m` 查询 + 文件级/进程级隔离（为显存安全可保留按域分批表，但由 marker/目录自动生成或校验，不能再漏 `forward_ad`）；13 批后的 `multigpu_parity/results` 调用保留；输出每条批次的 passed/skipped 与 skip 清单。
  - `run_tests_parallel.sh`：过渡期保留逐文件并行；先修 `test_static_model_baseline` 并行失败（定位共享状态/负载敏感点）；长期可与 `pytest -n`（xdist）结合，但 GPU/账本/全局 env 用例必须隔离。
  - `run_tests.sh`：发布全量入口；可加 `--profile l1|l2|l3|contracts|full`，但默认行为保持全量直到迁移完成。
  - `run_tests_float.sh`：不变（重编 float `.so` 后跑 special 用例），改 marker 选择。
  - `job_validate_all.sh`：`pytest .` 仍是全量；资源已修（16 CPU/50GB、`MAX_JOBS=8`）；marker 后保持全量并显式输出 skip 清单；`debug_tests.sh` 改为推荐 `tests/debug`/`-m debug` 用法。
- **Skip 预算与 GPU 完整性**：每次 GPU 门禁记录 skipped 数/原因；`-m "gpu"` 的收集数与预期清单对比；`test_toymc_state` 等“仅 CPU”用例补 GPU 版或明确列为已知覆盖缺口；多卡/40GB/native float/real data 在对应门禁必须实际运行并归档证据。

### 9.3 迁移计划（分阶段、可回退）

| 阶段 | 内容 | 验收 |
|---|---|---|
| **P0 基础设施（0 测试语义变化）** | 本文档评审通过；`pyproject` marker/`--strict-markers`；`tests/support/` 路径/params/root/fd/ledger/static_audit/artifacts；`conftest` 清理与设备 fixture；保留旧文件位置，用模块级 marker/映射清单登记层 | 旧门禁仍全绿；新 marker 可选中旧文件；映射 73 文件 100% 覆盖；并行失败定位/修复 |
| **P1 L1 Debug** | 按 §5.2 抽取/合并/新建 L1 文件；`scripts/debug.sh`（或更新 cluster debug）；失败上下文；实测 L1 ≤90 s | L1 CPU ≤90 s（硬上限 2 min）；核心子系统都有入口；无仓库污染；旧全量仍绿 |
| **P2 L2 Functional+Speed** | 按 §6 拆合并；新增 `test_perf_smoke.py`（结构/资源/宽松计时/边界/缩放）；补 4 体/trans 等需要的 L2 合同；GPU marker 化并补 `forward_ad` | L2 CPU ≤10 min、GPU 单卡 ≤20 min；perf smoke 在 2×A100/5060 验证且不 flaky；GPU 门禁自动覆盖无漏项 |
| **P3 L3 Scenarios** | 合并 state/fit fraction/streaming/objective 等；新建 4 体、chains_exact、trans×FF、非均匀效率等 P0 用例；统计/40GB/多卡/float/real data 移 hardware/special/audit；重命名/退役旧里程碑文件 | L3 CPU ≤25 min（不含 opt-in）；GPU 分批通过；2×A100 全量/parity/results/golden/fp/A-B 通过；无覆盖净损失 |
| **P4 清理与文档** | 删除/归档旧文件；`contracts/` 静态审计收敛，去重硬编码；更新 `ARCHITECTURE_REFACTOR_PLAN` §7、README、历史 notes 旧层名注；CI 脚本切换 | 全量 CPU/GPU/多卡门禁；`pytest --collect-only` 与映射清单核对；文档无过期命令 |

- 初步工作量估计：P0 0.5–1 天、P1 1 天、P2 1–2 天、P3 2–3 天、P4 1–2 天（可与 GPU/多卡验证并行）；实际以维护者确认为准。
- 风险与缓解：

| 风险 | 缓解 |
|---|---|
| 搬目录踩 `Path(__file__)`/cwd 假设 | 先做 P0 paths/support，不改语义；逐文件迁移并跑对应 L1/L2 回归 |
| 拆文件丢覆盖或重复 | 73 文件映射表 + 旧→新用例清单；迁移后核对用例数/断言；旧文件删除前逐项确认 |
| 速度阈值在 CI/未知 GPU 抖动 | 默认只设宽松绝对上限（10–50× 余量）；严格对比仅 release/同硬件；负载高 skip 并记录；artifacts 趋势 |
| 静态扫描移走后漏架构回归 | 保留精简 `contracts/`（公共 API、依赖方向、无泄漏/单例、kernel 资源）并进 CI；删除的仅里程碑一次性扫描 |
| 私有诊断/内部 API 变动拖红 | L1/L2 公共 API 优先；内部依赖统一走 `support/ledger.py` 并标 `internal`；只在 L3/contracts 检查内部面 |
| skip 假绿/多卡与特殊构建未测 | skip 清单/预算；GPU 门禁比较收集数；2×A100、40GB、float、real-data 有独立证据归档 |
| 与现有多卡/发布门禁冲突 | 保留旧脚本入口为薄包装；新 marker/profile 与旧分批一一对应；先并行验证再切换 |

### 9.4 新测试编写规范（checklist）

- [ ] 放在正确目录（`debug/`、`functional/`、`scenarios/`）；自动层 marker 生效；需要时加 `gpu`/`slow`/`internal`/`perf` 等 marker。
- [ ] 使用 `tests/support/` 的路径/参数/ROOT/FD/ledger helper；不复制私有 helper；不写 `Path(__file__)` 相对路径。
- [ ] 默认公共 API；用 `_internal`/私有诊断时标 `internal` 并写清原因；禁止无标记地依赖内部字段。
- [ ] 输出/临时文件用 `tmp_path`/`ARTIFACTS_DIR`；不改仓库 configs/outputs；不依赖 import 副作用。
- [ ] 确定性：固定 seed；不依赖 `gc.collect()`/时序/负载；并发/并行安全；环境变量用 fixture 保存恢复。
- [ ] 失败信息含预期/实际/位置/阈值/配置/后端；L1 尽量单一故障模式。
- [ ] 速度测试：只测稳定态、warmup + median、GPU sync、宽松阈值、记录 JSON；不把精确 benchmark 阈值写进日常测试。
- [ ] xfail 仅用于已知且有跟踪项的问题，`strict=True`，修复时移除；新 skip 必须在门禁输出可见。
- [ ] 源码/AST/文档检查放 `contracts/`，不要混进行为测试；断言语义（正则/结构）而非空白/文案细节。

---

## 10. 待确认决策（建议默认值）

| # | 决策 | 建议默认 | 影响 |
|---|---|---|---|
| D1 | 分层载体：目录定层+自动 marker，还是仅 marker 平铺？ | **目录定层 + 自动 marker + 正交 marker** | 改动量较大但 L1/L2/L3 入口最清晰；迁移可渐进 |
| D2 | 默认 `pytest` 范围 / L1 默认后端 | `pytest` 全量；L1 默认 `CTPWA_DEVICE=cpu`，GPU 用 `-m gpu` | 防止默认隐藏 L3；调试体验最好 |
| D3 | 速度阈值与接入 | 默认宽松绝对上限（GPU NLL≤50 ms/grad≤100 ms/Hess≥500 ms；CPU 100/200/2000 ms）+ 记录 JSON；`CTPWA_PERF_STRICT=1` 走基线 ≤10×；负载高 skip | 不 flaky，能抓 block/grid 级退化 |
| D4 | contracts/静态、C++ host、golden/fp/A-B、benchmark、hardware 是否留三层之外？ | **是**，作为外围门禁；`contracts/` 必跑 CI，其余按 profile/硬件 | 避免三类测试被静态/重型用例淹没 |
| D5 | L3 缺口优先级 | **P0**：4 体端到端、chains_exact analysis 级、trans×FF、非均匀效率；**P1**：4 体 FF、deep trans 处理、4 体 identical 评估；**P2**：5 体全流程/真实数据分析 | 直接对应用户点名 3/4 体、trans、identical、chains_exact、fit fraction |
| D6 | 旧 L0/L1/L2 文案与旧文件 | retire 旧层名；旧文件按 §8 改名/拆分/合并；历史文档保留原文+注 | 消除新旧 L1/L2 混淆 |
| D7 | 本轮实施范围 | 先做 P0（marker/support/映射）与 P1（L1），再 P2/P3；还是直接一次三层搬迁？ | 建议分阶段；先小步验证 L1 体验再动全量 |

**下一步**：确认 D1–D7 后，可按 P0→P1 先落基础设施与 L1 Debug 层（预计 1–2 天可看到“≤90 s 调试入口”），再推进 L2 perf smoke 与 L3 过程补测；期间旧门禁保持全绿，最后统一切换脚本与文档。
