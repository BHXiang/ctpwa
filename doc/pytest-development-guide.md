# CTPWA pytest 测试体系设计与开发指南（三层方案）

> 状态：**设计稿 v4（2026-12-20；v2 采纳首轮评审，v3 补多 GPU §7.4，v4 采纳复审：退出语义/provenance、空分片两种合同、软时间预算与超时现场、本地→集群流程）**。**实施已落地，评审跟进修复已完成并独立复核**（共享 θ 污染、CUDA ulp/FD、λmin/static 稳定性、weights FD 容差、provenance arch、多卡 PARTIAL、GPU 权重分批、CPU 内存预检），见 [pytest-migration-report.md](pytest-migration-report.md)（迁移/验证/遗留 + §11 评审修复 + §11.7 独立复核）、[pytest-qa-notes.md](pytest-qa-notes.md) §11、[tests/README.md](../tests/README.md)（速查）与 [tests/migration_map.yaml](../tests/migration_map.yaml)（73 旧文件 → 新三层逐项映射）。本文保留设计/盘点原文；文中“尚未改动任何测试/脚本”指 v4 定稿时状态。
> 盘点基线：`refactor/model-runtime-m1` @ `542baa0`（含 2×A100 多卡验证归档）。
> 涉及范围：`tests/` 下 73 个 `test_*.py`、954 个 pytest 用例；C++ host 测试、golden/fingerprint/A-B/benchmark 工具、集群作业脚本作为外围门禁一并定位，但不改变其用途。
> 相关文档：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md) §7（门禁策略）、[architecture-m2-phase3-4-notes.md](architecture-m2-phase3-4-notes.md)（验证证据）、[free-param-test-plan.md](free-param-test-plan.md)（历史性能实验分层，**不是**本文的测试分层）。

---

## 0. 结论摘要

用户提出的三层目标很明确：**L1 方便开始找 bug 的 debug 层 → L2 主要功能与速度（宽泛）验证层 → L3 3 体/4 体/trans/identical/chains_exact/fit fraction 等具体过程验证层**。考察 73 个文件后，本文建议：

1. **用“目录定层 + marker 选维度”**：
   - 目录：`tests/debug/`（L1）、`tests/functional/`（L2）、`tests/scenarios/`（L3）；`tests/contracts/` 放静态/架构/文档合同（**三层之外**）。
   - marker：层 marker 由目录自动附加；正交维度用 `debug_core` / `cpu_only` / `cuda_required` / `multigpu` / `large_mem` / `native_float` / `real_data` / `perf` / `slow` / `statistical` / `internal` / `hardware` / `audit`。
   - **未标 `cpu_only`/`cuda_required` 的普通测试是“后端通用”的**（用 `dev` fixture）：CPU 与 CUDA 后端都应运行。CPU/GPU 选择用**排除法**，不要用 `-m gpu` 正选（会漏掉大量通用数值测试）。
   - 旧的 `L0/L1/L2` 文案（8 个测试文件、`conftest.py` 注释、`scripts/run_tests.sh` 的 `-k "L0 or L1"`、`free-param-test-plan.md` 的性能实验 L0–L4）**全部退役或改名**，避免与新 L1/L2/L3 混淆。
2. **L1 Debug** 分两个入口：`debug-core`（核心冒烟 **≤60 s**）与 `debug-extended`（完整 L1 **≤2 min**）；候选约 18–20 个文件；从现有最快、最单一故障模式的用例迁移，并由 Track B 补 3 个最小 smoke（数值 NLL/grad/Hessian、fit fraction、writeResult）。**不为了压时间把有价值的用例强行移出 L1**；单文件/`-k` 秒级到 10 s，默认 CPU 后端，失败信息自带 backend/device/config/seed/shape/最大误差。
3. **L2 Functional + Speed**：覆盖公共 API、主要函数、代表性数值、写出/Objective/ToyMC 合同；新增 `tests/functional/test_perf_smoke.py`（marker `perf`），判据**按确定性从高到低**：① launch/plan 结构不变量；② kernel 资源检查（`cuobjdump` STACK/REG/SMEM/maxthreads）；③ 分配/事件边界/缩放；④ 宽松墙钟 canary（大约当前实测的 10–50×）。只抓“block/grid/polMode/occupancy 写错、漏尾块、量级退化”，不追求精确 benchmark；精确 benchmark 仍留在 `scripts/bench_fitloop.py`、`tests/baselines/benchmark_baseline.py`、`scripts/cluster/perf_probe.py`，真正性能回归放同硬件独占 runner 的定时门禁。性能环境不满足记 **NOT_EVALUATED**（不能算 PASS）。
4. **L3 Scenarios**：按物理过程与状态生命周期组织，合并现有 `identical`/`efficiency`/`interference`/`matrix_*`/state 测试并去重；**优先补缺口**：① 4 体端到端（NLL/梯度/Hessian + writeResult；4 体 fit fraction 需新增带独立 `phsp_truth` 的配置）；② `chains_exact` **三类**分析级测试（等价选择 / 子集 vs 独立最小配置 / 真子集差异，不能简单断言“过滤前后 NLL 等价”）；③ `trans × fit fraction`、非均匀效率；④ 数据相关的 Objective 约束测试。重统计/40GB 显存/多卡/原生 float/真实数据拆成 `hardware`/`audit`/`special` 门禁；但**快速 CPU AllocLedger、live bytes、异常释放与快速故障注入留在 PR**，不要全部 opt-in。
5. **静态源码扫描（收益最大的减负项）**：按粗略统计约 35 个测试文件直接读源码/头文件/构建产物；仅 runtime/plan/boundary 三组 24 个文件里就有 64 个静态用例。建议统一迁到 `tests/contracts/`（或 `scripts/check_arch.py` 类工具），不进 L1–L3 的失败归因；`test_mod_kernel_local_mem.py` 的 `cuobjdump` 资源检查保留并扩展，归入 L2 kernel 健康检查。
6. **不进入 pytest 的资产**：golden **捕获**工具（`capture_static_model_baseline.py`）、fingerprint/A-B、完整 benchmark、C++ host 测试、集群多卡 parity/results、40GB memory monitor、CUDA alloc-ledger 专项审计 —— 继续作为工具/发布/硬件门禁；**golden 验证仍应是 pytest 的正常部分**（快速 golden 在 L2，慢/全量在 L3/nightly），只是捕获工具不放进 pytest。
7. 现状里已发现三个应在迁移前修掉的问题：① `JOBS=5 bash scripts/run_tests_parallel.sh` 时 `test_static_model_baseline.py` 有 2 例失败（单独跑 86 passed/1 skipped/35 s 通过），说明该文件存在并行/负载敏感或共享状态问题；② `scripts/run_tests_gpu.sh` 的 13 个手工批次漏了 `test_forward_ad.py`（GPU 数值相关），且新增文件不会自动进入门禁——marker 化后应自动解决；③ `run_tests_parallel.sh` 用 `--tb=no` 且失败后立即删日志、`run_tests_gpu.sh` 只打印末尾 20 行——**失败现场没有保留**，需改为保留失败/超时日志与完整命令/环境。
8. **迁移与新覆盖分两条轨道**：**Track A** 只做 markers/support/paths、文件归属、helper、运行入口、失败产物，不新增物理断言（用 invariant 覆盖清单证明迁移前后等价）；**Track B** 独立补 4 体、chains_exact、trans×FF、非均匀效率、数据相关 Objective 约束及 L1 smokes/性能 smoke。先做 3–5 个文件的迁移试点，再铺开，避免把“搬迁错误”和“新场景失败”混在一起。

9. **多 GPU 不进日常全量，只做“卡数增量”小集合**：本机单卡已覆盖绝大多数功能，多卡只需验证 GPU-count invariance 与 nGpus>1 特有路径（事件切分/空分片/offsets、跨卡 reduce/peer/scratch、主设备/恢复、plan/ledger、batch cap、streaming Gram/write）。常规多 GPU 门禁 = `multigpu_parity.py` + `multigpu_results.py` + `tests/hardware/multigpu/` 约 8–12 个 pytest 用例（**≤15–20 min 为软预算**，超时保留阶段现场、不算通过/普通 skip）；全量 2 卡 pytest（2×A100 实测 1:37:27）留 nightly/merge。**空分片分两种合同**：resident 初始化某卡 0 事件**显式拒绝**；tail batch `active_gpus<cap` 支持。**退出语义**：本机单卡跑多卡 profile 可 `NOT_EVALUATED` 且退出 0，但不得写“多卡通过”；CI 双卡节点若 <2 卡或 `multigpu` 有 skip 则非零失败。**provenance**：本机/集群记录并校验 commit、build_info、CUDA arch、测试配置 hash。定位流程见 §7.4：先分阶段（NLL→grad→Hessian→强度→派生→写出→设备/状态），再按特征/边界/每卡布局 bisect，最后下探 per-GPU reduce/peer/scratch。

**待确认决策**见 §10（D2/D3/D5/D9/D10 已按评审与多卡复审补充）；确认后按 §9.3 分阶段实施（Track A + Track B，总约 1 周，可并行）。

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
2. **`debug-core` 目标约 1 分钟、`debug-extended` 目标不超过 2 分钟**，能告诉你“大概是哪类问题”；L2 必须覆盖主要公共函数并给出宽松的 kernel/速度健康信号；L3 必须保留过程深度与物理不变量。
3. **速度阈值要宽**：PR 默认只抓 10×–50× 量级退化、漏算/串行化/错误 launch 形状；真正的性能回归放同硬件独占 runner 的定时门禁，严格 benchmark 对比留给独立工具和 release 模式。
4. **公共 API 优先**：L1/L2 尽量只用 `ctpwa.decayinfo` / `dev` / `analysis` / `toymc` / `backend()` / `build_info()`；必须用 `_internal` 或私有诊断（`_fit_plan`、`_memory_ledger`、`_alloc_ledger`）时显式标 `internal`，避免内部改名把 L1/L2 拖红。
5. **不做假绿**：GPU/特殊构建/真实数据/多卡的 skip 要有预算与清单；不能因为 CPU 构建全绿就宣称 GPU 已测。性能测试环境不满足记 `NOT_EVALUATED`（单独报告，不算 PASS）；不把全量 `CTPWA_*` 环境变量清空，只快照/恢复测试声明的变量。
6. **测试不污染仓库**：输出/临时配置一律 `tmp_path` 或 `build/`；不在 import 期写文件；不留 `tests/outputs`、`configs/_gen_*.yml`。**失败/超时日志必须保留**（通过才删），GPU 批次保留完整输出而不是只打末尾若干行。
7. **迁移优先保测试语义**：先映射、抽路径、加 marker，再搬文件/拆合并；不允许以“重写 pytest”为由删除尚未被新用例覆盖的行为断言。

### 1.3 与旧术语的关系（必须先统一）

- `conftest.py` 注释里的 L0/L1/L2 指“合成数据 / 真实数据”数据层级；`test_structure.py` 等 8 个文件 docstring 里的 L0/L1/L2 是旧“结构/数值/端到端”分层；`doc/free-param-test-plan.md` 的 L0–L4 是性能实验分层。三者都与本文三层**无关**。
- 新约定：**目录/层名用 `debug` / `functional` / `scenario`，marker 用同名**；新体系文档/报告可用 `L1/L2/L3` 作为 debug/functional/scenario 的简称，但测试代码、marker 与运行入口优先写目录/marker 名；**禁止再新增旧数据层语义的 `L0/L1/L2` 注释**。历史文档保留原文但加注“旧层名，已由 pytest-development-guide 取代”；`scripts/run_tests.sh` 的 `-k "L0 or L1"` 是死示例（实测 0 命中），已删除/改为新 marker 示例。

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
11. **失败现场保留不足**：`run_tests_parallel.sh` 用 `--tb=no`，每个文件跑完立即 `rm -f` 日志（失败也一样）；`run_tests_gpu.sh` 失败只 `tail -20`。CI 失败后缺少完整命令/环境/backend/build revision/日志，无法直接复现。

### 2.3 用户点名的 L3 过程覆盖现状

配置分布（69 个 `tests/configs/*.yml`，按 `Data.order` 末态数）：**三体 54、四体 8、五体 4、六体 1、八体 1、无数据 1**；三体是主战场，4 体已有配置但端到端验证薄，5+ 体主要在链展开/生成器。

| 过程 | 现有直接覆盖 | 评价与缺口 | 目标 |
|---|---|---|---|
| **3 体** | `test_endtoend`（simple/with_trans 拟合+写出）、`test_identical`（ident2/3）、`test_efficiency`、`test_matrix_*`、`test_interference`、`test_precision`、`test_phase3_toymc`、`test_phase4_*`、`test_mc*`、`test_numerical`、`test_cpu_*`、`test_theta_propagation` | 覆盖最全但**重复/过饱和**；深层 trans 仅结构覆盖 | 汇总为 `scenarios/test_process_3body.py`，去重、保留一条完整链路 |
| **4 体** | `test_mc`（仅生成器参数化）、`test_legends`（仅展示）；`test_numerical`/`test_cpu_numerics`/`test_static_budget` 用 `hess_mult`/`static_nodes`；`test_trans_host`/`test_parameter_plan`/`test_static_model_baseline` 用 `trans_multi*`/`hess_mult` | **几乎没有端到端**：无 4 体 fit/writeResult/fit fraction/identical；4 体 trans 只到 host/数值 | 新增 `scenarios/test_process_4body.py`（P0） |
| **trans** | `test_trans_host`（13 例，折叠/片段/环/ONE）、`test_structure`、`test_parameter_plan`、`test_numerical`（with_trans/no_trans）、`test_endtoend`、`test_phase3/4`、`test_legends` | 结构/host 强；但 `with_deep_trans` 的 NLL 已知恒 1e30（strict xfail），**无 trans × fit fraction**，4 体 trans 无 NLL 端到端 | `scenarios/test_trans.py`：数值+FF；deep trans 明确修复或标注；新增 trans×FF（P0） |
| **identical** | `test_identical`（11 例：ident2/3/4 交换对称、hfit 权重、intensity、FD 梯度、Hessian 对称）；`test_cpu_backend`/`test_static_model_baseline` 等间接 | 3 体直接覆盖强；仅 3 体；无 identical×FF / identical×trans / 4 体 identical | `scenarios/test_identical.py`；组合场景按需补（P2） |
| **chains_exact** | `test_chains_exact`（2 例：trans 分组保留、子集不做笛卡尔积，host）；`test_parameter_plan`（等价）、`test_static_model_baseline`（golden）、`test_config_validation`（错误） | **没有 analysis 级 A/B/C 三类验证**（等价选择 / 子集 vs 独立最小配置 / 真子集差异），是最明显的 L3 缺口之一 | `scenarios/test_chains_exact.py` 新增（P0） |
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
| 时间目标 | `debug-core` **≤60 s**、`debug-extended` **≤2 min**；单文件 ≤30 s；`-k` ≤10 s | CPU **≤ 8–10 min**；CUDA 通用 **≤ 15–20 min** | CPU **≤ 20–25 min**；GPU 30–45 min；硬件门禁另计 |
| 失败要求 | 一眼看出配置/后端/种子/形状/最大误差 | 指向功能/数值/速度/kernel 类别 | 指向具体过程/状态/配置；可用 `-k` 缩小 |
| 典型文件 | `test_config_errors.py`、`test_numerics_smoke.py`、`test_trans_host.py` | `test_nll_grad_hessian.py`、`test_write_result.py`、`test_perf_smoke.py` | `test_process_4body.py`、`test_fit_fraction.py`、`test_state_lifecycle.py` |

### 3.2 正交维度（全部用 marker，不按目录）

| marker | 含义 |
|---|---|
| `debug` / `functional` / `scenario` | 层；由目录自动附加，迁移期也可显式挂 |
| `debug_core` | L1 核心子集（`debug-core` ≤60 s）；其余 L1 为 `debug-extended` |
| `contract` | 静态/架构/文档/构建合同（`tests/contracts/`，三层之外） |
| `cpu_only` | 只能在 CPU 后端构建上运行（如 `test_cpu_api`/CPU AllocLedger）；CUDA 构建应 skip |
| `cuda_required` | 必须真实 CUDA 设备（CPU 构建 skip）；**后端通用**测试不标它 |
| `multigpu` | 至少两张真实 GPU |
| `large_mem` / `native_float` / `real_data` | 40GB+ 显存 / 原生 float `.so` / 集群真实数据子集 |
| `perf` | 速度/资源 canary（环境不满足记 `NOT_EVALUATED`；`CTPWA_PERF_STRICT=1` 可收紧） |
| `slow` / `statistical` | 耗时较长 / 统计抽样检验（可被 `-m "not slow"` 过滤） |
| `internal` | 使用 `ctpwa._internal` 或私有诊断（`_fit_plan`、`_memory_ledger` 等） |
| `hardware` / `audit` | 只能在特定硬件/独立审计跑（40GB monitor、多卡、CUDA alloc ledger 等） |

> **后端选择的统一规则**：默认（不标 `cpu_only`/`cuda_required`）= 后端通用，用 `dev` fixture，在 CPU 与 CUDA 构建都应运行。
> CPU 运行：`-m "not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data"`；
> 单卡 CUDA 运行：`-m "not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data"`。
> 不再使用 `-m gpu` 正选。GPU 门禁必须比较：后端相关收集清单、实际执行清单、skip 清单及原因。
> `multigpu` 用例在 <2 卡时自动 skip；单卡环境应把它报告为 **NOT_EVALUATED / 未验证**，不能把 skip 当作通过；双卡门禁要求 `-m multigpu` 的 skip 数为 0。退出码语义、provenance 校验与超时处理见 §7.4.3/§7.4.5。

### 3.3 三层之外（保留为外围门禁）

- **`tests/contracts/`**：静态源码/include/架构/公共 API 面/文档合同；<10 s，跑 CI/合同门禁，不再混在重测试里。
- **C++ host 测试**：`tests/cpu_backend/`（`build_and_run.sh`）、`scripts/run_state_tests.sh`；继续独立编译/运行。
- **golden / fingerprint / A-B / benchmark 工具**：`scripts/capture_static_model_baseline.py`、`scripts/ab_fingerprint.py`、`scripts/ab_m1_parent_vs_head.py`、`tests/baselines/`、`scripts/bench_fitloop.py`、`tests/baselines/benchmark_baseline.py`、`scripts/cluster/perf_probe.py`；L2/L3 只调用已验证的 golden 数据，不把 A/B/fingerprint 改成日常 pytest。
- **集群/硬件门禁**：`scripts/run_tests_gpu.sh`、`scripts/run_tests_multigpu.sh`（新增：双卡常规门禁）、`scripts/run_tests_float.sh`、`scripts/cluster/job_validate_all.sh`、`multigpu_parity.py`、`multigpu_results.py`、`tests/hardware/multigpu/`（见 §7.4）、`test_memory_monitor.py`（40GB）、`test_p2c_allocation_audit.py` 的**重审计部分**（快速 CPU alloc 计数/live bytes/异常释放仍在 L2/PR）、CUDA alloc-ledger 专项、真实数据/大规模 benchmark。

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
  hardware/                   # 硬件专项（默认不跑）：multigpu/、40GB/、audit/、float/、real_data/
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

### 5.2 目标 L1 套件（`debug-core` ≤60 s；`debug-extended` ≤2 min）

`debug-core` 是“最常用、最小、最快”的入口；`debug-extended` 覆盖其余子系统的单一故障模式。**不为了凑时间指标把有价值的用例移出 L1**；候选 21 个文件，迁移后按实测决定是否合并/裁减到 18–20 个。

| 入口 | 目标文件 | 来源（旧文件） | 覆盖/调试问题 | CPU 目标 |
|---|---|---|---|---:|
| core | `debug/test_build_and_api.py` | `test_cpu_api` 主路径、`test_cpu_backend` 构造 smoke | import、backend/build_info、公共 6 名、`decayinfo`/`dev`/`analysis`/`toymc` 可构造 | ~5 s |
| core | `debug/test_config_errors.py` | `test_config_validation` 常见负例子集、`test_model_host_only` 缺数据 | YAML/外部文件/模型校验/缺 data fail-fast | ~5 s |
| core | `debug/test_trans_host.py` | `test_trans_host`（13 例） | trans 折叠/电荷道/片段名/传递/环/ONE | ~2 s |
| core | `debug/test_chains_exact.py` | `test_chains_exact`（2 例） | chains_exact 全选等价/子集不叉乘（host） | ~2 s |
| core | `debug/test_runtime_program.py` | `test_runtime_program`（去 1 静态） | 无数据 24 config 的 program summary/finalStateOrder/profile | ~2 s |
| core | `debug/test_numerics_smoke.py`（Track B 新） | 从 `test_numerical`/`test_cpu_numerics` 提 simple/eff2 最小路径 | NLL 有限/可微、autograd grad、简单 FD、Hessian 对称/有限 | ~10 s |
| core | `debug/test_fit_fraction_smoke.py`（Track B 新） | `test_efficiency` simple 路径 | `getFitFractions`/`getEfficiency` 能跑、形状/分母/有限 | ~5 s |
| core | `debug/test_write_smoke.py`（Track B 新） | `test_data_weights_write`/`write_result_robustness` 最小路径 | 小样本 `writeResult` 产生可读 ROOT/关键树/不污染仓库 | ~5 s |
| core | `debug/test_objective_synthetic.py` | `test_phase4_objective` 合成项/公开入口子集 | Objective 合成项 value/grad/Hessian、`getObjective` | ~5 s |
| core | `debug/test_generate_mc_state.py` | `test_toymc_state`（+ 必要 GPU 版） | generateMC 前后 NLL/状态不变、seed 复现、weights | ~5 s |
| core | `debug/test_hessian_diagnostics.py` | `test_hessian_diagnostics` | `ctpwa.diagnostics.analyze_hessian` KKT/边界/错误输入 | ~2 s |
| core | `debug/test_fd_utils.py` | `test_fd_utils` | FD 工具/判定器自测（改阈值先跑） | ~2 s |
| core | `debug/test_deep_4pi0_smoke.py` | `test_all_configs`（改名） | nSL=0/深层链配置构造 smoke | ~2 s |
| extended | `debug/test_structure.py` | `test_structure` 的 config/参数/trans 子集（去重） | 配置结构、耦合槽、trans/深层 trans 计数 | ~15 s |
| extended | `debug/test_runtime_core.py` | `test_runtime_core` 轻量子集 | runtime 基本 batch/plan/空批语义 | ~10 s |
| extended | `debug/test_fit_mode.py` | `test_fit_mode` 行为部分（README 检查移 contracts） | fit_mode 0/1、setFitMode 幂等/fail-fast | ~10 s |
| extended | `debug/test_mc_smoke.py` | `test_mc` 的 metadata/2 体/阈值/dat roundtrip | 相空间生成器最小合同 | ~5 s |
| extended | `debug/test_lifecycle_ownership.py` | `test_ownership` | 释放/析构/重复释放 | ~10 s |
| extended | `debug/test_analysis_isolation.py` | `test_workspace_isolation` + `test_write_leaves_state`（合并） | 两 analysis 交替、write 后状态不串 | ~20 s |
| extended | `debug/test_deep_chains.py` | `test_deep_chains` host 部分（去 stdout/ctypes） | deep_4pi0/ppbar 链展开（数据断言） | ~2 s |
| extended | `debug/test_reparam.py` | `test_reparam` | 重参数化 roundtrip/gradcheck（示例工具） | ~2 s |

> 入口估算：core 约 50 s，extended 约 75 s，合计约 2 min（以迁移后实测为准）。`debug_core` marker 标在 core 用例上；`debug-extended` 即 `tests/debug` 去掉 core。
> **L1 不放入**：`parameter_plan` 全量、`static_model_baseline`、`phase3_toymc` 统计、FD/Hessian 多配置遍历、`forward_ad`、real-data、40GB、多卡、C++ 编译、源码扫描。

### 5.3 调试工作流与 triage 表

常用命令：

```bash
# debug-core：每次编辑，目标 ≤60 s
CTPWA_DEVICE=cpu pytest tests/debug -m "debug_core and not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data" -q --tb=short
# debug-extended：完整 L1，目标 ≤2 min
CTPWA_DEVICE=cpu pytest tests/debug -m "not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data" -q --tb=short
# 单卡 CUDA 调试：跑所有非 CPU-only 的 L1（不是 -m gpu）
CTPWA_DEVICE=cuda pytest tests/debug -m "not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data" -q
# 精确定位
CTPWA_DEVICE=cpu pytest tests/debug/test_numerics_smoke.py -x --tb=long
CTPWA_DEVICE=cpu pytest tests/debug -k "trans or chains_exact" -q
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
- **失败现场必须保留**：`run_tests_parallel.sh` 对通过文件可删日志，对失败/超时/崩溃保留完整 `stdout-stderr.log`（`--tb=short -ra`，不用 `--tb=no`）到 `build/pytest-artifacts/<file-or-node>/`，并附命令、退出码、耗时、backend/build_info；`run_tests_gpu.sh` 批次失败保留完整输出而非 `tail -20`。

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

L2 目标约 20–25 个文件；CPU ≤8–10 min、CUDA 通用 ≤15–20 min。**后端通用测试默认不标 `cuda_required`**；CUDA 门禁跑所有非 `cpu_only` 的 L1/L2 测试（见 §9.2 排除法），多卡/40GB/硬件只在 hardware 门禁。

### 6.2 宽松速度与 kernel 健康检查（新增 `functional/test_perf_smoke.py`）

**目的**：只抓“明显写错”的量级问题——block/grid/polMode/occupancy/寄存器/局部内存配置错误、漏尾块、串行化、O(N²)、异常分配；不追求精确 benchmark。精确 benchmark 仍由 `bench_fitloop.py`（1.25× 严格对比，开发者本地）、`benchmark_baseline.py`（完整 benchmark + JSON 归档）、`perf_probe.py`（集群三档）负责。

**判据按“确定性从高到低”排序**：

1. launch/plan 结构不变量（确定性最高，最先查）
2. kernel 资源静态检查（`cuobjdump`）
3. 分配次数/峰值/事件边界/缩放（不用 Torch allocator 代替全部）
4. 宽松墙钟 canary（PR 只作 canary；真正性能回归放同硬件独占 runner 的定时门禁）

#### 6.2.1 判据 1：launch/plan 结构不变量

- 对固定配置（`simple`、`eff2`、`with_trans`、`hess_mult` 等）断言 `getFreeBlockInfo()` 的 `nSL`/`nEv`/`nPolar`/slot 数与期望表一致（期望表放 `tests/baselines/` 或由模型参数推导，不散落硬编码）；
- 断言 launch 形状不退化：`blockDim=256`、`gridDim=ceil(nSL*nEv/256)>0`、polMode 按 `nPolar` 分档（A256/A512/A1024/B16）、大配置不是单 block 串行；
- 现状 `benchmark_baseline._amp_launch_estimate` 只是从源码公式推算，实际 launch 配置未暴露。**建议**在 `AmpGen.cu` 加 host 侧 debug-only launch record（每个 kernel：`kernel name / grid / block / polMode / nEvents / nSL / nPolar`），通过内部诊断接口读取对账；**stdout 只作辅助，不作为首选通道**。`ncu/nsys` 在 nightly 核验真实 launch；公式推算不当作实测。
- 不是静态源码正则；合同侧只保留最小必要断言（公式/参数表可放 C++ host 合同测试 `tests/cpu_backend/`）。

#### 6.2.2 判据 2：kernel 资源静态检查（把 `test_mod_kernel_local_mem.py` 迁入并扩展）

- `cuobjdump -res-usage` 检查 `STACK`（局部帧）、`REG`、`SHARED`、`MAX_THREADS`；至少覆盖 `computeModWithInterference` 的导出/非导出桶，并逐步覆盖 amp/NLL/Hessian/write 热 kernel；
- 阈值沿用/收紧现有 STACK 规则（`N_PAIRS=0` 桶 ≤32 KB、`(200,0)` ≤8 KB、导出桶单调且 <64 KB），新增 REG/SMEM 上限（按实测留 2–3× 余量，记录在基线 JSON）；
- 纯 CPU 构建自动 skip（标 `hardware`/`cuda_artifact` 或 `cuda_required`）；不靠字符串匹配源码；实现上可放 `functional/test_perf_smoke.py` 的一节或 `contracts/test_kernel_resources.py`（属确定性资源合同，运行在 GPU 门禁）。

#### 6.2.3 判据 3：分配、事件边界与缩放

- **事件规模边界**：对 `getIntensity`/`writeResult`/`generateMC`（轻配置）扫 `N ∈ {0, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 65535, 70000}`（至少覆盖 warp/block/grid 边界）；断言有限、前缀一致（`I[:k]` 与小 N 一致）、无漏尾；`writeResult` 另测权重 kernel 分桶边界（50/200/1000 分波附近，按现有可用配置/`N_PAIRS` 规则）；
- **缩放**：`N=1k/10k` 的时间比落在宽松带（建议按实测标定，如 `[0.3, 25]`；只拒绝 O(N²) 或 grid=1 的严重串行化）；Hessian/NLL 时间比有上限（如 ≤200×）；
- **分配/显存（两种账户分开，不能用 `torch.cuda.max_memory_allocated()` 代替全量）**：
  - CTPWA 原生设备缓冲（`cudaMalloc`/`DevBuffer`/`MultiGpuStorage`）不走 PyTorch allocator：应通过 `_alloc_ledger`/AllocLedger 或 backend query 统计实际分配，与 `_fit_plan`/ExecutionPlan 的 region 预算对账（CPU `p2c_allocation_audit` 的快速部分进 PR；CUDA alloc-ledger 专项构建仍是 PENDING，CUDA 上先用 backend query/`nvidia-smi` + 计划 region + `device_leak`）；
  - PyTorch 张量单独用 `torch.cuda.memory_allocated()`/`max_memory_allocated()` 统计，并单独设上限；
  - 不能把 Torch allocator 数字当作“全部显存”去和 FitExecutionPlan 比较。
- **失败注入/账本快速路径进 PR**：坏 Hessian dtype/shape、空 truth/phsp、release 幂等、分配失败后 live bytes/释放恢复、快速 CPU alloc 次数/峰值等（来自 `write_result_robustness`、`m2_write_interf` 的快速子集、`p2c_allocation_audit` 的快速子集）进入 L2/PR；大 aux、尾批、多上下文共存、CUDA alloc ledger、40GB monitor、真实多卡留给 nightly/hardware。

#### 6.2.4 判据 4：宽松墙钟 canary

- 配置：`simple`、`eff2`、`with_trans`、`ident4`（覆盖 1 个到多个耦合/θ）；每个 analysis 只构造一次（session/模块 fixture），warmup 2 次后取 median（NLL/grad 5–7 次，Hessian 3–5 次）；GPU 用 `torch.cuda.Event`/`synchronize()`；CPU 固定 `torch.get_num_threads()` 并记录；`OMP_NUM_THREADS` 写进证据；**init 单独记录，不计入 per-call 时间**；
- **建议默认上限**（按当前 RTX 5060 实测留 ~10–50× 余量；跨硬件取“宽”为准）：

  | 指标 | 当前实测（GPU / CPU） | 默认宽松上限（GPU / CPU） | 严格模式（`CTPWA_PERF_STRICT=1`） |
  |---|---|---|---|
  | NLL（simple/eff2/with_trans/ident4） | 1.0–1.9 ms / 1.0–5.1 ms | **≤ 50 ms / ≤ 100 ms** | ≤ 10× 记录基线 |
  | NLL + autograd grad | 1.4–3.0 ms / 1.1–5.4 ms | **≤ 100 ms / ≤ 200 ms** | ≤ 10× 记录基线 |
  | Hessian | 19–31 ms / 17–147 ms | **≤ 500 ms / ≤ 2000 ms** | ≤ 10× 记录基线 |

  - “记录基线”来自 `tests/baselines/perf_smoke_baseline.json`（按 `backend/precision/GPU 名/架构` 键；缺键时只跑绝对上限并写警告，不 fail）；
  - 默认 PR 门禁只跑绝对宽松上限（canary）；strict 模式用于 release/同硬件回归；
  - 真正性能回归在**同硬件、独占 runner 的定时门禁**中对比基线，避免 PR 机器负载噪声；
- **结果三态**（不能把环境不满足当通过）：

  | 状态 | 含义 | 门禁处理 |
  |---|---|---|
  | `PASS` | 性能检查完成且通过 | 通过 |
  | `FAIL` | 性能检查完成且退化 | 失败 |
  | `NOT_EVALUATED` | 环境不满足（高负载/无 GPU/缺基线等），未形成性能结论 | 单独显示；**不算 PASS**；release/strict 必须为 `PASS`，普通 PR canary 可显式 `NOT_EVALUATED` 但不得宣称“性能门禁通过” |

  - 负载保护：`os.getloadavg()[0] > cpu_count*0.8` 或 GPU 显存被占用时记 `NOT_EVALUATED` 并打印原因；可重试一次；结果写 `build/test-artifacts/perf_smoke.json`（含 status、build_info、设备名、init、NLL/grad/Hessian median/min、样本数、阈值），用于趋势/回填基线。

#### 6.2.5 门禁接入

- `pytest tests/functional -m "perf and not hardware and not large_mem and not native_float and not real_data"` 进 CPU/GPU 单卡门禁；默认宽松上限；`CTPWA_PERF_STRICT=1` 用于 release/同硬件 runner；
- `perf` 测试的收集/执行/`NOT_EVALUATED`/skip 清单必须在门禁输出中单列；GPU 门禁比较后端相关收集清单、执行清单、skip 原因，不能只看 passed 数字；
- 快速 CPU AllocLedger/异常释放/故障注入在 L2/PR；`memory_monitor`（40GB）、CUDA alloc ledger、多卡、ncu/nsys、完整 benchmark 不进 L2 默认；
- `test_forward_ad.py` 补进 GPU 门禁（按默认后端通用 + 非 `cpu_only` 自动进入）；`test_mod_kernel_local_mem.py` 资源检查随 GPU 门禁运行。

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
| `scenarios/test_trans.py` | `with_trans`、`with_deep_trans`、`trans_multi*` | NLL/梯度/Hessian、trans 计数/参数名；fit fraction；深层 trans 现状（`with_deep_trans` NLL=1e30 的 strict xfail 要么修要么明确“仅结构覆盖”） | `trans_host`（host 留 L1）、`numerical`、`parameter_plan` analysis 部分、`legend`/`fit_mode` 部分 | 缺 trans×FF、4 体 trans NLL 端到端；**P0**；`trans × fit fraction` 与 fit fraction 文件协同 |
| `scenarios/test_identical.py` | `ident2/3/4`（+ swap/phsp_swap） | 交换对称（NLL/强度/权重）、hfit 权重、FD 梯度、Hessian 对称/有限 | `identical`（11 例） | 3 体强；组合/4 体可后补；**P1** |
| `scenarios/test_chains_exact.py`（新） | `trans_multi_step`/`trans_multi` 等 | **三类独立断言**：A 等价选择（全选 vs `chains_exact` 全选：链顺序/参数名/slots/NLL/梯度/Hessian/ROOT 一致）；B 子集选择 vs 独立最小配置（先对齐参考振幅/trans 参数映射/波名与参数顺序/归一化，再要求物理数值一致）；C 真子集 vs 全集（**不断言 NLL 相等**：只查被选链静态信息、未选链不进入振幅表、trans 分组不串、参数向量不错位） | 新建 + `test_chains_exact`（host A/C 留 L1）+ `parameter_plan`/`static_baseline` 去重 | **P0：目前只有 DecayInfo 级，无 analysis 级**；不能写成“过滤前后 NLL 等价” |
| `scenarios/test_fit_fraction.py` | `eff2` + 矩阵/误差/效率；新增非均匀效率（独立 `phsp_truth` 与 `phsp`，cut 后形状/效率 ≠1）、trans×FF、4 体 FF | 归一化/闭合、rec=gen、对角=saved_weight、误差矩阵 vs FD、效率比、ROOT schema；toy-MC 误差标 `statistical/slow` | `efficiency` 大部、`interference`、`matrix_errors`、`matrix_validation`、`read_interference_example` | 去重；**P0**：非均匀效率（需新配置）、trans×FF；**P1**：4 体 FF；toy-MC 移 slow |
| `scenarios/test_process_5body.py`（可选） | `deep_4pi0`（5 体末态）、`ppbar_2pi0`（4π+γ）、`nested_free` | 链展开/构造、嵌套自由 θ FD/Hessian、ToyMC 生成器 4/5 体 | `deep_chains`、`all_configs`、`nested_resonances`、`mc` 4/5 体 | 以链/生成器/数值点状为主；**P2**；数据相关 Objective 约束（data-driven 约束/项）作为 Track B 候补 |

> 说明：按 `Data.order` 核对，`hess_mult`/`trans_multi_step`/`trans_multi`/`static_nodes` 为 4 体末态；`ppbar_2pi0`/`deep_4pi0`/`nested_free` 为 5 体末态（`ppbar_2pi0` 是 4π+γ）。当前只有 `eff/eff2` 带 `phsp_truth`（且与 `phsp` 同文件，ε≡1），4 体/非均匀效率测试需要新增带独立 `phsp_truth` 的配置；没有 truth 的 4 体配置只做 NLL/梯度/Hessian/writeResult。

### 7.2 其他 L3 过程域

| 目标文件 | 覆盖内容 | 来源 | 备注 |
|---|---|---|---|
| `scenarios/test_state_lifecycle.py` | 状态协议/交错调用/异常恢复/两实例隔离/写后状态；`getIntensity`/`generateMC` 不污染 fit 状态 | `m2_state_protocol`、`state_interleaving`、`m2_write_interf` 行为、`fit_state_purity` 动态、`write_result_robustness` 双卡 | 与 L1 的 `analysis_isolation` 互补（L1 最小复现，L3 完整协议） |
| `scenarios/test_write_state.py` | `writeInterfResult` 同口径/错误恢复/流式写/账本 | `m2_write_interf` | 3 个静态扫描移 contracts；故障注入可 opt-in |
| `scenarios/test_plan_ledger.py` | ExecutionPlan/chunk/19 regions/峰值账本/B3/env 冻结/三上下文 | `p2c_execution_plan` 行为、`p2c_hardening` 行为 | 需 `_fit_plan`/`_memory_ledger` 的标 `internal`；**快速 CPU AllocLedger（分配次数/live bytes/异常释放）留 L2/PR**，大 aux/尾批/多上下文在此或 nightly |
| `scenarios/test_streaming_phsp.py` | 流式 vs 驻留 NLL/梯度/write；加权 Gram/W_rec；free phsp | `free_phsp`、`free_phsp_matrix`、`static_budget` | `free_phsp` 改 `dev`/tmp；uproot 统一 skip |
| `scenarios/test_models_extended.py` | Interp 表/ROOT 形状、nested 5 体 FD/Hessian、Custom FD/Hessian、gauss/var_equal 数值、barrier 深层 | `interp`、`nested_resonances`、`custom*` Hessian、`constraints` 数值 | 重 FD 标 `slow` |
| `scenarios/test_toymc_process.py` | 权重语义/统计分布/TGen/批/seed/兼容写 | `phase3_toymc` 过程部分、`mc_amplitude`、`mc` 统计、`sampling_math` 统计 | 40k/200k 事件标 `statistical/slow`；TGen 依赖 ROOT |
| `scenarios/test_objective_process.py` | 目标基线/nuisance/FD/writeResult 不变/拟合器接目标 | `phase4_objective` 过程、`phase4_fit_driver` | `fit.py` 通过 Objective 的行为；AST 静态移 contracts；`sys.modules` stub 改 subprocess/串行保护 |
| `scenarios/test_precision_special.py` | BWR 二阶特化、Flatte Hessian、native float、float/hybrid/double 深层 | `hessian_bwr_spec`、`forward_ad` Flatte、`native_float`、`precision` | 需 GPU/float 构建；标 `cuda_required`/`native_float`/`slow` |
| `scenarios/test_theta_io.py` | θ→FF/真值/ROOT、`reCalcAmp` 状态、read_interference 示例 | `theta_propagation`、`read_interference_example`、部分 `m2_write_interf` | uproot/ROOT；减少重复 analysis 构造 |
| `scenarios/test_real_data.py` | real-data smoke/benchmark | `endtoend` 真实数据部分 | 集群真实数据子集；默认 skip，标 `real_data` |
| `hardware/`（非默认） | `hardware/multigpu/`（§7.4 最小增量集）、`test_memory_monitor.py`（40GB）、CUDA alloc-ledger 专项、native float/real-data job、ncu/nsys/profiler | 对应旧文件/脚本 | 标 `hardware`/`large_mem`/`multigpu`/`native_float`/`real_data`；不进 L1–L3 默认；集群门禁/专项构建运行并记录证据；**快速 CPU alloc 审计/故障注入已上移 L2/PR** |

### 7.3 L3 规模与预算

- 目标约 12–15 个文件；CPU **≤ 20–25 min**（nightly/release），GPU **30–45 min**（分批/按进程隔离），2×A100 全量可维持在 ~1.5–2 h 或按需分 job；
- 可按过程选择：`pytest tests/scenarios -k "4body or trans" -q`、`pytest tests/scenarios -m "not slow and not statistical"`；
- 快速分配/故障注入（CPU AllocLedger 计数/live bytes、坏 Hessian/空样本/release 幂等）不放在这里，归 L2/PR（见 §6.2.3）；此处只放大 aux/尾批/多上下文/CUDA alloc ledger/40GB/多卡；
- 一次 L3 失败应能定位到“哪个过程/配置/状态”；重统计与 40GB 项必须显式 opt-in，不计入“L3 全绿”的默认范围（在门禁输出中单独列）。

### 7.4 多 GPU 测试：最小增量集与快速定位

#### 7.4.1 原则：单卡是基线，多卡只测“卡数相关增量”

本机单卡上 L1/L2/L3 已经把物理/数学/API 覆盖清楚；多卡测试**不再重复验证同一套物理**，只验证两类东西：

1. **GPU-count invariance**：同一配置、同一组 CPU 生成的参数、同一数据，在 N 卡与 1 卡上的结果一致（NLL/梯度/Hessian/强度/fit fraction/效率/ROOT 输出）；
2. **只在 nGpus>1 出现的路径**：事件切分/每卡 offset、跨卡 reduce/peer transfer/scratch、每卡 buffer 放置、主设备与 `reCalcAmp`/顺序 analysis 的设备恢复、`ExecutionPlan`/ledger 的 nGpus 分支、`batchApiMaxEvents` 分块、streaming Gram、多卡 `writeResult` 的 weights/truth 分批，以及**两种不同的“空分片”合同**（见下）。

参考 oracle 优先用**独立子进程 `CUDA_VISIBLE_DEVICES=0` 现算同一份输入**（避免 auto-tune/进程级缓存/参数 RNG 差异；`multigpu_parity.py`/`multigpu_results.py` 已是这种模式），必要时才存 golden。阈值沿用现有：hybrid 下 NLL `1e-8`、grad `2e-7`（`multigpu_parity` 参数），double 可更紧；1 卡与 N 卡的偏差应远小于任何漏项/重复计数错误。

**“空分片”的两种合同（必须分开测，不能笼统称“支持空卡”）**：

| 情形 | 当前实现/合同 | 测试应验证 |
|---|---|---|
| **Resident 初始化阶段某卡 `n_resident == 0`**（如 `N < nGpus`） | **显式拒绝**（`ExecutionPlan` 报 `has 0 resident events (empty GPU shards unsupported)`） | 错误信息清晰、失败发生在部分初始化之前、无部分分配/泄漏；**不要把“支持空卡继续算”当成预期** |
| **Batch/tail 阶段 `active_gpus = min(n_gpus, n_batch) < cap`**（尾批事件少于卡数） | **支持**：只给实际 k 张卡提供事件，复用按 cap 创建的上下文；`BatchIntegrals` 等按 `active_gpus` 切分 | 不访问越界 buffer；offsets、θ 广播、最后一块强度正确；NLL/积分与单卡或整批结果一致。`test_truth_batch_smaller_than_gpu_count` 覆盖此类，`test_event_split` 两类都测 |

**不要做**：
- 把全量 954 个用例在 2 卡上跑当作日常门禁（2×A100 实测 1:37:27，留 nightly/merge/改 nGpus 核心代码时）；
- 为每个模型/配置写多卡版物理断言（单卡已覆盖）；
- 让 `multigpu` 用例在单卡上“skip 后算全绿”（必须显示 `NOT_EVALUATED`/未验证）。

#### 7.4.2 常规多 GPU 门禁组成（≤15–20 min 为观察目标/软预算）

| 项 | 内容 | 目的/覆盖 |
|---|---|---|
| `scripts/cluster/multigpu_parity.py` | 1 卡 vs N 卡 NLL + 全梯度；默认 `static_nodes`/`with_trans`/`ident4`（可按需加 `simple`/`eff2`） | 事件切分、静态因子表、trans 广播、σ 置换、跨卡归约 |
| `scripts/cluster/multigpu_results.py` | 1 卡 vs N 卡的加权 rec/gen 矩阵/误差、`free_phsp_weighted`、`small_truth`、`auto_hessian` | Gram/流式/truth 分批/内部 Hessian/`reCalcAmp`/失败后 NLL |
| `hardware/multigpu/test_event_split.py`（新） | **两类分开**：① resident `N<nGpus`/某卡 0 事件 → 断言显式拒绝/无泄漏；② `N ∈ {gpus, gpus+1, 2*gpus±1}` 奇数/尾块与 tail `active_gpus<cap` → 每卡 event counts/offsets、`getPhspTensor(g)`/`getDataTensor(g)` 拼接、前缀一致、1-vs-N NLL/grad | 事件切分/offset/打包边界；覆盖 resident 空分片拒绝与 tail 减卡两种合同（`multigpu_parity` 默认不含所有边界） |
| `hardware/multigpu/test_batch_api_multigpu.py` | 迁移 `test_p2c_hardening::test_batch_api_chunking_equivalence_and_generate_mc`（cap=max_g(batch_a_events_gpu)、跨块/尾块、generateMC） | 上次 2 卡唯一失败点（`e67e767`）的回归 |
| `hardware/multigpu/test_write_restore.py` | 迁移 `test_write_result_robustness` 的 3 个双卡用例：`test_truth_batch_smaller_than_gpu_count`、`test_recalc_amp_restores_primary_device`、`test_sequential_analyses_restore_primary_device` | tail batch `active_gpus<cap` 的 truth 写、主设备恢复、顺序 analysis |
| `hardware/multigpu/test_derived_multigpu.py`（新/拆） | `getFitFractions`/`getEfficiency`、`writeResult` 的 rec/gen 矩阵/权重 1-vs-N（与 `multigpu_results` 分工：脚本做全场景，pytest 检查接口/ROOT/错误路径；只保留 2–3 例避免重复） | 派生量/写出路径 |
| `hardware/multigpu/test_state_multigpu.py`（新/拆） | 2 个 analysis 在 2 卡交替 NLL/Hessian/write/getIntensity，状态/设备不串；`release` 释放所有卡 | 每卡 workspace/snapshot/设备状态 |
| `hardware/multigpu/test_objective_toymc_multigpu.py`（可选） | Objective NLL/grad/Hessian 1-vs-N；`generateMC` 在 2 卡的权重/事件一致 | Objective/ToyMC 的多卡路径（若支持） |

合计约 **8–12 个 pytest 用例 + 2 个跨进程脚本**；均为 `hardware` + `multigpu` marker，不进 L1–L3 默认。若 `multigpu_results` 已覆盖某派生量，则 pytest 只保留接口/边界/错误路径，避免重复。**≤15–20 min 是软预算**：不同硬件 init/Hessian 差异大，超时不能按硬 kill 后静默；应输出已完成阶段并保留现场（见 §7.4.3）。

#### 7.4.3 运行矩阵与报告

| 环境 | 跑什么 | 报告/判据 |
|---|---|---|
| 本机单卡（未要求多卡） | L1/L2 + 单卡 L3；`hardware/multigpu` 自动 skip；parity/results 自动 skip | `multigpu: NOT_EVALUATED`（不算通过）；仅说明单卡覆盖；退出码可为 0 |
| 双卡常规门禁（专用/集群，`--require-multigpu`） | 先单卡 L1/L2 通过；再 `multigpu_parity` + `multigpu_results` + `pytest tests/hardware/multigpu` | 要求实际可见卡数=期望（默认 2）、`-m multigpu` **skip=0**、收集/执行/skip 清单一致；软预算 ≤15–20 min；否则非零退出 |
| 双卡 nightly / merge / 改 nGpus 核心路径 | 全量 pytest（含所有 `nGpus` 参数化的 plan/ledger/write/state 用例）+ parity/results + golden/fingerprint | 2×A100 参考 1:37:27；失败可回到常规小集合定位 |
| 3+ 卡 | `multigpu_parity/results` 以 N=3 + `hardware/multigpu` + plan/ledger 检查 | 可选专项；验证不是只对 2 卡硬编码 |

- 脚本：新增 `scripts/run_tests_multigpu.sh`（或在 `run_tests_gpu.sh` 增加 `--multigpu`）；单卡/双卡行为由下面退出语义决定；失败/超时保留完整日志与每卡上下文；`job_validate_all.sh` 仍可跑全量 2 卡作为 nightly/发布。
- 单卡 GPU 门禁（`run_tests_gpu.sh`）继续跑 L1/L2 单卡，不因多卡门禁而变慢；多卡门禁是独立 profile。

**退出语义（本地 vs 集群不能混淆）**：

| 场景 | 结果与退出码 | 报告要求 |
|---|---|---|
| 本机主动跑多卡 profile，但只有 1 张卡（未设 require） | `NOT_EVALUATED`，**可退出 0** | 报告不得写“多卡通过”；只写“单卡已验，多卡未验证” |
| CI 明确派发到双卡节点（`CTPWA_REQUIRE_MULTIGPU=1` / `--require-multigpu`），却只检测到 1 张卡 | **门禁失败，非零退出** | 说明期望卡数 vs 实际可见卡数、`nvidia-smi`/`CUDA_VISIBLE_DEVICES` |
| 双卡 profile 中任何 `multigpu` 用例出现 skip | **门禁失败，非零退出** | 列出 skip 用例与原因；要求 skip=0、收集/执行清单一致 |
| 普通单卡 L1/L2 全量中的 `multigpu` 用例 skip | **不算单卡套件失败** | 总报告必须列出“未验证/多卡未评估”清单，不能宣称多卡覆盖 |
| 多卡 profile 超时（超过软预算/阶段超时） | **`TIMEOUT`，不算通过，也不当普通 skip** | 输出已完成阶段、当前 config/stage、每卡事件/offsets/plan、完整日志；保留现场供复现 |

**Provenance（本机→集群必须对齐，防测错版本/旧 `.so`）**：

| 项 | 记录/校验 |
|---|---|
| 源码 | `git rev-parse HEAD` + `git status --porcelain`（dirty 标记）；集群 `git_revision` 须匹配本机 commit（dirty 需显式说明） |
| 构建/后端 | `ctpwa.build_info()`：`backend`、`precision`、`complex_bytes`、`has_cuda`、`git_revision`、`build_time`；集群须为 cuda、精度符合预期，`.so` mtime 晚于构建开始 |
| CUDA 架构 | `TORCH_CUDA_ARCH_LIST` 与 `torch.cuda.get_device_capability()`/设备名；sm_80 构建不能拿去跑 sm_120 |
| 测试配置 | `tests/` 树/configs/data 的 hash（如 `git rev-parse HEAD` + configs 文件 sha256；dirty 时列出改动）；集群与本机一致 |
| 运行环境 | `OMP_NUM_THREADS`/`torch.get_num_threads()`、设备名/显存、测试日志路径；写入运行摘要 |

**推荐本地 → 集群执行流程**：

```text
本机（单卡）：
  1. CPU 全量/相关 functional 测试
  2. 单卡 CUDA L1/L2（必要时单卡 L3）
  3. 快速 CPU AllocLedger + fault injection
  4. 记录 commit/build_info/测试配置 hash/日志；多卡报告 NOT_EVALUATED
集群双卡（--require-multigpu）：
  1. 校验同一 commit（build_info.git_revision 匹配）、按目标架构重建 _cuda.so
  2. 跑单卡 smoke，排除部署/构建/环境差异
  3. multigpu_parity → multigpu_results
  4. pytest tests/hardware/multigpu（要求 skip=0、收集=执行、实际卡数=期望）
  5. 保存每卡布局、差异、stage、完整日志；provenance 写入运行摘要
nightly：
  全量 2 卡 pytest + 大样本/性能/原生 float/多卡专项
```

#### 7.4.4 多卡 bug 如何快速定位

**先保证“好定位”的设计**：

- 多卡用例/脚本统一记录：backend/build_info、设备名与索引、`nGpus`、`nVec/nTheta`、每卡 `nPhsp/nData/nBkg` 与 `events/amp offsets`、`_fit_plan()` 的 `perGpu` 摘要、参数来源/seed、当前阶段/量名；失败写 `build/pytest-artifacts/`。
- `multigpu_parity.py` 已打印每配置 NLL rel、grad max|Δ|/rel 与 worst index；`multigpu_results.py` 打印每场景 diff。可扩展 `--json`/`--verbose` 与 `--configs`/`--scenarios` 子集；`tests/support/multigpu.py` 提供 `single_gpu_reference()`（子进程）、`per_gpu_layout(ana)`、`assert_1vsN` 公共 helper。
- 建议新增轻量 `scripts/cluster/multigpu_triage.py`：按“最小配置 1-vs-2 → parity → results → pytest 小集合”顺序自动跑并在第一个失败阶段停下，打印阶段、配置、delta 与每卡布局；支持 `--configs`/`--scenarios`/`--case`。

**定位阶梯（从快到慢）**：

1. **先排除单卡问题**：单卡 GPU/CPU 门禁是否全绿？单卡也错则不属于多卡定位，按 L1/L2 处理。
2. **最小配置 1 卡 vs 2 卡**：`python3 scripts/cluster/multigpu_parity.py --configs simple eff2`（NLL → 全梯度）。先看 NLL 标量：若 NLL 已差，问题在事件切分/权重/规约；NLL 对而梯度差，问题在梯度分块/归约/参数布局。
3. **分段推进**：parity 通过后跑 `multigpu_results.py --scenarios eff2_weighted auto_hessian small_truth free_phsp_weighted`（或逐个），再跑 `pytest tests/hardware/multigpu -k <case>`。NLL/grad 对但 Hessian/FF/写出错 → 直接锁定对应派生路径。
4. **边界扫描（两种空分片分开看）**：`N=1/gpus-1/gpus/gpus+1/2*gpus±1`、奇数事件；**resident 某卡 0 事件应显式报错且无泄漏**（若静默继续/越界，先查 `ExecutionPlan` 的 empty GPU shard 检查）；**tail `active_gpus<cap` 应算对**（查 `BatchIntegrals` 的 active_gpus/offsets/θ 广播/最后一块）；同时检查 `getNDevices()`、每卡事件数/`events_offsets`、`getPhspTensor(g)`/`getDataTensor(g)` 拼接、`batchApiMaxEvents` 与 `eventLayout`。
5. **按特征 bisect**：只换一个特征（`trans`/`identical`/`static_nodes`/自由 θ/Streaming/`phsp_weights`/float 档/写出/Objective/ToyMC），看失败是否跟随特征；对应用例和代码域见下表。
6. **下探每卡部分量**：检查每卡事件切分和每卡 A/Gram/导数 buffer 的布局与归约；利用 `_fit_plan()`/`_memory_ledger()`、`getPhspTensor(g)`、C++ host 的 `multi_gpu_add_peer`/reduce 测试与 debug launch record；必要时用 `CUDA_LAUNCH_BLOCKING=1` 定位异步错误、`compute-sanitizer` 查越界、`ncu/nsys` 核验真实 launch。
7. **最小复现并固化**：`pytest tests/hardware/multigpu/... -k <case> --tb=long -s`；脚本用 `--configs <one>`/`--scenarios <one>`；把失败配置/边界/特征补成回归用例（如 `e67e767` 的 batch cap）。

**症状 → 首查 → 可能位置**：

| 现象 | 首查 | 可能位置 |
|---|---|---|
| NLL 标量就不一致 | 每卡事件/权重切分、`events_offsets`、空分片；`multigpu_parity --configs simple` | 事件切分、`ComputeNLL` 跨卡归约、data/phsp/bkg 权重 |
| NLL 对、全梯度不一致 | 梯度最大绝对差（max abs Δ）的 index；是否只 v/θ 或特定 SL | `d_static/d_prop6/d_dF` 每卡行、梯度 reduce/peer、参数布局 |
| NLL/grad 对、Hessian 不一致 | `multigpu_results --scenarios auto_hessian`；θθ/vθ 块 | `FullHessian`/`CouplingHessian` 每卡归约/scratch/主卡布局 |
| 强度/`getIntensity` 不一致 | 小 N 边界、batch cap、每卡拼接 | batch API 打包、主卡放置、`batchApiMaxEvents` |
| fit fraction/效率/误差矩阵不一致 | `multigpu_results` 的 weighted/error 场景、μ/truth 分批 | `BatchIntegrals`/`PhspGram`/`MatrixErrors`/输出 workspace |
| `writeResult`/ROOT/权重不一致或崩溃 | 空 truth、`truth_batch<nGpus`、streaming chunk、saved_weight | `AnalysisWrite`/`OutputWorkspace`/每卡 snapshot/truth 切分 |
| `reCalcAmp`/顺序 analysis/设备报错 | `test_recalc_amp_restores_primary_device`、`test_sequential_analyses_restore_primary_device` | 主设备恢复、`RuntimeContext`/device guard、多卡 workspace 归属 |
| resident 初始化某卡 0 事件（`N<nGpus`/空分布） | 期望显式错误与无泄漏；看错误文案/是否部分初始化；`ExecutionPlan` | resident 空分片检查、plan/分配顺序、release/异常路径（不要按“支持空卡继续算”修） |
| tail batch `active_gpus<cap` 结果错/越界 | `test_truth_batch_smaller_than_gpu_count`、`test_event_split`；offsets/θ 广播/最后一块 | `BatchIntegrals` active_gpus、Gram/batch 尾块、空卡循环跳过逻辑 |
| 只在 streaming/weights 失败 | `free_phsp_weighted`、`phsp_weights` 场景 | `PhspGram`/streaming chunk/权重切分 |
| 只在 hybrid/float 档失败 | precision 对比、upcast 路径 | hybrid 上转/每卡归约精度 |
| 只在 trans/identical/static 失败 | 对应 config 1-vs-N | trans 广播/σ 置换/静态因子表每卡副本 |
| OOM 或账本/计划对不上 | `_fit_plan`/`perGpu` regions vs `nvidia-smi`/AllocLedger | 每卡 scratch/peer/输出预算低估、重复驻留 |
| 2 卡过、3 卡失败 | 每卡循环/placement 是否写死 2 | per-GPU loops、plan/ledger、primary/peer 逻辑 |
| 非法访问/崩溃 | `compute-sanitizer`、`CUDA_LAUNCH_BLOCKING=1`、launch record | peer/scratch 越界、kernel launch 形状、空分片索引 |

**已有实例**：
- `e67e767`：单卡全过、2 卡 `test_batch_api_chunking_equivalence_and_generate_mc` 失败；parity/results 均通过 → 首查即指向 batch API：`nGpus=2` 时 eff2 每卡 5000，`batchApiMaxEvents=5000`（不是单卡 10000）；测试假设修正并回归。
- 双卡才跑的 3 个用例分别对应：**tail batch active_gpus<cap** 的 truth 写（`test_truth_batch_smaller_than_gpu_count`）、`reCalcAmp` 主设备恢复、顺序 analysis 设备恢复；它们已在 2×A100 全量中实际通过，应作为 `hardware/multigpu` 常驻回归。

---

## 8. 文件盘点与迁移映射（73 个旧文件）

统计口径：用例数来自 `--collect-only`（CPU build，合计 954）；CPU 实测来自 `JOBS=5 run_tests_parallel.sh` 逐文件表（GPU-only 文件为 skip 时间；`test_static_model_baseline` 并行 2 失败、单独 86 passed/1 skip；`test_numerical` 含 1 strict xfail）。`L1/L2/L3/contracts` 按**主导归属**分组；同一旧文件可能拆到多层，拆分见“目标与处置”。

### L1 主导/含 L1 入口（17 个来源文件）

| 旧文件 | 用例 | CPU实测 | 目标与处置 |
|---|---:|---:|---|
| `test_all_configs.py` | 1 | 2s | **L1/L3** → `debug/test_deep_4pi0_smoke.py` + `scenarios/`；改名；构造 smoke 留 L1；deep_4pi0 4/5 体流程归 L3 |
| `test_chains_exact.py` | 2 | 2s | **L1 + L3** → `debug/test_chains_exact.py` + `scenarios/test_chains_exact.py`；host 2 例（A/C）作 L1；L3 新增 analysis 级三类：等价选择/子集 vs 独立最小配置/真子集差异（现缺） |
| `test_cpu_api.py` | 10 | 4s | **L1 + L2/contracts** → `debug/test_build_and_api.py` + `functional/test_public_api_contract.py`；import/backend/build_info/facade smoke → L1；API surface 断言 → L2/contracts |
| `test_cpu_backend.py` | 23 | 24s | **L1 + L2** → `debug/test_cpu_smoke.py` + `functional/test_cpu_determinism.py`；构造/NLL/golden 快速子集 → L1；OMP/bitwise 复现 → L2 |
| `test_deep_chains.py` | 3 | 2s | **L1 + L3** → `debug/test_deep_chains.py` + `scenarios/test_process_4body.py`；host 链展开 L1（改数据断言去 stdout）；5 体链分析归 L3 |
| `test_fd_utils.py` | 8 | 3s | **L1** → `debug/test_fd_utils.py`；FD 工具自测，极快；可移 support 自测 |
| `test_fit_mode.py` | 8 | 22s | **L1 + contracts** → `debug/test_fit_mode.py` + `contracts/test_docs_contract.py`；行为合同 L1；README/docstring 检查 → contracts/lint |
| `test_hessian_diagnostics.py` | 9 | 2s | **L1** → `debug/test_hessian_diagnostics.py`；纯 Python 诊断，秒级；建议解耦 import ctpwa 后端探测 |
| `test_ownership.py` | 3 | 12s | **L1** → `debug/test_lifecycle_ownership.py`；生命周期/释放/析构崩溃入口；与 write_robustness release 幂等去重 |
| `test_phase4_objective.py` | 17 | 14s | **L1 + L2 + L3 + contracts** → `debug/test_objective_synthetic.py` + `functional/test_objective_api.py` + `scenarios/test_objective_process.py`；合成项/公开入口 L1/L2；基线/nuisance/FD/ROOT L3；分层静态 → contracts；数据相关 Objective 约束为 Track B 候补 |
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
| `test_write_result_robustness.py` | 8 | 15s | **L2 + hardware/multigpu** → `functional/test_write_robustness.py` + `hardware/multigpu/test_write_restore.py`；CPU 错误恢复/故障注入留 PR；3 个双卡用例进 §7.4 常规多卡门禁（tail `active_gpus<cap` truth 写 + 两个设备恢复）；YAML replace 加断言 |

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
| `test_m2_write_interf.py` | 14 | 51s | **L2（快速故障注入）+ L3 + contracts** → `functional/test_write_robustness.py` + `scenarios/test_write_state.py` + `contracts/`；3 静态 → contracts；快速坏 Hessian/异常恢复进 PR；writeInterf/流式/重状态 L3；去重 |
| `test_matrix_validation.py` | 5 | 32s | **L3** → `scenarios/test_fit_fraction.py`；不变量/规范/独立路径/60-toy L3；toy 标 statistical/slow；删重复 |
| `test_memory_monitor.py` | 1 | 1s | **L3 hardware/opt-in** → `hardware/test_memory_monitor.py`（或 `scripts/bench_write_memory.py`）；40GB/分钟级，不进默认层；标 hardware/perf；阈值环境化 |
| `test_native_float.py` | 2 | 2s | **L3/special** → `scenarios/test_native_float.py` + float-build job；native float 专用构建；不混入默认层；防假绿 |
| `test_nested_resonances.py` | 2 | 11s | **L3** → `scenarios/test_models_extended.py`；5 体嵌套 FD/Hessian L3；缓存 GENBOD 数据；slow |
| `test_p2c_allocation_audit.py` | 6 | 16s | **L2（快速）+ L3/audit（重）** → `functional/test_allocation_ledger.py` + `audit/test_allocation_audit.py`；分配次数/live bytes/异常释放留 PR；大 aux/尾批/多上下文/重审计 nightly/opt-in；上界按 build 标定 |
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
| `test_p2c_hardening.py` | 17 | 39s | **contracts + L3 + hardware/multigpu** → `contracts/` + `scenarios/test_plan_ledger.py` + `hardware/multigpu/test_batch_api_multigpu.py`；5 静态 → contracts；12 行为 L3；batch API 分块用例（2 卡 cap=5000 回归）进 §7.4；与 execution_plan 去重 |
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

### 9.1 `conftest.py`、fixtures 与环境管理

- `conftest.py` 瘦身：只保留 session 级 chdir（过渡期）、路径常量、设备/构建 fixture、marker 自动附加；业务 helper 全部移 `tests/support/`。
- **明确区分共享只读与全新对象**（解决 session 级缓存掩盖状态污染的问题）：

  | fixture | scope | 用途 |
  |---|---|---|
  | `shared_analysis` | session/module | 不修改状态的纯查询、重复 NLL/数值求值；不用于交错 state/write/release |
  | `fresh_analysis` | function | 交错 NLL/Hessian、writeResult/writeInterfResult、generateMC、环境变量/故障注入、release/构造失败、多实例隔离 |
  | `dev` | session | 后端自适应设备（CPU build→cpu，CUDA build→cuda:0） |
  | `cuda_device` | session | 真 GPU 必需；无卡 skip；标 `cuda_required` |
  | `cpu_build` / `native_float` / `real_data` / `multigpu` | session | 显式 skip 条件；所有 skip 计入报告 |

- 工厂创建的所有对象（包括 `reuse=False`）都要在 teardown 中 `release()`；`make_params` 改为**先在 CPU 生成再 `.to(device)`**，所有 parity 测试统一走该入口，避免把“CPU/CUDA RNG 不同”误判为“后端数值不同”。
- **环境变量只做快照/恢复，不做 blanket 清空**：session 开始记录初始 `CTPWA_*`；每个测试只快照并恢复自己声明使用的变量（如 `CTPWA_WR_BATCH`、`CTPWA_TRUTH_BATCH`、`CTPWA_AD`），不破坏 `CTPWA_DEVICE`、精度、用户 debug/perf 选项；环境相关测试用 `fresh_analysis`、不共享 session 对象。
- **`chdir tests/` 的退出方案**：迁移期可保留；同时把 `configs` 改写/临时配置改为注入绝对数据路径（`support/configs.py`），所有测试通过 `support/paths.py` 定位 `tests/`/仓库根/数据/输出；**P4 结束时取消全局 chdir**，新测试不得依赖 cwd 或 `Path(__file__).parent*`。
- **`gc.collect()` 不是一律禁止**：资源释放断言优先用 release counter/AllocLedger/weakref finalizer；不把“某次 GC 恰好运行”当唯一正确性依据；对解释器/GC 时序敏感的 lifetime 用例放独立子进程或明确标注、允许 `gc.collect()`。
- **失败现场/产物**：`run_tests_parallel.sh` 通过文件可删日志，失败/超时/崩溃保留完整 `stdout-stderr.log`（`--tb=short -ra`，不用 `--tb=no`）与命令/退出码/耗时/backend/build_info 到 `build/pytest-artifacts/<file-or-node>/`；`run_tests_gpu.sh` 失败保留完整输出，不只 `tail -20`。L1 失败时 `support/artifacts.py` 写 backend/device/config/seed/shape/params/最大误差与索引。

| support 模块 | 内容 |
|---|---|
| `paths.py` | `REPO_ROOT`、`TESTS_DIR`、`CONFIGS_DIR`、`DATA_DIR`、`GOLDEN_DIR`、`BASELINES_DIR`、`ARTIFACTS_DIR` |
| `configs.py` | 临时 YAML 构造/改写（注入绝对数据路径、环境覆盖）、最小配置工厂；改写后解析校验，禁止静默 `.replace` |
| `params.py` | `make_params_cpu`/耦合并/θ 名义值/seed；统一 CPU 生成再转设备 |
| `root_io.py` | `interference_*`/`integrals`/`hfit`/`hdata`、权重-直方图合同；conftest 现有 helper 迁入 |
| `fd.py` | 由 `tests/fd_utils.py` 迁移，统一 FD 步长/容差/分类器 |
| `ledger.py` | `_fit_plan`/`_memory_ledger`/`_alloc_ledger` 读取/对账；`internal` 标记与版本断言集中一处 |
| `static_audit.py` | `_strip_comments`/`_includes`/`_transitive_reaches` 等，供 `contracts/` 与 `test_pure_host_model` 共用 |
| `perf.py` | warmup/median/GPU Event/sync、负载检测、阈值读取、三态状态与 JSON 记录 |
| `artifacts.py` | 失败上下文、diff、命令/日志归档到 `build/pytest-artifacts/` |


### 9.2 运行入口与门禁 profiles

> 后端选择统一用**排除法**（见 §3.2）：后端通用测试不标 `cuda_required`/`cpu_only`；`-m gpu` 不再使用。GPU 门禁必须比较“后端相关收集清单 / 实际执行清单 / skip 清单及原因”，不能只看 passed 数字。

| Profile | 命令（迁移后） | 目标 | 频率 |
|---|---|---|---|
| Contracts | `pytest tests/contracts -q` | <10 s | 每次提交/CI |
| **debug-core** | `CTPWA_DEVICE=cpu pytest tests/debug -m "debug_core and not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data" -q --tb=short` | **≤60 s** | 每次编辑 |
| **debug-extended** | `CTPWA_DEVICE=cpu pytest tests/debug -m "not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data" -q --tb=short` | **≤2 min** | 提交/调试 |
| L1 GPU 调试 | `CTPWA_DEVICE=cuda pytest tests/debug -m "not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data" -q` | ≤5 min | 改 GPU 路径时 |
| **functional CPU** | `CTPWA_DEVICE=cpu pytest tests/functional -m "not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data and not slow" -q` | **≤8–10 min** | 每 PR |
| **functional CUDA**（含 perf） | `CTPWA_DEVICE=cuda pytest tests/functional -m "not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data and not slow" -q`（按文件/进程隔离） | **≤15–20 min** | GPU 门禁/PR |
| **scenarios CPU** | `pytest tests/scenarios -m "not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data and not slow" -q` | **≤20–25 min** | 合并前/nightly |
| **scenarios CUDA** | `CTPWA_DEVICE=cuda pytest tests/scenarios -m "not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data and not slow" -q`（分批/进程隔离） | 30–45 min | nightly/发布前 |
| **多卡常规** | `scripts/run_tests_multigpu.sh`（新增）：`multigpu_parity.py` + `multigpu_results.py` + `pytest tests/hardware/multigpu -m "multigpu and not slow" -q`；不加 require 的单卡报告 `NOT_EVALUATED`；CI 用 `--require-multigpu` | **软预算 ≤15–20 min**（2 卡）；超时记 `TIMEOUT` 保留阶段现场 | 双卡 runner/nightly/改多卡路径/发布 |
| 多卡全量（nightly） | `pytest` 全量（含 nGpus 参数化用例）+ parity/results + golden/fp | 2×A100 参考 1:37:27 | nightly/merge |
| Hardware/performance | `pytest tests/hardware -m "large_mem or hardware or audit" -q`；`run_tests_float.sh`；真实数据 job；ncu/nsys | 按硬件 | 集群/nightly/发布 |
| Full/release | `scripts/run_tests.sh`、`scripts/run_tests_gpu.sh`、golden `--check`、A/B、fingerprint | 全量 | 发布/维护者 |

- **脚本迁移**：
  - `run_tests_gpu.sh`：13 个手工 `BATCHES` 改为 marker/目录查询 + 必要分批（按域/文件进程隔离）；保留 13 批后的 `multigpu_parity/results` 调用；**失败批次保留完整日志**；输出 passed/skipped/`NOT_EVALUATED` 与 skip 原因；与后端相关收集清单对比防漏项；`test_forward_ad` 自动纳入。
  - `run_tests_parallel.sh`：先修 `test_static_model_baseline` 并行失败与日志保留（`--tb=short -ra`、失败不删日志、写 `build/pytest-artifacts/`）；长期可与 xdist 结合，但 GPU/账本/全局 env 用例必须隔离。
  - `run_tests.sh`：保留发布全量入口；可加 `--profile debug-core|debug-extended|functional|scenarios|contracts|full`，默认行为在迁移完成前保持全量。
  - `run_tests_float.sh`：不变（重编 float `.so` 后跑 special 用例），改 marker 选择。
  - `job_validate_all.sh`：全量 pytest 仍保留；资源已修（16 CPU/50GB、`MAX_JOBS=8`）；marker 后显式输出 skip/NOT_EVALUATED 清单与后端收集对比；`debug_tests.sh` 推荐 `tests/debug`/`-m debug_core` 用法。
  - `run_tests_multigpu.sh`（新增）：不加 `--require-multigpu` 时单卡打印 `NOT_EVALUATED` 并可退出 0（不得报告多卡通过）；CI 用 `CTPWA_REQUIRE_MULTIGPU=1`/`--require-multigpu`，实际卡数<期望（默认 2）或 `multigpu` 有 skip 时非零失败；先校验 provenance（commit/build_info/arch/config hash）再跑 parity/results 与 `tests/hardware/multigpu`；≤15–20 min 为软预算，超时输出阶段现场并记 `TIMEOUT`（不算通过/skip）；失败保留每卡上下文/日志。`run_tests_gpu.sh` 保持单卡 L1/L2 门禁，不自动变慢（可由 CI 在双卡节点额外调用）。
- **Skip / NOT_EVALUATED 预算**：每次 GPU 门禁记录 skipped 数/原因与 `NOT_EVALUATED` 数；`-m cuda_required` 收集数与预期清单对比；`test_toymc_state` 等“仅 CPU”用例补 GPU 版或明确列为已知缺口；多卡/40GB/native float/real data/CUDA alloc ledger 在对应门禁必须实际运行并归档证据；双卡常规门禁要求 `-m multigpu` 的 skip 数为 0 且收集/执行/跳过清单一致。
- **golden 边界**：捕获工具（`capture_static_model_baseline.py`）仍不放进 pytest；**golden 验证仍是 pytest 的正常部分**——快速 schema/DecayInfo golden 进 L2，analysis/VSPACE/slow golden 进 L3/nightly，完整 A/B/fingerprint/benchmark 留工具/发布门禁。


### 9.3 迁移计划：Track A（只迁移）与 Track B（补新覆盖）分两条轨道

迁移与新测试混在一起会让“搬迁错误”和“新场景失败”难以区分。建议拆成两条独立轨道，先做 3–5 个文件的迁移试点，验证 support/paths/marker/runner 后再铺开。

**Track A：迁移现有测试（不新增物理断言，证明迁移前后等价）**

| 步骤 | 内容 | 验收 |
|---|---|---|
| **A0 基础设施（P0）** | `pyproject` marker/`--strict-markers`；`tests/support/` 的 paths/configs/params/root_io/fd/ledger/static_audit/artifacts；`shared_analysis`/`fresh_analysis` 与 `cuda_device`/`cpu_build` 等 fixture；env 快照恢复；`run_tests_parallel.sh` 保留失败日志与 `--tb=short`；`run_tests_gpu.sh` 完整日志；建立 invariant 覆盖清单（见下）与 73 文件映射；**先选 3–5 个文件试点迁移**；定位/修复 `test_static_model_baseline` 并行失败 | 旧门禁仍全绿；试点文件在新 marker/runner 下语义等价；失败日志可复现；invariant 清单 100% 映射 |
| **A1 L1 迁移（P1）** | 把现有最快、单一故障模式的用例迁移/拆分为 `debug-core`/`debug-extended`；移除旧 L0/L1/L2 文案；更新 triage/README/脚本 | debug-core ≤60 s、debug-extended ≤2 min；核心子系统都有入口；无仓库污染；旧全量仍绿 |
| **A2 L2/L3 迁移（P2）** | 按 §8 拆合并 L2/L3 文件；静态扫描迁 `contracts/`；helper 去重（workspace/state/root/ledger）；L2 接 `--strict-markers` 与 marker 驱动 GPU gate；快速 CPU alloc/故障注入进 PR | L2 CPU ≤10 min、CUDA 通用 ≤20 min；contracts <10 s；GPU 收集/执行/skip 清单一致；无漏项 |
| **A3 收尾（P3）** | 退役/归档旧里程碑文件；更新 `ARCHITECTURE_REFACTOR_PLAN` §7、README、历史 notes 旧层名注；CI 脚本切换；旧门禁为薄包装或退役 | 旧→新 invariant 全量核对；CPU/GPU 全量、2×A100、golden/fp/A-B 通过；无覆盖净损失 |

**Track B：补真实覆盖缺口（独立新增，可与 Track A 并行；失败不归咎于迁移）**

| 步骤 | 内容 | 验收 |
|---|---|---|
| **B0 L1/性能/多卡入口** | L1 三个最小 smoke（`test_numerics_smoke`、`test_fit_fraction_smoke`、`test_write_smoke`）；`functional/test_perf_smoke.py` 框架：launch/plan 结构、kernel 资源、分配/边界/缩放、宽松墙钟 canary；快速 CPU AllocLedger/故障注入；**`tests/hardware/multigpu/` 最小增量集 + `scripts/run_tests_multigpu.sh` + 可选 `multigpu_triage.py`**（见 §7.4）；resident 空分片拒绝/tail active_gpus 两类测试；provenance 摘要 | L1 仍 ≤2 min；perf 三态输出正确；在 2×A100/5060 验证不 flaky；`test_forward_ad` 进 GPU gate；双卡常规门禁软预算 ≤15–20 min、`multigpu` skip=0、本地/集群退出语义正确、超时保留现场 |
| **B1 物理/状态缺口（P0/P1）** | 4 体端到端（`hess_mult`/`trans_multi*`/`static_nodes`）；`chains_exact` 三类（等价选择/子集 vs 最小配置/真子集差异）；`trans × fit fraction`；非均匀效率（新增带独立 `phsp_truth` 配置）；数据相关 Objective 约束测试；多卡派生量/边界/状态回归（`test_event_split`/`test_derived_multigpu`/`test_state_multigpu`） | 每个新用例有明确配置/断言/运行时间；4 体与 chains_exact 不再空白；失败可 `-k` 定位；多卡 bug 能按 §7.4 阶梯快速定位 |
| **B2 扩展项（P1/P2）** | 4 体 fit fraction（新配置）；5 体深链；`with_deep_trans` 非有限 NLL 修复或明确“仅结构覆盖”；4 体 identical 评估；硬件/profiler/ncu/native float/multigpu | 对应门禁实际运行并归档证据；不引入静默 skip |

**Invariant 覆盖清单（迁移验收不只看用例数）**：建立机器可读映射（临时 `tests/_migration_map.yaml` 或 JSON），每个不变式记录：

```text
invariant ID
  ├─ 原文件::原测试
  ├─ 新文件::新测试（可多个）
  ├─ 覆盖的后端（CPU / CUDA / 多卡）
  └─ 覆盖的配置/参数化
```

验收标准：73 个旧文件全部有归属；原有关键不变式（数值/状态/写出/账本/API 合同/golden）在新体系中都有对应断言；total 用例数变化只作为参考，不作为唯一判据；迁移期不允许因“重写”删除尚未被替代的覆盖。

**工作量与并行建议**：A0 0.5–1 天 → A1 1 天 → A2 1–2 天 → A3 0.5–1 天；B0 0.5–1 天 → B1 1–2 天 → B2 1–2 天。Track A 与 Track B 可并行（B 在 A0 后即可开始），总约 1 周；先试点 3–5 个文件再铺开。

**风险与缓解**：

| 风险 | 缓解 |
|---|---|
| 迁移错误与新测试失败混淆 | Track A 不新增断言；Track B 独立提交/分支；先试点 3–5 文件 |
| 搬目录踩 `Path(__file__)`/cwd 假设 | A0 先落 support/paths/configs，改绝对路径；P4 取消全局 chdir |
| GPU 门禁漏掉后端通用测试 | 用排除法选测试；比较后端相关收集/执行/skip 清单；补齐 `forward_ad` |
| 速度阈值/负载噪声导致 flaky | 确定性判据优先；墙钟只作 PR canary；负载不满足记 `NOT_EVALUATED` 不算 PASS；真正回归放独占 runner |
| 显存审计口径错误 | CTPWA 原生分配（AllocLedger/backend query）与 Torch allocator 分开；CUDA alloc ledger 仍列 PENDING 专项 |
| chains_exact 语义写错 | A/B/C 三类分开；真子集不断言 NLL 相等；B 类先对齐参考/映射/归一化 |
| fixtures/环境互相污染 | shared/fresh 分离；env 快照/恢复已声明变量；teardown release；账本/GC 用例隔离 |
| 迁移丢覆盖 | invariant 覆盖清单；旧→新逐项核对；删除旧文件前评审 |
| skip 假绿/多卡/特殊构建未测 | skip/NOT_EVALUATED 清单与预算；GPU 收集对比；2×A100/40GB/float/real-data 独立证据；多卡常规小集合 + 全量 nightly 分层 |
| 多卡 bug 定位慢 | 单卡为 oracle 的分阶段 triage（§7.4）；每卡布局/Stage 日志；边界/特征 bisect；triage 脚本；失败最小复现固化回归 |
| 与现有多卡/发布门禁冲突 | 旧脚本保留为薄包装；新旧门禁并行验证后再切换 |


### 9.4 新测试编写规范（checklist）

- [ ] 放在正确目录（`debug/`、`functional/`、`scenarios/`）；自动层 marker 生效；按需加 `debug_core`/`cuda_required`/`cpu_only`/`multigpu`/`slow`/`internal`/`perf` 等 marker；后端通用测试不要标 `cuda_required`。
- [ ] 使用 `tests/support/` 的路径/参数/ROOT/FD/ledger helper；状态/写出/环境/故障注入用 `fresh_analysis`，纯查询重复求值用 `shared_analysis`；不复制私有 helper；不写 `Path(__file__)` 相对路径。
- [ ] 默认公共 API；用 `_internal`/私有诊断时标 `internal` 并写清原因；禁止无标记地依赖内部字段。
- [ ] 输出/临时文件用 `tmp_path`/`ARTIFACTS_DIR`；不改仓库 configs/outputs；不依赖 import 副作用。
- [ ] 确定性：固定 seed；`make_params` 先在 CPU 生成再 `.to(device)`；不依赖时序/负载；并发/并行安全；环境变量只快照/恢复声明使用的变量（不要 blanket 清空 `CTPWA_*`）；lifetime 用例可用 release counter/weakref/子进程，`gc.collect()` 仅作辅助。
- [ ] 失败信息含预期/实际/位置/阈值/配置/后端；L1 尽量单一故障模式。
- [ ] 速度测试：只测稳定态、warmup + median、GPU sync、排除 init、宽松阈值、记录 JSON 与三态状态；不把精确 benchmark 阈值写进日常测试。
- [ ] xfail 仅用于已知且有跟踪项的问题，`strict=True`，修复时移除；新 skip 必须在门禁输出可见。
- [ ] 源码/AST/文档检查放 `contracts/`，不要混进行为测试；断言语义（正则/结构）而非空白/文案细节。

---

## 10. 待确认决策（建议默认值；v2 已按评审调整 D2/D3/D5，v3 补 D9 多卡门禁）

| # | 决策 | 建议默认 | 影响 |
|---|---|---|---|
| D1 | 分层载体与 marker 语义 | **目录定层 + 自动层 marker + 正交 marker**；后端通用为默认，`cpu_only`/`cuda_required` 显式标；不用 `-m gpu` 正选 | 改动量较大但 L1/L2/L3 入口最清晰；避免 GPU 门禁漏测 |
| D2 | 入口/默认范围 | `pytest` 全量；L1 分 **debug-core ≤60 s / debug-extended ≤2 min**，CPU 默认；GPU 跑所有非 `cpu_only` 用例并对比收集/执行/skip 清单 | 调试快且 GPU 覆盖完整；避免“只挑显式 gpu 用例” |
| D3 | 性能门禁 | 判据顺序：结构→kernel 资源→分配/边界/缩放→宽松墙钟 canary；显存用 CTPWA AllocLedger/backend query 与 Torch 分开；PR 墙钟只作 canary；环境不满足记 **NOT_EVALUATED**（不算 PASS）；真正回归放同硬件独占 runner；`CTPWA_PERF_STRICT=1` 严格模式 | 不 flaky、不误报、也不假绿；能抓 block/grid/漏尾块级退化 |
| D4 | 三层之外的资产 | contracts/静态审计、C++ host、golden **捕获**、fingerprint/A-B、完整 benchmark、40GB/多卡/CUDA alloc-ledger/ncu 留外围门禁；**golden 验证仍在 pytest**；快速 CPU alloc/故障注入进 PR | 避免行为测试被静态/重型用例淹没，同时保留关键验证 |
| D5 | Track B 覆盖优先级 | **P0**：4 体端到端、chains_exact A/B/C、trans×FF、非均匀效率（新配置）、数据相关 Objective 约束；**P1**：4 体 FF（需 `phsp_truth` 配置）、deep trans 处理、4 体 identical 评估；**P2**：5 体全流程、真实数据分析 | 直接对应 3/4 体、trans、identical、chains_exact、fit fraction 缺口 |
| D6 | 旧 L0/L1/L2 与旧文件 | retire 旧层名；旧文件按 §8 改名/拆分/合并；历史文档保留原文+注；`conftest` 旧 L0/L1/L2 数据层级注释一起清理 | 消除新旧 L1/L2 混淆 |
| D7 | 迁移方式 | **Track A（只迁移，不新增物理断言，先 3–5 文件试点）** 与 **Track B（补新覆盖）** 分离；invariant 覆盖清单验收，不只看用例数 | 搬迁错误与新场景失败可区分；风险可控 |
| D8 | 环境/GC/接口约束 | env 只快照/恢复声明变量；`chdir tests/` 在 P4 取消；`gc.collect()` 不 blanket 禁止但只作辅助；shared/fresh analysis 分离并 teardown release；`make_params` 先在 CPU 生成 | 解决状态污染、路径依赖和跨后端 RNG 误判 |
| D9 | 多 GPU 门禁范围与退出语义 | 单卡为 oracle，只测卡数增量；常规双卡门禁 = `multigpu_parity` + `multigpu_results` + `tests/hardware/multigpu`（约 8–12 用例，**≤15–20 min 软预算**）；全量 2 卡 pytest 留 nightly/merge；本地无 require 时单卡 `NOT_EVALUATED` 可退出 0，CI `--require-multigpu` 卡数不足/`multigpu` skip>0 非零失败；超时记 `TIMEOUT` 并保留阶段现场 | 本机开发快、多卡覆盖足够、集群不假绿；bug 用 §7.4 阶梯定位 |
| D10 | 空分片合同与 provenance | Resident 初始化某卡 `n_resident==0` 显式拒绝（清晰错误/无泄漏）；tail batch `active_gpus<cap` 支持并单独测试；本机/集群记录并校验 commit、build_info、CUDA arch、测试配置 hash；集群先跑单卡 smoke | 避免把两种空分片混为一谈，避免测错版本/旧 `.so` |

**下一步**：确认 D1–D10 后，先落 **A0 基础设施 + 3–5 文件试点**（约 1 天），验证 marker/runner/失败产物；随后并行推进 A1（L1 debug-core/extended）与 B0（L1 smokes + perf smoke + 多卡最小集/退出语义/provenance），再按 B1 补 4 体/chains_exact/trans×FF/非均匀效率。期间旧门禁保持全绿。

---

## 附录：v2 修订记录（2026-12-20，采纳独立评审）

评审总体认可三层结构、静态/行为/硬件分离、公共 API 优先与分阶段迁移，并提出 6 处必须修改；v2 已全部采纳并补充细节：

1. **GPU 选择方式**：去掉 `cpu`/`gpu` 正选语义，改为默认后端通用 + `cpu_only`/`cuda_required`；CPU/GPU 用排除法选测试；GPU 门禁比较“收集/执行/skip 清单”。（§3.2、§5.3、§9.2）
2. **`chains_exact` 定义**：删掉“过滤前后 NLL 等价”的错误表述，改为 A 等价选择 / B 子集 vs 独立最小配置 / C 真子集差异三类；C 不断言数值相等。（§7.1、§8 映射）
3. **性能门禁技术定义**：显存审计区分 CTPWA 原生分配（AllocLedger/backend query）与 Torch allocator；负载/环境不满足记 `NOT_EVALUATED` 而非 PASS；判据顺序改为结构→kernel 资源→分配/边界/缩放→墙钟 canary；launch 诊断优先 host 侧 debug record，ncu/nsys 用于 nightly。（§6.2、§9.2）
4. **L1 预算**：拆 `debug-core`（≤60 s）与 `debug-extended`（≤2 min），不为了 90 s 强行裁掉有价值的用例；总 L1 软目标 ≤2 min。（§0、§5、§9.2、§10）
5. **快速审计/故障注入**：CPU AllocLedger 计数/live bytes/异常释放与快速故障注入留在 L2/PR；大 aux/尾批/多上下文/CUDA alloc ledger/40GB/多卡才 opt-in/nightly。（§6.2.3、§7.2、§8 映射）
6. **迁移拆分**：改为 Track A（只迁移、3–5 文件试点、invariant 覆盖清单验收）与 Track B（补 4 体/chains_exact/trans×FF/非均匀效率/数据相关 Objective 约束）两轨；另采纳 fixtures/env/GC/chdir/golden 验证边界建议。（§9.1–§9.4、§10）

评审未要求改动的大方向（D1 目录+自动 marker、D4 外围门禁边界、D6 旧层名退役、D7 分阶段迁移）保留；D2/D3/D5 已按上述重写。

---

## 附录：v3 补充记录（2026-12-20，多 GPU）

针对“多 GPU pytest 如何加入、出现 bug 如何快速定位”新增 §7.4：

1. **单卡为 oracle，多卡只测卡数增量**：不重复单卡已覆盖的物理/API；只验证 GPU-count invariance 与 nGpus>1 特有路径（事件切分/空分片/offset、reduce/peer/scratch、主设备恢复、plan/ledger、batch cap、streaming/write）。
2. **常规多 GPU 门禁小集合**：`multigpu_parity.py` + `multigpu_results.py` + `tests/hardware/multigpu/` 约 8–12 个 pytest 用例（事件边界、batch cap 回归、write/device restore、派生量、状态、Objective/ToyMC），目标 ≤15–20 min；全量 2 卡 pytest（1:37:27）留 nightly/merge；单卡报告 `NOT_EVALUATED`，双卡要求 `multigpu` skip=0。
3. **快速定位阶梯**：单卡先绿 → 最小配置 1-vs-2（NLL→grad）→ 派生量/Hessian → 边界扫描（`N=1/gpus±1/空分片`）→ 特征 bisect（trans/identical/static/流式/权重/精度）→ 每卡布局/partial/reduce/peer → 最小复现固化回归；附症状→首查→可能位置表。
4. **工具/日志**：所有多卡用例记录 nGpus/设备/每卡事件与 offsets/plan perGpu/阶段；`multigpu_parity/results` 已有 per-config diff 与 worst index；建议新增 `scripts/cluster/multigpu_triage.py` 与 `scripts/run_tests_multigpu.sh`；失败保留完整日志与每卡上下文。
5. **D9** 新增多卡门禁范围决策；Track B0/B1 补多卡最小集与回归用例；映射表将 3 个双卡用例与 batch API 分卡回归归入 `hardware/multigpu/`。

---

## 附录：v4 修订记录（2026-12-20，采纳复审 turn-23 三点）

复审确认 v3 结构可作为实施版本，但定稿前补三点；v4 已全部落实：

1. **退出语义与 provenance**：单卡本地跑多卡 profile → `NOT_EVALUATED` 可退出 0（报告不得写多卡通过）；CI 双卡节点 `--require-multigpu`/`CTPWA_REQUIRE_MULTIGPU=1` 但卡数不足或 `multigpu` 有 skip → 非零失败；普通单卡 L1/L2 的 skip 不算失败但须列未验证清单；超时记 `TIMEOUT`。本机→集群固定记录/校验 commit、`build_info()`、CUDA arch、测试配置 hash，并先跑单卡 smoke 排除部署差异；本地→集群→nightly 流程写入 §7.4.3。
2. **空分片两种合同**：resident 初始化某卡 `n_resident==0` 当前**显式拒绝**（错误清晰、无部分初始化/泄漏）；tail batch `active_gpus<cap` **支持**（只给 k 张卡事件、复用 cap 上下文、offsets/θ 广播/最后一块正确）。`test_event_split` 两类都测；`test_truth_batch_smaller_than_gpu_count` 归 tail 类；症状表/映射同步拆分。
3. **软时间预算与超时现场**：多卡常规 ≤15–20 min 改为观察目标/软预算；超时输出已完成阶段、当前配置/stage、每卡 events/offsets/plan 与完整日志，不算通过/普通 skip；L1 原则改为 `debug-core` 约 1 分钟、`debug-extended` ≤2 分钟，与正文一致。

另新增 D10（空分片合同与 provenance）、更新 D9（多卡门禁与退出语义）、B0 验收与 `run_tests_multigpu.sh` 行为。
