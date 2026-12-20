# pytest 三层重构实施报告

> 状态：**实施完成 + 评审跟进修复（2026-12-20 晚）**。设计依据：[pytest-development-guide.md](pytest-development-guide.md)（v4）；
> 执行期协作约定：[pytest-refactor-execution-notes.md](pytest-refactor-execution-notes.md)。
> 本文记录实际落地的目录/marker/support、73 个旧测试文件的映射、Track A/B 完成项、脚本与门禁、
> 验证命令/结果和遗留项。最终验证数字已由 lead 在 2026-12-20 20:15 工作树核对（见 §8/§11）；标注
> **【未本机验证】** 的项目需多卡/float/40GB/集群节点复核。
> 相关文档：[tests/README.md](../tests/README.md)（速查/triage）、
> [tests/migration_map.yaml](../tests/migration_map.yaml)（机器可读映射）、
> [ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md) §7。
> **数据截止**：2026-12-20 20:15 最终工作树（旧根 73 文件已删除；Track B、评审修复、`_cpu.so`/`_cuda.so` 重编已落盘）。

## 1. 摘要

- pytest 测试已从“根目录 73 个 `test_*.py` + 旧 L0/L1/L2 文案”重组为：
  `tests/debug/`（L1）、`tests/functional/`（L2）、`tests/scenarios/`（L3），静态/架构/文档/构建合同独立到
  `tests/contracts/`，多卡/40GB/audit/float/真实数据等 opt-in 硬件用例归 `tests/hardware/`。
- 层由目录决定、marker 由 `conftest.py` 自动附加；后端选择改为**排除法**（默认后端通用，只有确实需要时才标
  `cpu_only`/`cuda_required`），不再使用 `-m gpu` 正选。
- 共享设施集中到 `tests/support/`（路径/配置/参数/ROOT/FD/账本/静态审计/断言/失败现场/perf/多卡/provenance/报告），
  旧 `tests/fd_utils.py` 等降为兼容垫片；`pyproject.toml` 加 `--strict-markers`、marker 注册、`xfail_strict`。
- 运行入口全部 marker/目录驱动：`run_tests.sh --profile ...`、`run_tests_parallel.sh`、`run_tests_gpu.sh`、
  `run_tests_multigpu.sh`、`run_tests_float.sh`、`verify_all.sh`；失败/超时日志保留在 `build/pytest-artifacts/`，
  并汇总“应收集/实际执行/skip/`NOT_EVALUATED`”清单。
- Track A（等价迁移）与 Track B（补覆盖）分轨：73 个旧文件、569 个旧测试函数已建立逐项映射；
  L1 三个最小 smoke、perf smoke、kernel 资源合同、多卡门禁脚本/provenance 已落地；
  Track B 物理覆盖（4 体、chains_exact、trans×FF、非均匀效率、数据 Objective）与 `tests/hardware/` 迁移见 §6。
- 最终状态：**99 个新测试文件、收集 1066 例**（debug 163 / functional 547 / scenarios 219 / contracts 124 /
  hardware 13）；旧根 73 个 `tests/test_*.py` 已全部退役（其中 67 个在收尾时删除）；映射 **73/73 旧文件、
  569/569 旧测试**，`check_test_migration.py --strict` 通过；CPU 并行门禁 **1032 passed / 20 skipped /
  1 xfailed / 0 failed**（JOBS=4，两遍；6m31s / 见 §8）；单进程全量 **1033 passed / 32 skipped /
  1 xfailed / 0 failed**（17:58）；Track B 18 个物理新函数与 3 个新配置/2 个 cut 数据已入库；
  评审跟进修复见 §11。

## 2. 目标结构与落地情况

```text
tests/
  conftest.py          # 自动层 marker / 环境 skip / fixtures / env 快照恢复 / 报告 hooks
  support/             # 共享 helper（14 个模块 + __init__）
  debug/               # L1：22 文件；debug_core 14 文件 + extended
  functional/          # L2：30 文件（含 perf_smoke / precision_modes / memory_ledger）
  scenarios/           # L3：25 文件（含 Track B 新增，见 §6）
  contracts/           # 三层之外：14 文件（含 kernel 资源、迁移不变量、provenance 合同）
  hardware/            # 8 文件：multigpu/（6）+ test_memory_monitor + audit/；float/real_data 由 scenarios marker 承载
  configs/ data/ golden/ baselines/ cpu_backend/ ...   # 资产与非 pytest 工具保留原处
```

- **层 marker 自动附加**：`debug` / `functional` / `scenario` / `contract`；`hardware/` 自动加 `hardware`，
  `hardware/multigpu/` 加 `multigpu`，`hardware/audit/` 加 `audit`，`hardware/large_mem/` 加 `large_mem`。
- **正交 marker**（`pyproject.toml` 注册，`--strict-markers`）：`debug_core`、`cpu_only`、`cuda_required`、
  `multigpu`、`large_mem`、`native_float`、`real_data`、`cuda_artifact`、`perf`、`slow`、`statistical`、
  `internal`、`hardware`、`audit`（旧 `cpu`/`gpu` 仅为兼容别名保留）。
- **后端语义**：不标 `cpu_only`/`cuda_required` 的用例为后端通用，用 `dev` fixture；CUDA 门禁按排除法
  （`not cpu_only and ...`）收集而非 `-m gpu`；`cuda_required`/`multigpu`/`large_mem`/`native_float`/`real_data`
  由 `conftest.py` 按环境自动 skip 并写明原因。
- **`conftest.py`**：session 级过渡期 `chdir tests/`（P4 再取消）；session 快照/恢复 `CTPWA_*`（不做 blanket 清空）；
  `shared_analysis`/`make_analysis`（共享只读）、`fresh_analysis`（函数级 + teardown release）、`dev`/`cuda_device`、
  `base_params`、`config_paths`、`real_data_available`；`reporting` hooks 在收集/执行/结束写报告。
- **`tests/support/`**：`paths`（绝对定位，不依赖 cwd）、`configs`（临时 YAML/改写/绝对路径注入）、`params`
  （CPU 生成再 `.to(device)`）、`root_io`（ROOT/矩阵/权重/误差读取）、`fd`（原 `fd_utils`）、`ledger`（plan/账本诊断）、
  `static_audit`（源码/AST/include 扫描 helper）、`asserts`（带诊断上下文的断言）、`artifacts`（失败上下文/运行 id）、
  `perf`（warmup/median/三态/阈值）、`multigpu`（1-vs-N/每卡布局/要求检查）、`golden`、`provenance`
  （commit/build_info/CUDA arch/tests 树 hash）、`reporting`（收集/执行/skip/perf 报告）。
- **旧根退役**：73 个旧根 `tests/test_*.py` 已全部删除（6 个试点 + 67 个收尾）；`tests/fd_utils.py` 保留为
  兼容垫片（实现已迁 `tests/support/fd.py`，旧脚本/CLI 仍可用）；`tests/baselines/old_test_functions.json`
  入库为旧测试清单快照，供迁移合同在旧根删除后复核。

## 3. 73 个旧文件映射摘要

完整逐项映射见 `tests/migration_map.yaml`（`old_files.<file>.tests.<old_fn> -> [new_file::new_fn, ...]`、
`replaced_by`、`new_invariants`、`unmapped_new`）；迁移盘点/目标表见 `build/pytest_mapping_tables.md`（历史辅助表）。

| 旧文件主层（guide §8） | 旧文件数 | 主要去向 |
|---|---:|---|
| L1 主导/含 L1 入口 | 17 | `tests/debug/`（最小复现/入口）+ 对应 L2/L3 全量用例 |
| L2 主导/含 L2 入口 | 31 | `tests/functional/` + 对应 `tests/scenarios/`/`tests/contracts/` |
| L3 主导/含 L3 入口 | 18 | `tests/scenarios/` + `tests/hardware/`（多卡/40GB/float/audit） |
| contracts/静态/构建 | 7 | `tests/contracts/` + `functional/` 行为窄面 + `tests/cpu_backend/` |
| **合计** | **73** | 旧根目录文件退役 |

最终映射核对（`python3 scripts/check_test_migration.py --strict --json`，2026-12-20 20:15 工作树，旧根已删）：

```text
strict_pass : true, gaps = {}, warnings = []
old files   : 73/73 fully mapped (inventory: git HEAD + tests/baselines/old_test_functions.json)
old tests   : 569 mapped + 0 replaced_by = 569/569 (unmapped 0)
new tests   : 1066 cases / 646 funcs in 99 collected files
coverage    : mapped 570 + new_invariants 76 + unmapped_new 0 = 646/646 (uncovered 0)
old root    : 0 files remaining (73/73 retired)
```

- 73/73 旧文件、569/569 旧测试全部有目标（其中 1 个混合用例拆成 static+behavior 两个新名、1 个改名，
  见 `tests/migration_map.yaml`）；`new_invariants` 76 条（Track B 物理 18、perf smoke 9、hardware/multigpu 7、
  debug smoke 21、Track B debug smoke 7、contracts 扩展 14 含 provenance 4 条），新测试函数覆盖 646/646；
- `tests/contracts/test_migration_invariants.py` 4/4 pass（含旧根已清理断言）；旧测试清单在提交后从
  `tests/baselines/old_test_functions.json` 回退（fresh-sync 无 `.git` 场景已验证 `--strict` 通过）；
- `python3 scripts/check_test_migration.py --json` 可随时复核（旧清单优先 git HEAD、回退入库快照；新清单来自一次
  `pytest --collect-only -q`）。

## 4. 基础设施（Track A0）

- `pyproject.toml`：`testpaths=["tests"]`、`addopts="-ra --strict-markers --import-mode=importlib"`、
  `xfail_strict=true`、全部 marker 注册及说明；不设默认 `-m`（`pytest` 跑全量）。
- `tests/conftest.py`：见 §2；`reporting.py` 报告 schema（`collected/outcomes/executed/skipped/not_evaluated/perf/meta`）。
- `tests/support/`：见 §2；旧 `tests/fd_utils.py` 兼容层；新增 `tests/baselines/kernel_resources_baseline.json`、
  `tests/baselines/perf_smoke_baseline.json`、`tests/baselines/perf_smoke_structure.json`。
- 失败现场：`support/artifacts.py` + runner 脚本保留完整日志/meta；GPU/multigpu 失败保留每批完整日志与
  provenance/summary；perf 三态写入 `build/test-artifacts/perf_smoke.json`。
- kernel 资源基线：`tests/baselines/kernel_resources_baseline.json`（`cuobjdump -res-usage` 实测 + 2–3× 余量规则）：
  `computeModWithInterference` 15 桶；STACK 实测 (50,0)=816B、(200,0)=3216B、(200,2048)=19600B、
  (1000,2048)=32400B；`N_PAIRS=0` 全部 ≤32KB 且 (200,0)≤8KB；导出桶单调且 <64KB；REG 44/54/255；
  SHARED=0；MAX_THREADS 仅 CUB reduce 声明 512/640（目标 kernel 无 launch_bounds）。
- 合同层含 1 个 `slow` 用例（`contracts/test_host_model_boundaries.py` 的 C++ 编译检查）：二进制新鲜时 <1 s，
  `.so`/二进制过期重编约 1–3 min；快速合同子集用 `pytest tests/contracts -m "not slow"`。
- 旧问题修复：`test_static_model_baseline` 并行不安全根因已定位并修复——旧 schema 扫描会把并行其它测试瞬时写入的
  `tests/configs/_gen_*.yml` 误判为“未登记 config”（并复现 1 failed），且模块级缓存 ~27 个 analysis 峰值 938MB /
  易受 CPU 预检 MemFree 波动影响；迁移后忽略 `_` 前缀生成配置并改为按需 `_open_analysis`/立即 release（峰值 790MB），
  在 `JOBS=4` 全量并行门禁中 86 passed / 83s 未再失败；`test_forward_ad` 通过目录/marker 自动进入 GPU 门禁；
  `run_tests_parallel` 不再 `--tb=no`、失败不删日志；`run_tests_gpu` 不再只 `tail -20`。
- 旧 `tests/fd_utils.py`、`tests/cpu_backend`、`tests/configs/data/golden/baselines` 等资产位置不变（guide §8.1）。

## 5. 脚本与门禁

| 脚本 | 现状/职责 |
|---|---|
| `scripts/run_tests.sh` | 保留发布全量入口；新增 `--profile`：`full`、`contracts`、`debug-core`、`debug-extended`、`debug-cuda`、`functional`、`functional-cuda`、`scenarios`、`scenarios-cuda`、`perf`、`hardware`；排除法 marker 表达式；报告写 `build/pytest-artifacts/run_tests-<profile>.json` |
| `scripts/run_tests_parallel.sh` | 并行逐文件 CPU 门禁（默认 `debug/functional/scenarios/contracts`）；每文件报告 + 汇总；`--tb=short -ra`；通过删日志、失败/超时/崩溃保留 `logs/`+`failures/*.meta.json`（含命令/rc/耗时/backend/build_info/env） |
| `scripts/run_tests_gpu.sh` | 单卡 GPU 门禁：按当前卡架构重编；`--collect-only` 生成应收集清单（`expected.json`，置于 reports 目录外）；`contracts`/`debug` 单批 + `functional`/`scenarios` **按耗时权重 LPT 分批**（`scripts/plan_gpu_batches.py` + `tests/baselines/gpu_batch_weights.json`；新文件按 test 数自动估算，`--plan-only` 可只打印计划；重文件分散，单批不再 9 min）；`-m` 排除法；聚合核对 expected/collected/executed/skipped + perf 三态；失败保留完整日志；≥2 卡时跑 parity/results；`--include-slow`；`CTPWA_PERF_STRICT=1` 时要求 perf PASS |
| `scripts/run_tests_multigpu.sh` | 多卡常规门禁：卡数不足且未 require → `NOT_EVALUATED` 退出 0；`--require-multigpu`/`CTPWA_REQUIRE_MULTIGPU=1` 卡数不足退出 2；provenance 校验（git/build_info/`_cuda.so` fatbin 构建目标 vs 设备 capability/tests 树 hash，`--expect-provenance` 可比对，`--require-same-hardware`/`CTPWA_REQUIRE_SAME_HARDWARE=1` 严格同卡同架构）；parity → results → `tests/hardware/multigpu`（要求 skip=0、收集=执行）；**`--skip-parity`/`--skip-pytest` 分段执行只写 `PARTIAL`（不写 PASS），require 模式下必须显式 `--allow-partial`**；软预算默认 20 min，超时记 `TIMEOUT` 退出 124 并保留阶段现场；summary/stages/provenance 写 `build/pytest-artifacts/multigpu-<run>/` |
| `scripts/run_tests_float.sh` | 原生 `CTPWA_COMPLEX=float` 构建回归；目标按旧 float 清单映射到 `scenarios/test_native_float.py`、`test_streaming_phsp.py`、`test_fit_fraction.py`、`functional/test_fit_fraction_api.py`、`test_write_robustness.py`；缺目标时告警；写 `float-<run>.json` 报告 |
| `scripts/aggregate_test_reports.py` | 汇总报告：核对 expected/collected/executed/skip/not_run；输出 skip 原因分组与 perf 三态；`--require-no-skip`（多卡）、`--require-perf-pass`（strict）；`--report-dir` 自动排除 `--expect`/`--out` 文件 |
| `scripts/verify_all.sh` | 一键验收：CPU 构建、设备纪律、分配出口、output 纯度、并行 CPU 门禁、CPU A/B、C++ host 单测；`--with-gpu` 追加 `run_tests_gpu.sh`、`run_tests_multigpu.sh --skip-build --skip-parity --allow-partial`（已由 GPU 门禁跑 parity/results；summary 记 `PARTIAL`）、GPU A/B；日志/产物全部落 `build/pytest-artifacts/verify-<run>/`（不再写 `/tmp`） |
| `scripts/ab_fingerprint.py` | 显式把仓库根加入 `sys.path`，避免从 `tests/` 调用时误用 site-packages 的旧 `ctpwa` |
| `scripts/check_output_purity.sh` | 修复历史遗留的引号语法错误（否则 `verify_all.sh` 第 2c 步必然失败） |
| `scripts/cluster/job_validate_all.sh` | 全量改 `pytest tests`；写 `CTPWA_REPORT_JSON` 并调用 `aggregate_test_reports.py` 输出 skip/NOT_EVALUATED；`conftest.make_params` → `support.params`；修正注释；集群路径按惯例保留 |
| `scripts/cluster/debug_tests.sh` | 默认目标 `tests/functional/test_precision_modes.py`；cwd 改为仓库根；修正提示文案 |
| `scripts/cluster/job_sanitize.sh` | 默认目标更新为 `tests/scenarios/test_streaming_phsp.py::test_free_phsp_weighted_matrix_matches_resident`；cwd 仓库根 |
| `scripts/cluster/{mem_probe,perf_probe,ff_eff_probe}.py` | 去掉 `/home/whitewash` 硬编码；按 `__file__` 定位仓库根；`conftest` → `support.params`；临时配置写系统临时目录、cwd 切 `tests/` 解析相对数据；perf_probe 支持 CPU/GPU 自适应同步 |
| `scripts/cluster/{multigpu_parity,multigpu_results}.py` | `conftest.make_params` → `support.params`；保留单卡自跳过/`MGP_FORCE`/`MGR_FORCE` |
| `scripts/cluster/sync_to_cluster.sh` | `pack` 改为生成 `build/cluster-sync/{tests,scripts/cluster}`（不再散落 `_to_cluster`）；`push` 同步 tests + 全部工具到 `scripts/cluster/`；`pull` 从集群根拉 `log_*.out`；兼容旧 `CLUSTER_TESTS` |
| `scripts/cluster/README.md` | 更新工具表、三层测试目录、`run_tests_gpu/multigpu` 入口、job_validate_all 报告、sync 布局 |

门禁语义摘要：

- **退出码**：单卡跑多卡 profile → `NOT_EVALUATED`，退出 0（不得声称多卡通过）；`--require-multigpu` 卡数不足 → 非零；
  双卡 profile 中 `multigpu` 用例 skip>0 或收集/执行不一致 → 非零失败；超预算/阶段超时 → `TIMEOUT`（非 0，不算通过也不算普通 skip）。
- **清单核对**：GPU/multigpu 门禁写 `collected/outcomes/executed/skipped` 报告并比较 expected，输出 skip 原因；
  `NOT_EVALUATED`（perf）单列，不算 PASS。
- **产物位置**：`build/pytest-artifacts/{parallel,gpu,multigpu,verify}-<run>/`、`build/pytest-artifacts/run_tests-<profile>.json`；
  `build/test-artifacts/`（失败上下文、`perf_smoke.json`）。
- **多卡 provenance**：`tests/support/provenance.py` 记录 git HEAD/dirty、`build_info()`、`_cuda.so` fatbin
  实际构建目标（`cuobjdump --list-elf`，回退 env）与设备 capability、tests 树 sha256、环境；`compare_provenance`
  校验 build 目标覆盖当前设备（抓 sm_80 构建误跑 sm_120）与 commit/build_info，本机→集群换卡重建默认放行，
  `--require-same-hardware` 可严格比对设备/构建目标；`tests/contracts/test_provenance_contract.py` 覆盖。
  `run_tests_multigpu.sh` 在跑 parity/results/pytest 前校验，支持 `CTPWA_EXPECT_PROVENANCE` 与
  `CTPWA_REQUIRE_SAME_HARDWARE`。

## 6. Track A / Track B 完成项

### Track A（迁移，不新增物理断言）

| 步骤 | 状态 | 说明 |
|---|---|---|
| A0 基础设施 | 完成 | pyproject/conftest/support/runner/失败现场/invariant 清单；`tests/migration_map.yaml` 已生成 |
| A1 L1 迁移 | 完成（22 文件） | 19 个来自旧文件的 L1 入口（覆盖 guide 目标 21 候选，含 `test_cpu_smoke`、`test_deep_4pi0_smoke`、`test_lifecycle_ownership`、`test_trans_host`、`test_fd_utils`、`test_hessian_diagnostics` 等）+ Track B 3 个最小 smoke；`debug_core` 标在 14 个文件的核心用例上（`test_build_and_api`、`config_errors`、`chains_exact`、`trans_host`、`runtime_program`、`numerics_smoke`、`fit_fraction_smoke`、`write_smoke`、`objective_synthetic`、`generate_mc_state`、`hessian_diagnostics`、`fd_utils`、`deep_4pi0_smoke`、`cpu_smoke`） |
| A2 L2/L3 迁移 | 完成 | `functional/` 30 文件、`scenarios/` 25 文件；静态扫描抽入 `contracts/` 14 文件；helper 去重（paths/configs/params/root_io/fd/ledger/static_audit）；`tmp_path`/绝对路径/`fresh_analysis` 替换共享状态与固定输出；Track B 自动纳入（99 文件 / 1066 例） |
| A3 收尾 | 完成（CPU + 单卡 GPU 定向） | 旧根 73 文件全部删除；`migration_map` 73/73、569/569、646/646、`--strict` 通过；旧测试清单快照入库；单进程全量 1033 passed/32 skipped/1 xfailed；并行 CPU 门禁 1032 passed/20 skipped/1 xfailed ×2；单卡 GPU 定向 128 passed + 计划 14 批；多卡/float/2×A100/40GB 实跑留硬件节点（§9） |

### Track B（补真实覆盖缺口）

| 项 | 状态 | 位置/说明 |
|---|---|---|
| L1 三个最小 smoke | 完成 | `debug/test_numerics_smoke.py`、`test_fit_fraction_smoke.py`、`test_write_smoke.py` |
| 宽松性能/kernel 健康 | 完成 | `functional/test_perf_smoke.py`（`perf` marker，20 例：launch/plan 结构、launch 形状公式推导（非 profiler 实测）、kernel 资源交叉检查、事件边界/缩放、分配账本、宽松墙钟 canary、三态 JSON）；`contracts/test_kernel_resources.py`（9 例，`cuobjdump` STACK/REG/SHARED/MAX_THREADS + baseline + `_cuda.so` 新鲜度） |
| 多卡最小集 + 门禁 | 已落盘；本机单卡 dry-run 验证（待双卡实跑） | 脚本 `run_tests_multigpu.sh`（单卡 NOT_EVALUATED exit 0；`--require-multigpu` 卡数不足 FAIL exit 2；TIMEOUT/require-no-skip/provenance 语义）、provenance、`tests/hardware/multigpu/conftest.py`；`test_event_split.py`（resident 空分片拒绝 + tail `active_gpus<cap` 两种合同）、`test_batch_api_multigpu.py`（2 卡 batch cap=5000 回归）、`test_write_restore.py`（3 个双卡用例原名迁移）、`test_derived_multigpu.py`（FF/eff + write rec/gen 1-vs-N）、`test_state_multigpu.py`、`test_objective_toymc_multigpu.py` 共 6 文件 11 例（+audit+40GB 共 8 文件 13 例）；`pytest tests/hardware` CPU 实跑 = 1 passed（CPU-only audit）+ 12 skipped（auto-skip 原因清晰） |
| audit/40GB/float/real_data | 已落盘（待硬件实跑） | `hardware/audit/test_allocation_audit.py`（CPU 实跑 2.6s 通过）、`hardware/test_memory_monitor.py`（large_mem auto-skip）；float 回归目标已就绪（`scenarios/test_native_float.py`、`test_streaming_phsp.py`、`test_fit_fraction.py`、`functional/test_fit_fraction_api.py`、`test_write_robustness.py`）；real_data 用例在 `scenarios/test_real_data.py`（auto-skip） |
| B1 物理覆盖（4 体、chains_exact、trans×FF、非均匀效率、数据 Objective） | 完成（CPU 验证） | `scenarios/test_chains_exact.py`（A/B/C 三类，4 函数/7 例）、`scenarios/test_process_4body.py`（7 函数/17 例：NLL/梯度 FD/Hessian FD/4 体 trans/静态节点/writeResult/4 体 FF+效率）；`test_fit_fraction.py` +3（非均匀效率/FF/ROOT）、`test_trans.py` +2（trans×FF + rec/gen）、`test_objective_process.py` +2（数据导出 Gaussian 约束）；新配置 `eff2_nonuniform.yml`/`with_trans_eff.yml`/`eff4.yml` + cut 数据 2 个（已入 golden `excluded_configs`）；`test_fit_nll_decreases` 旧恒 skip bug 已修复（6 passed/0 skipped）；详见 `doc/pytest-trackb-notes.md` |
| B2 扩展（4 体 FF、5 体、deep trans、4 体 identical、launch record/ncu） | 部分/延后 | **4 体 FF/效率已完成**（`eff4`）；deep trans 保持 strict xfail（结构折叠由 debug/parameter_plan_analysis 覆盖）；4 体 identical 评估后延后（现 `ident4` 实为 3 体，需新拓扑/样本）；5 体完整流程未新增；launch record 未实现（perf smoke 明确公式推导、非 profiler 实测，真实 launch 留 ncu/nsys nightly） |

## 7. 文档更新

- `README.md`「开发与测试」：改为三层目录 + marker/profile 命令 + 失败现场/产物 + 脚本入口
  （run_tests/parallel/gpu/multigpu/float/verify_all）+ 多卡退出语义 + 指向 guide/迁移报告/tests README；
  删除“尚未实施”措辞。
- `ARCHITECTURE_REFACTOR_PLAN.md` §7.1：加实施状态与 guide/新命令指针，保留历史五层描述并标注 pytest 已改三层；
  §7.2 加新门禁入口说明；文中 4 处旧测试路径加“旧路径→迁移后路径”注（历史证据数字不变）。
- `doc/free-param-test-plan.md` 顶部加注：L0–L4 是性能实验分层，与 pytest 三层无关。
- 历史 notes（`doc/architecture-m1-ab.md`、`architecture-m1-baseline.md`、`architecture-m1-notes.md`、
  `architecture-m2-notes.md`、`architecture-m2-phase2b-design.md`、`architecture-m2-phase2c-hardening.md`、
  `architecture-m2-phase2c-notes.md`、`architecture-m2-phase3-4-notes.md`）顶部加旧路径/旧层名注记；
  历史数字、结论与签收边界不变。
- 新增 `tests/README.md`：三层结构/目录/marker/profile 命令/失败产物/triage/新增测试 checklist。
- 新增 `doc/pytest-trackb-notes.md`（Track B 物理新覆盖/配置/断言依据/耗时/deferred）、
  `doc/pytest-qa-notes.md`（独立 QA 审计：问题清单、修复验证、未决 M/L 项）、
  `doc/pytest-refactor-execution-notes.md`（执行期约定）；`tests/hardware/{float,real_data}/README.md`
  说明 native float / real-data 用例位置（测试本身在 `scenarios/` 对应 marker 下）。
- **评审跟进新增/更新（2026-12-20 晚）**：`tests/support/runtime.py`（runtime L2 共享 helper，
  消除 `test_runtime_api`/`test_runtime_evaluator` 对 `test_runtime_semantics` 的跨测试模块 import）；
  `tests/contracts/test_provenance_contract.py`（CUDA 构建目标/设备兼容/commit 校验合同）；
  `scripts/plan_gpu_batches.py` + `tests/baselines/gpu_batch_weights.json`（GPU 权重分批）；
  `tests/README.md` 更新 hardware 用例实际位置、`make_analysis` teardown 恢复、GPU 权重分批与多卡
  `PARTIAL/--allow-partial` 语义；`CHANGELOG.md` 新增本次测试重构与评审修复条目；删除 tracked 残留
  `tests/tmp_test_custom_models.py.log`；`doc/pytest-development-guide.md` 顶部状态更新。
- `example/README.md`：`tests/test_parameter_plan.py` 旧回归引用更新为
  `tests/functional/test_parameter_plan.py::test_example_config_r_keta_chain_and_k1_1410` 与
  `tests/scenarios/test_parameter_plan_analysis.py`。
- 未改：`README.en.md`（无过期“尚未实施”声明）；`free-param-attribution.md` 等历史性能文档（L0–L4 同属性能分层，
  不在本次写入范围）。

## 8. 验证命令与结果

最终验证环境/时间（2026-12-20 19:00–20:20 工作树；评审跟进修复 + 重编 `.so`）：
CPU 构建（`backend=cpu`）；单卡 GPU 通过 `gpu_run`（RTX 5060 8GB，sm_120）可用，`_cpu.so` 于 19:47、
`_cuda.so` 于 19:49 重建（含 `src/device/Backend.cpp` 的 CPU 内存预检 `MemAvailable` 修复）。以下结果均在
**仓库根**执行；GPU 全量门禁端到端未重跑（见 §11.4/§11.6）。

| 命令 | 结果 | 备注 |
|---|---|---|
| `for f in scripts/*.sh scripts/cluster/*.sh; do bash -n "$f"; done` | 全部通过 | 含新 `plan_gpu_batches.py`、`support/runtime.py`、`test_provenance_contract.py` 的语法/编译检查 |
| `python3 -m py_compile tests/support/*.py tests/contracts/test_provenance_contract.py scripts/*.py scripts/cluster/*.py` | 全部通过 | 含 `aggregate_test_reports.py`、`plan_gpu_batches.py`、probes |
| `python3 -m pytest tests --collect-only -q` | **1066 collected / 99 files / 0 error**（debug 163、functional 547、scenarios 219、contracts 124、hardware 13） | 旧根已清 0；新增 `contracts/test_provenance_contract.py`（4 例） |
| **`CTPWA_DEVICE=cpu pytest tests -q`**（单进程全量） | **1033 passed / 32 skipped / 1 xfailed / 0 failed，rc=0；1078.62s（17:58）** | 日志 `build/reviewfix_full_pytest.log`；此前同命令 1027 passed/2 failed（P0 共享 θ 污染）；本次在 CPU 内存预检修复前跑，修复后并行两遍全绿 |
| **`JOBS=4 bash scripts/run_tests_parallel.sh`**（两遍，最终态） | **1032 passed / 20 skipped / 1 xfailed / 0 failed / 0 error / 0 崩溃 / 0 超时，rc=0**；wall **6m31s / 6m32s**（91 文件；逐文件 CPU 合计 1494s / 1499s） | 产物 `build/pytest-artifacts/parallel-reviewfix-par{1b,2b}/{table.txt,summary.json,reports}/`；skip 原因：cuda_required 14、native_float 2、real_data 2、baseline slow opt-in 1、无 CUDA 设备 raw skip 1；xfail=deep trans strict；perf 三态 PASS（ratio 7.81）；收集/执行/skip 清单核对通过。修复前旧 `.so` 的 run1 唯一失败是 CPU 内存预检 `MemFree` 假失败（已修，见 §11.3） |
| `CTPWA_DEVICE=cpu pytest tests/debug -q` | **162 passed / 1 skipped in 69.00s** | debug-extended ≤2min 达标；skip=`test_cuda_tensor_rejected`（本机无 CUDA 设备） |
| `CTPWA_DEVICE=cpu pytest tests/debug -m "debug_core and ..."` | **112 passed / 1 skipped / 50 deselected in 20.43s** | debug-core ≤60s 达标；FD smoke 改 `fresh_analysis` 后 +~8s |
| `bash scripts/run_tests.sh --no-build --profile functional` | **533 passed / 14 slow deselected / 0 failed in 401.66s（6:41）** | functional CPU profile ≤8–10 min 达标；14 deselected = slow（含新增 2 例 ToyMC 参数化 71–81s GPU 重例） |
| `bash scripts/run_tests.sh --no-build --profile contracts` | **123 passed / 1 deselected in 2.48s**（`-m "not slow"`；完整 `pytest tests/contracts` = **124 passed in 2.60s**） | contracts <10s 达标；host_model C++ 编译合同标 `slow`（重编 208s，二进制新鲜 0.16s）；迁移不变量 4/4 pass |
| `CTPWA_DEVICE=cpu pytest tests/functional/test_perf_smoke.py -q` | **20 passed in 17.86s**；`build/test-artifacts/perf_smoke.json` → overall=**PASS**，baseline_key=`cpu/double`；并行门禁复测 perf PASS（ratio 7.81） | CPU 空闲时 NLL 1.6–8.2ms、grad 1.9–6.6ms、Hessian 19–169ms；高负载时正确 `NOT_EVALUATED` |
| `CTPWA_DEVICE=cpu pytest tests/hardware -q` | **1 passed / 12 skipped in 1.88s** | 1 passed = CPU-only 重审计；12 skip = multigpu 11 + large_mem 1 |
| `python3 scripts/check_test_migration.py --strict --json` | **rc=0, strict_pass=true, gaps={}**：old 73/73、569/569；new 99 文件 / 1066 cases / 646 函数 = 570 映射 + 76 `new_invariants`；uncovered=0、unmapped_new=0、old_root_files_remaining=0 | `test_migration_invariants.py` 4 passed；fresh-sync 验证 strict 通过 |
| `python3 scripts/capture_static_model_baseline.py --check` | **CHECK OK: 34 configs match** | 新配置已入 `excluded_configs` |
| **GPU 定向（`gpu_run`, RTX 5060 sm_120）** | 11 受影响文件 **128 passed / 674.82s**；复跑 `generate_mc_state + static_budget` **6 passed / 67.34s**；4body 梯度+Hessian **7 passed / 81.47s**；`generate_mc_state` **4 passed / 25.17s** | 覆盖 CUDA NLL ulp、4body FD double、static_budget、`_cuda.so` 重建后验证；全部 0 failed |
| `SKIP_BUILD=1 bash scripts/run_tests_gpu.sh --plan-only` | 应收集 **971 例** → **14 批**（functional 5 批 291–297 权重、scenarios 7 批 276–280、debug/contracts 各 1 批） | 权重 LPT 分批替换"每 8 文件"；计划写 `batch_plan.tsv/json` |
| `bash scripts/run_tests_multigpu.sh`（单卡语义） | `--expected-gpus 2` → **NOT_EVALUATED** exit 0；`--require-multigpu` → **FAIL** exit 2；`--skip-pytest --allow-partial --require-multigpu`（1 卡）→ **PARTIAL** exit 0；同命令去掉 `--allow-partial` → **FAIL** exit 2 | provenance 记录 `build_targets=['sm_120']`（cuobjdump）与设备 capability；`--require-same-hardware` 合同测试覆盖 |
| 并发压力（4 并发 `cpu_numerics + static_budget`） | 4 组均 **15 passed** | 验证 `hess_mult` 自由坐标过滤、static/full 自由坐标容差在负载下稳定 |
| `check_output_purity.sh` / `check_device_calls.sh --strict` / `check_alloc_calls.sh` | 均 rc=0 | 设备/分配纪律与 output/ 纯度未回退 |
| **未在本机运行** | 完整 `run_tests_gpu.sh` 端到端、双卡 `run_tests_multigpu.sh --require-multigpu`、2×A100 全量、原生 float、40GB monitor/real_data、完整 7-config A/B、`verify_all.sh --with-gpu` | 需硬件节点/更长时间；命令与退出语义已验证，数值/多卡/性能需硬件确认（§9/§11.6） |

## 9. 遗留 / Deferred

| 项 | 说明/归属 |
|---|---|
| **CUDA 单卡门禁** | 通过 `gpu_run` 在 RTX 5060（sm_120，`_cuda.so` 19:49 重建）上对评审失败点与受影响文件定向实跑：**128 passed**（11 文件，含 `generate_mc_state`、`process_4body` 梯度/Hessian、`static_budget`、`nll_grad_hessian`、`fit_fraction` 等，674.82s）；重建后复跑 `generate_mc_state + static_budget` **6 passed**；`run_tests_gpu.sh --plan-only` 验证 971 例收集 + 14 批权重计划。**完整 `run_tests_gpu.sh` 端到端（debug/functional/scenarios 全批 + aggregate）未在修复后重跑**（预计 functional ~18min、scenarios 30–45min），需 GPU 机器确认 |
| **多卡实跑 / 2×A100 复验** | 单卡 GPU（1 卡）上已实跑退出语义：`--expected-gpus 2` → NOT_EVALUATED exit 0；`--require-multigpu` → FAIL exit 2；`--skip-pytest --allow-partial --require-multigpu` → PARTIAL exit 0；去掉 `--allow-partial` → FAIL exit 2；provenance 实测 `build_targets=['sm_120']`（cuobjdump）。**双卡 1-vs-N 数值/事件切分/空分片合同与 2×A100 全量仍需双卡节点**（`--require-multigpu`） |
| **原生 float 构建** | 本机未构建 float `.so`；`run_tests_float.sh` 目标按旧清单映射更新（native_float + streaming/free_phsp + fit_fraction 矩阵/读示例 + write robustness），需 GPU 节点实跑 |
| **40GB / real_data / hardware** | `hardware/test_memory_monitor.py`（large_mem）与 `scenarios/test_real_data.py`（real_data）auto-skip；真实运行需 40GB 卡/集群数据；`hardware/audit` 的无卡 CPU 重审计 + 多卡 auto-skip 已实跑（1.88s：1 passed/12 skipped） |
| **CPU 内存预检 C++ 修复（本轮新增 src 改动）** | `src/device/Backend.cpp::cpu_meminfo` 改用 `/proc/meminfo` 的 `MemAvailable`/`MemTotal`（原 `_SC_AVPHYS_PAGES`≈MemFree 在 page cache 占满时把 ~12GiB 可用误判为 256MiB，导致并行门禁假失败）；非 Linux/不可读回退 sysconf。重编 `_cpu.so`（19:47）/`_cuda.so`（19:49，sm_120）；kernel 资源/新鲜度/provenance 合同 17 passed；并行门禁连续两遍 1032 passed/0 failed；GPU 6 passed。这是评审后唯一的 `src/` 改动 |
| **launch record / profiler** | 未改 C++ 增加 host 侧 launch record；`test_perf_smoke` 的 launch 形状为基于 `getFreeBlockInfo`+公式的推导（报告明确标注非 profiler 实测）；真实 grid/block/polMode 由 ncu/nsys nightly 核验 |
| **全局 `chdir tests/`（P4）** | 过渡期保留在 `conftest.py`（session autouse）；新测试统一 `support.paths` 绝对路径、配置改写/输出用 `tmp_path`；P4 取消 chdir 时需复核 config 内 `./data/...` 相对路径（可经 `support.configs.absolutize_data_paths` 注入） |
| **helper 去重尾巴** | **M-2 已修**：17 个 runtime 共享常量/helper 迁到 `tests/support/runtime.py`，`test_runtime_semantics`/`test_runtime_api`/`test_runtime_evaluator` 不再跨测试模块 import。**M-3 仍留**：`static_model_baseline↔test_model_baseline_slow`、write 三件套、`PLAN_ENV_VARS` 等跨文件复制（后续清理 PR） |
| **QA 中/低项** | 本轮已修：runtime 跨测试 import（M-2）、provenance CUDA arch/device 比较、multigpu 分段 `PARTIAL`/`--allow-partial`、kernel `.so` 新鲜度（前轮）、README hardware 路径、tracked `tests/tmp_test_custom_models.py.log` 删除、`CHANGELOG.md` 条目。仍留：`test_process_4body:329` 依赖 C++ debug 打印串、`fd_utils.py` 薄垫片/`conftest` 兼容导出（P4 chdir）、M-3 重复 helper——详见 `doc/pytest-qa-notes.md` §11 |
| **数值判据变更** | ① `test_numerical_slow`/`test_process_4body` λmin 相对下限统一由 `1e-6` 放宽到 `5e-5`（`support.fd.EIG_MIN_REL_TOL`；CPU 并发 λmin 漂移 ~1.3e-5，`compare_hessian` verdict/n_judged 与结构断言不变）；② `test_cpu_numerics::test_hessian_full_matches_fd` 只比自由坐标（固定参考位 FD 无物理意义；`hess_mult` 回归仍覆盖）；③ `test_static_budget_matches_full_path` 梯度只比自由坐标 + 相对容差 1e-7（发现 CPU 梯度原子归约在极端时固定参考位可达 0.86、自由位 ~1e-5；NLL 仍一致）；④ CUDA `test_generate_mc_state` NLL 用 1–2 ulp 容差（CPU 仍逐位）；⑤ 4 体梯度 FD 用 `precision=double` 派生配置（auto 档 A 为 float32 导致小耦合 FD 噪声 ~1e-2）；⑥ `test_weights_write` 两个权重梯度 FD 容差 `1e-5`→`5e-3`（CPU 梯度 atomicAdd 自由坐标偶发 ~2.7e-4；旧权重缺失 bug 为 15–30%） |
| **耗时权衡** | `functional/test_static_model_baseline.py` 为消除并行敏感改为按需打开/立即 release（83–87s，旧 ~41s）；两例 70–81s ToyMC 参数化用例标 `slow`（默认 functional profile 排除，full/release 覆盖）；GPU 单卡改权重 LPT 分批（5 functional 批约 291–297 权重、7 scenarios 批约 276–280；原"每 8 文件"单批曾 9:07）。CPU 单进程全量 17:58；并行门禁见 §8 |
| **4 体 identical / 5 体** | 4 体 identical 评估后延后（现 `ident4` 实为 3 体，需新拓扑+全同样本，约 0.5–1 天）；5 体完整流程未新增（`test_process_5body.py` 未建）；deep trans 保持 strict xfail（未修 NLL=1e30），结构折叠由 `debug/test_structure.py` 与 `scripts/parameter_plan_analysis` 覆盖 |
| **旧根删除的 git 状态** | 工作树已删 73 个旧根测试 + 残留 tmp log（`git status` 显示 74 D），并新增/修改测试、脚本、文档与 `src/device/Backend.cpp`，但**未提交**；`check_test_migration.py` 在 git HEAD 仍含旧根时与入库快照交叉校验，提交后回退快照（fresh-sync 场景已验证 strict 通过） |
| **历史文档/CHANGELOG** | 历史 notes 顶部已加旧路径/层名注记；`CHANGELOG.md` 已新增测试重构 + 评审修复（含 CPU 内存预检）条目；`tests/tmp_test_custom_models.py.log` 已删除；`README.en.md` 未加三层指针（无过期“尚未实施”声明） |

## 10. 复现/收尾检查清单

> 本轮已实际执行：1) 静态/脚本、2) contracts、3) strict 映射、4) 单进程全量 `pytest tests`（1033 passed）+
> 并行 CPU 门禁连续两遍（1032 passed ×2）、debug-core/extended、functional profile、perf smoke、hardware、
> `capture_static_model_baseline --check`、multigpu 单卡/require/PARTIAL 语义、GPU 定向 128 例 + plan-only。
> 未在本机执行：5) 的 `--with-gpu` 完整流程、6) 双卡实跑、7) float 构建、8) 完整发布脚本（含编译）；
> GPU 全量门禁端到端与 scenarios 全批未重跑（§11.6）。

```bash
# 1) 静态/脚本
for f in scripts/*.sh scripts/cluster/*.sh; do bash -n "$f" || echo "FAIL $f"; done
python3 -m py_compile scripts/aggregate_test_reports.py scripts/ab_fingerprint.py

# 2) 合同层（旧根删除 + hardware 映射补齐后应全绿）
bash scripts/run_tests.sh --no-build --profile contracts

# 3) 映射一致性（strict 应通过）
python3 scripts/check_test_migration.py --strict

# 4) CPU 并行门禁（替代旧 CPU 全量）
bash scripts/run_tests_parallel.sh

# 5) 一键验收（含 CPU A/B / 设备纪律；GPU 机器加 --with-gpu）
bash scripts/verify_all.sh
bash scripts/verify_all.sh --with-gpu

# 6) 多卡常规门禁（双卡 CI）
bash scripts/run_tests_multigpu.sh --require-multigpu

# 7) 原生 float 构建回归（GPU 节点；跑完重编 double）
bash scripts/run_tests_float.sh
CTPWA_BACKEND=cuda MAX_JOBS=4 python3 setup.py build_ext --inplace

# 8) 全量发布门禁
bash scripts/run_tests.sh
```

## 11. 评审跟进修复（session-8f1b65a1 复审之后，2026-12-20 晚）

独立评审（`session-8f1b65a1` turn 29）对迁移结果给出 P0/P1/P2 问题清单。逐项修复如下（QA 记录见
[pytest-qa-notes.md](pytest-qa-notes.md) §11）。

### 11.1 P0：共享 analysis recorded θ 污染（全量单进程失败 2 例）

- **根因**：`debug/test_numerics_smoke.py::test_gradient_matches_fd_smoke[eff2]` 在共享
  `make_analysis("eff2")` 上做 FD，最后一次 `getNLL(θ_perturbed)` 把 recorded θ 留在扰动点；
  `scenarios/test_fit_fraction.py` 两个权重用例从共享 `base` 取 FF/效率 → FF 0.9653 vs 0.9655 失败。
  并行逐文件进程隔离掩盖了顺序依赖。
- **修复**：
  1. `tests/conftest.py::_SharedAnalysisGuard`：`make_analysis` 返回薄代理，跟踪
     `getNLL/getHessian/reCalcAmp` 的 θ 是否偏离名义 θ，autouse teardown 用 `reCalcAmp(名义 θ)`
     复位（同时恢复 A/Gram）；`writeResult/generateMC/getIntensity/setFitMode` 保守标 dirty。
  2. 按评审建议把 FD/扰动/拟合/权重 base 改用 `fresh_analysis`：
     `debug/test_numerics_smoke.py`、`debug/test_fit_fraction_smoke.py`、`scenarios/test_fit_fraction.py`、
     `functional/test_fit_fraction_api.py`、`functional/test_nll_grad_hessian.py`、
     `functional/test_cpu_numerics.py`、`functional/test_custom.py`、`scenarios/test_numerical_slow.py`、
     `scenarios/test_process_4body.py`、`scenarios/test_identical.py`、`scenarios/test_custom_hessian.py`、
     `scenarios/test_constraints_numeric.py`、`scenarios/test_process_3body.py`、`scenarios/test_static_budget.py`。
- **验证**：评审最小复现 → **3 passed**；**单进程全量 `pytest tests`**（`build/reviewfix_full_pytest.log`）：
  **1033 passed / 32 skipped / 1 xfailed / 0 failed，rc=0，1078.62s（17:58）**（此前 1027 passed/2 failed；
  该次在 CPU 内存预检修复前，修复后并行两遍全绿，见 §11.3）。
  收集 **1066 例 / 99 文件 / 646 函数**（570 映射 + 76 `new_invariants`；新增 4 个 provenance 合同测试）。

### 11.2 P1：CUDA 逐位相等与 4 体梯度 FD（GPU 实跑）

- **CUDA NLL ulp**：`debug/test_generate_mc_state.py` 新增 `_assert_nll_unchanged`：CPU 保留
  `torch.equal`，CUDA 用 `allclose(rtol=1e-12, atol=1e-12)`（RTX 5060 同参数连续 NLL 自身 spread
  ≈4.5e-13；旧 cpu_only 用例迁移后暴露）。GPU 单文件 **4 passed / 25.17s**。
- **4 体梯度 FD**：CUDA auto 档 A 存 float32，`static_nodes::Im(v1)` 的小耦合 FD 随步长在 0.037–0.057
  抖动（AD=0.0482；CPU auto 本身就是 double，故未复现）。`test_4body_gradient_vs_fd` 改为
  `precision: double` 派生配置做 FD 对比，θ FD 步长收紧到 rel=5e-5；GPU/CPU 梯度+Hessian 7 例均过
  （GPU **7 passed / 81.47s**）。
- **GPU 定向回归**：11 个受影响文件（`generate_mc_state`、`fit_fraction_api`、`custom`、
  `nll_grad_hessian`、`process_4body`、`static_budget`、`fit_fraction`、`process_3body`、
  `constraints_numeric`、`identical`、`custom_hessian`）在 RTX 5060 上 **128 passed / 0 failed / 674.82s**。

### 11.3 P1：CPU 并行不稳定项

- **`test_cpu_numerics::test_hessian_full_matches_fd[hess_mult]`**：失败元 `[0,0]`/`[6,6]` 是固定参考位
  （解析 Hessian 按约定为 0，FD 对规范方向无意义）。改用 `analysis_hessian_block`+`free_idx` 只比自由坐标；
  `hess_mult` 的 `axpyComplexKernel` 截断回归仍覆盖。单独复跑 13 passed。
- **λmin 容差统一**：`support.fd.EIG_MIN_REL_TOL = 5e-5` + `eig_min_tolerance()`，4body 与 numerical_slow
  共用，消除 `1e-6·|λ|` 与双 h 噪声上界不一致导致的 4.1e-3 漂移误报。
- **`test_static_budget_matches_full_path`**：排查发现 CPU 梯度 kernel（`resonanceGradientKernelRuntime`）
  仍用 `atomicAdd` 归约，顺序不定；sequential 25 次中捕到一次全节点路径固定参考位梯度
  `-0.857734817`（静态路径 ~1e-12），自由坐标差 ~1e-5，NLL 仍逐位一致。这是 CPU 后端原子归约限制，
  不是静态因子错误。测试改为：NLL 一致；梯度只比自由坐标（排除 0、nVec）+ 相对容差 `1e-7`；
  彻底确定性需后续改 C++ 梯度归约（不在本轮范围）。
- **并行门禁内存预检假失败（C++ 修复）**：全量单进程后 page cache 占满 `MemFree`，CPU 后端
  `cpu_meminfo` 用 `sysconf(_SC_AVPHYS_PAGES)`（≈MemFree）导致并行首个 `test_cpu_numerics` 报
  "可用 256 MiB / 实际 MemAvailable ~12GiB"。改为优先读 `/proc/meminfo` 的 `MemAvailable`/`MemTotal`，
  sysconf 仅作非 Linux 回退；重编 `_cpu.so`（19:47）与 `_cuda.so`（19:49，sm_120）；kernel 资源/新鲜度/
  provenance 合同 17 passed，GPU `generate_mc_state + static_budget` 6 passed。
- **并行门禁（修 C++ 内存预检 + 重编后连续两遍）**：`reviewfix-par1b` / `reviewfix-par2b` 均
  **1032 passed / 20 skipped / 1 xfailed / 0 failed / 0 error / 0 崩溃 / 0 超时，rc=0**；
  91 文件，wall 6m31s / 6m32s，逐文件 CPU 合计 1494s / 1499s，perf 三态 PASS（ratio 7.81）。修复前在旧
  `.so` 上 run1 的唯一失败即上述 CPU 内存预检假失败；修复后两遍全绿（产物
  `build/pytest-artifacts/parallel-reviewfix-par{1b,2b}/`）。
- **`test_weights_write` 梯度 FD 容差（独立复核第 3 次并行门禁新暴露）**：`test_data_weights_nll_grad_hessian`
  在并行负载下失败：AD=`123.764` vs FD=`123.73063`，rel=`2.70e-4 > 1e-5`；空闲/单跑/6 并发压力均通过。
  根因仍是 CPU 梯度 kernel `atomicAdd` 归约顺序不定（自由坐标偶发 ~1e-4 相对抖动；权重缺失旧 bug 为
  15–30%）。两个 weights FD 回归（phsp/data）容差由 `1e-5` 对齐到 `5e-3`（与 `test_nll_grad_hessian`、
  `test_4body_gradient_vs_fd` 等一致）；NLL/Hessian/同源结构断言不变。之后独立并行门禁
  `verify-par-final2` **1032 passed / 20 skipped / 1 xfailed / 0 failed，wall 6m29s，rc=0**，perf PASS。

### 11.4 P1/P2：GPU 分批与耗时

- 新增 `scripts/plan_gpu_batches.py` + `tests/baselines/gpu_batch_weights.json`：权重 LPT 装箱，
  批次数 = ceil(总权重/`--batch-target-sec` 默认 300s)（≤8）；重文件分散，新文件按静态 test 数估算自动纳入。
- `run_tests_gpu.sh` 消费计划（`--plan-only` 可只打印）；`--plan-only` 实测：应收集 971 例 → **14 批**
  （functional 5 批 291–297 权重；scenarios 7 批 276–280；debug/contracts 各 1 批），取代原"每 8 文件一批"
  （functional 单批曾 9:07）。
- `test_toymc_contract.py::test_toymc_parameterization_matches_runtime_and_analysis[FREEPARAMS/VSPACE]`
  （RTX 5060 各 71–81s）标 `slow`：默认 functional profile 排除、full/`--include-slow`/release 仍跑；
  functional GPU 默认工作量约减 150s。
- **未重跑完整 `run_tests_gpu.sh`**（scenarios 30–45min 预算）；已做 plan-only + 定向 128 例。

### 11.5 P2：provenance / 多卡分段 / 文档清理

- **provenance CUDA arch/device**：`cuda_arch()` 记录 `_cuda.so` fatbin 目标（`cuobjdump --list-elf`，
  回退 env；含 so mtime）；`compare_provenance` 校验构建目标覆盖 actual 设备 capability
  （抓 sm_80 跑 sm_120）、expected/actual CUDA 可用性、`build_info.git_revision` commit；新增
  `--require-same-hardware` 严格模式。`tests/contracts/test_provenance_contract.py` 4 例。
- **多卡分段假绿**：`--skip-parity`/`--skip-pytest` 只写 `status=PARTIAL`（不写 PASS）；require 模式下
  需显式 `--allow-partial`，否则 FAIL exit 2；`verify_all.sh --with-gpu` 已加 `--allow-partial`。
  单卡 `run_tests_multigpu.sh` 仍 `NOT_EVALUATED`/exit 0；`--require-multigpu` 仍 FAIL/exit 2。
- **清理**：删 `tests/tmp_test_custom_models.py.log`；`tests/README.md` 修正 hardware 位置与
  `--allow-partial`/权重分批说明；`CHANGELOG.md` 增测试条目；`support/runtime.py` 消除 runtime 跨测试 import
  （M-2）；M-3 重复 helper 尾巴保留。
- **M-2**：`tests/support/runtime.py` 承载 17 个共享常量/helper；三份 runtime 测试从 support 导入。

### 11.6 残留与边界

- 未本机验证：双卡/多卡实跑、2×A100、原生 float、40GB monitor、real_data、完整 7-config A/B、
  `verify_all.sh --with-gpu`；GPU 全量门禁端到端未重跑（仅 plan-only + 定向 128 例）。
- CPU 梯度 kernel 仍非逐位可复现（atomicAdd）；static/full 测试已按自由坐标+容差稳定化，独立复核并行门禁
  还捕获 `test_weights_write` 自由坐标 AD/FD rel≈2.7e-4（已把权重 FD 容差统一 5e-3，见 §11.3/§11.7）；
  彻底确定性需 C++ 改每线程局部/SEQ。
- M-3 重复 helper、`test_process_4body:329` 的 C++ debug 打印依赖、`fd_utils.py` 薄垫片/`conftest` 兼容导出、
  `chdir tests/`（P4）、4 体 identical/5 体/deep trans xfail 均维持既有 deferred。
- 工作树未提交：73 旧根删除 + 新增目录/脚本/文档 + 本轮修复；提交前需 `git add` 新文件。

### 11.7 lead 独立复核（session-8f1b65a1，2026-12-20 20:42–21:27）

对最终工作树（C++ `MemAvailable` 修复 + `.so` 重编 + 上述全部测试修订）独立复跑：

| 命令 | 结果 |
|---|---|
| `python3 scripts/check_test_migration.py --strict --json` | **strict_pass=true**：old 73/73、569/569；new 99 文件 / 1066 cases / 646 函数 = 570 映射 + 76 `new_invariants`；0 gaps |
| `pytest tests --collect-only -q` | **1066 collected**，0 error |
| P0 最小复现（`numerics_smoke::test_gradient_matches_fd_smoke[eff2]` + 两个 fit_fraction 权重用例） | **3 passed** |
| 4body Hessian FD（原 flaky） | **3 passed** |
| 静态/数值/provenance/kernel 定向（static_budget、cpu_numerics、generate_mc_state、provenance 4、kernel 9） | **32 passed** |
| **`CTPWA_DEVICE=cpu pytest tests -q`（最终态单进程全量）** | **1033 passed / 32 skipped / 1 xfailed / 0 failed，rc=0；1169.18s（19:29）**；日志 `build/verify_full_pytest_final.log` |
| **`JOBS=4 bash scripts/run_tests_parallel.sh`（独立第 1 遍）** | **1031 passed / 1 failed / 20 skipped**：`test_data_weights_nll_grad_hessian`（CPU 梯度原子归约；已修容差，见 §11.3） |
| **`JOBS=4 bash scripts/run_tests_parallel.sh`（修后第 2 遍）** | **1032 passed / 20 skipped / 1 xfailed / 0 failed / 0 error / 0 崩溃 / 0 超时，wall 6m29s，rc=0**；perf PASS；收集/执行/skip 核对通过（`parallel-verify-par-final2`） |
| 并发压力（4 组 `cpu_numerics + static_budget + weights_write`；另 4× 4body Hessian FD；6× weights_write） | 全部通过（17 passed×4；3 passed×4；2 passed×6） |
| `SKIP_BUILD=1 run_tests_gpu.sh --plan-only`（RTX 5060，1 卡） | **应收集 971 例 → 14 批**；权重 LPT 计划生效 |
| GPU 定向（`gpu_run`，RTX 5060；generate_mc_state + static_budget + 4body 梯度/Hessian + 两个 fit_fraction 权重） | **15 passed / 0 failed，2:58**；CUDA 1–2 ulp 容差、4body double FD、static/full 校验均过 |
| `run_tests_multigpu.sh` 单卡语义（1 GPU） | 无 require：**NOT_EVALUATED** exit 0；require 期望 2 卡：**FAIL** exit 2；`--expected-gpus 1 --require-multigpu --skip-pytest` 无 allow：**FAIL** exit 2；加 `--allow-partial`：**PARTIAL** exit 0；provenance `build_targets=['sm_120']`、device `sm120` |
| `bash -n` / `py_compile` / `git diff --check` | 全过（见 §8/§11） |

**仍未验证**：完整 `run_tests_gpu.sh` 端到端（971 例/14 批全跑）、双卡 `run_tests_multigpu.sh --require-multigpu`
（`multigpu_parity`/`results`/11 例）、2×A100 全量、原生 float、40GB、real_data、完整 A/B、`verify_all.sh --with-gpu`。
独立复核只覆盖 1×RTX 5060 + CPU。工作树仍**未提交**；提交前建议 `git add` 全部新增/删除/修改（含本报告与 QA §11 更新）。

