# tests/ 测试体系速查（三层 + 外围门禁）

设计依据：[doc/pytest-development-guide.md](../doc/pytest-development-guide.md)（v4）；
旧 73 个根目录测试文件的逐项映射与不变量：[migration_map.yaml](migration_map.yaml)；
迁移实施记录与验证结果：[doc/pytest-migration-report.md](../doc/pytest-migration-report.md)。
独立 QA 审计与未决项：[doc/pytest-qa-notes.md](../doc/pytest-qa-notes.md)；Track B 物理覆盖说明：
[doc/pytest-trackb-notes.md](../doc/pytest-trackb-notes.md)。

## 1. 目录与分层

| 目录 | 层 marker | 回答的问题 / 内容 | 运行时机 | 目标耗时 |
|---|---|---|---|---|
| `tests/debug/` | `debug` | “哪一小块坏了？”最小复现、单一故障模式；`-m debug_core` 为核心子集，其余为 extended | 每次编辑 / `-k` | core ≤60 s；extended ≤2 min |
| `tests/functional/` | `functional` | “主要功能/API 还对吗？有没有量级退化？”公共 API、数值、写出/ToyMC/Objective、错误路径、宽松 perf/kernel 健康 | 每提交 / PR / 单卡 GPU 门禁 | CPU ≤8–10 min；CUDA ≤15–20 min |
| `tests/scenarios/` | `scenario` | “3/4 体、trans、identical、chains_exact、fit fraction、state/write/plan 等过程还对吗？” | 合并前 / nightly / 发布前 | CPU ≤20–25 min；GPU 30–45 min |
| `tests/contracts/` | `contract` | 三层之外：静态源码/include/架构/公共 API 面/文档/构建合同；`cuobjdump` kernel 资源、迁移不变量 | 每次提交 / CI | 通常 <10 s（`test_host_model_boundaries` 的 C++ 编译用例标 `slow`：重编约 1–3 min，二进制新鲜时 <1 s） |
| `tests/rootio/` | —（rootio 专用；不自动加层 marker） | rootio v2 专项：C ABI、runtime loader/缓存/探针、最小 C++ helper 协议与纯 C++ harness（独立脚本/子进程；默认 helper） | rootio 改动 / 发布前 | ~90 s（93 用例） |
| `tests/hardware/` | `hardware`（子目录再加 `multigpu`/`audit`/`large_mem`） | opt-in：多卡、40GB、CUDA alloc 审计、native float、真实数据 | 对应硬件门禁 / nightly | 按硬件 |

公共设施：`tests/conftest.py`（全局 fixture / 自动层 marker / 环境快照；不放业务 helper）、
`tests/support/`（`paths`/`configs`/`params`/`root_io`/`fd`/`ledger`/`static_audit`/`asserts`/
`artifacts`/`perf`/`multigpu`/`golden`/`provenance`/`reporting`）。
资产保持在 `tests/configs/`、`tests/data/`、`tests/golden/`、`tests/baselines/`、`tests/cpu_backend/`。

rootio v2 默认走 **helper**（`CTPWA_ROOTIO_MODE` 缺省 = `helper`；in-process 仅显式 opt-in）。
`tests/conftest.py` 在 `CTPWA_ROOTIO_CACHE` 未设置时默认指向仓库内 `build/rootio_cache`
（不写可能只读的 `$HOME/.cache`；helper 日志在 `<cache>/logs/`）。

## 2. 常用命令（从仓库根执行）

```bash
# profile 入口（scripts/run_tests.sh --help 看全部）
bash scripts/run_tests.sh --no-build --profile contracts       # 合同层
bash scripts/run_tests.sh --no-build --profile debug-core     # debug 核心子集（≤60s，CPU）
bash scripts/run_tests.sh --no-build --profile debug-extended # 完整 debug（≤2min，CPU）
bash scripts/run_tests.sh --no-build --profile functional     # functional CPU（不含 slow）
bash scripts/run_tests.sh --no-build --profile scenarios      # scenarios CPU（不含 slow）
bash scripts/run_tests.sh --profile functional-cuda           # CUDA 构建 + 真卡
bash scripts/run_tests.sh --profile scenarios-cuda
bash scripts/run_tests.sh --profile perf                      # 宽松性能/kernel 健康 canary
bash scripts/run_tests.sh --profile hardware                  # hardware/ 专项（环境不满足 auto-skip）

# 并行逐文件 CPU 门禁（debug/functional/scenarios/contracts）
bash scripts/run_tests_parallel.sh
JOBS=3 bash scripts/run_tests_parallel.sh tests/debug

# 单卡 GPU 门禁（按当前卡架构重编 .so；marker/目录驱动 + 耗时权重分批 + parity/results）
bash scripts/run_tests_gpu.sh
SKIP_BUILD=1 bash scripts/run_tests_gpu.sh
GPU_INCLUDE_SLOW=1 bash scripts/run_tests_gpu.sh
bash scripts/run_tests_gpu.sh --batch-target-sec 300   # 权重分批目标（默认 300s）

# 多卡常规门禁（单卡 NOT_EVALUATED / exit 0；CI 双卡必须 --require-multigpu）
bash scripts/run_tests_multigpu.sh
bash scripts/run_tests_multigpu.sh --require-multigpu
# 分段调试（只跑部分阶段）→ summary.status=PARTIAL（不写 PASS）；require 模式
# 必须显式加 --allow-partial（例如 verify_all 已在单卡门禁跑过 parity/results）
bash scripts/run_tests_multigpu.sh --skip-build --skip-parity --allow-partial

# 原生 float .so 构建回归（会覆盖现有 _cuda.so）
bash scripts/run_tests_float.sh

# 一键验收（CPU 门禁 + 设备/分配/纯度 + A/B；--with-gpu 追加 GPU/多卡门禁）
bash scripts/verify_all.sh
bash scripts/verify_all.sh --with-gpu

# 直接 pytest（排除法；示例 = debug-core）
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/debug \
  -m "debug_core and not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data" \
  -q --tb=short

# rootio v2 专项（ABI / runtime / helper；独立于三层，~90 s；默认 helper）
python3 -m pytest tests/rootio -q

# 纯 host C++ 测试（含 test_result_writer/test_data_reader：runtime CLI → helper → bind，
# 不链 ROOT/Python/torch；writer 输出由 verify_result_writer.py 用 uproot 读回）
bash tests/cpu_backend/build_and_run.sh

# 精确定位
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/debug/test_numerics_smoke.py -x --tb=long
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/debug -k "trans or chains_exact" -q
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/debug --lf -q --durations=10
```

`--profile contracts` 默认 `-m "not slow"`（<10 s，跳过 host_model 的 C++ 重编译检查）；
需要验证 C++ host 合同时跑完整 `pytest tests/contracts -q`（重编约 1–3 min，二进制新鲜时 <1 s）。

**后端选择统一用排除法**：不标 `cpu_only`/`cuda_required` 即后端通用（用 `dev` fixture）；
CPU：`not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data`；
CUDA：`not cpu_only and not multigpu and not hardware and not large_mem and not native_float and not real_data`。
不要用 `-m gpu` 正选（会漏掉大量后端通用测试）。

## 3. marker 约定

| marker | 含义 |
|---|---|
| `debug` / `functional` / `scenario` / `contract` | 层；由 `conftest.py` 按目录自动附加 |
| `debug_core` | debug 核心子集（`debug-core` profile；其余 debug 用例即 extended） |
| `cpu_only` | 只能在 CPU 后端构建上运行（CUDA 构建自动 skip） |
| `cuda_required` | 必须 CUDA 后端 + 真实设备（CPU/无卡自动 skip） |
| `multigpu` | ≥2 张 CUDA GPU（<2 卡自动 skip；单卡环境报告为 NOT_EVALUATED） |
| `large_mem` / `native_float` / `real_data` | 40GB+ 显存 / 原生 float `.so` / 集群真实数据 |
| `cuda_artifact` | 检查 CUDA 构建产物（如 `cuobjdump`，无产物时 skip） |
| `perf` | 宽松性能/kernel 健康 canary；环境不满足记 `NOT_EVALUATED`（不算 PASS） |
| `slow` / `statistical` | 长时间 / 统计抽样断言（可被 `-m "not slow"` 过滤） |
| `internal` | 使用 `ctpwa._internal` 或私有诊断（`_fit_plan`/`_memory_ledger`/`_alloc_ledger`） |
| `hardware` / `audit` | 仅硬件门禁 / 分配审计（`hardware/` 自动附加对应子 marker） |

## 4. 失败现场与产物

- `build/pytest-artifacts/`：
  - `parallel-<run>/`：`table.txt` 逐文件表、`summary.json`（收集/执行/skip 清单）、
    `failures/*.meta.json` + `logs/*.log`（失败/超时/崩溃保留完整输出与命令/rc/backend/build_info；
    通过的文件日志删除）；
  - `gpu-<run>/`：`expected.json`（应收集清单）、`reports/*.json`（各批报告）、
    `batch_plan.tsv`/`batch_plan-*.json`（耗时权重 LPT 分批计划）、
    `summary.json`（expected/collected/executed/skipped + skip 原因 + perf 三态）、失败批完整日志；
  - `multigpu-<run>/`：`summary.json`（status=`PASS`/`FAIL`/`NOT_EVALUATED`/`TIMEOUT`/`PARTIAL`、stages、
    provenance）、`provenance.json`（含 `_cuda.so` fatbin `build_targets` 与设备 capability）、
    `stages.tsv`、每阶段日志；
  - `verify-<run>/`：`verify_all.sh` 各步日志与 A/B 产物；
  - `run_tests-<profile>.json`：`run_tests.sh` 的报告（`CTPWA_REPORT_JSON`）。
- `build/test-artifacts/`：失败上下文（见 `support/artifacts.py`）、`perf_smoke.json`（perf 三态汇总）。
- 失败时先看 `failures/` 下的完整日志与 `meta.json`；性能先看 `perf_smoke.json` 的 `status/reason`。
- 通过的文件日志会清理；**失败/超时/崩溃的日志保留**，不要手工用 `--tb=no` 或删除现场。
- GPU 分批权重表在 `tests/baselines/gpu_batch_weights.json`（新文件默认按 test 数估算自动纳入）；
  `bash scripts/run_tests_gpu.sh --plan-only` 可只打印计划不跑测试。

## 5. Triage 表：先跑 debug，再升层

| 症状 | 先跑（debug） | 仍失败时进入 |
|---|---|---|
| import / 构建 / backend / API 名字 | `test_build_and_api` | `functional/test_public_api_contract.py` |
| 配置解析 / 缺文件 / 缺粒子 | `test_config_errors` | `functional/test_config_validation.py` |
| 参数计划 / 耦合槽 / trans 折叠 | `test_structure`、`test_trans_host` | `functional/test_parameter_plan.py` |
| chains_exact 链选择 | `test_chains_exact` | `scenarios/test_chains_exact.py`、`scenarios/test_parameter_plan_analysis.py` |
| NLL / 梯度 / Hessian 数值 | `test_numerics_smoke` | `functional/test_nll_grad_hessian.py`、`scenarios/test_numerical_slow.py` |
| fit fraction / 效率 / 误差矩阵 | `test_fit_fraction_smoke` | `functional/test_fit_fraction_api.py`、`scenarios/test_fit_fraction.py` |
| writeResult / 权重 / ROOT / 故障注入 | `test_write_smoke` | `functional/test_write_robustness.py`、`scenarios/test_write_state.py` |
| fit_mode / setFitMode | `test_fit_mode` | `functional/test_parameter_plan.py` |
| runtime / evaluator / batch | `test_runtime_program`、`test_runtime_core` | `functional/test_runtime_evaluator.py`、`test_runtime_semantics.py` |
| ToyMC 状态 / seed / 生成器 | `test_generate_mc_state`、`test_mc_smoke` | `functional/test_toymc_contract.py`、`scenarios/test_toymc_process.py` |
| 释放 / 崩溃 / 状态串扰 | `test_lifecycle_ownership`、`test_analysis_isolation` | `scenarios/test_state_lifecycle.py` |
| Objective 合成项 / 公开入口 | `test_objective_synthetic` | `functional/test_objective_api.py`、`scenarios/test_objective_process.py` |
| Deep chain / 4 体 / 5 体流程 | `test_deep_chains`、`test_deep_4pi0_smoke` | `scenarios/test_process_4body.py`、`scenarios/test_models_extended.py` |
| trans × fit fraction / 非均匀效率 | `test_fit_fraction_smoke` | `scenarios/test_trans.py`、`scenarios/test_fit_fraction.py` |
| 宽松速度 / kernel 资源 / launch 结构 | —（CPU 可跑结构检查） | `functional/test_perf_smoke.py`、`contracts/test_kernel_resources.py` |
| 多卡卡数增量 / 事件切分 / batch cap | — | `tests/hardware/multigpu/` + `scripts/run_tests_multigpu.sh` |
| 40GB 显存 / CUDA alloc 审计 / float / real data | — | 用例：`tests/hardware/audit/`、`scenarios/test_native_float.py`、`scenarios/test_real_data.py`、`tests/hardware/test_memory_monitor.py`；流程/opt-in 说明：`tests/hardware/{float,real_data}/README.md`、`run_tests_float.sh`、集群 job |
| 静态架构 / 迁移完整性 | — | `tests/contracts/`（`check_test_migration.py --strict` 核对映射） |
| rootio / 去 ROOT 边界 / helper | — | `tests/rootio/`（ABI/runtime/helper）；`contracts/test_rootio_static.py`、`functional/test_rootio_e2e.py`、`test_rootio_inprocess.py`、`test_data_reader_root.py` |

## 6. 新增/迁移测试 checklist

- **位置**：放到正确层目录（`debug/`、`functional/`、`scenarios/`）；静态/AST/文档检查放 `contracts/`；
  rootio v2 专项（C ABI/runtime/helper）放 `rootio/`；硬件专项放 `hardware/`。文件名
  `test_<领域>_<主对象>.py`，docstring 首行写“层 + 抓什么 bug + 所需环境”。
- **marker**：L1 核心用例标 `debug_core`；只有确实需要时标 `cpu_only`/`cuda_required`（后端通用是默认）；
  慢/统计/内部/性能分别标 `slow`/`statistical`/`internal`/`perf`；`hardware/` 子目录自动加 marker。
- **fixture**：纯查询/重复求值用 `make_analysis`（session 共享只读；teardown 会兜底恢复
  被 FD/扰动/拟合改写的 recorded θ）；会改状态、写出、generateMC、
  故障注入、release、多实例隔离用 `fresh_analysis`（函数级新建 + teardown release）；设备用 `dev`；
  真 GPU 必需才用 `cuda_device` 并标 `cuda_required`。
- **helper**：用 `support.*`（路径 `support.paths`、配置 `support.configs`、参数 `support.params`、
  ROOT `support.root_io`、FD `support.fd`、账本 `support.ledger`、静态审计 `support.static_audit`、
  断言 `support.asserts`）；**禁止** `from conftest import ...`、`Path(__file__).parent` 相对定位、
  import 期写仓库文件。
- **临时文件**：输出/临时配置一律 `tmp_path`/`tmp_path_factory`；不写 `tests/outputs`、`tests/configs/_gen_*.yml`；
  仓库内只允许写 `build/`。
- **环境变量**：用 `monkeypatch.setenv` 或测试内恢复；不要 blanket 清空 `CTPWA_*`；只快照/恢复自己声明的变量。
- **确定性**：固定 seed；`make_params` 先在 CPU 生成再 `.to(device)`；不依赖时序/负载；并行安全。
- **失败信息**：包含 backend/device/config/seed/形状/阈值/最大误差；L1 尽量单一故障模式；
  断言可复用 `support.asserts.assert_close`。
- **xfail**：仅用于有跟踪项且 `strict=True` 的已知问题；修复时移除。新 skip 必须在门禁输出可见；
  性能环境不满足用 `NOT_EVALUATED`（test skip 且 reason 以 `NOT_EVALUATED` 开头），不要伪装 PASS。
- **迁移旧测试**：优先保留旧测试函数名；拆分/合并/改名记录到 `tests/migration_map.yaml` 与汇报；
  旧根 `tests/test_*.py` 不再保留；新增不变量写入 `new_invariants`，用
  `CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/contracts/test_migration_invariants.py -q` 与本
  `pytest tests/contracts --collect-only -q` 核对。
- **验证**：至少跑目标文件 `-q --tb=short`，并确认收集数、无 collection error、无仓库产物残留
  （`git status --short tests/`）；改动脚本时 `bash -n`；多卡/float/hardware 改动需在对应门禁实跑或明确记录未验证。
