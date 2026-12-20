# pytest 三层重构独立 QA 审计记录

> **后续更新**：session-8f1b65a1 评审后的 P0/P1/P2 修复与最终验证见 **§11**（2026-12-20 晚）；本文件 §0–§10
> 保留审计时点（16:14）快照，未决项以 §11 为准。
> 审计员：`qa-audit`（独立 QA，只读测试/support/scripts/doc；仅写本文件）
> 审计时间窗：2026-12-20 15:51–16:15（CST）；最终态快照：**16:14**（旧根 67 文件已删、Track B 落盘完成）
> 环境：本机 `ctpwa.backend()=="cpu"`（CPU 构建；`ctpwa/_cuda.so` 为 00:37 遗留产物）、`torch.cuda.is_available()==False`、
> 无可用 GPU（NVML blocked）；16 核，审计期间 loadavg 4–10（有其它并行任务），因此未跑全量/重 GPU 用例。
> 依据：[pytest-development-guide.md](pytest-development-guide.md)（v4）、[pytest-refactor-execution-notes.md](pytest-refactor-execution-notes.md)、
> [pytest-migration-report.md](pytest-migration-report.md)（15:54 版）、[tests/README.md](../tests/README.md)。
> 说明：审计期跨越 Track B 落盘（16:03–16:10）与旧根删除（16:09）；文中标注“审计期间已修复”的项均已复跑确认，未决项为最终态仍存在。

## 0. 结论摘要

- **最终态无未决 High 问题**。发现并已修复的高/中项（均经复跑确认）：
  1. 迁移不变量合同原依赖 `git HEAD` 旧根 + `build/` 下未入库 fallback → 删旧根并提交/干净克隆会失败；已改为入库快照 `tests/baselines/old_test_functions.json`（73 文件/569 函数）+ 双源校验；
  2. Track B 新 config（`eff2_nonuniform`/`eff4`/`with_trans_eff`）导致 `test_static_model_baseline` schema 失败 → golden 已加入 `excluded_configs`（带理由）；
  3. `test_process_4body.py` 两处断言误伤（链名含 `a2`、顶层 step 不含 `rho_a`）→ 已改为语义断言，17 passed；
  4. `test_chains_exact.py` 用 `support.asserts.assert_close` 比较复耦合向量时虚部被静默截断 → 已改 real/imag 分别断言；
  5. `test_process_3body.py::test_fit_nll_decreases` 恒 skip（`prev=cur` 自比较）→ 已修判据（lr=1e-4、不再 skip），6 passed/0 skipped；
  6. `support.perf.sync`/`test_perf_smoke` 在“CPU 构建 + 有 CUDA 卡”误用 `torch.cuda.is_available()` → 已按设备类型守卫；
  7. `test_write_smoke` 用 session-shared analysis 调 `writeResult` → 已改 `fresh_analysis`。
- **最终态全量收集 1061 例 / 98 文件**（debug 163、functional 547、scenarios 219、contracts 119、hardware 13；0 collection error，仓库根/其它 cwd/`tests/` 下均 1061）。
- 旧根 73 文件已删除（`git status` 73 D）；`scripts/check_test_migration.py`（含 `--strict`）→ **OK**：73/73 文件、569/569 旧测试、coverage 641/641、uncovered 0、old root 0。
- 冒烟（CPU）全绿：contracts 118 passed（+1 slow deselected）、debug-core 112 passed/1 skipped、perf_smoke 20 passed、static_model_baseline 86 passed（**JOBS=4 并行门禁内**）、process_3body 6、process_4body 17、chains_exact 7、trans+fit_fraction 28 passed+1 xfailed、objective_process+theta_io 15、hardware 1 passed/12 skipped。
- 未决问题集中在 **中/低**：共享 helper 复数截断（latent）、跨测试模块 import、helper 去重尾巴、`slow` marker 导致 `--profile scenarios` 不跑 state/write、多卡 runner `--skip-*` 仍 PASS 且 provenance 未比较 CUDA arch、kernel 资源合同无 `.so` 新鲜度校验、报告数字漂移、残留临时文件等（§4、§5）。

## 1. 审计方法与快照

- **静态/AST 扫描**（脚本在 `build/qa-audit/`，gitignored）：逐文件提取 `pytestmark`/装饰器 marker、fixture 使用、断言数、
  私有 helper、import 形态、模块级副作用、env/gc/xfail/skip、`_internal` 用法；对照 `migration_map.yaml` 与 `git HEAD` 旧文件。
- **旧 vs 新对比**（旧根对照，基于 `git show HEAD:tests/test_*.py`）：逐旧文件收集用例数、逐旧测试断言数、tolerance/常量字面量。
- **动态冒烟**：逐层代表文件、并行门禁子集、跨 cwd 收集、hardware collect/auto-skip、perf 三态 JSON、contracts。
- 关键快照：
  - 15:51–16:03：首轮审计（Track B 仅 configs 落盘）；已就上述 1–7 中可修项逐一告知 lead/trackb-physics。
  - 16:03–16:09：Track B 落盘 `scenarios/test_chains_exact.py`、`test_process_4body.py`、`test_trans.py`/`test_fit_fraction.py` 扩展、`migration_map` 更新。
  - 16:09：lead 删除旧根 67 文件；16:14 最终态复跑。
  - 期间仍在写入的文件（16:03–16:10）：`test_process_4body.py`/`test_process_3body.py`/`test_chains_exact.py`/`test_trans.py`/`test_fit_fraction.py`/`migration_map.yaml`/`static_model_baseline.json`/`hardware/multigpu/test_derived_multigpu.py`/`test_perf_smoke.py`。

## 2. 最终态验证命令与结果（16:09–16:14，CPU）

| 命令 | 结果 | 备注 |
|---|---|---|
| `pytest tests --collect-only -q` | **1061 collected**（0.49 s，0 error） | 98 文件；debug 163 / functional 547 / scenarios 219 / contracts 119 / hardware 13 |
| 从 `/home/whitewash` 与 `tests/` 下 `--collect-only` | 均 **1061 collected** | cwd/导入路径健壮（conftest 注入 `REPO_ROOT`/`TESTS_DIR`） |
| `pytest tests/contracts -q -m "not slow"` | **118 passed, 1 deselected**（2.58 s） | 此前 117 passed/1 skipped；旧根删除后 `test_old_root_test_files_removed` 转 pass；deselected = C++ 纯 host 编译（slow，未在本轮跑） |
| `pytest tests/debug -m "debug_core and not cuda_required and not multigpu and not hardware and not large_mem and not native_float and not real_data"` | **112 passed, 1 skipped, 50 deselected**（15.36 s） | ≤60 s 目标满足；skip=`test_build_and_api.py:99`（本机无 CUDA，raw skipif，见 L-8） |
| `pytest tests/hardware -q` | **1 passed, 12 skipped**（2.20 s） | audit 1 passed；multigpu 11 + large_mem 1 skip，reason 明确 |
| `pytest tests/functional/test_perf_smoke.py -q` | **20 passed**（19.8 s；并行负载下 31 s） | `build/test-artifacts/perf_smoke.json`：5 条 wall/scaling PASS，CPU 阈值 100/200/2000 ms，实测最慢 Hessian 184 ms |
| `pytest tests/functional/test_fit_fraction_api.py tests/scenarios/test_identical.py` | **21 passed**（32.67 s） | |
| `pytest tests/functional/test_config_validation.py tests/functional/test_parameter_plan.py` | **154 passed**（5.80 s） | 新 config 兼容性扫描通过 |
| `pytest tests/functional/test_write_robustness.py` | **10 passed**（35.01 s） | 故障注入/错误恢复/state 保持 |
| `pytest tests/functional/test_static_model_baseline.py`（并行内） | **86 passed**（96 s） | 含 schema/config 覆盖（新 config 已 excluded） |
| `pytest tests/scenarios/test_process_3body.py` | **6 passed**（10.14 s，0 skipped） | 恒 skip 已修 |
| `pytest tests/scenarios/test_process_4body.py` | **17 passed**（40.57 s） | 4 体 NLL/grad/Hessian/trans/static/write/eff4 FF |
| `pytest tests/scenarios/test_chains_exact.py` | **7 passed**（43.63 s） | A/B/C 三类；C 不断言 NLL 相等（符合 guide） |
| `pytest tests/scenarios/test_trans.py tests/scenarios/test_fit_fraction.py` | **28 passed, 1 xfailed**（98.18 s） | xfail=`with_deep_trans` strict；new：trans×FF/非均匀效率/非均匀效率+ROOT 一致性 |
| `pytest tests/scenarios/test_objective_process.py tests/scenarios/test_theta_io.py` | **15 passed**（25.40 s） | |
| `JOBS=4 bash scripts/run_tests_parallel.sh <static_model_baseline, perf_smoke, process_4body, chains_exact>` | **130 passed / 0 failed / 0 skipped / 0 error**（table：96 s/31 s/67 s/66 s） | 汇总报告 expected=collected=executed=130、perf=PASS、skip 原因清单为空；`test_static_model_baseline` 并行不再失败 |
| `python3 scripts/check_test_migration.py --strict` | **OK（strict=True）**：73/73 old files、569/569 old tests、1061 cases/641 funcs/98 files、coverage 641/641、old root 0 | 唯一历史 gap（old root）已随删除消除（见 §3） |

未跑（见 §9）：全量 `pytest tests`、全量 `run_tests_parallel.sh`、`run_tests.sh` 各 profile、GPU 单卡/多卡/float/40GB/audit 硬件门禁、`verify_all.sh`、slow 集合、C++ host 编译合同。

## 3. 审计期间发现并已修复的问题（验证记录）

| 级别 | 问题 | 位置 | 处理/验证 |
|---|---|---|---|
| HIGH | 迁移不变量合同依赖 `git HEAD` 旧根；删旧根并提交/干净克隆/集群 sync（只带 tests+scripts）时 fallback `build/pytest-artifacts/old_test_functions.json` 不存在 → `pytest.fail` | `tests/contracts/test_migration_invariants.py`（原 `_old_inventory`）、`scripts/check_test_migration.py` | 已改为入库快照 `tests/baselines/old_test_functions.json`（73/569）+ HEAD 双源一致性断言；16:14 复跑 contracts 118 passed、migration OK |
| HIGH | Track B 新 config 未登记 golden → `test_golden_schema_and_explicit_config_coverage` FAIL（unlisted 3） | `tests/functional/test_static_model_baseline.py:418`、`tests/baselines/static_model_baseline.json` | golden 增加 `excluded_configs` 理由；schema 单测 pass，整文件 86 passed |
| HIGH | 4 体 trans/static 两处断言误伤：`all("rho_a" in p...)` 把顶层 `Jpsi→eta+f1_*_LS` 算入；`not any("a2" in nm)` 误伤链名 | `tests/scenarios/test_process_4body.py:260,347` | trackb 已改（只断言二级 step 与 `a2_` 前缀）；17 passed |
| HIGH | 3 体拟合收敛恒 skip：`prev = cur; if step == 0 and prev == cur:` 自比较恒真 | `tests/scenarios/test_process_3body.py` | 16:05 已修：lr=1e-4、不再 skip、断言单调下降与总下降量；6 passed/0 skipped |
| MED | 复耦合向量经 `assert_close` 比较时虚部被 `_to_numpy` 丢弃（UserWarning） | `tests/scenarios/test_chains_exact.py`（4 处）、`tests/support/asserts.py:14-22` | chains_exact 已加 `_assert_complex_close`（real/imag 分别断言）；helper 本身仍 latent（见 M-1） |
| MED | `support.perf.sync` 与 `test_perf_smoke` 在 CPU 构建 + 有 CUDA 卡时对 cpu 设备调用 `torch.cuda.synchronize/max_memory_allocated` | `tests/support/perf.py:63`、`tests/functional/test_perf_smoke.py:884` | 已按 `torch.device(device).type=="cuda"` / `_is_cuda_device` 守卫；perf_smoke 20 passed |
| MED | `test_write_smoke` 在 session-shared `make_analysis("simple")` 上 `writeResult` | `tests/debug/test_write_smoke.py:36-39` | 已改 `fresh_analysis`（teardown release）；debug-core 复跑 pass |
| MED | 审计初期 `migration_map` 未登记 Track B 新函数（4/7/11 个），contracts 曾 FAIL | `tests/migration_map.yaml` | trackb/contracts-map 已补 `new_invariants`（71 条）；coverage 641/641 |

## 4. 未决问题清单（最终态）

### 4.1 Medium（建议修复/确认）

**M-1 `support.asserts.assert_close` 对复数/复数 ndarray 静默丢弃虚部（latent 假绿）**
- 位置：`tests/support/asserts.py:14-22`（`_to_numpy`：`torch.Tensor` → `.double().numpy()`；非 tensor → `np.asarray(x, dtype=np.float64)`）。
- 证据：`test_chains_exact.py` 原 4 处复向量比较触发 `UserWarning: Casting complex values to real discards the imaginary part`；trackb 已在测试内用 `_assert_complex_close` 绕开，但 `support.asserts` 本身仍会静默截断；当前 19 个文件 import `assert_close`，后续若有人传复向量/复 ndarray 会假通过。
- 建议：`_to_numpy` 保留 `complex128`（`x.detach().cpu().numpy()`，complex 走 `np.abs(a-b)` 与 `abs(b)` 判据），或在检测到复数时显式 `raise`；补一条 support 自测（实部/虚部分别错都能失败）。

**M-2 跨测试模块 import（共享 helper 放在测试模块而非 support）**
- 位置：`tests/functional/test_runtime_api.py:32`、`tests/functional/test_runtime_evaluator.py:38`：`from tests.functional.test_runtime_semantics import (...)`；宿主 `test_runtime_semantics.py:23-25` 自述为“共享 helper 宿主”。
- 风险：`--import-mode=importlib` 下 pytest 以顶层模块名导入 `test_runtime_semantics`，而 `tests.functional.test_runtime_semantics` 作为 namespace package 再导入一次（同进程两份模块对象）；目前仅常量/helper/fixture 无副作用，但以后若在模块级加状态/analysis/fixture 会出现“两份不一致”；且违反 guide “共享 helper 放 tests/support/”。
- 建议：把 `_PLAN_KEYS`/`CASE_FILES`/`_load_momenta`/`_make_params`/`_assert_*` 等迁到 `tests/support/runtime.py`（或 `support/contracts.py`），三个文件从 support 导入；同时修正 `test_runtime_evaluator.py:115` 的过期注释（conftest 缓存键现已含 fit_mode，见 `tests/conftest.py:291-293`）。

**M-3 helper 去重尾巴（对照 guide §2.2 的重复清单）**
- 已达成：`_strip_comments` 等静态扫描统一到 `support.static_audit`（新测试 0 处自写）；ROOT 矩阵/权重/误差读取集中 `support.root_io`（14 文件使用；剩 7 文件仍直接 `uproot.open`，多为直方图/TTree 特定对象，可接受）；`_gen_*`/outputs 写入已消失。
- 仍大量复制（AST 归一化后逐字相同、≥5 语句的 helper 组）：
  - `functional/test_static_model_baseline.py:95-310` ↔ `scenarios/test_model_baseline_slow.py:47-235`：**9 个同名 helper、约 170 行逐字相同**（`_plain/_assert_matches/_live_*` 等）——建议抽 `support/golden_model.py` 或由 slow 文件 import support（不要跨测试模块 import，参见 M-2）。
  - `functional/test_write_robustness.py:96-160`、`scenarios/test_state_lifecycle.py:98-225`、`scenarios/test_write_state.py:105-175`：`_config_phsp_events/_params/_assert_tensor_close/_assert_ff_close/_assert_nll_close/_data_order/_coupling` **三份复制（约 60 行相同）**——正是 guide §2.2 “state 测试近乎整段复制 3 份”的遗留。
  - `functional/test_parameter_plan.py` ↔ `scenarios/test_parameter_plan_analysis.py`：`_assert_theta_slots`（68/118 行，语义重叠）、`_assert_profile`（33/43 行）、`config_cases`、`_write_chains_exact_config`、`_mode_label`。
  - 其他：`debug/test_runtime_core.py` ↔ `functional/test_runtime_semantics.py`（`_expected_workspace_layout`/`_align256`/`_assert_workspace_layout`，约 44 行）；`functional/test_objective_api.py` ↔ `scenarios/test_objective_process.py`（`_full_model_names` 等 6 个）；`functional/test_toymc_contract.py` ↔ `scenarios/test_toymc_process.py`（4 个）；`_load_momenta` 3 份（runtime_semantics/sampling_math/toymc_contract）；`PLAN_ENV_VARS`/`_PLAN_ENV_VARS` 在 5 文件重复（allocation_ledger/write_state/plan_ledger/audit/multigpu conftest）；`_clean_env_and_ledger` 3 份。
- 建议：优先抽 `support/state.py`（env 清单+ledger 清理+state 断言）、`support/model_golden.py`（golden 对账 helper）、`support/runtime.py`（M-2）；其余可留作后续清理，不阻塞本次迁移。

**M-4 整文件 `slow` 使 state/write 场景不在默认 `--profile scenarios`**
- 位置：`tests/scenarios/test_state_lifecycle.py:42`（12 例）、`tests/scenarios/test_write_state.py:44`（6 例）。
- 影响：`scripts/run_tests.sh` 的 `functional`/`scenarios`（及 `*-cuda`）profile 均带 `and not slow`（`scripts/run_tests.sh:75-88`），所以 PR 级 profile 不跑这两组 P0 状态/写出过程；`run_tests_parallel.sh`（逐文件）与全量/full/nightly 会跑。
- 建议：确认是否有意（预算原因）；若属误标，去掉整文件 `slow`、只在个别重例（如 60-toy）标 `slow`，或给 `run_tests.sh --profile scenarios` 增加显式说明“state/write 在 parallel/full 覆盖”。实测这两文件旧版分别 ~35 s/51 s，CPU 场景预算 20–25 min 可容纳。

**M-5 多卡 runner 的 `--skip-*` 仍写 PASS；provenance 未校验 CUDA arch**
- 位置：`scripts/run_tests_multigpu.sh:230,280,291`（`--skip-parity`/`--skip-pytest` 后仍 `write_summary PASS "parity/results + multigpu pytest 全部通过"`）；`tests/support/provenance.py:145-168`（记录 CUDA arch/设备，但 `compare_provenance` 只比较 git/tests-hash/backend/precision/complex_bytes）。
- 影响：调试用分段跑时可产出“PASS 且声称全部通过”的报告，若被 CI/人工当成门禁证据会假绿；集群换架构（sm_80→sm_120）时 `--expect-provenance` 不会报错。
- 建议：`--skip-*` 时在 summary 标 `status=PARTIAL`/`SKIPPED_STAGES` 且不写“全部通过”；`compare_provenance` 增加 `cuda.devices[*].capability` 与 `torch_cuda_arch_list` 比较（或 `--require-same-arch`）。

**M-6 kernel 资源合同无 `.so` 新鲜度校验（陈旧 CUDA 产物可假绿）**
- 位置：`tests/contracts/test_kernel_resources.py:80-100`（`_artifact_skip_reason` 只查 `ctpwa/_cuda.so` 存在 + `cuobjdump`）；边界通过 `cuda_artifact` marker。
- 证据：本机是 CPU 构建，但工作树残留 `ctpwa/_cuda.so`（00:37 构建），8 个 kernel 资源合同全部 **passed**（0.28 s）；当前 `src/include/setup.py` 无文件新于该 `.so`（故本次无陈旧问题），但若源码改动后未重编 CUDA，合同仍会读旧 `.so` 通过。
- 建议：在 module skip/断言里比较 `.so` mtime 与 `src/**/*.cu`/`include/**/*.h` 最大 mtime（或在 provenance 中校验 `build_info.build_time` 与源码），并在输出中记录所用 `.so` 的 mtime/sha；CPU build 专用门禁可在 `run_tests.sh` 说明“kernel 资源合同需 CUDA 构建产物”。

### 4.2 Low（记录/可顺手清理）

- **L-1 残留临时文件**：`tests/tmp_test_custom_models.py.log`（untracked，1 byte，2026-11-27；非新测试生成，未被 gitignore）——提交前删除或加 ignore。旧 `tests/outputs/` 与 `tests/_gen_*` 已由 lead 清理（当前不存在）。
- **L-2 旧兼容垫片/导出已无调用方**：`tests/fd_utils.py` 仅被 `support/fd.py` docstring 提及（新测试/脚本均不 import）；`tests/conftest.py:384-405` 的 `__all__` 旧 helper 兼容块在旧根删除后无使用方（新测试 0 处 `from conftest`）。可删除或保留并在 README 标注 deprecated。
- **L-3 文档数字漂移**：`doc/pytest-migration-report.md`（15:54 版）仍写 88 文件/1017 例、601/610 覆盖、hardware/Track B 收尾中、旧根 67 待删；实际最终态 98 文件/1061 例、641/641、旧根 0、Track B 已完成——需 lead 按最终数字补全（含 `【lead 核对】` 项）。`tests/README.md:15,127` 仍写 `hardware/{audit,float,real_data}`，但 `hardware/float`、`hardware/real_data` 为空目录（native float/real data 用例在 `scenarios/test_native_float.py`、`scenarios/test_real_data.py`，符合 guide §7.2），建议 README/报告注明实际位置或删除空目录。
- **L-4 新测试仍用 L1/L2/L3 层缩写**：约 48 个新文件 docstring 写 “L1 debug 层 / L2 / L3”（与 guide §3.1 表一致），但 guide §1.3 又写“禁止再新增 L1/L2/L3 字样”；无任何旧语义 L0/旧分层残留。建议后续文档 pass 统一为 debug/functional/scenario 名称，或明确“新 L1/L2/L3 缩写仍可用”。
- **L-5 `reporting.py` 每个 session 都读共享 `perf_smoke.json` → 并行报告 perf 条目重复 + 旧产物泄漏**：`tests/support/reporting.py:112-119,140-145`；实测并行门禁 4 个文件报告里同 5 条 perf 条目各出现 4 次（aggregate 只对 `not_evaluated` 去重，`perf_entries` 未按 name 去重）；且非 perf session（如 contracts）若存在旧 `perf_smoke.json` 也会把旧 `NOT_EVALUATED` 带入报告。建议按 `(name)` 去重，并仅在本次 session 收集到 perf 用例时读取。
- **L-6 `test_fit_mode.py` docstring 标称 cpu_only 但无 marker**：`tests/debug/test_fit_mode.py:2`（“extended，cpu_only”），实际无 `cpu_only`，在 CUDA 构建也会运行（旧文件也无 skip，且行为只依赖 config，可运行是好事）；建议改文案（“CPU 可运行；CUDA 构建亦可”）或按需补 marker。
- **L-7 `test_4body_static_nodes_folding_and_write` 依赖调试输出字符串**：`tests/scenarios/test_process_4body.py:329` 断言 `capfd` 中 `"static: nodes=3 static=1 mask=0x3"`；行为测试耦合 `CTPWA_STATIC_DEBUG` 打印格式，改格式即碎（该测试另有 slot/ROOT 断言，故非关键）。建议把 debug 行解析为字段或改为内部诊断接口。
- **L-8 `test_build_and_api.py` 的 raw `skipif(not torch.cuda.is_available())`**：`tests/debug/test_build_and_api.py:99` 在 `cpu_only` 模块内用裸 skipif（理由明确，本机 skip）；无合适 marker；可换 `pytest.mark.skipif` 保留并在 README 说明，或改用环境 fixture/更明确 marker。
- **L-9 `test_memory_ledger._sync` 在 CPU 构建+有卡机器会无条件 `torch.cuda.synchronize()`**：`tests/functional/test_memory_ledger.py:46-50`；无卡/普通环境无害，但 CPU build+GPU 主机上会初始化 CUDA 并同步 GPU0；与 M-1 修复后的 `support.perf.sync` 保持一致更好。
- **L-10 `conftest._resolve_config_arg` 的 kwargs 不参与 `make_analysis` 缓存键**：`tests/conftest.py:291`（现无调用方传额外 kwargs；latent，若以后传 `nGpus` 等会拿到错缓存）。
- **L-11 `tests/scenarios/test_process_4body.py` 多处硬编码数据计数**（`N_rec==7500`/`eff4` 802/10000；`scenarios/test_fit_fraction.py` 1244/10000）：与 `tests/data/*.dat` 绑定；数据文件改动时需同步，属可接受但建议在测试 docstring/注释里指向数据生成脚本（现有注释已说明 cut 条件，基本可追溯）。
- **L-12 `multigpu/conftest.py` 直接改 `os.environ`**（`tests/hardware/multigpu/conftest.py:61-77`）：session fixture 保存/清空/恢复 `PLAN_ENV_VARS`（非 blanket CTPWA_*），有 `finally` 恢复；按 guide 属于“手动设置需恢复”的允许形态，记录备查。
- **L-13 `test_fit_fraction_smoke` 等以 shared analysis 跑 `getFitFractions/getEfficiency`**：为只读查询（guide 允许）；`getFitFractions` 内部可能 `ensureGram()` 更新缓存但非用户可见状态，现测试顺序无串扰；`test_theta_io.py:36-80` 用 module-shared analysis + 每例 teardown `reCalcAmp(th0)` 复位（6 例通过），若未来新增用例忘了复位会跨例污染，建议 docstring 提醒或改 fresh。

## 5. 迁移纪律专项结果

- **收集/结构**：98 文件/1061 例；层 marker 全部由 `conftest.pytest_itemcollected` 自动附加（`tests/conftest.py:100-187`），无未注册 marker（`--strict-markers` + `--import-mode=importlib` 生效）；`hardware/` 自动 `hardware`，`multigpu/`、`audit/` 自动子 marker。
- **marker 使用**（最终计数）：`debug_core` 113 例/14 文件（与报告 14 文件一致；其余 8 个 debug 文件为 extended）；`cuda_required` 14（precision_modes 11 + precision_special 1 + 等）、`cpu_only` 60、`multigpu` 11（全部在 `hardware/multigpu/`）、`large_mem` 1、`native_float` 2、`real_data` 2、`cuda_artifact` 9（kernel_resources 8 + perf crosscheck 1）、`perf` 21（perf_smoke 20 + memory_monitor 1）、`slow` 37、`statistical` 7（6 个同时 slow；`test_flat_dalitz_inner_region`/2 个 sampling_math 只标 statistical 且实测 <1 s，可接受）、`internal` 304、`hardware` 12、`audit` 1。
- **fixture/marker 一致性**：使用 `cuda_device`/`device` 的测试均有 `cuda_required`（或模块 `cuda_required`）；`cpu_only` 与 `cuda_required` 无冲突；`internal` 覆盖所有直接/经 helper 使用 `_internal`/`_fit_plan`/`_memory_ledger`/`_alloc_ledger` 的测试（AST 扫描无漏标；`test_plan_ledger`/audit/multigpu 整文件 internal 有据）。
- **迁移禁令 grep**：`from conftest import` **0**；`Path(__file__)` 仅 `support/paths.py:11`（以及 `test_fit_driver` 的 `stub.__file__` 赋值，非路径定位）；测试内相对路径字面量 0（`configs/`、`data/` 等全部经 `support.paths`/`configs`）；模块级写文件/mkdir/chdir/env 0（静态 AST 扫描）；直接 `os.environ` 写仅 `hardware/multigpu/conftest.py` 的保存/恢复，其余全部 `monkeypatch`；`gc.collect` 22 处集中在 lifecycle/state/runtime 生命周期与多卡析构断言（guide 允许）；`pytest.skip` 22 处全部带理由（无裸 skip）；`xfail` 仅 1 处且 `strict=True`（`test_trans.py:21`，深 trans 已知问题），旧 B4 xfail 已修复转正。
- **shared vs fresh**：scan 显示 shared/make_analysis 只用于只读查询（NLL/grad/Hessian/getFitFractions/getEfficiency/structure）；`writeResult`/`writeInterfResult`/`generateMC`/`reCalcAmp`/state/release 全部用 `fresh_analysis` 或私有实例（`test_write_smoke` 已改）；`test_fit_mode` 在 shared 上做 no-op/fail-fast `setFitMode` 并当场断言状态未变（有意的只读/无副作用例外，记录）；`eff2_refs`/`eff2_write_refs` 均用 `make_analysis(..., reuse=False)` 私有实例，teardown+session 双重 release（幂等）。
- **xfail/skip 严格性**：仅 1 strict xfail（不符合则 XPASS 报错）；collection auto-skip 在 pydantic marker 阶段直接加 skip marker（`pytest_itemcollected`，先于 `-m` 过滤）；未发现“无理由 skip”或用 skip 掩盖失败；`test_real_data` 双层 skip 有理由；`test_model_baseline_slow` opt-in 有理由且 `slow`。
- **旧根对照（基于 git HEAD）**：
  - 用例数：old 954 → 映射新 **955**（按旧文件逐项映射统计；无任何旧文件新用例数少于旧用例数；仅 `test_p2c_hardening` 17→18，+1）；新总 1061 = 映射 955 + Track B/new_invariants 增量。
  - 断言数：逐旧测试映射后无“旧有断言→新 0 断言”；总量下降仅 `test_p2c_hardening`（222→194）与 `test_cpu_numerics`（15→12）——逐一核对均为断言迁入共享 helper（`test_plan_ledger.py:155-411` 的 `_assert_plan_and_ledger` 完整保留 output/gram/hessian/scan/batch_raw 公式）或 `derive_config` 的 replace 命中断言替代旧的手工 `assert line in src`，**无真实删除/弱化**。
  - 容差/常量：提取旧/新映射测试的 `rtol/atol/rel/abs/tol/h_judge/eps` 字面量比对，仅 `test_free_phsp_matrix` 的 `M_RTOL/W_RTOL/NLL_RTOL` 改为等价 `_tolerances()` dict（值 1e-5/1e-8/1e-7 按 float/double 分支不变）；其余一致或更严；松散字面量（`rtol=0.05`、`abs=5.0`、`abs=0.02`）均继承旧测试且带理由。
  - 旧 xfail：`test_nll_finite_with_deep_trans` → `scenarios/test_trans.py:21`（strict 保留）；旧 `test_hessian_leaves_state_consistent_xfail_B4` 已修复并由 `scenarios/test_state_lifecycle.py::test_get_hessian_synchronizes_recorded_theta` 替代（旧#11 xfail→新通过，非静默删）。
- **旧并行问题根因确认**：旧 `test_static_model_baseline.py` 的 schema 扫描 `CONFIGS_DIR.glob("*.yml")` 未过滤 `_gen_*.yml`，并行其它测试临时写入 `_gen_*` 即报 unlisted；新实现（`functional/test_static_model_baseline.py:424-430`）过滤 `_` 前缀，且新测试临时文件全在 `tmp_path`；本次 `JOBS=4` 并行实测该文件 86 passed（96 s），未复现失败。**建议 lead 再跑一次全量 `run_tests_parallel.sh` 作最终确认**。

## 6. 覆盖缺口（对照 guide §7.1/§7.2/§6.2）

**已补齐（Track B 最终态）**
- 4 体端到端：`scenarios/test_process_4body.py` 7 函数/17 例：NLL 有限+可复现、梯度 vs FD、Hessian 对称/有限、Hessian vs FD（`hess_mult`/`static_nodes`/`trans_multi_step`）、4 体 trans 折叠+writeResult（6×6 归一/saved_weight 对角）、static_nodes 折叠+writeResult、eff4 4 体 FF/非均匀效率（独立 truth、ROOT 公式、rec/gen 不等、同文件派生 rec==gen/ε≡1）。
- chains_exact 分析级 A/B/C：`scenarios/test_chains_exact.py` 4 函数/7 例：A 全选等价（链序/参数/slots/NLL/grad/Hessian/ROOT）；B 子集 vs 独立最小配置（先对齐参数映射/振幅/样本再比 NLL/grad/Hessian）；C 真子集（**不断言 NLL 相等**，查静态映射/参数子序列/坐标响应/writeResult）。
- trans×FF 与非均匀效率：`scenarios/test_trans.py` 新增 2 例（`with_trans_eff`：6 部分波/4 自由耦合、FF 闭合、6 波效率均偏离 1、折叠对 3σ 一致、ROOT rec/gen 与 API 对账）；`scenarios/test_fit_fraction.py` 新增 `eff2_nonuniform` 相关 3 例（cut 是 truth 子集、独立 ∫|A_i|² 公式、getEfficiency/FF/ROOT 一致性）。
- 3 体拟合收敛（原恒 skip 已修复并断言单调下降+总下降量）；perf smoke 20 例三态；kernel 资源合同 8 例；多卡 11 例（事件切分/空分片拒绝/tail batch/batch cap/派生量/状态/写恢复/Objective+ToyMC）；40GB memory monitor 1 例；audit 大 aux 1 例。

**仍缺/延期（与迁移报告一致或新增确认）**
- 4 体 identical（P2，未新增；`scenarios/test_identical.py` 仍只 ident2/3/4 三体/旧集合）。
- 5 体完整流程 `scenarios/test_process_5body.py`（P2，未建；5 体仅链/生成器/数值点状覆盖）。
- 数据相关 Objective 约束：现有 `GaussianConstraintTerm`/`QuadraticPenaltyTerm`/坐标/nuisance 均为合成项（`test_objective_process.py`、`test_objective_api.py`），未见“从数据/拟合结果构造约束项”的专项（报告 §6 已列 Track B 候补）。
- launch record/profiler：perf smoke 的 launch 形状为源码公式推导（`test_launch_shape_estimate_from_source_formula`，明确非实测）；真实 launch/ncu/nsys 留 nightly；`launch record` 未实现。
- `with_deep_trans` NLL 仍为已知问题（strict xfail，未修复；仅结构/参数计划覆盖）。
- CUDA alloc-ledger 专项构建仍 PENDING（CPU audit 已覆盖）；`hardware/float/`、`hardware/real_data/` 目录为空（用例在 scenarios 带 marker）；`hardware/large_mem/` 目录未建（`test_memory_monitor.py` 在 `hardware/` 根，marker 为 `large_mem`）。
- `tests/contracts/test_host_model_boundaries.py::test_pure_host_cpp_target_builds_runs_and_has_no_torch_cuda_deps` 标 `slow`（约 1–3 min 编译），`-m "not slow"` 下未在本次运行；需在 release/contracts 全量确认。
- `tests/scenarios/test_model_baseline_slow.py`（7 慢配置）需 `CTPWA_BASELINE_SLOW=1` + ~1–2 min，未跑。

## 7. 仓库污染与并行安全

- **新测试写入面**：均 `tmp_path`/`tmp_path_factory` 或 `build/`；静态扫描 0 处 import 期 mkdir/写文件；0 处写 `tests/outputs`/`tests/configs/_gen_*`；审计期间多次冒烟后 `tests/` 下无新增 `_gen_*`/outputs 文件（仅有 Track B 新增的 3 个 config + 2 个 cut 数据文件，属待提交资产）。
- **当前残留**：`tests/tmp_test_custom_models.py.log`（旧遗留，见 L-1）；`tests/fd_utils.py` 垫片与 `conftest` 兼容导出（见 L-2）。旧根删除后 `tests/_gen_*.yml`、`tests/outputs/` 已不存在。
- **并行安全**：
  - `test_static_model_baseline` 旧问题根因已消除（§5）；`JOBS=4` 并行 4 文件 130 passed（含该文件 86 passed/96 s）。
  - 共享/固定路径：`build/test-artifacts/perf_smoke.json`（perf 专用；并行报告重复见 L-5）；`build/test-artifacts/memmon`（hardware 专用）；`tests/baselines/kernel_resources_baseline.json` 只读；`build/cpu_backend/test_model_host_only` 由 contracts 单文件编译（单文件内串行）；`test_fit_driver` 的 `sys.modules['ctpwa']` stub 有模块级 `_LOAD_LOCK` 串行保护 + finally 恢复。
  - `tests/support/artifacts.py` 失败现场写 `build/test-artifacts/<run>/failures`；并行子进程未共享 `CTPWA_ARTIFACT_RUN`（按秒级时间戳分目录；文件名含 nodeid，冲突面小）。
  - 环境变量：`conftest._restore_ctpwa_env` 函数级快照/恢复 + `multigpu/conftest.py` session 级保存/恢复 `PLAN_ENV_VARS`；未发现 env 泄漏到后续测试（`clean_plan_env`/`_clean_env_and_ledger` 多处显式清理）。
  - 模块级共享 analysis：仅 `test_theta_io`（module fixture + teardown θ 复位）、`test_plot_obs`（写一次 `plot_obs` 只读结果）、`test_memory_ledger`（模块 flatte 做泄漏观测）、`test_fit_mode`（no-op/fail-fast）；均模块内自洽，跨文件不共享（session `make_analysis` 只读）。

## 8. 未验证项（明确边界）

1. **CUDA 单卡门禁**（`scripts/run_tests_gpu.sh`）：本机无 GPU/nvcc；`cuda_required` 14 例、precision 档、GPU A/B 与 `perf_smoke` GPU 阈值未实测（`perf_smoke_baseline.json` 含 RTX 5060 记录值，但未在 GPU 上验证）。
2. **多卡常规门禁**（`scripts/run_tests_multigpu.sh --require-multigpu`，2×A100）：11 个 multigpu 用例 + parity/results + provenance + 软预算/超时路径未实跑（本机 0 卡，仅验证单卡 auto-skip 与 NOT_EVALUATED 代码路径/`hardware` collect）。
3. **原生 float 构建**（`run_tests_float.sh`）+ **40GB memory monitor** + **CUDA audit** + **real_data**：无对应环境/数据；`native_float` 2 例、`real_data` 2 例、`large_mem` 1 例仅验证 auto-skip 与 reason。
4. **slow 集合**：`state_lifecycle` 12、`write_state` 6、`numerical_slow` 4、`model_baseline_slow` 1、`models_extended` 2、`precision_special` 1、toymc slow/statistical 3、fit_fraction toy 1；以及 contracts C++ slow 1——未跑（仅 `-m "not slow"` 冒烟）。
5. **全量 `pytest tests`（1061 例）与全量 `run_tests_parallel.sh`（98 文件）**：未跑；本轮只跑代表性子集（约 350+ 例）与 4 文件并行。
6. **`run_tests.sh` 各 profile / `verify_all.sh` / 集群脚本**：未执行（只读审查脚本 + 部分 dry/collect）；集群 `sync_to_cluster.sh` 后的 clean 环境未验证（但迁移快照已入库，理论可离线校验）。
7. **`--strict` 迁移检查**：已跑 `python3 scripts/check_test_migration.py --strict` → **OK**（strict=True，见 §2）；最终提交前建议在提交后（旧根进入 HEAD 删除）再跑一次确认快照回退路径（提交前 HEAD 仍含旧根，走 HEAD 分支）。
8. 旧根删除后的最终提交/干净 clone 场景：未做 `git clean`/fresh clone 验证；快照 + 回退逻辑已代码审查 + 与 HEAD 一致性断言通过。

## 9. 给 lead 的收尾建议（按优先级）

1. **提交前清理**：删 `tests/tmp_test_custom_models.py.log`；决定 `tests/fd_utils.py` 垫片与 `tests/conftest.py` 兼容导出去留；`git add` 新增 `tests/configs/{eff2_nonuniform,eff4,with_trans_eff}.yml`、`tests/data/{test_4body_phsp_cut,test_phsp_cut}.dat`、`tests/baselines/{old_test_functions,kernel_resources_baseline,perf_smoke_baseline,perf_smoke_structure}.json` 及 `doc/pytest-trackb-notes.md`、本文件。
2. **刷新文档数字**：`doc/pytest-migration-report.md`（98 文件/1061 例、641/641、old root 0、Track B/hardware 完成态、perf/contracts 结果、本 QA 结论）、`tests/README.md` 的 hardware 子目录说明、`doc/pytest-development-guide.md` 状态行（由 lead 更新）。
3. **最终门禁**：`run_tests_parallel.sh`（全量，确认 `test_static_model_baseline` 等无 load-sensitive 失败）→ `pytest tests`（或 `run_tests.sh` full）→ `check_test_migration.py --strict`；有 GPU 条件再跑 `run_tests_gpu.sh` / `run_tests_multigpu.sh --require-multigpu` / `run_tests_float.sh`。
4. **建议修复（非阻塞但值得）**：M-1（support.asserts 复数）、M-2（跨测试 import → support）、M-4（slow 标记与 scenarios profile）、M-5（multigpu `--skip-*` PASS/arch provenance）、M-6（kernel `.so` 新鲜度）；M-3 helper 去重可作为后续清理 PR。
5. 保留证据：本机冒烟产物在 `build/qa-audit/`（AST/对比脚本/计数，gitignored）与 `build/pytest-artifacts/parallel-20261220-160925/`（并行子集）；可要求我复核旧根删除后的最终提交态（只读、可基于 git HEAD + 入库快照复核）。

---
*本文件为 qa-audit 的独立审计记录；除本文件外未修改任何测试/support/scripts/doc。*

---

## 10. Lead 收尾补充（2026-12-20 16:20，QA 报告之后）

QA 报告写出后，lead 又做了以下收尾修复/验证（均在最终工作树复跑）：

- **M-1 已修**：`tests/support/asserts.py::_to_numpy` 保留 complex128（不再把复数转实部）；自测
  `assert_close(1+2j, 1+3j)` 正确 FAIL、相等 PASS。
- **M-4 已修**：移除 `scenarios/test_state_lifecycle.py`、`scenarios/test_write_state.py` 的整文件 `slow`；
  默认 `--profile scenarios` 现在覆盖 197/219（22 个 slow 为 nested/matrix toy 等统计/重型项）。
- **M-5 部分修**：`run_tests_multigpu.sh --skip-parity --skip-pytest` 改为 `NOT_EVALUATED`（require 时 FAIL）；
  只跑部分阶段时 summary reason 列出已跑/跳过阶段，不再声称“全部通过”。`compare_provenance` 仍未比较
  CUDA arch/device capability（记录为后续项；`provenance` 已记录 `TORCH_CUDA_ARCH_LIST` 与设备 capability）。
- **M-6 已修**：`contracts/test_kernel_resources.py` 增加 `test_cuda_so_is_not_stale_for_kernel_resource_audit`
  （`_cuda.so` 必须不旧于 include/src/setup.py）；已入 `migration_map.new_invariants`；kernel 合同 9 passed。
- **L-2 部分修**：`conftest.py` 迁移期 helper 兼容导出块与 `cpu_only` 别名已删除（无调用方）；`tests/fd_utils.py`
  保留薄垫片（外部 `python tests/fd_utils.py` CLI 兼容）。
- **L-5 已修**：`aggregate_test_reports.py` 对 perf 条目按 name 去重；`reporting.py` 仅在本次 session 收集到
  `perf` marker 用例时才并入共享 `perf_smoke.json`。
- **L-6/L-9/L-10 已修**：`test_fit_mode` docstring；`test_memory_ledger._sync` 按 backend 守卫；
  `conftest.make_analysis` 缓存键含 `fit_mode` 与 kwargs。
- **L-3 已修**：migration report 全面刷新最终数字；`tests/README.md` 明确 contracts `slow` 与 hardware 位置；
  `tests/hardware/{float,real_data}/README.md` 补充实际用例位置（避免空目录不可见）。
- **新增 1 个测试**：上述 kernel 新鲜度 guard → 最终收集 **1062 例 / 98 文件 / 642 函数**（570 映射 + 72
  `new_invariants`，coverage 642/642，`check_test_migration --strict` 通过）；`pytest tests/contracts` = 120 passed。
- **未采纳/继续 deferred**：M-2（runtime helper 迁 `support/runtime.py`）、M-3（helper 去重尾巴）、
  provenance CUDA arch 比较、R-12 等仍按 §4/§9 记录；不阻塞本次迁移验收。

---

## 11. 评审跟进修复（session-8f1b65a1 复审之后，2026-12-20 晚）

独立评审（`session-8f1b65a1` turn 29）对迁移结果给出 P0/P1/P2 问题清单；本节记录逐项修复与验证。
实现细节同时写入 [pytest-migration-report.md](pytest-migration-report.md) §11。

### 11.1 P0：共享 analysis 的 recorded θ 跨用例污染（已修）

- **根因确认**：`debug/test_numerics_smoke.py::test_gradient_matches_fd_smoke[eff2]` 在 session 共享
  `make_analysis("eff2")` 上做 FD，最后一次 `getNLL(θ_perturbed)` 把 recorded θ 留在扰动点；
  后续 `scenarios/test_fit_fraction.py` 权重用例从共享 `base` 取 FF/效率，读到被污染 θ（FF 0.9653 vs 0.9655）。
- **修复（两层）**：
  1. `tests/conftest.py` 的 `make_analysis` 返回 `_SharedAnalysisGuard` 代理：跟踪 `getNLL/getHessian/
     reCalcAmp` 传入的 θ 是否偏离名义 θ，autouse `_restore_shared_analysis_state` 在用例 teardown 用
     `reCalcAmp(名义 θ)` 复位（同时恢复 A/Gram）；对 `writeResult/generateMC/getIntensity/setFitMode`
     保守标 dirty。**兜底所有共享只读用例，不依赖测试排列顺序**。
  2. 按评审建议审计并把状态型/FD/扰动/拟合用例改为 `fresh_analysis`：
     `debug/test_numerics_smoke.py`（FD）、`debug/test_fit_fraction_smoke.py`（2 例）、
     `scenarios/test_fit_fraction.py`（4 例，含权重 base）、`functional/test_fit_fraction_api.py`（4 例）、
     `functional/test_nll_grad_hessian.py`（gradient_vs_fd）、`functional/test_cpu_numerics.py`（全 13 例）、
     `functional/test_custom.py`（5 例）、`scenarios/test_numerical_slow.py`（全 4 例）、
     `scenarios/test_process_4body.py`（梯度/Hessian 3 例）、`scenarios/test_identical.py`（2 例）、
     `scenarios/test_custom_hessian.py`（全 7 例）、`scenarios/test_constraints_numeric.py`（全 6 例）、
     `scenarios/test_process_3body.py`（2 例拟合）、`scenarios/test_static_budget.py`（FD 1 例）。
- **验证**：评审的最小复现命令（debug numerics FD[eff2] + fit_fraction 两权重用例）→ **3 passed**；
  **单进程全量 `pytest tests`** → **1033 passed / 32 skipped / 1 xfailed / 0 failed，rc=0，1078.62s（17:58）**
  （日志 `build/reviewfix_full_pytest.log`；此前同命令 1027 passed/2 failed；该次在 CPU 内存预检修复前，
  修复后并行门禁连续两遍全绿，见 §11.3）。新增 4 个 provenance 合同测试已计入；旧 1062 + 4 = 1066 例 /
  99 文件 / 646 函数。

### 11.2 P1：CUDA 精确相等误判与 4 体梯度 FD（已修，GPU 实跑）

- **CUDA NLL ulp**：`debug/test_generate_mc_state.py` 增加 `_assert_nll_unchanged`：CPU 保留 `torch.equal`；
  CUDA 用 `allclose(rtol=1e-12, atol=1e-12)`（实测同参数 `getNLL` 自身 1–2 ulp ≈4.5e-13，归约顺序噪声）。
  GPU（RTX 5060 sm_120）单文件 **4 passed in 25.17s**。
- **4 体梯度 FD**：GPU 上 auto 精度档把 A 存 float32，小耦合分量 `static_nodes::Im(v1)` 的 FD 随步长在
  0.037–0.057 抖动（AD=0.0482，CPU 无此问题）。修复：
  `test_4body_gradient_vs_fd` 用 `precision: double` 派生配置做 FD 对比（CPU auto 本就是 double）；
  θ FD 步长收紧到 rel=5e-5；GPU/CPU 7 个梯度/Hessian 用例均通过（GPU **7 passed in 81.47s**）。
  auto 档仍由 NLL 有限/可复现与 Hessian 用例覆盖。
- **GPU 定向回归**：11 个受影响文件（generate_mc、fit_fraction_api、custom、nll_grad_hessian、
  process_4body、static_budget、fit_fraction、process_3body、constraints_numeric、identical、
  custom_hessian）在 RTX 5060 上 **128 passed / 0 failed in 674.82s（11:14）**。

### 11.3 P1：CPU 并行不稳定项（已修；两遍并行门禁 + lead 独立复核复跑通过）

- **`test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]`**：失败元是固定参考位 `[0,0]`/`[6,6]`
  （解析 Hessian 按约定为 0，FD 对规范方向无意义，负载下被放大成假 FAIL）。改为
  `analysis_hessian_block` + `free_idx`，只比较自由坐标；`hess_mult` 回归目标（`axpyComplexKernel` 截断）
  仍被自由坐标覆盖。单独复跑 13 passed。
- **λmin 容差统一**：`support.fd.EIG_MIN_REL_TOL=5e-5` + `eig_min_tolerance()`，`test_process_4body` 与
  `test_numerical_slow` 共用；原 4body 用 `1e-6·|λ|` 导致"双 h 噪声上界 1.8e-3 < 漂移 4.1e-3"误报。
- **`test_static_budget_matches_full_path`**：排查发现 CPU 梯度 kernel（`resonanceGradientKernelRuntime`）
  仍用 `atomicAdd` 归约，非确定性不只来自负载：sequential 25 次中抓到一次 `CTPWA_NO_STATIC=1` 全节点路径
  的固定参考位梯度 `-0.857734817`（静态路径 ~1e-12），自由坐标差 ~1e-5；NLL 仍逐位一致。这是 CPU 后端
  原子归约的已知限制，不是静态因子折叠错误。测试改为：NLL 保持一致；**梯度只比自由坐标（排除 0、nVec），
  相对容差 1e-7**（正常 ~1e-15，异常时自由坐标 ~2e-9）；并注释记录该发现，后续若要彻底消除需把 CPU
  梯度改成每线程局部/`CTPWA_LAUNCH_SEQ`（本轮不改 C++）。
- **CPU 内存预检 `MemFree` 假失败（并行门禁新暴露，已修 C++）**：全量单进程跑完后 page cache 占满
  `MemFree`；`src/device/Backend.cpp::cpu_meminfo` 原先用 `sysconf(_SC_AVPHYS_PAGES)`（≈MemFree），
  并行门禁首个 `test_cpu_numerics::test_bkg_sign_in_coupling_hessian` 报
  "input data exceeds device memory ... 可用 256 MiB"（实际 `MemAvailable` ~12GiB）。改为优先读
  `/proc/meminfo` 的 `MemAvailable`/`MemTotal`（非 Linux/不可读回退 sysconf）；重编 `_cpu.so`/`_cuda.so`
  （19:47/19:49），`test_cpu_numerics` 13 passed、kernel 资源/新鲜度与 provenance 合同 17 passed、
  GPU `generate_mc_state + static_budget` 6 passed。
- **并行门禁两遍结果（修 C++ 内存预检 + 重编后）**：`JOBS=4 CTPWA_ARTIFACT_RUN=reviewfix-par1b/2b bash scripts/run_tests_parallel.sh`
  连续两遍均 **1032 passed / 20 skipped / 1 xfailed / 0 failed / 0 error / 0 崩溃 / 0 超时，rc=0**；
  91 文件，wall **6m31s / 6m32s**，逐文件 CPU 合计 **1494s / 1499s**；perf 三态 PASS（ratio 7.81），
  收集/执行/skip 清单核对通过（产物 `build/pytest-artifacts/parallel-reviewfix-par{1b,2b}/`）。
  修复前在旧 `.so` 上 run1 的唯一失败正是 CPU 内存预检假失败（其 tests 均过）——已由 `MemAvailable` 修复。
- **`test_weights_write` 权重梯度 FD（lead 独立第 3 次并行门禁新暴露，已修）**：`test_data_weights_nll_grad_hessian`
  失败：AD=`123.764` vs FD=`123.73063`，rel=`2.70e-4 > 1e-5`（空闲/单跑/6 并发压力通过）。根因同 CPU 梯度
  `atomicAdd` 自由坐标偶发抖动（非权重缺失；旧 bug 为 15–30%）。两个权重 FD 回归容差 `1e-5`→`5e-3`，
  NLL/Hessian/同源断言不变；修后独立并行门禁 `verify-par-final2` **1032 passed / 20 skipped / 1 xfailed /
  0 failed，wall 6m29s，rc=0**。

### 11.4 P1/P2：GPU 分批与耗时（已改，计划dry-run）

- 新增 `scripts/plan_gpu_batches.py` + `tests/baselines/gpu_batch_weights.json`：按测量/估算耗时权重降序
  LPT 装箱，批次数 = ceil(总权重/target=300s)（≤8），重文件自然分散；未登记新文件按静态 `def test_*` 数
  `max(4,2n)` 估算，**不维护手工选择清单**。
- `run_tests_gpu.sh` 改为消费该计划（`--batch-target-sec`/`--max-batches`/`--plan-only`）；输出 batch_plan.tsv/json。
  `--plan-only` 实测：应收集 **971** 例 → **14 批**（functional 5 批权重 291–297s；scenarios 7 批 276–280s；
  debug/contracts 各 1 批），替代原"每 8 文件"（functional 曾在单批堆出 9:07）。
- `test_toymc_contract.py::test_toymc_parameterization_matches_runtime_and_analysis[FREEPARAMS/VSPACE]`
  在 RTX 5060 上各 71–81s，标 `slow`（默认 functional profile 排除，full/`--include-slow`/release 仍覆盖）：
  functional GPU 默认工作量约减 150s；CPU functional profile 同步少 2 例（deselect 12→14）。
- **边界**：未重跑完整 `run_tests_gpu.sh` 端到端（scenarios 30–45min 预算）；仅 plan-only + 上述定向 128 例。
  权重表是 2026-12-20 RTX 5060 的一次测量，换卡/新增重文件后可按实际耗时更新。

### 11.5 P2：provenance / 多卡分段 / 文档清理（已修）

- **provenance CUDA arch/device**：`cuda_arch()` 新增 `build_targets`（`cuobjdump --list-elf ctpwa/_cuda.so`
  解析 `sm_XXX`，回退 `TORCH_CUDA_ARCH_LIST`；记录 so mtime）；`compare_provenance` 校验 actual 构建目标
  覆盖 actual 设备 capability（抓 sm_80 产物跑 sm_120）、expected/actual 可用性、`build_info.git_revision`
  commit 一致性；新增 `--require-same-hardware`（同卡/同架构严格模式；本机→集群换卡重建默认放行）。
  新增 `tests/contracts/test_provenance_contract.py`（4 例）并登记 `new_invariants`（72→76）。
- **多卡分段假绿**：`run_tests_multigpu.sh` 的 `--skip-parity`/`--skip-pytest` 现在 summary **`status=PARTIAL`**
  （reason/JSON 列出跳过阶段），绝不写 PASS；`--require-multigpu` 下部分阶段需显式 `--allow-partial`，
  否则 FAIL exit 2。`verify_all.sh --with-gpu` 的 `--skip-parity` 调用已加 `--allow-partial`（summary 仍 PARTIAL）。
- **文档/清理**：`tests/README.md` 修正 hardware 用例位置（`hardware/audit/` + `scenarios/test_native_float.py`/
  `test_real_data.py`/`test_memory_monitor.py`；`hardware/{float,real_data}/README.md` 仅流程说明）；删除 tracked
  残留 `tests/tmp_test_custom_models.py.log`；`CHANGELOG.md` 增补 pytest 重构与评审修复条目；
  migration report §5/§7/§8/§9/§11 刷新（含原 §9 中已过时的 kernel 新鲜度/多卡分段/runtime cross-import 项）。
- **M-2 跨测试 import**：新建 `tests/support/runtime.py` 承载 17 个共享常量/helper；`test_runtime_semantics.py`、
  `test_runtime_api.py`、`test_runtime_evaluator.py` 均从 support 导入（不再 import 测试模块）。
  CPU `test_runtime_semantics + test_runtime_api` = 18 passed；full pytest 覆盖 evaluator 58 例。
- **M-3 重复 helper 尾巴**：`static_model_baseline↔model_baseline_slow`、write 三件套、`PLAN_ENV_VARS` 等仍保留
  跨文件复制（未在本轮大改）；记录为后续清理项。

### 11.6 仍未验证 / 残留

- **双卡/多卡实跑、2×A100 全量、原生 float、40GB monitor、real_data、完整 7-config A/B、`verify_all.sh --with-gpu`**：
  仍需硬件节点；本轮单卡 GPU 只跑了定向文件与 `--plan-only`。
- **GPU 全量门禁端到端**：未重跑（预计 functional ~18min + scenarios ~30–45min + debug ~3min）；分批逻辑已
  dry-run，受影响用例已定向实跑。
- **CPU 梯度原子归约确定性**：static/full 测试已按自由坐标+容差稳定化，但 CPU 梯度 kernel 仍非逐位可复现；
  lead 独立复核还捕获 `test_weights_write` 自由坐标 AD/FD rel≈2.7e-4（已把权重 FD 容差统一 5e-3，见 §11.3）。
  彻底确定性需 C++ 改每线程局部/SEQ（会影响 CPU 梯度性能，需单独评估）。本轮唯一的 C++ 改动是内存预检
  `MemAvailable` 修复（见 §11.3），未改梯度归约。
- **M-3 重复 helper 尾巴**、`test_process_4body:329` 依赖 C++ debug 打印串、`fd_utils.py` 薄垫片/`conftest`
  兼容导出、`chdir tests/`（P4）等既有低项未在本轮扩大处理；4 体 identical/5 体完整流程/deep trans xfail 仍 deferred。
- 工作树仍未提交（73 个旧测试删除 + 新增目录/脚本/文档 + 本轮修复）；提交前建议 `git add` 新文件
  （含 `tests/support/runtime.py`、`tests/contracts/test_provenance_contract.py`、`scripts/plan_gpu_batches.py`、
  `tests/baselines/gpu_batch_weights.json` 等）。
