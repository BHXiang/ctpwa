# CTPWA M1 Phase 0（G0）基线记录

> **旧测试路径/层名注记（2026-12-20）**：本文为历史归档；文中 `tests/test_*.py` 均为重构前旧根目录路径，
> 旧 L0/L1/L2（结构/数值/端到端）测试分层也已退役。现行 pytest 按三层目录组织在 `tests/debug/`、
> `tests/functional/`、`tests/scenarios/`（静态/架构合同在 `tests/contracts/`，硬件专项在 `tests/hardware/`），
> 设计见 `doc/pytest-development-guide.md`，旧→新逐项映射见 `tests/migration_map.yaml`，实施记录见
> `doc/pytest-migration-report.md`。历史数字、结论与签收边界不变。

> **公共 Python API 已精简（2026-12-19 晚；2026-12-20 设备管理器更名）**：本文档为历史归档；文中涉及的 Python 类名/调试接口
> （如 `ctpwa.DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/
> `PhaseSpaceGenerator`/`Objective`/`PhaseSpaceSource` 等）现均位于 `ctpwa._internal`（下划线
> 命名空间、**非公共 API**，仅测试/高级/调试；保留 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC` 别名）；
> 顶层公共仅 4 个小写类 `ctpwa.decayinfo`/`dev`/`analysis`/`toymc` +
> `ctpwa.backend()`/`ctpwa.build_info()`（设备管理器 2026-12-19 晚期曾名 `devicemanager`，2026-12-20 更名 `dev`；
> 旧顶层 `devicemanager` 已移除）。历史数字、结论与签收边界不变；详见 `CHANGELOG.md` 顶部条目、
> `ARCHITECTURE_REFACTOR_PLAN.md` §3.6 与 `doc/architecture-m2-phase3-4-notes.md` §11。

> **真实多卡/集群验证更新（2026-12-20；2×A100-40GB；job 1216779/1231296；`e67e767`+`c2a761a`）**：
> 2×A100-40GB（Slurm `gpupwa` 分区，`--gres=gpu:a100:2`、`--qos=pwadedicate`，CUDA sm_80；
> V100 `gpu` 分区 100+ pending 故用空闲 A100）已完成真实多卡验证：全量 pytest **888 passed /
> 65 skipped / 1 xfailed / 0 failed（1:37:27，B_RC=0；总 954）**、`multigpu_parity.py`/
> `multigpu_results.py` PASS；`e67e767` 修复 2 卡 batch API cap 断言（eff2=5000，动态派生）、
> `c2a761a` 将 parity/results 接入 `run_tests_gpu.sh` 并修 `job_validate_all.sh` 资源（16 CPU/50GB
> + `MAX_JOBS=8`）与 A100 override。**本文档历史章节中“真实多卡未跑/多卡未验证/仅 fake 2/3 卡”
> 等表述为当时时点记录，现以本条为准**（历史数字、结论与签收边界不变）。仍待：G0 大样本/
> GPU benchmark/GPU A-B、原生 float `.so`、CUDA alloc ledger、`test_memory_monitor`（40GB）、
> 统一脚本新接入的集群端到端复验；正式签收待维护者。详见 `CHANGELOG.md` 顶部条目、
> `ARCHITECTURE_REFACTOR_PLAN.md` 顶部多卡验证块与 `doc/architecture-m2-notes.md` §5.6 /
> `doc/architecture-m2-phase3-4-notes.md` §12。

> 状态：Draft（Phase 0 基线已建立；2026-12-17 夜间复核更新——历史捕获与后续 M2/CUDA 证据分开记录）
> 日期：2026-12-17（2026-12-18 复核更新）
> 分支：`refactor/model-runtime-m1`
> 对应计划：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md) §5 Phase 0 / §7
> 负责人：phase0-baseline（task-2）；接口/P1 实现由 lead 与其它 Phase 1 任务并行完成
> 范围：P0.1 / P0.4 / P0.5 / P0.6 / P0.7 / P0.8。P0.2（配置负例）与 P0.3 的新 ParameterPlan
> 接口一致性分别由 task-3（`config-failfast`）与 task-5（`phase1-verifier`）承担；本文档
> 记录与其边界及 Phase 0 侧已落地的参数一致性 golden/回归。

> **后续复核与收口（2026-12-17 夜间 ~ 12-18）**：M1 复核确认的底座修复、clean-parent
> A/B（parent `b901672` vs HEAD 的 7 配置 fingerprint、17 配置静态/打印、4 配置 ROOT）、
> CUDA 单卡验证与 GPU 小样本 benchmark 见 [doc/architecture-m1-ab.md](architecture-m1-ab.md)、
> [doc/architecture-m1-notes.md](architecture-m1-notes.md) §7 与
> [doc/architecture-m2-notes.md](architecture-m2-notes.md) §3。本文 §1/§4/§6/§7/§8/§9/§10/§11
> 保留 Phase 0 历史捕获时间线，并在对应位置补充后续状态；**G1 阻断项已关闭、验收条件已具备**
> （纯 host + clean-parent/ROOT/print A/B + CPU/GPU 最终门禁全过），**G0 仍缺大样本性能基线
> （真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20，job 1216779/1231296；见顶部注），
> G0/G1 尚未正式签收**（正式签收由维护者确认；见 §7.2/§11 与 `ARCHITECTURE_REFACTOR_PLAN.md`
> 顶部）。M2 hotfix（2026-12-18，代码/测试提交 `42a9921`）
> 后的最终门禁（CPU 794/63/1、纯 host 11975 checks、GPU 775/10/1、post-hotfix M1 A/B PASS）
> 与 benchmark 重跑覆盖见 [doc/architecture-m2-notes.md](architecture-m2-notes.md)
> §3.6/§4.3；M1 历史捕获与 A/B 归档保持不动。

---

## 1. 构建、环境与捕获时间

Phase 0 工作期间 `_cpu.so` 发生过一次重建，这里完整记录两套构建，避免以后把 B2 修正
误当成 golden 漂移：

| 用途 | `ctpwa._cpu.so` 构建信息 | 说明 |
|---|---|---|
| Phase 0 开始时的预构建基线（下游 B2 历史值来源） | `backend=cpu, precision=double, complex_bytes=16, git_revision=627bb24-dirty, build_time=2026-12-17T04:49:45Z, has_cuda=false` | 旧行为观测：B2 theta 列表与 slot 不一致（见 §4.3）。该二进制已被后续构建覆盖，其 B2 观测值仅作为历史基线记录，**不写入 golden** |
| **当前 golden 捕获构建**（M1 集成构建） | `backend=cpu, precision=double, complex_bytes=16, git_revision=b901672-dirty, build_time=2026-12-17T11:09:57Z, has_cuda=false` | 2026-12-17 19:10（本地）重建；相对 11:01:06Z 中间构建仅多 `src/io/PhaseSpace.cu` 的 ConfigParser fail-fast，golden 逐字段对比 0 差异 |
| golden 捕获时间 | `2026-12-17T11:13:04Z`（`tests/baselines/static_model_baseline.json` 内 `capture_meta.captured_at_utc`） | 34 个纳入配置全部成功捕获，无 warning |
| benchmark 捕获时间 | `2026-12-17T11:23:29Z`（`tests/baselines/benchmark_baseline_cpu.json`） | 同一构建；单进程/配置隔离 |

环境（benchmark 记录）：

- 平台：`Linux-6.18.33.1-microsoft-standard-WSL2-x86_64-with-glibc2.43`，16 logical CPU，`torch 2.12.0+cu132`，Python 3.12.13
- 后端：**CPU 后端**（`torch.cuda.is_available() == False`；`DeviceManager` 只看到 1 个 CPU 伪设备）
- `OMP_NUM_THREADS` 未显式设置；`torch.get_num_threads() = 8`

> 说明：golden 的**权威参考**是实际 `analysis` / `AmpCalc` slots、拟合参数向量、
> `getExtendedVector` 耦合映射和 `getSLVectors`/`getFreeBlockInfo`。参考字段在 M1 重构
> 前后应保持不变；`DecayInfo.resonanceParamNames()` 只在它与实际 slots 一致时才写入
> golden。当前 b901672-dirty 构建已修正 B2，全部 34 个 golden 配置的 DI theta 列表与
> slots 一致（`known_b2_divergences: []`）。

> **后续构建（2026-12-18 复核）**：上表是 Phase 0 历史捕获记录。M1 完成后 M2 轮已重建
> CPU/CUDA `_cpu.so`/`_cuda.so`；clean-parent A/B 另在独立 worktree `build/ab_parent`
> 构建 clean `b901672`（`build_time=2026-12-17T16:08:11Z`，`git_revision=b901672`）并与
> 最终 HEAD 构建对照，结果与构建信息见 [doc/architecture-m1-ab.md](architecture-m1-ab.md)
> 与 `tests/baselines/ab_m1/manifest.json`。

---

## 2. 交付物与运行命令

本任务新增/修改的文件（未修改任何生产代码、`tests/conftest.py` 或既有测试；未 git commit；表中带“复核新增/后续 M2 轮补充”标注者为 2026-12-18 追加记录）：

| 文件 | 用途 |
|---|---|
| `scripts/capture_static_model_baseline.py` | 捕获/校验静态模型 golden（`--check` 支持全量或 `--configs` 子集） |
| `tests/baselines/static_model_baseline.json` | P0.1 golden（34 配置 × FREEPARAMS；9 配置含 VSPACE；35 排除项及原因） |
| `tests/test_static_model_baseline.py` | P0.1/P0.3 回归：golden、覆盖/排除完整性、B2/Custom/约束/chains_exact+trans、耦合映射 kind、slow 配置 opt-in |
| `tests/test_state_interleaving.py` | P0.4：θ/A/Gram 交错状态、B4 strict xfail、实例隔离 |
| `tests/test_sampling_math.py` | P0.5：解析 intensity、PhaseSpaceGenerator、generateMC 权重语义、`base_weight×intensity` stub |
| `tests/baselines/benchmark_baseline.py` | P0.6 benchmark 脚本（**不进入 pytest**；按配置起子进程隔离时间/RSS） |
| `tests/baselines/benchmark_baseline_cpu.json` | P0.6 CPU 基线结果（2026-12-17T11:23:29Z） |
| `doc/architecture-m1-baseline.md` | 本文件：P0.8 xfail 规则、B1–B9 测试映射、多卡/单卡边界、行为差异/迁移项 |
| `scripts/ab_m1_capture.py` | （复核新增）单侧 A/B 捕获：DecayInfo 静态摘要/打印/ROOT 输出 |
| `scripts/ab_m1_parent_vs_head.py` | （复核新增）clean-parent `b901672` vs HEAD 驱动+比较器（fingerprint/静态/打印/ROOT 分类） |
| `tests/baselines/ab_m1/` | （复核新增，紧凑）parent/HEAD 7 配置 fingerprint、静态/打印/ROOT 比较、manifest/summary |
| `tests/baselines/benchmark_baseline_gpu_sm120.json` | （后续 M2 轮补充，**已归档并随后由 M2 hotfix 重跑覆盖**）单卡 RTX 5060 小样本 GPU benchmark（`simple`/`with_trans`/`eff2`/`ident4`；最新 captured `2026-12-18T13:49:45Z`，cuda build `50b00aa-dirty / 12:42:25Z`；M1 首次 captured `2026-12-17T17:23:08Z` / `60d3296-dirty` 仅作历史）；**非大样本/多卡 Gate** |
| `doc/architecture-m1-ab.md` | （复核新增）clean-parent A/B 详细报告：命令、构建、差异分类、未覆盖项 |

> **git 注意**：仓库 `.gitignore` 以 `*` 开头且只白名单了部分 `scripts/` 与 `tests/`；
> `doc/architecture-m1-baseline.md` 和 `scripts/capture_static_model_baseline.py` 均被忽略
> （`git check-ignore` 确认）。提交时需由 lead `git add -f` 这两个文件，或在 `.gitignore`
> 增加白名单；`tests/` 下新增文件未被忽略（正常 `git add` 即可）。

运行命令（均在仓库根目录或 `tests/` 下按注明执行）：

```bash
# 1) 捕获 golden（全部 34 配置 + VSPACE；CPU 约 1 分 45 秒）
python scripts/capture_static_model_baseline.py

# 校验 golden 漂移（全量约 1 分 45 秒；子集见下）
python scripts/capture_static_model_baseline.py --check
python scripts/capture_static_model_baseline.py --check --configs simple,custom,constraints_fix,hess_mult

# 2) 新增测试（CPU 后端，约 50 秒；含 1 个 slow 配置 opt-in skip 与 1 个 B4 strict xfail）
cd tests
PYTHONPATH=.. CTPWA_QUIET=1 python -m pytest \
    test_static_model_baseline.py test_state_interleaving.py test_sampling_math.py -q -rx

# 3) slow 配置（no_trans/with_trans/with_deep_trans/trans_multi*/trans_multi_step*）
#    的 analysis/VSPACE golden 校验（CPU 约 67 秒）
CTPWA_BASELINE_SLOW=1 PYTHONPATH=.. CTPWA_QUIET=1 python -m pytest \
    test_static_model_baseline.py -q -k slow

# 4) benchmark（CPU 默认 4 配置约 17 秒；--quick 约 6 秒；--include-heavy 加慢配置）
python tests/baselines/benchmark_baseline.py
python tests/baselines/benchmark_baseline.py --quick
python tests/baselines/benchmark_baseline.py --configs simple,eff2 --repeats 7

# 5) clean-parent A/B（复核；parent 需先在 build/ab_parent 独立构建）
git worktree add --detach build/ab_parent b901672
(cd build/ab_parent && CTPWA_BACKEND=cpu MAX_JOBS=4 python3 setup.py build_ext --inplace)
python3 scripts/ab_m1_parent_vs_head.py            # 捕获+比较+写 tests/baselines/ab_m1/
python3 scripts/ab_m1_parent_vs_head.py --reuse    # 只复用 build/ab_m1_artifacts/ 重跑比较
```

> 脚本会在 `main()` 内 `chdir` 到 `tests/`，并把仓库根目录插入 `sys.path`，避免加载
> site-packages 里的旧 ctpwa（0.3.27）。pytest 运行需 `PYTHONPATH=..`（与既有测试约定一致）。

---

## 3. P0.1 静态模型 golden 方法

### 3.1 参考字段

`tests/baselines/static_model_baseline.json`（`schema_version=1`）每个配置记录：

- **DecayInfo 静态原子**：`is_valid`、`n_amplitudes`、`n_free_params`（耦合参数数）、
  `n_chains`、`n_exact_chains`、`has_coupling_matrix`、`amplitude_names`、
  `resonance_names`、`param_names`（耦合名）、`chains`（name/topology/steps/
  intermediates/amplitude_names/counts/exactchains）、`exactchains`，以及
  `resonance_param_names`（仅当与实际 slots 一致时写入；否则为 `null` + 状态说明）。
- **analysis / AmpCalc（fit_mode=0，FREEPARAMS）**：
  `n_vector` / `n_free_theta` / `n_params`、`getParamNames()` 全量（拆出
  `coupling_param_names` 与 `theta_names`）、`getFreeResParams()` 的
  `theta_init/lower/upper`、`getSLVectors()`、`getNPolarizations()`、
  `getAmplitudeNames()`、`getLegends()`、`getFreeBlockInfo()`（**去掉 `nEv`**），以及
  `coupling_map` 参考（见 §3.3）。
- **VSPACE（fit_mode=1）**：对选定配置记录 `n_vector/n_free_theta/n_params/
  param_names/coupling_param_names/theta_names/theta_init/lower/upper/n_polarizations/
  sl_vectors/amplitude_names/legends/free_blocks（含 nEv 外全部字段）/coupling_map`。
- **事件数无关**：`getFreeBlockInfo().nEv` 随数据样本变化，不进入静态 golden；事件数、
  样本划分与性能在 `benchmark_baseline_cpu.json` 中单独记录。`tests/test_static_model_baseline.py`
  同时断言 golden 中任何位置都没有 `nEv` 字段，避免把事件数偷偷锁进静态模型。

### 3.2 `nSigma` 的当前可观测边界（已知缺口）

`getFreeBlockInfo()` 只返回 `nFree > 0` 的 block；因此 `nTheta == 0` 的配置
（`deep_4pi0`、`hess_mult`、`trans_multi`、`trans_multi_none`、`trans_multi_step`、
`trans_multi_step_none`、`ppbar_2pi0`、`interp`、`free_phsp`）不会暴露 `nSigma`。
golden 对存在自由 theta block 的配置记录 `nSigma`（`ident2=2`、`ident3=6`、`ident4=2`、
`with_trans=1` 等；`trans_multi` 无自由 theta 故其 nSigma 也不可见）；对无 free block
的配置标为 `n/a (no free block)`。
**M1 已补齐**：P1.3 `DecayInfo.profile()` 暴露全模型的 `nsigmaPerJp`/`nSigmaTotal`
（按 chain×JP，含无自由 theta 的 block）；本 golden 仍按初始捕获口径记录（不包含
`Profile` 字段），`tests/test_parameter_plan.py` 已另行断言 `Profile` 的 nSigma 计数。
`getFreeBlockInfo()` 只列有自由 theta block 的 API 限制保留到 Phase 2A 统一消费。

### 3.3 耦合映射参考与“乘法链”现状（重要设计不一致）

`getExtendedVector(v)`（自由耦合 → 扩展振幅耦合）在 golden 中记录：

- 复单位基 `e_j`（`j=0..n_free-1`）的像 `unit_basis_outputs[j]`；
- 一个确定性复探针 `probe_input[j] = (0.7 + 0.2j) + i(-0.3 + 0.1j)` 的像 `probe_output`；
- 探针输出与“按基像复线性重构”的最大残差 `linearity_residual_max`，并分类：
  - `complex_linear`：残差 ≤ 1e-9（单链/无 step 参数、trans 比值折线等）；
  - `multiplicative_chain_x_step`：残差 > 1e-9。

实测结论：当前运行时的耦合映射**不是复数线性的**——`applyCouplingMatrix` 把
chain 参数与各 step 参数按复数乘法连乘：

```
v[a] = ratio[a] * p_chain[a] * Π_{step k of a} p_step[k]      （src/parameters/Parameters.cu）
```

因此 `ls_filter`、`ident4`、`deep_4pi0`、`ppbar_2pi0`、`hess_mult`、`static_nodes`、
`with_deep_trans`、`trans_multi_step*` 均为 `multiplicative_chain_x_step`；只有
`n_step_free == 0` 的配置才是 `complex_linear`。这与计划 §1.3 / §3.3.8 中
“`CouplingMap` 第一版只支持复线性映射；非线性另立 ADR”的表述存在**接口契约张力**：

- Phase 0 处理：golden 如实记录**运行时实际**的基/探针映射与 kind，不做线性假设；
  `test_coupling_map_kind_and_linearity` 显式区分 `simple`（线性）与 `hess_mult`
  （乘法链），若运行时映射变成线性会直接失败，提示同步更新 golden/ADR。
- **M1 决策（ADR-1，见 doc/architecture-m1-notes.md）**：保留现有 FREEPARAMS
  chain×step 乘法语义不变；`CouplingMap` 显式暴露 `amp_chain/amp_chain_ratio/
  amp_step_params`，并以 `isComplexLinear()`/`kind()` 区分复线性（VSPACE 或
  `n_step_free==0`）与 `multiplicative_chain_x_step`。不提供通用非线性 DSL；
  其它非线性映射另立 ADR。运行时与 plan 给出同一组 v[a]，本 golden 的基/探针像
  可作逐值对照。

### 3.4 覆盖配置（34）

`fast` = 默认 pytest 校验 analysis（初始化 ≤ 约 4 s/配置）；`slow opt-in` = golden 已记录，
analysis 校验需 `CTPWA_BASELINE_SLOW=1`（否则默认 pytest 只校验其 DecayInfo 字段）。
`VSPACE` 列表示是否记录了 fit_mode=1 golden。

| 配置 | pytest 覆盖 | VSPACE | 链数 | nAmp | nVec | nTheta | nPolar | SL 计数 | nSigma | 耦合映射 kind |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| simple | fast | yes | 1 | 1 | 1 | 2 | 3 | [1] | 1 | complex_linear |
| custom | fast | yes | 1 | 1 | 1 | 4 | 3 | [1] | 1 | complex_linear |
| custom_q0 | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 1 | complex_linear |
| custom_bw | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 1 | complex_linear |
| constraints | fast | no | 1 | 2 | 2 | 4 | 3 | [1, 1] | 1 | complex_linear |
| constraints_fix | fast | no | 1 | 2 | 2 | 3 | 3 | [1, 1] | 1 | complex_linear |
| constraints_free | fast | no | 1 | 2 | 2 | 3 | 3 | [1, 1] | 1 | complex_linear |
| constraints_range | fast | no | 1 | 2 | 2 | 4 | 3 | [1, 1] | 1 | complex_linear |
| constraints_equal | fast | no | 1 | 2 | 2 | 3 | 3 | [1, 1] | 1 | complex_linear |
| constraints_gauss | fast | no | 1 | 2 | 2 | 4 | 3 | [1, 1] | 1 | complex_linear |
| simple_ext | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 1 | complex_linear |
| dupjp | fast | no | 1 | 2 | 2 | 2 | 3 | [1, 1] | 1 | complex_linear |
| ls_filter | fast | no | 1 | 4 | 4 | 2 | 9 | [4] | 1 | multiplicative_chain_x_step |
| ls_filter_constrained | fast | no | 1 | 1 | 1 | 2 | 9 | [1] | 1 | complex_linear |
| simple_filtered | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 1 | complex_linear |
| ident2 | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 2 | complex_linear |
| ident3 | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 6 | complex_linear |
| ident4 | fast | yes | 2 | 6 | 5 | 4 | 9 | [2, 4] | 2 | multiplicative_chain_x_step |
| deep_4pi0 | fast | yes | 2 | 8 | 2 | 0 | 9 | [2, 2, 2, 2, 0] | n/a | multiplicative_chain_x_step |
| eff | fast | no | 1 | 1 | 1 | 2 | 3 | [1] | 1 | complex_linear |
| eff2 | fast | no | 1 | 2 | 2 | 4 | 3 | [1, 1] | 1 | complex_linear |
| flatte | fast | no | 1 | 1 | 1 | 3 | 3 | [1] | 1 | complex_linear |
| interp | fast | no | 1 | 1 | 1 | 0 | 3 | [1] | n/a | complex_linear |
| ppbar_2pi0 | fast | no | 2 | 16 | 4 | 0 | 9 | [2]×8 | n/a | multiplicative_chain_x_step |
| free_phsp | fast | no | 1 | 2 | 2 | 0 | 3 | [1, 1] | n/a | complex_linear |
| hess_mult | fast | yes | 1 | 10 | 6 | 0 | 9 | [10] | n/a | multiplicative_chain_x_step |
| static_nodes | fast | no | 1 | 3 | 3 | 2 | 9 | [3] | 1 | multiplicative_chain_x_step |
| no_trans | slow opt-in | no | 3 | 6 | 6 | 4 | 3 | [1]×6 | 1 | complex_linear |
| with_trans | slow opt-in | yes | 3 | 6 | 4 | 4 | 3 | [1]×6 | 1 | complex_linear |
| with_deep_trans | slow opt-in | yes | 2 | 16 | 4 | 0 | 3 | [4]×4 | n/a | multiplicative_chain_x_step |
| trans_multi | slow opt-in | no | 3 | 6 | 2 | 0 | 3 | [1]×6 | n/a | complex_linear |
| trans_multi_none | slow opt-in | no | 3 | 6 | 6 | 0 | 3 | [1]×6 | n/a | complex_linear |
| trans_multi_step | slow opt-in | yes | 3 | 24 | 6 | 0 | 3 | [4]×6 | n/a | multiplicative_chain_x_step |
| trans_multi_step_none | slow opt-in | yes | 3 | 24 | 18 | 0 | 3 | [4]×6 | n/a | multiplicative_chain_x_step |

补充：`ls_filter` 的 `nVec=4, nAmp=4` 但仍是乘法链（1 个 chain + 3 个 step 参数，4 个 SL
组合共用 chain）；`static_nodes` 的 3 个 SL 对应 1 chain + 2 step 参数；`deep_4pi0` 有一条
链的 SL 组合数为 0（`sl_vectors=[2,2,2,2,0]`，既有的零长度表回归 config）。

### 3.5 VSPACE 基线结果

9 个配置记录了 fit_mode=1 golden：

| 配置 | FREEPARAMS nVec | VSPACE nVec | VSPACE 耦合映射 kind |
|---|---:|---:|---|
| simple | 1 | 1 | complex_linear |
| custom | 1 | 1 | complex_linear |
| ident4 | 5 | 6 | complex_linear |
| deep_4pi0 | 2 | 8 | complex_linear |
| hess_mult | 6 | 10 | complex_linear |
| with_trans | 4 | 4 | complex_linear |
| with_deep_trans | 4 | 8 | complex_linear |
| trans_multi_step | 6 | 8 | complex_linear |
| trans_multi_step_none | 18 | 24 | complex_linear |

实测不变量（capture 阶段与 `test_vspace_golden_and_physical_model_invariance` 双重检查）：

- 物理模型不变：`amplitude_names`、`sl_vectors`、`n_polarizations`、`theta_names`、
  theta init/lower/upper 在 mode 0/1 完全一致（VSPACE 只重算 CouplingMap）；
- VSPACE 映射为复线性（恒等/折叠）：`linearity_residual_max == 0`；
- `getParamNames()` 长度 = `nVector + nFreeTheta`；theta 名来自实际 slots。

### 3.6 排除配置（35）与不可用配置

`scripts/capture_static_model_baseline.py` 在运行时断言：

```
tests/configs/*.yml  ==  golden.configs  ∪  golden.excluded_configs
```

因此不存在静默遗漏。完整逐项原因见 `static_model_baseline.json` 的
`excluded_configs`；按类别归纳：

| 类别 | 配置 | 排除原因 |
|---|---|---|
| **不可用/非配置** | `custom_p33` | **UNAVAILABLE**：构造直接抛 `RuntimeError: Custom model supports at most 32 free params (F/dF path)`；作为 Custom 上限负例记录，不纳入有效配置 golden |
| | `resonance_simple` | 外部 Resonances 片段，不是完整 config（`DecayInfo.isValid()==False`，0 链）；正常外部 Resonances 路径由 `simple_ext` 覆盖 |
| 大参数/慢初始化 Custom | `custom_p17`、`custom_p32` | 17/32 参数 Custom 压力 config（`custom_p32` 仅 DecayInfo 就约 3.9 s）；静态计划由 `custom`/`custom_q0` 覆盖，排除出快速基线 |
| Custom 函数式数值对照 | `custom_bw_func`、`custom_bwr_func`、`custom_flatte_func`、`custom_q0_func` | 与内置模型的 DSL 等价性数值测试；静态 DSL 计划由 `custom`/`custom_q0` 覆盖 |
| 高极化压力 | `pol81`、`pol243`、`pol2187` | nPolar=81/243/2187，内存/初始化成本大；由 precision/polarization 相关测试覆盖 |
| 线形/多通道数值 | `flatte4`、`flatte8`、`gs` | 多通道 Flatte / GS 数值 config；静态结构由 `flatte`/`custom_bw` 覆盖；`gs` CPU 初始化约 5 s |
| 流式变体 | `free_phsp_ignored`、`free_phsp_off` | `free_phsp` 流式开关变体；流式静态基线由 `free_phsp` 覆盖 |
| 全同粒子标签交换 | `ident2_swap`、`ident3_swap`、`ident4_swap`、`ident4_phsp_swap` | 数据标签交换回归 config；由 identical-particle 测试覆盖，静态模型与 `ident2/3/4` 相同 |
| 专用 feature | `baryon_cp`、`baryon_cp_shuffle`、`chain_res_filter`、`legend_modes`、`nested_free`、`plot_obs`、`bf` + `bf_*`（10 个） | baryon CP、链/共振过滤、legends、嵌套自由参数、plot、BF 公式等专用 feature config；各有独立测试；非静态模型主契约；`nested_free` 初始化约 4 s |

> 注：`slow opt-in` 的 7 个配置（`no_trans`/`with_trans`/`with_deep_trans`/`trans_multi*`/
> `trans_multi_step*`）**不是排除**——它们在 golden 中完整记录，由默认 pytest 校验
> DecayInfo（廉价），analysis/VSPACE 校验由 `CTPWA_BASELINE_SLOW=1` 触发（CPU 约 67 s）。
> 这样默认快速测试实测约 30 s，同时不把慢配置的失败藏起来（详见 §8 的 skip 规则说明）。

### 3.7 B2 历史差异与当前状态

旧预构建（`627bb24-dirty / 04:49:45Z`）实测的 `DecayInfo.resonanceParamNames()` 与实际
AmpCalc slots 差异（历史基线，**不写入 golden**）：

| 场景（旧构建） | 旧 DecayInfo 列表 | 实际 AmpCalc slots |
|---|---|---|
| `constraints_fix`（fix_var r1_mass） | 4 个：`r1_mass, r1_width, r2_mass, r2_width` | 3 个：`r1_width, r2_mass, r2_width` |
| `constraints_free`（fix_var + free_var） | 4 个（同上） | 3 个：`r1_width, r2_mass, r2_width` |
| `constraints_equal`（var_equal r1_mass/r2_mass） | 4 个（同上） | 3 个：`r1_mass, r1_width, r2_width` |
| `no_trans` / `with_trans`（同名共振态在 trans 链重复） | 6 个：`phi1680_mass, phi1680_width, K1_1410_mass, K1_1410_width, K1_1410_mass, K1_1410_width` | 4 个：`phi1680_mass, phi1680_width, K1_1410_mass, K1_1410_width` |
| `custom.yml` 临时变体：无 `free` / `free: []` | 4 个：`custom_res_m0, w0, g0, phi` | 0 个 |
| Custom 临时变体：`free: [0, 1]` / `free: [0, 3]` | 4 个（全部） | 2 个：`m0, w0` / `m0, phi` |
| `constraints_range`、`constraints_gauss`、`custom.yml`（free `[-1]`） | 与 slots 一致（4=4） | — |

当前 b901672-dirty 构建实测：以上全部分歧已修正；`with_trans`/`no_trans` 的
`resonanceParamNames()` 为 4 个且去重；Custom 未声明/部分声明 `free` 与内置模型统一
（未声明→不拟合、`[-1]`→全自由、列表→指定下标）；`constraints_fix/free/equal` 与实际
slots 完全一致。golden 的 `known_b2_divergences` 为空，`test_b2_decayinfo_theta_matches_ampcalc_slots`
等回归保护此修正（若回退会直接失败，不需要 xfail）。

> **clean-parent A/B 复核（2026-12-18）**：在独立 worktree 构建的 clean parent `b901672`
> 实测仍呈现上表旧列表（`with_trans`/`no_trans` 6 项、`constraints_fix` 4 项、
> `constraints_equal` 4 项）；HEAD 已修正为 4/4/3/3 项，对应打印 theta 行同步变化。
> B2 只影响 `DecayInfo` 元数据/打印：parent 与 HEAD 对相同固定 seed 参数的
> `analysis.getFreeResParams()` 参数向量完全一致，`writeResult` ROOT 输出（含
> `constraints_equal`/`with_trans`）数值逐位相同。详见
> [doc/architecture-m1-ab.md](architecture-m1-ab.md)。

---

## 4. P0.4 状态交错基线（B4）

### 4.1 当前状态归属与同步路径（实测/代码核对）

| 操作 | 记录的 θ（`fit_state_.theta`，`getFitFractions` 用） | 常驻振幅 A | phsp Gram B̄ | 备注 |
|---|---|---|---|---|
| `getNLL(params)` | 更新（`params[2*n_cpl:]`） | `reComputeAmps(theta)` 更新 | **不更新** | NLL free-θ 路径用融合扫描，不依赖 B̄ |
| `getHessian(params)` | **不更新** | `reComputeAmps(theta)` 更新 | `rebuildPhspGram` 更新 | 与 `getFitFractions` 的 θ 记录脱节（见 4.2） |
| `reCalcAmp(theta)` | 更新 | 更新 | 更新 | 一致 |
| `writeResult(params, ...)` | 更新（nt>0） | 更新 | 更新 | 输出后状态一致 |
| `writeInterfResult(params, ...)` | 更新（nt>0） | 更新 | **不更新** | B̄ 仍可能停留在旧 θ；当前公开 API 无直接读 B̄ 的入口 |
| `getFitFractions(cpl)` | 使用记录的 θ（不传 θ） | — | — | 真值积分用 `currentThetaHost()`；传 `hessian=None` 时内部 `computeCouplingHessian` 使用常驻 A/B̄ |
| `generateMC` / `getIntensity` | 不改变记录 θ | 临时重建/局部 AmpCalc，不改主状态 | 不改 | 实测 NLL 前后逐位一致 |

### 4.2 已确认的混参路径（B4 strict xfail）

在 `eff2`（2 分波、4 个 θ、`phsp_truth` 与 `phsp` 同源）上实测（θ1 = 配置初值，
θ2 = 1.2×初值；`ff = getFitFractions(cpl1)[:,0]`）：

- `reCalcAmp(θ1)` / `getNLL(p1)` 后：`ff = [0.72197722, 0.27802278]`（θ1）；
- `reCalcAmp(θ2)` / `getNLL(p2)` 后：`ff = [0.99809628, 0.00190372]`（θ2）；
- `getNLL(p1) → getHessian(p2)` 后：
  - 常驻 A 与 `A(θ2)` 一致（`allclose` 为 True），与 `A(θ1)` 不一致；
  - `getFitFractions(cpl1)` 仍返回 **θ1** 的值 `[0.72197722, 0.27802278]`；
  - 即 **A/Gram 在 θ2，而份额/记录 θ 在 θ1**：API 组合返回混合参数点结果，确认 B4。
- `getHessian(p2) → getNLL(p1)` 后：A 回到 θ1、记录 θ=θ1、`ff` 为 θ1；但 **B̄ 仍停留在
  θ2**（这是静态可达风险：当前公开 Python API 没有 B̄ getter，`writeResult`/`getHessian`
  会重建 B̄，因此本环境无法通过公开 API 直接观测；需要 Phase 2B 的 FitSnapshot/版本检查
  或内部/假设备测试来覆盖）。

测试映射：

- `test_hessian_leaves_state_consistent_xfail_B4`（`strict=True`）断言一致性不变量：
  “`getNLL(p1) → getHessian(p2)` 后，常驻 A 与 `getFitFractions` 必须描述同一个 θ 点”。
  当前基线违反（A@θ2 且 FF@θ1）→ strict xfail 通过；Phase 2B 无论采用“让 getHessian
  同步记录 θ”还是“getHessian 不改变当前 θ 并恢复 A/Gram”，该不变量都会转为通过，
  strict xfail 将 XPASS 并提示移除。退出条件：G2B / P2B.5 状态协议统一后删除 xfail。
- 守卫测试（当前通过，防止回归）：
  - `test_interleaved_nll_hessian_outputs_are_reproducible`：NLL/Hessian/FF 在
    `getNLL(p1) ↔ getNLL(p2)`、`reCalcAmp(t2)`、`writeResult(p2)`、
    `writeInterfResult(p2)` 交错后与参考逐值一致；writeResult/writeInterfResult 记录
    传入 params 的 θ（基线行为，供 Phase 2B FitSnapshot 对照）；
  - `test_recalc_amp_and_nll_theta_sync`：`reCalcAmp`/`getNLL` 拥有的 θ 状态与 A/FF 一致；
  - `test_two_instances_keep_theta_state_isolated`：两个 eff2 实例交错调用不共享 θ/A/FF。
- 既有相关测试（不重复实现）：`test_theta_propagation.py`（θ 传播到真值/矩阵）、
  `test_write_leaves_state.py`（writeResult 不扰动 NLL/Hessian）、
  `test_workspace_isolation.py`（两实例 NLL/Hessian 隔离）、
  `test_matrix_errors.py::test_errors_do_not_leave_theta_perturbed`。

> **后续状态（M2 Phase 2B，G2B）**：B4 已修复——`getHessian(p2)` 成功后 A/Gram/记录 θ/FF
> 统一在 `params` 的 θ；原 strict xfail `test_hessian_leaves_state_consistent_xfail_B4`
> 已删除并转正为普通通过用例（`tests/test_state_interleaving.py`，G2B 35+1 passed）。
> 详见 `doc/architecture-m2-notes.md` §2.4 与 §7.4。

### 4.3 额外观测：`getFreeBlockInfo()` 在首次 forward 后可能多出空 block

`with_trans`（同一声明共振态 K1_1410 出现在两条 trans 折叠链）实测：

- 构造后立即调用 `getFreeBlockInfo()`：2 个 free block
  （`phi1680_*`、`K1_1410_*`）；
- 调用一次 `getNLL`（或 `getHessian`/`reCalcAmp`）之后：出现第 3 个 block
  （`cas_idx=2, site=4, slot_names=[]`，`all_params=[1.402,0.149]`，`nSL=1`，`nEv=11100`）；
- 其它测试配置（`simple`、`eff2`、`ident4`、`constraints_equal`、`ls_filter`、`static_nodes`、
  `hess_mult`、`deep_4pi0`）未观察到该变化。

golden 在构造后立即捕获 free blocks（与 `tests/test_static_model_baseline.py` 的调用顺序
一致），因此不受该现象影响；`benchmark_baseline.py` 同时记录
`free_block_slots_initial` 与 `free_block_slots_after_fit` 作为诊断。该行为是否属于
预期的延迟注册/内部 replica block 需 lead 在 P1.4/Phase 2A 确认；如果未来
`getFreeBlockInfo()` 变为严格幂等，应在 baseline 更新中说明。

**M1 复核结论**：这是既有 `AmpCalc::reComputeAmps` 中 `conjugate_broadcast_` 传播
（`cj.nFree = ow.nFree`）导致的运行期广播语义，不是 M1 引入；M1 未改它（改它会牵动
vθ/Hessian 的广播归属）。Phase 2A 拆分 `AmpProgram` 与 runtime 时再分离“逻辑 block
元数据”与“运行期广播”；在此之前调用方不应假设 `getFreeBlockInfo()` 幂等。

---

## 5. P0.5 舍选/权重数学基线

### 5.1 当前 `analysis.generateMC` 语义（实测）

- `mode="weighted"`：`PhaseSpaceGenerator.generate` 产生**平坦 dPhi** 候选（GENBOD
  accept-reject 已在内部做成等权平坦样本），权重 `weights = getIntensity(events, params)`。
  即当前 `base_weight ≡ 1`；不保留 GENBOD proposal weight。
- `mode="unweighted"`：平坦 dPhi 候选按 `u * Imax < I` 接受，等权（`weights` 为空）；
  `Imax` 自适应抬高，并对已接受事例按保存的 `u` 精确重判；`stats["acceptance"] =
  n_events / n_flat`。
- `PhaseSpaceGenerator.generate`（平坦）与 `generateWeighted`（GENBOD proposal 权重
  `w∈(0, weightMax]`）满足：平坦接受率 ≈ 加权平均权重（N=20000 时实测差约 0.002）。
- `getIntensity(momenta, params)` 是 Hermitian 二次型：
  `I(0)=0`、`I≥0`、`I(c v)=|c|²I(v)`、`I(i v)=I(v)`、平行四边形律误差 ~6e-16、θ 变化
  引起强度变化；`getIntensity` 不改变 NLL 状态（实测前后逐位一致）。

### 5.2 计划 §3.3.6 / P3.1 合同与 stub 验证

计划要求统一权重语义：

```
weighted   : w_eff = base_weight × intensity
unweighted : 接受概率 ∝ base_weight × intensity / max_weight
```

`tests/test_sampling_math.py::test_base_weight_times_intensity_semantics_stub` 用确定性
1-D toy（`x~U[0,1)`，`b(x)=1+x` 模拟 TGenPhaseSpace 等非平坦 proposal weight，
`f(x)=1+2x`）验证：

- 目标密度 ∝ b·f 时 `E[x]=12/19≈0.6316`；丢弃 b 会变成 `7/12≈0.5833`（差 ~0.048）；
- weighted 法：`w_eff=b·f`，样本均值 0.6332（误差 0.0016 < 0.02），且显著区别于
  丢弃 b 的 0.5833；
- unweighted 法：按 `b·f / max` 接受，接受率 ≈ `19/36≈0.5278`，接受样本均值 0.6321
  （误差 0.0005 < 0.02），同样可检出“漏乘 base_weight”；
- 当 `base_weight ≡ 1` 时 `w_eff = intensity`，对应当前 weighted `generateMC` 的语义。

**迁移注意（P3.1）**：当前 `generateMC(weighted)` 已经先做了平坦 dPhi 候选，因此不存在
“被丢弃的非平坦 proposal weight”；Phase 3 引入 `PhaseSpaceSource`/TGenPhaseSpace 后，
非平坦 `base_weights` 必须按上式参与 weighted/unweighted，不能退回当前的 `w=I`。
`generateMC` 兼容包装仍需保持现有语义（除非明确声明变更）。

---

## 6. P0.6 benchmark 基线（CPU）

脚本：`tests/baselines/benchmark_baseline.py`；结果：
`tests/baselines/benchmark_baseline_cpu.json`（不进入 pytest 收集）。
方法：每个配置独立子进程（隔离 RSS/时间）；参数由固定 seed 在 CPU 生成后搬到后端；
NLL/梯度重复 5 次、Hessian 3 次、FF 2 次取中位数；`writeResult` 1 次；先 warmup。
事件数来自 Data 文件行数 / `Data.order` 末态数；RSS 用 `ru_maxrss`（含 Python/torch/ROOT
约 537 MB 基线，故同时记录 delta）。

运行命令：`python tests/baselines/benchmark_baseline.py`（2026-12-17T11:23:29Z，
build `b901672-dirty / 11:09:57Z`，CPU double，WSL2 16 threads，torch 2.12.0+cu132）。

| 配置 | 事件数（phsp/data/bkg/phsp_truth） | nAmp | nPolar | nVec / nTheta | SL | nSigma | init (ms) | NLL (ms) | grad (ms) | Hess (ms) | FF (ms) | writeResult (ms) | RSS delta (MB) | estimateMemory (MB) |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 10000/1000/100/—（总 11100） | 1 | 3 | 1 / 2 | [1] | 1 | 806 | 1.41 | 1.56 | 18.2 | — | 194.4 | 314 | 4.00 |
| with_trans | 10000/1000/100/—（总 11100） | 6 | 3 | 4 / 4 | [1]×6 | 1 | 4268 | 2.84 | 3.01 | 64.0 | — | 196.4 | 334 | 9.32 |
| eff2 | 10000/1000/100/10000（总 21100） | 2 | 3 | 2 / 4 | [1, 1] | 1 | 1322 | 2.11 | 2.19 | 33.5 | 107.8 | 232.1 | 341 | 9.62 |
| ident4 | 10000/800/100/—（总 10900） | 6 | 9 | 5 / 4 | [2, 4] | 2 | 1072 | 5.32 | 5.40 | 137.3 | — | 178.1 | 361 | 18.57 |

数值快照（同 JSON）：simple NLL=1195.621163、grad L2=5896.945；with_trans NLL=302.878998、
grad L2=3004.396（H 12×12）；eff2 NLL=741.889221、grad L2=15616.606（H 8×8，FF [2,2]）；
ident4 NLL=643.435798、grad L2=4088.543（H 14×14）。

**kernel launch 配置**（当前 Python API 无直接暴露，JSON 中为按源码公式派生的估计）：

- 源码 `src/amplitude/AmpGen.cu`：`blockDim=256`；
  `gridDim = ceil(nSLCombs * nEvents / 256)`；`polMode=auto` 按 nPolar 选择
  `A256`（≤256）/`A512`（≤512）/`A1024`（≤1024）/`B16`（>1024）；
- JSON 记录的派生值（仅覆盖 Python 暴露的 free blocks）：
  - simple：`[(cas=0, nSL=1, nEv=11100, nPol=3) → grid=44, block=256, A256]`
  - with_trans：2 个 free block 各 `grid=44, block=256, A256`
  - eff2：2 个 free block 各 `grid=44, block=256, A256`
  - ident4：`[nSL=2,nEv=10900,nPol=9 → grid=86, block=256, A256]`、
    `[nSL=4,nEv=10900,nPol=9 → grid=171, block=256, A256]`
- **CUDA 限制**：CPU 后端上这些是 host 循环，没有实际 CUDA launch；完整 per-cas launch
  列表（含无自由 theta/静态 block）未通过 Python 暴露。GPU 主机上必须用 profiler/实测
  确认后，才能把 launch 配置与 GPU 时间/显存作为正式 GPU baseline。
- 观测：`with_trans` 首次 forward 后 `getFreeBlockInfo()` 多出空 slot block（见 §4.3）；
  benchmark 的 launch 估计使用 forward 前列表，并把 forward 后列表记录在
  `free_block_slots_after_fit`。
- CPU 计时受机器负载/缓存影响（同一脚本两次运行 init 可差约 20–30%，如 with_trans
  3.36 s vs 4.27 s）；仅在同一环境/host 上做前后对比，跨机器不可直接比绝对值。

**GPU 小样本 benchmark（后续 M2 轮，已归档；非大样本/多卡 Gate）**：

- 归档（**已生成并校验；2026-12-18 M2 hotfix 构建重跑覆盖**）：
  `tests/baselines/benchmark_baseline_gpu_sm120.json`
  （19,410 B；最新 `captured_at_utc=2026-12-18T13:49:45Z`；`backend=cuda`；
  `build_info={backend:cuda, precision:double, complex_bytes:16, git_revision:50b00aa-dirty,
  build_time:2026-12-18T12:42:25Z, has_cuda:true}`；环境：单卡 NVIDIA GeForce RTX 5060
  8 GB（sm_120，cc 12.0），torch 2.12.0+cu132，ROOT 6.40.02，16 CPU 线程；4 配置耗时
  19.32/38.79/27.61/21.33 s）。
  **M1 时首次归档值**：`captured_at_utc=2026-12-17T17:23:08Z`、19,388 B、cuda build
  `60d3296-dirty / 16:54:56Z`（旧 NLL 中位数 1.259/2.421/1.389/2.086 ms），已被本次重跑
  覆盖，仅作历史。此前 `build/benchmark_baseline_gpu.json`（`32803dd-dirty`, simple/eff2）
  仅为过程版本，不作最终归档。
- 方法：`tests/baselines/benchmark_baseline.py` 默认 4 配置、固定 seed 20240917、每配置独立
  子进程；`repeats_nll=5 / repeats_grad=5 / repeats_hessian=3`；采集 init/NLL/grad/Hessian/
  FF/writeResult 耗时、RSS 与 CUDA 峰值分配。
- 结果（中位数，ms；NLL 值为固定 seed 参数下的数值；**2026-12-18 M2 hotfix 构建**）：

| 配置 | 事件数 phsp/data/bkg/truth（总） | nAmp/nPolar | nVec/nTheta | init | NLL | grad | Hess | FF | writeResult | RSS delta (MB) | CUDA peak alloc (B) | NLL 值 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 10000/1000/100/—（11100） | 1/3 | 1/2 | 11781 | 1.188 | 1.529 | 21.004 | — | 207.2 | 878 | 5120 | 1195.621162 |
| with_trans | 10000/1000/100/—（11100） | 6/3 | 4/4 | 31844 | 1.257 | 1.714 | 22.763 | — | 477.0 | 1132 | 6656 | 302.878996 |
| eff2 | 10000/1000/100/10000（21100） | 2/3 | 2/4 | 16432 | 1.253 | 1.625 | 17.046 | 86.59 | 259.7 | 1144 | 9216 | 741.889220 |
| ident4 | 10000/800/100/—（10900） | 6/9 | 5/4 | 14307 | 2.046 | 3.222 | 32.391 | — | 502.9 | 1131 | 7680 | 643.435802 |

- **范围与边界**：这是**单卡小样本 GPU benchmark**，**不是大样本性能基线，也不是多卡
  Gate**；`multi_gpu_boundary={num_devices:1, backend:cuda, gpu_path_tested:true,
  multi_gpu_tested:false}`，note 已按 backend 区分（CUDA 写明 single-GPU small-sample、非
  多卡 Gate；CPU 原说明保留；结构化字段不变）。GPU `init` 含首次 JIT/module 加载（11.8–31.8 s），
  与 CPU `init`（0.8–4.3 s）不可直接比；本小样本下 NLL/grad（1.2–3.2 ms）与 CPU
  （1.4–5.4 ms）同量级，不代表大样本性能；未做 profiler 核实的完整 per-cas launch 配置与
  GPU 峰值显存/多卡注释。
- 交叉核对：同口径 GPU vs CPU benchmark（`benchmark_baseline_cpu.json`）NLL 相对差
  ≤6.8e-9（CUDA 运行期 auto→hybrid float2 A / upcast；CPU 为 double），例如 simple
  1195.62116211 vs 1195.62116286、with_trans 302.87899601 vs 302.87899807、eff2
  741.88922007 vs 741.88922052、ident4 643.43580152 vs 643.43579802。注意 `benchmark`
  的 `make_params` 与 `ab_fingerprint.py` 对 nVec>1 的随机缩放不同（benchmark 用 ×0.4 /
  (rand−0.5)×0.4，fingerprint 用 ×0.5 / (rand−0.5)×0.5），故 `with_trans` 等 benchmark
  NLL 不应直接与 fingerprint 基线值比较；simple（nVec=1）与 GPU fingerprint 基线
  `1195.621162109961` 差 4.5e-13。GPU 门禁（单卡）见 §7.2。

---

## 7. P0.7 多 GPU / 单 GPU 测试边界

### 7.1 历史边界（Phase 0 捕获时：CPU 后端，无可用 GPU）

当时环境：**CPU 后端 + 1 个伪设备**（`DeviceManager.numDevices()==1`，名称
`CPU (16 threads)`，cc=(0,0)）。因此：

- **已验证**：单设备 CPU 路径（本文件新增测试、既有 CPU host/数值测试的 CPU 可运行部分）；
- **未验证（不得宣称通过）**：
  - CUDA kernel 路径与 GPU 计时/显存（`test_mc_amplitude.py` 整体 `skipif cuda`；
    `test_float_mode.py`、`test_hessian_bwr_spec.py`、`test_memory_monitor.py` 等为
    CUDA-only skip；`conftest.device`/`device` fixture 在无卡时会 skip）；
  - 多 GPU：`getNDevices()>1`、`getPhspTensor(gpu)` 按卡读取、`resident_phsp_numpy`
    合并全卡 Gram、`multi_gpu_add_peer`、跨卡复制/归约、多卡 `estimateMemory`/
    `checkCapacity([..每卡事件数..])`、多卡下 `getHessian` 的 per-GPU 缓冲；
  - 真实多卡上才能验证：`test_ownership`/`test_workspace_isolation` 等在多卡下的行为；
    `test_efficiency`/`test_matrix_errors` 的 `getPhspTensor(g)` 多卡重建。
- 单卡环境允许做的：接口存在性、CPU/单卡语义、`estimateMemory`/`checkCapacity` 的
  host 计算（`test_structure.py` 已覆盖部分）与 fake device/失败路径注入（Phase 2C）。
- 建议 Gate 补跑：在真实多卡机器上按计划 §7.2 独立进程/批次运行 GPU 分组 + 多卡用例，
  并运行 `benchmark_baseline.py` 生成 `benchmark_baseline_cuda*.json`（含 GPU 峰值显存、
  profiler 核实的 launch 配置、多卡注释）。

### 7.2 后续 M2 轮实测（单卡 CUDA 已验；多卡后续已由 2×A100-40GB 验证，2026-12-20，见顶部注）

> 时间线：M1 Phase 0 捕获时本机无 GPU；后续 M2 轮（2026-12-17 晚间）在单张
> NVIDIA RTX 5060 8 GB（sm_120，CUDA 13.2；torch 2.12.0+cu132，ROOT 6.40.02）上完成
> CUDA 构建与 GPU 门禁。以下为**单卡**证据，不能外推为多卡覆盖。

- **已验证（单卡 CUDA）**：
  - CUDA 构建成功（RTX 5060 sm_120；含 `main.cu` 的 nvcc+pybind11 绑定兼容修复）。
    最终重建：`_cuda.so` build_time `2026-12-17T16:54:56Z`（`git_revision=60d3296-dirty`；
    常规 bash `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6`；`gpu_run` 后台构建会被 ~5 min 信号
    终止，故改用常规 bash；日志 `build/m1_foundation_cuda_build4.log`）。
  - **最终 GPU 门禁（单卡 RTX 5060，2026-12-18 收口）**：去重后 **756 passed, 10 skipped,
    1 xfailed**（不含 slow 基线 755/10/1；**M2 合并时历史记录为 717/10/1**，保留在
    m2-notes §3）：
    - 旧 6 批：269 passed, 9 skipped, 1 xfailed（b1 48+1xfail；b2 12+2skip；b3 45+3skip；
      b4 43；b5 22；b6 99+4skip，b6 含新增 `test_fit_mode` 8）；
    - M1 模型/计划批：233 passed = parameter_plan 96 + arch 10 + model_host 6 + pure_host 27
      + precheck 5 + config_validation 89（G1a 56 中 fit_mode 8 已计入旧 b6，去重不重复计）；
    - M1 基线批：92 passed, 1 skipped（sampling 6 + static 86/1）；M2 运行期批：121 passed；
      M2 状态/G2B 批：40 passed；GPU slow 7 配置：1 passed（5:16）。
    - 合计：269+233+92+121+40=755；+slow 1=756；skip 9+1=10；xfail 1。
    - **M2 hotfix 后最终门禁（2026-12-18，代码/测试提交 `42a9921`；M1 底座修复的
      781/756 记录保留为 hotfix 前历史）**：CPU 全量 `JOBS=4` → **794 passed, 63 skipped,
      0 failed, 0 errors** + 1 xfailed；纯 host **11975 checks / 0 failures**；state **611
      checks**；golden 34 configs match；单卡 GPU **775 passed, 10 skipped, 1 xfailed**
      （旧 6 批 269/9/1 + M1 模型/计划 234 + M2 运行期 126 + M2 状态/写结果 45 + device_leak
      8 + M1 基线 92/1 + slow 1；b4 在 8GB 卡上拆为 b4a 38+b4b 5，既有显存压力非 hotfix
      引入）；**post-hotfix M1 回归 PASS**（`build/m2_post_hotfix_ab/out`：fingerprint 7/7、
      静态 expected=57/unexpected=0、ROOT 4/4 逐位一致；历史 `tests/baselines/ab_m1/` 不变）。
      详见 m2-notes §3.6/§4.3。
  - GPU 7 配置 fingerprint 对 `fingerprint-baseline-gpu-sm120.json` 一致
    （NLL ≤4.5e-13、grad ≤2.7e-12、hess ≤2.5e-10，坏点数 0；lead 轮记录）；
  - GPU 小样本 benchmark **已归档并由 M2 hotfix 构建重跑覆盖**
    `tests/baselines/benchmark_baseline_gpu_sm120.json`（最新 captured
    `2026-12-18T13:49:45Z`；cuda build `50b00aa-dirty / 12:42:25Z`；M1 首次值 captured
    `2026-12-17T17:23:08Z` / `60d3296-dirty` 仅作历史；`simple`/`with_trans`/`eff2`/`ident4`；
    范围/数值/边界见 §6）。它是**小样本单卡** benchmark，不是大样本/多卡 Gate。
  - 详见 `doc/architecture-m2-notes.md` §3、`doc/architecture-m1-ab.md` §9/§11。
- **仍未验证（不得宣称通过）**：
  - **多 GPU**：真实多卡机器上的 `getNDevices()>1`、按卡 `getPhspTensor(gpu)`/合并 Gram、
    `multi_gpu_add_peer`/跨卡复制归约、多卡 `estimateMemory`/`checkCapacity`、多卡
    `getHessian` per-GPU 缓冲与多卡测试分组；本机仅 1 卡，多卡逻辑仅用 CPU harness 模拟；
  - 原生 float `.so` 构建/GPU 路径（`test_native_float` 在 double `.so` 上 skip）；
  - 大样本 GPU 性能/显存基准与 profiler 核实的完整 launch 配置；
  - `test_memory_monitor`（需 ~40 GB 级显存，按既定门禁未跑）。
- **建议 Gate 补跑**：真实多卡机器独立进程/批次运行 GPU 分组+多卡用例；大样本
  `benchmark_baseline.py`（GPU 峰值显存、profiler launch 配置、多卡注释）；原生 float `.so`。

---

## 8. P0.8 xfail / skip 规则与 B1–B9 测试映射

### 8.1 规则（遵循计划 §7.4）

- xfail 必须绑定 issue/计划条目编号，使用 **strict xfail**；修复 PR 同步移除；
- 后续阶段原则上不新增 xfail；不得用 skip/xfail 把失败伪装成全绿；
- **历史（Phase 0 捕获时）**：唯一 xfail 为
  `tests/test_state_interleaving.py::test_hessian_leaves_state_consistent_xfail_B4`
  （`strict=True`，绑定 **B4 / P2B.5**；退出条件：G2B 统一 θ/A/Gram 协议后移除）；
  唯一 skip 为 `tests/test_static_model_baseline.py::test_analysis_golden_slow_configs_opt_in`
  （`CTPWA_BASELINE_SLOW != 1` 时跳过；慢配置的 DecayInfo 仍在默认测试逐项校验，实测
  `CTPWA_BASELINE_SLOW=1` 时 1 passed，67.4 s）。
- **当前状态（2026-12-17 复核后，M2 G2B 已合并）**：
  - **B4 strict xfail 已移除并转正**：M2 Phase 2B 统一 θ/A/Gram 状态协议后，
    `getHessian(p2)` 后 A/Gram/记录 θ/FF 全部在 θ2；`test_state_interleaving.py` 中该
    不变量改为普通通过用例（B4 修复）。原 xfail 不再存在。
  - **当前唯一 xfail**：`tests/test_numerical.py::test_nll_finite_with_deep_trans`
    （既有 `with_deep_trans` NLL 恒 1e30，非 M1 引入；不属 G0/G1 交付范围，保持 strict
    xfail 跟踪）。
  - **skip**：CUDA-only/双卡/原生 float 构建专属用例与 slow opt-in
    （`test_analysis_golden_slow_configs_opt_in`，需 `CTPWA_BASELINE_SLOW=1`）等；M2 全量
    CPU 为 `743 passed, 63 skipped, 1 xfailed`（M2 历史记录）；**最终重建后 CPU 全量**为
    `781 passed, 63 skipped, 0 failed, 0 errors` + 1 xfailed（既有 `with_deep_trans`，不计入
    passed；单跑 CPU `test_numerical` 37 passed/1 xfailed）；skip 为 GPU-only/双卡/原生
    float 构建与 slow opt-in，无已知失败被跳过（`test_native_float` 在 double `.so` 上 skip
    属构建档位差异）。
  - 所有其它已知行为（B2 历史差异、B4 混参历史、nSigma 暴露缺口、耦合映射乘法链）均有
    对应测试/记录；未用 skip/xfail 掩盖失败。

### 8.2 B1–B9 与测试映射

| 编号 | 基线事实 | Phase 0 证据 / 测试映射 | 状态 / 后续 |
|---|---|---|---|
| B1 | DecayInfo 与 analysis 两套物理语义展开 | golden 交叉校验：`nAmplitudes==len(amplitude_names)==analysis nAmp`、`chain counts` 求和、`sum(sl_vectors)`、block nSL 对应、`paramNames` 与 coupling 名一致；`test_static_model_baseline.py` 全部通过；`test_parameter_plan.py`（task-5）覆盖 plan vs slots | 基线已锁定；P1.2/P2A 单一模型展开后应由同一组测试继续通过 |
| B2 | DecayInfo theta 列表与 slots 不一致（Custom/fix_var/var_equal/trans 重复） | §3.7 历史表 + 当前实测；`test_b2_decayinfo_theta_matches_ampcalc_slots`、`test_custom_free_declarations_follow_uniform_free_semantics`、`test_constraints_slots_and_bounds_baseline`、`test_chains_exact_with_trans_preserves_parameter_plan`；golden `cross_checks.decayinfo_theta_matches_ampcalc_slots` 全 True；慢配置由 opt-in 测试覆盖；clean-parent A/B 确认 parent 旧列表 vs HEAD 修正（§3.7） | 已修正；回归测试守护；不锁旧错误值 |
| B3 | A/phsp/SL 分配各自算尺寸；cudaMemGetInfo 失败被记为 0/回退总显存 | CPU 可测部分：`test_structure.py` 的 `estimateMemory`/`checkCapacity`；benchmark 记录 `estimateMemory`/`checkCapacity`；golden 记录 sl_vectors/nSL/nSigma；GPU 单卡小样本 benchmark 归档（§6） | 真实多卡/GPU 查询失败/fake backend 容量账本仍需补跑（P2C）；已补单卡小样本与 GPU 门禁，不等于多卡验证 |
| B4 | θ/A/Gram 同步散落；交错 API 可能混合参数点 | §4 实测；M1 基线 `test_state_interleaving.py`（strict xfail B4 + 3 守卫）；**M2 G2B 已修复并转正**（`test_hessian_synchronizes_theta_B4` + Gram 陈旧/写结果回归，见 m2-notes §2.4；最终重建后 GPU G2 批 40 passed） | 已修复（M2 Phase 2B）；strict xfail 已移除；原 G0 记录作为历史保留 |
| B5 | ConfigParser YAML 异常只 warning；isValid 只看粒子表 | 由 task-3 `config-failfast` 的 `tests/test_config_validation.py` 覆盖（P0.2）；本机探测当前构建：`DecayInfo(missing).isValid()==False` + `errors()`；`analysis(missing)` 抛 RuntimeError；缺失 data 文件：DI valid、analysis 抛 RuntimeError（见 §9）；A/B 确认 parent/HEAD 均对有效配置 `isValid==true`，`example` 为 M1 严格校验+恢复（§9） | 接口/测试已落地；`example` K1_1410 为有意迁移（见 §9） |
| B6 | ToyMC 编排虽解耦但入口仍只有 analysis.generateMC；getIntensity 每次临时构建 AmpCalc；固定 PhaseSpaceGenerator | `tests/test_sampling_math.py`：生成器/权重/加权与无权重语义、`getIntensity` 不扰动 NLL、base_weight×intensity stub；`test_toymc_state.py`（既有）；`test_get_intensity_isolated`（GPU-first 既有） | 当前语义已锁定；独立 ToyMC/PhaseSpaceSource 在 Phase 3，需保留 proposal weight 与 RNG 状态（P3.1） |
| B7 | ResultBuilder/PhspGramBuild 反向 include Analysis.h | 由 task-4 `include-cleanup` 完成（新头 `AppSupport.h`/`PhspStreaming.h`）；边界测试 `tests/test_architecture_boundaries.py`（task-5） | 已完成（非本任务写域）；Phase 0 未重复实现 |
| B8 | 静态模型围绕 LS；缺策略/映射/目标接口 | Phase 0 已记录静态模型与耦合映射基线（Basis/Probe/kind、theta slots/bounds）；Objective/策略在 Phase 4/后续 ADR | 基线就绪；P1/P2 接口扩展时对照 golden |
| B9 | fit_mode FREEPARAMS/VSPACE 改变参数化但非 DecayInfo 静态输入 | §3.5 VSPACE golden（9 配置）+ `test_vspace_golden_and_physical_model_invariance` + `test_chains_exact_with_trans_preserves_parameter_plan`；task-5 `test_parameter_plan.py` 覆盖 plan(VSPACE)；A/B 复核 HEAD `parameterPlan(0/1)` 自洽（VSPACE 仅换耦合名、theta/profile 不变） | 基线已锁定；P1.3 显式 ParameterPlan 后保持一致；`setFitMode` 构造后异模式显式报错（M1 小修，见 §9） |

INV 对应：INV-01/INV-02 → §3/§4 的 golden+一致性测试；INV-04 → §4 状态测试；
INV-06 → task-3 负例测试；INV-09 → task-4/task-5 边界测试；INV-10 → 本 baseline 与既有全量
测试；INV-03/05/07/08 主要在 Phase 2/3 建立对应运行时/执行计划测试，本 Phase 0 记录
`getFreeBlockInfo`/`getSLVectors`/`estimateMemory` 与模型静态计数作为后续对照。

---

## 9. 行为差异 / 迁移项（M1 集成构建 vs 旧 04:49 预构建；2026-12-18 复核补充）

本节按 lead 的集成说明与本机探测整理；旧行为以 04:49 构建为准。第 1–7 项为 M1 集成
（`b901672-dirty` vs 旧 04:49）；第 8–10 项为 2026-12-18 复核补充（clean-parent `b901672`
vs HEAD + 小修）。

1. **B2 修正**：`DecayInfo.resonanceParamNames()` 现返回与 AmpCalc 实际 slots 一致的
   free theta 名（含 fix_var/free_var/var_equal/Custom 部分 free/trans 去重）。依赖旧
   错误列表长度/顺序的脚本/诊断需要更新（例如旧 `with_trans` 列表有 6 项、现在 4 项）。
2. **新增模型/参数接口**：`DecayInfo.parameterPlan(...)`、`DecayInfo.errors()`、
   `DecayInfo.profile()`、`ParameterizationSpec`、`ParameterPlan`/`CouplingMap`/
   `ThetaBindings` 等；旧 `DecayInfo`/`analysis` 入口保留。
3. **配置/数据 fail-fast**：
   - `analysis` 对无效 config/model 抛 `RuntimeError`（带 `errors` 明细），不再返回
     `isValid()==False` 的“半初始化对象”；
   - `DecayInfo` 仍可构造无效对象（`isValid()==False`，`errors()` 给出原因），供 host-only
     诊断/打印；
   - `Initialize` 对 `Data.order`/`data`/`phsp`/`bkg` 缺失 fail-fast（空文件仍允许）；
     实测缺失 data 文件：`DecayInfo` 可构造（模型不读数据），`analysis` 抛
     `RuntimeError: analysis: cannot open data file ...`；
   - 显式外部文件（Resonances、`Constraints.chains`/`chains_exact` 等）缺失/非法亦
     fail-fast；未声明的可选节点允许缺失。
   - 迁移：检查调用方是否依赖“无效 config 返回对象”或“缺失 data 文件静默继续”的行为；
     相关负例测试由 task-3 `tests/test_config_validation.py` 覆盖。
4. **空数据文件仍允许**（lead 明确）；只有缺失/非法显式节点失败。
5. **`getFreeBlockInfo()` 首次 forward 后多出空 slot block（with_trans）**（§4.3）：
   依赖 free block 数量/顺序的脚本需注意调用时机；后续确认是否为预期内部 block。
6. **耦合映射仍为乘法链**（§3.3）：已按 M1 ADR-1 解决——`CouplingMap` 显式暴露
   chain×step 结构并以 `isComplexLinear()/kind()` 区分；本 golden 提供逐值对照基准。
7. **`nSigma` 暴露范围**（§3.2）：已由 `DecayInfo.profile().nsigmaPerJp/nSigmaTotal`
   补齐全模型计数；`getFreeBlockInfo()` 的 free-block-only 限制仍在。
8. **`analysis.setFitMode` 语义变化（M1 底座修复，有意 API fail-fast）**：
   - fit_mode 由构造期 `ParameterPlan` 固定；`setFitMode(mode)` 传入与构造期相同的模式为
     no-op，传入不同模式或非法值显式抛 `RuntimeError`；`getFitMode()` 始终返回冻结值；
   - 旧行为：打印 warning，把 `getFitMode()` 改成新值，但 `getNVector()/getParamNames()`/
     实际参数化仍是旧模式（"看起来改了、实际没改"的不一致状态）；
   - 迁移：需要 VSPACE 请在构造时用 `ctpwa.analysis(config, 1)`；依赖旧 warning-only
     行为的调用方需处理 `RuntimeError`。对应测试 `tests/test_fit_mode.py` 已更新。
9. **显存预检改用 `ParameterPlan`（M1 底座修复）**：`FitAllocationAdapter` 新增
   `planCasKeep`（`include/app/FitAllocationAdapter.h:192`），依据 `ParameterPlan` 的
   blocks/free_params/theta slots/var_equal ghosts/conjugate broadcasts 判定每 chain×JP 的
   early static SL 保留量并校验映射（不一致抛错）；无 `fix_var` 配置结果与旧一致，
   `fix_var` 全固定后保留量按 plan 减少（旧规则会多算）。`MemoryLayout` 尺寸公式未变，
   仍遵循“不低估”原则并保留 `PHASE 2B TEMPORARY` 标记。
10. **clean-parent `b901672` vs HEAD 的 A/B 复核（2026-12-18）**：
    - 7 配置 fingerprint、4 配置 ROOT 输出（`writeResult` 与 `saved_weight` 树）**逐值一致**
      （ROOT 数值逐位相同，max|Δ|=0）；17 配置静态/打印仅存在预期差异：B2 theta 修正、
      `print(3)` 末尾新增 `Theta params` 段、`example` K1_1410 恢复；**未发现非预期回归**；
    - `example/config.yml` 的 `K1_1410` 物理确认：`J^P=1^-`、`[1.414, 0.232]` 为
      K*(1410)-like 态（非 `1^+` K1(1400)），`K1_1410` 为兼容保留的历史命名；parent 上该
      定义被注释导致 `R_Keta` 链被静默丢弃（waves=0、amps 3→5，并打印 `未匹配到任何链`
      警告），HEAD 恢复定义后链/振幅生效（M1 起未知共振态为配置错误 fail-fast）；
    - 报告与归档：[doc/architecture-m1-ab.md](architecture-m1-ab.md)、`tests/baselines/ab_m1/`。
11. **最终门禁与 G1/G0 状态（2026-12-18 收口）**：
    - 最终构建：CPU `60d3296-dirty / 16:34:18Z`、CUDA `60d3296-dirty / 16:54:56Z`（先构建后
      提交，源码树=最终提交树）。
    - CPU 全量 `JOBS=5 bash scripts/run_tests_parallel.sh` → **781 passed, 63 skipped,
      0 failed, 0 errors** + 1 xfailed（既有 `with_deep_trans`，不计入 passed）；CPU slow 7
      配置 1 passed（1:47）；C++ host：纯 host 5940 checks / 0 failures、state 539 checks、
      `build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；golden `--check`
      34 configs match。
    - GPU（单卡 RTX 5060）：**756 passed, 10 skipped, 1 xfailed**（含 slow 1；不含 slow
      755/10/1；分解见 §7.2）；M2 历史 717/10/1 保留。
    - **G1 阻断项已关闭、验收条件已具备**（纯 host + clean-parent/ROOT/print A/B + CPU/单卡
      GPU 门禁全过）；**G0 仍缺大样本性能基线（真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，
      2026-12-20，job 1216779/1231296；见顶部注），G0/G1 尚未正式签收**（正式签收由维护者
      确认）。
    - **M2 hotfix 后最终状态（2026-12-18，代码/测试提交 `42a9921`；M1 历史记录保留）**：
      CPU 全量 `JOBS=4` **794 passed, 63 skipped, 0 failed, 0 errors** + 1 xfailed；纯 host
      **11975 checks / 0 failures**；state **611 checks**；`build_and_run.sh` 全量 rc=0；
      golden 34 configs match；单卡 GPU **775 passed, 10 skipped, 1 xfailed**；**post-hotfix
      M1 回归 PASS**（fingerprint 7/7、静态 expected=57/unexpected=0、ROOT 4/4 逐位一致；
      `build/m2_post_hotfix_ab/out`）；GPU benchmark 重跑覆盖（§6）。G2A/G2B 阻断项已修、
      最终门禁通过；**正式签收由维护者确认；Phase 2C 未完成**。详见 m2-notes §3.6/§4.3。

---

## 10. 未决问题与下一步

1. **CouplingMap 线性 vs 运行时乘法链**（§3.3）：已按 ADR-1 确定为“显式 chain×step
   乘积结构 + `isComplexLinear()/kind()`”；若后续引入其它非线性映射，另立 ADR，golden
   的 basis/probe/kind 可直接作为 A/B 对照。
2. **B4 状态协议（P2B.5/G2B）**：**已在 M2 Phase 2B 修复**——`getHessian` 成功后 A/Gram/
   记录 θ/FF 统一在 `params` 的 θ；原 strict xfail 已移除并转正（G2B 验证见
   `doc/architecture-m2-notes.md` §2.4）。B̄ 陈旧路径由 `ensureGram`/FitSnapshot 版本协议
   与 G2B 回归覆盖；本项保留为历史记录。
3. **`getFreeBlockInfo()` 稳定性**（§4.3）：确认 with_trans 的额外空 slot block 是否为
   预期内部注册；若是 bug，修后在 `tests/test_static_model_baseline.py` 加“构造后/forward
   后 block 列表一致”的断言；若预期，更新 baseline 说明。M1 复核结论是既有
   `conjugate_broadcast_` 运行期广播语义（§4.3），M2 Phase 2B 未改公开
   `getFreeBlockInfo()` 行为；调用方仍不应假设 forward 前后幂等，稳定化随 2C/后续处理。
4. **nSigma 暴露**：P1.3 Profile / P2A RuntimeSpec 应提供无自由 theta block 的 nSigma；
   已由 `DecayInfo.profile().nsigmaPerJp/nSigmaTotal` 补齐全模型计数；`getFreeBlockInfo()`
   的 free-block-only 限制仍保留（M1 未扩大该 API 范围）。
5. **GPU / 多卡 baseline**：**单卡 CUDA 已在 M2 轮补跑**（RTX 5060 8 GB / sm_120：
   GPU 门禁 M2 合并时 717 passed/10 skipped/1 xfailed、M2 hotfix 后最终 775/10/1；GPU 7 配置
   fingerprint 一致）；单卡小样本 GPU benchmark **已归档并由 M2 hotfix 构建重跑覆盖**
   `tests/baselines/benchmark_baseline_gpu_sm120.json`（最新 captured `2026-12-18T13:49:45Z`；
   cuda build `50b00aa-dirty / 12:42:25Z`；M1 首次 captured `2026-12-17T17:23:08Z` /
   `60d3296-dirty` 仅作历史；4 配置；NLL 值与旧 benchmark 一致；见 §6/§7.2 与 m2-notes
   §3.6/§4.3）。**仍未完成**：
   - ~~真实多卡机器上的 GPU 分组+多卡用例（`getNDevices()>1`、多卡 Gram/Hessian/归约等）~~ →
     **2026-12-20 已由 2×A100-40GB 验证（job 1216779/1231296；全量 888/65/1/0、parity/results
     PASS，见顶部注）**；
   - 大样本 `benchmark_baseline.py`（GPU 峰值显存、profiler 核实 launch 配置、多卡注释）；
   - 原生 float `.so` 构建与 GPU 路径；
   - `test_memory_monitor`（~40 GB 显存）等重资源用例。
6. **P0.2/P0.3 集成**：task-3 `tests/test_config_validation.py`、task-5
   `tests/test_parameter_plan.py`/`test_model_host_only.py`/`test_architecture_boundaries.py`
   已纳入 M1 门禁（M2 notes §3.2/§3.3）；`test_model_host_only.py` 与纯 host C++ 测试
   （`tests/cpu_backend/test_model_host_only.cpp`）由 M1 底座修复补齐，关闭 G1 纯 host 阻断。
   若接口合同变化，本 golden 的参考字段应保持或按有意差异更新（需在 PR 说明）。
7. **golden 更新流程**：任何有意改变静态模型/参数计划/耦合映射的变更，必须同时更新
   `scripts/capture_static_model_baseline.py` 的配置清单（如果新增 config）并重跑 capture；
   `--check` 应作为 gate 的一部分；禁止手工改 golden 数值。
8. **最终门禁与 G0/G1 签收状态（2026-12-18 收口）**：
   - 最终重建后已完成（代码/测试提交 `364aaaf`；构建基于相同源码树、先构建后提交，故
     build_info 保留 `60d3296-dirty`）：CPU 全量 **781 passed, 63 skipped, 0 failed, 0 errors** + 1 xfailed
     （既有 `with_deep_trans`，不计入 passed）；CPU slow 7 配置 1 passed；C++ host 纯 host
     5940 checks / 0 failures、state 539 checks、`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；golden `--check` 34 configs match；GPU 单卡 **756 passed,
     10 skipped, 1 xfailed**（含 slow 1；分解见 §7.2）；clean-parent A/B final PASS
     （`tests/baselines/ab_m1/`）；GPU 小样本 benchmark 已归档（§6；后由 M2 hotfix 构建重跑
     覆盖，见 §6 与 m2-notes §3.6/§4.3）。
   - **G1 阻断项已关闭、验收条件已具备**（纯 host + clean-parent/ROOT/print A/B + CPU/单卡
     GPU 门禁全过）；**G0 仍缺大样本性能基线（真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，
     2026-12-20，job 1216779/1231296；见顶部注），G0/G1 尚未正式签收**（正式签收由维护者
     确认）。
   - 仍待补：大样本/profiler launch 配置、原生 float `.so`、`test_memory_monitor`（~40 GB
     显存）；**真实多卡已由 2×A100-40GB 验证（2026-12-20，见顶部注）**。

---

## 11. 实跑命令与结果记录

| 命令 | 结果 |
|---|---|
| `python scripts/capture_static_model_baseline.py` | 34/34 配置捕获成功，无 warning；build `b901672-dirty / 11:09:57Z`；约 1 分 45 秒 |
| `python scripts/capture_static_model_baseline.py --check`（全量，重捕获后逐字段对比） | `CHECK OK: 34 configs match`（76.5 s） |
| `python scripts/capture_static_model_baseline.py --check --configs simple,custom,constraints_fix,hess_mult` | `CHECK OK: 4 configs match`（7.9 s） |
| 11:01:06Z vs 11:09:57Z 构建 golden 对比（重捕获前后递归比对） | configs/excluded 字段差异 0 |
| `PYTHONPATH=.. CTPWA_QUIET=1 python -m pytest test_static_model_baseline.py test_state_interleaving.py test_sampling_math.py -q -rx` | **95 passed, 1 skipped, 1 xfailed**（48.3 s；skip=slow opt-in；xfail=B4 strict） |
| `CTPWA_BASELINE_SLOW=1 PYTHONPATH=.. CTPWA_QUIET=1 python -m pytest test_static_model_baseline.py -q -k slow` | **1 passed**（67.4 s；7 个 slow 配置 analysis/VSPACE golden 与 B2 检查通过） |
| `python tests/baselines/benchmark_baseline.py` | 4 配置成功；`benchmark_baseline_cpu.json` 写入；约 17 s |
| 既有相关测试：`test_structure.py test_chains_exact.py test_fit_mode.py test_theta_propagation.py test_write_leaves_state.py` | **38 passed**（34.8 s；验证当前构建与既有静态/状态回归兼容） |
| lead 侧（参考）：58 个 config×mode 的 plan vs 实际 slots/名字/边界/耦合映射对照 | 全 PASS（lead 通知；非本任务运行） |
| **后续 M2 轮**：全量 CPU（`_cpu.so`, backend=cpu） | **743 passed, 63 skipped, 1 xfailed**（M2 合并时历史记录，17:54；xfail=既有 `with_deep_trans`；skip=GPU-only/双卡/原生 float/slow opt-in；m2-notes §2.4） |
| **最终重建后 CPU 门禁**（`60d3296-dirty / 16:34:18Z`） | `JOBS=5 bash scripts/run_tests_parallel.sh` → **781 passed, 63 skipped, 0 failed, 0 errors**；另 1 xfailed（既有 `with_deep_trans`，不计入 passed；单跑 `test_numerical` 37 passed/1 xfailed）；slow 7 配置 `CTPWA_BASELINE_SLOW=1` → **1 passed**（1:47） |
| **最终重建后 C++ host / golden** | 纯 host `build_and_run.sh --pure-host-only` → **5940 checks, 0 failures**；`run_state_tests.sh` → **539 checks**；`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；`capture_static_model_baseline.py --check` → **CHECK OK: 34 configs match** |
| **后续 M2 轮**：GPU 门禁（单卡 RTX 5060） | **717 passed, 10 skipped, 1 xfailed**（M2 合并时历史记录：旧 6 批 264/9/1 + M1 计划 200 + runtime/M1 基线 213/1 + G2B 40）；slow 7 配置 GPU 1 passed（m2-notes §3.2–3.4） |
| **最终重建后 GPU 门禁**（单卡 RTX 5060，`60d3296-dirty / 16:54:56Z`） | 去重后 **756 passed, 10 skipped, 1 xfailed**（不含 slow 755/10/1）；旧 6 批 269/9/1（b1 48+1xfail、b2 12+2skip、b3 45+3skip、b4 43、b5 22、b6 99+4skip）+ M1 模型/计划批 233 + M1 基线批 92/1 + M2 运行期 121 + M2 G2B 40 + GPU slow 1；构建：常规 bash `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6`（`gpu_run` 后台构建会被 ~5 min 信号终止；日志 `build/m1_foundation_cuda_build4.log`） |
| **后续 M2 轮**：GPU 小样本 benchmark | **已归档并由 M2 hotfix 构建重跑覆盖** `tests/baselines/benchmark_baseline_gpu_sm120.json`（最新 captured `2026-12-18T13:49:45Z`；cuda build `50b00aa-dirty / 12:42:25Z`；`simple`/`with_trans`/`eff2`/`ident4` 各 ~11k–21k 事件；耗时 19.32/38.79/27.61/21.33 s；单卡 RTX 5060；**非大样本/多卡 Gate**；见 §6。M1 首次 archived captured `2026-12-17T17:23:08Z` / `60d3296-dirty` 仅作历史） |
| **M2 hotfix 后最终门禁**（2026-12-18 收口；代码/测试提交 `42a9921`；构建 `50b00aa-dirty`：CPU `11:56:41Z` / CUDA `12:42:25Z`） | CPU 全量 `JOBS=4` **794 passed, 63 skipped, 0 failed, 0 errors** + 1 xfailed（`test_nll_finite_with_deep_trans`）；CPU slow 7 配置 **1 passed**（1:59）；纯 host **11975 checks / 0 failures**；state **611 checks**；`build_and_run.sh` 全量 rc=0；golden **CHECK OK: 34 configs match**；单卡 GPU **775 passed, 10 skipped, 1 xfailed**（旧 6 批 269/9/1 + M1 模型/计划 234 + M2 运行期 126 + M2 状态/写结果 45 + device_leak 8 + M1 基线 92/1 + slow 1；b4 在 8GB 卡上拆 b4a 38+b4b 5，非 hotfix 引入）；**post-hotfix M1 回归 PASS**（`build/m2_post_hotfix_ab/out`：fingerprint 7/7、静态 expected=57/unexpected=0、ROOT 4/4 逐位一致；历史 `tests/baselines/ab_m1/` 不变）；详见 m2-notes §3.6/§4.3 |
| **M1 历史门禁（hotfix 前，保留）** | 见上表：CPU 781/63/0/0、纯 host 5940、state 539、GPU 756/10/1；M1 A/B final PASS（`tests/baselines/ab_m1/`） |
| **复核 A/B（prefinal）**：`scripts/ab_m1_parent_vs_head.py`（clean `b901672` vs `090e63a-dirty`） | fingerprint 7/7 一致（NLL max|Δ|=0、grad ≤5.9e-11、hess ≤2.3e-13）；17 配置静态/打印仅预期差异（B2 / `print(3)` Theta 段 / example K1_1410），unexpected=0；4 配置 ROOT（含 `saved_weight` 树）数值逐位相同；详见 `doc/architecture-m1-ab.md` |
| **复核 A/B（final）**：`scripts/ab_m1_parent_vs_head.py`（parent `b901672 / 16:08:11Z` vs HEAD `60d3296-dirty / 16:34:18Z`，`git describe v0.3.30-22-g60d3296-dirty`） | fingerprint 7/7 一致（NLL max\|Δ\|=0、grad ≤2.092e-11、hess ≤2.274e-13，坏点数 0）；17 配置静态/打印仅预期差异（expected=57、unexpected=0）；4 配置 ROOT（`_0`/`_sw`，含 10000 行 `saved_weight` 树）max\|Δ\|=0、branch sha256 全等；归档 `tests/baselines/ab_m1/`（manifest 含 build_info/命令/容差/分类规则）；报告 `doc/architecture-m1-ab.md`。**PASS（unexpected=0）** |

**未运行项（历史）**：Phase 0 捕获时 CUDA/多卡测试与 GPU benchmark（本机无 GPU）；
`setup.py build_ext`（按 lead 要求未运行，使用预构建 `_cpu.so`）；既有全量测试套件（避免
与并行构建冲突；相关既有测试仅作静态审查/引用，Phase 0 新增文件独立运行）。

**后续补充（M2 轮 + 2026-12-18 收口）**：CUDA 单卡、GPU benchmark、最终重建后 CPU/GPU/C++
host 门禁与 final A/B 均已补齐（见上表/§7.2/§11）。**M2 hotfix 后（提交 `42a9921`）最终门禁**：
CPU 794/63/0/0 + 1 xfailed、纯 host 11975 checks、state 611、golden 34、单卡 GPU 775/10/1；
post-hotfix M1 回归 PASS（`build/m2_post_hotfix_ab/out`）；GPU benchmark 已由 hotfix 构建重跑
覆盖（captured `2026-12-18T13:49:45Z`，§6）；M1 历史门禁/A-B 归档保留。**G1 阻断项已关闭、
验收条件已具备**；**真实多卡已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
全量 888/65/1/0、parity/results PASS，见顶部注）**；仍未完成大样本 GPU 基准、原生 float
`.so`、`test_memory_monitor`；**G0 仍缺大样本性能基线（真实多卡 GPU 门禁已由 2×A100-40GB
验证归档），G0/G1 尚未正式签收**（正式签收由维护者确认）。G2A/G2B 阻断项已修、最终门禁通过，正式签收由维护者确认；
Phase 2C 未完成。

---

## 12. 附：golden 文件结构速查

```
static_model_baseline.json
├─ schema_version: 1
├─ capture_meta
│  ├─ captured_at_utc, tool, reference, backend, build_info, python, torch
│  ├─ probe_definition {real, imag, linearity_tol}
│  ├─ golden_scope {fast_analysis_configs, slow_opt_in_configs, vspace_configs}
│  ├─ known_b2_divergences (当前为 [])
│  ├─ timings_seconds {per config: decay_info / analysis_mode0 / analysis_mode1}
│  └─ warnings (当前为 [])
├─ configs { <name>:
│    config, note, analysis_verified_in_fast_pytest, vspace_recorded, [slow_reason],
│    fit_modes {
│      "0": { decay_info {...}, analysis {fit_mode, n_*, param_names, coupling_param_names,
│             theta_names, theta_init/lower/upper, n_polarizations, sl_vectors,
│             amplitude_names, legends, free_blocks[* without nEv], coupling_map} },
│      "1": { analysis {...} }   # 仅 vspace_recorded 配置
│    },
│    cross_checks {theta_names_from_free_blocks_match, theta_bounds_ordered,
│                   decayinfo_theta_matches_ampcalc_slots, coupling_map_linear}
│  }
└─ excluded_configs { <name>: "reason" }
```

`coupling_map` 结构：`n_free`、`n_amps`、`kind`、`linearity_residual_max`、
`unit_basis_outputs`（复基像）、`probe_input`/`probe_output`（确定性复探针输入/像），
复数统一存为 `[re, im]`。
