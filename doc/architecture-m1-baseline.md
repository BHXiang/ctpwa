# CTPWA M1 Phase 0（G0）基线记录

> 状态：Draft（Phase 0 基线已建立）
> 日期：2026-12-17
> 分支：`refactor/model-runtime-m1`
> 对应计划：[ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md) §5 Phase 0 / §7
> 负责人：phase0-baseline（task-2）；接口/P1 实现由 lead 与其它 Phase 1 任务并行完成
> 范围：P0.1 / P0.4 / P0.5 / P0.6 / P0.7 / P0.8。P0.2（配置负例）与 P0.3 的新 ParameterPlan
> 接口一致性分别由 task-3（`config-failfast`）与 task-5（`phase1-verifier`）承担；本文档
> 记录与其边界及 Phase 0 侧已落地的参数一致性 golden/回归。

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

---

## 2. 交付物与运行命令

本任务新增/修改的文件（未修改任何生产代码、`tests/conftest.py` 或既有测试；未 git commit）：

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

---

## 7. P0.7 多 GPU / 单 GPU 测试边界

当前环境：**CPU 后端 + 1 个伪设备**（`DeviceManager.numDevices()==1`，名称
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

---

## 8. P0.8 xfail / skip 规则与 B1–B9 测试映射

### 8.1 规则（遵循计划 §7.4）

- xfail 必须绑定 issue/计划条目编号，使用 **strict xfail**；修复 PR 同步移除；
- 后续阶段原则上不新增 xfail；不得用 skip/xfail 把失败伪装成全绿；
- Phase 0 唯一 xfail：`tests/test_state_interleaving.py::test_hessian_leaves_state_consistent_xfail_B4`
  （`strict=True`，reason 绑定 **B4 / P2B.5**；退出条件：G2B 统一 θ/A/Gram 状态协议后移除）。
- 唯一 skip：`tests/test_static_model_baseline.py::test_analysis_golden_slow_configs_opt_in`
  仅在 `CTPWA_BASELINE_SLOW != 1` 时跳过（原因写明 7 个慢配置及运行方式；这些配置的
  DecayInfo 仍在默认测试中逐项校验，analysis 校验可显式开启；实测开启后 1 passed，
  67.4 s）。这不是已知失败，而是运行成本分层；文档与 skip reason 均明确列出，不隐藏失败。
- 所有其它 Phase 0 已知行为（含 B2 历史差异、B4 混参、nSigma 暴露缺口、耦合映射乘法链）
  均有对应测试/记录，未用 skip/xfail 掩盖。

### 8.2 B1–B9 与测试映射

| 编号 | 基线事实 | Phase 0 证据 / 测试映射 | 状态 / 后续 |
|---|---|---|---|
| B1 | DecayInfo 与 analysis 两套物理语义展开 | golden 交叉校验：`nAmplitudes==len(amplitude_names)==analysis nAmp`、`chain counts` 求和、`sum(sl_vectors)`、block nSL 对应、`paramNames` 与 coupling 名一致；`test_static_model_baseline.py` 全部通过；`test_parameter_plan.py`（task-5）覆盖 plan vs slots | 基线已锁定；P1.2/P2A 单一模型展开后应由同一组测试继续通过 |
| B2 | DecayInfo theta 列表与 slots 不一致（Custom/fix_var/var_equal/trans 重复） | §3.7 历史表 + 当前实测；`test_b2_decayinfo_theta_matches_ampcalc_slots`、`test_custom_free_declarations_follow_uniform_free_semantics`、`test_constraints_slots_and_bounds_baseline`、`test_chains_exact_with_trans_preserves_parameter_plan`；golden `cross_checks.decayinfo_theta_matches_ampcalc_slots` 全 True；慢配置由 opt-in 测试覆盖 | 当前 b901672-dirty 已修正；回归测试守护；不锁旧错误值 |
| B3 | A/phsp/SL 分配各自算尺寸；cudaMemGetInfo 失败被记为 0/回退总显存 | CPU 可测部分：`test_structure.py` 的 `estimateMemory`/`checkCapacity`；benchmark 记录 `estimateMemory`/`checkCapacity`；golden 记录 sl_vectors/nSL/nSigma | GPU 查询失败/容量账本需 fake backend/GPU（P2C）；本机未验证 |
| B4 | θ/A/Gram 同步散落；交错 API 可能混合参数点 | §4 实测；`test_state_interleaving.py`（strict xfail B4 + 3 个守卫）；既有 state 测试见 §4.2；Gram 静态风险记录（公开 API 不可观测） | 已确认 xfail；P2B.5/FitSnapshot 后移除 |
| B5 | ConfigParser YAML 异常只 warning；isValid 只看粒子表 | 由 task-3 `config-failfast` 的 `tests/test_config_validation.py` 覆盖（P0.2）；本机探测当前构建：`DecayInfo(missing).isValid()==False` + `errors()`；`analysis(missing)` 抛 RuntimeError；缺失 data 文件：DI valid、analysis 抛 RuntimeError（见 §9） | 接口/测试归 task-3；本文件记录迁移项 |
| B6 | ToyMC 编排虽解耦但入口仍只有 analysis.generateMC；getIntensity 每次临时构建 AmpCalc；固定 PhaseSpaceGenerator | `tests/test_sampling_math.py`：生成器/权重/加权与无权重语义、`getIntensity` 不扰动 NLL、base_weight×intensity stub；`test_toymc_state.py`（既有）；`test_get_intensity_isolated`（GPU-first 既有） | 当前语义已锁定；独立 ToyMC/PhaseSpaceSource 在 Phase 3，需保留 proposal weight 与 RNG 状态（P3.1） |
| B7 | ResultBuilder/PhspGramBuild 反向 include Analysis.h | 由 task-4 `include-cleanup` 完成（新头 `AppSupport.h`/`PhspStreaming.h`）；边界测试 `tests/test_architecture_boundaries.py`（task-5） | 已完成（非本任务写域）；Phase 0 未重复实现 |
| B8 | 静态模型围绕 LS；缺策略/映射/目标接口 | Phase 0 已记录静态模型与耦合映射基线（Basis/Probe/kind、theta slots/bounds）；Objective/策略在 Phase 4/后续 ADR | 基线就绪；P1/P2 接口扩展时对照 golden |
| B9 | fit_mode FREEPARAMS/VSPACE 改变参数化但非 DecayInfo 静态输入 | §3.5 VSPACE golden（9 配置）+ `test_vspace_golden_and_physical_model_invariance` + `test_chains_exact_with_trans_preserves_parameter_plan`；task-5 `test_parameter_plan.py` 覆盖 plan(VSPACE) | 基线已锁定；P1.3 显式 ParameterPlan 后应保持一致 |

INV 对应：INV-01/INV-02 → §3/§4 的 golden+一致性测试；INV-04 → §4 状态测试；
INV-06 → task-3 负例测试；INV-09 → task-4/task-5 边界测试；INV-10 → 本 baseline 与既有全量
测试；INV-03/05/07/08 主要在 Phase 2/3 建立对应运行时/执行计划测试，本 Phase 0 记录
`getFreeBlockInfo`/`getSLVectors`/`estimateMemory` 与模型静态计数作为后续对照。

---

## 9. 行为差异 / 迁移项（当前 b901672-dirty 集成构建 vs 旧 04:49 预构建）

本节按 lead 的集成说明与本机探测整理；旧行为以 04:49 构建为准：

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

---

## 10. 未决问题与下一步

1. **CouplingMap 线性 vs 运行时乘法链**（§3.3）：已按 ADR-1 确定为“显式 chain×step
   乘积结构 + `isComplexLinear()/kind()`”；若后续引入其它非线性映射，另立 ADR，golden
   的 basis/probe/kind 可直接作为 A/B 对照。
2. **B4 状态协议（P2B.5/G2B）**：`getHessian` 与 `getFitFractions` 的 θ 记录需统一；
   当前 strict xfail 在修复后应 XPASS，需移除并更新 doc；B̄ 在 `getNLL`/`writeInterfResult`
   后的陈旧风险需要 FitSnapshot/version 检查或内部测试覆盖（当前公开 API 不可观测）。
3. **`getFreeBlockInfo()` 稳定性**（§4.3）：确认 with_trans 的额外空 slot block 是否为
   预期内部注册；若是 bug，修后在 `tests/test_static_model_baseline.py` 加“构造后/forward
   后 block 列表一致”的断言；若预期，更新 baseline 说明。
4. **nSigma 暴露**：P1.3 Profile / P2A RuntimeSpec 应提供无自由 theta block 的 nSigma；
   届时扩大 golden 的 nSigma 覆盖。
5. **GPU / 多卡 baseline**：在 GPU 主机上补跑：
   - `python tests/baselines/benchmark_baseline.py` 生成 CUDA/多卡 JSON（含 GPU 峰值显存、
     profiler 核实 launch 配置、真实多卡注释）；
   - CUDA-only 测试分组（§7）；
   - CPU vs CUDA 的静态模型 golden 对照（spot check：当前 golden 只有 CPU double；
     预期 names/counts/slots/bounds 完全一致，耦合映射/数值 ≤1e-9 或按精度阈值）。
6. **P0.2/P0.3 集成**：task-3 `tests/test_config_validation.py`、task-5
   `tests/test_parameter_plan.py`/`test_model_host_only.py`/`test_architecture_boundaries.py`
   纳入 G0/G1 门禁后，与本文档 §3.6/§8.2 对齐；若接口合同变化，本 golden 的参考字段应
   保持或按有意差异更新（需在 PR 说明）。
7. **golden 更新流程**：任何有意改变静态模型/参数计划/耦合映射的变更，必须同时更新
   `scripts/capture_static_model_baseline.py` 的配置清单（如果新增 config）并重跑 capture；
   `--check` 应作为 gate 的一部分；禁止手工改 golden 数值。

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

未运行项：CUDA/多卡测试与 GPU benchmark（本机无 GPU）；`setup.py build_ext`（按 lead 要求
未运行，使用预构建 `_cpu.so`）；既有全量测试套件（避免与并行构建冲突；相关既有测试仅作
静态审查/引用，Phase 0 新增文件独立运行）。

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
