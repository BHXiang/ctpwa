# v0.3.31rc1（预览版 / Release Candidate）

- **发布日期**：2026-12-21
- **版本状态**：Release Candidate（PyPI pre-release）
- **对应提交**：`4894181`（tag `v0.3.31rc1`）
- **上一正式版**：`v0.3.30`（2026-12-16）
- **安装预览版**：`pip install --pre ctpwa==0.3.31rc1`

> 本版是 `v0.3.30` 之后的一次较大预览发布：合并了模型-运行期重构、公共 Python API 精简、
> 独立 ToyMC / 统一拟合目标，以及 ToyMC GPU 批处理。正式版将在后续发布；本版用于提前验证
> 新接口、数值行为与 wheel 发布流程。

---

## 1. 一页概览

本版主要包含：

1. **公共 Python API 收敛**：顶层仅保留 `decayinfo` / `dev` / `analysis` / `toymc` 和
   `backend()` / `build_info()`；旧的 `DecayInfo`/`DeviceManager`/`ToyMC` 等移入
   `ctpwa._internal`，设备管理器公共名统一为 `ctpwa.dev()`。
2. **独立 ToyMC**：`ctpwa.toymc(...)` 不构造 `analysis`、不读数据文件；支持
   `source="genbod" | "genbod-weighted" | "tgen"`，支持 `unweighted`/`weighted`、batch 舍选和写出。
3. **统一拟合目标**：`analysis.getObjective()` 返回 `Objective`，提供
   `value`/`gradient`/`hessian`，并支持 `addGaussianConstraint()` /
   `addQuadraticPenalty()` 合成项。
4. **运行期与显存规划**：Fit/Resident `ExecutionPlan`、`MemoryLedger`、分块与多卡放置统一；
   `analysis` 全链路按计划分配与报告显存，多卡验证已归档。
5. **强度与 ToyMC 性能路径**：
   - PR1：总强度 direct kernel，自动与旧 cuBLAS 路径分发；
   - PR2：任意 θ 的 forward-only value 路径、device 强度视图与 device 末态动量输入；
   - PR3：内部 GPU 舍选（默认仍走 host，`CTPWA_TOYMC_SAMPLER=gpu` 可 opt-in，仅 unweighted）。
6. **测试与发布门禁**：73 个旧测试文件迁入 `tests/{debug,functional,scenarios,contracts,hardware}/`
   三层体系；新增 `tests/README.md`、`scripts/release.sh` 本地发版门禁与多卡/float/hardware 门禁脚本；
   GitHub Actions 仍只保留 `build-wheel` 发布流水线（无 pytest CI 门禁）。
7. **修复**：native float 构建、参数/配置校验与 `setFitMode` 一致性、共享 θ 污染与 FD/归约噪声、
   Objective/ToyMC 生命周期与边界、PR2/PR3 复核问题等。

---

## 2. 安装与升级

### 2.1 安装

```bash
pip install --pre ctpwa==0.3.31rc1
```

- 本版是 pre-release；不带 `--pre` 的 `pip` 仍会选择 `0.3.30`。
- 可用 Python 3.12 wheel：
  `ctpwa-0.3.31rc1-cp312-cp312-manylinux_2_34_x86_64.whl`（66.7 MB，
  manylinux_2_34 / CUDA sm_70~sm_120，含静态 yaml-cpp；运行时仍需 CUDA 12.9 runtime、ROOT ≥ 6.26）。
- 验证安装：

```python
import ctpwa
print(ctpwa.__version__)        # 0.3.31rc1
print(ctpwa.build_info())
```

### 2.2 升级前必读：破坏性/行为变更

#### 公共 Python API 收敛

顶层公共面精确为：

```python
ctpwa.__all__ == ["decayinfo", "dev", "analysis", "toymc", "backend", "build_info"]
```

旧顶层名字（`DecayInfo`、`DeviceManager`、`devicemanager`、`ToyMC`、`PhaseSpaceGenerator`、
`Objective`、`RuntimeBuilder` 等）不再位于顶层；迁移到 `ctpwa._internal.*`（非公共、不承诺兼容）
或改用对应小写公共入口：

| 旧用法 | 新公共用法 |
|---|---|
| `ctpwa.DecayInfo(cfg)` | `ctpwa.decayinfo(cfg)` |
| `ctpwa.DeviceManager()` / `ctpwa.devicemanager()` | `ctpwa.dev()` |
| `ctpwa.ToyMC(info, ...)` | `ctpwa.toymc(info, ...)` |
| `ctpwa.ToyMC(info, source=ctpwa.TGenPhaseSpaceSource(...))` | `ctpwa.toymc(info, source="tgen")` |
| `ctpwa.ToyMC(info, source=ctpwa.GenbodPhaseSpaceSource(..., weighted_proposal=True))` | `ctpwa.toymc(info, source="genbod-weighted")` |
| `ctpwa.Objective(...)` / term 类 | 经 `analysis.getObjective()` 及其便捷方法使用 |

完整迁移表见仓库 `README.md` 与 `CHANGELOG.md` 的“公共 Python API 精简”条目。

#### `analysis.setFitMode` 一致性

- `fit_mode` 在 `ctpwa.analysis(config, fit_mode=...)` 构造期固定；
- 构造后调用 `setFitMode(mode)`：传入相同模式为 no-op；传入不同模式或非法值**抛出
  `RuntimeError`**（不再只 warning 后更改 `getFitMode()`）；
- `getFitMode()` 始终返回构造期固定值。

#### 配置/数据校验 fail-fast

- 无效配置/模型不再生成“有效但空”的 `analysis`，而是显式报错；
- 缺失的 `Data.data` / `Data.phsp`（及声明的 `bkg`）文件在读取前显式报错，不再当成 0 事例；
- `example/config.yml` 恢复了 `R_Keta → K + η` 所需的 `K1_1410`（物理上为 `1^-`
  K*(1410)-like 态）；旧版该定义被注释会让 R_Keta 链被静默丢弃，严格校验后会报错。

#### 其他行为变化

- `CTPWA_WR_BATCH` / `CTPWA_TRUTH_BATCH` 现在由 analysis/fit 计划与分块策略决定（见 CHANGELOG）；
- `analysis.generateMC` 仍要求参数位于当前后端设备；独立 `ctpwa.toymc` 接受 CPU 或后端设备参数；
- `Objective.paramNames` 布局为 `[全部 Re | 全部 Im | θ]`（+ nuisance），与 `params` 坐标一致；
- C++ API、CLI、ROOT 输出键与数值语义保持不变；`ctpwa.diagnostics` 仍为独立公开子模块。

---

## 3. 新增与改进

### 3.1 独立 ToyMC 与 `PhaseSpaceSource`

- 新增独立 `ctpwa.toymc(decayinfo_or_config, plan=None, source="genbod", seed=0, spec=None)`：
  - 不构造 `analysis`、不读数据文件；
  - `source`：`"genbod"`（默认）、`"genbod-weighted"`、`"tgen"`（ROOT `TGenPhaseSpace`，≤18 末态）；
  - 支持 `mode="unweighted" | "weighted"`、`batch`、`max_trials`、`weightMax`/`max_weight`；
  - `toy.write(events, "mc.root" | ".dat")` 或配合 `writeMC` 写出。
- 统一权重语义：`w_eff = base_weight × intensity`；weighted 输出 `w_eff`，unweighted 按
  `w_eff / Imax` 舍选。
- 新增 `PhaseSpaceBatch` / `PhaseSpaceSource`、`GenbodPhaseSpaceSource`、`TGenPhaseSpaceSource`
  等内部/高级接口（位于 `ctpwa._internal`）；Python 侧只支持内建来源字符串。
- `analysis.generateMC` / `writeMC` 作为兼容包装保留，内部走同一编排。

### 3.2 统一拟合目标（`analysis.getObjective()`）

```python
obj = ana.getObjective()                      # 默认含 NLL
val = obj.value(params)
grad = obj.gradient(params)
H = obj.hessian(params)

# 追加合成项（indices 为 Objective 全局下标）
obj.addGaussianConstraint([0, 2], mean=[0.5, 1.6], sigma=[2.0, 0.5], name="prior")
obj.addQuadraticPenalty([1], center=0.0, weight=1.0, name="q")

# nuisance 只扩展 Objective 参数布局，不进入 decayinfo/ParameterPlan
obj_nuis = ana.getObjective(nuisance_names=["nuis_a"])
```

- `Objective` / `LikelihoodTerm` / term 类属于 `ctpwa._internal`；公共用户通过
  `getObjective()` 与上述便捷方法使用；
- Python 侧 `getObjective()` 返回对象通过 `keep_alive` 持住 `analysis`；C++ 侧仍为非 owning；
- `objective.paramNames` 顺序为 `[全部 Re | 全部 Im | θ]`（+ nuisance）。

### 3.3 模型-运行期重构与显存规划

- 新增 `RuntimeSpec` v2、`FitExecutionPlan`、`RegionBudget`、`MemoryLedger`、
  `ExecutionPlanApply` 等运行期/计划层；fit/resident 的分配、分块、放置与账本统一；
- 设备/内存报告 API 与 `analysis` 诊断入口（`_fit_plan()`、`_memory_ledger()` 等，内部/诊断用途）；
- Gram、Hessian、写出/NLL 工作区、SL 等路径按计划分配与报告；B3 内存查询失败显式失败，
  不再回退 total memory；
- 多卡路径：真实 2×A100-40GB 全量验证已归档（grad/Hessian 一致性、parity/results、
  空分片/tail、peer reduce 等）。

### 3.4 强度与 ToyMC 性能路径

- **PR1 direct total intensity**：`computeTotalIntensityDirect`（CPU/CUDA 双后端）与旧 cuBLAS
  路径自动分发；内部 A/B 开关 `CTPWA_TOTAL_INTENSITY_PATH=direct|legacy|cublas`。
  小样本 A/B 观测：simple w50k 84→62 ms（约 1.34×）、eff2 94→71 ms（约 1.3×）、
  simple u10k 397→276 ms（约 1.44×）；hess 场景基本持平。
- **PR2 forward-only**：`AmpCalc::reComputeAmps(..., need_derivatives)` 与
  `reComputeAmpsValueOnly`（value kernel，不算 dF/导数）；`ToyMC` 默认走 forward-only；
  新增 `DeviceIntensityView`、`DeviceMomentaBatchView`、`computeSLAmpsFromDevice`（device 末态动量输入，
  单 GPU/device 0）；小样本 A/B forward-only vs full：simple 约 1.17×、eff2 约 1.21×、
  custom_q0 约 1.18×、gs 约 1.06×。
- **PR3 内部 GPU 舍选（默认关闭）**：新增 host-only `ToyMCBatchPlan` 与 `GPUBatchSampler`
  （w_eff/block max/mask/scan/保序 scatter）；内部开关 `CTPWA_TOYMC_SAMPLER=host|gpu`
  （默认 host，仅 unweighted；weighted 与 `analysis.generateMC` 保持 host）。
  实测 GPU 舍选没有稳定性能收益，因此不默认启用。

> 上述性能数字为本地小样本 A/B 观测，不是性能承诺；大样本/多卡以实际作业为准。

---

## 4. 修复与加固

- **native float 构建**：`BatchIntegrals.cu` 的 upcast 工作区缓冲类型改为 `DevBuffer<ctComplex>`；
  `CTPWA_COMPLEX=float` 下不再编译失败。
- **配置/模型/数据 fail-fast**：无效配置不再生成空 analysis；缺失数据文件显式报错；
  `example/config.yml` 补回 `K1_1410` 定义。
- **`setFitMode` 状态一致性**：异模式/非法值显式失败，不再出现 `getFitMode()` 与参数化不一致。
- **PR2/PR3 复核加固**：
  - device 测试先拷贝视图再对照 full；任意 θ 测试先 forward-only 后 full，并覆盖 θ1→θ2；
  - device 视图绑定加 `keep_alive` 持住 evaluator；
  - GPU sampler 诊断区分计划/实际/存活字节，新增 `imax_updates`/`rejudged_dropped`；
  - host 与 GPU 一致拒绝非有限有效权重；kernel block 边界与 `n_final*4` 增加溢出检查；
  - 新增真实重判、max_trials 精确截断、NaN 异常恢复、重复调用显存不增长等测试。
- **Objective/ToyMC 生命周期与边界**：`Objective.paramNames` 顺序修正、Python `keep_alive`、
  `RuntimeContext` 构造异常保护、ToyMC 元数据校验加固。
- **测试/门禁稳定性**：共享 analysis θ 污染修复、CUDA NLL 归约容差、FD/权重梯度容差、
  多卡 PARTIAL 语义、CPU 内存预检改用 `MemAvailable` 等；详细证据见 `CHANGELOG.md` 与
  `doc/pytest-migration-report.md`。

---

## 5. 测试与发布验证

### 5.1 测试体系（本版起）

- 测试目录：`tests/debug/`（L1）、`tests/functional/`（L2）、`tests/scenarios/`（L3）、
  `tests/contracts/`（静态/架构/文档/构建合同）、`tests/hardware/`（多卡/audit/float/real data）。
- 73 个旧根测试文件已迁移/拆分；逐项映射见 `tests/migration_map.yaml`；速查见 `tests/README.md`。
- 本地门禁：`scripts/run_tests_parallel.sh`（CPU 全量）、`scripts/run_tests_gpu.sh`、
  `scripts/run_tests_multigpu.sh`、`scripts/run_tests_float.sh`、`scripts/verify_all.sh`。
- 发版前本地闸门：`scripts/release.sh`（工作区/版本/CHANGELOG/tag 检查 + CPU 全量 + host 单测）。

### 5.2 本版验证结果

- **CPU 本地发版门禁（main @ 4894181）**：94 个测试文件，**1082 passed / 0 failed / 55 skipped**；
  host 单测通过；`scripts/release.sh --tag` 通过。
- **CUDA 定向回归**：forward-only/device 路径 + ToyMC GPU sampler（含新增用例）
  **61 passed / 1 skipped**；host ToyMC 回归 22 passed。
- **2×A100-40GB**：全量验证、多卡 parity/results 与梯度/Hessian 一致性已归档（见 CHANGELOG）。
- **GitHub Actions `build-wheel` run #57**：成功构建 manylinux_2_34 wheel 并上传 PyPI
  （2026-12-21T15:00:19Z；run 页面：
  <https://github.com/BHXiang/ctpwa/actions/runs/50804099082>）。
- **PyPI**：`ctpwa-0.3.31rc1-cp312-cp312-manylinux_2_34_x86_64.whl`
  （66,737,593 bytes，SHA256
  `432a903ee16ec91796077dcae8ba6b0b79fb0cef7f568111954eb0751944bbbc`）。

---

## 6. 已知限制（预览版边界）

- **预览状态**：`0.3.31rc1` 是 pre-release；接口和数值行为仍可能在正式版前调整。
- **GPU 舍选**：默认关闭；只支持 unweighted、单 GPU/device 0 的 opt-in 内部路径；
  weighted 与 `analysis.generateMC` 保持 host。`ToyMCBatchPlan` 只覆盖 sampler 自有缓冲，
  runtime 的 per-cas device-momenta/A 表由 runtime 持有，未并入该计划。
- **显存审计**：默认 CUDA 构建下 AllocLedger 不跟踪 `cudaMalloc`；CUDA 独立分配审计需
  `CTPWA_ALLOC_LEDGER=1` 专项构建；CPU 侧审计为真实分配观测。
- **ToyMC 来源**：Python 侧只支持内建 `"genbod" | "genbod-weighted" | "tgen"`；自定义
  `PhaseSpaceSource`/`LikelihoodTerm`/`ModelObjectiveBackend` Python 子类不支持（无 trampoline）。
  参考系仅 `mother_rest`；TGen 使用全局 `gRandom`（非线程安全，≤18 末态）；GENBOD 高末态
  显式报错；`toymc`/来源第一版非线程安全。
- **拟合目标**：`nuisance`/profile 拟合尚未实现（nuisance 仅扩展 Objective 参数布局）；
  `example/fit.py` 当前要求 `nNuisanceParams == 0`。
- **C++ 生命周期**：`AnalysisModelBackend` 对 analysis 为非 owning；Python Objective 通过
  `keep_alive` 持有 analysis。`analysis.generateMC` 要求 params 在当前后端设备。
- **CI**：GitHub Actions 仅运行 `build-wheel`（构建/发布 wheel），没有 pytest CI 门禁；
  测试门禁为本地/集群脚本。
- **其他**：`AmpCalc` JIT 路径未纳入显存账本（`CTPWA_JIT=1` 之前 fail-fast）；部分内部
  `getIntensity`/`generateMC` 独立 batch 上下文不计入 fit ledger；`tests/baselines/ab_m1/`
  保留旧基线等内部边界见 CHANGELOG。

---

## 7. 参考

- 完整逐条变更：`CHANGELOG.md` 的 `[v0.3.31rc1]` 小节
- 公共 API 与示例：`README.md`、`example/README.md`
- 测试体系：`tests/README.md`、`doc/pytest-development-guide.md`
- 迁移/验证报告：`doc/pytest-migration-report.md`、`doc/pytest-qa-notes.md`
- 预览版发布记录：`tmp/merge_test/RC_RELEASE_REPORT.md`（工作区记录）
