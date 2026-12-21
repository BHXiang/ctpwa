# Track B 物理场景新覆盖记录（task-11 / trackb-physics）

> 对应 `doc/pytest-development-guide.md` §7.1、§9.3 Track B（B1/B2）。
> 独立新增覆盖，不改写既有迁移断言；落盘后由 contracts-map 自动纳入
> `tests/migration_map.yaml` 的 `new_invariants`。

## 1. 交付清单

### 1.1 新增测试文件

| 文件 | 用例数 | 配置 | 实测 CPU 耗时（单文件） |
|---|---|---|---|
| `tests/scenarios/test_chains_exact.py`（新） | 7（4 函数） | `trans_multi_step`、`trans_multi`（+ tmp 派生最小配置） | 40.8 s（单文件首跑 44.4 s） |
| `tests/scenarios/test_process_4body.py`（新） | 17（7 函数） | `hess_mult`、`static_nodes`、`trans_multi_step`、`trans_multi`、`eff4`（+ tmp 派生同文件 config） | 44.0 s |

### 1.2 既有文件追加 / 修改

| 文件 | 变更 | 用例 | 实测 CPU 耗时（新增用例） |
|---|---|---|---|
| `tests/scenarios/test_fit_fraction.py` | 追加 3 个用例（不改既有 21 例） | `test_nonuniform_cut_data_is_subset_of_truth`、`test_nonuniform_efficiency_matches_independent_formula`、`test_nonuniform_efficiency_ff_and_root_consistency` | 全文件 91.6 s（24 passed）；新用例：isolated 4.58 + 3.87 s，全文件内 6.23 + 7.63 s |
| `tests/scenarios/test_trans.py` | 追加 2 个用例（不改既有 3 例） | `test_trans_fit_fraction_and_efficiency_nonuniform`、`test_trans_write_result_rec_gen_matches_api` | 18.6 s（9.11 + 9.52）；全文件 4 passed + 1 xfailed |
| `tests/scenarios/test_objective_process.py` | 追加 2 个用例 + 2 个本地 helper（不改既有 7 例） | `test_data_derived_gaussian_constraint_terms`、`test_data_derived_constraint_preserves_analysis_and_write_result` | 5.7 s（2.77 + 2.89）；全文件 9 passed |
| `tests/scenarios/test_process_3body.py` | **修复旧 bug**（同名用例，不改名/不新增） | `test_fit_nll_decreases`（simple/with_trans） | 3.91 s（with_trans）；全文件 6 passed / 0 skipped |

### 1.3 新增配置与数据（`tests/configs/`、`tests/data/`）

| 文件 | 大小 | 说明 |
|---|---|---|
| `tests/configs/eff2_nonuniform.yml` | 1.5 KB | eff2 双波拓扑；`phsp=test_phsp_cut.dat`（cut）、`phsp_truth=test_phsp.dat`（全量） |
| `tests/configs/with_trans_eff.yml` | 2.0 KB | with_trans 三体拓扑 + 独立 `phsp_truth`；`phsp=test_phsp_cut.dat`。trans 折叠后 6 部分波 / 4 自由链耦合 |
| `tests/configs/eff4.yml` | 2.8 KB | 4 体三分波（legend_modes 拓扑）+ 独立 `phsp_truth`；`phsp=test_4body_phsp_cut.dat`、`phsp_truth=test_4body_phsp.dat` |
| `tests/data/test_phsp_cut.dat` | 137 KB | `test_phsp.dat` 中 `M(Kp,Km) < 1.3 GeV` 的 **1244/10000** 事例（3 体 order `[Kp,Km,eta]`，逐行原样复制） |
| `tests/data/test_4body_phsp_cut.dat` | 146 KB | `test_4body_phsp.dat` 中 `M(Kp,Km) < 1.3 GeV` 且 `M(Kp,eta) > 1.6 GeV` 的 **802/10000** 事例（4 体 order `[gamma,Kp,Km,eta]`） |

三个新 config 均通过 `ctpwa.decayinfo(...).isValid()`（errors 为空）；
`tests/functional/test_static_model_baseline.py` 的 excluded_configs 已由其他任务加入这 3 个新配置。

## 2. 断言依据与覆盖说明

### 2.1 `test_chains_exact.py`：A / B / C 三类独立断言

**A 等价选择**（`test_chains_exact_full_selection_equals_base`、`..._root_matches_base`）
- 全选 `chains_exact`（6/6 条）vs 未过滤基座 `trans_multi_step`：
  - 链顺序：`exactchains()` 逐串相等；基座 3 条链 → 全选后 6 条带共振签名的克隆实例且名字唯一；
  - 参考振幅：`getAmplitudeNames()` 逐项与顺序相等；`nAmplitudes/nVector/nTheta/nParams` 相等；
  - 参数与 slots：`paramNames`（decayinfo 与分析对象）、`getSLVectors()`、`getFreeBlockInfo()`、
    `getConstraintsIndex/Values()`、`getFullVector()`（逐振幅耦合槽，复数实/虚部分别断言）、
    `getExtendedVector()` 全部一致；
  - 物理数值：NLL、autograd 梯度、`getHessian`（CPU 实测差 0 / 8.7e-13 / 3.4e-13）；
  - ROOT 输出：`writeResult(flag=1)` 的键集合、`interference_rec`、`integrals`
    （`N_rec/W_rec/npartials`）、`saved_weight`（branches/totalweight/全部 `weight_*`，实测逐值 0 差）。

**B 子集 vs 独立最小配置**（`test_chains_exact_subset_matches_minimal_config`）
- 子集：`trans_multi_step` 中 `rho_a` 道的 2 条链（f1_a/f1_b × 4 LS = 8 振幅，6 参数）；
  最小配置：从基座文本删除另两条电荷道 + `Constraints.trans`（`replace_exact` 断言命中，
  `write_minimal_config(validate=True)`），只保留 `R → π0 ρ0`。
- **先对齐**：`paramNames` / `nAmplitudes` / `nFreeParams`、`getAmplitudeNames`（参考振幅与顺序）、
  `getSLVectors`、`getFullVector`（trans 参数映射，实/虚部）、`getExtendedVector`（波耦合）、
  初值向量 `torch.equal`、`getPhspTensor` 形状（归一化样本一致）。
- **再比物理数值**：NLL、autograd 梯度、Hessian 逐项一致（实测差 0）。

**C 真子集 vs 全集**（`test_chains_exact_true_subset_static_mapping_and_write`，4 个参数化例）
- **不断言 NLL 与全集相等**（过滤会改变参与拟合的振幅表）；只检查：
  - 被选链静态信息：`exactchains() == 所选链串`（顺序保持）、振幅数 = 所选链 × LS、
    `nSL` 与部分波数、各所选链振幅组出现次数；
  - 未选链不进入振幅表/参数表：`forbidden_amp` token（如 `f1_b`、`phi1680`、`rhop`）不得出现在
    振幅名或参数名中；
  - trans 分组不串：折叠道 `rho_b`/`pip+rho_b` 不得出现在参数名（跨电荷道折叠后 step/链耦合
    仍落在基准道参数槽）；`trans_multi_step` 两电荷道例只保留 `f1_a→pi0+rho_a` 等 2 个二级
    step 槽，`trans_multi` 两电荷道例 2 个部分波只保留 1 个链耦合；
  - 参数向量不错位：子集参数名严格等于全集参数名的**有序子序列**（逐例给定全集下标映射），
    `nVector == 2*nParams...` 一致；扰动每个参数槽验证 NLL 响应符合 trans 折叠语义——
    step 参数敏感（|ΔNLL|>5e-3），唯一/共享链耦合为整体标度→NLL 不变（|ΔNLL|<1e-3）；
  - writeResult 可跑：ROOT 键齐全；干涉矩阵维度 = 所选部分波数（2×2）；`trace+Σoff=1`；
    `saved_weight` 权重数 = 所选部分波数（未选链不进入）；saved_weight 对角 == rec 对角。
- 参数化例：`trans_multi_step` 选 `(0,2)`（跨道 + step 折叠）、`trans_multi_step` 选 `(0,1)`
  （单道全参数敏感）、`trans_multi` 选 `(0,2)`（链耦合折叠、整体标度不变）、
  `trans_multi` 选 `(0,1)`（双共振参数）。

### 2.2 `test_process_4body.py`：4 体端到端

- **NLL 有限/可复现**：`hess_mult`、`static_nodes`、`trans_multi_step`、`trans_multi` 四配置；
  `nParams == 2*nVec+nTheta`、两次 NLL 可复现（abs 1e-12 CPU / 1e-9 GPU）、autograd 梯度有限非零。
- **梯度 vs FD**：同四配置；耦合 rel=1e-3/floor 5e-4、θ rel=1e-4/floor 1e-5（BWR 宽度仅 MeV 级），
  排除固定参考位 `(0, nVec)`；容差 `GRAD_RTOL=5e-3`（CPU 实测最大相对误差：hess_mult 6e-7、
  static_nodes 1.9e-3、trans_multi_step 2e-6、trans_multi 7e-7）。
- **Hessian 对称/有限**：`hess_mult`、`static_nodes`、`trans_multi_step`；形状 `[nParams,nParams]`、
  float64/设备一致、有限、`max|H-Hᵀ|` CPU 实测 5e-14 / 1.1e-13 / 1.4e-12（阈值 CPU 1e-9 / GPU 1e-5）。
- **Hessian vs FD**（`support.fd.compare_hessian` + `eig_min_report`）：三配置均 `verdict=PASS`
  （judged 元 86 / 17 / 98；max_rel 2.7e-7 / 7.2e-4 / 6.3e-7）；λmin 差均小于 FD 噪声上界。
  覆盖 `hess_mult` 的 3 因子（chain×step×step）乘法律与 4 体 trans 二阶链式法则。
- **4 体 trans 折叠 + writeResult**（`test_4body_trans_folding_and_write`）：
  `trans_multi_step` 24 振幅、`nFreeParams` 6（无约束 18：3 电荷道 × 6）、参数布局 2 链 + 4 step、
  二级 step 全落 rho0 基准道、折叠道 rho_b 不独立出现；分析侧 `nSL=[4]*6`、24 振幅含三电荷道；
  NLL/梯度有限；writeResult 的 6×6 rec 矩阵、`integrals`（N_rec=7500、npartials=6）、
  saved_weight 6 波权重与对角一致性。`trans_multi`：6 振幅、2 vs 6 自由参数。
- **4 体静态节点折叠 + writeResult**（`test_4body_static_nodes_folding_and_write`）：
  以 `CTPWA_STATIC_DEBUG=1` + `fresh_analysis` + `capfd` 断言 `static: nodes=3 static=1 mask=0x3`
  实际触发；`getFreeBlockInfo()` 报 `nNodes=3`、`nSL=3`、`slot_names=['a1_mass','a1_width']`；
  静态节点 a2 无自由参数槽；writeResult 1×1 归一矩阵、saved_weight 10000 事例。
  （`CTPWA_NO_STATIC` A/B 数值等价回归仍在 `tests/scenarios/test_static_budget.py`，不重复。）
- **4 体 FF / 非均匀效率（P1，`eff4`）**（`test_eff4_fit_fraction_and_efficiency`）：
  - 结构：`nSL=[2,2,2]`、nVector=6、nTheta=0；
  - FF：形状 (3,2)、有限为正、ΣFF=1；`getFitFractions` 等于 gen 矩阵对角归一（rtol 1e-9）；
  - 非均匀效率：ε≈`[0.0691, 0.7755, 0.4993]`，三波均偏离 1 超过 10%、至少一波 >50%；
  - ROOT：rec/gen 均 3×3 且各自 `trace+Σoff=1`；`integrals` N_rec=802、N_gen=10000、npartials=3；
    `(P_ii/N_rec)/(T_ii/N_gen)` 与 `getEfficiency` 一致（实测 ~7e-15）；rec≠gen（max|R-G|>0.01）；
  - saved_weight：3 波权重、802 事例、对角 == rec 对角（~1.7e-15）；
  - 同文件派生 config（`phsp=phsp_truth`）：ε≡1、rec==gen（~5e-15）、N_rec=N_gen=10000；
  - 独立公式：`_wave_integrals` 用 `getPhspTensor` + `getExtendedVector` 逐事例重建
    ∫|A_i|²（phsp cut 802 与 truth 10000，w≡1），`I_phsp/I_truth` 与 `getEfficiency` 一致
    （实测 max rel ~1.7e-15）。
- **4 体 identical（P2，deferred）**：评估见 §4。

### 2.3 非均匀效率（`test_fit_fraction.py` 追加）

- `test_nonuniform_cut_data_is_subset_of_truth`：fixture 自洽——cut 共 1244/10000 事例、逐行原样
  来自 truth、按 `M(Kp,Km)<1.3` 重算与 cut 文件集合完全一致（防数据/配置漂移）。
- `test_nonuniform_efficiency_matches_independent_formula`：
  - ε 偏离：`|ε_0-1|>0.5`、`|ε_1-1|>0.5`、`ε_0 > 2 ε_1`（实测 `[6.44, 0.112]`）；误差有限为正；
  - 独立公式：truth 侧用 `phsp=truth` 派生 config 的驻留振幅，`I_cut/I_truth` 与
    `getEfficiency` 一致（实测 max rel 4e-15；原生 float 构建放宽到 1e-5/1e-7）。
- `test_nonuniform_efficiency_ff_and_root_consistency`：
  - FF 闭合（ΣFF=1）且 = gen 对角归一；rec 侧份额明显不同于 FF（max diff>0.1，体现效率作用）；
  - rec/gen 矩阵各自归一；`integrals` N_rec=1244/N_gen=10000/npartials=2；
  - ROOT 公式 ε_i=(P_ii/N_rec)/(T_ii/N_gen) 与 `getEfficiency` 一致（实测 ~1.5e-15）；
  - 平均效率 ε̄=W_rec/W_gen 明显偏离 1；`example/read_interference.py::per_wave_efficiency`
    独立实现同样一致；
  - saved_weight（1244 事例）对角 == rec 对角。

### 2.4 trans × FF / 非均匀效率（`test_trans.py` 追加）

- `test_trans_fit_fraction_and_efficiency_nonuniform`：
  - trans 折叠：6 部分波 / 4 自由链耦合；`getFullVector` 上折叠波 4/5 分别等于基准波 2/3 的
    **-1 倍**（trans 比值 -1）；折叠链名 `Km+K1` 不出现在参数名，基准 `Kp+K1` 保留 2 个链耦合；
  - FF 按部分波返回 6 行（不按 trans 合并），有限为正、Σ=1；
  - 效率 6 行：实测 `[6.44, 0.112, 0.0547, 0.2335, 0.0519, 0.2409]`，6 波全部 `|ε-1|>0.5`；
    折叠对 `(2,4)`、`(3,5)`（同共振态 R_Keta_0/R_Keta_1）在 3σ 内一致（cut 对 Kp↔Km 对称）。
- `test_trans_write_result_rec_gen_matches_api`：
  - 6×6 rec/gen 矩阵（不按 trans 的 4 合并）各自归一；`integrals` 1244/10000/npartials=6；
  - rec≠gen（非均匀样本）；FF == gen 对角归一；ROOT 公式效率 == `getEfficiency`；
  - saved_weight 6 波权重、1244 事例、对角 == rec 对角。

### 2.5 数据/权重导出的 Objective 约束（`test_objective_process.py` 追加，标 `internal`）

- 约束中心/误差来自样本：
  - data 侧读 `tests/data/test_data.dat`（order `[Kp,Km,eta]`）的 `M(Kp,Km)∈[1.45,1.85]` 窗口：
    `mu_d≈1.648`、`sigma_d=std/√N≈0.0061`；
  - 权重侧用 `writeResult(flag=1)` 的 `saved_weight` 树（逐事例 Kp/Km 四动量 + `totalweight`）
    同窗口加权：`mu_w≈1.675`、`sigma_w=加权std/√N_eff≈0.0017`；
    两者都落在 φ(1680) 质量 1.66 GeV 附近（有物理意义的数据驱动约束）。
- `test_data_derived_gaussian_constraint_terms`：
  - 模型参数 θ `phi1680_mass` 上的高斯约束：value/grad/Hessian = NLL + 解析项（实测一致）；
    在中心 `p[θ_idx]=mu_d` 处退化为 NLL 的值/梯度；混合目标 `value.backward()` 可微；
  - nuisance：`getObjective(nuisance_names=["mkk_weighted"])` 布局（nParams=nModel+1、
    paramNames/nuisanceNames），约束权重导出中心；nuisance=mu_w 时值==NLL、模型块
    grad/Hessian==NLL、nuisance 对角=1/σ_w²、交叉块为 0；偏移 3σ 约束值=4.5；
  - 非法参数显式报错：σ=0/负、负下标、下标越界（out of range）、term 重名
    （duplicate term name）、非法 nuisance 名（空/重复/模型参数名）、参数向量长度/dtype 不符。
- `test_data_derived_constraint_preserves_analysis_and_write_result`：
  - 混合目标全路径（value/gradient/hessian/valueAndGrad/evaluate）后：
    `fit_plan`、`getParamNames`、`getNLL`、`getHessian` 不变；
  - writeResult 前后 ROOT 键集合、rec/gen 矩阵、integrals 不变（eff2 含 rec+gen）。

### 2.6 `test_process_3body.py::test_fit_nll_decreases` 修复说明

- 旧 bug：step 0 先 `prev = cur` 再判 `step==0 and prev==cur` → 条件恒真，两个参数化例恒 skip。
- 修复选择：**同文件同名用例改为真实断言**（不保留恒 skip 旧例、不新增重复用例）：
  - 步长 `lr=1e-4`（实测 simple/with_trans 在 8 步内严格单调下降；`lr=1e-3` 会震荡上升，
    不能作为单调判据）；
  - step 0 单独记入 `history[0]`，从 step 1 起断言 `cur <= prev + 1e-6`；
  - 额外断言逐步 NLL/梯度有限、总下降量 `>1e-3`（防止"恒不下降"退化通过）；
  - 失败信息含 config / step / 前后 NLL / lr / backend；耗时 ~5 s（with_trans），无 skip。
- 实测：`simple` 8 步 NLL 1195.62→905.44，`with_trans` 416.01→-10.46，两例均严格单调下降并通过。

## 3. 验证记录（2026-12-20 收尾实测；仓库根，`CTPWA_DEVICE=cpu CTPWA_QUIET=1`）

```bash
# 1) 新增文件
python3 -m pytest tests/scenarios/test_chains_exact.py -q --tb=short
#   -> 7 passed in 40.8 s（单文件首跑 44.4 s；复数实/虚部断言修正后重跑）
python3 -m pytest tests/scenarios/test_process_4body.py -q --tb=short
#   -> 17 passed in 43.98 s
#   （durations: eff4 15.97s, trans_multi NLL 7.68s, trans_folding+write 7.32s,
#     trans_multi_step NLL 6.83s, hess_mult 2.64s, static_nodes 1.32s,
#     static_nodes_folding+write 1.33s, FD/Hessian 用例合计 <1s）

# 2) 追加用例 / 修改文件（整文件回归）
python3 -m pytest tests/scenarios/test_fit_fraction.py -q --tb=short
#   -> 24 passed in 91.63 s（既有 21 例 + 新增 3 例；非均匀效率两例 6.23 / 7.63 s）
python3 -m pytest tests/scenarios/test_trans.py -q --tb=short
#   -> 4 passed, 1 xfailed（strict xfail=with_deep_trans；整文件约 23 s，新增两例 9.11 / 9.52 s）
python3 -m pytest tests/scenarios/test_objective_process.py -q --tb=short
#   -> 9 passed（既有 7 例 + 新增 2 例；新增 2.77 / 2.89 s；与 chains/3body 合跑见下）
python3 -m pytest tests/scenarios/test_process_3body.py -q --tb=short
#   -> 6 passed, 0 skipped（修复后的 test_fit_nll_decreases simple/with_trans 真实运行）；
#      with_trans 例 3.91 s

# 3) 组合回归（chains_exact + process_3body + objective_process 同进程）
python3 -m pytest tests/scenarios/test_chains_exact.py \
  tests/scenarios/test_process_3body.py tests/scenarios/test_objective_process.py \
  -q --tb=short
#   -> 22 passed in 62.77 s
```

- 所有新用例后端通用（`dev` fixture、`_tol(cpu,gpu)` 容差），未标 `cuda_required`/`cpu_only`；
  无新增 silent skip；ROOT 读取用例沿用仓库惯例 `pytest.importorskip("uproot")`。
- CUDA 构建未在本机验证（无 GPU）；GPU 容差已按现有模式预留，建议 GPU 门禁跑一遍
  `test_chains_exact.py` + `test_process_4body.py` 确认。
- 无仓库产物残留：配置/数据只新增上述 5 个文件；所有 ROOT/临时 config 均写 `tmp_path`；
  派生最小配置、同文件 config、`chains.inp` 均在 `tmp_path` 生成并由 `decayinfo` 校验。
- `tests/migration_map.yaml`：18 个新测试函数已由 contracts-map 写入 `new_invariants`
  （source=track_b_physics，含配置说明）；`test_process_3body.py::test_fit_nll_decreases`
  为同名修复，不影响旧映射。

## 4. Deferred / 已知限制

1. **4 体 identical（P2，deferred）**：现有 `ident4.yml` 虽名含 4，但 `Data.order` 为
   `[Ks1, Ks2, omega]`（3 体末态）；仓库内没有任何 4 体全同粒子拓扑/数据（`test_4body_*`
   均为 `gamma Kp Km eta` 或 `pip pim pi0 eta` 非全同）。补 4 体 identical 需要新造
   全同粒子 4 体拓扑（如双对全同或三同粒子）+ 对称相空间样本 + 交换对称/选择定则断言，
   预计配置设计与样本生成 0.5–1 天，超出本任务 B2 预算，故本次只记录评估结论，不硬凑。
2. **deep trans（P1）**：`with_deep_trans` 的 NLL 恒 1e30 未在本次修复；现有
   `test_nll_finite_with_deep_trans` 保持 `strict=True` xfail（修复后会自动 xpass 提醒移除），
   结构折叠由 `tests/debug/test_structure.py::test_deep_trans_folding_exact_count` 与
   `tests/scenarios/test_parameter_plan_analysis.py` 覆盖，不静默 skip。
3. **CUDA/多卡**：`eff4`、`trans_multi*`、`chains_exact` 的 GPU 数值容差按现有模式预留
   （CPU 严格 1e-9~1e-12，GPU 1e-5~1e-6），但本机无 GPU 未实测；建议 GPU 门禁跑一遍
   `tests/scenarios/test_chains_exact.py tests/scenarios/test_process_4body.py` 确认容差。
4. **运行时间**：`test_chains_exact.py` 44 s、`test_process_4body.py` 44 s（其中 `eff4` 16 s、
   两个 trans 4 体配置各 7–8 s 初始化）；属于 L3 可接受范围，未标 `slow`（`-m "not slow"`
   仍会运行；若 L3 预算收紧可将 `eff4` 标 `slow` 或拆分 4 体 FF 为 opt-in）。
5. **cut 数据维护**：`test_phsp_cut.dat` / `test_4body_phsp_cut.dat` 已入库（137 KB / 146 KB）；
   测试同时校验"cut 是 truth 子集 + 判据重算一致"，避免未来替换 truth 样本后静默失配。
6. **QA 审计项（已处理）**：
   - `test_process_4body.py` 两处断言（顶层 step 名含 `f1_*`、链串名含 `a2`）已修正为
     只查二级 step/独立参数槽；16:05 快照的 2 failed 已消失（复跑 17 passed）。
   - `test_chains_exact.py` 的复耦合比较已改为逐实部/虚部断言（`_assert_complex_close`），
     不再触发 complex→real 截断 warning，虚部映射错误可被抓住。
   - 新增 18 个测试函数已由 contracts-map 自动写入 `tests/migration_map.yaml::new_invariants`
     （source=track_b_physics，含配置说明）；3 个新 config 已入 `static_model_baseline`
     excluded_configs（其他任务完成）。
