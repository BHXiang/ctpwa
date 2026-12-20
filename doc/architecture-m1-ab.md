# CTPWA M1 clean-parent A/B 报告（parent `b901672` vs HEAD）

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

> 日期：2026-12-17（2026-12-18 复核）
> 分支：`refactor/model-runtime-m1`；基线 HEAD `60d3296`（M1 `83a4caf`/`32803dd`/`a2cbc88` +
> M2 `090e63a`/`21a5da8`/`60d3296`）；本轮 M1 底座修复代码/测试见提交 `364aaaf`，A/B 与
> 文档见后续证据提交。构建基于与提交相同的源码树（先构建后提交，故 build_info 为
> `60d3296-dirty`），最终构建见 §11。
> 相关：[doc/architecture-m1-notes.md](architecture-m1-notes.md) §7、
> [doc/architecture-m1-baseline.md](architecture-m1-baseline.md)、
> [doc/architecture-m2-notes.md](architecture-m2-notes.md) §3、
> [ARCHITECTURE_REFACTOR_PLAN.md](../ARCHITECTURE_REFACTOR_PLAN.md)
> 产物：`tests/baselines/ab_m1/`（紧凑归档）、`build/ab_m1_artifacts/`（完整捕获/原始 ROOT/日志，ignored）
> 脚本：`scripts/ab_m1_capture.py`、`scripts/ab_m1_parent_vs_head.py`

## 0. 摘要

本轮针对 session-69ecb 核验指出的证据链缺口，在 **clean parent `b901672`**（独立 git
worktree 构建、无 M1/M2 改动）与 **当前 HEAD**（含 M1+M2 与底座修复）之间做了可复现 A/B：

| 维度 | 覆盖 | 结果 |
|---|---|---|
| 数值 fingerprint（NLL/grad/Hessian） | 7 配置（`simple`/`with_trans`/`flatte`/`gs`/`interp`/`ident2`/`ident3`） | **全部一致**：NLL max\|Δ\|=0，grad ≤2.1e-11，Hessian ≤2.3e-13，坏点数 0；parent/HEAD 各自对 `fingerprint-baseline-v0.3.27.json` 也全部一致 |
| 静态模型摘要 + 默认打印 | 17 配置（含 `simple`/`with_trans`/`custom`/`constraints_fix`/`constraints_equal`(var_equal)/`trans_multi`/`example`） | 公共字段/链结构/`exactchains` 除**预期差异**外完全一致；**无未预期差异**（0 项） |
| ROOT 输出 (`writeResult`) | 4 配置 × 2 模式（`is_saved_weight=0/1`） | 对象名/类名/树分支与类型/矩阵/`legends`/`integrals`/逐事件 `saved_weight` 树**数值逐位相同**（max\|Δ\|=0，branch sha256 全等） |
| M1 新增 API | 17 配置 | parent 无（N/A）；HEAD `errors/profile/parameterPlan(0/1)` 自洽检查全通过 |

**预期有意差异**（详见 §6）：B2 theta 元数据修正、`print(3)` 末尾新增 `Theta params` 段、
`example` K1_1410 恢复、M1 新增 API 字段。
**非预期回归**：**0 项**。

> 说明：本报告数据来自 **final** 捕获——HEAD `_cpu.so` 由 lead 在 host-model/small-fixes
> 生产代码定稿后重建（`git_revision=60d3296-dirty`, `build_time=2026-12-17T16:34:18Z`；
> `git describe`: `v0.3.30-22-g60d3296-dirty`；构建日志 `build/m1_foundation_cpu_build.log`；
> 工作树 37 项改动含本轮底座修复）。**final 产物已写入 `tests/baselines/ab_m1/`**；
> 此前 prefinal 捕获（`090e63a-dirty / 14:08:45Z`）结论相同，保留在
> `build/ab_m1_artifacts/prefinal*/`（ignored）供溯源。

> 脱敏说明：`tests/baselines/ab_m1/` 归档与本文命令中的本机绝对路径已替换为
> `<repo>`/`<parent_worktree>`/`<ab_artifacts>`/`<conda-env>` 占位；未脱敏的原始捕获 JSON、
> 原始 ROOT 文件与完整日志保留在 ignored 的 `build/ab_m1_artifacts/final/`。

---

## 1. 为什么做 clean-parent A/B

评审确认 M1 证据链存在以下缺口：golden 后置（先改代码后捕获）、缺少真正的 clean-parent
对照、没有默认打印/ROOT 输出的 A/B、`fingerprint-baseline-v0.3.27.json` 虽已覆盖 7 配置但
被质疑“只验证了 simple”，以及 GPU benchmark 未归档。本轮补齐：

1. **clean parent**：`git worktree add --detach build/ab_parent b901672` 并在独立 build
   目录编译 CPU `_cpu.so`，得到 `git_revision=b901672`（非 dirty）的 parent 二进制；不污染
   主工作树，也不与 lead 的构建冲突。
2. **可复现脚本**：同一份 `scripts/ab_m1_capture.py` 在 parent/HEAD 各自环境下运行；
   `scripts/ab_m1_parent_vs_head.py` 负责驱动、比较、分类并写紧凑归档。
3. **三类 A/B**：数值 fingerprint、公开静态摘要与 `print*` 输出、`writeResult` ROOT 输出；
   差异按“预期（有文档依据）”与“非预期回归”分类，后者任一出现则脚本退出码 1。
4. **历史基线互证**：parent/HEAD 分别与 `fingerprint-baseline-v0.3.27.json` 比较；再结合
   lead 的 GPU 7 配置 fingerprint 对照（§9），覆盖“仅 simple”的质疑。

---

## 2. 环境、构建与复现命令

### 2.1 构建

| 侧 | 代码 | 构建信息（`ctpwa.build_info()`） | 说明 |
|---|---|---|---|
| parent | clean `b901672`（detached worktree `build/ab_parent`；commit `b901672daed1687ccfb83c5d2d155fda814ba2fa`） | `backend=cpu, precision=double, complex_bytes=16, git_revision=b901672, build_time=2026-12-17T16:08:11Z, has_cuda=false` | 独立 build 目录；`EXIT=0`；45 个编译步、343 条既有编译 warning（`-Wsign-compare`/`-Wunused-*` 等，无 error）；耗时约 2 分 29 秒（00:08:11→00:10:40 本地）；日志 `build/ab_parent/build/ab_parent_build.log` |
| HEAD（final，本报告数据） | 工作树：`60d32965b9128947469a8d5820a8aefe11e58455` + 37 项未提交改动（host-model/small-fixes 生产代码 + 文档/测试/产物）；`git describe = v0.3.30-22-g60d3296-dirty` | `backend=cpu, precision=double, complex_bytes=16, git_revision=60d3296-dirty, build_time=2026-12-17T16:34:18Z, has_cuda=false` | lead 在 host-model/small-fixes 落盘并审查后重建；`_cpu.so` 5,564,152 B（00:35:42 本地）；构建日志 `build/m1_foundation_cpu_build.log`；**未在 A/B 进程内重建** |
| HEAD（prefinal，历史对照） | 工作树（`60d3296` + 当时的底座修复改动；`.so` 构建于 `090e63a-dirty`） | `backend=cpu, precision=double, complex_bytes=16, git_revision=090e63a-dirty, build_time=2026-12-17T14:08:45Z, has_cuda=false` | 旧 CPU `.so`（22:09 本地构建）；prefinal 结论与 final 一致（fingerprint 7/7、静态/ROOT 仅预期差异），保留在 `build/ab_m1_artifacts/prefinal*/` |

parent 构建命令（一次性；独立 worktree，不影响主工作树）：

```bash
git worktree add --detach build/ab_parent b901672
cd build/ab_parent && CTPWA_BACKEND=cpu MAX_JOBS=4 python3 setup.py build_ext --inplace
# 日志: build/ab_parent/build/ab_parent_build.log
```

> 构建日志如实保留；parent 构建未失败，无需要绕过的编译问题。`git_revision=b901672` 证明
> 构建来自 clean parent（`dirty` 标志为空）；`setup.py` 的 `_write_build_info_header()` 在
> worktree 内运行，写入 `<worktree>/build/generated`，不污染主工作树。
>
> **final 捕获时间**（UTC）：parent `2026-12-17T16:35:54Z`、HEAD `16:36:03Z`，比较/manifest
> 生成 `16:37:06Z`；全流程 73.0 s（parent capture 9.2 s、head capture 15.2 s、parent
> fingerprint 15.7 s、head fingerprint 28.5 s、比较/写归档约 4 s）。HEAD `_cpu.so` 为 lead
> 最终重建（`build_time=2026-12-17T16:34:18Z`，`git_revision=60d3296-dirty`）；工作树含
> 37 项未提交改动（生产代码 + 测试 + 文档/产物），故 revision 带 `-dirty`，**代码基线与
> `60d3296` + 本轮底座修复一致**。

### 2.2 环境

- 平台：`Linux-6.18.33.1-microsoft-standard-WSL2-x86_64-with-glibc2.43`，16 logical CPU
- Python 3.12.13；torch 2.12.0+cu132；numpy 2.4.4；uproot 5.7.4（ROOT 仅用于生成；比较用 uproot）
- 后端：**CPU**（`torch.cuda.is_available() == False`；`backend=cpu, precision=double`）
- 所有捕获在各自树的 `tests/` 下运行：`PYTHONPATH=<树根>`、`CTPWA_QUIET=1`；保证
  `./data/...` 相对路径解析一致，并确保加载目标树的 `ctpwa/_cpu.so`（脚本校验
  `ctpwa.__file__` 位于对应根目录下）。

### 2.3 命令

```bash
# 1) clean-parent worktree + CPU 构建（见 §2.1）
# 2) 完整 A/B（captures + fingerprint + 比较 + 写 tests/baselines/ab_m1/）
python3 scripts/ab_m1_parent_vs_head.py
# 3) 只复用 build/ab_m1_artifacts/ 重跑比较（不重跑捕获/指纹）
python3 scripts/ab_m1_parent_vs_head.py --reuse

# 也可以单步运行（与脚本内部等价；parent 侧注意 cwd/PYTHONPATH）
cd build/ab_parent/tests && PYTHONPATH=.. CTPWA_QUIET=1 \
  python3 <repo>/scripts/ab_m1_capture.py \
    --label parent --out <work>/capture_parent.json --root-dir <work>/root_parent
cd tests && PYTHONPATH=.. CTPWA_QUIET=1 \
  python3 ../scripts/ab_m1_capture.py --label head --out <work>/capture_head.json --root-dir <work>/root_head
# fingerprint（同一份 HEAD 脚本用于两侧，保证判据一致；cwd 各自 tests）
cd build/ab_parent/tests && PYTHONPATH=.. CTPWA_QUIET=1 python3 <repo>/scripts/ab_fingerprint.py --out <work>/fingerprint_parent.json
cd tests && PYTHONPATH=.. CTPWA_QUIET=1 python3 ../scripts/ab_fingerprint.py --out <work>/fingerprint_head.json
python3 scripts/ab_fingerprint.py --compare <work>/fingerprint_parent.json <work>/fingerprint_head.json
```

`scripts/ab_m1_parent_vs_head.py` 默认参数：

- `--parent-root build/ab_parent`，`--head-root .`，`--out-dir tests/baselines/ab_m1`，
  `--work-dir build/ab_m1_artifacts`
- 静态/打印 17 配置：`simple, with_trans, no_trans, custom, constraints_fix, constraints_equal,
  constraints_range, trans_multi, trans_multi_step, flatte, interp, ident2, ident3, dupjp,
  free_phsp, nested_free, example`
- ROOT 4 配置：`simple, with_trans, constraints_equal, custom`
- fingerprint 7 配置：`simple, with_trans, flatte, gs, interp, ident2, ident3`
- ROOT 数值容差：`rtol=1e-9, atol=1e-12`（实际 max\|Δ\|=0）；fingerprint 判据沿用
  `scripts/ab_fingerprint.py`（`rel_tol=1e-7, atol_scale=1e-8, abs_floor=1e-10`；单耦合模型
  跳过解析恒 0 的 `grad[0]` 相位方向）。

---

## 3. 7 配置数值 fingerprint A/B

方法：固定 seed `20240917` 在 CPU 生成参数向量（`v_0=1+0i`，其余耦合确定，theta 用标称值），
对每个配置记录 NLL、对参数的梯度、完整 Hessian。判据逐元素
`|Δ| ≤ max(1e-8·‖v‖∞, 1e-10) + 1e-7·max(|a|,|b|)`；单耦合配置跳过 `grad[0]`（整体相位方向，
解析恒 0，只有舍入噪声）。完整比较输出：`tests/baselines/ab_m1/fingerprint_compare*.txt`。

### 3.1 parent vs HEAD（final `60d3296-dirty`）

| 配置 | nVec / nTheta | NLL max\|Δ\| | grad max\|Δ\| | Hessian max\|Δ\| | 坏点数 | 状态 |
|---|---|---:|---:|---:|---:|---|
| simple | 1 / 2 | 0.000e+00 | 1.819e-11 | 0.000e+00 | 0 | ok |
| with_trans | 4 / 4 | 0.000e+00 | 5.002e-12 | 0.000e+00 | 0 | ok |
| flatte | 1 / 3 | 0.000e+00 | 1.091e-11 | 0.000e+00 | 0 | ok |
| gs | 1 / 2 | 0.000e+00 | 5.457e-12 | 0.000e+00 | 0 | ok |
| interp | 1 / 0 | 0.000e+00 | 9.861e-32 | 2.274e-13 | 0 | ok |
| ident2 | 1 / 2 | 0.000e+00 | 2.092e-11 | 0.000e+00 | 0 | ok |
| ident3 | 1 / 2 | 0.000e+00 | 1.683e-11 | 0.000e+00 | 0 | ok |
| **合计** | — | **0.000e+00** | **≤2.092e-11** | **≤2.274e-13** | **0** | **全部一致** |

结论：`ab_fingerprint.py --compare` 退出码 0、输出“全部一致”；`tests/baselines/ab_m1/`
同时归档 parent/HEAD 两份 fingerprint（各约 7.7 KB）与比较原文。

### 3.2 与历史 `fingerprint-baseline-v0.3.27.json` 互证

| 比较 | NLL max\|Δ\| | grad max\|Δ\| | Hessian max\|Δ\| | 坏点数 | 结论 |
|---|---:|---:|---:|---:|---|
| v0.3.27 baseline vs parent `b901672` | 1.137e-13 | 2.638e-11 | 2.547e-11 | 0 | 全部一致 |
| v0.3.27 baseline vs HEAD（final） | 1.137e-13 | 3.274e-11 | 2.547e-11 | 0 | 全部一致 |

> 历史基线本身覆盖 7 配置（不是仅 simple）；clean-parent 与 HEAD 三方一致，回应评审对
> “仅 simple”覆盖面的质疑。GPU 7 配置 fingerprint 由 lead 轮另行对照
> `fingerprint-baseline-gpu-sm120.json`（NLL ≤4.5e-13、grad ≤2.7e-12、hess ≤2.5e-10，
> 坏点数 0），见 §9。

---

## 4. 静态摘要与默认打印 A/B（17 配置）

### 4.1 捕获字段

- **公共 API**（parent 与 HEAD 均有）：`isValid`、`nAmplitudes`、`nFreeParams`、
  `amplitudeNames`、`resonanceNames`、`paramNames`、`resonanceParamNames`、
  `hasCouplingMatrix`、`exactchains()`、`amplitudes()`、`chains()` 逐链
  （`name/topology/steps/intermediates/amplitude_names/amplitudes/exactchains/counts`）；
  构造期 stdout/stderr。
- **默认打印**（fd 级重定向捕获 C++ 原始输出）：`print(0)`、`print(1)`、`print(2)`、
  `print(3)`、`summary()`、`printParamNames()`、`printExactChains()`，以及每条链的
  `ChainView.print()`。
- **HEAD 新增 API**（parent 无，标 N/A）：`errors()`、`profile()`、
  `parameterPlan(0)`/`parameterPlan(1)`（`nVector/nTheta/nParams/paramNames/
  couplingParamNames/thetaParamNames/theta slots/coupling kind/profile`）。

`example` 使用 `../example/config.yml`；其余为 `configs/<name>.yml`（cwd = 对应树 `tests/`）。
所有 17 配置在 parent/HEAD 均构造成功（`construct.ok=true`）。

### 4.2 逐配置结论

表中 `nAmp / nTheta / chains` 为 HEAD 值（parent 除 `example` 外相同）；`chain counts` 为
HEAD 每链 `[ints, res, chains, waves]`。

| 配置 | nAmp / nTheta / chains | chain counts | 预期字段差异 | 预期打印差异 | 判定 |
|---|---|---|---|---|---|
| simple | 1 / 2 / 1 | `[1,1,1,1]` | — | `print_3`（Theta 段） | expected |
| with_trans | 6 / 4 / 3 | `[1,2,2,2]`×3 | `resonanceParamNames`（B2 去重 6→4） | `print_0/1/2/3`、`summary`、`printParamNames`（theta 行） | expected |
| no_trans | 6 / 4 / 3 | `[1,2,2,2]`×3 | `resonanceParamNames`（B2 去重 6→4） | 同上 | expected |
| custom | 1 / 4 / 1 | `[1,1,1,1]` | — | `print_3` | expected |
| constraints_fix | 2 / 3 / 1 | `[1,2,2,2]` | `resonanceParamNames`（B2 去掉 fix_var 的 `r1_mass` 4→3） | `print_0/1/2/3`、`summary`、`printParamNames` | expected |
| constraints_equal (var_equal) | 2 / 3 / 1 | `[1,2,2,2]` | `resonanceParamNames`（B2 去掉 ghost `r2_mass` 4→3） | 同上 | expected |
| constraints_range | 2 / 4 / 1 | `[1,2,2,2]` | — | `print_3` | expected |
| trans_multi | 6 / 0 / 3 | `[2,3,2,2]`×3 | — | `print_3`（空 Theta 段） | expected |
| trans_multi_step | 24 / 0 / 3 | `[2,3,2,8]`×3 | — | `print_3`（空 Theta 段） | expected |
| flatte | 1 / 3 / 1 | `[1,1,1,1]` | — | `print_3` | expected |
| interp | 1 / 0 / 1 | `[1,1,1,1]` | — | `print_3` | expected |
| ident2 | 1 / 2 / 1 | `[1,1,1,1]` | — | `print_3` | expected |
| ident3 | 1 / 2 / 1 | `[1,1,1,1]` | — | `print_3` | expected |
| dupjp | 2 / 2 / 1 | `[1,2,2,2]` | — | `print_3` | expected |
| free_phsp | 2 / 0 / 1 | `[1,2,2,2]` | — | `print_3` | expected |
| nested_free | 19 / 12 / 2 | `[3,3,1,3]`, `[3,3,1,16]` | — | `print_3` | expected |
| example | 5 / 9 / 4 | `[1,3,3,2]`, `[1,1,1,1]`×3 | `nAmplitudes`/`nFreeParams`/`amplitudeNames`/`resonanceNames`/`paramNames`/`resonanceParamNames`/`amplitudes`/`chains`（K1_1410 恢复） | `print_0/1/2/3`、`summary`、`printParamNames`、`chain_1_print`、`chain_2_print` | expected |

**公共字段核对**：除上表列出的字段外，`isValid`、`hasCouplingMatrix`、`exactchains`（含
`example` 的 6 条 exact chains 在两侧相同）、`topology/steps/intermediates`、链数与链顺序
在 17 个配置全部一致。**非预期字段/打印差异：0 项**。

> 注：17 个配置全部显示“expected_diff”是因为 `print(3)` 统一多了 Theta params 段；若只看
> 模型字段与 `print(0/1/2)`，除 B2 的 4 个配置与 `example` 外，其余 12 个配置完全一致。

### 4.3 预期差异细节

#### (a) B2 theta 元数据修正

parent `b901672` 仍保留旧错误列表；HEAD 修正为与 AmpCalc slots 一致：

| 配置 | parent `resonanceParamNames` | HEAD `resonanceParamNames` |
|---|---|---|
| with_trans | `phi1680_mass, phi1680_width, K1_1410_mass, K1_1410_width, K1_1410_mass, K1_1410_width` | `phi1680_mass, phi1680_width, K1_1410_mass, K1_1410_width` |
| no_trans | 同上（同名共振重复） | 同上（去重 4 项） |
| constraints_fix | `r1_mass, r1_width, r2_mass, r2_width` | `r1_width, r2_mass, r2_width` |
| constraints_equal | `r1_mass, r1_width, r2_mass, r2_width` | `r1_mass, r1_width, r2_width` |

对应打印差异仅为 theta 计数/列表行，例如 `with_trans`：

```diff
-Constraints: 1 | Param names: 4 | Resonance theta: 6 (unique 4)
+Constraints: 1 | Param names: 4 | Resonance theta: 4 (unique 4)
```

`printParamNames` 同步去掉重复/被约束的 theta 行。`constraints_range`、`custom`、
`trans_multi*` 等 B2 未影响配置的 `resonanceParamNames` 与打印 theta 行完全一致。
**B2 是元数据/打印修正，不改变实际参数向量与物理输出**：parent/HEAD 的
`analysis.getFreeResParams()` 对相同配置一致，ROOT 输出数值逐位相同（§5）。

#### (b) `print(3)` 末尾新增 `Theta params (N):` 段（M1 打印增强，commit `83a4caf`）

所有 17 个配置的 `print(3)` 在 HEAD 末尾追加（0 theta 的配置也打印 `Theta params (0):`）：

```diff
 Param names (1):
   [0] Jpsi→eta+phi1680_phi1680→Kp+Km
+Theta params (2):
+  [0] phi1680_mass
+  [1] phi1680_width
```

`print(0/1/2)`、`summary()`、`printExactChains()` 本身不受此扩展影响（只受 B2/example 影响）。

#### (c) `example` K1_1410 恢复（M1 严格校验 + 取消注释）

parent `b901672` 的 `example/config.yml` 把 `K1_1410` 定义注释掉，但 `chain1` 的 `R_Keta`
仍引用它；旧版静默丢弃 `R_Keta` 链的波并输出警告：

- parent 构造 stderr：`[ctpwa] warn: trans 约束 [R_Keta_0, ...] 的名字 "R_Keta_0" 未匹配到任何链; 忽略该名字`（138 字符）；
- HEAD 构造 stderr：空。
- parent：`nAmplitudes=3`、`nFreeParams=3`、`resonanceParamNames` 7 项（无 K1_1410）、
  `R_Keta_0/1` 链 `waves=0`；HEAD：`nAmplitudes=5`、`nFreeParams=4`、theta 9 项（含
  `K1_1410_mass/width`）、`R_Keta_0/1` 链 `waves=1`。
- `exactchains`（6 条）在两侧相同；`chain2`（`R_pipi`）等其它链不受影响。
- HEAD 的 `K1_1410` 物理确认见 `example/config.yml` 注释与
  `doc/architecture-m1-baseline.md` §9：`J^P=1^-`、`[1.414, 0.232]` 对应 K*(1410)-like 态
  （非 `1^+` K1(1400)）；名称/tex 为兼容保留的历史命名。

#### (d) M1 新增 API（parent N/A）

parent 无 `errors/profile/parameterPlan`（`api_present` 全 false，记录为 N/A）；HEAD 17 配置
全部存在且通过自洽检查（见 §7）。`example` 的 HEAD `errors=[]`、`isValid=true`。

---

## 5. ROOT 输出 A/B（`writeResult`）

### 5.1 方法

- 配置：`simple`、`with_trans`、`constraints_equal`、`custom`。
- 参数：与 fingerprint 相同的固定 seed `20240917` 参数向量（`make_params`）；两侧
  `params` 逐值相等（`params_equal=true`）。
- 调用：`ana.writeResult(p, "…_writeResult_0.root", 0)` 与
  `ana.writeResult(p, "…_writeResult_sw.root", 1)`（`is_saved_weight=1`）。
- 提取/比较：uproot 5.7.4 读取对象名、类名、TTree 分支顺序/类型/长度/数值；TMatrix 读
  `fNrows/fNcols/fElements`；大逐事件树比较采样点、min/max/mean/sum、首尾值，并比较
  float64 规范化字节的 sha256；容差 `rtol=1e-9, atol=1e-12`。
- 原始 ROOT 文件保留在 ignored 的 `build/ab_m1_artifacts/…/root_*`，**不提交**；归档只放摘要。

### 5.2 对象清单与数值

`writeResult(is_saved_weight=0)` 对象：`legends`（TTree）、`interference_rec`
（TMatrixT<double>）、`integrals`（TTree）。`is_saved_weight=1` 额外含 `saved_weight`（TTree）。

| 配置 | nVec / nTheta | 文件（`_0` / `_sw`）parent/head 大小 (bytes) | 对象与分支 | `interference_rec` | `integrals`（两侧相同） | `saved_weight` | 结论 |
|---|---|---|---|---|---|---|---|
| simple | 1 / 2 | 8262/8245；1080232/1080211 | `legends`[`legend`]；`interference_rec`；`integrals`[`N_rec,W_rec,N_gen,W_gen,npartials`]；`saved_weight` 10000×18 分支 | 1×1，max\|Δ\|=0（值 `1.0`） | N_rec=10000, W_rec=344261.5896838784, N_gen=0, W_gen=0, npartials=1 | 10000 entries, 18 branches, max\|Δ\|=0, sha256 全等 | 逐位相同 |
| with_trans | 4 / 4 | 8517/8502；1462205/1462191 | 同上；`saved_weight` 10000×23 分支 | 6×6，max\|Δ\|=0（首元素 `0.21515116971857767, -0.035121119164065254, …`） | N_rec=10000, W_rec=250547.40773504437, N_gen=0, W_gen=0, npartials=6 | 10000 entries, 23 branches, max\|Δ\|=0, sha256 全等 | 逐位相同 |
| constraints_equal | 2 / 3 | 8330/8315；1156924/1156911 | 同上；`saved_weight` 10000×19 分支 | 2×2，max\|Δ\|=0（`0.783285731956204, 0.20087313161529502, …`） | N_rec=10000, W_rec=439509.58844112343, N_gen=0, W_gen=0, npartials=2 | 10000 entries, 19 branches, max\|Δ\|=0, sha256 全等 | 逐位相同 |
| custom | 1 / 4 | 8262/8245；1080231/1080207 | 同上；`saved_weight` 10000×18 分支 | 1×1，max\|Δ\|=0（值 `1.0`） | N_rec=10000, W_rec=347961.58211183455, N_gen=0, W_gen=0, npartials=1 | 10000 entries, 18 branches, max\|Δ\|=0, sha256 全等 | 逐位相同 |

- **`legends` 内容相同**（逐项）：simple `['\\phi(1680) \\eta']`；with_trans 6 项
  `['\\phi(1020)\\eta', '\\phi(1680)\\eta', 'K_{1}(1410)^{-}K^{+}', 'K_{1}(1680)^{-}K^{+}',
  'K_{1}(1410)^{+}K^{-}', 'K_{1}(1680)^{+}K^{-}']`；constraints_equal
  `['R_1 \\eta', 'R_2 \\eta']`；custom `['R_{custom} \\eta']`。
- **文件大小**两侧相差 13–24 字节，来自 ROOT 元数据/TTree 写入簿记；**数值载荷逐位
  相同**（矩阵元素、integrals 值、全部逐事件分支的 float64 字节 sha256 均一致）。
- 注：本次 A/B 不传 `hessian`，故 `interference_rec_err`/`interference_gen_err` 未产生
  （`simple` 为“无自由耦合方向，跳过”；其它配置参数误差矩阵未写出）；`writeResult` 的
  误差矩阵路径由既有 `test_write_result_robustness.py` 覆盖，未纳入本 ROOT A/B。

---

## 6. 差异分类汇总

### 6.1 预期有意差异（全部有文档/代码依据）

| 类别 | 涉及配置 | 证据/原因 | 文档依据 |
|---|---|---|---|
| B2 theta 修正 | `with_trans`、`no_trans`、`constraints_fix`、`constraints_equal` | parent 旧列表（重复/fix_var/ghost）；HEAD 与 AmpCalc slots 一致；打印 theta 行同步 | m1-notes §1.2/§3.3；m1-baseline §3.7；`tests/test_parameter_plan.py` 等 |
| `print(3)` Theta params 段 | 全部 17 配置 | M1 `83a4caf` 打印增强；parent 无该段 | m1-notes §1.2；本报告 §4.3(b) |
| `example` K1_1410 恢复 | `example` | parent 定义被注释→R_Keta 链 waves=0、amps 3、theta 7、stderr 警告；HEAD 恢复后 amps 5、theta 9、waves=1；`exactchains` 不变 | m1-notes §4 迁移项；m1-baseline §9；`example/config.yml` 注释 |
| M1 新增 API | 全部 17 配置 | `errors/profile/parameterPlan` 仅 HEAD 存在；parent 记录为 N/A | m1-notes §1.2/§1.3；本报告 §7 |

### 6.2 非预期回归

**0 项**：
- 静态公共字段：未命中预期规则的差异 0；
- 默认打印（含链 print）：未命中预期规则的差异 0；
- 构造期 stdout/stderr：除 `example` 的预期 parent 告警外 0；
- fingerprint：7 配置 0 坏点，compare 退出码 0；
- ROOT：4 配置×2 模式对象名/类/分支/类型/数值 0 差异；
- HEAD 新增 API 自洽检查 0 失败。

若任一项出现，`scripts/ab_m1_parent_vs_head.py` 会写入 `static_compare.json`/
`root_compare.json` 的 `unexpected_diff_list` 并以退出码 1 结束。

---

## 7. HEAD 新增 API 自洽核对（17 配置）

对每个 HEAD 配置检查（全部通过）：

- `errors() == []`（所选配置均为有效配置）；`api_present` 三项均 true；
- `profile()` 与静态字段一致：`nChains==len(chains)`、`nAmplitudes==nAmplitudes`、
  `nTheta==len(resonanceParamNames)`、`nWaves==nBlocks`；
- `parameterPlan(0)`：`paramNames == couplingParamNames + thetaParamNames`、
  `couplingParamNames == DecayInfo.paramNames`、`nVector == nFreeParams`、
  `nParams == 2*nVector + nTheta`、`thetaParamNames == resonanceParamNames`、
  theta slots 数量/名字/边界（`lower ≤ init ≤ upper`）；`profile` 与 `DecayInfo.profile()` 相同；
- `parameterPlan(1)`（VSPACE）：theta 与 profile 与 plan(0) 相同（不重展开物理模型）、
  `paramNames == couplingParamNames + thetaParamNames`、`nAmps == nAmplitudes`、
  `couplingParamNames ⊆ amplitudeNames`；
- `CouplingMap.kind`：`trans_multi_step`、`nested_free` 的 FREEPARAMS 为
  `multiplicative_chain_x_step`（`nStepFree>0`，ADR-1），VSPACE 为 `complex_linear`；其余
  所列配置为 `complex_linear`。

代表性摘要：

| 配置 | profile nChains/nWaves/nAmps/nTheta | plan0 nVec/nTheta/nParams, kind | plan1 nVec/nTheta/nParams, kind | VSPACE 耦合名数 |
|---|---|---|---|---|
| simple | 1/1/1/2 | 1/2/4, complex_linear | 1/2/4, complex_linear | 1 |
| with_trans | 3/6/6/4 | 4/4/12, complex_linear | 4/4/12, complex_linear | 4 |
| custom | 1/1/1/4 | 1/4/6, complex_linear | 1/4/6, complex_linear | 1 |
| constraints_fix | 1/2/2/3 | 2/3/7, complex_linear | 2/3/7, complex_linear | 2 |
| constraints_equal | 1/2/2/3 | 2/3/7, complex_linear | 2/3/7, complex_linear | 2 |
| trans_multi | 3/6/6/0 | 2/0/4, complex_linear | 2/0/4, complex_linear | 2 |
| trans_multi_step | 3/6/24/0 | 6/0/12, multiplicative_chain_x_step | 8/0/16, complex_linear | 8 |
| flatte | 1/1/1/3 | 1/3/5, complex_linear | 1/3/5, complex_linear | 1 |
| interp | 1/1/1/0 | 1/0/2, complex_linear | 1/0/2, complex_linear | 1 |
| nested_free | 2/2/19/12 | 9/12/30, multiplicative_chain_x_step | 19/12/50, complex_linear | 19 |
| example | 4/6/5/9 | 4/9/17, complex_linear | 4/9/17, complex_linear | 4 |

（全部 17 配置明细见 `tests/baselines/ab_m1/static_compare.json` 的 `head_m1_added`。）

---

## 8. 产物与复现

### 8.1 提交归档：`tests/baselines/ab_m1/`（紧凑，仅 JSON/文本）

| 文件 | 内容 | 约大小 |
|---|---|---:|
| `manifest.json` | parent/HEAD build_info、git/环境、cwd/命令、配置清单、容差、分类规则、脚本 sha256、输出文件清单、总体判定 | ~12 KB |
| `fingerprint_parent.json` / `fingerprint_head.json` | 7 配置 fingerprint 原始值（NLL/grad/Hessian） | ~7.7 KB each |
| `fingerprint_compare.txt` | parent vs HEAD 比较输出 | ~1.7 KB |
| `fingerprint_compare_v0.3.27_parent.txt` / `_head.txt` | 各自对历史 v0.3.27 基线的比较输出 | ~1.7 KB each |
| `static_compare.json` | 17 配置逐字段/打印比较、差异分类、HEAD 新增 API 摘要、链计数 | ~71 KB |
| `root_compare.json` | 4 配置×2 模式对象/分支/数值与差异（矩阵/小树完整值，逐事件树统计+sha 摘要） | ~29 KB |
| `summary.txt` | 人读摘要（构建、fingerprint、静态分类、ROOT、总体判定） | ~11 KB |

### 8.2 ignored 中间产物：`build/ab_m1_artifacts/`

- 完整捕获 JSON（含全部打印原文、完整链/参数/`saved_weight` 采样统计）、原始 ROOT 文件
  （`root_*/*.root`，约 1–1.5 MB/文件）、捕获/指纹日志、比较结果；
- parent worktree 与构建日志：`build/ab_parent/build/ab_parent_build.log`；
- 这些文件位于 `.gitignore` 的 ignored 区域，**不提交**；归档只保留 §8.1 紧凑产物。
- `--out-dir`/`--work-dir` 可改；复现命令见 §2.3。final 完整复跑 73.0 s（parent capture
  9.2 s、head capture 15.2 s、parent fingerprint 15.7 s、head fingerprint 28.5 s、比较/写归档
  约 4 s；parent 构建另约 2.5 分钟）。

---

## 9. 历史基线、GPU 与相关证据

- **CPU 历史基线**：`tests/baselines/fingerprint-baseline-v0.3.27.json`（7 配置）与
  `fingerprint-baseline-gpu-sm120.json` 均早于 M1；本轮两者都参与互证（§3.2），
  clean-parent/HEAD 与 v0.3.27 三方一致。
- **GPU 单卡（最终，2026-12-18 收口）**：
  - 环境：NVIDIA RTX 5060 8 GB（sm_120，CUDA 13.2），torch 2.12.0+cu132，ROOT 6.40.02；
  - 最终 CUDA 构建：`_cuda.so` build_time `2026-12-17T16:54:56Z`（`git_revision=60d3296-dirty`；
    常规 bash `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6`；`gpu_run` 后台构建会被 ~5 min 信号
    终止，故改用常规 bash；日志 `build/m1_foundation_cuda_build4.log`）；
  - **最终 GPU 门禁**：去重后 **756 passed, 10 skipped, 1 xfailed**（不含 slow 755/10/1）：
    旧 6 批 269/9/1（b1 48+1xfail、b2 12+2skip、b3 45+3skip、b4 43、b5 22、b6 99+4skip，
    b6 含新增 `test_fit_mode` 8）+ M1 模型/计划批 233 + M1 基线批 92/1 + M2 运行期 121 +
    M2 G2B 40 + GPU slow 1（5:16）。**M2 合并时历史记录为 717/10/1**（m2-notes §3）；
  - **M2 hotfix 后最终 GPU 门禁（2026-12-18，提交 `42a9921`；M1 底座修复的 756/10/1 保留为
    hotfix 前历史）**：去重后 **775 passed, 10 skipped, 1 xfailed** = 旧 6 批 269/9/1
    （b4 在 8GB 卡上拆 b4a 38 + b4b 5 = 43，既有显存压力非 hotfix 引入）+ M1 模型/计划 234
    （m1a 49 = pure_host 28+model_host 6+arch 10+precheck 5；m1b 185 = parameter_plan 96+
    config 89）+ M2 运行期 126 + M2 状态/写结果 45 + `test_device_leak.py` 8 + M1 基线 92/1 +
    GPU slow 1；构建 `50b00aa-dirty / 2026-12-18T12:42:25Z`（直接 ninja 25 targets + setup.py
    link）；**post-hotfix M1 回归 PASS**（`build/m2_post_hotfix_ab/out`：fingerprint 7/7、
    静态 expected=57/unexpected=0、ROOT 4/4 逐位一致；历史 `tests/baselines/ab_m1/` 归档不变）；
    详见 m2-notes §3.6/§4.3；
  - GPU 7 配置 fingerprint 对 `fingerprint-baseline-gpu-sm120.json` 一致
    （NLL ≤4.5e-13、grad ≤2.7e-12、hess ≤2.5e-10，0 坏点；lead 轮记录）。
- **GPU 小样本 benchmark（已归档；2026-12-18 M2 hotfix 构建重跑覆盖）**：
  `tests/baselines/benchmark_baseline_gpu_sm120.json`（19,410 B；最新 captured
  `2026-12-18T13:49:45Z`；`backend=cuda`；build_info `git_revision=50b00aa-dirty,
  build_time=2026-12-18T12:42:25Z, has_cuda=true`；单卡 NVIDIA GeForce RTX 5060 8 GB /
  sm_120；默认 4 配置 `simple`/`with_trans`/`eff2`/`ident4`；`repeats_nll=5, repeats_grad=5,
  repeats_hessian=3`；参数 seed 20240917；耗时 19.32/38.79/27.61/21.33 s）。**M1 时首次归档
  值**（captured `2026-12-17T17:23:08Z`；19,388 B；cuda `60d3296-dirty / 16:54:56Z`；旧 NLL
  中位数 1.259/2.421/1.389/2.086 ms）已被覆盖，仅作历史；非 benchmark 的 M1 A/B 证据不
  受影响。结果（中位数，2026-12-18 M2 hotfix 构建）：

| 配置 | 事件数（phsp/data/bkg/truth） | nAmp/nPolar | nVec/nTheta | init (ms) | NLL (ms) | grad (ms) | Hess (ms) | FF (ms) | writeResult (ms) | RSS delta (MB) | CUDA peak (B) | NLL 值 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| simple | 10000/1000/100/— | 1/3 | 1/2 | 11781 | 1.188 | 1.529 | 21.004 | — | 207.2 | 878 | 5120 | 1195.621162 |
| with_trans | 10000/1000/100/— | 6/3 | 4/4 | 31844 | 1.257 | 1.714 | 22.763 | — | 477.0 | 1132 | 6656 | 302.878996 |
| eff2 | 10000/1000/100/10000 | 2/3 | 2/4 | 16432 | 1.253 | 1.625 | 17.046 | 86.59 | 259.7 | 1144 | 9216 | 741.889220 |
| ident4 | 10000/800/100/— | 6/9 | 5/4 | 14307 | 2.046 | 3.222 | 32.391 | — | 502.9 | 1131 | 7680 | 643.435802 |

  它是**单卡小样本 benchmark，不是大样本性能基线，也不是多卡 Gate**：
  `multi_gpu_boundary={num_devices:1, backend:cuda, gpu_path_tested:true,
  multi_gpu_tested:false}`，note 已按 backend 区分（CUDA 明确写出 single-GPU small-sample/
  非多卡 Gate；CPU 原说明不变；结构化字段不变）。GPU `init` 含首次 JIT/module 加载
  （11.8–31.8 s），与 CPU `init` 不可直接比；本小样本 NLL/grad 与 CPU 同量级，不代表大样本
  性能；未做 profiler 核实的完整 per-cas launch 配置与 GPU 峰值显存/多卡注释。与同口径
  CPU benchmark（`benchmark_baseline_cpu.json`）的 NLL 相对差 ≤6.8e-9（hybrid float2 vs
  double）。M2 轮的过程版本 `build/benchmark_baseline_gpu.json`（`32803dd-dirty`,
  simple/eff2）仅作历史记录；详见 `doc/architecture-m1-baseline.md` §6。
- **M1 底座修复的最终门禁（2026-12-18 收口）**：
  - CPU 全量 `JOBS=5 bash scripts/run_tests_parallel.sh` → **781 passed, 63 skipped,
    0 failed, 0 errors** + 1 xfailed（既有 `with_deep_trans`，不计入 passed；单跑
    `test_numerical` 37 passed/1 xfailed）；CPU slow 7 配置 1 passed（1:47）；
  - C++ host：纯 host `build_and_run.sh --pure-host-only` → **5940 checks, 0 failures**；
    `run_state_tests.sh` → **539 checks**；`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；golden `--check` → **CHECK OK: 34 configs match**；
  - GPU 单卡：**756 passed, 10 skipped, 1 xfailed**（含 slow 1；见上）；
  - 最终构建：CPU `60d3296-dirty / 16:34:18Z`、CUDA `60d3296-dirty / 16:54:56Z`（先构建后
    提交，源码树=最终提交树）；M2 的既有验证记录不变（717/10/1 保留为 M2 历史）。以上为
    M1 底座修复/hotfix 前历史；**M2 hotfix 后最终门禁（提交 `42a9921`）**：CPU 全量
    794/63/0/0 + 1 xfailed、纯 host 11975 checks、state 611、golden 34 configs match、单卡
    GPU 775/10/1、post-hotfix M1 A/B PASS（`build/m2_post_hotfix_ab/out`）；详见 m2-notes
    §3.6/§4.3。

---

## 10. 未覆盖项与仍未闭环的 G0/G1 条件

### 10.1 本次 A/B 未覆盖

1. **只有 CPU double 后端**：A/B 不覆盖 CUDA kernel/GPU 计时/显存；GPU 证据来自 M2 轮的
   门禁/fingerprint 与小样本 benchmark（单卡），不是本 A/B 的 clean-parent GPU 对照。
2. **ROOT 覆盖范围**：4 配置、默认 `writeResult`（`is_saved_weight=0/1`）；未含
   `interference_*_err`（需 Hessian）、直方图/Plot 配置（`plot_obs`）、`writeInterfResult`
   逐事件干涉树、多卡/流式 `CTPWA_WR_BATCH`/`free_phsp` 变体；后者由既有测试覆盖。
3. **静态/打印覆盖范围**：17 个有效配置；未覆盖无效配置的 A/B（`config_validation` 测试
   覆盖）、外部文件/过滤类配置、`custom_p17`/高极化等 stress 配置；`print(3)` 之外的
   `ChainView` 未逐链打印（除 example 链）；Python 层打印格式（非 C++ print）不在 A/B。
4. **parent/HEAD 编译差异**：两侧均为默认 CPU double 构建、环境相同、构建时间不同；观测到
   的 grad/Hessian 抖动（final：≤2.1e-11/2.3e-13）为归约/舍入级（逐次运行本身也有
   ~1e-11 抖动）；ROOT 逐位一致。
5. **prefinal → final**：prefinal（`090e63a-dirty`）与 final（`60d3296-dirty`）两次捕获
   结论一致（见 §11）；若今后最终重建后再出现非预期差异，应视为阻塞问题。

### 10.2 最终门禁、G0/G1 剩余条件与签收状态

- **最终重建后的门禁复跑**：**已完成**——CPU 全量 781/63/1、CPU slow 1 passed、C++ host
  （纯 host 5940 checks / state 539 checks / full `build_and_run.sh` rc=0，日志
  `build/m1_foundation_build_and_run.log`）、golden 34 configs
  match、GPU 单卡 756/10/1（含 slow 1）；明细见 §9/§11 与 `doc/architecture-m1-baseline.md`
  §7.2/§11。**以上为 M1 底座修复/hotfix 前历史**；M2 hotfix 后最终门禁（提交 `42a9921`）为
  CPU 794/63/0/0 + 1 xfailed、纯 host 11975/0、state 611、golden 34、单卡 GPU 775/10/1，
  post-hotfix M1 回归 PASS（m2-notes §3.6/§4.3）。
- **final clean-parent A/B**：**已完成**（本报告 §11；产物 `tests/baselines/ab_m1/`）。
- **G0 剩余缺口**：大样本性能基线与 profiler 核实的完整 launch 配置（单卡小样本 GPU benchmark
  已归档，§9）；**真实多卡 GPU 门禁已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
  全量 888/65/1/0、parity/results PASS，见顶部注）**。
- **其他未验证**：原生 float `.so` 构建/测试、真机 JIT 泄漏（既有）、`test_memory_monitor`
  （~40 GB 显存）；**真实多卡 Gram/Hessian/归约已由 2×A100-40GB 验证（2026-12-20，见顶部注）**。
- **签收口径**：M1 代码/测试与 G2A/G2B 已实施；**G1 阻断项已关闭、验收条件已具备**（纯 host
  + clean-parent/ROOT/print A/B + CPU/单卡 GPU 门禁全过）；**G0 仍缺大样本性能基线（真实多卡
  GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20），G0/G1 尚未正式签收**（正式签收由维护者
  确认）。

---

## 11. 最终重建后的 final 捕获记录

**执行时间（UTC）**：2026-12-17T16:35:54Z（parent 捕获）→ 16:36:03Z（HEAD 捕获）→
16:37:06Z（manifest/比较完成）。

**构建**：

| 侧 | git | build_info | 构建日志 |
|---|---|---|---|
| parent | `b901672daed1687ccfb83c5d2d155fda814ba2fa`（clean worktree `build/ab_parent`） | `backend=cpu, precision=double, complex_bytes=16, git_revision=b901672, build_time=2026-12-17T16:08:11Z, has_cuda=false` | `build/ab_parent/build/ab_parent_build.log`（EXIT=0） |
| HEAD | `60d32965b9128947469a8d5820a8aefe11e58455` + 37 项未提交改动（`git describe = v0.3.30-22-g60d3296-dirty`） | `backend=cpu, precision=double, complex_bytes=16, git_revision=60d3296-dirty, build_time=2026-12-17T16:34:18Z, has_cuda=false` | `build/m1_foundation_cpu_build.log`（lead 重建） |

> 注：HEAD 行是 A/B 捕获时的构建状态；这些改动随后提交为 `364aaaf`（代码/测试）与本
> 证据/文档提交，源码树与构建时一致（build_info 因先构建后提交保留 `-dirty`）。

**命令**：

```bash
python3 scripts/ab_m1_parent_vs_head.py \
  --out-dir tests/baselines/ab_m1 \
  --work-dir build/ab_m1_artifacts/final \
  --parent-label parent_b901672 --head-label head_final \
  --head-note "final: CPU .so rebuilt 2026-12-17T16:34:18Z (60d3296 + host-model/small-fixes working tree; build log build/m1_foundation_cpu_build.log)"
```

**结果（退出码 0）**：

- fingerprint：7/7 配置全部一致（NLL max\|Δ\|=0、grad ≤2.092e-11、Hessian ≤2.274e-13、
  坏点数 0；compare 退出码 0）；与 v0.3.27 baseline：parent grad ≤2.638e-11 / hess ≤2.547e-11，
  HEAD grad ≤3.274e-11 / hess ≤2.547e-11，全部一致。
- 静态/打印：17 配置 `expected_diff=17`、`unexpected=0`、expected items=57（B2 4 配置 ×
  field+print、`print(3)` Theta 段 17 配置、`example` 字段/打印/stderr）。
- ROOT：4 配置 × 2 模式全部 `identical`，`unexpected=0`；矩阵/树/逐事件分支 max\|Δ\|=0、
  branch sha256 全等。
- 归档：`tests/baselines/ab_m1/`（`manifest.json` 11,895 B、`static_compare.json` 71,451 B、
  `root_compare.json` 28,541 B、`summary.txt` 11,056 B、2×fingerprint 共 15,365 B、
  3×compare txt 共 5,041 B）。
- 完整捕获/原始 ROOT/日志：`build/ab_m1_artifacts/final/`（约 10 MB，ignored）。
- **总体：PASS（仅预期差异；非预期回归 0）**。

**最终门禁参考（2026-12-18 收口）**：

| 维度 | 结果 |
|---|---|
| CPU 全量（`JOBS=5 scripts/run_tests_parallel.sh`） | **781 passed, 63 skipped, 0 failed, 0 errors** + 1 xfailed（既有 `with_deep_trans`，不计入 passed；单跑 `test_numerical` 37 passed/1 xfailed） |
| CPU slow 7 配置 | **1 passed**（1:47） |
| C++ host | 纯 host 5940 checks / 0 failures；state 539 checks；`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败） |
| golden 漂移 | `capture_static_model_baseline.py --check` → **CHECK OK: 34 configs match** |
| GPU（单卡 RTX 5060，CUDA build `60d3296-dirty / 16:54:56Z`） | **756 passed, 10 skipped, 1 xfailed**（含 slow 1；不含 slow 755/10/1）；M2 历史 717/10/1 |
| A/B（本报告） | final PASS，unexpected=0；ROOT 4 配置逐位相同 |
| GPU benchmark | **已归档并由 M2 hotfix 构建重跑覆盖** `tests/baselines/benchmark_baseline_gpu_sm120.json`（最新 captured `2026-12-18T13:49:45Z`，cuda build `50b00aa-dirty / 12:42:25Z`；耗时 19.32/38.79/27.61/21.33 s；§9；单卡小样本，非大样本/多卡 Gate；M1 首次 archived captured `2026-12-17T17:23:08Z` / `60d3296-dirty` 仅作历史） |
| **M2 hotfix 后最终门禁**（2026-12-18，代码/测试提交 `42a9921`；构建 `50b00aa-dirty`：CPU `11:56:41Z` / CUDA `12:42:25Z`） | CPU 全量 `JOBS=4` **794 passed, 63 skipped, 0 failed, 0 errors** + 1 xfailed；纯 host **11975 checks / 0 failures**；state **611 checks**；`build_and_run.sh` 全量 rc=0；golden **CHECK OK: 34 configs match**；单卡 GPU **775 passed, 10 skipped, 1 xfailed**（旧 6 批 269/9/1 + M1 模型/计划 234 + M2 运行期 126 + M2 状态/写结果 45 + device_leak 8 + M1 基线 92/1 + slow 1；b4 8GB 拆批，非 hotfix 引入）；**post-hotfix M1 回归 PASS**（`build/m2_post_hotfix_ab/out`：fingerprint 7/7、静态 expected=57/unexpected=0、ROOT 4/4 逐位一致；历史 `tests/baselines/ab_m1/` 不变）；详见 m2-notes §3.6/§4.3 |
| **M1 历史门禁（hotfix 前，保留）** | 见上表：CPU 781/63/0/0、纯 host 5940、state 539、GPU 756/10/1；M1 A/B（本报告）final PASS |

**签收状态**：**G1 阻断项已关闭、验收条件已具备**（纯 host + clean-parent/ROOT/print A/B +
CPU/单卡 GPU 门禁全过）；**G0 仍缺大样本性能基线（真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，
2026-12-20，job 1216779/1231296；见顶部注），G0/G1 尚未正式签收**（正式签收由维护者确认）。**M2 hotfix 后（提交 `42a9921`）**：G2A/G2B 阻断项已修、最终门禁
通过（CPU 794/63/1、纯 host 11975、state 611、单卡 GPU 775/10/1、post-hotfix M1 A/B PASS）；
正式签收由维护者确认；Phase 2C 未完成。本报告 §3/§4 的 M1 final A/B 证据保持历史不变。

**prefinal 历史记录（保留）**：parent `b901672 / 16:08:11Z` vs HEAD `090e63a-dirty /
14:08:45Z`；full A/B 约 66–68 s；结果同为 fingerprint 7/7 一致、静态 17 配置仅预期差异、
ROOT 4 配置逐位相同、unexpected=0（当时 grad ≤5.912e-11、hess ≤2.274e-13）。产物保留在
`build/ab_m1_artifacts/prefinal*/`，不提交。
