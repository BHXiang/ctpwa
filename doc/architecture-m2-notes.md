# M2 实施记录：Phase 2A（G2A）与 Phase 2B（G2B）

> **旧测试路径/层名注记（2026-12-20）**：本文为历史归档；文中 `tests/test_*.py` 均为重构前旧根目录路径，
> 旧 L0/L1/L2（结构/数值/端到端）测试分层也已退役。现行 pytest 按三层目录组织在 `tests/debug/`、
> `tests/functional/`、`tests/scenarios/`（静态/架构合同在 `tests/contracts/`，硬件专项在 `tests/hardware/`），
> 设计见 `doc/pytest-development-guide.md`，旧→新逐项映射见 `tests/migration_map.yaml`，实施记录见
> `doc/pytest-migration-report.md`。历史数字、结论与签收边界不变。

> 分支：`refactor/model-runtime-m1`（M2 在 M1 提交 `32803dd`/`a2cbc88` 上继续；M1 收口提交
> `364aaaf`/`50b00aa`）。M2 hotfix 代码/测试提交 `42a9921`（`fix(architecture): M2 hotfix 关闭
> G2A/G2B 评审阻断项`）；文档/门禁脚本提交紧随其后（最终 HEAD 为文档提交）。
> 日期：2026-12-17（2026-12-18 追加 M2 hotfix 与最新独立评审核验，见 §4/§3.6；
> 2026-12-19 追加 §5 Phase 2C 交接归档；2026-12-19 追加 §5.1 Phase 2C 复审加固（v2.1）
> 交接索引；2026-12-19 晚追加 §5.2 Phase 2C turn-12 阻断修复（v2.2）交接索引；
> 2026-12-19 追加 §5.3 Phase 3/4（G3/G4）交接索引）
> 依据：`ARCHITECTURE_REFACTOR_PLAN.md` §5 Phase 2A/2B、§3.3.4/§3.3.5、§7；
> M1 交接：[doc/architecture-m1-notes.md](architecture-m1-notes.md) §5/§7；
> G2A/G2B 设计侦察：[doc/architecture-m2-phase2b-design.md](architecture-m2-phase2b-design.md)。
>
> **状态（2026-12-18；2026-12-19 更新 Phase 2C 交接；2026-12-20 更新 2×A100-40GB 真实多卡验证）**：
> M2 Phase 2A/2B 主体与最新评审 hotfix
> 已落地并提交（代码/测试 `42a9921`，文档/门禁脚本提交紧随其后）；**G2A/G2B 阻断项已修、
> 最终门禁通过**（CPU 全量 794/63/1、纯 host 11975 checks、单卡 GPU 775/10/1、post-hotfix
> M1 A/B PASS；详见 §3.6/§4.3）；**正式签收由维护者确认**。M2 时点 Phase 2C 未完成；**Phase 2C
> 随后已实现，CPU/纯 host 门禁、单卡 GPU 门禁（794/10/1）、GPU golden/fingerprint、GPU
> benchmark 重跑、M1-M2 A/B（CPU）PASS 均已归档（正式签收待维护者；**真实多卡/集群已由
> 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；全量 pytest 888/65/1/0、parity/
> results PASS），见下方多卡验证段与 §5.6；大样本/GPU benchmark/GPU A-B 等仍未跑**），
> 见 §5 与 [doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)**。
> 2026-12-19：Phase 2C 复审加固（v2.1，session-69ecb397 意见）已实现并附证据——G2B
> helper 内部 RAII、G2C 3.1–3.4（写出/Gram/Hessian 计划化、单 scan context 与峰值入账、
> `ExecutionPolicy` 冻结、多卡 reduce scratch 入计划 + `SKIP_MEM_CHECK` 仅放行已知容量不足）、
> 18 regions、6 类专项测试；CPU build5/build6 全量均 830/0/63/0、build6 定向 27 passed、
> C++ 纯 host rc=0、CPU A/B PASS；CUDA build6 RC=0，GPU 12 批 810 passed/10 skipped/1 xfailed
> （初版 794/10/1），GPU golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点，GPU hybrid 4 配置
> actual≤planned；本轮未重跑 GPU benchmark、GPU A/B 未单独跑（A/B 为 CPU clean-parent）；
> 源码/测试提交 `6526b85`；**正式签收仍待维护者/剩余硬件
> 门禁**（不写“已签收”；G2A/G2B 既有结论不变）。详见 §5.1、2C notes §9 与
> [doc/architecture-m2-phase2c-hardening.md](architecture-m2-phase2c-hardening.md)。
>
> **2026-12-20 真实多卡/集群验证（2×A100-40GB；job 1216779/1231296；`e67e767`+`c2a761a`）**：
> Slurm `gpupwa` 分区（`--gres=gpu:a100:2`、`--qos=pwadedicate`；CUDA sm_80；`backend=cuda`、
> `device_count=2`/`numDevices=2`；V100 `gpu` 分区 100+ pending，改用空闲 A100）。作业 1216779
> 首轮（构建 + `multigpu_parity.py` + `multigpu_results.py` + 全量 pytest）：修复前 **887 passed /
> 65 skipped / 1 xfailed / 1 failed**，19 文件多卡相关子集 **258 passed / 1 failed**；唯一失败为
> `test_p2c_hardening.py::test_batch_api_chunking_equivalence_and_generate_mc` 硬编码
> `batchApiMaxEvents=10000`（2 卡 eff2 `cap=max_g(batch_a_events_gpu)` = **5000**）→ **`e67e767`**
> 改为从 `batchScanEvents`/`nGpus`/每卡 streaming chunk 动态派生（与 `ExecutionPlan.cu` 同公式；
> 单卡仍断言 10000；lead review 通过；本地回归 CPU 33 passed/45.07 s、单卡 GPU 33 passed/138.25 s、
> multigpu 脚本单卡 skip rc=0）。作业 1231296（`m1_verify_1231296.out`、`job_m1_verify2.sh`）
> 修复后：定向 `test_p2c_hardening.py + test_p2c_execution_plan.py` 33 passed（6:02）；全量 pytest
> **888 passed / 65 skipped / 1 xfailed / 0 failed，1:37:27，B_RC=0**（总 954）。
> **`multigpu_parity.py` PASS**：static_nodes NLL rel=0/grad 1.67e-8；with_trans NLL 1.04e-15/
> grad 1.18e-7；ident4 NLL rel=0/grad 3.18e-8；worst rel 1.175e-7（阈值 nll 1e-8、grad 2e-7）。
> **`multigpu_results.py` PASS**：eff2_weighted 1.07e-11、free_phsp_weighted 2.61e-13、
> small_truth 0、auto_hessian 3.03e-15。双卡下原本 skip 的 3 个用例实际执行并通过：
> `test_truth_batch_smaller_than_gpu_count`、`test_recalc_amp_restores_primary_device`、
> `test_sequential_analyses_restore_primary_device`。**`c2a761a`**：`scripts/run_tests_gpu.sh` 在
> 13 批后自动调用 parity/results（单卡 skip rc=0；≥2 卡断言）；`scripts/cluster/job_validate_all.sh`
> 改 `--cpus-per-task=16 --mem=50000` + `MAX_JOBS=8` + A100 override 说明（旧
> `--mem-per-cpu=50000 --ntasks=1` 在 MaxMemPerCPU=40960 下仅 2 CPU，CUDA 构建 9 min 才 8/62；
> 新资源约 11 min）；`scripts/cluster/README.md` 同步。**残余（仍待）**：G0 大样本性能基线 /
> GPU benchmark / GPU A-B（本次仅全量 pytest + parity/results）；原生 float `.so`；CUDA alloc
> ledger；`test_memory_monitor`（40GB）；统一 `job_validate_all.sh` 新资源参数与
> `run_tests_gpu.sh` 新接入的集群端到端复验；正式签收待维护者。详见 §5.6。
> 2026-12-19 晚：Phase 2C **v2.2** turn-12 复审两项阻断已实现并附独立 AllocLedger 审计——
> `batch_ctx` 懒建 + fit batch API 按 `batch_api_max_events` 分块 + 第 19 region
> `batch_api_cache`（仅 device0 非零）；`AmpCasDecay::getAmps` 纯 kernel 发射 + 持久 block
> metadata/offset cache（`computeBlockAmplitudes`/`ensureAmpOffsets`；offset cache 始终计入，
> `n_theta==0` 也计入，free_phsp 3→2 样本 +8B/上下文）；**19 regions**（v2.1 18 +
> `batch_api_cache`；仅 `resident_a` exact）；独立 AllocLedger 审计 5 passed（init eff2
> 16,999,980 ≤ 75,059,080；getHessian 3,440,128 ≤ 3,445,008；getFitFractions 15,840,216 ≤
> 22,321,620，allocs 63→55；getIntensity(20000) 14,480,184 ≤ 20,882,100；custom_p17 tail777
> 1,156,496 ≤ 18,137,192，allocs ~484→419）；CPU build7 全量 **841/0/63/0**
> （`p2c_v22_cpu_full.log`，`CPU_FULL_RC=0`）、C++ host rc=0（`test_fit_workspace_bytes` 142
> checks）；CUDA build7 **RC=0**（13:30；`_cuda.so` `b1d3f1a-dirty / 2026-12-19T05:20:06Z`）；
> **GPU v2.2 门禁（最终）**：**唯一 12 批等效 816 passed / 15 skipped / 1 xfailed**（v2.1
> 810/10/1；+6 hardening、+5 audit skip）；实际执行累计 **844 passed / 19 skipped /
> 1 xfailed**（part3/part4 重复 MC/amp 28+4 均过）；GPU golden 4 配置 CHECK OK、fingerprint
> 7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10）；GPU 实际峰值 4 配置
> actual≤planned（eff2 `batch_api_cache` 19,177,096≤21,362,100；free_phsp 15,976,216≤
> 16,880,676；chunk maxdiff 0.0）；**CPU A/B v2.2 PASS**（`p2c_v22_ab.log`，45.9 s，parent
> `b901672` vs head `b1d3f1a-dirty`；fresh `build/ab_m1_artifacts/`；tracked 旧基线未改）；
> 源码/测试提交 `c807d73`。**正式签收仍待维护者/剩余硬件门禁**（不写“已签收”；G2A/G2B
> 既有结论不变）。
> 详见 §5.2、2C notes §10 与 [hardening 附录 §8–§13](architecture-m2-phase2c-hardening.md)。
> 2026-12-19：**Phase 3（独立 ToyMC / PhaseSpaceSource / TGenPhaseSpace，G3）与 Phase 4
> （Objective / LikelihoodTerm，G4）已实现并完成最终证据归档**（代码/测试提交 **`739340e`**，
> 30 files，+6669/-213；文档提交紧随代码 `739340e`，由 lead 统一归档）；Phase 3 专项 **19 passed / 88.72 s**、
> Phase 4 专项 **23 passed / 8.62 s**（`build/p34_phase3_test2.log`/`p34_phase4_test2.log`；
> Phase 3 为 15:09 编辑前构建归档；修复测试后 CPU 23/8.42 s、GPU 重跑 23/34.35 s）；
> **C++ host `build_and_run.sh` RC=0**（`p34_cpp_host.log`）；**CUDA 构建 RC=0**
> （`p34_cuda_build1.log`；`_cuda.so` 15:17）；最终 CPU 构建 15:19（`p34_cpu_build5.log`；
> `_cpu.so` `build_time=2026-12-19T07:18:32Z`）；**最终 CPU 全量（最终测试文件）
> `p34_cpu_full_final2.log` → 883 passed / 0 failed / 63 skipped / 1 xfailed（709.90 s /
> 11:49；`CPU_FULL_RC=0`；较 v2.2 +42 passed）**；首次干净全量 `p34_cpu_full_final.log`
> （781.52 s，含修复前 Phase 4 测试）亦 883/0/63/1；**GPU 13 批等效 858 passed / 10 skipped /
> 1 xfailed**（实际执行累计
> 881/10/1；Phase 3 新批 19 passed/269.39 s）；**GPU golden 4 配置 CHECK OK、fingerprint
> 7/7 一致 0 坏点、CPU A/B PASS（42.4 s）**；Phase 4 兼容 49/7、扩展 185/1/1；NLL/Hessian
> 逐位、grad 最大差 6.4e-12；**新批整批重跑 42 passed / 285.56 s（rc=0）**
> （`p34_gpu_p34_batch.log`；`test_p2c_allocation_audit.py` GPU 5 skipped）。**全部最终证据
> 已归档**（见 Phase 3/4 notes §4）。**G3/G4 正式签收待维护者**
> （不写“已签收”；G0/G1/G2A/G2B/G2C 既有结论与签收边界不变；Phase 3/4 不改模型/NLL/Hessian/
> ROOT 输出命名）。详见 §5.3 与 [doc/architecture-m2-phase3-4-notes.md](architecture-m2-phase3-4-notes.md)。
> **2026-12-19 晚（复审修复 turn-17；审查 session-69ecb397 turn 17，基线 HEAD `0dc4a4c`）**：
> 4 项修复已实现并完成最终门禁归档（代码/测试提交 `458fa2c`，14 files +760/-81；文档提交紧随代码 `458fa2c`）：
> ① `Objective.paramNames` 修正为 `[全部 Re | 全部 Im | θ]`（初版交错 bug；多耦合顺序/坐标
> 回归）；② Python Objective 两入口 `keep_alive` 持住 analysis（C++ 仍非 owning；公共入口现为
> `analysis.getObjective()`，`ctpwa.Objective` 现为 `ctpwa._internal.Objective`，§5.5）；③ Phase 2C
> `RuntimeContext` 构造异常 release guard + 仅测试钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX` +
> `test_p2c_allocation_audit.py` 6 tests（失败构造台账 peak=507,880B、live=0、allocs=3/frees=3）；
> ④ Phase 3 元数据校验加固（仅 `mother_rest`、每批 expected order/frame、共享 helper）+
> TGen `setSeed` 自比较测试修正（`b4` vs `b`，实现未改）。新测试数：Phase 3 **20**、
> Phase 4 **27**（16+11）、audit **6**、`test_runtime_boundaries` 33、总收集 **953**；本地定向：
> Phase 3 **20 passed/83.45 s**、Phase 4 **27 passed/10.58 s**、audit 6 + boundaries 33 =
> **39 passed/16.60 s**、构造异常台账 **1 passed/1.26 s**、`p34_t44_boundaries_cpu.log`
> **62 passed/12.71 s**；CPU 17:20 重建 RC=0、CUDA 17:25 重建 RC=0；GPU 已确认 Phase 3
> **20 passed/253.66 s**、Phase 4 **27 passed/41.82 s**（新批 47）、GPU 兼容 37/4 与 2 passed；
> CPU 全量首轮并发 2 failed/887 passed/63 skipped/1 xfailed（717.33 s，RC=1；两例 Hessian FD
> 容差失败，空闲单跑 2 passed/3.66 s，已弃用），无并发干净全量 `rev_cpu_full_final2.log`
> **889 passed / 0 failed / 63 skipped / 1 xfailed（685.16 s，`CPU_FULL_RC=0`）**；**C++ host
> RC=0、GPU 13 批 863/10/1 等效（新批 47/266.90 s）、golden 4 配置 CHECK OK、fingerprint
> 7/7 一致 0 坏点、CPU A/B PASS（42.6 s）、提交 `458fa2c`**；**G3/G4 正式签收仍待维护者**。
> 详见 §5.4 与 Phase 3/4 notes §10。
> **2026-12-19 晚（公共 Python API 精简；用户要求；2026-12-20 设备管理器更名 `dev`；提交 `f16697d`（43 files，+650/-406）+ `3df118b` + `43da714`（更名；8 files，+26/-24）；详见 §5.5）**：顶层公共
> 仅 4 个小写类 `ctpwa.decayinfo`/`dev`/`analysis`/`toymc` + `ctpwa.backend()`/
> `ctpwa.build_info()`（`__all__` 精确 6 名；设备管理器 2026-12-20 起为 `dev`，此前短期为
> `devicemanager`）；其余实现/测试/调试类型（`RuntimeBuilder`/
> `AmpEvaluator`/`AmplitudeRuntime`/`ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/
> `Theta*`/`Profile`/`PhaseSpaceGenerator`/`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/
> `TGenPhaseSpaceSource`/`PhaseSpaceBatch`/`Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/
> `GaussianConstraintTerm`/`ObjectiveEvaluation`/`writeMC`/`ChainView`/`AmplitudeDerivativeBlock`/
> `BACKEND`/`FALLBACK_REASON`）全部移入 `ctpwa._internal`（非公共；保留 `DecayInfo`/
> `DeviceManager`/`devicemanager`/`ToyMC` 别名）；`toymc` 来源用 `source="genbod"|"genbod-weighted"|
> "tgen"`；公共目标经 `analysis.getObjective()` + 便捷 `addGaussianConstraint`/
> `addQuadraticPenalty`。**破坏性变更**（旧顶层名移除，含 `43da714` 移除旧顶层 `devicemanager`）；
> 测试/示例/脚本/README 已迁移；测试收集 **954**（+1；Phase 4 objective 17+fit_driver 11=28；
> Phase 3 20）。**f16697d 时代最终门禁（历史）**：CPU `_cpu.so` 20:22（`api_cpu_build3.log`
> RC=0）、CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；27,709,232 B）；`api_cpu_full_final.log`
> 890/0/63/1（734.00 s，`API_CPU_FULL_RC=0`）；C++ host RC=0；GPU 13 批 864/10/1 等效（新批
> 48/307.40 s；+audit 6 skipped → 864/16/1）；golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点、
> CPU A/B PASS（48.0 s）。**43da714 更名轮已回填**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log`
> RC=0；**6,841,928 B**；`git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；
> CUDA `_cuda.so` 00:37（`dev_cuda_build1.log` RC=0；**27,704,824 B**；
> `build_time=2026-12-19T16:36:56Z`）；定向 `dev_test1.log` **103 passed/9 skipped/110.86 s**
> （test_cpu_api 9 pass+1 skip、runtime_boundaries、phase3、phase4_objective、structure、precision；
> 收集 954）；**CPU 最终全量 `dev_cpu_full_final.log` → 890/0/63/1，785.25 s（13:05），
> `DEV_CPU_FULL_RC=0`**；**GPU 13 批唯一 864/10/1**（新批 48/303.37 s；+audit 6 skipped → 864/16/1）；
> golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点（hess ≤3.347e-10）、CPU A/B PASS 48.5 s；
> C++ host 改名轮未重跑（沿用 `api_cpp_host.log` RC=0）；G3/G4（及既有 Gate）正式签收待维护者。
> 公共面以 §5.5 与 Phase 3/4 notes §11 为准。
> M2 合并时
> 的历史验证记录保留在 §1.3/§2.4/§3.1–§3.5；当前权威状态、hotfix 清单与 2C 交接见 §4/§5。

## 1. Phase 2A（G2A）交付摘要

### 1.1 新增接口与文件

| 文件 | 内容 |
|---|---|
| `include/runtime/ExecutionPlan.h` / `src/runtime/ExecutionPlan.cu` | `RuntimeBackend`/`RuntimePrecision`、`RuntimeSpec`、`ResolvedRuntimeSpec`、`BatchExecutionPlan`、`resolveRuntimeSpec()`、`buildBatchExecutionPlan()`；**M2 hotfix(INV-05)：新增 `WorkspaceLayout{theta_off,v_ext_off,upcast_off,total}` 与 `workspace_layouts_per_gpu`；A 表 / 强度输出（独立预算）/ workspace 三类预算与偏移的唯一计算来源**；计划层类型为内部/不稳定元数据 |
| `include/runtime/AmpProgram.h` / `src/runtime/AmpProgram.cu` | 不可变 host `AmpProgram`；**M2 hotfix(INV-01)：只消费 `ChainInfo` 构造期已展开的 `nodes_per_jp`/`sl_combinations_per_jp`/`resonance_combos_per_jp`/`identical_groups`（不重建节点/SL/共振组合/全同组/nSigma）；`AmpProgramChain` 保存 `sl_combinations` + 预计算置换拓扑 `perm_index_space`/`perm_maps`/`perm_signs`**；block/slot/模板、fix_var/free_var/trans/var_equal 绑定、`var_range_override`、final state order、polarization map；`MomentaBatch` |
| `include/runtime/Runtime.h` / `src/runtime/Runtime.cu` | `RuntimeBuilder`（持有 `shared_ptr<const AmpProgram>`）、`AmplitudeRuntime`（独占 AmpCalc/AmpCasDecay/A 表/workspace；**直接消费 plan 的 layouts/bytes/offsets，删除第二套 workspace 布局公式**）、`AmpEvaluator`（稳定公共 move-only owning PImpl）；**`AmplitudeRuntime` 与 `RuntimeBuilder.makeRuntime` 标为内部/不稳定测试 API（非稳定公共接口）** |
| `src/app/main.cu` | Python 绑定：`RuntimeSpec`、`RuntimeBuilder`、`AmpEvaluator`、`AmplitudeRuntime`、`AmplitudeDerivativeBlock`；`THPVariable_Check` 支持 torch.Tensor 入参；**`plan_info_dict` 增 `workspaceLayoutsPerGpu`（`thetaOff/vExtOff/upcastOff/total`）；docstring 明确稳定公共窄接口 `AmpEvaluator.intensity` 与内部/不稳定测试 API** |
| `include/config/Info.cuh` / `.cu` | **M2 hotfix(INV-01)：模型唯一展开**——`ChainInfo` 保存 `nodes_per_jp`、`sl_combinations_per_jp`、`resonance_combos_per_jp`（`{tag,name}` 引用）、`identical_groups` 与 `resolvedResonanceCombos(jp)`；构造期完成模型级表一致性校验；只读视图 `configParser()`/`dataOrder()`/`globalMaxL()`（不读数据文件） |
| `include/config/ModelHost.h` / `.cu` | host-only 单份 Amp2BD/SL/全同组/nSigma 推导 helper；**M2 hotfix(INV-01)：生产路径仅由 `Info.cu` 构造期调用；`AmpProgram` 不再调用；`buildChainNodes` 仅测试/诊断对照** |
| `include/amplitude/AmpGen.cuh` / `.cu` | **M2 hotfix(INV-01)：`AmpCasDecay` 新增 `setSLCombinations`/`setPermTopology` 消费预计算 SL/置换拓扑（`applyPrecomputedPermTopology`/`checkPrecomputedSLCombinations`）；未设置或索引空间/全同组不一致时回退旧 host 推导**；`setNGpuTables()`/`prepareModelIndices()`、`nGpuTables()` hint、`computeSLAmps` 清空 `nEvents_` 并校验 prepared 索引、`AmpCalc::invalidateBatchCaches()` 与 `reComputeAmps` 容量不足重分配仍保留 |
| `include/output/FitResult.h`、`RootResultWriter.h` / `.cu` | **M2 hotfix：`FitResult` 统一 host 结果载体**（`parameters`、`interference_rec/gen`、`have_rec/have_truth`、`error_matrices`、`integrals`、`interf_weights`）；Writer 只消费 `FitResult`，新增 `writeDerivedResults(const FitResult&)` 与 `writeInterfWeights(const FitResult&, const SavedWeightInputs&)`（旧 5 参签名删除） |
| `include/app/EventData.h` / `.cu`、`FitSnapshot.h` | **M2 hotfix：`EventDataEpoch` 生命周期令牌**（`EventData::Impl` 持 shared_ptr；`release()`/move 推进 generation）；`FitSnapshot` 记录弱令牌 + generation，`events()` 解引用前校验（destroyed/released/moved 抛 `std::logic_error`）；`valid()` 仍仅查 state token/epoch |
| `include/app/FitAllocationAdapter.h` | 临时 Fit 分配适配器（`PHASE 2B TEMPORARY`）；**M2 hotfix(INV-01)：`planCasKeep` 改用 `ChainInfo::resonance_combos_per_jp` 计数**，不再重乘 `intermediate_combs × intermediate_resonance_map` |
| `setup.py` | `SOURCES_CORE` 加入 runtime TU；CPU/CUDA include 路径加入 `include/runtime` |

### 1.2 合同与语义

- **独立于数据/analysis**：`RuntimeBuilder` 只从 `DecayInfo + ParameterPlan` 构建；不读 data/phsp/bkg、
  不依赖 `EventData`、不构造 `analysis`；`AmpProgram` 为不可变 host 蓝图，不含设备指针。
- **INV-01 模型只展开一次（M2 hotfix）**：物理链、每 JP 的节点/SL 组合/共振组合/全同组/nSigma
  只在 `DecayInfo`（`Info.cu`）构造期展开一次，保存到 `ChainInfo::nodes_per_jp`、
  `sl_combinations_per_jp`、`resonance_combos_per_jp`（`{tag,name}` 引用）与
  `identical_groups`；`AmpProgram` 只消费这些结果（共振组合经 `resolvedResonanceCombos()`
  查表解析），不重建节点/SL/共振笛卡尔积/全同组/nSigma；置换拓扑在 `AmpProgram` 构建期用
  `buildPermTopology` 预计算一次（`perm_index_space/perm_maps/perm_signs`）并透传给
  `AmpCasDecay`。`ModelHost` 的 host 推导只在 `Info.cu` 构造期调用（`buildChainNodes` 仅
  测试/诊断对照）；`AmpCasDecay` 优先消费 `setSLCombinations`/`setPermTopology`，仅在
  未设置或运行期索引空间/全同组与预计算不一致时回退旧 host 推导（fallback 为语义安全保留）。
- **RuntimeSpec / BatchExecutionPlan**：
  - Phase 2A 只支持 `device=0, n_gpus=1, batch_mode=true`；多卡/Fit/Resident 计划留待 2C
    （**2C 已实现：`RuntimeSpec` v2 + `FitExecutionPlan`，见 §5/2C notes §2.1–§2.2**）；
  - CPU 构建：`auto/hybrid/float/double` 均归一到 `double`（`float_amps=false`）；
    CUDA double `.so`：`auto/hybrid`→`hybrid`（`float_amps=true`），`double`→全 double，
    `float` 显式抛错（全 float 档 Phase 2A 未接）；后端不符/多设备/device!=0 显式抛 `RuntimeError`；
  - `batch_size > 0` 为固定上限：`N > batch_size` 显式抛错，不在内部再分块；`N=0` 合法；
  - **预算/布局分离（INV-05，M2 hotfix）**：`buildBatchExecutionPlan` 是唯一计算点：
    - A 表：`amp_bytes_per_gpu` / `amp_table_bytes`；
    - 强度输出：`intensity_bytes_per_gpu` / `intensity_bytes`（**独立输出预算，不计入 workspace**）；
    - workspace：`workspace_layouts_per_gpu[g] = WorkspaceLayout{theta_off, v_ext_off,
      upcast_off, total}`（theta | v_ext | upcast 三区，各 256B 对齐；`total ==
      workspace_bytes_per_gpu[g]`、`workspace_bytes == Σ total`；upcast 区仅在 hybrid/auto
      需 float2→double 上转时非零；`n_theta==0` 时 theta 区长度为 0）。
    运行期只校验并消费 plan 的 offsets/bytes/预算，不再另算 `make_workspace_layout`/
    `align_up`/`max` 等第二套布局公式；`plan_info_dict` 暴露 `workspaceLayoutsPerGpu`（§4.2）。
  - 偏移口径与旧 `getIntensity` 一致：`events_offsets[0]={0,N}`、`amp_offsets[0]={0,N*n_polar*n_amplitudes}`。
- **Runtime 所有权与 API 定位**：
  - `RuntimeBuilder::makeRuntime/makeEvaluator` 每次创建独立 `AmplitudeRuntime`（独立 AmpCalc/cas/A 表/
    workspace/offset），无进程级 static 缓存/单例；
  - **稳定公共窄接口是 `AmpEvaluator.intensity`**；`AmpEvaluator` 为 PImpl + `unique_ptr<AmplitudeRuntime>`
    的 move-only owning facade，不暴露 workspace/ampCalc/runtime 指针；
  - **`AmplitudeRuntime`（含 `evaluateAmplitudes`/`amplitudeDerivatives`/`intensity`）与
    `RuntimeBuilder.makeRuntime` 保留 Python 绑定，但明确标为“内部/不稳定测试 API（非稳定公共
    接口）”**，供内部隔离测试与 2C 接线；`RuntimeSpec`/`ResolvedRuntimeSpec`/
    `BatchExecutionPlan`/`WorkspaceLayout` 为内部计划元数据；接口可能随 2C 调整，新代码用
    `makeEvaluator`/`AmpEvaluator.intensity`（`Runtime.h`/`ExecutionPlan.h`/`main.cu` docstring 已标）；
  - `AmplitudeRuntime` 另提供内部拟合接口 `evaluateAmplitudes`/`amplitudeDerivatives`/`ampCalc()`：
    区分 ∂A/∂θ 与 NLL gradient/Hessian；`amplitudeDerivatives` 目前返回 block 布局描述，导数数值留在
    runtime workspace（Phase 2B/2C fit 层消费）。
- **跨 batch 正确性**：复用同一 runtime 时每次 evaluate 先 `AmpCalc::invalidateBatchCaches()`
  （清 d_dF/d_prop6/d_T/d_kin/d_static，保留 blocks/slots/JIT 计划），强制按当前 momenta/N 重建；
  不调用 release/重注册。
- **固定相位/耦合向量**：`intensity` 在 host 按 `ParameterPlan::coupling`（`CouplingMap`）重建
  `v_ext`（`v[a]=ratio[a]*p[chain[a]]*Π p[nChainFree+s]`，与 `multiplicativeCouplingKernel` 同序），
  不依赖 `Parameters` 的设备耦合矩阵；float2 A 经 `upcastAmpSegToDouble` 后走 `computeTotalIntensity`。
- **model/plan 一致性**：`AmpProgram::build` 消费 `ChainInfo` 并逐项校验 chain/block/site/nSL/free/
  fix_var/trans/var_equal/极化/耦合尺寸，以及预计算 SL/置换拓扑/共振组合与 `nSigma` 的一致性；
  不一致显式抛 `std::runtime_error`（不产生半可用程序）。`Data.order` 为空时显式拒绝
  （运行期需要最终态列序）。

### 1.3 验证结果（M2 合并时记录）

> 以下为 M2 合并时（2026-12-17）的验证记录；M2 hotfix 后的最终验证与门禁见 §4.3/§3.6。

环境：Linux/WSL2，16 CPU 线程；GPU = NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；Python 3.12，
torch 2.12.0+cu132，ROOT 6.40.02。

**CPU（`_cpu.so`, backend=cpu, precision=double）**

- `pytest tests/test_runtime_evaluator.py tests/test_runtime_isolation.py tests/test_runtime_boundaries.py tests/test_runtime_core.py tests/test_runtime_program.py -q`
  → **121 passed**（evaluator 55、isolation 6、boundaries 24、core 5、program 31）。
- 回归（AmpGen 修改后）：`test_parameter_plan.py test_state_interleaving.py test_sampling_math.py
  test_static_model_baseline.py test_config_validation.py test_architecture_boundaries.py
  test_model_host_only.py` → **295 passed, 1 skipped, 1 xfailed**（xfail 为既有 B4 strict 路径）。
- 独立构造/parity 覆盖：134/134 有效 `config × plan` 成功构建 RuntimeBuilder+makeRuntime；
  42 个 `Data.order=[Kp,Km,eta]` config 的 runtime.intensity vs `analysis.getIntensity` 全一致
  （多组逐位 0）；4 个 parity config × FREEPARAMS/VSPACE 逐位 0。

**GPU（`_cuda.so`, backend=cuda, precision=double/hybrid）**

- CUDA 构建成功（RTX 5060 sm_120；含 `main.cu` nvcc 绑定修复，见 §1.4）。
- `pytest tests/test_runtime_evaluator.py tests/test_runtime_isolation.py test_runtime_boundaries.py
  test_runtime_core.py test_runtime_program.py -q`（`CTPWA_DEVICE=cuda`）→ **121 passed**
  （耗时 293.5 s；含 hybrid float2 A/upcast、GPU parity、跨 batch 复用、实例隔离）。
- M1 阶段 GPU 门禁：2A 提交时已验证既定 6 批 264 passed / 9 skipped / 1 xfailed、新增 M1 测试
  295 passed、GPU baseline slow 7 配置通过；2B 合并后已用新 `_cuda.so` 完整复跑，见 §3.2。

### 1.4 关键实现决策/兼容性修复

1. **nvcc + pybind11 3 的 `py::init(factory)` 二义性**：`pybind11::enum_` 与 `py::init(function pointer)`
   在 nvcc TU 中均出现模板二义性（CPU g++ 正常）。处理：
   - `ParameterizationSpec` 用轻量值包装 `ParameterizationSpecPy`（保留 FREEPARAMS/VSPACE、`__eq__`/
     `__int__`/`__index__`/`__hash__`）；C++ 侧仍为 `ctpwa::ParameterizationSpec`；
   - `RuntimeSpec` 改用真实字符串构造函数绑定；`RuntimeBuilder` 用重载构造函数
     （`(DecayInfo)`、`(DecayInfo,int)`、`(DecayInfo,ParameterPlan)`、`(DecayInfo,nullptr_t)`）替代
     factory；`ParameterizationSpec` 作为 `int` 经 `__index__` 匹配 `int` 重载。
   - `Runtime.h`/`AmpProgram.h` 中 `DecayInfo`/`AmpCalc` 前向声明位于全局命名空间（它们实际在 `::`）。
2. **torch.Tensor 入参**：`pybind11::isinstance<torch::Tensor>` 对 PyTorch 自定义 type_caster 恒 false；
   改用 `THPVariable_Check`（`<torch/csrc/autograd/python_variable.h>`），nested list 仍支持。
3. **invalidateBatchCaches**：不在 `AnalysisState`/NLL 路径使用；只由 batch runtime 在每次 evaluate 开头调用，
   旧 resident 路径（不调用）行为/数值不变。
4. **AmpCasDecay::prepareModelIndices**：只用节点粒子 ∪ final_state_order 建字母序索引，使
   `AmpCalc::addBlock` 在无 momenta 时可注册；`computeSLAmps` 会在 prepared 后校验粒子集合一致。

### 1.5 已知限制/未覆盖

- **Phase 2C（M2 时点未完成；2026-12-19 已实现，CPU/纯 host + 单卡 GPU/A-B/benchmark 已归档）**：M2 时点 Fit/Resident
  ExecutionPlan、完整内存账本、删除 `FitAllocationAdapter`、`DeviceManager` 查询失败回退
  `total_memory`、多卡/大样本等仍属 Phase 2C；**2C 随后已实现上述项目并通过 CPU/纯 host +
  单卡 GPU 门禁、A-B、GPU benchmark（**真实多卡/集群已由 2×A100-40GB 验证归档，2026-12-20，
  job 1216779/1231296；全量 888/65/1/0、parity/results PASS**；大样本/GPU benchmark/GPU A-B
  仍未跑；正式签收待维护者），见 §5 与
  [doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)**。仍**不得把 Phase 2
  说成全部完成**。
- **多 GPU**：**真实多卡已由 2×A100-40GB 验证归档（2026-12-20；job 1216779/1231296；见顶部与
  §5.6）**；`makeFitRuntime(n_gpus)`/resident/batch-scan 多卡逻辑此前用 CPU harness k=2/k=1 +
  fake 2/3 卡放置测试覆盖，现追加真实多卡全量 pytest + parity/results。
- **原生 float `.so`**：未构建/测试；`resolveRuntimeSpec` 已给出映射（auto/hybrid/float→float，
  double→报错）；**2C 已用 CUDA double `.so` 的单卡 GPU 门禁覆盖 hybrid/float/double 精度档，
  原生 float `.so` 仍未验证**。
- **`intensity()` 仍无条件 `reComputeAmps` 生成 dF**：功能正确、非 G2A 硬阻断；列为
  2C/ToyMC 前性能债，建议补 big-batch benchmark 后再决定优化；批扫描不建 dF 的优化留 2C。
  **（2C 更新：性能债仍在；批扫描不建 dF 的优化未做，见 2C notes §2.8/§6）**
- **AmpCalc 内部缓存账本**：SL/dF/kin/static 等内部缓存是否纳入 2A 账本仍需 2C 明确。
  **（2C 更新：已通过 `AmpCasDecay`/`AmpCalc` 报告 API 纳入 `FitExecutionPlan`/`MemoryLedger`；
  默认 JIT 关闭，`CTPWA_JIT=1` 时计划 fail-fast 而非静默漏账；见 2C notes §2.7/§2.8）**
- **API 定位**：稳定公共窄接口是 `AmpEvaluator.intensity`；`AmplitudeRuntime`（含
  `evaluateAmplitudes`/`amplitudeDerivatives`）与 `RuntimeBuilder.makeRuntime` 为内部/不稳定
  测试 API（非稳定公共接口）；`FitSnapshot`/`FitResult` 不进入公共 API。
- **G2A/G2B 状态**：最新评审阻断项已修、**最终门禁通过**（§3.6/§4.3）；**正式签收由维护者
  确认**；M2 合并时历史记录（743/63/1、717/10/1 等）保留在 §3。
- **M1 证据不受影响**：M1 clean-parent A/B（`doc/architecture-m1-ab.md`）与 M1 最终门禁
  （§3.5）在 M2 hotfix 前完成；hotfix 仅改 M2 runtime/state/output 路径，M1 A/B 证据保持有效。
- **M1 旧 GPU 门禁复跑**：AmpGen 支撑改动后已在 2B 合并后完整复跑（结果记录于 §3.2；合计见 §3.3）。
- **M1 复核底座修复（2026-12-17 夜间）**：纯 host 模型层、`setFitMode`/显存预检/K1_1410 等
  小修与 clean-parent A/B、GPU 小样本 benchmark 已归档（§3.5；
  `tests/baselines/benchmark_baseline_gpu_sm120.json`，单卡小样本，非大样本/多卡 Gate）。
- 既有非本次引入：`src/model/JITCustom.cu` 的 `jitPrepareGrad` 每次调用 `cudaMalloc` 未释放旧指针
  （CUDA JIT 路径，长期多次调用累积小量泄漏；建议单独修）。

## 2. Phase 2B（G2B）

### 2.1 新增状态层（EventData / AnalysisState / FitSnapshot）

| 文件 | 职责 |
|---|---|
| `include/app/EventData.h` / `src/app/EventData.cu` | 不可变数据侧状态：四动量、设备权重所有权、Σw、resident layout/offsets、`AmplitudeLayout` 几何、data order/particles/data files；`EventDataBuilder` 唯一构造入口；`release()` 幂等且上下文失效只 disarm；**M2 hotfix：拥有生命周期令牌 `EventDataEpoch`（shared_ptr 于 `Impl`；`release()`/move 推进 generation），供 `FitSnapshot::events()` 防悬空** |
| `include/app/AnalysisState.h` / `src/app/AnalysisState.cu` | θ / 常驻 A（`AmplitudeCache`）/ phsp Gram（`GramCache`）+ epoch/版本/ready；`ensureAmplitudes(theta)`、`ensureGram()`、`snapshot(event_data)`、`invalidateAll()`、`release()`；ops 注入（不直接调 CUDA/kernel，不拥有数据/权重/模型/workspace） |
| `include/app/FitSnapshot.h` | 调用作用域只读视图：非 owning、不可 copy/move、weak token 防 UAF、epoch+θ/A/Gram 版本检查；**M2 hotfix：增加 EventData 生命周期弱令牌 + generation；`events()` 在解引用前校验（EventData 析构/release/move 后抛 `std::logic_error`），`valid()` 仍只查 state token/epoch**；不进 pybind/Writer；失效后访问器抛 `std::logic_error` |
| `tests/cpu_backend/test_analysis_state.cpp` | host/CPU C++ 单测（假 ops）：M2 合并时 17 cases / 539 checks；**M2 hotfix 后 20 cases / 611 checks passed**（新增 EventData token destroyed/release/move/隔离；含 ASAN 验证） |

同步与失效语义（详见 `AnalysisState.h` 头部表）：

- `ensureAmplitudes(theta)`：nθ>0 时保守重算 A + ∂A/∂θ（不在 NLL 热路径做 D2H 比较），成功后
  `theta_version++/amp_version++/epoch++`、`gram_ready=false`；ops 抛错则全部 ready 清 false、
  `amp_version++/gram_version++/epoch++`，下次 ensure 可原地恢复；nθ==0 已就绪时 no-op。
- `ensureGram()`：仅当 `gram_ready==false` 时重建；成功后 `gram_version++/epoch++`；
  `phsp_freed` 流式模式不能从常驻 A 重建（构造期固定 Gram），显式报错并推进版本。
- `FitSnapshot` 访问器先校验 token/epoch/版本；任何 ensure/invalidate/release 都使旧 snapshot 失效。
- **EventData 生命周期（M2 hotfix）**：`snapshot.events()` 在 state token/epoch 校验之后、解引用
  `events_` 之前校验 `EventDataEpoch` 弱令牌与创建时 generation：EventData 先析构 → 令牌过期
  （`"EventData has been destroyed"`）；`release()`/move → generation 推进（报 released/moved）；
  均为 `std::logic_error` 而非 UAF。`valid()` 保持 `noexcept` 的 state-only 轻量检查（不查
  EventData 生命周期，EventData release 后仍可能为 true）；需要访问事件请直接调用 `events()`。
  令牌不延长 EventData 生命周期、不进入公共 API。
- 状态层无 NLL 热路径额外开销：free-θ NLL 只调用 `ensureAmplitudes`，不重建 Gram。

### 2.2 Runtime Fit/Resident 扩展

`include/runtime/Runtime.h` / `src/runtime/Runtime.cu` 在 Phase 2A 基础上新增 **Fit/Resident 内部接口**
（不绑定 Python 公共 API）：

- `RuntimeBuilder::makeFitRuntime(n_gpus, primary_dev=0, precision="auto")`：analysis 专用的**唯一** runtime；
  精度按旧 `Initialize.cu` 完整映射（CPU 全 double；CUDA double `.so`：auto/hybrid→hybrid、double→double、
  float→全 float（A/dF float2）；float `.so`：double→报错）。`spec()/resolvedSpec()` 反映 fit 口径；
  同时保留独立 1-GPU batch API 上下文供 `getIntensity/generateMC`，不触碰 resident A/dF。
- 内部 `RuntimeContext`（AmpCalc + 每 chain AmpCasDecay）工厂：批次 API 上下文、Fit 上下文（多 GPU）、
  按 k 懒建缓存的 batch-scan 上下文（`evaluateBatchAmplitudes`，供 BatchIntegrals/ResultBuilder/MatrixErrors
  的显式批扫描；每次 `invalidateBatchCaches`，与 fit/resident 隔离）。
- `evaluateResidentAmplitudes(ResidentMomentaBatch(View), A_ptrs)`：按 `AmpProgram` 初始模板物化 resident A
  到 AnalysisState 拥有的缓存（runtime 不拥有 A），语义与旧 `calculateAmplitudes` 初始物化一致；
  `ResidentMomentaBatchView` 零拷贝（不复制全量 momenta）；兼容 `readMomentaFromDat` 的额外初态键；
  early static release 按 chain×JP keep 集等价实现，全部完成后统一 `releaseStaticCasData()`。
- `recomputeResidentTheta(theta_dev, A_ptrs, offsets)`：仅按 device θ 指针重算 resident A + ∂A/∂θ 表
  （`AmpCalc::reComputeAmps`），不重建 SL 表、不 D2H；供 free-θ NLL/ensureAmplitudes 热路径。
- `evaluateBatchAmplitudes(...)`：任意 batch 的 A 表写入调用方缓冲（`theta_dev` 可选）；不触碰 fit/resident。
- 多 GPU：**2026-12-20 已由 2×A100-40GB 验证（job 1216779/1231296；全量 888/65/1/0、parity/
  results PASS，见顶部与 §5.6）**；此前 CPU harness k=2/k=1 与 fake 2/3 卡测试保留。

**M2 hotfix（2026-12-18，详见 §4）**：

- `RuntimeContext` 在 `prepareModelIndices(final_order)` **之前**把 `AmpProgramChain::sl_combinations`
  与预计算置换拓扑（`perm_index_space`/`perm_maps`/`perm_signs`/`identical_groups`）通过
  `AmpCasDecay::setSLCombinations`/`setPermTopology` 透传；运行期不再做 SL 笛卡尔积或
  `buildPermTopology`（仅未设置/索引空间或全同组不一致时由 cas 内部回退）。
- workspace 布局/字节全部来自 `BatchExecutionPlan::workspace_layouts_per_gpu`
  （theta | v_ext | upcast）；Runtime 不再有 `make_workspace_layout`/`align_up`/`max` 兜底公式，
  在 `allocate_buffers`/`validate_plan` 中只校验 plan 自洽并消费其 offsets/bytes；A 表、强度输出
  （独立预算）、workspace 分别按 plan 字段分配与复用。`plan_info_dict` 暴露
  `workspaceLayoutsPerGpu`（`{thetaOff,vExtOff,upcastOff,total}`）。
- API 定位：稳定公共窄接口为 `AmpEvaluator.intensity`；`AmplitudeRuntime` 与
  `RuntimeBuilder.makeRuntime` 为**内部/不稳定测试 API（非稳定公共接口）**；`RuntimeSpec`/
  `BatchExecutionPlan`/`WorkspaceLayout` 属内部计划元数据。
- **性能债（保留，非 2A 硬阻断）**：`intensity()` 仍无条件走 `AmpCalc::reComputeAmps` 生成 dF
  （功能正确）；列为 2C/ToyMC 前性能债，建议补 big-batch benchmark；批扫描不建 dF 的优化留 2C。
  **（2C 更新：优化未做；AmpCalc 缓存已纳入 2C 账本，见 §5/2C notes §2.8）**

### 2.3 analysis 集成（G2B 主体）

- **成员归属**：`EventData event_data_`（四动量/权重/Σw/resident layout/几何）、`AnalysisState state_`
  （θ/A/Gram/版本）、`std::unique_ptr<AmplitudeRuntime> runtime_`（唯一 fit runtime）。
  删除 `event_layout_`、`amplitudes_`、`Vp4_all_`、裸权重/Σw、`amp_calc_`、`FitState.theta` 与
  `calculateAmplitudes` 的模型展开（`AmpCasDecay/Amp2BD` 构造已完全移入 runtime）。
- **初始化**：`Initialize.cu` 读数据 → `EventDataBuilder`（geometry/events/momenta/weights）→
  `FitAllocationAdapter` 分配 resident A/Gram → `runtime_->evaluateResidentAmplitudes(...)` →
  构建 Gram（resident `buildPhspGramResident`；`phsp_freed` 流式用局部 layout + batch eval）→
  `state_.adoptCaches(A, Gram, initial_theta_dev, ops)`；`ops` 闭包分别接
  `recomputeResidentTheta`（失败重建）/ `rebuildPhspGram`。
- **唯一同步协议**：
  - `getNLL`：校验 → free-θ `ensureAmplitudes(theta)`（不 ensureGram）；nθ==0 `ensureGram()` →
    `FitSnapshot` + `NLLFunction`（runtime `ampCalc()`；NLLFunction 已删除内部 `reComputeAmps`）。
  - `getHessian`：`ensureAmplitudes(theta)` + `ensureGram()` → `FullHessian`（已删除内部重算/Gram 重建）；
    成功后 state θ/A/Gram 均为 params θ，**不回退旧 θ**（B4 修复）。
  - `reCalcAmp`：`ensureAmplitudes(theta)` + `ensureGram()`。
  - `getFitFractions`/`getEfficiency`：用 state 当前 θ 与 A；缺显式 Hessian 且需要 B̄ 时 `ensureGram()`
    （D3；显式 `hessian_in` 保持快路径但 Gram 不 ready 时也会确保）。
  - `computeMatrixErrors`：先 ensure A/Gram 到 params θ；`MatrixErrors` 的 set/get_theta 改为局部 θ 镜像
    （不写 state/EventData）；批积分走 runtime batch eval + 局部 offsets；结束 state 保持 params θ。
  - `writeResult`/`writeInterfResult`：校验（非法 params/H dtype/shape 在任何状态/文件变更前抛错）→
    ensure A/Gram → **`FitSnapshot` 内层计算作用域**内只读 A/EventData/Gram 并组装 host `FitResult`
    （局部 `EventLayout` 副本 + 非 owning `AmplitudeStore` 视图——`DevBuffer::view`/
    `MultiGpuStorage::set_views`——+ EventData 权重/四动量；MatrixIntegrator/computeMatrixErrors
    的显式 H 也在作用域内完成）→ **snapshot 作用域结束** → 之后才构造 `RootResultWriter` 并只
    消费 host `FitResult`（+ host `SavedWeightInputs`）；ResultBuilder 流式分支的 offset 改写只
    落在局部副本，EventData 保持不可变。**M2 hotfix**：`writeInterfResult` 的 `FitSnapshot` 已缩为
    内层作用域，结束后才构造 Writer；`writeResult` 原本如此；测试
    `test_write_paths_close_snapshot_before_writer` 静态校验两者顺序。
  - **`FitResult` 统一 host 载体（M2 hotfix）**：`include/output/FitResult.h` 新增
    `parameters{values,names,n_vector,n_theta}`、`interference_rec/gen`
    （`FitInterferenceMatrix{diag,off,N,W,n_partials}`）、`have_rec/have_truth`、
    `error_matrices`（`FitMatrixBlock{name,n,values}`）、`integrals`
    （`FitIntegrals{N_rec,W_rec,N_gen,W_gen,n_partials,present}`）、`interf_weights`
    （`FitInterfWeights{partial_names,pair_names,weights}`）。`RootResultWriter` 新增
    `writeDerivedResults(const FitResult&)`（干涉矩阵按 W 归一化、非空误差矩阵、integrals 树）与
    `writeInterfWeights(const FitResult&, const SavedWeightInputs&)`；**旧 5 参
    `writeInterfWeights` 签名已删除**（内部仅 `AnalysisWrite`/`test_result_writer` 调用）；
    `AnalysisWrite` 在 snapshot 内填 `FitResult`，Writer 只消费 `FitResult`，不再旁路接收
    `mi`/`err_tensors`。
  - **写结果异常路径 RAII（M2 hotfix）**：`writeInterfResult` 设备缓冲全部改
    `DevBuffer`/`OutputWorkspace`/`MultiGpuStorage` RAII；`ResultBuilder` 的裸 `cudaMalloc`
    （结果缓冲、`convertToLorentzVectors` 动量列表等）改 `DevBuffer`/`DeviceMomentaList` RAII
    （`writeResult` 同类风险一并消除）。窄测试故障注入（默认零行为）：
    `CTPWA_TEST_FAIL_WRITE_INTERF=<after_buffers|in_stream_chunk|before_writer>`、
    `CTPWA_TEST_FAIL_WRITE_RESULT=<after_buffers|in_gpu_loop|before_release|before_writer>`；
    测试校验注入异常后设备分配 ledger 无泄漏、state/θ/NLL/FF 一致且可恢复。
  - `getIntensity`/`generateMC`：走 fit runtime 的独立 batch 上下文（输入 CPU momenta/params → runtime
    `intensity`），返回 CPU float64 [N]；不触碰 state/A/Gram/EventData layout；保持 θ 依赖与
    writeResult totalweight 同比例。
  - 冷路径优化：`prepareStateAtTheta(allow_skip=true)` 在 state θ_host 与 params 尾段逐值相等且
    A/dF/(需要时)Gram 均 ready 时跳过重算；`getNLL` 热路径不 skip，仍每轮 ensure。
  - `writeInterfResult`：保留功能，C++ 注释与 Python docstring/help 标 `[deprecated]`（删除留 F4 兼容 PR）。
- **分配适配器**：`include/app/FitAllocationAdapter.h`（header-only，`PHASE 2B TEMPORARY`）集中
  resident A/Gram、batch A、事件分卡、流式 phsp 批窗口、`MemoryLayout` 预检公式（原样迁移、不新增公式）；
  **M2 hotfix(INV-01)**：`planCasKeep` 直接消费 `ChainInfo::resonance_combos_per_jp` 计数并校验与
  `intermediate_combs` 一致，不再重乘 `intermediate_combs × intermediate_resonance_map`；
  删除条件：Phase 2C P2C.2/P2C.4 由 ExecutionPlan 接管后。
- **fit 模块纯化**：`NLLFunction.h` 删除 forward 内 `reComputeAmps`；`FullHessian.cu` 删除内部
  `reComputeAmps` 与 `rebuildPhspGram`（`phsp_freed` 固定 Gram 守卫）；签名与数值计算不变。

### 2.4 G2B 验证结果

> 下列为 M2 合并时（2026-12-17）的构建结果；M2 hotfix 后的新增/更新验证见本节末尾与 §4.3/§3.6。

- **新增 G2B 验收测试**（`tests/test_state_interleaving.py` 改写 + `test_m2_state_protocol.py`、
  `test_m2_write_interf.py`、`test_m2_boundaries.py`，共 35 tests）：CPU **35 passed**。
  - B4 strict xfail 删除并转正：`getNLL(p1)->getHessian(p2)->getFitFractions(cpl1)` 的 A/Gram/θ/FF
    center+error 全部在 θ2；fresh 参考一致。
  - Gram 陈旧（G1/G2/D3）用非零 FF 误差列校准（fresh θ1≈0.01775 / θ2≈0.04605；旧 M1 构建 stale 差
    7.3%/27.8%）；新协议重算后与 fresh 一致。
  - 校验错误先于状态变更；双实例交错隔离；`getIntensity`/`generateMC` 不改 state；流式
    `CTPWA_WR_BATCH`/`free_phsp` 后 resident layout/FF/A 不漂移；writeInterfResult 同口径 + G3 θ 同步 +
    失败恢复；边界静态检查（单 runtime、无模型二次展开、FitSnapshot 私有、Writer 只吃 FitResult、
    deprecated 标记、FitAllocationAdapter 边界等）。
- **既有回归**（G2B 相关 12 文件）：CPU **62 passed, 16 skipped**（skip 为 GPU-only/双卡）。
- **Runtime 2A 回归**：`test_runtime_{evaluator,isolation,boundaries,core,program}.py` → **121 passed**。
- **C++ state 单测**：`test_analysis_state.cpp` → **539 checks passed**（17 cases）。
- **关键数值**：`simple` NLL = `1195.6211628598448`（与 M1 baseline 一致）；B4/Gram/写结果/份额/
  Hessian/效率等回归通过。
- **全量 CPU**（`_cpu.so`, backend=cpu；`pytest -q`，2026-12-17 22:13–22:31）：
  **743 passed, 63 skipped, 1 xfailed**（xfail 为既有 `with_deep_trans`；跳过均为 GPU-only/双卡用例）。
  其中原有 M1 测试与新增 M2 运行期/状态/G2B 测试均在全量内。
- **GPU 门禁**：见 §3 最终记录（CUDA 构建成功，RTX 5060 sm_120；运行中）。

**M2 hotfix 新增/更新验证（2026-12-18；新 CPU build2 19:58；最终门禁已复跑，详见 §3.6/§4.3）**：

- 新增/扩展测试：
  - `tests/test_m2_write_interf.py`：写结果 RAII/故障注入（writeInterfResult 计算与流式、writeResult
    4 个注入点）、snapshot-before-writer 作用域、ROOT A/B（对象/数值口径）；
  - `tests/test_m2_boundaries.py`：`FitResult` host-only、Writer 只消费 host `FitResult`、
    AnalysisWrite 委托输出层、FitSnapshot 调用作用域/非 owning/不可 copy、单 runtime/无模型二次展开等；
  - `tests/test_runtime_boundaries.py` / `test_runtime_core.py` / `test_runtime_evaluator.py` /
    `test_runtime_isolation.py` / `test_runtime_program.py`：`workspaceLayoutsPerGpu` 自洽、
    workspace 单一计划来源（无 runtime 公式）、precomputed SL/置换拓扑消费、零 theta 布局、
    AmpProgram 消费 ChainInfo 不重展开、内部/不稳定 API 文档标记、实例隔离（126 passed）；
  - `tests/test_pure_host_model.py` / `tests/cpu_backend/test_model_host_only.cpp` /
    `test_precheck_plan.cpp` / `test_result_writer.cpp`：ModelHost 单次推导、ChainInfo 消费、
    `planCasKeep` 计数、`writeDerivedResults`/`writeInterfWeights` 逐项一致性；
  - `tests/cpu_backend/test_analysis_state.cpp`：EventData 生命周期令牌（destroyed/release/move/隔离），
    **611 checks passed**（20 cases；539→611；含 ASAN 验证）。
- 最终门禁数字（2026-12-18 收口；详见 §3.6/§4.3）：
  - 纯 host `build_and_run.sh --pure-host-only` → **11975 checks / 0 failures**；`run_state_tests.sh`
    → **611 checks**；`build_and_run.sh` 全量 rc=0（含 precheck/result_writer/pure-host）；
    golden `--check` → **CHECK OK: 34 configs match**；
  - CPU 全量（`JOBS=4 bash scripts/run_tests_parallel.sh`，load 正常）→ **794 passed, 63 skipped,
    0 failed, 0 errors** + 既有 1 xfailed（`test_nll_finite_with_deep_trans`，不计入 passed）；
    CPU slow 7 配置 1 passed（1:59）；
  - runtime 5 文件 → **126 passed**（121→126）；m2-write 4 文件 → **42 passed, 3 skipped**；
    模型/计划 247 passed/1 skipped；ROOT A/B（m2-write）对象/数值逐位一致（除 upstream 并发
    归约 ~1e-15 噪声）；
  - GPU 单卡 RTX 5060（去重）→ **775 passed, 10 skipped, 1 xfailed**（旧 6 批 269/9/1 + M1 模型/
    计划 234 + M2 运行期 126 + M2 状态/写结果 45 + `test_device_leak.py` 8 + M1 基线 92/1 +
    GPU slow 1；分项见 §3.6/§4.3）；
  - post-hotfix M1 回归（`build/m2_post_hotfix_ab/out`）→ **PASS**（详见 §4.3）；
  - GPU benchmark 重跑覆盖（captured `2026-12-18T13:49:45Z`，cuda build `50b00aa-dirty/12:42:25Z`；
    `simple`/`with_trans`/`eff2`/`ident4`；耗时 19.32/38.79/27.61/21.33 s；仍单卡小样本，非大样本/
    多卡 Gate）。

### 2.5 已知限制/交接

1. **多 GPU**：**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；
   全量 pytest 888/65/1/0、multigpu parity/results PASS，见顶部与 §5.6）**；
   `makeFitRuntime(n_gpus)` 与 resident/batch-scan 多卡逻辑此前已用 CPU harness k=2/k=1 验证。
2. **`getIntensity`/`generateMC` 的 batch 上下文固定 1 GPU**：大 N 全落主卡（旧实现按 n_gpus 分摊）；
   对现有测试与单卡无影响；记入 2C/Phase 3 交接。
3. **`nθ==0` 的初始 Gram 复用**：init 的 `buildPhspGramResident` 与旧 `rebuildPhspGram` 在 nA==1 时
   kernel 路径不同（CGEMM vs 自定义 kernel），存在舍入差异风险；当前 G2B 用例（hess_mult/free_phsp）
   逐值通过；若后续要求严格逐位，可在 2C 统一 Gram builder。
4. **early static release 异常重建**：若 resident 物化在已释放固定 cas 后失败并重建，这些固定 cas 的表会
   驻留到 runtime 销毁（正确性不受影响，仅异常路径内存小回退）。
5. **FitAllocationAdapter 仍为临时**：Phase 2C 由 ExecutionPlan/完整账本接管并删除；不得新增尺寸公式。
6. **writeInterfResult** 保留并 deprecated；删除另开 F4 兼容性 PR。
7. **独立 ToyMC 入口**仍为 Phase 3；当前 `generateMC` 走 analysis 兼容包装 + 同一 runtime batch 上下文；
   `DecayInfo/AmpProgram` 共享规则已固定。
8. **GPU 精度档（`test_float_mode`/`test_precision`/`test_native_float`）** 依赖 fit runtime 的 float/double
   映射；需在 GPU 门禁验证（本机 GPU 轮次结果见 §3）。
9. **Phase 2C 未完成（M2 hotfix 后明确保留；2026-12-19 更新：已实现并 CPU 门禁通过，见下方
   2C 交接收口/§5）**：Fit/Resident ExecutionPlan、完整内存账本、删除
   `FitAllocationAdapter`、`DeviceManager` 查询失败回退 `total_memory`、多卡/大样本等；不得把
   Phase 2 说成全部完成。
10. **`intensity()` 性能债**：仍无条件 `AmpCalc::reComputeAmps` 生成 dF（功能正确、非 G2A 硬阻断）；
    列为 2C/ToyMC 前性能债，建议补 big-batch benchmark；批扫描不建 dF 的优化留 2C。
    **（2C 更新：性能债仍在，未做优化；见 §5/2C notes §2.8）**
11. **AmpCalc 内部缓存账本**：SL/dF/kin/static 等内部缓存是否纳入 2A 账本仍需 2C 明确。
    **（2C 更新：已纳入报告/计划/账本；JIT 未入账，`CTPWA_JIT=1` fail-fast）**
12. **API 稳定性**：稳定公共窄接口 `AmpEvaluator.intensity`；`AmplitudeRuntime`（含
    `evaluateAmplitudes`/`amplitudeDerivatives`）与 `RuntimeBuilder.makeRuntime` 为内部/不稳定
    测试 API；计划层类型（`RuntimeSpec`/`BatchExecutionPlan`/`WorkspaceLayout`）为内部元数据，
    可能随 2C 演进。**（2C 更新：稳定窄接口未变；新增 `_fit_plan()`/`_memory_ledger()` 与 fit
    报告均为内部/不稳定诊断；计划层新增 `FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`/
    `MemoryLedger` 仍为内部元数据；见 2C notes §5）**
13. **G2A/G2B 签收状态**：最新评审阻断项已修、**最终门禁通过**（§3.6/§4.3）；**正式签收由
    维护者确认**；本文件不代签。
14. **GPU 分配 ledger 范围**：`CTPWA_ALLOC_LEDGER=1` 的链接期 wrap 仅用于开发/测试构建，默认
    CUDA 构建未开启；故障注入/ledger 用例在 CPU 构建（ledger 始终生效）上验证 live_count 归零，
    在 GPU 构建上同一批用例验证异常恢复/状态一致/不崩溃（默认 CUDA 构建上 ledger 断言为平凡
    通过）。如需 CUDA 侧 ledger 门禁，须单独 `CTPWA_ALLOC_LEDGER=1 CTPWA_BACKEND=cuda` 构建；
    **不得表述为“GPU ledger 已验证”**。

**2C 交接收口（2026-12-19 更新；逐项对照上面 14 条；详见 §5 与
[doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)）**：

- 第 5 条（`FitAllocationAdapter` 临时）：**已解决**——Phase 2C 已删除
  `FitAllocationAdapter`/`MemoryLayout` 及旧测试，改由 `FitExecutionPlan` +
  `ExecutionPlanApply` + `MemoryLedger` 接管；
- 第 9 条（Phase 2C 未完成）：**实现/CPU/纯 host/单卡 GPU 门禁 + A-B + benchmark 已完成**
  （`RuntimeSpec` v2、Fit/Resident 计划、完整账本、删除适配器、B3、Backend 原语；单卡 GPU
  12 批 794/10/1；M1-M2 A/B PASS；benchmark 重跑写回）；**真实多卡/集群已由 2×A100-40GB 验证
  归档（2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results PASS）**；
  **PENDING（仅未跑项）**：G0 大样本/GPU benchmark/GPU A-B、原生 float `.so`、CUDA alloc
  ledger、`test_memory_monitor`、统一脚本新接入的集群端到端复验；**正式签收待维护者**；
- 第 10 条（`intensity()` 性能债）：**仍在**（2C 未做优化；仍无条件 `reComputeAmps` 生成 dF；
  批扫描不建 dF 优化亦未做）；
- 第 11 条（AmpCalc 内部缓存账本）：**已解决（JIT 除外）**——`AmpCasDecay`/`AmpCalc` 报告 API
  纳入计划/账本；默认 JIT 关闭，`CTPWA_JIT=1` 时计划显式 fail-fast（未入账，不静默低估）；
- 第 12 条（API 稳定性）：**2C 更新**——稳定公共窄接口仍为 `AmpEvaluator.intensity`；新增
  `_fit_plan()`/`_memory_ledger()` 与 fit runtime 报告均为内部/不稳定诊断；计划层类型新增
  `FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`/`MemoryLedger` 仍为内部元数据；
- 第 1 条（多 GPU）：多卡放置/拆分新增纯 host fake 2/3 卡测试；**真实多卡 GPU 门禁已由
  2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results
  PASS）**；G0 大样本/GPU benchmark/A-B 仍属缺口；
- 第 2 条（`getIntensity`/`generateMC` batch 上下文）：**仍为独立 1-GPU 上下文且不计入 fit
  ledger**（2C notes §2.8）；
- 第 3/4/6/7/8/13/14 条：2C 未改变（Gram builder 统一、early release 异常回退、deprecated
  `writeInterfResult`、独立 ToyMC 留 Phase 3、GPU 精度档待 GPU 门禁、G2A/G2B 签收边界、GPU
  alloc ledger 范围）。

## 3. 待办与最终合并前检查

> **状态（2026-12-18）**：§3.1–§3.5 是 M2 合并时与 M1 底座修复后的历史记录，保留不改写；
> M2 hotfix 重建后的门禁见 §3.6 与 §4。当前最终 GPU 门禁/benchmark 与最终 CPU 全量数字待
> lead 复跑后补发，不提前写死。

- [x] 全量 CPU 测试与 CUDA GPU 门禁（含 M1 旧批、M1 新测、M2 运行期、G2B 状态/写结果）记录到 §3。
- [x] 更新 `ARCHITECTURE_REFACTOR_PLAN.md` 状态/勾选与 `CHANGELOG.md`。
- [x] 最终提交前确认 tracked 文件无 `_cuda.so.bak`/构建产物；`doc/architecture-m2-*.md` 按需 force-add。

### 3.1 最终验证记录

环境：Linux/WSL2 16 CPU 线程；GPU = NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；
torch 2.12.0+cu132，ROOT 6.40.02。构建：`_cpu.so`（backend=cpu, precision=double）与
`_cuda.so`（backend=cuda, precision=double，运行期 auto→hybrid）均在本工作树重建。

> M1 复核补充证据（2026-12-18）：clean-parent `b901672` vs HEAD 的 7 配置 fingerprint、
> 17 配置静态/打印、4 配置 ROOT 输出 A/B 见 [doc/architecture-m1-ab.md](architecture-m1-ab.md)
> 与 `tests/baselines/ab_m1/`；单卡 RTX 5060 的 GPU 小样本 benchmark 已归档于
> `tests/baselines/benchmark_baseline_gpu_sm120.json`（当时 captured 2026-12-17T17:23:08Z；
> cuda build `60d3296-dirty / 16:54:56Z`；`simple`/`with_trans`/`eff2`/`ident4`；
> **小样本单卡，非大样本/多卡 Gate**；该 JSON 后由 M2 hotfix 构建重跑覆盖为 captured
> `2026-12-18T13:49:45Z`，见 §3.6/§4.3）。
> M1 复核底座修复后的最终重建门禁由 lead 收口，本节保留 M2 合并时的最终记录。

| 门禁 | 命令/范围 | 结果 |
|---|---|---|
| 全量 CPU | `cd tests && PYTHONPATH=.. CTPWA_QUIET=1 pytest -q` | **743 passed, 63 skipped, 1 xfailed**（17:54；xfail=既有 `with_deep_trans` NLL 1e30；skip=GPU-only/双卡） |
| G2B 独立验收（CPU） | `test_state_interleaving + test_fit_state_purity + test_m2_state_protocol + test_m2_write_interf + test_m2_boundaries` | **35 + 1 passed**（m2-verify 日志 35 passed；lead 含 fit_state_purity 后 36；见 GPU 40） |
| G2B 独立验收（GPU） | 上述 4 文件 + `test_fit_state_purity.py` | **40 passed**（4:23；含 B4、Gram 陈旧、写结果、getIntensity/generateMC、边界与 fit 纯度） |
| 2A runtime 回归（CPU） | `test_runtime_{evaluator,isolation,boundaries,core,program}.py` | **121 passed**（91s） |
| 2A runtime + M1 基线（GPU） | 上述 5 文件 + `test_sampling_math.py` + `test_static_model_baseline.py` | **213 passed, 1 skipped**（6:48） |
| 精度档（GPU） | `test_float_mode.py test_precision.py test_native_float.py` | 见 §3.2（GPU 旧门禁 batch 2；含 double .so 的 hybrid/float/double 与 native float skip 语义） |
| C++ state host 单测 | `bash scripts/run_state_tests.sh` | **all 539 checks passed**（17 cases） |
| 静态门禁 | `scripts/check_device_calls.sh`、`scripts/check_output_purity.sh` | 通过（0 违规） |
| M1 旧 GPU 门禁（6 批） | `scripts/run_tests_gpu.sh` 各批（手动分批） | 见 §3.2 |

### 3.2 GPU 旧门禁复跑（M1/M2 合并后）

使用 2B 合并后的 `_cuda.so`（backend=cuda, precision=double；运行期 auto→hybrid）手动分批复跑
`scripts/run_tests_gpu.sh` 的旧门禁：

| 批 | 结果 |
|---|---|
| 数值核心（numerical/hessian_diagnostics/hessian_bwr_spec） | 48 passed, 1 xfailed |
| 精度档（float_mode/precision/native_float） | 12 passed, 2 skipped |
| 份额/矩阵/写出（efficiency/identical/matrix_errors/matrix_validation/write_result_robustness/data_weights_write） | 45 passed, 3 skipped |
| 模型/约束（constraints/barrier/custom*/interp/nested_resonances） | 43 passed |
| phsp/干涉（free_phsp*/static_budget/interference/legends/plot_obs） | 22 passed |
| 端到端/其它（endtoend/ownership/.../mc/mc_amplitude/read_interference_example） | 94 passed, 4 skipped |
| **合计** | **264 passed, 9 skipped, 1 xfailed**（与 M1 基线一致） |
| M1 模型/计划（parameter_plan/architecture_boundaries/model_host_only/config_validation） | **200 passed**（8:02） |
| M1 基线/状态 + M2 运行期（runtime 5 文件 + sampling_math + static_model_baseline） | **213 passed, 1 skipped** |
| M2 状态/写结果（G2B 5 文件） | **40 passed** |

备注：

- 第一次把 batch1–4 串在一个 `gpu_run` 进程里时，前 3 批通过、batch4 因**上一段超时任务被杀后
  遗留的 GPU 显存**报 `slamp table exceeds device memory`；该任务结束后单独/完整重跑 batch4
  为 43 passed，最终表以上述重跑为准，不是代码回归。
- 2B 后旧门禁各批耗时较 M1 记录有所增加（如 batch1 79→128 s、batch3 157→329 s、batch5
  127→236 s）；可能与 runtime batch eval 同时准备 ∂A/∂θ 表、GPU 环境负载/频率有关，本轮未做
  单独 profile。NLL 热路径工作量与 M1 相同（ensure 的 `reComputeAmps` 即旧 NLLFunction 内部
  工作）；batch scan 不建 dF 的优化列入 2C/后续交接。

### 3.3 GPU 门禁合计与未覆盖

- 合并后 GPU 门禁合计：**717 passed, 10 skipped, 1 xfailed**（旧 6 批 264/9/1 + M1 计划 200 +
  runtime/M1 基线 213/1 + G2B 40；`test_static_model_baseline.py` slow 7 配置见 §3.4）。
- GPU 小样本 benchmark：**已归档并随后由 M2 hotfix 构建重跑覆盖**
  `tests/baselines/benchmark_baseline_gpu_sm120.json`（最新 captured `2026-12-18T13:49:45Z`；
  cuda build `50b00aa-dirty / 12:42:25Z`；RTX 5060 单卡；`simple`/`with_trans`/`eff2`/`ident4`；
  耗时 19.32/38.79/27.61/21.33 s；**非大样本性能基线，也非多卡 Gate**；M2 合并时旧值
  captured `2026-12-17T17:23:08Z` / `60d3296-dirty` 见 `doc/architecture-m1-baseline.md` §6 历史注；
  大样本/profiler launch 配置/多卡性能仍待补，见 `doc/architecture-m1-ab.md` §10）。
- 跳过项：GPU-only/双卡/原生 float 构建专属用例（`test_native_float` 在 double `.so` 上 skip 等）；
  `test_memory_monitor` 需 40GB 级显存，按既定门禁未跑（2×A100-40GB 轮亦未跑）。
- 未覆盖/已知风险：**真实多 GPU 已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；见顶部
  与 §5.6）**；G0 大样本/GPU benchmark/GPU A-B、原生 float `.so` 构建、真机 JIT 泄漏、2C
  内存账本等仍待。

### 3.4 slow baseline（可选）

`CTPWA_BASELINE_SLOW=1 pytest test_static_model_baseline.py -q -k slow`（GPU）→ **1 passed,
86 deselected**（5:11；7 个 slow 配置的静态模型 golden 与 M1 基线一致）。

### 3.5 M1 底座修复重建后最终门禁记录（2026-12-18；hotfix 前；不改写 M2 结论）

> 本节只追加 host-model/small-fixes 落盘并重建后的最终门禁记录。最终构建：CPU build_time
> `2026-12-17T16:34:18Z`、CUDA build_time `2026-12-17T16:54:56Z`，`git_revision=60d3296-dirty`
> （先构建后提交；源码树=最终提交树）。**M2 合并时历史记录（CPU 743/63/1、GPU 717/10/1）
> 保留在 §2.4/§3.1–§3.4，不改写**。
> 注：本节记录在 **M2 hotfix 之前**；M2 hotfix 后的门禁见 §3.6 与 §4（不沿用本节数字作为
> hotfix 后最终值；M1 clean-parent A/B 证据本身保持有效）。

- **CPU 全量**：`JOBS=5 bash scripts/run_tests_parallel.sh` → **781 passed, 63 skipped,
  0 failed, 0 errors**；另既有 `tests/test_numerical.py::test_nll_finite_with_deep_trans`
  1 xfailed（不计入 passed；单跑 CPU `test_numerical` 为 37 passed / 1 xfailed）。
- **CPU slow 7 配置**：1 passed（1:47）。
- **C++ host / golden**：纯 host `build_and_run.sh --pure-host-only` → 5940 checks / 0 failures；
  `run_state_tests.sh` → 539 checks；`build_and_run.sh` 全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；`capture_static_model_baseline.py --check` → 34 configs match。
- **GPU（单卡 RTX 5060，去重）**：**756 passed, 10 skipped, 1 xfailed**（不含 slow 基线
  755/10/1；M2 历史 717/10/1 保留）= 旧 6 批 269/9/1（b1 48+1xfail、b2 12+2skip、b3 45+3skip、
  b4 43、b5 22、b6 99+4skip，b6 含新增 `test_fit_mode` 8）+ M1 模型/计划批 233
  （parameter_plan 96 + arch 10 + model_host 6 + pure_host 27 + precheck 5 +
  config_validation 89；G1a 56 中 fit_mode 8 已计入旧 b6，去重不重复计）+ M1 基线批 92/1
  + M2 运行期 121 + M2 G2B 40 + GPU slow 1（5:16）。CUDA 以常规 bash
  `TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=6` 构建（`gpu_run` 后台构建会被 ~5 min 信号终止；
  日志 `build/m1_foundation_cuda_build4.log`）。
- **M1 clean-parent A/B final**：PASS，unexpected=0；GPU 小样本 benchmark 已归档（§3.3）。
  详见 `doc/architecture-m1-ab.md` §11、`doc/architecture-m1-baseline.md` §7.2/§11、
  `doc/architecture-m1-notes.md` §7.5。**本节为 hotfix 前记录；G1 阻断项已关闭、验收条件已
  具备，G0 仍缺大样本性能基线（**真实多卡 GPU 门禁已由 2×A100-40GB 验证归档，2026-12-20，
  job 1216779/1231296；见顶部与 §5.6**），正式签收由维护者确认；M2 hotfix 后的
  门禁/状态见 §3.6/§4。**

### 3.6 M2 hotfix 重建后最终门禁记录（2026-12-18 晚；收口）

> **提交**：M2 hotfix 代码/测试提交 `42a9921`（`fix(architecture): M2 hotfix 关闭 G2A/G2B
> 评审阻断项`）；文档与门禁脚本提交紧随其后（最终 HEAD 为文档提交）。
> **构建**（先构建后提交，故 build_info 保留 `50b00aa-dirty`，源码树=42a9921）：
> - CPU `_cpu.so`：`build_time=2026-12-18T11:56:41Z`（本地 19:58），`git_revision=50b00aa-dirty`；
>   常规 `MAX_JOBS=6` 构建；
> - CUDA `_cuda.so`：`build_time=2026-12-18T12:42:25Z`（本地 20:43），`git_revision=50b00aa-dirty`；
>   高负载下 `setup.py` 后台构建多次被终止，最终改用直接 ninja（25 targets）+ `setup.py` link
>   （不影响产物；日志 `build/m2_hotfix_cuda_ninja.log` / `build/m2_hotfix_cuda_link.log`）。
> 环境：Linux/WSL2 16 CPU 线程；单卡 NVIDIA RTX 5060 8GB（sm_120，CUDA 13.2）；torch
> 2.12.0+cu132，ROOT 6.40.02。**M1 底座修复后旧记录（CPU 781/63/1、纯 host 5940、GPU
> 756/10/1）保留为 hotfix 前历史，不当作 hotfix 后最终值。**

| 门禁 | 命令/范围 | 最终结果 |
|---|---|---|
| 纯 host C++ | `build_and_run.sh --pure-host-only` | **11975 checks / 0 failures**（`test_model_host_only` 本体） |
| C++ state | `bash scripts/run_state_tests.sh` | **611 checks passed**（20 cases；539→611；含 EventData 生命周期令牌；ASAN 验证） |
| `build_and_run.sh` 全量 | 含 precheck / result_writer / pure-host | **rc=0**（无失败） |
| golden 漂移 | `capture_static_model_baseline.py --check` | **CHECK OK: 34 configs match** |
| CPU 全量（新 CPU build2，load 正常） | `JOBS=4 bash scripts/run_tests_parallel.sh` | **794 passed, 63 skipped, 0 failed, 0 errors** + 既有 1 xfailed（`test_nll_finite_with_deep_trans`，不计入 passed） |
| CPU slow 7 配置 | `CTPWA_BASELINE_SLOW=1` | **1 passed**（1:59） |
| 模型/计划 | `m2_hotfix_model_tests` | **247 passed, 1 skipped** |
| 2A runtime（CPU） | 5 文件（evaluator/isolation/boundaries/core/program） | **126 passed**（121→126） |
| G2B 写结果/边界（CPU） | m2-write 4 文件 | **42 passed, 3 skipped**；ROOT A/B（m2-write）对象/数值逐位一致（除 upstream 并发归约 ~1e-15 噪声） |
| GPU 单卡（去重合计） | 单卡 RTX 5060 | **775 passed, 10 skipped, 1 xfailed** |
| GPU 分项 | 旧 6 批 / M1 模型计划 / M2 运行期 / M2 状态写结果 / device_leak / M1 基线 / slow | **269/9/1**（b1 48+1xfail、b2 12+2skip、b3 45+3skip、b4 **43**、b5 22、b6 99+4skip）+ **234**（m1a 49 = pure_host 28+model_host 6+arch 10+precheck 5；m1b 185 = parameter_plan 96+config 89）+ **126** + **45** + **8** + **92/1** + **1** |
| post-hotfix M1 回归 | `ab_m1_parent_vs_head.py` → `build/m2_post_hotfix_ab/out`（ignored） | **PASS**：fingerprint 7/7（NLL Δ0、grad ≤1.364e-11（simple；gs 1.182e-11）、hess ≤2.274e-13）、静态 17 配置 expected=57/unexpected=0、ROOT 4/4 逐位一致；head build_info `50b00aa-dirty/2026-12-18T11:56:41Z` |
| GPU benchmark | `tests/baselines/benchmark_baseline_gpu_sm120.json` | **已用 hotfix 构建重跑覆盖**：captured `2026-12-18T13:49:45Z`；cuda build `50b00aa-dirty/12:42:25Z`；4 配置 `simple`/`with_trans`/`eff2`/`ident4`；耗时 19.32/38.79/27.61/21.33 s；仍单卡小样本，非大样本/多卡 Gate |

**GPU b4 与 8GB 单卡既有显存压力**：`constraints/barrier/custom*/interp/nested_resonances`
七文件同进程在 8GB 卡上复现既有显存压力（`test_interp`/`test_nested_resonances` 报 slamp OOM；
旧 M2 日志 `build/m2_2b_gpu_old_batch4.log` 也曾整批 41 passed + 2 errors，随后 rerun 43 passed）。
本次拆为 b4a（constraints/barrier/custom*/custom_models/custom_q0 → 38 passed）+ b4b
（interp/nested_resonances → 5 passed）= 43 passed；**非 hotfix 引入**，`scripts/run_tests_gpu.sh`
已拆批并注明原因；建议后续批次拆分或增加显存隔离。

**GPU 分配 ledger 范围**：`CTPWA_ALLOC_LEDGER=1` 的链接期 wrap 仅用于开发/测试构建，默认 CUDA
构建未开启；新建故障注入/ledger 用例在 CPU 构建（ledger 始终生效）上验证 live_count 归零，在
GPU 构建上同一批注入用例验证异常恢复/状态一致/不崩溃（默认 CUDA 构建上 ledger 断言为平凡通过）。
如需 CUDA 侧 ledger 门禁，须单独 `CTPWA_ALLOC_LEDGER=1 CTPWA_BACKEND=cuda` 构建；**不得表述为
“GPU ledger 已验证”**。

**CPU 全量过程记录**：新 build2 首次全量因多任务高负载 3 文件超时（`test_device_leak.py`/
`test_efficiency.py`/`test_endtoend.py`，rc=124；已见 passed=775/63 skipped）；3 文件单独重跑
27 passed/4 skipped；随后 load 正常下 `JOBS=4` 全量重跑 **794 passed/63 skipped/0 failed/
0 errors**（`build/m2_hotfix_cpu_full3.log`）。**不把超时当通过或失败**。

已知日志：`build/m2_hotfix_build_and_run.log`（纯 host 11975 / 全量 rc=0）、
`m2_hotfix_state.log`（611）、`m2_hotfix_model_tests.log`（247/1）、`m2_hotfix_cpu_full.log`
（hotfix 前旧 build 792）、`m2_hotfix_cpu_full3.log`（最终 794/63/0/0）、
`m2_hotfix_cuda_ninja.log` / `m2_hotfix_cuda_link.log`（CUDA 构建）、
`m2_hotfix_gpu_runtime.log`（126）、`m2_hotfix_gpu_m1a.log`（49）、`m2_hotfix_gpu_m1b.log`
（185）、`m2_hotfix_gpu_g2b.log`（45）、`m2_hotfix_gpu_device_leak.log`（8）、
`m2_hotfix_gpu_base.log`（92/1）、`m2_hotfix_gpu_slow.log`（1）、`m2_hotfix_gpu_old*.log`、
`m2_hotfix_gpu_benchmark.log`；post-hotfix A/B 产物 `build/m2_post_hotfix_ab/out/`（ignored）。

---

## 4. M2 hotfix 与最新独立评审核验（2026-12-18）

> 背景：session-69ecb 在 `50b00aa` 上做了最新独立评审（row 1249/1218/1231/1225），指出
> G2A INV-01/INV-05、G2B 写结果设备缓冲异常路径泄漏、FitSnapshot 作用域、FitResult 载体、
> FitSnapshot EventData 生命周期令牌与 API 定位等问题；lead 团队已修复并提交为 **`42a9921`**
> （`fix(architecture): M2 hotfix 关闭 G2A/G2B 评审阻断项`；文档/门禁脚本提交紧随其后）。
> **本节为当前权威状态；§1–§3 中 M2 合并时历史记录保留，冲突处以本节为准。**

### 4.1 评审问题与修复清单

| # | 评审项 | 修复 | 状态 |
|---|---|---|---|
| 1 | G2A INV-01：`AmpProgram` 重新展开 chain nodes/SL/共振组合/identical/nSigma | `ChainInfo` 构造期唯一展开并保存 `nodes_per_jp`/`sl_combinations_per_jp`/`resonance_combos_per_jp`/`identical_groups`；`AmpProgram` 只消费并预计算置换拓扑（`sl_combinations`/`perm_index_space`/`perm_maps`/`perm_signs`）；`AmpCasDecay` 经 `setSLCombinations`/`setPermTopology` 消费（未设置/不一致时 fallback）；`ModelHost` 仅 `Info.cu` 调用；`FitAllocationAdapter::planCasKeep` 改用 `resonance_combos_per_jp` | **阻断项关闭** |
| 2 | G2A INV-05：`BatchExecutionPlan` 未唯一决定 workspace 布局/offsets | 新增 `WorkspaceLayout{theta_off,v_ext_off,upcast_off,total}` 与 `workspace_layouts_per_gpu`；`ExecutionPlan.cu` 唯一计算（theta\|v_ext\|upcast 三区，256B 对齐）；workspace 仅 theta+v_ext+upcast，intensity 为独立输出预算；删除 Runtime `make_workspace_layout`/`align_up`/`max` 兜底；`plan_info_dict` 增 `workspaceLayoutsPerGpu` | **阻断项关闭** |
| 3 | G2B 确定 bug：`writeInterfResult` 设备缓冲异常路径泄漏（`writeResult` 同类风险） | `writeInterfResult` 全部 `DevBuffer`/`OutputWorkspace`/`MultiGpuStorage` RAII；`ResultBuilder` 裸 `cudaMalloc`/动量列表 RAII 化；故障注入 `CTPWA_TEST_FAIL_WRITE_INTERF`/`CTPWA_TEST_FAIL_WRITE_RESULT`（默认零行为）与异常恢复/ledger 测试 | **已修** |
| 4 | G2B snapshot 作用域：`writeInterfResult` 先 Writer 后关 snapshot | 缩为内层计算作用域，结束后才构造 `RootResultWriter`；`writeResult` 原本如此；静态测试 `test_write_paths_close_snapshot_before_writer` | **已修** |
| 5 | G2B `FitResult` 统一 host 载体 | `FitResult` 新增 `parameters`/`interference_rec/gen`/`have_rec/have_truth`/`error_matrices`/`integrals`/`interf_weights`；Writer 新增 `writeDerivedResults`、`writeInterfWeights(const FitResult&, const SavedWeightInputs&)`（旧 5 参删除）；`AnalysisWrite` snapshot 内填 FitResult，Writer 只消费 FitResult | **已修** |
| 6 | G2B 风险：`FitSnapshot` 仅靠调用约定防 EventData 悬空 | 增加 `EventDataEpoch` 生命周期令牌（shared_ptr 于 `EventData::Impl`）；`FitSnapshot` 存弱令牌 + generation，`events()` 校验后解引用；release/move 推进 generation；`valid()` 仍只查 state token/epoch | **已修** |
| 7 | API 定位未决（PLAN §9 第 3 项） | 稳定公共窄接口=`AmpEvaluator.intensity`；`AmplitudeRuntime`（含 `evaluateAmplitudes`/`amplitudeDerivatives`）与 `RuntimeBuilder.makeRuntime` 保留绑定但明确标为内部/不稳定测试 API；计划层类型为内部元数据；docstring 同步 | **已决定并落地** |
| 8 | 未修复/保留项 | Phase 2C（Fit/Resident ExecutionPlan、完整内存账本、删除 FitAllocationAdapter、DeviceManager 查询失败回退 total_memory、多卡/大样本等）；`intensity()` 无条件 reComputeAmps 生成 dF 的性能债；AmpCalc 内部 SL/dF/kin/static 缓存账本归属；批扫描不建 dF 优化 | **保留至 2C** |

### 4.2 合同细则（与旧文档不同之处）

- **模型层**：`ModelHost` 不再是 Info 与 AmpProgram 共用的“两遍推导”；`Info.cu` 是唯一生产调用方，
  `AmpProgram` 消费 `ChainInfo`。`ChainInfo::resolvedResonanceCombos(jp)` 按 `{tag,name}` 在对应
  `intermediate_resonance_map` 槽内查表（越界/形状/查表失败抛 `runtime_error`）；`Info` 构造期校验
  per-JP 表尺寸、步数、SL 计数、共振组合与 `slcombs_per_jp`/`nsigma_per_jp` 一致。`buildChainNodes`
  仅测试/诊断对照（`test_model_host_only` 校验与 `nodes_per_jp` 一致）。`FitAllocationAdapter::planCasKeep`
  直接读 `resonance_combos_per_jp[jp].size()`。
- **预计算消费**：`AmpProgram::build` 用 `ctpwa::buildPermTopology` 预计算置换拓扑（索引空间=链节点
  粒子∪finalStateOrder 字母序；`perm_maps[σ-1]`、`perm_signs[σ]`、`perm_signs[0]=+1`）；
  `AmpCasDecay` 仅当自身 `particleToIndex_`/`identical_groups` 与预计算一致时复用，否则回退
  `buildPermTopologies()`；`getSLCombinations()` 优先预计算并校验步数，未设置回退
  `slCombinations(desc_.nodes())`。
- **计划/预算**：`workspace_layouts_per_gpu[g]` 三区 256B 对齐（theta=|θ|·8、v_ext=nAmp·16、
  upcast=需 hybrid/auto 上转时 n_g·nPolar·nAmp·16）；`workspace_bytes_per_gpu[g]==total`、
  `workspace_bytes==Σ`；`intensity_bytes*` 独立；`amp_bytes*`/`amp_table_bytes` 独立。
  `plan_info_dict` 字段：`ampElemBytes`、`eventsPerGpu/eventsOffsets/ampOffsets`、
  `ampBytesPerGpu/ampTableBytes`、`intensityBytesPerGpu/intensityBytes`、
  `workspaceBytesPerGpu/workspaceBytes`、`workspaceLayoutsPerGpu`（每项 `thetaOff/vExtOff/upcastOff/total`）。
  `test_zero_theta_workspace_is_vector_region_only` 验证 `nTheta==0` 时 theta 区长度 0、v_ext 区仍 >0、
  intensity 预算独立。
- **写结果/状态**：`writeInterfResult` RAII + 内层 snapshot；`FitResult` 字段与 Writer API 见 §4.1；
  `FitSnapshot::events()` 的 EventData 校验顺序为：state token/epoch → EventData 弱令牌/generation →
  未 release → 版本；`valid()` 不查 EventData 生命周期（保持既有语义）。`EventData` 析构 → destroyed；
  `release()`/move → generation 推进（released/moved_from）；snapshot 不延长 EventData 生命周期。
- **API 定位**：稳定公共窄接口 `AmpEvaluator.intensity`；`AmpEvaluator`/`RuntimeBuilder.makeEvaluator`
  为稳定 owning facade 入口；`AmplitudeRuntime`、`RuntimeBuilder.makeRuntime`、`RuntimeSpec`/
  `ResolvedRuntimeSpec`/`BatchExecutionPlan`/`WorkspaceLayout` 为内部/不稳定（测试/2C 接线）接口；
  `FitSnapshot`/`FitResult` 不进入公共 API；`test_internal_runtime_api_is_marked_unstable_in_python_docs`
  校验 docstring 标记。
- **M1 A/B 不受影响**：M2 hotfix 只改 runtime/state/output 路径；历史 M1 clean-parent A/B
  （`doc/architecture-m1-ab.md`、`tests/baselines/ab_m1/`；parent `b901672` vs 旧 build
  `60d3296-dirty`）与 M1 最终门禁（§3.5）保持历史归档不变。**post-hotfix M1 回归已 PASS**：
  `ab_m1_parent_vs_head.py`（out `build/m2_post_hotfix_ab/out`，ignored）fingerprint 7/7
  （NLL Δ0、grad ≤1.364e-11、hess ≤2.274e-13）、静态 17 配置 expected=57/unexpected=0、
  ROOT 4/4 逐位一致（§4.3）。

### 4.3 验证与门禁（2026-12-18 最终）

- 最终门禁见 §3.6（纯 host **11975** checks/0 failures；state 611 checks；CPU 全量
  **794/63/0/0** + 1 xfailed；CPU slow 1 passed（1:59）；模型/计划 247/1；runtime 126；
  m2-write 4 文件 42/3；golden **CHECK OK: 34 configs match**；单卡 GPU **775/10/1**；
  post-hotfix M1 回归 PASS；GPU benchmark 重跑覆盖）。
- **post-hotfix M1 回归（`build/m2_post_hotfix_ab/out`，ignored）**：parent `b901672`
  （`16:08:11Z`）vs head `50b00aa-dirty`（`2026-12-18T11:56:41Z`，源码树=热修复提交
  `42a9921`）：fingerprint 7/7 一致（NLL max|Δ|=0、grad ≤1.364e-11（simple；gs 1.182e-11）、
  hess ≤2.274e-13，坏点 0）；静态/打印 17 配置 expected=57、unexpected=0；ROOT 4/4 配置
  （`_0`/`_sw`）逐位一致、unexpected=0。**M1 历史归档 `tests/baselines/ab_m1/` 保持不动**。
- **GPU benchmark（已用 hotfix 构建重跑覆盖）**：`tests/baselines/benchmark_baseline_gpu_sm120.json`
  （19,410 B；captured `2026-12-18T13:49:45Z`；`backend=cuda`；build_info
  `git_revision=50b00aa-dirty, build_time=2026-12-18T12:42:25Z, has_cuda=true`；4 配置
  `simple`/`with_trans`/`eff2`/`ident4`；耗时 19.32/38.79/27.61/21.33 s；中位数表见
  `doc/architecture-m1-baseline.md` §6 与 `doc/architecture-m1-ab.md` §9/§11）。**仍为单卡
  小样本 benchmark，不是大样本性能基线、也不是多卡 Gate**；CPU/GPU NLL 相对差与旧值同
  （≤6.8e-9；NLL 值与旧 benchmark 一致）。
- **GPU b4 说明**：七文件同进程在 8GB 卡上复现既有显存压力（`test_interp`/`test_nested_resonances`
  slamp OOM）；旧 M2 日志 `build/m2_2b_gpu_old_batch4.log` 也曾整批失败、rerun 通过。本次拆成
  b4a 38 + b4b 5 = 43 passed，`scripts/run_tests_gpu.sh` 已拆分并注明原因；**非 hotfix 引入**；
  建议后续批次拆分/显存隔离。详见 §3.6。
- **GPU 分配 ledger 范围**：`CTPWA_ALLOC_LEDGER=1` 链接期 wrap 仅用于开发/测试构建，默认 CUDA
  构建未开启；故障注入/ledger 用例在 CPU 构建（ledger 始终生效）验证 live_count 归零，在 GPU
  构建上验证异常恢复/状态一致/不崩溃（默认 CUDA 构建上 ledger 断言为平凡通过）。如需 CUDA 侧
  ledger 门禁，须单独 `CTPWA_ALLOC_LEDGER=1 CTPWA_BACKEND=cuda` 构建；**不得夸大为“GPU ledger
  已验证”**。
- 新增/更新测试覆盖：
  - `tests/test_m2_write_interf.py`：writeInterfResult/writeResult 故障注入（`after_buffers`/
    `in_stream_chunk`/`in_gpu_loop`/`before_release`/`before_writer`）、异常恢复、snapshot 作用域、
    RAII 静态检查、ROOT A/B；
  - `tests/cpu_backend/test_analysis_state.cpp`：EventData token destroyed/release/move/隔离；
  - `tests/test_m2_boundaries.py`：FitResult host-only、Writer 只吃 FitResult、AnalysisWrite 委托；
  - `tests/test_runtime_boundaries.py`：workspace 单一计划来源、内部 API 文档标记、预计算消费；
  - `tests/test_runtime_core.py`：零 theta workspace 布局；`test_runtime_program.py`：
    AmpProgram 消费 ChainInfo；`test_pure_host_model.py`/`test_model_host_only.cpp`：ModelHost
    单次推导与 ChainInfo 消费；`test_result_writer.cpp`：writeDerivedResults/writeInterfWeights。
- **签收**：G2A/G2B 阻断项已修、最终门禁通过；**正式签收由维护者确认**（本文件不代签）。

### 4.4 G2A/G2B 状态与未完成项

- **G2A/G2B**：最新评审阻断项已修（§4.1 1–7），**最终门禁通过**（§3.6/§4.3）；**正式签收
  由维护者确认**（本文件不代签，不写成“G2A/G2B 已签收”）。
- **Phase 2C 状态（2026-12-19 更新；M2 时点为未完成）**：M2 时点 Phase 2C 的 Fit/Resident
  ExecutionPlan、完整内存账本、删除 `FitAllocationAdapter`、`DeviceManager` 查询失败回退
  `total_memory` 等未完成；**随后 Phase 2C 已实现，并通过 CPU/纯 host 门禁、单卡 GPU 门禁
  （12 批 794/10/1）、GPU golden/fingerprint、GPU benchmark 重跑、M1-M2 A/B（CPU）PASS**
  （见 §5 与 [doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)）；
  **真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；全量
  888/65/1/0、parity/results PASS，见顶部与 §5.6）**；**PENDING（仅未跑项）**：G0 大样本/GPU
  benchmark/GPU A-B、原生 float `.so`、CUDA alloc ledger、`test_memory_monitor`、统一脚本新接入
  的集群端到端复验；**正式签收待维护者**。**仍不要把 Phase 2 说成全部完成**。
- **性能/账本债（2C 更新）**：`intensity()` 仍无条件 `reComputeAmps` 生成 dF（功能正确、非
  G2A 硬阻断；2C/ToyMC 前性能债，仍未做）；AmpCalc 内部 SL/dF/kin/static 缓存**已通过报告 API
  纳入 2C 计划/账本**（JIT 除外；`CTPWA_JIT=1` 计划 fail-fast）；批扫描不建 dF 优化**仍未做**。
- **GPU b4 / ledger 限制**：8GB 单卡 b4 需拆批（b4a 38 + b4b 5；既有显存压力，非 hotfix 引入）；
  默认 CUDA 构建未开启 `CTPWA_ALLOC_LEDGER`，**GPU ledger 未作为门禁验证**（仅 CPU ledger +
  GPU 异常恢复/状态一致测试；见 §4.3）。
- **其他未验证**：**真实多卡 GPU 已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；
  见顶部与 §5.6）**；原生 float `.so`、大样本性能/显存账本、真机 JIT 泄漏（既有）、
  `test_memory_monitor`（~40 GB）仍待。**2C 补充**：G0 仍缺大样本基线与 GPU benchmark/GPU A-B；
  `scan_workspace`/`scan_runtime_cache` 无实际报告；GPU alloc ledger 默认未启用。
- **正式签收**：由维护者确认；此前 M1 的 G1/G0 状态见 `ARCHITECTURE_REFACTOR_PLAN.md` 顶部，
  M1 clean-parent A/B 历史证据不受本次 hotfix/2C 影响（post-hotfix M1 回归 PASS，见 §4.3；
  **post-2C M1-M2 A/B（CPU）已执行并 PASS**，见 §5）。

## 5. Phase 2C 交接归档（2026-12-19）

> 背景：M2 notes §1.5/§2.5/§4.4 中的“Phase 2C 未完成/待 2C”是 2026-12-18 时点记录；
> 2026-12-19 Phase 2C 已实现，并通过 CPU/纯 host、单卡 GPU 门禁、GPU golden/fingerprint、
> GPU benchmark 重跑与 M1-M2 A/B（CPU），本节作为 M2 文档的收口归档，详细实现、G2C 对照与
> 残余风险见 [doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)。

- **实现范围（P2C.1–P2C.5）**：
  - `RuntimeSpec` v2（`Batch`/`FitResident`/`ToyMC`、`streaming`、`event_layout`；去掉
    `batch_mode` 字段并保留 `batchMode` 兼容属性）；
  - `FitExecutionPlan`/`GpuMemoryPlan`/`RegionBudget`（初版 15 regions；v2.1 扩展为 18）、分块/放置/公式唯一来源
    `ExecutionPlan.cu`；`splitEventsAcrossGpus`/`makeRuntimeEventLayout`；Batch/ToyMC 计划
    独立；0-resident 与 `CTPWA_JIT=1` fail-fast；
  - `MemoryLedger`（exact `resident_a`；budget `actual<=planned`；未记录 budget 跳过）与
    `ExecutionPlanApply`；analysis 初始化顺序、写出/扫描 chunk、账本刷新与 `release` 清理；
    内部诊断 `_fit_plan()`/`_memory_ledger()`；
  - 删除 `FitAllocationAdapter`/`MemoryLayout` 及旧测试（`test_precheck_plan.cpp`/
    `test_memory_layout.cpp`/`test_m2_precheck_plan.py`）；
  - B3：`free_memory_known`、`query_device_memory`、无 `total_memory` 回退、
    `checkCapacity(FitExecutionPlan)`/`evaluate_plan_capacity`；
  - Backend `peer_copy`/`peer_reduce_sum`/`PeerElemType`；`MultiGpuStorage` 用
    `peer_copy` + 持久 reduce scratch + 本地 add（**不是**实时走 `peer_reduce_sum`；
    `peer_reduce_sum` 作为原语保留并由 `test_backend` 覆盖）；迁移模块查询点无裸
    `cudaMemGetInfo`/`cudaMemcpyPeer`；
  - `AmpCasDecay`/`AmpCalc`/`NLLPersistentWorkspace`/`FitWorkspace`/`HessianWorkspace`/
    `OutputWorkspace` 实际内存报告；fit runtime 逐卡报告；JIT 默认关闭、未入账。
- **验证（已确认，CPU/纯 host）**：CPU `_cpu.so` `git_revision=06402a7-dirty`,
  `build_time=2026-12-18T17:51:03Z`；CPU 最终全量 **813 passed / 0 failed / 63 skipped /
  0 errors** + 既有 1 xfailed（`p2c_cpu_full6.log`，全部测试改动定稿、host 空闲；
  `test_p2c_execution_plan.py` row 15 passed / 29 s；`full5` 新增静态测试前为 812/0/63/0；
  CPU slow 1 passed）；纯 host 11975 checks；state 611 checks；`test_fit_execution_plan` all
  passed；`test_fit_workspace_bytes` 90 checks；`test_backend` ALL PASSED；golden 34；
  `build_and_run.sh` rc=0；运行时 5 文件 135 passed；m2 写结果/显存/边界回归 21 passed 等
  （详见 2C notes §3.2–§3.3）。
- **验证（已确认，单卡 GPU 与 A/B）**：CUDA `_cuda.so` `06402a7-dirty /
  2026-12-18T18:13:47Z`（构建 RC=0）；单卡 GPU 12 批 **794 passed / 10 skipped /
  1 xfailed**（约 45.8 min；`test_p2c_execution_plan.py` **15 passed**）；GPU golden 4 配置
  CHECK OK；GPU fingerprint 7/7 一致（nll ≤2.274e-13、grad ≤6.366e-12、hess ≤6.403e-10，
  0 坏点）；GPU benchmark 重跑写回 `tests/baselines/benchmark_baseline_gpu_sm120.json`
  （captured `2026-12-18T19:16:18Z`；simple/with_trans/eff2/ident4 17.38/34.20/25.01/19.66 s；
  单卡小样本，非 G0/多卡）；**M1-M2 A/B（CPU）PASS**（parent `b901672` vs head
  `06402a7-dirty`：fingerprint 7/7、nll Δ0、grad ≤2.819e-11、hess ≤2.274e-13；静态 17 配置
  expected=57/unexpected=0；ROOT 4/4 逐位一致；`build/p2c_ab/out/summary.txt`）。详见 2C
  notes §3.4。
- **真实多卡/集群验证（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
  `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0；总 954）**、`multigpu_parity`/
  `multigpu_results` PASS（见顶部与 §5.6）。
- **PENDING（仅未跑项）**：G0 大样本/GPU benchmark/GPU A-B、原生 float `.so`、CUDA alloc
  ledger 构建、`test_memory_monitor`（~40 GB）、统一脚本新接入的集群端到端复验；另有 GPU
  覆盖边界（`test_cpu_*` CPU-only、GPU 脚本外个别文件未在 GPU 跑，CPU 已覆盖，不宣称 GPU
  全仓无遗漏）。
- **未纳入/保留（初版 `ae56cd1` 时点；v2.1 已把 `scan_*` 改为峰值入账并补 18 regions，见 §5.1）**：
  `scan_workspace`/`scan_runtime_cache` 无实际报告（初版未记录 budget）；
  `getIntensity`/`generateMC` batch 上下文不计 fit ledger；AmpCalc JIT 未入账（`CTPWA_JIT=1`
  fail-fast）；`intensity()` dF 性能债仍保留；**真实多卡已由 2×A100-40GB 验证（2026-12-20）；大样本
  G0/GPU benchmark/GPU A-B 仍未跑**。
- **签收边界**：G2A/G2B 状态不变（§4.4）；**G2C 实现与 CPU/纯 host/单卡 GPU/A-B/benchmark
  证据已齐备，但正式签收仍待维护者确认，本文件不代签**；G0 仍缺大样本基线与 GPU benchmark/
  GPU A-B（真实多卡已由 2×A100-40GB 验证，2026-12-20）；
  G0/G1 缺口与签收边界见 `ARCHITECTURE_REFACTOR_PLAN.md` 顶部；Phase 2 仍不应说成全部完成；
  Phase 3 尚未开始。

### 5.1 Phase 2C 复审加固（v2.1）交接索引（2026-12-19；历史归档；18 regions）

> 本节只做 M2 文档索引与状态更新，不改写 §1–§4 的 Phase 2A/2B 结论与历史验证记录；v2.1 的
> 完整实现/测试/证据见 [doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)
> §9 与 [doc/architecture-m2-phase2c-hardening.md](architecture-m2-phase2c-hardening.md)
> （v2.1 归档；当前 v2.2 见 §5.2）。

- **背景**：初版 Phase 2C（`ae56cd1`）归档后，session-69ecb397 复审结论为 G2A 可签收、G2B 剩
  helper 内部 RAII、G2C 暂不具备签收条件（3.1 计划外分配/第二套 chunk；3.2
  `scan_runtime_cache` 不可靠/未记录；3.3 JIT/env 可绕过；3.4 多卡 scratch 未入计划 +
  `SKIP_MEM_CHECK` 可绕过查询失败）；另建议 6 类专项测试。本轮已按该意见完成实现与验证。
- **代码/测试提交**：v2.1 复审加固源码/测试合入 commit **`6526b85`**（47 files /
  +5992 / -977）；文档由 lead 做 docs commit。
- **关闭项（摘要）**：G2B `DeviceMomentaList` 分配即登记 + 计划字节校验 +
  `test_write_result_helper_exception_frees_partial_momenta`；G2C 3.1 `WriteMemoryPlan`/
  `output_full`、Gram 去 free-memory 收窄 + `DevBuffer` RAII + `gram_workspace` 峰值、
  Hessian chunk 计划化与 `hessian_transient` 峰值（`computeUnifiedHessian` 裸 cudaMalloc
  保留但 chunk/峰值已入计划/报告；极端 P 由 `P²*8` 封口）；3.2 Runtime 唯一 scan context +
  6 个 `fitScan*` 报告 + `scan_workspace`/`scan_runtime_cache` 入账 + `BatchIntegrals` RAII；
  3.3 `ExecutionPolicy` 构造期一次冻结（含 `keep_slamp` env-only、trans/var_equal 规则）；
  3.4 多卡 reduce scratch 入计划 + `capacity_known`/`skip_allowed`/`capacity_skip_allowed`
  与 `Initialize` 仅放行已知容量不足；**18 regions**（新增 `hessian_transient`/`output_full`/
  `gram_workspace`；仅 `resident_a` exact；init 后 18 项全记录，未用路径 0）。
- **门禁（已确认）**：build5 与 build6 CPU 全量均为 **830 passed / 0 failed / 63 skipped /
  0 errors**（build5 `p2c_cpu_full_after_hardening.log`；build6 最终 `p2c_cpu_full_final.log`，
  `CPU_FULL_RC=0`；含 plan 16 + hardening 11 + m2_boundaries 19 + device_leak 9 +
  m2_write_interf 14 等）；build6 定向 **27 passed / 60.93 s**
  （`p2c_final_run3.log`）；C++ 纯 host `p2c_cpp_host_final.log` **rc=0**
  （`test_fit_execution_plan` all passed、`test_fit_workspace_bytes` 109 checks、
  `test_phsp_chunk` 26 checks、`test_model_host_only` 11975/0 含 34 golden、`test_backend`
  ALL PASSED）；CPU A/B **PASS**（`p2c_ab_final.log`；parent `b901672` vs head
  `b769b71-dirty`；7/7 fingerprint ok、0 坏点；static/ROOT 仅预期差异；`tests/baselines/
  ab_m1/` 当前仍为 M1 时点基线，若需同步由 lead 处理）。
- **GPU（已确认；未跑项见 PENDING）**：CUDA build6 **RC=0**（`p2c_cuda_build6.log`，`_cuda.so`
  `b769b71-dirty / 2026-12-19T03:04:53Z`，11:15）；**GPU 12 批合计 810 passed / 10 skipped /
  1 xfailed**（初版 794/10/1）。批次 1–8 见 `p2c_gpu_full_final.log`（48+1xfail、12+2skip、
  45+3skip、38、5、22、99+4skip、229）；`run_tests_gpu.sh` 单次 30min 上限在 Phase 2C 批开始
  后 SIGTERM，剩余 4 批单独重跑：Phase 2C **27 passed / 172.24 s**（`p2c_gpu_phase2c.log`）、
  M1 基线/状态 92+1skip、M2 运行期 135、M2 状态/写结果 58（`p2c_gpu_remaining_final.log`）。
  **GPU golden** 4 配置 CHECK OK（`p2c_gpu_golden_final.log`）；**GPU fingerprint** 7/7 一致
  0 坏点（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤2.037e-10；
  `p2c_gpu_fingerprint_cmp_final.log`、`p2c_gpu_fp_final.json`）；**GPU hybrid 实际峰值**
  4 配置 actual≤planned（`p2c_gpu_peak_evidence2.log`/`p2c_gpu_peak_evidence.log`，2C notes
  §9.4.5）。**PENDING（未跑/未重跑；历史 v2.1 时点）**：本轮 GPU benchmark 未重跑（旧 baseline
  保持旧 captured 值）、GPU A/B 未单独跑；**真实多卡/集群后续已由 2×A100-40GB 验证（2026-12-20，
  job 1216779/1231296；见顶部与 §5.6）**；大样本 G0、原生 float `.so`、CUDA alloc ledger、
  `test_memory_monitor` 仍未跑。
- **残余边界**：`computeUnifiedHessian`/`reorderVVBlockInterleavedToGrouped` 裸 cudaMalloc
  保留（chunk/峰值已入账）；`JITCustom` 静态自门控保留（JIT 未入账、构造前 `CTPWA_JIT=1`
  fail-fast）；CPU OMP `getFitFractions` 重复调用 ~1e-12 漂移（既有 atomicAdd，OMP=1 逐位
  一致；非计划/账本）；`gram`/`gram_double` 实际==计划但仍为 budget（唯一 exact
  `resident_a`）；计划上界保守；GPU alloc ledger 未启用。
- **签收边界**：**G2C 状态为“复审意见已实现并附证据，正式签收待维护者/剩余硬件门禁”**；
  不写成已签收；G0/G1/G2A/G2B 签收边界不变；G2A/G2B 既有结论不改写（本轮补齐 G2B helper
  残余）；Phase 2 整体仍不宣称全部完成。

### 5.2 Phase 2C turn-12 阻断修复（v2.2）交接索引（2026-12-19 晚）

> 本节只做 M2 文档索引与状态更新，不改写 §1–§4 的 Phase 2A/2B 结论与历史验证记录；v2.2 的
> 完整实现/测试/审计见 [doc/architecture-m2-phase2c-notes.md](architecture-m2-phase2c-notes.md)
> §10 与 [hardening 附录 §8–§13](architecture-m2-phase2c-hardening.md)。

- **背景**：最新复审（session-69ecb397 turn 12）确认 v2.1 已关闭 chunk/Policy/尾批/SKIP 等
  上轮问题，但指出 **2 项阻断**：① Fit runtime 无条件建 `batch_ctx`，其持久 metadata/aux
  与 batch API 事件缓存未进计划/报告/预检；② `AmpCasDecay::getAmps` 每次 `cudaMalloc/free`
  5 个瞬态缓冲未规划/报告。本轮 v2.2 已修复并附独立 AllocLedger 审计。
- **代码/测试提交**：v2.2 源码/测试当前在工作树（23 文件修改 + 新增
  `tests/test_p2c_allocation_audit.py`），提交 hash **`c807d73`**；文档由
  lead 做 docs commit；v2.1 代码 `6526b85`、文档 `b1d3f1a` 历史保留。
- **关闭项（摘要）**：
  - ① `batch_ctx`：`ensure_batch_ctx()` 懒建（fit 首次 batch API 才建；非 fit 立即建）；
    fit batch API 按 `batch_api_max_events`（=`max_g(batch_a_events_gpu)`；eff2=10000）分块
    （`intensity`/`evaluate`；20000/15000 等价；`lastPlan`/amp_ptrs=最后一块；非 fit 不变）；
    新增 `fitBatchApiCachePeakBytesPerGpu()`（device0：ampcalc peak+ΣSL peak+Σaux+max
    scratch+Impl A/ws/out 高水位）与第 19 region **`batch_api_cache`**（仅 device0 非零；
    8 项 breakdown + `batch_api_max_events`）；`AnalysisMethods` 记 ledger；`generateMC` 末尾
    refresh；`main.cu`/`fitPlanDict`/`_fit_plan()` 接入。
  - ② `getAmps`：改纯 kernel 发射（无 `cudaMalloc/cudaFree/cudaMemcpy`；旧 Resonance 重载
    删除）；新增/使用 `AmpCalc::computeBlockAmplitudes` + `ensureAmpOffsets`（持久
    `ResBlock::d_resonances/d_all_params/d_all_channels` + 持久 `d_ev_off_cache_/
    d_amp_off_cache_`；内容不变不重传；扩容才重分配）；Runtime `run_chains_blocks` 与 batch
    evaluate 统一走 `computeBlockAmplitudes`；offset cache 在 `ampcalc_cache_for_gpu` 中
    **始终计入**（`n_theta==0` 也计入；free_phsp 3→2 样本每个上下文 +8B）。
  - **19 regions**：v2.1 18 项 + `batch_api_cache`（位于 `scan_runtime_cache` 后、`gram` 前）；
    仅 `resident_a` exact；init 后 19 项全记录（`batch_api_cache` 懒建前 0；device>0 恒 0）；
    `_fit_plan()` 新增 `batchApiMaxEvents` 与每卡 8 项 `batchApi*` 字段。
- **独立 AllocLedger 审计（CPU 真实逐指针台账）**：`AllocLedger` 新增 `live_bytes`/
  `peak_live_bytes`（指针→字节 map；CPU `ctpwa::alloc/dealloc` 真实记账；CUDA 仅
  `CTPWA_ALLOC_LEDGER=1` 构建）；`tests/test_p2c_allocation_audit.py` **5 passed / 11.51 s**：
  init eff2 peak=16,999,980 ≤ plan.totalBytes=75,059,080（release live=0）；
  getHessian 3,440,128 ≤ 3,445,008（allocs 67/67，live=(6,96B)）；
  getFitFractions 15,840,216 ≤ 22,321,620（ba+sw+sc；allocs 63→55，上界 58；
  live=(11,5,280,160B)）；getIntensity(20000) 14,480,184 ≤ 20,882,100（ledger actual=
  18,697,096；allocs 36/34；live=(13,6,320,160B)；release live=0）；custom_p17+phsp_truth+
  TRUTH_BATCH=777 1,156,496 ≤ 18,137,192（allocs ~484→419，上界 450；live=(7,367,904B)）。
  口径=稳定 live 集+计划上界+alloc 有界（不要求调用期 live==0，既有
  `computeSLAmps`/`invalidateBatchCaches`/`precomputeJacobian` 会 free+realloc）；
  torch 张量不计；CUDA 默认不跟踪。
- **门禁（已确认）**：CPU build7 `_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`
  （`p2c_cpu_build7.log` RC=0）；定向 plan 16、hardening 17、audit 5、m2_boundaries 19、
  device_leak 9、m2_write_interf 14、cpu_numerics 15/15、runtime 5 文件 135、MC/amp 等
  32 passed/9 skipped、free_phsp/write/efficiency/matrix 等通过；`p2c_v22_run1.log`
  52 passed/60.31 s（组合筛选）；C++ 纯 host `p2c_v22_cpp_host.log` **rc=0**：
  `test_backend` ALL PASSED（含 `[11] AllocLedger`）、`test_fit_execution_plan` all passed
  （19 regions/batch_api/2-3 卡）、`test_fit_workspace_bytes` **142 checks**（含
  `[7] getAmps zero-transient/computeBlockAmplitudes`）、`test_phsp_chunk` 26、
  `test_model_host_only` 11975/0（34 golden）、`test_analysis_state` 611。
- **CPU 全量 v2.2（已确认）**：`build/p2c_v22_cpu_full.log` → **841 passed / 0 failed /
  63 skipped / 0 errors**（`CPU_FULL_RC=0`；较 v2.1 830 +11）。
- **GPU v2.2（已确认）**：CUDA build7 **RC=0**（24/24；`p2c_cuda_build7.log`；`_cuda.so`
  `b1d3f1a-dirty / 2026-12-19T05:20:06Z`）；**唯一 12 批等效 816 passed / 15 skipped /
  1 xfailed**（actual 844/19/1，重复 MC/amp 28+4 均过）；golden 4 配置 CHECK OK；fingerprint
  7/7 一致 0 坏点；hybrid 峰值 4 配置 actual≤planned（`p2c_v22_gpu_part1.log`–`part4.log`、
  `p2c_v22_gpu_evidence.log`、`p2c_v22_gpu_fp.json`）。
- **CPU A/B v2.2（已确认）**：`build/p2c_v22_ab.log` → **overall PASS（expected differences
  only）**，45.9 s（parent `b901672` vs head `b1d3f1a-dirty`）；fresh 捕获/指纹在
  `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 旧基线未改。
- **未跑/残余**：**真实多卡/集群已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；全量
  888/65/1/0、parity/results PASS；见顶部与 §5.6）**；`test_memory_monitor`（~40GB）、原生
  float `.so`、CUDA alloc ledger 构建、GPU benchmark 重跑、GPU A/B、`tests/baselines/ab_m1/`
  tracked 旧基线未同步、统一脚本新接入的集群端到端复验仍待。
- **残余边界**：真实多卡已由 2×A100-40GB 验证（2026-12-20；三上下文共存/19-region/`batch_api_cache`
  仅 device0 在真实 2 卡全量 pytest + parity/results 中覆盖；`test_memory_monitor`/alloc ledger
  仍待）；CUDA 默认 alloc ledger 不跟踪（CPU 真实审计）；
  `computeUnifiedHessian`/`reorderVVBlockInterleavedToGrouped` 裸 cudaMalloc 保留；
  `JITCustom` 静态自门控；CPU OMP `getFitFractions` ~1e-12 漂移；计划上界保守；
  `getAmps` 的 block metadata/offset cache 为持久分配且已入账。
- **签收边界**：**G2C 状态为“复审 2 阻断点已实现并附独立审计（待重审/签收）；正式签收待
  维护者/剩余硬件门禁”**；不写成已签收；G0/G1/G2A/G2B 签收边界不变；G2A/G2B 既有结论
  不改写；Phase 2
  整体仍不宣称全部完成。

### 5.3 Phase 3/4（G3/G4）交接索引（2026-12-19；公共 API 精简见 §5.5）

> 本节只做 M2 文档索引与状态更新，不改写 §1–§4 的 Phase 2A/2B 结论与历史验证记录；Phase 3/4
> 的完整实现/合同/测试/证据/残余见
> [doc/architecture-m2-phase3-4-notes.md](architecture-m2-phase3-4-notes.md)。Phase 3/4 不改
> 物理模型、NLL/Hessian、ROOT 输出命名与参数向量布局；Phase 2C 的 19 regions/账本/GPU 证据
> 以 2C notes 为准。

- **实现范围（P3.1–P3.6）**：
  - `PhaseSpaceSource`/`PhaseSpaceBatch`（`momenta`/`base_weights`/`final_state_order`/
    `frame`/`trials`；`validate()` 显式失败；第一版非线程安全）；
  - `GenbodPhaseSpaceSource`（flat / `weighted_proposal`；stateful `mt19937_64`；同一 seed 与
    legacy `PhaseSpaceGenerator.generate/generateWeighted` 逐位一致；flat 可行性显式报错）；
  - `TGenPhaseSpaceSource`（ROOT `TGenPhaseSpace`；`Generate()` 权重保留到 `base_weights`；
    `GetWtMax()`；≤18 末态；`gRandom` RAII 交换/恢复+调用方 seed 校验；`seed=0` 映射固定非零）；
  - `RejectionSampler` 扩展：`generate_next` 批次来源、统一 `w_eff = base_weight × intensity`
    （weighted 输出 `w_eff`；unweighted 接受概率 ∝ `w_eff/Imax`；Imax 抬高+精确重判保留）、
    `base_weights`/`trials` 追踪、接受 RNG 连续；legacy `generate_flat` 逐位保留；
  - 独立 `ToyMC`（PImpl/move-only，owning `AmpEvaluator` 独占 runtime；不构造 analysis、不读
    data/phsp/bkg、不建 Gram；`intensity`/`generate`/`write`；source order 校验；FREEPARAMS/
    VSPACE 参数化一致；RNG/seed 语义）；
  - `analysis.generateMC` 兼容包装走同一 `GenbodPhaseSpaceSource + RejectionSampler` 编排并与
    独立 ToyMC 同 plan/seed/batch/source 事件一致（CPU 逐事件；GPU 同事件率 >0.99）；旧
    stats 键/事件语义保留；`EventWriter` 抽取；`ToyMC.write`/模块级 `writeMC`/`analysis.writeMC`
    输出一致；`bind_toymc` 绑定。
- **实现范围（P4.1–P4.5）**：
  - `Objective`/`LikelihoodTerm`/`ModelObjectiveBackend`/`NLLTerm`/`QuadraticPenaltyTerm`/
    `GaussianConstraintTerm`/`ObjectiveEvaluation`；参数布局 `[model (2*nVector+nTheta) |
    nuisance]`；`paramNames` 完整（`Re/Im` 展开+θ+nuisance）；term 增删/替换；`value` 可微；
    `gradient`/`hessian` 解析/后端；无 term 显式报错；`include_nll`；
  - `AnalysisModelBackend`（直接 `getNLL`/autograd/`getHessian`；不重建 runtime/model；
    不缓存全局 Objective；`Analysis.h` 未改；`analysis_get_objective` 绑定为
    `analysis.getObjective`；`ctpwa.Objective(ana, ...)` 现为 `ctpwa._internal.Objective`，
    公共 API 精简见 §5.5）；
  - `example/fit.py`：`UnifiedPWAOptimizer(objective=None)`，默认 `getObjective()`/可注入/
    `_LegacyAnalysisObjective` 回退；目标 value/grad/Hessian 全经 `self.objective`（AST 静态
    守护）；`reparam`/`lbfgs`/`projected` 三路径；`amp_lambda` 等拟合层项保留；带 nuisance
    Objective 构造期报错（留 F1）；
  - 分层：`∂A/∂θ` 归 `AmplitudeRuntime` 内部 API；`AmpEvaluator` 公共窄接口不变；`Objective`
    不暴露/不引用振幅导数；`getNLL`/`getHessian`/参数名/ROOT 输出不变。
- **门禁（最终证据已归档）**：Phase 3 专项 **19 passed / 88.72 s**（`build/p34_phase3_test2.log`，
  15:09 编辑前构建归档）；Phase 4 专项 **23 passed / 8.62 s**（`build/p34_phase4_test2.log` =
  objective 12 + fit_driver 11；修复测试后 CPU 23/8.42 s、GPU 重跑 23/34.35 s）；最终 CPU
  构建 15:19（`p34_cpu_build5.log`，`_cpu.so` `build_time=2026-12-19T07:18:32Z`）、CUDA 构建
  15:17 **RC=0**（`p34_cuda_build1.log`）；**C++ host `build_and_run.sh` RC=0**
  （`build/p34_cpp_host.log`：`test_rejection_sampler` 扩展 6–9 组通过、`test_fit_execution_plan`
  all passed、`test_fit_workspace_bytes` 142 checks、`test_model_host_only` 11975/0、
  `test_phsp_chunk` 26 等）；**最终 CPU 全量（最终测试文件）`p34_cpu_full_final2.log` → 883
  passed / 0 failed / 63 skipped / 1 xfailed（709.90 s / 11:49；`CPU_FULL_RC=0`；较 Phase 2C
  v2.2 +42 passed，skip/xfail 不变）**；首次干净全量 `p34_cpu_full_final.log`（781.52 s，含
  修复前 Phase 4 测试）亦 883/0/63/1；**GPU 13 批等效 858 passed / 10 skipped / 1 xfailed**
  （实际执行累计 881/10/1；
  `p34_gpu_part1/2/3.log`、`p34_phase3_gpu.log`；GPU 兼容小批 37 passed/4 skipped 与 17
  passed）；**GPU golden 4 配置 CHECK OK**、**GPU fingerprint 7/7 一致 0 坏点**（nll
  ≤6.821e-13、grad ≤3.638e-12、hess ≤8.768e-10）、**CPU A/B PASS（42.4 s）**；**Phase 4
  兼容 49 passed/7 skipped、扩展 185 passed/1 skipped/1 xfailed**；**NLL 逐位相同、Hessian
  逐位相同、grad 最大差 6.4e-12**；**新批整批重跑 42 passed / 285.56 s（rc=0）**
  （`p34_gpu_p34_batch.log`；`test_p2c_allocation_audit.py` GPU 5 skipped）；最终测试文件全量
  `p34_cpu_full_final2.log` 883/0/63/1。**全部最终证据已归档**（Phase 3/4 notes §4）。
- **未跑/残余**：Python 自定义 `PhaseSpaceSource`/`LikelihoodTerm`/`ModelObjectiveBackend`
  子类不支持（无 trampoline）；TGen 全局 `gRandom` 单线程、≤18 末态；GENBOD flat 高末态不可行
  （显式报错）；**Phase 3 参考系仅 `mother_rest`（turn-17）**；nuisance/profile 拟合留 F1；
  `fit.py` 非目标接口仍用 analysis、**Objective 对 analysis 在 C++ 仍非 owning（Python 由
  `keep_alive` 持住 analysis，turn-17）**；`analysis.generateMC` 候选 seed 派生改为 source 连续推进（旧签名/stats
  键/事件语义/可复现保留，不保证与旧实现逐事件逐位相同）；**真实多卡/集群已由 2×A100-40GB
  验证（2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results PASS）**；大样本 G0/
  原生 float `.so`/CUDA alloc ledger/`test_memory_monitor`/GPU benchmark/GPU A-B/统一脚本集群
  端到端复验沿用 Phase 2C 残余。
- **签收边界**：**G3/G4 实现与最终证据（CPU 专项/C++ host RC=0/CUDA 构建 RC=0/最终 CPU 全量
  883/0/63/1（709.90 s，RC=0）/GPU 13 批 858/10/1 等效（新批整批重跑 42 passed/285.56 s）/
  golden/fingerprint/A-B/兼容扩展/逐位数值）已归档，正式签收待维护者**；
  不写成“G3/G4 已签收”或
  “Phase 3/4 全部完成”；G0/G1/G2A/G2B/G2C
  签收边界与既有结论不变。

### 5.4 Phase 3/4 复审修复（turn-17）交接索引（2026-12-19 晚；公共 API 精简见 §5.5）

> 本节只做 M2 文档索引与状态更新，不改写 §5.3 的初版 Phase 3/4 归档结论；turn-17 的完整
> 实现/测试/证据见 [doc/architecture-m2-phase3-4-notes.md](architecture-m2-phase3-4-notes.md) §10。
> 审查 session-69ecb397 turn 17（基线 HEAD `0dc4a4c`）提出 4 项修复：① `Objective.paramNames`
> 顺序（必修）→ task-43；② Python Objective `keep_alive` → task-43；③ `RuntimeContext` 构造
> 异常清理 guard（Phase 2C 建议）→ task-45；④ Phase 3 frame/order 校验加固 + TGen `setSeed`
> 自比较测试修正 → task-44。代码/测试提交 `458fa2c`（14 files +760/-81）、文档提交紧随代码
> `458fa2c`；最终门禁已归档（§5.4 与 Phase 3/4 notes §10.6）；G3/G4（及 G2C 补丁）正式签收
> 待维护者。

- **① `Objective.paramNames` 顺序（task-43，必修）**：真实布局 `[全部 Re | 全部 Im | θ]`；
  `AnalysisModelBackend::paramNames()` 改为 `Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[n..]`
  （修正初版逐耦合交错 bug）；`Objective.paramNames` 长度 == `nParams`；`analysis.getParamNames()`
  不变；新增 `test_objective_param_names_multi_coupling_order_and_coordinates`
  （with_trans nVector=4 / eff2 / constraints_free；顺序 + 独立 name→坐标映射 + 合成项全局下标
  1/nVector+1/2nVector 的 value/gradient/Hessian 回归）。
- **② Python Objective 生命周期（task-43，建议）**：`analysis.getObjective` 绑
  `keep_alive<0,1>`；`ctpwa._internal.Objective(ana,...)`（原 `ctpwa.Objective`）构造
  `keep_alive<1,2>`；Python 侧 Objective 持住 analysis（`test_objective_keep_alive_analysis_lifetime`：
  refcount/weakref；`del ana` 后 value/gradient 仍正确；全释后 analysis 可回收）；C++
  `AnalysisModelBackend` 仍非 owning。
- **③ `RuntimeContext` 构造异常保护（task-45，Phase 2C 建议）**：`src/runtime/Runtime.cu`
  `release_amp_calc_if_context_ok` + `RuntimeContextConstructionGuard`（异常 release、成功
  disarm；析构复用同一 helper）；仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`；
  `tests/test_runtime_boundaries.py` 白名单仅允许该钩子；`tests/test_p2c_allocation_audit.py`
  6 tests，新增 `test_runtime_context_construction_failure_releases_ampcalc`：失败构造台账
  **peak=507,880B、live=0、allocs=3/frees=3**（`build/rev_runtime_guard_test.log` 1 passed/
  1.26 s），正常 evaluator 后 live=0。Phase 2C 正式签收边界不变（2C notes 未在本轮写域内，
  以 Phase 3/4 notes §10.4 为准）。
- **④ Phase 3 元数据校验加固 + TGen 测试修正（task-44，建议）**：`PhaseSpaceSource.h` 共享
  `kMotherRestFrameName`/`formatFinalStateOrder`/`validatePhaseSpaceReferenceFrame`/
  `validatePhaseSpaceSourceMetadata`（仅 `mother_rest`；拒绝非 `mother_rest`/空 frame/order
  不匹配/nFinal/weightMax 非法）；`RejectionSamplerCtx.expected_final_state_order`/
  `expected_frame` 每批校验；ToyMC 构造与 generate 共用 helper、`frame()` 返回 `frame_name`；
  C++ `test_rejection_sampler.cpp` 第 10–11 组（helper 单测 + fake source 负例）；
  `test_phase3_toymc.py` 20 tests（修 TGen `setSeed` 自比较 `b4` vs `b`，实现未改；新增
  metadata wiring static）。
- **本地定向证据**：Phase 3 **20 passed/83.45 s**（`build/p34_t44_phase3_cpu.log`）；Phase 4
  **27 passed/10.58 s**（16+11；`tmp/phase4_task43_cpu_tests.log`）；audit 6 + boundaries 33 =
  **39 passed/16.60 s**（`build/rev_lead_cpu1.log`）；`p34_t44_boundaries_cpu.log`
  **62 passed/12.71 s**；`test_rejection_sampler` 扩展 all checks passed（`rev_cpp_host.log`）；
  总收集 **953**；CPU 17:20 重建 RC=0（`rev_cpu_build1.log`）、CUDA 17:25 重建 RC=0（`rev_cuda_build1.log`）；GPU 已确认
  Phase 3 **20 passed/253.66 s**（`rev_phase3_gpu.log`）、Phase 4 **27 passed/41.82 s**
  （`rev_phase4_gpu.log`）、GPU 兼容 **37 passed/4 skipped/67.35 s**、**2 passed/21.55 s**。
  **CPU 全量首轮并发 2 failed/887 passed/63 skipped/1 xfailed（717.33 s，RC=1）**：失败仅
  `test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]` 与
  `test_numerical.py::test_hessian_fd_report_mult_factor`（Hessian FD 容差）；空闲单跑两例
  **2 passed/3.66 s**（`rev_fd_flake_rerun.log`），该次全量**已弃用**。
- **最终门禁（已归档）**：C++ host **RC=0**（`rev_cpp_host.log`：`[cpu-backend] ALL PASSED`、
  `test_rejection_sampler` 含 10–11 组 all checks passed、fit_workspace 142、model_host 11975/0、
  execution plan all passed）；无并发干净 CPU 全量 `build/rev_cpu_full_final2.log`
  **889 passed / 0 failed / 63 skipped / 1 xfailed，685.16 s，`CPU_FULL_RC=0`**；GPU 13 批
  **863/10/1 等效**（12 旧批 816/10/1 + 新批 `rev_gpu_p34_batch.log` 47 passed/266.90 s；计入
  CPU-only audit 6 skipped 则 863/16/1）；golden `rev_gpu_evidence.log` **CHECK OK: 4 configs
  match**；fingerprint `rev_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤2.728e-12、
  hess ≤9.040e-10）；CPU A/B `rev_ab.log` **overall PASS（expected differences only，42.6 s）**；
  代码/测试提交 `458fa2c`，文档提交紧随其后。
- **残余与签收**：C++ `AnalysisModelBackend` 非 owning；参考系仅 `mother_rest`；
  `CTPWA_TEST_FAIL_RUNTIME_CTX` 仅测试钩子；Python 自定义 source/term 子类不支持；
  nuisance/profile 拟合留 F1；未跑项沿用 Phase 2C 边界。**G3/G4（及 G2C 补丁）正式签收待
  维护者**；不写成“已签收”。

### 5.5 公共 Python API 精简（2026-12-19 晚；2026-12-20 `devicemanager`→`dev` 更名）交接索引

> 用户要求 main/顶层接口简化：公共只保留 4 个小写类 + `backend()`/`build_info()`；其余
> 实现/测试/调试类型移入 `ctpwa._internal`（下划线、**非公共**，仅测试/高级/调试；保留旧
> 别名）；`toymc` 来源用 `source=` 字符串；`Objective` 不再顶层暴露。**更名历史（2026-12-20
> 凌晨；用户要求）**：`f16697d` 初始公共名为 `devicemanager`；`43da714`
> （`refactor(api): rename public devicemanager to dev`；8 files，+26/-24）进一步更名
> **`ctpwa.dev`**（旧顶层 `devicemanager` 移除；`_internal` 保留 `DeviceManager`/`devicemanager`
> 别名；C++ `DeviceManager` 不变）。**状态：实现已提交 `f16697d`**（43 files，+650/-406；标题
> 原文含 `devicemanager`）+ **`3df118b`**（A/B 脚本兼容旧 parent）+ **`43da714`**（更名），
> 文档提交紧随 `43da714`（上轮文档 `6ca7bc4`）；**f16697d 时代最终门禁（历史）已回填**：CPU
> `_cpu.so` 20:22、CUDA `_cuda.so` 20:25（27,709,232 B）；`api_cpu_full_final.log` 890/0/63/1
> （734.00 s，`API_CPU_FULL_RC=0`）；C++ host RC=0；GPU 13 批 864/10/1 等效（新批 48/307.40 s；
> +audit 6 skipped → 864/16/1）；golden 4 配置 CHECK OK、fingerprint 7/7 一致 0 坏点、CPU A/B
> PASS（48.0 s；首跑 `api_ab.log` 失败由 `3df118b` 修复）。**43da714 更名轮全部门禁已回填**：
> CPU 最终全量 `dev_cpu_full_final.log` 890/0/63/1（785.25 s，`DEV_CPU_FULL_RC=0`）、GPU 13 批
> 864/10/1（新批 48/303.37 s；+audit → 864/16/1）、golden/fingerprint/A-B 通过；C++ host 改名轮
> 未重跑（沿用 `api_cpp_host.log` RC=0）；G3/G4（及既有 Gate）正式签收待维护者。完整实现/合同/
> 迁移/残余见
> [Phase 3/4 notes §11](architecture-m2-phase3-4-notes.md)
> 与 `CHANGELOG.md` 顶部条目；`ARCHITECTURE_REFACTOR_PLAN.md` §3.6/§11 检查单。

- **公共面（`ctpwa.__all__` 精确 6 名）**：`ctpwa.decayinfo`（pybind 名 `decayinfo`）、
  `ctpwa.dev`（pybind 名 `dev`；2026-12-20 前短期为 `devicemanager`）、`ctpwa.analysis`、
  `ctpwa.toymc`、`ctpwa.backend()`、`ctpwa.build_info()`；`ctpwa.__all__ ==
  ["decayinfo","dev","analysis","toymc","backend","build_info"]`；`ctpwa.diagnostics` 仍为
  独立公开子模块。旧 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`RuntimeBuilder`/
  `Objective`/`PhaseSpaceGenerator` 等不再顶层暴露。
- **`ctpwa._internal`（非公共）**：转发后端全部非下划线符号 + 别名
  `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`（与公共小写类同一类型；
  `DeviceManager is dev`、`devicemanager is dev`）+ `BACKEND`/`FALLBACK_REASON`；
  含 `RuntimeBuilder`/`RuntimeSpec`/`AmpEvaluator`/`AmplitudeRuntime`/`AmplitudeDerivativeBlock`/
  `ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/`ThetaBindings`/`ThetaSlot`/`Profile`/
  `PhaseSpaceGenerator`/`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/
  `PhaseSpaceBatch`/`Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/
  `GaussianConstraintTerm`/`ObjectiveEvaluation`/`writeMC`/`ChainView` 等；不承诺兼容。
  `AmpProgram`/`AmpCalc`/`DevBuffer`/`MultiGpuStorage`/`FitSnapshot`/`ExecutionBackend` 仍不绑定。
- **`toymc` 来源字符串**：`toymc(decay_or_config, plan=None, source="genbod", seed=0,
  spec=None)`；`source` = `"genbod"`（默认）/`"genbod-weighted"`/`"tgen"`（大小写不敏感；
  兼容别名 `genbod-flat`/`flat`/`weighted`/`tgenphasespace`/`tgen-phase-space`；未知值显式
  `ValueError`）；`toymc(info, source="tgen")` 内部构造 TGen source；`_internal` 对象重载保留；
  `sourceName` = `genbod`/`genbod-weighted`/`tgenphasespace`；`mother_rest`/权重/RNG 语义不变。
- **Objective 公共用法**：`ana.getObjective(...)`；合成项 `addGaussianConstraint(indices, mean,
  sigma, name="")` 与**新增** `addQuadraticPenalty(indices, center, weight=1.0, name="")`；
  `Objective`/term 类仅在 `ctpwa._internal`；`getObjective` 的 keep_alive<0,1> 不变
  （`_internal.Objective` 构造 keep_alive<1,2> 保留）；C++ `AnalysisModelBackend` 仍非 owning。
- **迁移表（破坏性变更）**：`DecayInfo`→`decayinfo`；`DeviceManager`→`dev`（`devicemanager` 为
  f16697d–6ca7bc4 期间公共名，现已更名 `dev`；`_internal` 保留 `DeviceManager`/`devicemanager`
  别名）；
  `ToyMC`→`toymc`；`ToyMC(source=TGenPhaseSpaceSource(...))`→`toymc(info, source="tgen")`；
  `ToyMC(source=GenbodPhaseSpaceSource(..., weighted_proposal=True))`→`toymc(info,
  source="genbod-weighted")`；`Objective(ana)`→`ana.getObjective()`；
  `QuadraticPenaltyTerm`/`GaussianConstraintTerm`→`addQuadraticPenalty`/`addGaussianConstraint`
  （类在 `_internal`）；`PhaseSpaceGenerator`/`RuntimeBuilder`/`AmpEvaluator`/`writeMC`/`BACKEND`/
  `FALLBACK_REASON` 等→`ctpwa._internal.*`（`BACKEND`/`FALLBACK_REASON` 的公共替代是
  `backend()`/`build_info()`）。完整表见 Phase 3/4 notes §11.5 与 CHANGELOG。
- **已迁移**：`ctpwa/__init__.py`（公共门面 + `_internal`）、`src/app/main.cu`/`ToyMCBindings.cu`
  （小写类名/`source` 字符串）、`src/io/ToyMC.cu`（source_kind 构造）、`ObjectiveBindings.cu`
  （`addQuadraticPenalty`）、`example/fit.py`（`ctpwa.dev()`；f16697d 时为 `devicemanager()`）、
  `example/gen_phsp_mc.py`（`_internal.PhaseSpaceGenerator`）、`scripts/run_tests_gpu.sh`
  （`_internal.FALLBACK_REASON`）、`tests/cpu_backend/dump_results.py`（`_internal.BACKEND`）、
  `README.md`/`example/README.md` 及 tests（公共面测试：`test_cpu_api` 10、`test_phase3_toymc`
  20、`test_phase4_objective` 17、`fit_driver` 11、`test_architecture_boundaries` 10、
  `test_runtime_boundaries` 33、`test_m2_boundaries` 19；总收集 954 = 上轮 953 + 1）。
  更名轮 `43da714` 另迁 `example/fit.py`、`tests/baselines/benchmark_baseline.py`、
  `tests/test_structure.py`、`tests/test_precision.py`、`tests/test_runtime_boundaries.py`、
  `tests/test_cpu_api.py` 到 `ctpwa.dev()`。
- **CPU 已回填（f16697d 时代）**：`api_cpu_build3.log` RC=0（`_cpu.so` 20:22；`git_revision=f16697d-dirty`、
  `build_time=2026-12-19T12:22:06Z`）；**最终 `api_cpu_full_final.log` → 890 passed / 0 failed /
  63 skipped / 1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**；`api_cpu_full2.log`
  （build2，787.32 s）同结果旁证；定向 `api_test3.log` **79 passed/1 skipped/104.52 s**
  （cpu_api 10 = 9 passed + 1 skipped、runtime_boundaries 33、phase3 20、phase4 objective 17）；
  `test_phase4_fit_driver` 11 含在全量内。
- **CUDA/C++ host/GPU/golden/A-B（f16697d 时代已回填）**：CUDA `_cuda.so` 20:25（`api_cuda_build1.log`
  RC=0；**27,709,232 B**；`build_time=2026-12-19T12:22:57Z`、`git_revision=f16697d-dirty`）；
  C++ host `api_cpp_host.log` **RC=0**；GPU 13 批 **864 passed / 10 skipped / 1 xfailed**
  （新批 `api_gpu_p34_batch.log` **48 passed/307.40 s**；+audit 6 skipped → 864/16/1；
  `api_gpu_part1/2/3.log`）；golden `api_gpu_evidence.log` **CHECK OK: 4 configs match**；
  fingerprint `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、
  hess ≤2.692e-10）；CPU A/B `api_ab2.log` **overall PASS（48.0 s；首跑 `api_ab.log` 失败由
  `3df118b` 修复）**；docs commit 紧随 `f16697d` + `3df118b`（`6ca7bc4`）。
  **turn-17 基线（889/0/63/1、863/10/1 等效等）不是本轮最终数字**。
- **更名轮证据（全部已回填）**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；**6,841,928 B**；
  `git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37
  （`dev_cuda_build1.log` RC=0；**27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；CPU 定向
  `dev_test1.log` **103 passed / 9 skipped in 110.86 s**（test_cpu_api 9 pass+1 skip、
  runtime_boundaries、phase3、phase4_objective、structure、precision）；`devicemanager` 旧顶层名
  已移除、`_internal.DeviceManager`/`_internal.devicemanager` 别名保留在 `test_cpu_api` 断言中；
  **CPU 最终全量 `dev_cpu_full_final.log` → 890 passed / 0 failed / 63 skipped / 1 xfailed in
  785.25 s（13:05），`DEV_CPU_FULL_RC=0`**；GPU 13 批唯一 864/10/1（新批 `dev_gpu_p34_batch.log`
  **48 passed/303.37 s**；+audit 6 skipped → 864/16/1；part1/2/3 明细见 Phase 3/4 notes §11.8）；
  golden `dev_gpu_evidence.log` **CHECK OK: 4 configs match**；fingerprint `dev_gpu_fp.json` vs
  `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤4.547e-12、hess ≤3.347e-10）；
  CPU A/B `dev_ab.log` **overall PASS（48.5 s）**；tracked `tests/baselines/ab_m1/` 已恢复旧基线；
  **C++ host 改名轮未重跑**（沿用 `api_cpp_host.log` RC=0）；文档提交紧随 `43da714`。
- **残余/签收**：`_internal` 非公共/不承诺兼容；旧顶层名移除为破坏性变更；`AmpEvaluator`/
  `AmpEvaluator.intensity` 的 docstring 已改为“内部稳定窄接口”（`Runtime.h`/`ExecutionPlan.h`/
  `ExecutionPlanApply.h`/`main.cu` 与 `test_runtime_boundaries` 同步；`include/app/Analysis.h`
  诊断注释改为“不进入公共 API”）；版本号不 bump（仍 `0.3.30`；发布时按既有流程）；C++ 类名
  （含 `DeviceManager`）/接口/CLI/ROOT 输出/数值语义不变；历史文档顶部已加“公共 API 已精简
  （含设备管理器更名 `dev`）”注；**43da714 更名轮全部门禁已回填**（CPU 最终全量
  890/0/63/1/785.25 s、GPU 13 批 864/10/1、golden/fingerprint/A-B 通过；C++ host 未重跑、沿用
  `api_cpp_host.log` RC=0）；
  **G3/G4（及既有 Gate）正式签收待维护者**，不写成“已签收”。

### 5.6 真实多卡/集群验证（2026-12-20；2×A100-40GB；job 1216779/1231296）交接索引

> 2026-12-20 在 Slurm `gpupwa` 分区用 **2×A100-40GB** 完成真实多卡/集群验证（`--gres=gpu:a100:2`、
> `--qos=pwadedicate`；CUDA sm_80；`backend=cuda`、`device_count=2`/`numDevices=2`；V100 `gpu`
> 分区 100+ pending，故改用空闲 A100）。代码/测试提交 **`e67e767`**（`test(multigpu): batch API
> cap 断言按 nGpus 派生（2 卡 eff2=5000）`）与 **`c2a761a`**（`chore(multigpu): wire parity scripts
> into GPU gate; fix SLURM resources`）；文档提交紧随 `c2a761a`。

- **作业 1216779**（`m1_mgpu_1216779.out`、`job_m1_mgpu.sh`）首轮：构建 + `scripts/cluster/
  multigpu_parity.py` + `scripts/cluster/multigpu_results.py` + 全量 pytest；修复前全量
  **887 passed / 65 skipped / 1 xfailed / 1 failed**，19 文件多卡相关子集 **258 passed / 1 failed**。
- **唯一失败与修复**：`tests/test_p2c_hardening.py::test_batch_api_chunking_equivalence_and_generate_mc`
  把 `batchApiMaxEvents` 硬编码 10000；实际 `cap=max_g(batch_a_events_gpu)`，2 卡 eff2 按卡切分
  = **5000**。**`e67e767`** 改为从 `batchScanEvents`/`nGpus`/每卡 streaming chunk 复算并与计划
  对齐（与 `ExecutionPlan.cu` 同公式），分块/尾块（`cap+cap//2`）动态切；单卡仍断言 10000。
  lead review 通过；本地单卡回归：CPU `test_p2c_hardening.py + test_p2c_execution_plan.py`
  33 passed/45.07 s（`build/mgpu_fix_cpu_targeted.log`）；单卡 GPU（RTX 5060，sm_120，HEAD
  `e67e767`+`c2a761a`）33 passed/138.25 s，且 multigpu_parity/results 单卡均 skip rc=0
  （`build/mgpu_fix_gpu_targeted.log`）。
- **作业 1231296**（`m1_verify_1231296.out`、`job_m1_verify2.sh`）修复后：定向 `test_p2c_hardening.py
  + test_p2c_execution_plan.py` 33 passed（6:02）；全量 pytest **888 passed / 65 skipped /
  1 xfailed / 0 failed，1:37:27，B_RC=0**（总 954）。
- **`multigpu_parity.py` PASS**：static_nodes NLL rel=0/grad 1.67e-8；with_trans NLL 1.04e-15/
  grad 1.18e-7；ident4 NLL rel=0/grad 3.18e-8；worst rel 1.175e-7（阈值 nll 1e-8、grad 2e-7）。
- **`multigpu_results.py` PASS**：eff2_weighted 1.07e-11、free_phsp_weighted 2.61e-13、
  small_truth 0、auto_hessian 3.03e-15。
- **双卡下原本 skip 的 3 个用例实际执行并通过**：`test_truth_batch_smaller_than_gpu_count`、
  `test_recalc_amp_restores_primary_device`、`test_sequential_analyses_restore_primary_device`。
- **`c2a761a` 脚本门禁**：`scripts/run_tests_gpu.sh` 在 13 批后自动调用 parity/results（单卡
  自动 skip rc=0；≥2 卡实际断言；单卡门禁不变）；`scripts/cluster/job_validate_all.sh` 资源改
  `--cpus-per-task=16 --mem=50000` + `MAX_JOBS=8` 并补 A100 override 说明（旧
  `--mem-per-cpu=50000 --ntasks=1` 在 `MaxMemPerCPU=40960` 下实际仅 2 CPU，CUDA 构建 9 min 才
  8/62；新资源约 11 min 编完）；`scripts/cluster/README.md` 同步（文档侧未改 scripts/）。
- **残余（仍待）**：G0 大样本性能基线 / GPU benchmark / GPU A-B（本次仅全量 pytest +
  parity/results，未做 G0 大样本 benchmark/GPU A-B）；原生 float `.so`；CUDA alloc ledger 构建；
  `test_memory_monitor`（40GB）；统一 `job_validate_all.sh` 新资源参数与 `run_tests_gpu.sh`
  新接入的集群端到端复验；**G3/G4（及既有 Gate）正式签收待维护者**，本文件不代签。
