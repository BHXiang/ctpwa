# Changelog

> 说明：历史条目中引用的内部开发文档（`ARCHITECTURE_REFACTOR_PLAN.md`、`doc/architecture-*.md`）
> 仅保留在开发分支，不随 main 发布；`doc/`、`MODULARIZATION.md` 与 `RELEASE_*.md` 已从 main
> 移除（保留在开发分支/历史发布 tag）。本文件保留原始提交记录文本。

## [Unreleased]

## [v0.3.31rc5] - 2026-12-30

> 预览版（Release Candidate）：在 rc4 基础上修复自由 GS 共振参数触发的
> `updateResonanceParamsKernel` 越界（CPU 段错误 / GPU 异步 illegal memory access），
> 修复"既是自有槽 owner、又是 conjugate 广播成员"的 block 的本地 θ 导数布局
> （own ∪ var_equal ghost ∪ 广播 owner 槽），同步梯度 / θ 交叉矩阵 / Hessian /
> 参数误差与内存计划，清理 Interp 值路径栈越界，并新增 mixed-broadcast 回归。

### Fixed（崩溃 / 内存安全）

- **`updateResonanceParamsKernel` 越界读/写（GS 自由参数崩溃根因）**：
  - `conjugate_broadcast_` 广播会把既有本地槽、又是广播成员的 block 的
    `free_global_idx`/`nFree` 整体换成 owner 的槽表，而 `updateResonanceParamsKernel`
    的 map（`d_res_idx_`/`d_param_idx_`/`d_global_offset_`）是按本块 `slots_` 上传的，
    长度更短 → kernel 越界读 map，得到垃圾 `r/p/global` 后越界写 `d_all_params`
    （CPU 段错误 / GPU `CUDA error: an illegal memory access was encountered`，
    错误会黏在 context 上导致后续所有 `cudaMalloc` 连续报错）。
  - 修复：启动 kernel 的 `n_local` 改为已上传 map 的实际条目数
    （`d_res_idx_bytes_[gpu] / sizeof(int)`），不再用并集布局的 `free_global_idx`
    长度（会越界读 map）；kernel 增加 `r >= 0` 下界检查。
  - 复现：`iter-260/268/269/270` 是 `rho770: {model: GS, free: [0,1]}` 触发，
    同配置改 `BWR` 或 GS 固定参数即不崩；tiny TTree 样本（2000 data / 20000 phsp，CPU）
    即可复现，修复后 `nll` 与修复前同值。
- **Interp 值路径栈溢出**：`d2Fr_tmp[1]`/`d2Fi_tmp[1]` 却执行
  `for (int jj = 0; jj < 256; ++jj) d2Fr_tmp[jj] = d2Fi_tmp[jj] = 0.0;`
  （`src/amplitude/AmpGen.cu` 与 `include/amplitude/AmpKernel.cuh` 各两处：R==1
  与 R>1 值路径）→ 越界写栈。Interp 值路径无二阶导，d2 指针只传给
  `want_2nd=false`/`compute_2nd=false` 的调用，删除四处清零循环。

### Fixed（θ 导数归属）

- **"既是自己的槽 owner、又是 conjugate 广播成员"的 block 取布局并集**：
  `conjugate_broadcast_` 旧逻辑把成员 block 的 `nFree`/`free_global_idx`/
  `free_param_idx` 整体换成 owner 的槽表，且只回填被广播共振的
  `res_dF_offset_`/`res_dF_count_`。若该 block 同时拥有别的自由共振态（例如
  `Y_0p_B` / `X_1p_A` 与广播的 `rho770` 同块），自己的槽会从导数布局中消失：
  NLL 值本身不变，但 θ 梯度 / θ 交叉矩阵 / Hessian / 参数误差把广播成员的导数
  写进 owner 的槽位、自己的槽拿不到导数。
  - 新增 `config/ThetaLayout.h`（`buildBlockThetaLayouts`）：按
    "本块自己的槽 ∪ var_equal ghost ∪ 广播 owner 槽"、按共振态分组派生每块
    `nFree`/`free_global_idx`/`free_param_idx`/`res_dF_offset_`/`res_dF_count_`。
    `AmpCalc` 在 `addBlock`/`applyVarEqual` 末尾重建；`ExecutionPlan` 的块预算与
    `AmplitudeRuntime::derivative_blocks()` 复用同一函数（单一来源）。
  - `computeResonanceGradient`、`accumulateThetaDerivativeMatricesOnGpu` 不再按
    owner 单独补扫 / 跳过成员块；`computeUnifiedHessian` 的
    `is_conjugate ? owner_* : blk.*` 分支全部改为消费 `blk` 的并集布局
    （Npr、`res_dF_*`、`global_idx`、`d_param_map`），`d_pI`/`first_free_block`
    改为对所有 Npr>0 的块统一按窗口首块累加一次。
  - `getFreeBlockInfo` 诊断口径保持只列出拥有本块槽/ghost 的 block（纯广播成员
    的 `nFree>0` 但 `slot_names` 为空，不计入），不改变既有 perf/baseline。
  - 回归：`tests/scenarios/test_mixed_broadcast.py`（derivative_blocks 并集布局、
    θ 梯度 vs FD、Hessian vs FD）。NLL 值不变；CPU 后端已验证。

## [v0.3.31rc4] - 2026-12-29

> 预览版（Release Candidate）：在 rc3 基础上并入模型-运行期重构后的矩阵误差解析化、
> 融合 Gram 与单路径 SL 振幅优化，修复高自旋 BWR 的 aux 显存预算，并将已知容量不足
> 的预检改为提醒继续；同时从 main 移除 `doc/`、`MODULARIZATION.md` 与
> `RELEASE_*.md` 等开发/历史发布文档（保留在开发分支与历史 tag）。

### Changed（性能）

- **矩阵误差传播改为解析公式 + θ 交叉 Gram（完整联合协方差）**：
  - 耦合方向 Jacobian 不再对每个方向做 `p±ε` 中心差分；由 `Parameters` 的耦合矩阵
    在 host 构造解析 `∂v/∂p_g`，用 Gram 二次型导数
    `dI = c·Re(dv^H B v + v^H B dv)`、`dW = gramTotal(dI)` 计算，rec 用常驻 `B̄`、
    gen 用同趟 `B`（0 趟额外扫描）；原生 float `.so`/无回调时保留旧差分回退。
  - 新增 θ 交叉导数（`AmpCalc::accumulateThetaDerivativeMatricesOnGpu`）：在
    `BatchIntegrals` 同一趟扫描及 resident 已有 `d_dF` 表上投影出
    `dI_θ[p,q] = 2c·Re(conj(dψ_p)ψ_q)`；不再用易受舍入噪声影响的 θ 中心差分，
    也不再额外扫 `phsp_truth`/`phsp`。batch 路径仍按批读取并逐批释放临时缓冲。
  - 误差传播改用全部自由方向（耦合自由方向 + θ）的联合 Hessian 协方差
    `Cov = [inv(H_joint)]` 及对应完整 `J`；θ 列缺失时退化为旧的耦合边际协方差口径。
    回归：`eff2` / `eff4` / `with_trans_eff` / 5 体 `bench5` 与独立中心差分一致
    （~1e-10 到 1e-5 相对，取决于 FD 截断），现有误差矩阵测试已更新为全列参考。
- **矩阵误差 Gram 融合核（CUDA，`include/fit/FastGram.cuh`）**：把
  `tmp/math_innovation/agents/gram_bench` 的确定性 `fused_opt_det`（rowtile /
  lanesplit + per-block partial + 固定顺序 reduce）接入 `BatchIntegrals` 的
  Gram 模式；nA ≤ 31 时直接读 float2/double2 批振幅并融合 √w 缩放，跳过
  float2→double 临时上转表（many12/bench5 省 110–522 MB 级临时显存）并把
  partial 复用 `ws_matrix` 尾部。CPU/native float/形状超出/负权重/空间不足自动
  回退 cuBLAS；`CTPWA_FAST_GRAM=0` 可强制回退做 A/B。实测 `bench5` 200k
  误差块额外 0.650 s → 0.553 s（总 wall 16.19→16.08 s），融合 Gram 与 cuBLAS
  A/B 误差矩阵差 ~1e-15，多 batch 也一致。
- **SL 振幅核单路径化（FastSLAmp 成为 CUDA/CPU 唯一实现）**：删除旧
  `computeSLAmpKernel` / `pwa_amp` / `cmf_element` 实现与 `CTPWA_FAST_SLAMP`
  开关；`include/amplitude/FastSLAmp.cuh` 用 `CTPWA_KERNEL`/`CTPWA_TID`/
  `CTPWA_LAUNCH*` 跨后端编译，CPU 与 CUDA 走同一套算法，保持 batch 流式、
  每批 scratch 批末释放、表仅在当前调用内存活。公式层 `SLFormulas.cuh` 共享
  CG / 球谐归一化 / Wigner-D 项枚举（`DFunc` 与 FastSLAmp 表共用），超大 L
  走逐元素 Y_lm 慢路径、dim>8 走共享 `MassiveTrans` fallback；不再保留第二套
  SL 计算路径。内存账本把 `sl_scratch_peak` 更新为 FastSLAmp scratch +
  per-call 表，预算公式由 `SLAmpBudget.h` 在 `ExecutionPlan` 与
  `computeSLAmpsImpl` 之间共享（C++ FitExecutionPlan 测试同步更新）。
  实测 many12 200k 单次 SL 核 57.3 ms → 5.89 ms（9.74×），单事件 scratch
  71→55 complex（227→176 MB），重复运行逐位确定；与改造前 CUDA 基线在
  9 个配置（double）上 NLL/梯度/Hessian 差 ~1e-16–1e-14；CPU 全量并行套件
  1144 passed / 0 failed。
- **`writeResult` 的矩阵误差不再重复扫描 `phsp_truth`**：需要写
  `interference_rec_err` / `interference_gen_err` 时，产生侧中心积分由
  `computeMatrixErrors` 的同一趟扫描带出（`MatrixErrorTruthCenter`），
  `MatrixIntegrator` 不再单独扫一遍（5 体 19 SL / 200k 事例实测 33.7 s → 15.5 s）。
- **`computeMatrixErrors` 的产生侧改用一趟 Gram**：`phsp_truth` 一趟只累加
  `B = Σw A A^H`（复用批扫描的 `ws_matrix`），中心与耦合/θ 导数改在 host 或
  同趟扫描中收缩，替代原来的 1 + 2·n_free 趟 BF 收缩（12 分波 / 200k 事例
  4.21 s → 1.43 s；`eff2` 2.96 s → 1.47 s）。原生 float .so 或 B 放不进
  `ws_matrix` 时自动退回旧的 BF 路径。
- **去掉 Jacobian 内层的 O(n_free·n_partials⁴) 重复求和**（每个 (i,j) 重新累加
  ± 方向的相干总额），并删除 `MatrixErrors` 里未调用的 `runMatrices` 死代码。

### Fixed（内存账本）

- **高自旋 BWR 的 aux 预算与实际构造同源**：`ExecutionPlan` 不再用固定
  `120000` doubles 估算 BWR AST aux，改为按 `L`/`Lmin`/`d`/`has_bf`/q0 质量依赖
  调用 `buildModelAST` 精确计算 aux+aux2 并缓存。修复 J≥4（如 K4(2045)，
  Lmin=4）时 `runtime_cache` 计划低估、`MemoryLedger::verify` 抛
  `runtime_cache ... exceeds planned budget`：该配置 planned 由 6,728,784
  修正为 7,605,264（与实际一致）。

### Changed（内存预检）

- **已知容量不足改为提醒继续**：`Initialize` 的显存预检仅在容量未知/查询失败/
  设备不可用或缺失时抛错；`capacity_known && skip_allowed` 的已知容量不足打印
  WARNING（预检峰值/可用显存/事件数/region 明细）后继续，真正不足由后续实际分配
  显式报错。`CTPWA_SKIP_MEM_CHECK` 仅作旧脚本兼容保留，不再必要。

### Changed（文档）

- **main 不再携带开发/历史发布文档**：删除 `doc/`、`MODULARIZATION.md` 与
  `RELEASE_*.md`（保留在开发分支与历史发布 tag）；README、`tests/README.md` 中指向
  这些文档的链接改为指向 `CHANGELOG.md`/`tests/README.md`，`.gitignore` 忽略上述路径。

## [v0.3.31rc3] - 2026-12-25

> 预览版（Release Candidate）：将 `refactor/rootio-v2` 合并入 main。主扩展与 rootio
> helper 不再编译/链接 ROOT；ROOT 文件 I/O 由随包 rootio 源码按目标 ROOT（6.40 / 6.42）
> 现场编译，默认在干净 helper 子进程中运行。并入空 JP 块跳过、多卡 Hessian 预检与
> peer 同步、rootio TLorentzVector/写盘修复，并重做 wheel 构建 CI。

### Added

- **rootio v2 合入主程序（2026-12-24/25）**：
  - **主扩展零 ROOT**：`setup.py` 不再查找/链接 ROOT；`_cpu.so`/`_cuda.so` 无 ROOT
    include/DT_NEEDED/未定义符号。`RootResultWriter` 等经 rootio facade 完成 I/O；
    `MassHistConfig`/`AngleHistConfig`/`DalitzHistConfig` 与对应 `Calculate*Hist` 删除。
  - **随包 rootio 源码 + 运行期编译**：`ctpwa/rootio_src/` 提供句柄式 C ABI
    （reader/result/tgen、`rootio_write_mc_events`、版本/自检/诊断），输出 schema 保持
    v1.0 兼容；`ctpwa/rootio_runtime.py` 负责目标 ROOT 发现、缓存 key、flock 原子发布、
    暖缓存干净环境自检与产物准入（ABI/SONAME/RPATH/GLIBC/GLIBCXX）。
  - **默认 helper 后端**：最小 C++ `ctpwa-rootio-helper` 随 wheel 分发（不链接
    ROOT/Python/torch，只 `dlopen` 目标 rootio）；`ctpwa_rootio_runtime.py` 提供独立
    `ctpwa-rootio-runtime` console 入口（不 import ctpwa）。
  - **in-process 仅显式 opt-in**：`CTPWA_ROOTIO_MODE=inprocess` 先跑真实环境探针；
    失败明确报错并建议默认 helper，异 prefix PyROOT / OpenSSL 冲突不会自动降级。
  - **模块迁移**：`DataReader`/`BatchIntegrals`/`EventWriter`/`TGenPhaseSpaceSource`/
    `RootResultWriter`/`AnalysisWrite`/`ResultBuilder`/`Figure` 全经 rootio；直方图保留
    GPU 分 bin、逐卡 float 量化与 2D y-fast 布局映射；`writeResult`/`writeInterfResult`
    新增可选 `schema_profile="1.0"`（未知版本拒绝）。
  - **错误与行为修复**：`DataReader` `fileinfo` 分支覆盖 off-by-one（`>= 3 + N`）；
    `RootIOError` 携带 `ROOTIO_E*` 错误码，`DataReader`/`BatchIntegrals` 按码分流
    （删除错误文本嗅探）；`readWeightValuesFromFile` 的 expected 语义与参数角色注释按
    实现修正。
- **CI / 发布流水线**：零 ROOT 构建 + wheel 内容/ELF 审计（`scripts/ci/wheel_audit.py`）+
  无 ROOT 安装冒烟 + ROOT 6.40.02/6.42.02 独立环境 helper 全链路冒烟
  （`scripts/ci/wheel_smoke.py`）；`publish` 依赖 build 与全部 smoke，且只在 tag 触发。
  wheel 审计按完整 `Tag: cp312-cp312-manylinux_2_34_x86_64` 解析 platform 后缀，并校验
  文件名标签（修复把带 ABI 前缀的 wheel tag 误报为缺失）。冒烟步骤不再从仓库根执行
  `python -c "import ctpwa"`（`-c` 会把 cwd 放进 `sys.path`，命中未构建 `_cpu/_cuda.so`
  的源码树）；改由 `wheel_smoke.py` 以脚本路径导入并断言模块来自已安装 wheel，冒烟
  失败时输出 `::error::` 尾部摘要；wheel artifact 提前上传，便于冒烟失败时复现。
  另修两处 AlmaLinux 9 环境问题：目标 ROOT 环境改名 `rootenv`（conda 把 `root` 作为
  保留环境名）；build 环境改用 pip 版 `ninja` 并断言 conda env 无 `libstdc++.so*`，
  避免 `ninja` 的 conda-forge `libstdcxx-16` 被链接进 wheel（rootio v2 的
  `std::condition_variable::wait` 会因此要求 `GLIBCXX_3.4.30`，而 Alma9 系统 libstdc++
  只到 3.4.29）。`wheel_audit.py` 增加 `GLIBCXX ≤ 3.4.29` / `GLIBC ≤ 2.34` 基线检查。

### Fixed

- **多卡 Hessian 显存预检与 peer 同步（2026-12-25）**：
  - 显存预检改用 `GpuMemoryPlan::precheck_peak_bytes()`（常驻区 + Hessian 阶段第二份
    runtime cache + 各阶段瞬态峰值 max），不再把互斥的 19 region 预算直接求和；
    `total_bytes()` 仍用于 MemoryLedger 对账；`hessian_transient` segment 预算按实际
    `hess_fast && 2<=n_polar<=10` 路径选 fast/fallback；写出阶段默认计入 `writeResult`
    的 result 全量分支，`writeInterfResult` 的完整 `output_full` 由
    `precheck_peak_bytes(true)` 覆盖；`nll_workspace`/`hessian_workspace` 常驻项在后续
    phase 不再漏计。
  - 3 卡 `getHessian`：`FullHessian` vv 段在复用/释放 `hess_peer_buf` 前同步；
    `multi_gpu_add_peer` 统一在异步 `daxpy` 返回前同步，覆盖 unified Hessian /
    CouplingHessian / PhspGram，修复 primary 上的异步 illegal access。
- **rootio TLorentzVector 对象分支读取**：ROOT `TLeafObject::ReadBasket` 会 delete 当前
  对象，原先把 `std::vector<TLorentzVector>` 元素地址交给 `SetBranchAddress` 会触发
  helper `free(): invalid pointer`。改为每分支独立堆对象、先复位分支地址再释放；
  `saved_weight` 写完后 `File::Flush()`，写盘错误在本次 write 调用即暴露。
- **默认 helper 产物自检误杀（P0）**：干净环境自检改由最小 C++ helper 执行，修复
  “宿主 Python（OpenSSL 3.5）+ 目标 ROOT（OpenSSL 3.6）”被误判为坏缓存；in-process
  探针增加 OpenSSL 冲突预检；相关跨栈回归已并入测试。
- **helper 自检的 C++ 运行库基线**：自检子进程不再把 `LD_LIBRARY_PATH` 完全清空，
  而是指向仅含目标 ROOT env `libstdc++/libgcc_s` 等 C++ 运行库的临时窄目录
  （不继承宿主路径、不整体暴露 root_libdir，保留 libCore 路径校验）。修复 AlmaLinux 9
  系统 libstdc++（GCC 11）缺少 `GLIBCXX_3.4.31`、导致 conda ROOT 6.40/6.42 的
  libCore 在 helper 自检 `dlopen` 阶段失败的问题。
- **空 JP 块 / 空中间态改为跳过 chain**：显式空 JP 块或空中间态不再导致整条 chain
  误报错；仅忽略空块，链内无可用共振态时跳过整条 chain（warning）；非空块的未知
  共振/非法 J/P/类型错误仍硬报错；全空模型仍 invalid。

### Changed

- **构建/运行环境**：ROOT 不再是构建依赖；`ctpwa.build_info()` 移除构建期
  `root_version`（目标 ROOT 版本由 `ctpwa._internal.rootio_info()` /
  `ctpwa-rootio-runtime --ensure` 提供）；同一 wheel 可服务 ROOT 6.40 / 6.42 目标环境。
  README 同步更新安装、rootio/helper 模式与环境变量。
- **合并范围**：只合并主程序、example、CI 与 tests 相关代码；开发/测试设计文档
  （`doc/`、`MODULARIZATION.md`）与历史发布说明（`RELEASE_*.md`）不随 main 发布，
  已从 main 移除（保留在开发分支/历史发布 tag）；`tests/README.md` 随 tests 保留。

### Tests

- 新增 `tests/rootio/`（ABI/runtime/helper 协议与负向）、
  `tests/contracts/test_rootio_static.py`、`tests/functional/test_rootio_e2e.py`、
  `test_rootio_inprocess.py`、`test_data_reader_root.py`；`test_result_writer.cpp` 改为
  不链 ROOT/Python/torch 的纯 host harness（runtime CLI → helper → bind descriptor）。
- 合并后本地验证：`tests/cpu_backend/build_and_run.sh` 全通过；`tests/contracts`
  138 项、rootio/functional/plan/plot 255 项通过；GPU（RTX 5060）rootio/数据读取/绘图
  18 项通过；`check_test_migration.py --strict` 803/803；新构建 wheel 通过
  `wheel_audit`、no-root 冒烟以及 ROOT 6.40.02 / 6.42.02 冒烟。

## [v0.3.31rc2] - 2026-12-22

> 预览版（Release Candidate）：在 rc1 基础上固定 wheel 构建的 ROOT 版本，修复 CI 自动升级到 ROOT 6.42 后 wheel 在 6.40 环境上加载不兼容 ABI 的问题。数值计算逻辑无变化。

### Changed

- **wheel 构建固定 conda-forge ROOT 6.40.02**：`.github/workflows/build-wheel.yml` 使用 `root=6.40.02` 并在构建前校验 `root-config --version`；`setup.py` 将构建期 ROOT 版本写入 `ctpwa_build_info.h`，`ctpwa.build_info()` 新增 `root_version` 字段（构建期版本），便于确认 wheel 与运行环境是否匹配。
- **文档 / 环境要求**：README 明确当前 wheel 与构建时 ROOT 版本（6.40.02）绑定；ROOT 不保证跨 minor 的 C++ ABI 兼容。目标环境须安装匹配版本（推荐在 ctpwa 的 conda env 内安装 `root=6.40.02`，并优先加载该 env 的 lib；不要混用系统 ROOT 的另一版本）。

## [v0.3.31rc1] - 2026-12-21

> 首个 v0.3.31 预览版（Release Candidate）：包含 `refactor/model-runtime-m1` 合并后的运行期/ToyMC GPU 批处理与三层 pytest 测试体系。

### Added

- **ToyMC GPU 批处理并入（2026-12-21；MERGE_TO_MAIN PR1–PR3）**：
  - **PR1 direct intensity**（`ComputeResults.cu`）：新增 CPU/CUDA 双后端
    `computeTotalIntensityDirect`，按实测工作量在 direct kernel 与旧 cuBLAS
    （`computeTotalIntensityCublas`，独立参考/回退）间自动分发；内部 A/B 开关
    `CTPWA_TOTAL_INTENSITY_PATH=direct|legacy|cublas`；新增 23 例独立对照测试。
  - **PR2 forward-only + device batch paths**：`AmpCalc::reComputeAmps` 增加
    `need_derivatives`（默认 true）并新增 `reComputeAmpsValueOnly`（value kernel，
    不算 dF/导数）；value kernel 补全 GS 值路径与 Custom 全参数/极角值路径；
    `ToyMC` 默认走 forward-only；新增 `DeviceIntensityView`（不 D2H）与
    `DeviceMomentaBatchView`/`computeSLAmpsFromDevice`（device 末态动量的每 cas
    展开与 σ 置换，单 GPU/device 0）；内部绑定 forward-only/device 诊断接口。
  - **PR3 内部 GPU 舍选（默认关闭）**：新增 host-only `ToyMCBatchPlan` 与
    `GPUBatchSampler`（w_eff/block max/mask/scan/保序 scatter，host 编排 RNG/Imax/
    重判/统计与 host `RejectionSampler` 精确 parity）；内部开关
    `CTPWA_TOYMC_SAMPLER=host|gpu`（默认 host，仅 unweighted；weighted 与
    `analysis.generateMC` 保持 host）。实测 GPU 舍选无稳定收益，按 MERGE 停止条件
    不默认启用；新增 19 例 parity/计划测试。
  - 合同/基线：`computeSLAmps` 静态检查指向 `computeSLAmpsImpl`；kernel 资源基线
    更新 `computeAmpsKernel` max_stack 18320→18336。

### Fixed
- **native float 构建**（`BatchIntegrals.cu`）：upcast 工作区缓冲类型由
  `DevBuffer<cuDoubleComplex>` 改为 `DevBuffer<ctComplex>`（double/hybrid 下等价，
  `CTPWA_COMPLEX=float` 下 `ctComplex=float2` 不再编译失败）；float `.so` 构建与
  PR1/PR2/float 回归（59 passed）已通过。
- **PR2/PR3 复审加固（session-69ecb397）**：
  - device 测试先拷贝视图再调用 full，避免同一 runtime 覆写视图导致自比较；任意 θ
    测试改为 fresh evaluator 先 forward-only，并新增同一 evaluator 的 θ1→θ2 连续
    forward-only 用例；
  - `intensityForwardOnlyDevice*` 绑定增加 `keep_alive<0,1>`（device 视图持住
    evaluator），并新增析构后读取用例；
  - `batchDfPeakBytesPerGpu()` 改为直接读取 `batch_ctx`（fit runtime 不再误读 fit_ctx）；
  - GPU sampler 诊断区分 `planned_sampler_bytes` 与实际 `DevBuffer` 字节
    `actual_sampler_bytes`、`live_sampler_bytes`（退出/异常归零）、
    `imax_updates`/`rejudged_dropped`；测试断言真实重判、max_trials 精确截断、
    计划边界、NaN 异常恢复与重复调用显存不增长；
  - host unweighted 与 GPU 一致拒绝非有限有效权重；GPU kernel 的 block 边界改用
    64 位计算，计划拒绝 `n_final*4 > INT_MAX`。

### Tests

- **pytest 三层重构 + 评审跟进修复（2026-12-20）**：
  - 73 个旧根 `tests/test_*.py` 迁入 `tests/{debug,functional,scenarios,contracts,hardware}/`；
    报告/映射/门禁见 `doc/pytest-migration-report.md`、`tests/migration_map.yaml`（`--strict`
    校验）、`tests/README.md`。新增 `tests/support/`（含 `runtime.py`、`provenance.py`）与
    conftest 自动层 marker/环境隔离/共享 analysis θ 恢复守卫；Track B 补 4 体、chains_exact、
    trans×FF、非均匀效率、数据 Objective、perf/kernel 资源/多卡最小集。
  - **评审问题修复**：共享 analysis 的 recorded θ 跨用例污染（P0，conftest teardown 恢复 +
    FD/权重/拟合测试改 `fresh_analysis`）；CUDA NLL 1–2 ulp 归约噪声（`torch.equal`→
    `allclose(rtol=1e-12, atol=1e-12)`）；4 体梯度 FD 改 `precision=double` 派生配置并收紧 θ
    步长；`hess_mult` 固定参考位 FD 误判（只比自由坐标）；λmin 容差统一 5e-5；
    static/full 梯度只比自由坐标（固定参考位为规范方向）；weights 权重梯度 FD 容差对齐 CPU
    原子归约（`1e-5`→`5e-3`，旧权重缺失 bug 为 15–30%）；provenance 记录 `_cuda.so` fatbin
    架构并校验设备兼容（`--require-same-hardware` 可严格同卡/同架构）；多卡分段执行
    status=`PARTIAL`（require 需显式 `--allow-partial`）；GPU 单卡门禁改耗时权重 LPT 分批
    （`scripts/plan_gpu_batches.py` + `tests/baselines/gpu_batch_weights.json`，重文件不再堆在
    同一批）；两例 70–81 s ToyMC 参数化用例标 `slow`；删除残留 `tests/tmp_test_custom_models.py.log`。
  - **CPU 内存预检**：`src/device/Backend.cpp` 改用 `/proc/meminfo` 的 `MemAvailable`（原
    `_SC_AVPHYS_PAGES`≈MemFree 在 page cache 占满时把 12 GiB 可用误判成 256 MiB，并行门禁假失败），
    非 Linux 回退 sysconf；重编 CPU/CUDA `.so`。

### Changed

- **真实多卡/集群验证（2026-12-20；2×A100-40GB；job 1216779/1231296；`e67e767`+`c2a761a`）**：
  Slurm `gpupwa` 分区（`--gres=gpu:a100:2`、`--qos=pwadedicate`；CUDA sm_80；`backend=cuda`、
  `device_count=2`/`numDevices=2`；V100 `gpu` 分区 100+ pending，改用空闲 A100-40GB）。
  **作业 1216779**（`m1_mgpu_1216779.out`、`job_m1_mgpu.sh`）首轮：构建 + `multigpu_parity.py`
  + `multigpu_results.py` + 全量 pytest；修复前全量 **887 passed / 65 skipped / 1 xfailed /
  1 failed**，19 文件多卡相关子集 **258 passed / 1 failed**。**唯一失败与修复**：
  `test_p2c_hardening.py::test_batch_api_chunking_equivalence_and_generate_mc` 硬编码
  `batchApiMaxEvents=10000`；实际 `cap=max_g(batch_a_events_gpu)`，2 卡 eff2 按卡切分=**5000**。
  **`e67e767`** 改为从 `batchScanEvents`/`nGpus`/每卡 streaming chunk 动态派生并与计划对齐
  （与 `ExecutionPlan.cu` 同公式），分块/尾块（`cap+cap//2`）动态切；单卡仍断言 10000；lead
  review 通过；本地单卡回归 CPU 33 passed/45.07 s（`build/mgpu_fix_cpu_targeted.log`）、GPU
  （RTX 5060，sm_120）33 passed/138.25 s、multigpu 脚本单卡 skip rc=0
  （`build/mgpu_fix_gpu_targeted.log`）。**作业 1231296**（`m1_verify_1231296.out`、
  `job_m1_verify2.sh`）修复后：定向 `test_p2c_hardening.py + test_p2c_execution_plan.py`
  33 passed（6:02）；全量 pytest **888 passed / 65 skipped / 1 xfailed / 0 failed，1:37:27，
  B_RC=0**（总 954）。**`multigpu_parity.py` PASS**：static_nodes NLL rel=0/grad 1.67e-8；
  with_trans NLL 1.04e-15/grad 1.18e-7；ident4 NLL rel=0/grad 3.18e-8；worst rel 1.175e-7
  （阈值 nll 1e-8、grad 2e-7）。**`multigpu_results.py` PASS**：eff2_weighted 1.07e-11、
  free_phsp_weighted 2.61e-13、small_truth 0、auto_hessian 3.03e-15。双卡下原本 skip 的 3 个
  用例实际执行并通过：`test_truth_batch_smaller_than_gpu_count`、
  `test_recalc_amp_restores_primary_device`、`test_sequential_analyses_restore_primary_device`。
  **`c2a761a`** 同步门禁：`scripts/run_tests_gpu.sh` 在 13 批后自动调用 parity/results（单卡
  skip rc=0；≥2 卡断言；单卡门禁不变）；`scripts/cluster/job_validate_all.sh` 资源改
  `--cpus-per-task=16 --mem=50000` + `MAX_JOBS=8` 并补 A100 override 说明（旧
  `--mem-per-cpu=50000 --ntasks=1` 在 MaxMemPerCPU=40960 下实际仅 2 CPU，CUDA 构建 9 min 才
  8/62；新资源约 11 min 编完）；`scripts/cluster/README.md` 同步（文档侧未改 scripts/）；文档提交
  紧随 `c2a761a`。**残余**：G0 大样本性能基线 / GPU benchmark / GPU A-B（本次仅全量 pytest +
  parity/results，未做 G0 大样本 benchmark/GPU A-B）；原生 float `.so`；CUDA alloc ledger 构建；
  `test_memory_monitor`（40GB）；统一 `job_validate_all.sh` 新资源参数与 `run_tests_gpu.sh`
  新接入的集群端到端复验；正式签收待维护者。**此前条目中“真实多卡未跑/沿用 Phase 2C 未跑项”
  的表述以本条为准（历史时点证据保留）**；`__version__` 仍 `0.3.30`（未 bump，发布时按既有流程）。
- **公共 API 更名 `devicemanager`→`dev`（2026-12-20 凌晨；用户要求；代码/测试提交 `43da714` `refactor(api): rename public devicemanager to dev`（8 files，+26/-24）；文档提交紧随 `43da714`；上轮文档 `6ca7bc4` 为 `f16697d` 时代归档；详见 `ARCHITECTURE_REFACTOR_PLAN.md` §3.6 与 `doc/architecture-m2-phase3-4-notes.md` §11.8）**：
  用户要求把公共设备管理器入口进一步缩短为 **`ctpwa.dev`**（与 `decayinfo`/`analysis`/`toymc`
  风格一致）。**公共面**：`ctpwa.__all__ == ["decayinfo","dev","analysis","toymc","backend","build_info"]`；
  pybind 类名 `"dev"`；`ctpwa.dev()` 提供设备探测、精度/显存查询与容量估算；旧顶层
  `ctpwa.devicemanager` 移除。**`_internal` 别名**：保留 `DeviceManager` 与 `devicemanager`
  两个别名（`_internal.DeviceManager is ctpwa.dev`、`_internal.devicemanager is ctpwa.dev`）；
  C++ 内部类型 `DeviceManager`、源文件 `src/device/DeviceManager.*` 与 `_internal.DeviceManager`
  名称不变。**迁移**：`ctpwa.devicemanager()`（f16697d–6ca7bc4 期间公共名）→ `ctpwa.dev()`；
  `ctpwa.DeviceManager()` → `ctpwa.dev()`（内部替代 `_internal.DeviceManager`/`_internal.devicemanager`）；
  `example/fit.py`、`tests/baselines/benchmark_baseline.py`、`tests/test_structure.py`、
  `tests/test_precision.py`、`tests/test_runtime_boundaries.py`、`tests/test_cpu_api.py` 已迁移；
  `test_cpu_api` 断言新 `__all__`、`devicemanager`/`DeviceManager` 不在顶层、两个 `_internal`
  别名均指向 `ctpwa.dev`。**历史提交标题保留**：`f16697d` 标题原文含 `devicemanager`
  （`refactor(api): simplify public facade to decayinfo/devicemanager/analysis/toymc`），更名由本条
  `43da714` 完成。**已回填**：CPU `_cpu.so` 00:36（`dev_cpu_build2.log` RC=0；**6,841,928 B**；
  `git_revision=43da714-dirty`、`build_time=2026-12-19T16:36:25Z`）；CUDA `_cuda.so` 00:37
  （`dev_cuda_build1.log` RC=0；**27,704,824 B**；`build_time=2026-12-19T16:36:56Z`）；CPU 定向
  `dev_test1.log` → **103 passed / 9 skipped in 110.86 s**（`test_cpu_api`、`test_runtime_boundaries`、
  `test_phase3_toymc`、`test_phase4_objective`、`test_structure`、`test_precision`；`test_cpu_api`
  9 pass + 1 skip）；收集仍 954。**CPU 最终全量（提交后 build，干净无并发）
  `build/dev_cpu_full_final.log` → 890 passed / 0 failed / 63 skipped / 1 xfailed in 785.25 s
  （13:05），`DEV_CPU_FULL_RC=0`**；**GPU 13 批（CUDA 00:37，RTX 5060）唯一汇总 = 864 passed /
  10 skipped / 1 xfailed**（12 旧批 816 + 新批 `dev_gpu_p34_batch.log` **48 passed in 303.37 s**
  = Phase3 20 + Phase4 17+11；`test_p2c_allocation_audit.py` 6 skipped 另计 → 864/16/1；
  `dev_gpu_part1.log` M1 基线/状态 92+1skip 111.04 s、Phase2C 33 146.92 s、M2 运行期 135
  273.37 s、M2 状态/写结果 58 285.06 s；`dev_gpu_part2.log` 数值核心 48+1xfail 79.55 s、精度档
  12+2skip 47.65 s、份额/矩阵/写出 45+3skip 236.44 s、模型/约束 38 57.28 s、插值/嵌套 5 28.29 s、
  phsp/干涉 22 170.48 s；`dev_gpu_part3.log` 端到端/其它 99+4skip 171.43 s、M1 模型/计划 229
  286.10 s）；golden `dev_gpu_evidence.log` **CHECK OK: 4 configs match**（golden_rc=0）；
  fingerprint `dev_gpu_fp.json` vs `api_gpu_fp.json` **7/7 一致 0 坏点**（nll ≤4.547e-13、
  grad ≤4.547e-12、hess ≤3.347e-10；cmp_rc=0）；CPU A/B `dev_ab.log` **overall PASS（expected
  differences only，unexpected none，48.5 s）**；tracked `tests/baselines/ab_m1/` 已恢复旧基线；
  **C++ host 改名轮未重跑**（仅改 pybind 注册名/测试/示例，未改 C++ 逻辑），沿用上一轮
  `api_cpp_host.log` RC=0；文档提交紧随 `43da714`；`__version__` 仍 `0.3.30`（未 bump，发布时
  按既有流程）。**破坏性变更**
  （旧顶层 `ctpwa.devicemanager` 移除）；C++ API/CLI/ROOT 输出/数值语义不变；历史数字与 G0–G4
  签收边界不变。
- **公共 Python API 精简（2026-12-19 晚；用户要求；代码/测试提交 `f16697d`（`refactor(api): simplify public facade to decayinfo/devicemanager/analysis/toymc`；43 files，+650/-406）+ `3df118b`（`fix(ab): keep ab_m1_capture compatible with pre-simplification parent`；仅 A/B 脚本动态解析 `decayinfo`/`DecayInfo`，使 head 脚本可驱动旧 parent）；文档提交紧随 `f16697d` + `3df118b`；详见 `ARCHITECTURE_REFACTOR_PLAN.md` §3.6 与 `doc/architecture-m2-phase3-4-notes.md` §11）**：
  > **历史说明**：本条为 `f16697d` 时代归档（提交标题原文含 `devicemanager`）；当时公共设备管理器
  > 名为 `ctpwa.devicemanager`，已由顶部 `43da714` 条目更名 **`ctpwa.dev`**（旧顶层
  > `devicemanager` 移除，`_internal` 保留 `DeviceManager`/`devicemanager` 别名）；下列公共用法
  > 已按现名 `dev` 表述，证据仍为 `f16697d` 时代最终门禁。
  **顶层公共 API 收敛为 4 个小写类 + 2 个必要函数**；其余实现/测试/调试类型全部移入
  `ctpwa._internal`（下划线命名空间、**非公共 API**，仅测试/高级/调试）。**破坏性变更**：
  旧顶层 `ctpwa.DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`/`PhaseSpaceGenerator`/`Objective`/
  `RuntimeBuilder` 等已移除，迁移表见下；历史归档的“公共 API”描述以本轮为准（历史数字与
  G0–G4 签收边界不变）。**最终构建与门禁已回填**（最终 CPU 全量见 build3
  `api_cpu_full_final.log`）：
  - **公共面（`ctpwa.__all__` 精确 6 名）**：`ctpwa.decayinfo`（静态模型/配置解析/参数视图，不读
    data/phsp/bkg）、`ctpwa.dev`（设备探测/精度/显存/容量；f16697d 时为 `devicemanager`）、
    `ctpwa.analysis`（分析组合根；数据/NLL/Hessian/输出/兼容 MC；`getObjective()` 返回拟合目标）、
    `ctpwa.toymc`（独立 ToyMC）、`ctpwa.backend()`/`ctpwa.build_info()`。pybind 类名注册为小写
    `decayinfo`/`dev`/`toymc`（`analysis` 不变；f16697d 时设备类名为 `devicemanager`）；
    `ctpwa.diagnostics` 仍为独立公开子模块（`analyze_hessian` 等）。`test_cpu_api` 断言
    `__all__` 精确 6 名（当前 `["decayinfo","dev","analysis","toymc","backend","build_info"]`）、
    4 类均为小写、`devicemanager`/`DeviceManager` 等旧名不在顶层，且 `_internal` 转发后端全部
    非下划线符号。
  - **`ctpwa._internal`（非公共，测试/高级/调试）**：转发选中后端全部非下划线符号，并保留
    别名 `DecayInfo`/`DeviceManager`/`devicemanager`/`ToyMC`（与公共小写类指向同一 pybind 类型；
    `DeviceManager` 与 `devicemanager` 均指向 `ctpwa.dev`）与 `BACKEND`/`FALLBACK_REASON`。含 `RuntimeBuilder`/`RuntimeSpec`/`AmpEvaluator`/
    `AmplitudeRuntime`/`AmplitudeDerivativeBlock`/`ParameterizationSpec`/`ParameterPlan`/
    `CouplingMap`/`ThetaBindings`/`ThetaSlot`/`Profile`/`PhaseSpaceGenerator`/
    `PhaseSpaceSource`/`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/`PhaseSpaceBatch`/
    `Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/`GaussianConstraintTerm`/
    `ObjectiveEvaluation`/`writeMC`/`ChainView` 等；不在 README 公共用法中承诺兼容，可能随重构
    调整。`AmpProgram`/`AmpCalc`/`DevBuffer`/`MultiGpuStorage`/`FitSnapshot`/`ExecutionBackend`
    仍不绑定（既非公共也非 `_internal`）。
  - **`toymc` 公共简化入口**：`toymc(decay_or_config, plan=None, source="genbod", seed=0,
    spec=None)`；`source` 取值 **`"genbod"`（默认，内建平坦 GENBOD）**、**`"genbod-weighted"`**
    （GENBOD proposal 权重作 `base_weights`）、**`"tgen"`**（ROOT `TGenPhaseSpace`，≤18 末态，
    `Generate()` 权重保留到 `base_weights`）；大小写不敏感，兼容别名 `genbod-flat`/`flat`/
    `weighted`/`tgenphasespace`/`tgen-phase-space`，未知来源显式 `ValueError`（含支持列表）。
    `toymc(info, source="tgen")` 内部构造 TGen source；高级/内部仍可经 `_internal.PhaseSpaceSource`
    对象重载传来源（`toymc(info, source=obj)`）。`sourceName` 分别为 `genbod`/
    `genbod-weighted`/`tgenphasespace`；`mother_rest` 元数据校验、非线程安全与 `gRandom` 语义不变。
  - **Objective 公共面**：`Objective`/`LikelihoodTerm`/`QuadraticPenaltyTerm`/
    `GaussianConstraintTerm`/`ObjectiveEvaluation` 不再顶层暴露；公共用户经
    `ana.getObjective(...)` 使用目标（`value`/`gradient`/`hessian`/`valueAndGrad`/`evaluate`），
    合成项用便捷方法 **`addGaussianConstraint(indices, mean, sigma, name="")`** 与新增
    **`addQuadraticPenalty(indices, center, weight=1.0, name="")`**（与 `_internal` 的
    `GaussianConstraintTerm`/`QuadraticPenaltyTerm` 同解析公式；无需构造 term 类）。
    `Objective`/term 类仅在 `_internal` 供测试/高级；`getObjective` 的 Python `keep_alive`（目标
    对象持住 analysis）与 C++ `AnalysisModelBackend` 非 owning 语义不变。
  - **迁移表**：

    | 旧顶层用法 | 新公共用法 | 内部/高级替代（`ctpwa._internal.*`） |
    |---|---|---|
    | `ctpwa.DecayInfo(cfg)` | `ctpwa.decayinfo(cfg)` | `DecayInfo`（别名） |
    | `ctpwa.DeviceManager()` | `ctpwa.dev()` | `DeviceManager`/`devicemanager`（别名） |
    | `ctpwa.devicemanager()`（f16697d–6ca7bc4 期间公共名） | `ctpwa.dev()` | `devicemanager`（别名） |
    | `ctpwa.ToyMC(info, ...)` | `ctpwa.toymc(info, ...)` | `ToyMC`（别名） |
    | `ctpwa.ToyMC(info, source=ctpwa.TGenPhaseSpaceSource(...))` | `ctpwa.toymc(info, source="tgen")` | `TGenPhaseSpaceSource` |
    | `ctpwa.ToyMC(info, source=ctpwa.GenbodPhaseSpaceSource(..., weighted_proposal=True))` | `ctpwa.toymc(info, source="genbod-weighted")` | `GenbodPhaseSpaceSource` |
    | `ctpwa.PhaseSpaceGenerator(cfg)` | 公共不暴露（用 `toymc`/`analysis.generateMC`） | `PhaseSpaceGenerator` |
    | `ctpwa.Objective(ana, ...)` | `ana.getObjective(...)` | `Objective` |
    | `ctpwa.QuadraticPenaltyTerm` / `ctpwa.GaussianConstraintTerm` | `obj.addQuadraticPenalty(...)` / `obj.addGaussianConstraint(...)` | `QuadraticPenaltyTerm`/`GaussianConstraintTerm` |
    | `ctpwa.RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/`ParameterizationSpec`/`ParameterPlan`/`CouplingMap`/`Theta*`/`Profile` | — | 同名 `_internal.*` |
    | `ctpwa.writeMC`（模块级） | `toy.write(...)` 或 `analysis.writeMC(...)` | `writeMC` |
    | `ctpwa.BACKEND` / `ctpwa.FALLBACK_REASON` | `ctpwa.backend()` / `ctpwa.build_info()` | `BACKEND` / `FALLBACK_REASON` |

  - **测试/示例/脚本迁移**：`test_cpu_api`（公共面精确断言；10 tests）、
    `test_architecture_boundaries`（`decayinfo` 公共；计划/绑定类型仅 `_internal`）、
    `test_runtime_boundaries`（新增 `test_python_runtime_api_surface_is_narrow`：顶层仅 4 类、
    内部类型在 `_internal`、不绑定 `AmpProgram`/`AmpCalc`/设备缓冲/状态快照）、
    `test_m2_boundaries`（`_internal` 亦不得绑内部 state/result 类型）、`test_phase3_toymc`
    （20 tests：公共面 `toymc`、`source` 字符串/未知来源负例、对象重载仅 `_internal`）、
    `test_phase4_objective`（17 tests：新增 `test_public_objective_via_analysis_only`：
    `getObjective` + 两个便捷 add* 的 value/gradient/Hessian）；`example/fit.py` 改用
    `ctpwa.dev()`、`example/gen_phsp_mc.py` 改用 `ctpwa._internal.PhaseSpaceGenerator`；
    `scripts/run_tests_gpu.sh` 用 `_internal.FALLBACK_REASON`、`tests/cpu_backend/dump_results.py`
    用 `_internal.BACKEND`；`scripts/ab_m1_capture.py` 动态解析 `decayinfo`/`DecayInfo`（`3df118b`；
    兼容旧 parent A/B）、`capture_static_model_baseline.py` 改用 `ctpwa.decayinfo`；
    `tests/baselines/benchmark_baseline.py` 改用 `ctpwa.dev()`；
    `include/runtime/Runtime.h`/`ExecutionPlan.h`、`include/app/ExecutionPlanApply.h`/
    `Analysis.h`、`src/app/main.cu` 的 AmpEvaluator/AmplitudeRuntime 窄接口措辞改为“内部稳定窄
    接口/不进入公共 API”（`test_runtime_boundaries` 同步）；
    `README.md` 与 `example/README.md` 已更新公共 API 表/示例/内部接口说明。**测试收集 954**
    （上轮 953 + 新增 `test_public_objective_via_analysis_only`）；定向 `test_cpu_api +
    test_runtime_boundaries + test_phase3_toymc + test_phase4_objective` → **79 passed /
    1 skipped in 104.52 s**（`build/api_test3.log`；cpu_api 10 = 9 passed + 1 skipped、runtime_boundaries
    33、phase3 20、phase4 objective 17）；`test_phase4_fit_driver` 11 含在 CPU 全量内。
  - **最终构建与门禁（f16697d 时代已回填；43da714 更名轮全部门禁已回填，见顶部条目与 §11.8）**：
    CPU `_cpu.so` 20:22（`api_cpu_build3.log` RC=0；
    `git_revision=f16697d-dirty`、`build_time=2026-12-19T12:22:06Z`，dirty 仅因 docs 未提交）；
    CUDA `_cuda.so` 20:25（`api_cuda_build1.log` RC=0；**27,709,232 B**；
    `build_time=2026-12-19T12:22:57Z`、`git_revision=f16697d-dirty`）；**最终 CPU 干净全量
    `api_cpu_full_final.log` → 890 passed / 0 failed / 63 skipped /
    1 xfailed，734.00 s（12:13），`API_CPU_FULL_RC=0`**（旧 889 + 新 public objective test）；
    `api_cpu_full2.log`（build2，787.32 s，与 `f16697d` 仅差一处 `Analysis.h` 注释）同结果旁证；
    `api_cpu_full1.log` 中途废弃、不计；**C++ host
    `api_cpp_host.log` RC=0**（`[cpu-backend] ALL PASSED`、`test_rejection_sampler all checks
    passed`、`test_fit_workspace_bytes all 142 checks passed`、`test_model_host_only checks=11975
    failures=0`、`execution plan all passed`、phsp_chunk/result_writer/event_counts/
    output_window/decay_desc/perm_topology 全过）；**GPU 13 批唯一汇总 = 864 passed / 10 skipped /
    1 xfailed**（12 旧批 816 + 新批 `api_gpu_p34_batch.log` **48 passed in 307.40 s**；新批 =
    Phase3 20 + Phase4 17+11；`test_p2c_allocation_audit.py` GPU 6 skipped 另计 → 864/16/1；
    `api_gpu_part1.log` M1 基线/状态 92+1skip 110.92 s、Phase2C 33 147.00 s、M2 运行期 135
    273.90 s、M2 状态/写结果 58 287.70 s；`api_gpu_part2.log` 数值核心 48+1xfail 79.65 s、精度档
    12+2skip 48.49 s、份额/矩阵/写出 45+3skip 240.19 s、模型/约束 38 56.22 s、插值/嵌套 5 28.15 s、
    phsp/干涉 22 171.95 s；`api_gpu_part3.log` 端到端/其它 99+4skip 173.04 s、M1 模型/计划 229
    287.01 s）；**GPU golden `api_gpu_evidence.log` CHECK OK: 4 configs match**（golden_rc=0）；
    **GPU fingerprint `api_gpu_fp.json` vs `rev_gpu_fp.json` 7/7 一致 0 坏点**（nll ≤4.547e-13、
    grad ≤4.547e-12、hess ≤2.692e-10；cmp_rc=0）；**CPU A/B `api_ab2.log` overall PASS（expected
    differences only，unexpected none，48.0 s）**——首跑 `api_ab.log` 因 head 新 capture 脚本用
    `ctpwa.decayinfo` 驱动旧 parent `.so` 失败，已由 `3df118b`（动态解析 `decayinfo`/`DecayInfo`）
    修复；tracked `tests/baselines/ab_m1/` 已恢复旧基线。**代码/测试提交 `f16697d` + `3df118b`，
    文档提交紧随其后；`__version__` 仍 0.3.30（未 bump，发布时按既有流程）**。
  - **兼容/残余**：C++ API/CLI/ROOT 输出/数值语义不变；`analysis.generateMC/writeMC` 公共方法
    保留（模块级 `writeMC` 移入 `_internal`）；`ctpwa.diagnostics` 保留；`_internal` 非公共、
    不承诺兼容；`AmpEvaluator`/`AmpEvaluator.intensity` 的 C++/Python docstring 与
    `Runtime.h`/`ExecutionPlan.h`、`include/app/ExecutionPlanApply.h`/`Analysis.h`、`main.cu`
    已同步改为“内部稳定窄接口/不进入公共 API”（`Analysis.h` 诊断注释改为“不进入公共 API”）；
    `test_runtime_boundaries::test_internal_runtime_api_is_marked_unstable_in_python_docs` 断言
    同步更新，与公共面精简一致。**版本号**：本轮不 bump（仍 `0.3.30`）；破坏性变更记入本条目/
    迁移表，发布时按既有流程统一 bump。旧顶层名移除为破坏性变更（含 43da714 移除旧顶层
    `devicemanager`），外部脚本/测试按上表与顶部条目迁移（旧别名与全部后端符号仍可在
    `_internal` 下应急访问）。G3/G4（及既有 Gate）正式签收待维护者。
- **M2 Phase 3/4 复审修复 turn-17（2026-12-19 晚；session-69ecb397 turn 17；基线 `0dc4a4c`；代码/测试提交 `458fa2c`，14 files +760/-81；文档提交紧随代码 `458fa2c`；文档归档见 `doc/architecture-m2-phase3-4-notes.md` §10）**：
  **4 项复审修复已实现并完成最终门禁归档；G3/G4（及 G2C 补丁）正式签收待维护者**
  （不改写初版 `739340e`/`0dc4a4c` 归档结论；与下方初版条目冲突处以本条为准）：
  - **① `Objective.paramNames` 顺序（必修，task-43）**：实际参数布局为 **`[全部 Re | 全部 Im | θ]`**；
    初版 `AnalysisModelBackend::paramNames()` 逐耦合交错是 bug。已改为
    `Re(raw[0..n-1]) + Im(raw[0..n-1]) + raw[n..]`；`Objective.paramNames` 长度 == `nParams`；
    `analysis.getParamNames()` 不变。新增 `test_objective_param_names_multi_coupling_order_and_coordinates`
    对 `with_trans`（nVector=4）/`eff2`/`constraints_free` 做顺序+独立 name→坐标映射+合成项
    （全局下标 `1`/`nVector+1`/`2*nVector`）value/gradient/Hessian 回归；`_full_model_names`/
    baseline 断言同步修正。
  - **② Python Objective 生命周期 keep_alive（建议，task-43）**：`analysis.getObjective` 绑
    `pybind11::keep_alive<0,1>()`；`ctpwa.Objective(ana,...)` 构造（new-style ctor）加
    `keep_alive<1,2>()`，Python 侧 Objective 持住 analysis（refcount/weakref 测试：`del ana`
    后两入口 Objective 仍可 value/gradient；释放一个仍由另一个持有；全释后可回收）。C++
    `AnalysisModelBackend` 仍只持非 owning `analysis*`（C++ 调用方保证存活）。
  - **③ `RuntimeContext` 构造异常保护（Phase 2C 建议，task-45）**：`src/runtime/Runtime.cu` 新增
    `release_amp_calc_if_context_ok`（探测 context 有效后 release AmpCalc 持久缓冲并恢复设备）+
    `RuntimeContextConstructionGuard`（构造异常 release、成功 `disarm`）；析构复用同一 helper；
    仅测试故障注入钩子 `CTPWA_TEST_FAIL_RUNTIME_CTX`（blocks+varEqual 后、validate 前抛）；
    `tests/test_runtime_boundaries.py` 静态白名单仅允许该测试钩子（其余 getenv 仍禁）；
    `tests/test_p2c_allocation_audit.py` 6 tests，新增
    `test_runtime_context_construction_failure_releases_ampcalc`：失败构造 CPU 真实台账
    **peak=507,880B、live=0、allocs=3/frees=3**（`build/rev_runtime_guard_test.log` 1 passed/
    1.26 s），正常 evaluator 后 live=0。
  - **④ Phase 3 元数据校验加固 + TGen 测试修正（建议，task-44）**：`include/io/PhaseSpaceSource.h`
    新增共享 `kMotherRestFrameName`/`formatFinalStateOrder`/`validatePhaseSpaceReferenceFrame`/
    `validatePhaseSpaceSourceMetadata`（**仅支持 `mother_rest`**；拒绝非 `mother_rest`/空 frame/
    order 不匹配/`nFinal` 不符/`weightMax` 非法）；`RejectionSamplerCtx` 新增
    `expected_final_state_order`/`expected_frame` 并在每批 `validate()` 后校验（未设 expected_frame
    也拒绝非 `mother_rest`，保留批次间一致性）；`ToyMC` 构造与 `generate` 共用 helper、
    `frame()` 返回 `frame_name`；`tests/cpu_backend/test_rejection_sampler.cpp` 新增第 10–11 组
    （helper 单测 + fake source 负例）；`tests/test_phase3_toymc.py` 修 TGen `setSeed` 自比较
    （`b4` vs `b`，实现未改、同 seed 重放仍成立）+ 新增 metadata wiring 静态测试。
  - **测试/证据（最终）**：`test_phase3_toymc.py` 20；`test_phase4_objective.py`
    16 + `test_phase4_fit_driver.py` 11 = 27；`test_p2c_allocation_audit.py` 6（+1）；
    `test_runtime_boundaries.py` 33；总收集 953。本地：Phase 3 **20 passed / 83.45 s**
    （`build/p34_t44_phase3_cpu.log`）、Phase 4 **27 passed / 10.58 s**
    （`tmp/phase4_task43_cpu_tests.log`，agent 日志）、audit 6 + boundaries 33 =
    **39 passed / 16.60 s**（`build/rev_lead_cpu1.log`）、`p34_t44_boundaries_cpu.log`
    **62 passed / 12.71 s**、构造异常台账 1 passed/1.26 s；CPU 17:20 重建 **RC=0**
    （`build/rev_cpu_build1.log`；`git_revision=0dc4a4c-dirty`、`build_time=2026-12-19T09:19:58Z`，构建时工作树=`458fa2c` 内容）、
    CUDA 17:25 重建 **RC=0**（`build/rev_cuda_build1.log`；`_cuda.so` 27,640,800 B，`build_time=2026-12-19T09:22:26Z`）；GPU 已确认
    `rev_phase3_gpu.log` **20 passed / 253.66 s**、`rev_phase4_gpu.log` **27 passed / 41.82 s**、
    GPU 兼容 **37 passed/4 skipped/67.35 s** 与 **2 passed/21.55 s**。**CPU 全量首轮
    `build/rev_cpu_full_final.log` 与 GPU 批并发运行，出现 2 failed / 887 passed / 63 skipped /
    1 xfailed（717.33 s，RC=1）**：失败仅 `test_cpu_numerics.py::test_hessian_full_matches_fd[hess_mult]`
    与 `test_numerical.py::test_hessian_fd_report_mult_factor`（均 Hessian FD 容差）；空闲单跑两例
    **2 passed / 3.66 s**（`build/rev_fd_flake_rerun.log`），与已知 CPU FD/线程抖动一致，**该次
    全量已弃用**；无并发干净全量 `build/rev_cpu_full_final2.log` → **889 passed / 0 failed /
    63 skipped / 1 xfailed，685.16 s（11:25），`CPU_FULL_RC=0`**（较初版 +6 = Phase 3 +1 +
    Phase 4 objective +4 + audit +1）。**C++ host `rev_cpp_host.log` RC=0**（`[cpu-backend] ALL
    PASSED`、`test_rejection_sampler` 含 10–11 组 all checks passed、fit_workspace 142、
    model_host 11975/0、execution plan all passed）；**GPU 13 批等效 863 passed / 10 skipped /
    1 xfailed**（12 旧批 816/10/1 + 新批 `rev_gpu_p34_batch.log` **47 passed/266.90 s**；计入 GPU 上
    CPU-only audit 6 skipped 则 863/16/1；`rev_gpu_part1/2/3.log`）；**GPU golden
    `rev_gpu_evidence.log` CHECK OK: 4 configs match**（golden_rc=0）；**fingerprint
    `rev_gpu_fp.json` vs `p34_gpu_fp2.json` 7/7 一致 0 坏点**（nll ≤4.547e-13、grad ≤2.728e-12、
    hess ≤9.040e-10；cmp_rc=0）；**CPU clean-parent A/B `rev_ab.log` overall PASS（expected
    differences only，42.6 s；unexpected none；tracked `tests/baselines/ab_m1/` 已恢复旧基线）**。
    代码/测试提交 `458fa2c`，文档提交紧随其后。
  - **残余**：C++ `AnalysisModelBackend` 仍非 owning；参考系仅 `mother_rest`；
    `CTPWA_TEST_FAIL_RUNTIME_CTX` 仅测试钩子；Python 自定义 source/term 子类不支持；
    nuisance/profile 拟合留 F1；**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job
    1216779/1231296；见顶部多卡条目）**；大样本 G0/原生 float `.so`/CUDA alloc ledger/
    `test_memory_monitor`/GPU benchmark/GPU A-B 沿用 Phase 2C 残余。**G3/G4（及 G2C 补丁）
    正式签收仍待维护者**；本条目不代签。
- **M2 Phase 3/4（G3/G4；2026-12-19；独立 ToyMC / `PhaseSpaceSource` 与 `Objective` / `LikelihoodTerm`；代码/测试提交 `739340e`（30 files，+6669/-213）；文档归档见 `doc/architecture-m2-phase3-4-notes.md`）**：
  **实现完成，最终证据已归档：CPU 全量 883/0/63/1（`CPU_FULL_RC=0`）、C++ host RC=0、CUDA
  构建 RC=0、GPU 13 批等效 858/10/1（实际执行 881/10/1）、GPU golden 4 配置 CHECK OK、GPU
  fingerprint 7/7 一致 0 坏点、CPU A/B PASS（42.4 s）、Phase 4 兼容 49/7、扩展 185/1/1、
  NLL/Hessian 逐位、grad 最大差 6.4e-12；G3/G4 正式签收待维护者**（不写成“已签收”或“Phase 3/4
  全部完成”；Phase 3/4 不改物理模型、NLL/Hessian、ROOT 输出命名与参数向量布局；G0/G1/G2A/G2B/
  G2C 既有结论与签收边界不变）：
  - **Phase 3（G3）独立 ToyMC 与批次相空间来源**：新增 `include/io/PhaseSpaceSource.h`（`PhaseSpaceBatch`：
    `momenta`/`base_weights`/`final_state_order`/`frame`/`trials` + `validate()`；`PhaseSpaceSource`；
    `GenbodPhaseSpaceSource`，flat 与 `weighted_proposal` 两种 proposal，stateful `mt19937_64`，
    同 seed 与 legacy `PhaseSpaceGenerator.generate/generateWeighted` 逐位一致，flat 高末态
    可行性保护显式报错）；`include/io/TGenPhaseSpaceSource.h`（ROOT `TGenPhaseSpace`：`Generate()`
    权重保留到 `base_weights`、`GetWtMax()`、≤18 末态、`gRandom` RAII 交换/恢复+调用方 seed
    校验、`seed=0` 固定非零映射）；`src/io/PhaseSpace.cu` 增加 `masses()` 与
    `generateFlatWithRng`/`generateWeightedWithRng`，`write` 委托 `EventWriter`。
  - **`RejectionSampler` 统一权重语义**：`w_eff = base_weight × intensity`（weighted 输出
    `w_eff`；unweighted 接受概率 ∝ `w_eff/Imax`）；新增 `generate_next` 批次来源、`base_weights`/
    `n_source_trials`/`n_source_batches`；Imax 自适应抬高+精确重判保留；接受/拒绝 RNG 连续；
    legacy `generate_flat` 路径逐位保留（`test_rejection_sampler` 1–5 组）。C++ 单测新增 6–9 组
    （1-D 玩具 `b(x)=1+x`、`f(x)=1+2x`；目标均值 12/19，忽略 base weight 为 7/12）。
  - **独立 `ToyMC`**：`include/io/ToyMC.h`/`src/io/ToyMC.cu` 新增 PImpl/move-only `ToyMC`，持有
    自己的 `AmpEvaluator`（独占 runtime），从 `DecayInfo + ParameterPlan` 构建；不构造 `analysis`、
    不读 data/phsp/bkg、不建 Gram；`intensity`/`generate`/`write`；source `final_state_order`
    与 evaluator 不一致/参数长度不匹配构造/求值期显式报错；stats 兼容旧键并新增 generator/frame/
    base_weight/source trials 等元信息；`generate(seed=k)` 重置 source+接受拒绝 RNG，`seed=None`
    连续推进；`analysis.generateMC` 保留签名/stats 键/事件语义，内部改走同一
    `GenbodPhaseSpaceSource + RejectionSampler` 编排（`ctpwa::generateMC(ToyMCContext)`），与独立
    ToyMC 同 plan/seed/batch/source 下事件一致（CPU 逐事件；GPU 同事件率 >0.99）；候选 seed 派生
    改为 source 连续推进（旧签名/stats 键/事件语义/可复现保留，不保证与旧实现逐事件逐位相同）。
  - **`EventWriter` 与 ToyMC 写出/入口**：`include/io/EventWriter.h`/`src/io/EventWriter.cu`
    （`writeEventFile`，DAT 17 位有效数字 / ROOT `mc` 树 + 可选 `weight/D`，从
    `PhaseSpaceGenerator::write` 原样抽取）；`ToyMC.write`/模块级 `ctpwa.writeMC`/
    `analysis.writeMC` 输出一致，只依赖末态顺序；`src/io/ToyMCBindings.cu`/`bind_toymc` 暴露
    `PhaseSpaceBatch`/`PhaseSpaceSource`/`GenbodPhaseSpaceSource`/`TGenPhaseSpaceSource`/`ToyMC`/
    `writeMC`；`main.cu` 在既有类型之后调用 `bind_toymc(m)`；`PhaseSpaceSource` 未绑 trampoline
    （Python 暂不支持自定义 source 子类）；第一版 source/sampler/ToyMC 非线程安全。
  - **Phase 4（G4）Objective / LikelihoodTerm**：新增 `include/fit/Objective.h`/`src/fit/Objective.cu`
    （`ObjectiveEvalContext`、`LikelihoodTerm`、`ModelObjectiveBackend`、`NLLTerm`、
    `QuadraticPenaltyTerm`、`GaussianConstraintTerm`、`ObjectiveEvaluation`、`Objective`）；参数布局
    `[model params (2*nVector+nTheta) | nuisance params]`；完整 `paramNames`（`Re/Im` 展开+θ+
    nuisance；**初版隐含逐耦合交错，turn-17 已修正为 `[全部 Re | 全部 Im | θ]`，见顶部条目**）；
    term 增删/替换/`clearTerms`/自动去重；`value` 可微；`gradient`/`hessian` 解析/
    后端；无 term 显式报错；`include_nll`；`Objective` 不 include/引用模型/求值层，不暴露振幅
    导数（`∂A/∂θ` 仍在 `AmplitudeRuntime` 内部 API；`AmpEvaluator` 公共窄接口不变）。
  - **Analysis 后端与拟合器集成**：新增 `include/app/AnalysisObjective.h`/`src/app/AnalysisObjective.cu`
    （`AnalysisModelBackend` 直接调 `getNLL`/autograd/`getHessian`；不重建 runtime/model；不缓存
    全局 Objective；`Analysis.h` 未改；`analysis_get_objective` 绑定为 `analysis.getObjective`，
    另有 `ctpwa.Objective(analysis, nuisance_names=[], include_nll=True)`）；新增
    `src/app/ObjectiveBindings.cu`（`bind_objective`，含 nvcc/pybind11 factory 兼容 `__init__`；
    `gradient`/`hessian`/`valueAndGrad`/`evaluate` 释放 GIL）；`example/fit.py` 的
    `UnifiedPWAOptimizer(..., objective=None)` 默认 `analysis.getObjective()`、支持注入、旧对象
    退回 `_LegacyAnalysisObjective`，目标 value/gradient/Hessian 全部经 `self.objective`
    （`reparam`/`lbfgs`/`projected`/polish/`--ff-only`；AST 静态守护）；`amp_lambda` 等拟合层项
    保留；带 nuisance 的 Objective 在构造期显式 `ValueError`（nuisance/profile 拟合留 F1）。
  - **测试**：新增 `tests/test_phase3_toymc.py`（19 tests）、`tests/test_phase4_objective.py`
    （12）、`tests/test_phase4_fit_driver.py`（11）；扩展 `tests/cpu_backend/test_rejection_sampler.cpp`
    （6–9 组）；`scripts/run_tests_gpu.sh` 新增第 13 批 **Phase 3/4 ToyMC/Objective**。
  - **验证（最终）**：最终 CPU 构建 15:19 `_cpu.so`（`build/p34_cpu_build5.log` RC=0，
    `build_time=2026-12-19T07:18:32Z`，构建时工作树=`739340e` 内容；15:07 `p34_cpu_build4.log`
    为中间构建）；CUDA 构建 15:17 `_cuda.so` **RC=0**（`build/p34_cuda_build1.log`，27,603,120 B，
    `build_time=2026-12-19T07:13:27Z`）；Phase 3 专项 **19 passed / 88.72 s**
    （`build/p34_phase3_test2.log`，编辑前构建归档）、Phase 4 专项 **23 passed / 8.62 s**
    （`build/p34_phase4_test2.log`；修复测试后 CPU 23/8.42 s、GPU 重跑 23/34.35 s）；**C++ host
    `bash tests/cpu_backend/build_and_run.sh` RC=0**（`build/p34_cpp_host.log`：`test_rejection_sampler`
    扩展 legacy 5 组 + `base_weights`/Imax/trials 4 组通过、`test_fit_execution_plan` all passed、
    `test_fit_workspace_bytes` 142 checks、`test_model_host_only` 11975/0、`test_phsp_chunk` 26、
    `test_result_writer`/`test_event_counts`/`test_output_window`/`test_decay_desc`/
    `test_perm_topology`/`test_backend`/`test_dev_buffer` 全过；C++ Objective 专项未入库，Objective
    走 Python 测试）；**最终 CPU 全量（最终测试文件）`build/p34_cpu_full_final2.log` → 883
    passed / 0 failed / 63 skipped / 1 xfailed（709.90 s / 11:49；`CPU_FULL_RC=0`；较 Phase 2C
    v2.2 841/0/63/0 为 +42 passed = Phase 3 19 + Phase 4 23，skip/xfail 不变）**；首次干净全量
    `build/p34_cpu_full_final.log`（781.52 s / 13:01，含修复前 Phase 4 测试）亦 883/0/63/1；
    15:07 并发环境 3 个 `test_cpu_numerics` F 日志已废弃；**GPU 13 批（CUDA build 15:17，RTX 5060）**：
    `p34_gpu_part1.log` M1 基线/状态 92/1skip、Phase2C 33、M2 运行期 135、M2 状态/写结果 58；
    `p34_gpu_part2.log` Phase 4 重跑 23、数值核心 48+1xfail、精度档 12+2skip、份额/矩阵/写出
    45+3skip、模型/约束 38、插值/嵌套 5、phsp/干涉 22；`p34_gpu_part3.log` 端到端/其它
    99+4skip、M1 模型/计划 229；`p34_phase3_gpu.log` Phase 3 **19 passed / 269.39 s**；
    **等效 858 passed / 10 skipped / 1 xfailed，实际执行累计 881/10/1**；**新批“Phase 3/4
    ToyMC/Objective”整批单会话重跑 42 passed / 285.56 s（4:45），rc=0**
    （`build/p34_gpu_p34_batch.log`）；同文件第二段 `test_p2c_allocation_audit.py` GPU
    **5 skipped**（CPU-only 审计，rc=0；若计入则 858/15/1，与 v2.2 12 批 816/15/1 口径可比）；
    GPU 兼容小批 37 passed/4 skipped
    （`p34_phase3_gpu_compat.log`）与 17 passed（`p34_phase3_gpu_mc_compat2.log`）；**GPU golden
    4 配置 CHECK OK**（`p34_gpu_evidence2.log`）、**GPU fingerprint 7/7 一致 0 坏点**
    （nll ≤6.821e-13、grad ≤3.638e-12、hess ≤8.768e-10；`p34_gpu_fp2.json`）、**CPU A/B PASS
    （expected differences only，42.4 s；`p34_ab.log`；fresh `build/ab_m1_artifacts/`；tracked
    `tests/baselines/ab_m1/` 已恢复旧基线）**；**Phase 4 兼容 49 passed / 7 skipped（92.32 s）、
    扩展 185 passed / 1 skipped / 1 xfailed（155.54 s）**；**NLL 逐位相同、Hessian 逐位相同、
    grad 最大差 6.4e-12**（另一次 7.96e-13）；C++ `Objective.gradient` vs Python AD 最大差
    1.73e-11；ROOT `writeResult` 键/干涉矩阵/`integrals` 前后一致。Phase 4 GPU 首跑 2 failed 为
    测试侧问题（`idx_t` 设备 + FD 步长/GPU 容差；`test_phase4_objective.py` 15:32 修复，非
    Objective 解析梯度错误）。
  - **最终状态**：全部最终证据已归档；无待确认项。文档提交紧随代码 `739340e`（文档归档见
    `doc/architecture-m2-phase3-4-notes.md`）。
  - **残余边界**：Python 自定义 `PhaseSpaceSource`/`LikelihoodTerm`/`ModelObjectiveBackend` 子类
    不支持（无 trampoline）；TGen 全局 `gRandom` 单线程、≤18 末态；GENBOD flat 高末态显式报错；
    nuisance/profile 拟合留 F1；`fit.py` 非目标接口仍用 `analysis`；`Objective` 对 analysis 非
    owning（**turn-17：C++ 仍非 owning，Python 由 `keep_alive` 持住 analysis**）；
    `analysis.generateMC` 仍要求 params 在后端设备（独立 ToyMC 接受 CPU/后端设备 params）；
    **真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job 1216779/1231296；全量
    888/65/1/0、parity/results PASS，见顶部多卡条目）**；大样本 G0/原生 float `.so`/CUDA alloc
    ledger/`test_memory_monitor`/GPU benchmark/GPU A-B 沿用 Phase 2C 残余。**G3/G4 状态：实现已
    完成，最终证据已归档；正式签收待维护者**；
    本条目不代签。
- **Phase 2C 复审加固 v2.2：turn-12 两项阻断修复（2026-12-19 晚；session-69ecb397 turn 12；代码/测试提交 `c807d73`）**：
  **复审 2 阻断点已实现并附独立 AllocLedger 审计（待重审/签收）；正式签收待维护者/剩余硬件门禁**（不写成
  “已签收”；不改写 M2 初版 Phase 2A/2B 结论；v2.1 归档见下方条目）：
  - **阻断① `batch_ctx` 计划外分配**：fit runtime 取消无条件建 `batch_ctx`，改**懒建**
    （`Runtime.cu::ensure_batch_ctx`；首次 batch API 才建；非 fit runtime 仍立即建）；fit batch API
    按计划 `batch_api_max_events`（=`max_g(batch_a_events_gpu)`；eff2=10000；若 fit
    `RuntimeSpec.batch_size>0` 则 `min(cap,batch_size)`）自动分块（`intensity`/`evaluate`；
    N=20000→10000+10000、15000→10000+5000 逐事件等价；`lastPlan`/`amp_ptrs`=最后一块；
    `generateMC` 经 `getIntensity` 懒建/分块并在末尾 `refreshMemoryLedger`）；新增
    `AmplitudeRuntime::fitBatchApiCachePeakBytesPerGpu()`（仅 device0：ampcalc 持久峰值 + Σ SL
    主表峰值 + Σ cas aux + max SL scratch + Impl A/workspace/intensity 输出容量高水位）；
    `AnalysisMethods::refreshMemoryLedger` 记录第 19 region **`batch_api_cache`**（未建/非 fit/
    device>0 记 0；懒建前 0；g0 实际≤plan）；`main.cu`/`fitPlanDict`/`_fit_plan()` 绑定
    `batchApiMaxEvents` 与 8 项 `batchApi*` 字段（共 9 个 `batch_api_*` 字段）。
  - **19 regions（18→19）**：顺序 `resident_a, sl_table_peak, sl_table_aux, sl_scratch_peak,
    runtime_cache, nll_workspace, hessian_workspace, hessian_transient, output_workspace,
    output_full, batch_a, scan_workspace, scan_runtime_cache, batch_api_cache, gram,
    gram_double, gram_workspace, input_weights, theta`；**仅 `resident_a` exact**，其余 budget；
    `batch_api_cache` 位于 `scan_runtime_cache` 后、`gram` 前、**仅 device0 非零**（8 项
    breakdown：ampcalc/SL peak/SL aux/SL scratch/A/workspace/output/cache；N=
    `batch_api_max_events`）；`validate`/预检 total/`MemoryLedger` 19 行/`_fit_plan()` 全覆盖；
    init 后每卡 19 行全记录（未用路径 0）。
  - **阻断② `AmpCasDecay::getAmps` 瞬态 5 分配**：`getAmps` 改为**纯 kernel 发射**新签名
    （持久 `d_resonances`/`d_all_params`/`d_all_channels`/`d_amp_offsets`/`d_event_offsets`/
    `num_offsets`；函数体无 `cudaMalloc/cudaFree/cudaMemcpy`；旧 `Resonance` 重载删除）；
    `AmpCalc::computeBlockAmplitudes` 复用 `ResBlock` 持久 block metadata + 持久 offset cache，
    `AmpCalc::ensureAmpOffsets` 按内容缓存上传/复用 `d_ev_off_cache_`/`d_amp_off_cache_`
    （内容不变不重传；扩容才重分配；失败显式抛错；计入
    `persistentCacheBreakdownPerGpu().offset_cache`）；Runtime `run_chains_blocks` 与 batch
    `evaluate_single` 统一走 `computeBlockAmplitudes` 并校验 `blockCas`。
    `ampcalc_cache_for_gpu` 中 offset cache 从 `n_theta>0` 移出**始终计入**（`n_theta==0`
    也计入；free_phsp 3→2 样本布局在 `runtimeCache`/`scanAmpcalc`/`scanRuntimeCache`/
    `batchApiAmpcalc`/`batchApiCache` 上各精确 +8B）。
  - **独立 AllocLedger 审计**：`include/device/AllocLedger.h`/`src/device/AllocLedger.cu`
    升级为**指针→字节 map**，新增 `live_bytes`/`peak_live_bytes`（保留 `live_count`/
    `alloc_bytes`/`total_allocs`/`total_frees`）；CPU 后端 `Backend.cpp` 的
    `ctpwa::alloc/dealloc` 真实逐指针记账（所有 `DevBuffer`/`MultiGpuStorage`/CPU shim）；
    CUDA 仅 `CTPWA_ALLOC_LEDGER=1` 构建经 wrapper 记账（默认不跟踪）；未知/reset 前指针 free
    忽略不产生负值、线程安全、关闭快路径零锁；`analysis._alloc_ledger(enable)` 返回
    `enabled/live_count/live_bytes/peak_live_bytes/alloc_bytes/total_allocs/total_frees`；
    `tests/test_p2c_allocation_audit.py`（CPU-only，GPU skip，5 tests）独立实测：
    init eff2 peak=16,999,980 ≤ plan.totalBytes=75,059,080（release live=0）；getHessian
    3,440,128 ≤ 3,445,008（allocs 67/67，live=(6,96B)）；getFitFractions 15,840,216 ≤
    22,321,620（allocs 63→55，上界 58；live=(11,5,280,160B)）；getIntensity(20000)
    14,480,184 ≤ 20,882,100（ledger actual=18,697,096；allocs 36/34；release live=0）；
    custom_p17+phsp_truth+TRUTH_BATCH=777 1,156,496 ≤ 18,137,192（allocs ~484→419，上界 450；
    live=(7,367,904B)）。口径=稳定 live 集+计划上界+alloc 有界（不要求调用期 live==0：既有
    computeSLAmps/invalidateBatchCaches/precomputeJacobian free+realloc）。
  - **新增/更新测试**：`test_p2c_hardening.py` 17 tests（+6：getAmps 静态收口、offset 始终
    计入 8B、batch API 懒建/账本、分块等价+generateMC、eff2 TRUTH=777 三上下文共存与 19-region
    verify、custom_p17 大 aux+尾批）；`test_p2c_execution_plan.py` 16；新增
    `test_p2c_allocation_audit.py` 5；`test_m2_boundaries.py` 19；`test_device_leak.py` 9
    （helper 异常用例显式传正定 H 避开既有 precomputeJacobian realloc）；`test_m2_write_interf.py`
    14（2 个失败注入用例改 delta 模式：调用前→后 live 相同；helper 用例显式 H）；
    `tests/cpu_backend/test_fit_execution_plan.cpp` 19 regions/batch_api/2-3 卡/19 行 ledger；
    `test_fit_workspace_bytes.cpp` **142 checks**（+`[7] getAmps zero-transient/
    computeBlockAmplitudes contract`）；`test_backend.cpp` **+`[11] AllocLedger live_bytes/
    peak_live_bytes`**；`test_phsp_chunk.cpp` 26；`test_runtime_boundaries.py`/
    `test_runtime_evaluator.py` 适配 19 regions/新字段。
  - **验证（已确认）**：CPU build7 `_cpu.so` `b1d3f1a-dirty / 2026-12-19T05:07:44Z`
    （`build/p2c_cpu_build7.log` RC=0）；**CPU 全量 v2.2 `build/p2c_v22_cpu_full.log` → 841
    passed / 0 failed / 63 skipped / 0 errors（`CPU_FULL_RC=0`；较 v2.1 830 +11）**；定向
    `p2c_v22_run1.log` 52 passed/60.31 s（组合）、`test_p2c_allocation_audit` 5 passed/11.51 s、
    `test_device_leak` 9/15.86 s、`cpu_numerics` 15/26.20 s、runtime 5 文件 135/87.44 s、
    m2_write_interf 14、m2_boundaries 19 等全过；C++ 纯 host `build/p2c_v22_cpp_host.log`
    **rc=0**（`test_backend` ALL PASSED、`test_fit_execution_plan` all passed、
    `test_fit_workspace_bytes` 142 checks、`test_phsp_chunk` 26、`test_model_host_only`
    11975/0 含 34 golden、`test_analysis_state` 611 checks）；**CUDA build7 RC=0**（24/24；
    `build/p2c_cuda_build7.log`；`_cuda.so` `b1d3f1a-dirty / 2026-12-19T05:20:06Z`，13:30）；
    **GPU v2.2 门禁（最终）**：**唯一 12 批等效 816 passed / 15 skipped / 1 xfailed**（v2.1
    810/10/1；+6 hardening、+5 audit skip）；**实际执行累计 844 passed / 19 skipped /
    1 xfailed**（part3 与 part4 端到端批重复跑 MC/amp 28+4，均通过；全部批次 RC=0），见
    `p2c_v22_gpu_part1.log`–`part4.log`；**GPU golden** 4 配置 CHECK OK、**GPU fingerprint**
    7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤3.638e-12、hess ≤5.311e-10）；**GPU 实际峰值**
    （hybrid floatAmps=True）4 配置 actual≤planned（eff2 `batch_api_cache` 19,177,096≤
    21,362,100；free_phsp 15,976,216≤16,880,676；chunk maxdiff 0.0；ledger verify 全过；
    GPU `batch_api_cache` 仅 device0 非零），见 `p2c_v22_gpu_evidence.log`/`p2c_v22_gpu_fp.json`；
    **CPU A/B v2.2**：`build/p2c_v22_ab.log` overall PASS（expected differences only），
    45.9 s（parent `b901672` vs head `b1d3f1a-dirty`）；fresh 捕获/指纹在
    `build/ab_m1_artifacts/`；tracked `tests/baselines/ab_m1/` 旧基线未改。
  - **PENDING（未跑/残余）**：**真实多卡/集群已由 2×A100-40GB 验证归档（2026-12-20，job
    1216779/1231296；见顶部多卡条目）**；`test_memory_monitor`（~40GB）；原生 float `.so`；
    CUDA alloc ledger 构建（默认 CUDA 不跟踪 cudaMalloc，独立审计仅 CPU）；GPU benchmark
    未重跑（旧 `benchmark_baseline_gpu_sm120.json` 保持旧 captured 值）；GPU A/B 未单独跑；
    `tests/baselines/ab_m1/` tracked 旧基线未同步。
  - **残余边界**：**真实多卡已由 2×A100-40GB 验证（2026-12-20；job 1216779/1231296；全量
    888/65/1/0、parity/results PASS）**；此前三上下文共存仅 CPU 单卡 + fake 2/3 卡计划的限制
    已由真实 2 卡全量 + parity/results 覆盖（`batch_api_cache` 仅 device0 按设计）；`computeUnifiedHessian`/
    `reorderVVBlockInterleavedToGrouped` 内部裸 cudaMalloc 保留（chunk/峰值入计划/报告）；
    `JITCustom` 静态自门控保留（JIT 未入账；构造前 `CTPWA_JIT=1` fail-fast）；CPU OMP>1
    `getFitFractions` ~1e-12 漂移（既有 ComputeBF atomicAdd；OMP=1 逐位一致；测试容差放宽）；
    计划上界保守（`batch_api_max_events` 取 batch_a 上界；offset 尺寸取 layout 长度 ≥2，实际
    batch API offsets=2）；AllocLedger 仅 CPU 真实台账（torch 不计；调用期 live 不要求 0；
    旧→新 alloc 对照部分为预计）。**G2C 状态：复审 2 阻断点已实现并附独立审计（待重审/签收）；
    正式签收待维护者/剩余硬件门禁**；本条目与文档不代签，不写成“G2C 已签收”或“Phase 2
    全部完成”。
- **Phase 2C 复审加固（G2C v2.1；2026-12-19；session-69ecb397 复审意见；代码/测试提交 `6526b85`；已归档；18 regions；v2.2 见上方条目）**：
  **复审意见已实现并附证据，正式签收待维护者/剩余硬件门禁**（不写成“已签收”；不改写 M2
  初版 Phase 2A/2B 结论）：
  - **G2B helper 内部 RAII**：`include/app/AppSupport.h` 新增 `DeviceMomentaList`，每次
    `cudaMalloc` 成功后立即登记所有权（再做故障注入/拷贝），异常由局部析构释放；
    `convertToLorentzVectors` 返回该 RAII 容器并按计划 `output_momenta_bytes` 做布局交叉校验；
    `ResultBuilder.cu` 直方图后 `reset`。新增故障注入 `CTPWA_TEST_FAIL_MOMENTA_HELPER=
    after_alloc` 与 `tests/test_device_leak.py::test_write_result_helper_exception_frees_partial_momenta`
    （`_alloc_ledger` live=0）。
  - **3.1 写出/Gram/Hessian 全部计划化（chunk 唯一来源）**：新增纯 host
    `include/output/WriteMemoryPlan.h`；`output_full` region 覆盖 ResultBuilder 全量
    final/partial/四动量、writeInterfResult 全量 total/partial/interf/上转 + misc，按计划
    字节分配、交叉校验布局、实测峰值写回 `output_full_peak_bytes_`；`PhspGram*` 删除
    `query_device_memory`/`free/8` 运行期收窄与裸分配，chunk 只来自计划、工作缓冲改
    `DevBuffer`/RAII、三入口回报 `gram_workspace` 峰值（`include/fit/PhspChunk.h` 固化口径，
    `test_phsp_chunk.cpp` 26 checks）；Hessian chunk 由冻结 `ExecutionPolicy`/ctx 驱动
    （`ComputeHessian.cu` 删除 `free_mem/4` chunk 计算，`HessianContrib.cu` chunk 参数化 +
    RAII，`Full/CouplingHessian` 汇总 vv/peer/segment/unified/remote/weights 瞬态峰值到
    `hessian_transient`；`AmpGen::computeUnifiedHessian` 用冻结窗口并回报峰值，内部裸
    cudaMalloc 保留但 chunk/峰值已入计划与报告；极端 P 由 `P²*8` 封口）。
  - **3.2 单 scan context + 峰值入账**：`AmplitudeRuntime` fit runtime 只保留唯一 `scan_ctx`
    （懒建、`cap=fit_n_gpus`，所有尾批复用；去掉按 active-GPU 数多份缓存），新增 6 个
    `fitScan*BytesPerGpu()`；`scan_runtime_cache` 按唯一上下文重算并给 breakdown
    （ampcalc/SL peak/aux/scratch，`scan_reduce_scratch` 子集）；`scan_workspace` =
    `BatchIntegrals` workspace（`DevBuffer` RAII + `workspace_peak_bytes`）+ primary
    `theta_dev`；`refreshMemoryLedger` 记录 `scan_workspace`/`scan_runtime_cache`。
  - **3.3 ExecutionPolicy 冻结**：新增纯 host `include/runtime/ExecutionPolicy.h`
    （`jit`/`prop6`/`kin`/`static_factors`/`keep_slamp`/`ad`/`lift`/`lift_grad`/`bwr_spec`/
    `hess_fast`/`sl_batch_bytes`/`hessian_segment_chunk_events`/`hessian_unified_chunk_events`）；
    `buildFitExecutionPlan` 入口一次冻结 env，`RuntimeContext` 在 `addBlock` 前
    `applyExecutionPolicy`、cas 构造后 `setSlBatchBytes`；`AmpGen.cu` 执行路径改成员不再
    getenv；Hessian chunk/fast 由 ctx 冻结值驱动；`keep_slamp` 仅 env-only、trans 关闭逐 JP
    早释放、`var_equal`-only early 保持旧行为；构造后改 env 不再影响计划/执行（构造前
    `CTPWA_JIT=1` 仍 fail-fast）。
  - **3.4 多卡 reduce scratch + SKIP 语义**：`runtime_cache`/`nll_workspace`/
    `scan_runtime_cache`/`gram_workspace`/`hessian_transient` 计入多卡 reduce scratch 与
    peer/remote 缓冲（AmpCalc `n_theta*8`；NLL `3*na*cpx` reduce scratch + primary 专属项；
    Gram peer resident `nAmp²*16`/stream `2*nAmp²*16`；Hessian peer/remote）；`DeviceManager::
    CapacityResult` 增 `capacity_known`/`skip_allowed` 与 `capacity_skip_allowed()`；
    `Initialize.cu` 仅 `skip_requested && capacity_known && skip_allowed &&
    capacity_skip_allowed(cap)` 时放行，查询失败/未知/设备不可用或缺失显式抛错且提示 SKIP
    不能绕过 query failure。
  - **18 regions 与账本**：region 由初版 15 扩为 18（新增 `hessian_transient`/`output_full`/
    `gram_workspace`）；`scan_workspace`/`scan_runtime_cache` 由未记录改为实际峰值入账；
    **仅 `resident_a` 仍为 exact**；init 后 18 项全记录（未用路径记 0，`0<=budget`）；
    `MemoryLedger::verify()` 语义保持（exact `==`、budget `<=`、未记录 budget 跳过）；
    `_fit_plan()` 镜像 policy 与新字段/breakdown（内部/不稳定）。
  - **新增/更新测试**：`tests/test_p2c_hardening.py`（11 tests：peak/18-region wiring、
    BatchIntegrals RAII、SKIP 静态、新字段镜像、init 18 区域、eff2 WR=500 `output_full`、
    free_phsp 流式峰值、TRUTH 777/1333 尾批、构造后 env 冻结、构造前 JIT fail-fast、SKIP
    行为）；`test_p2c_execution_plan.py` 扩为 16 tests；`test_m2_write_interf.py` 增
    output_full 计划/峰值项（共 14）；`test_m2_boundaries.py` 第 19 项；`test_device_leak.py`
    G2B helper 异常测试（共 9）；`tests/cpu_backend/test_fit_execution_plan.cpp` 扩 18 regions/
    2-3 卡公式/skip fake；`test_fit_workspace_bytes.cpp` 109 checks（Hessian transient helpers）；
    `test_phsp_chunk.cpp` 26 checks。
  - **验证（已确认）**：build6（`_cpu.so` `b769b71-dirty / 2026-12-19T03:04:09Z`）与 build5
    CPU 全量均为 **830 passed / 0 failed / 63 skipped / 0 errors**（build6 最终
    `build/p2c_cpu_full_final.log`，`CPU_FULL_RC=0`；build5
    `build/p2c_cpu_full_after_hardening.log`）；build6（11:02 `+P²*8`/`AnalysisWrite`
    设备切换小修后重建）定向 **27 passed / 60.93 s**（`build/p2c_final_run3.log`）；C++ 纯 host
    `build/p2c_cpp_host_final.log` **rc=0**（`test_fit_execution_plan` all passed、
    `test_fit_workspace_bytes` 109 checks、`test_phsp_chunk` 26 checks、
    `test_model_host_only` 11975/0 含 34 golden、`test_backend` ALL PASSED）；CPU A/B
    **PASS（expected differences only）**（`build/p2c_ab_final.log`，parent `b901672` vs
    head `b769b71-dirty`，82.6 s；7/7 fingerprint ok、0 坏点、static/ROOT 仅预期差异；fresh
    产物 `build/ab_m1_artifacts/`；`tests/baselines/ab_m1/` tracked 旧基线未改）；cache2 扫
    61 个可用 configs（a≤60,P≤25；
    `custom_p17` 按 16-param cap 预期拒绝）Hessian 0 超限；**CUDA build6 RC=0**
    （`build/p2c_cuda_build6.log`，`_cuda.so` `b769b71-dirty / 2026-12-19T03:04:53Z`，11:15），
    **GPU 12 批合计 810 passed / 10 skipped / 1 xfailed**（初版 794/10/1；批次 1–8 见
    `build/p2c_gpu_full_final.log`：48+1xfail、12+2skip、45+3skip、38、5、22、99+4skip、
    229；`run_tests_gpu.sh` 单次 30min 上限在 Phase 2C 批开始后 SIGTERM，剩余 4 批单独重跑：
    Phase 2C `build/p2c_gpu_phase2c.log` **27 passed / 172.24 s**、M1 基线/状态 92+1skip、
    M2 运行期 135、M2 状态/写结果 58，见 `build/p2c_gpu_remaining_final.log`）；
    **GPU golden** 4 配置 CHECK OK（`p2c_gpu_golden_final.log`）、**GPU fingerprint**
    7/7 一致 0 坏点（nll ≤4.547e-13、grad ≤2.728e-12、hess ≤2.037e-10；
    `p2c_gpu_fingerprint_cmp_final.log`、`p2c_gpu_fp_final.json`）；**GPU hybrid 实际峰值**
    4 配置 actual≤planned、verify 通过、0 超限（`p2c_gpu_peak_evidence2.log`/
    `p2c_gpu_peak_evidence.log`；simple `hessian_transient` 2,480,168/2,484,392；with_trans
    7,762,240/7,766,720、interf `output_full` 4,640,228/4,640,380；eff2 4,400,592/4,405,008；
    free_phsp 344,416/356,672、`gram_workspace` 2,880,256/2,880,256）。**PENDING（未跑/未重跑）**：
    本轮 GPU benchmark 未重跑（旧 `tests/baselines/benchmark_baseline_gpu_sm120.json` 保持旧
    captured 值）、GPU A/B 未单独跑（A/B 为 CPU clean-parent）；**真实多卡/集群已由 2×A100-40GB
    验证（2026-12-20，job 1216779/1231296；见顶部多卡条目）**；大样本 G0、原生 float `.so`、
    CUDA alloc ledger、`test_memory_monitor` 仍未跑；GPU 脚本外个别文件由 CPU 门禁覆盖；
    `tests/baselines/ab_m1/` tracked 旧基线保持未改（是否同步由 lead 后续处理）。
  - **兼容性/行为变化（有意）**：region 15→18；`scan_*` 由未记录改为 0/峰值记录（未用路径
    0）；`CTPWA_HESS_CHUNK`/`CTPWA_UH_CHUNK`/`CTPWA_SL_BATCH_MB`/JIT/NO_* 等执行开关在计划
    构建期冻结；`CTPWA_SKIP_MEM_CHECK` 更严格（仅已知容量不足可跳过，query failure/未知
    不可绕过）；`OutputWorkspace.cu` 旧 `writeResultWindowEvents` 改为 legacy 静态算术（不查
    空闲显存，仍兼容旧单测）；`keep_slamp` 仅 env-only，trans 关闭逐 JP 早释放而
    `var_equal`-only early 保持旧行为。详见 `doc/architecture-m2-phase2c-notes.md` §9 与
    `doc/architecture-m2-phase2c-hardening.md`。
  - **残余边界**：**真实多卡/集群已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296；全量
    888/65/1/0、parity/results PASS）**；此前多卡仅纯 host fake 2/3 卡公式/placement，已补真实
    多卡全量 + parity/results（单卡 GPU hybrid 4 配置 actual≤planned 保留）；本轮 GPU benchmark
    未重跑、GPU A/B 未单独跑；
    `computeUnifiedHessian`/`reorderVVBlockInterleavedToGrouped` 内部裸
    cudaMalloc 保留（chunk/峰值已入计划/报告）；`JITCustom` 静态自门控保留（JIT 未入账；
    构造前 `CTPWA_JIT=1` fail-fast）；CPU OMP>1 `getFitFractions` 重复调用 ~1e-12 漂移来自
    既有 ComputeBF atomicAdd（`OMP=1` 逐位一致；测试容差放宽）；GPU alloc ledger 默认未开；
    计划上界保守。**G2C 状态：复审意见已实现并附证据，正式签收待维护者/剩余硬件门禁**；
    本条目与文档不代签，不写成“G2C 已签收”或“Phase 2 全部完成”。
- **Phase 2C（G2C）：Fit/Resident ExecutionPlan、完整内存账本、B3 与 Backend 原语（2026-12-19；
  初版 `ae56cd1`；实现 + CPU/纯 host + 单卡 GPU 门禁 + A-B + benchmark 已通过/归档；
  v2.1 复审加固见上方条目；正式签收待维护者）**：
  - **RuntimeSpec v2 与场景解析**：`RuntimeSpec` 新增 `mode`（`batch`/`fit_resident`/`toymc`）、
    `streaming`、可选 `RuntimeEventLayout`（仅 C++ 内部；Python 只读 `hasEventLayout`）；
    去掉 `batch_mode` 字段并保留 `batchMode` 兼容属性（= `mode != fit_resident`）；
    `resolveRuntimeSpec` 合并原 `resolve_fit_runtime_spec`：Batch/ToyMC 仅单设备且拒绝 double
    `.so` 全 float 档，FitResident 允许 `n_gpus>=1`/`device∈[0,n_gpus)`/全 float 档；非法
    mode/backend/precision/设备范围显式抛错，不静默 fallback。
  - **Fit/Resident 计划（`ExecutionPlan.cu` 唯一来源）**：新增 `RegionBudget`、
    `GpuMemoryPlan`、`FitExecutionPlan`（初版 15 regions；v2.1 复审加固扩展为 18，见上方条目；
    初版含：`resident_a`、`sl_table_peak`、
    `sl_table_aux`、`sl_scratch_peak`、`runtime_cache`、`nll_workspace`、
    `hessian_workspace`、`output_workspace`、`batch_a`、`scan_workspace`、
    `scan_runtime_cache`、`gram`、`gram_double`、`input_weights`、`theta`）、
    `buildFitExecutionPlan`、`FitExecutionPlan::validate()`、`splitEventsAcrossGpus`、
    `makeRuntimeEventLayout`；**唯一 exact region 为 `resident_a`**，其余为 budget 上界；
    Batch/ToyMC 与 FitResident 计划可分别构建；分块（`write_result_batch_events`/
    `phsp_gram_batch_events`/`phsp_stream_batch_events`/`batch_scan_events`）与放置
    （`primary_device`/`gram_device`）全部由计划给出，**不查空闲显存**；`batch_scan_events`
    默认细化为 `min(100000, max(1, 已知样本总事件数))`（`CTPWA_TRUTH_BATCH` 优先），避免小样本
    预算虚高；Fit 计划任一 GPU `n_resident==0` 显式 fail-fast；`CTPWA_JIT=1`（JIT 未入账）在计划
    构建期显式 fail-fast。`WorkspaceLayout` 三区 256B 对齐布局保持不变（INV-05 延续）。
  - **MemoryLedger 与 plan 消费者**：新增 `include/runtime/MemoryLedger.h`（按 `(device,region)`
    记录 planned/actual；`verify()` 要求 exact 严格相等、budget `actual<=planned`、未记录 budget
    跳过、未记录 exact/未知 region 抛错）与 `include/app/ExecutionPlanApply.h`（header-only：
    `allocateResidentAmplitudes`/`allocateGram`/`allocateBatchAmplitudes` 只消费计划字节并交叉
    校验；`fitPlanDict`/`memoryLedgerDict` 供内部诊断）；新增 `analysis::_fit_plan()`/
    `_memory_ledger()`（**内部/不稳定**）与 `AmplitudeRuntime.hasFitPlan/fitPlan/
    fit*BytesPerGpu`（**内部/不稳定**）；`RuntimeBuilder::makeFitRuntime(const FitExecutionPlan&)`
    保存计划快照。
  - **analysis 全链路迁移**：`Initialize.cu` 重排为 `splitEventsAcrossGpus → EventData →
    RuntimeEventLayout → buildFitExecutionPlan → checkCapacity(plan) → makeFitRuntime(plan) →
    按计划分配 A/Gram → 物化 → adoptCaches → verify`；`refreshMemoryLedger()` 在 initialize 末尾与
    `getNLL`/`getHessian`/`reCalcAmp`/`computeMatrixErrors`/`writeResult`/`writeInterfResult` 后
    记录并 verify；`release()` 清空 plan/ledger/批峰值；写出/流式/批扫描 chunk 全部来自计划
    （`AnalysisWrite`/`ResultBuilder`/`Analysis.h::phspGramBatchEvents`/`BatchIntegrals` 的
    `ctx.batch_size`）；`evaluateBatchStorage` 按计划 `batch_a` 分配并记录峰值；删除
    `include/app/FitAllocationAdapter.h`、`include/device/MemoryLayout.h` 及旧测试
    `tests/cpu_backend/{test_precheck_plan.cpp,test_memory_layout.cpp}`、
    `tests/test_m2_precheck_plan.py`。
  - **B3 与 Backend 原语**：`DeviceInfo::free_memory_known`；Backend 新增
    `query_device_memory`（失败返回 false、不改输出；CPU 用 RAM 信息）、`peer_copy`、
    `peer_reduce_sum`（`PeerElemType`：Double/ComplexDouble/Float/ComplexFloat）；`DeviceManager`
    去除 `MemoryLayout` 依赖，新增 `checkCapacity(FitExecutionPlan)` 与纯 host
    `evaluate_plan_capacity(plan, devices)`：查询失败/`free==0`/不可用/缺失显式 FAIL（消息含
    `(free memory query failed)` 等），**不再回退 `total_memory`**；旧标量 `checkCapacity` 同样
    不再回退；`ctpwaCheckedMalloc`/fit/output 查询点迁移到 `query_device_memory`；
    `MultiGpuStorage` 跨设备路径改用 `peer_copy`（reduce 保持“持久 `reduce_scratch_` + 本地
    add”，不逐次 malloc；**不是**实时走 `peer_reduce_sum`；`peer_reduce_sum` 作为原语保留并由
    `test_backend` 覆盖）；迁移模块无裸 `cudaMemGetInfo`/`cudaMemcpyPeer`。
  - **实际内存报告 API**：`AmpCasDecay`（`DeviceBytesBreakdown`、SL 主表/aux/scratch 峰值、
    `currentDeviceBytesPerGpu` 等）、`AmpCalc`（`CacheBytesBreakdown`、持久缓存
    `total/peak/breakdown`，含 dF/prop6/kin/static/d_T/metadata/JIT）、`FitWorkspace::bytes`、
    `NLLDeviceScratch::bytes`/`NLLPersistentWorkspace::totalBytes/totalBytesPerGpu`、
    `HessianWorkspace::breakdown/peakBytes`、`OutputWorkspace::breakdown/peakBytes`；fit runtime
    逐卡报告；JIT 默认关闭且未入账（`CTPWA_JIT=1` fail-fast）；NLL 的 cuBLAS 句柄不计数。
  - **验证（CPU/纯 host 已确认）**：CPU `_cpu.so` `git_revision=06402a7-dirty`,
    `build_time=2026-12-18T17:51:03Z`；CPU 最终全量 **813 passed, 0 failed, 63 skipped,
    0 errors** + 既有 1 xfailed `test_nll_finite_with_deep_trans`（不计入 passed；
    `build/p2c_cpu_full6.log`，全部测试改动定稿、host 空闲；`test_p2c_execution_plan.py`
    row 15 passed / 29 s；`full5` 新增静态测试前为 812/0/63/0）；CPU slow 1 passed；
    纯 host **11975 checks / 0 failures**；state **611 checks**；
    `test_fit_execution_plan` all passed（9 组）；`test_fit_workspace_bytes` **90 checks**；
    `test_backend` ALL PASSED；golden **CHECK OK: 34 configs match**；
    `tests/cpu_backend/build_and_run.sh` 全量 rc=0；运行时 5 文件 **135 passed**；
    `test_p2c_execution_plan.py` 共 **15 tests**（CPU full6 row 15 passed；新增前 full5 为
    14 passed）；m2 写结果/显存/边界回归（m2_write_interf 11 + free_phsp_matrix 2 +
    device_leak 8 = 21 passed 等）。过程记录：`JOBS=4` 高负载下 `test_cpu_numerics` 曾 1 项
    FD 容差抖动，单跑 15/15 通过，随后 `JOBS=3` 全量 812/0/63/0（full5）与测试最终定稿后
    **813/0/63/0（full6）** 全绿。
  - **验证（单卡 GPU / A-B / benchmark 已确认）**：CUDA 构建
    `CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST=12.0 MAX_JOBS=3 python3 setup.py build_ext
    --inplace`，RC=0；`_cuda.so` `06402a7-dirty / 2026-12-18T18:13:47Z`（backend=cuda,
    precision=double, complex_bytes=16, has_cuda=True）；单卡 GPU 12 批合计 **794 passed,
    10 skipped, 1 xfailed**（约 45.8 min；含 `test_p2c_execution_plan.py` **15 passed**；
    runtime 135、M2 状态/写结果/device_leak 53、M1 模型/计划 229、phsp/干涉 22、写出 45+3skip、
    数值/精度 60+2skip+1xfail、模型 38、interp 5、端到端 99+4skip、baseline 92+1skip、slow 1；
    日志 `build/p2c_gpu_*.log`）；GPU golden 4 配置 CHECK OK；GPU fingerprint 7 配置
    （simple/with_trans/flatte/gs/interp/ident2/ident3）全部一致（nll ≤2.274e-13、
    grad ≤6.366e-12、hess ≤6.403e-10，0 坏点）；GPU benchmark 重跑写回
    `tests/baselines/benchmark_baseline_gpu_sm120.json`（captured `2026-12-18T19:16:18Z`；
    simple/with_trans/eff2/ident4 17.38/34.20/25.01/19.66 s，M2 hotfix 旧值
    19.32/38.79/27.61/21.33 s；单卡小样本，非 G0/多卡）；**M1-M2 A/B（CPU）PASS**
    （parent `b901672` vs head `06402a7-dirty`：fingerprint 7/7、nll Δ0、grad ≤2.819e-11、
    hess ≤2.274e-13；静态 17 配置 expected=57/unexpected=0；ROOT 4/4 逐位一致；
    `build/p2c_ab/out/summary.txt`）。
  - **真实多卡/集群验证（2026-12-20 已归档）**：2×A100-40GB（job 1216779/1231296；`e67e767`+
    `c2a761a`）；全量 pytest **888/65/1/0（1:37:27，B_RC=0；总 954）**、`multigpu_parity`/
    `multigpu_results` PASS（见顶部多卡条目）。
  - **PENDING（仅真正未跑项，不宣称）**：G0 大样本性能基线/GPU benchmark/GPU A-B、原生
    float `.so`、`CTPWA_ALLOC_LEDGER=1` 的 CUDA 构建、`test_memory_monitor`（~40 GB）、统一脚本
    新接入的集群端到端复验；另有 GPU 覆盖边界（`test_cpu_*` CPU-only、GPU 脚本外个别文件未在
    GPU 跑，CPU 已覆盖，不宣称 GPU 全仓无遗漏）。
  - **兼容性/行为变化（有意）**：`CTPWA_WR_BATCH`/`CTPWA_TRUTH_BATCH` 改为 **analysis/
    `buildFitExecutionPlan` 构造期**读取（不再于 `writeResult`/`BatchIntegrals` 调用时动态
    查询；`tests/test_plot_obs.py` 已改分别构造 analysis，`tests/test_m2_write_interf.py` 仅更新
    陈旧 docstring）；写出/phsp Gram chunk 不再查询空闲显存（旧 `writeResultWindowEvents` helper
    保留在 `OutputWorkspace.cu` 供兼容/单测，analysis 不再调用）；`batch_scan_events` 默认
    `min(100000, 已知样本总事件数)`；Fit 计划空 GPU 分片与 `CTPWA_JIT=1` fail-fast；
    `tests/test_m2_boundaries.py`/`test_runtime_boundaries.py`/`test_runtime_evaluator.py` 及
    `scripts/run_tests_gpu.sh`（lead 增 Phase 2C 批）相应更新。
  - **明确未纳入/保留（初版 `ae56cd1` 时点；v2.1 已把 `scan_*` 改为峰值入账并补 18 regions/
    ExecutionPolicy 冻结，见上方条目）**：`scan_workspace`/`scan_runtime_cache` 无实际报告接口
    （初版保持未记录 budget）；`getIntensity`/`generateMC` 独立 batch 上下文不计 fit ledger（仍 1 GPU）；
    AmpCalc JIT 未入账（`CTPWA_JIT=1` fail-fast）；`intensity()` 无条件 `reComputeAmps` 生成 dF
    的性能债仍在（批扫描不建 dF 优化仍未做）。**G2C 实现与 CPU/纯 host/单卡 GPU/A-B/
    benchmark 证据齐备；正式签收由维护者确认（本条目不代签）；**真实多卡/集群已由 2×A100-40GB
    验证（2026-12-20，job 1216779/1231296；全量 888/65/1/0、parity/results PASS）**；G0 仍缺
    大样本性能基线（及 GPU benchmark/GPU A-B），G0/G1/G2A/G2B 签收边界不变，Phase 2 不应说成
    全部完成。** 详见
    `doc/architecture-m2-phase2c-notes.md`。
- **M2 hotfix 与最新独立评审核验（2026-12-18；session-69ecb 在 `50b00aa` 上评审；代码/测试
  提交 `42a9921`，文档/门禁脚本提交紧随其后）**：
  - **G2A INV-01（模型只展开一次）**：`DecayInfo`/`ChainInfo` 构造期唯一展开并保存每 JP 的
    `nodes_per_jp`/`sl_combinations_per_jp`/`resonance_combos_per_jp`（`{tag,name}` 引用）与
    `identical_groups`（`resolvedResonanceCombos` 查表解析）；`ModelHost` 仅 `Info.cu`
    构造期调用（`buildChainNodes` 仅测试/诊断）；`AmpProgram` 只消费 `ChainInfo` 并预计算
    置换拓扑（`sl_combinations`/`perm_index_space`/`perm_maps`/`perm_signs`）；`AmpCasDecay`
    通过 `setSLCombinations`/`setPermTopology` 消费预计算（未设置/索引空间或全同组不一致时
    fallback）；`FitAllocationAdapter::planCasKeep` 改用 `resonance_combos_per_jp` 计数。
    旧的“Info/AmpProgram 共用 ModelHost 推导、计算两遍”表述不再成立。
  - **G2A INV-05（workspace 布局唯一来源）**：`BatchExecutionPlan` 新增
    `WorkspaceLayout{theta_off,v_ext_off,upcast_off,total}` 与 `workspace_layouts_per_gpu`；
    `ExecutionPlan.cu` 唯一计算 workspace offsets/预算（theta|v_ext|upcast 三区，256B 对齐）；
    workspace 预算仅 theta+v_ext+upcast，intensity 输出仍为独立预算；删除 Runtime 第二套
    `make_workspace_layout`/`align_up`/`max` 兜底，runtime 直接消费 plan 的 layouts/bytes/
    offsets；`plan_info_dict` 暴露 `workspaceLayoutsPerGpu`（`thetaOff/vExtOff/upcastOff/total`）。
  - **G2B 写结果异常路径/快照作用域/FitResult 统一**：`writeInterfResult` 设备缓冲全部
    `DevBuffer`/`OutputWorkspace`/`MultiGpuStorage` RAII；`ResultBuilder` 裸 `cudaMalloc`/
    动量列表 RAII 化（`writeResult` 同类风险一并消除）；`writeInterfResult` 的 `FitSnapshot`
    缩为内层计算作用域，结束后才构造 `RootResultWriter`（`writeResult` 同）；`FitResult`
    成为统一 host 载体（`parameters`、`interference_rec/gen`、`have_rec/have_truth`、
    `error_matrices`、`integrals`、`interf_weights`），Writer 新增
    `writeDerivedResults(const FitResult&)` 与 `writeInterfWeights(const FitResult&,
    const SavedWeightInputs&)`（旧 5 参签名删除），只消费 `FitResult`；测试用窄故障注入
    `CTPWA_TEST_FAIL_WRITE_INTERF=<after_buffers|in_stream_chunk|before_writer>`、
    `CTPWA_TEST_FAIL_WRITE_RESULT=<after_buffers|in_gpu_loop|before_release|before_writer>`
    （默认零行为）。
  - **G2B EventData 生命周期令牌**：新增 `EventDataEpoch`（`EventData::Impl` 持 shared_ptr；
    `release()`/move 推进 generation）；`FitSnapshot` 记录弱令牌 + generation，`events()` 在
    解引用前校验（EventData 析构/release/move 后抛 `std::logic_error`，而非 UAF）；`valid()`
    仍只查 state token/epoch（保持既有合同）；C++ state 单测 539→611 checks（含 ASAN 验证）。
  - **API 定位**：稳定公共窄接口是 `AmpEvaluator.intensity`；`AmplitudeRuntime`（含
    `evaluateAmplitudes`/`amplitudeDerivatives`）与 `RuntimeBuilder.makeRuntime` 保留绑定
    供内部隔离测试，但明确标为“内部/不稳定测试 API（非稳定公共接口）”；`Runtime.h`/
    `ExecutionPlan.h`/`main.cu` docstring 同步；`RuntimeSpec`/`BatchExecutionPlan`/
    `WorkspaceLayout` 为内部计划元数据。
  - **验证（2026-12-18 收口；最终门禁通过）**：构建：CPU `_cpu.so` `50b00aa-dirty /
    2026-12-18T11:56:41Z`（本地 19:58；常规 `MAX_JOBS=6`），CUDA `_cuda.so` `50b00aa-dirty /
    2026-12-18T12:42:25Z`（本地 20:43；高负载下 setup.py 后台构建多次被终止，最终改直接 ninja
    25 targets + setup.py link；日志 `build/m2_hotfix_cuda_ninja.log`/`m2_hotfix_cuda_link.log`）；
    先构建后提交，源码树=`42a9921`。纯 host `--pure-host-only` **11975 checks / 0 failures**；
    state **611 checks**；`build_and_run.sh` 全量 rc=0；golden **CHECK OK: 34 configs match**；
    CPU 全量（`JOBS=4`）**794 passed, 63 skipped, 0 failed, 0 errors** + 既有 1 xfailed
    （`test_nll_finite_with_deep_trans`，不计入 passed）；CPU slow 7 配置 1 passed（1:59）；
    2A runtime 5 文件 126 passed；m2-write 4 文件 42 passed/3 skipped；模型/计划 247 passed/
    1 skipped；ROOT A/B 对象/数值逐位一致（除 upstream 并发归约 ~1e-15 噪声）；单卡 GPU
    （去重）**775 passed, 10 skipped, 1 xfailed**（旧 6 批 269/9/1 + M1 模型/计划 234 + M2
    运行期 126 + M2 状态/写结果 45 + `test_device_leak.py` 8 + M1 基线 92/1 + slow 1）；
    post-hotfix M1 回归 PASS（`build/m2_post_hotfix_ab/out`：fingerprint 7/7（NLL Δ0、grad
    ≤1.364e-11、hess ≤2.274e-13）、静态 17 配置 expected=57/unexpected=0、ROOT 4/4 逐位
    一致）；GPU benchmark 重跑覆盖（captured `2026-12-18T13:49:45Z`，cuda `50b00aa-dirty/
    12:42:25Z`，4 配置耗时 19.32/38.79/27.61/21.33 s；仍单卡小样本，非大样本/多卡 Gate）。
  - **GPU b4 / ledger 说明**：8GB 单卡上 b4 七文件同进程复现既有显存压力（`test_interp`/
    `test_nested_resonances` slamp OOM；旧 M2 日志 `build/m2_2b_gpu_old_batch4.log` 也曾整批
    41 passed + 2 errors、rerun 通过），本次拆为 b4a 38 + b4b 5 = 43 passed；`scripts/run_tests_gpu.sh`
    已拆批并注明，**非 hotfix 引入**，建议后续批次拆分/显存隔离。`CTPWA_ALLOC_LEDGER=1` 的
    链接期 wrap 仅用于开发/测试构建，默认 CUDA 构建未开启；故障注入/ledger 用例在 CPU 构建
    （ledger 始终生效）验证 live_count 归零，在 GPU 构建上验证异常恢复/状态一致/不崩溃
    （默认 CUDA 构建上 ledger 断言为平凡通过）；如需 CUDA 侧 ledger 门禁须单独
    `CTPWA_ALLOC_LEDGER=1 CTPWA_BACKEND=cuda` 构建；**不得夸大为“GPU ledger 已验证”**。
  - **明确未修复/保留（M2 hotfix 时点；后继 Phase 2C 已于 2026-12-19 实现，CPU/纯 host +
    单卡 GPU 门禁 + A-B + benchmark 已归档，见上方 Phase 2C 条目；正式签收待维护者；
    **真实多卡已由 2×A100-40GB 验证（2026-12-20，job 1216779/1231296）；大样本等未跑**）**：
    Phase 2C（Fit/Resident
    ExecutionPlan、完整内存账本、删除 `FitAllocationAdapter`、`DeviceManager` 查询失败回退
    `total_memory`、多卡/大样本等）；
    `intensity()` 仍无条件 `reComputeAmps` 生成 dF（功能正确、非 G2A 硬阻断；2C/ToyMC 前
    性能债，建议补 big-batch benchmark）；AmpCalc 内部 SL/dF/kin/static 缓存是否纳入 2A 账本
    需 2C 明确；批扫描不建 dF 优化留 2C。**G2A/G2B 阻断项已修、最终门禁通过；正式签收由
    维护者确认（本条目不代签）；Phase 2 不应说成全部完成。** M1 历史 clean-parent A/B
    归档不变，post-hotfix M1 回归 PASS。
- **M1 复核与底座修复（2026-12-17 夜间 ~ 12-18；代码/测试提交 `364aaaf`，A/B 与证据归档见后续提交）**：
  - **纯 host 模型层**：`CouplingMatrix` 相关 host 结构从 `parameters/Parameters.cuh` 拆到
    `config/CouplingMatrix.h/.cu`；`Resonance.cuh` 去掉未使用的设备头；`slCombinations`
    下沉为 host-only（`config/DecayDesc`）；`Info.cu` 移除对 `AmpGen/AmpCasDecay` 的依赖；
    新增 `config/ModelHost.h/.cu`（host-only Amp2BD/SL/全同组/nSigma 单份实现；M2 hotfix/INV-01
    起生产路径仅 `Info.cu` 构造期调用，`AmpProgram` 改消费 `ChainInfo`，见上方 M2 hotfix 条目）；
    新增纯 host C++ 测试 `tests/cpu_backend/test_model_host_only.cpp` 与
    `tests/test_pure_host_model.py`。→ 关闭 G1 的纯 host 阻断（最终重建后纯 host 5940 checks /
    0 failures；`build_and_run.sh` 全量 rc=0，含 precheck）。
  - **`analysis.setFitMode` 一致化（有意行为变化）**：fit_mode 由构造期 `ParameterPlan`
    固定；同模式为 no-op，不同模式或非法值显式抛 `RuntimeError`；`getFitMode()` 始终返回
    冻结值。此前仅打印 warning 并把 `getFitMode()` 改成不生效的新模式；需要 VSPACE 请用
    `ctpwa.analysis(config, 1)`。
  - **显存预检改用 `ParameterPlan`**：`FitAllocationAdapter` 按 plan 的 blocks/theta/
    ghost/conjugate 判定 early static SL 保留量，`fix_var` 等配置不再保守高估；
    `MemoryLayout` 尺寸公式不变。
  - **`example/config.yml` 的 `K1_1410` 物理确认**：`J^P=1^-`、`[1.414, 0.232]` 为
    K*(1410)-like 态（非 `1^+` K1(1400)）；`K1_1410`/tex “K_1(1410)” 为兼容保留的历史
    命名；恢复定义使 `R_Keta` 链/振幅重新生效（M1 起未知共振态为配置错误 fail-fast）。
  - **A/B 证据与归档**：新增 clean-parent `b901672` vs HEAD 的 A/B 脚本与归档——
    7 配置 fingerprint 全部一致；17 配置静态/打印仅预期差异（B2 theta 修正、`print(3)`
    Theta params 段、`K1_1410` 恢复）；4 配置 `writeResult` ROOT 输出数值逐位相同；
    详见 `doc/architecture-m1-ab.md`、`tests/baselines/ab_m1/`。GPU 单卡小样本 benchmark
    已归档 `tests/baselines/benchmark_baseline_gpu_sm120.json`（`simple`/`with_trans`/`eff2`/
    `ident4`；非大样本/多卡 Gate）；该 JSON 后由 M2 hotfix 构建重跑覆盖为 captured
    `2026-12-18T13:49:45Z` / cuda `50b00aa-dirty / 12:42:25Z`（见上方 M2 hotfix 条目；M1 时
    首次归档值 captured `2026-12-17T17:23:08Z` / `60d3296-dirty` 仅作历史）。
    `benchmark_baseline.py` 的 `multi_gpu_boundary.note` 已按 backend 区分。
  - **最终门禁与签收状态（2026-12-18 收口）**：最终构建 CPU `60d3296-dirty / 16:34:18Z`、
    CUDA `60d3296-dirty / 16:54:56Z`（先构建后提交，源码树=最终提交树）。CPU 全量
    `JOBS=5 scripts/run_tests_parallel.sh` → **781 passed, 63 skipped, 0 failed, 0 errors**
    （另既有 `with_deep_trans` 1 xfailed，不计入 passed）；CPU slow 7 配置 1 passed；
    C++ host：纯 host 5940 checks / 0 failures、state 539 checks、全量 rc=0（含 precheck；最终复跑日志 `build/m1_foundation_build_and_run.log`，无失败）；golden `--check` → 34 configs match；GPU 单卡去重后
    **756 passed, 10 skipped, 1 xfailed**（含 slow 1；不含 slow 755/10/1；M2 历史 717/10/1
    保留）；clean-parent A/B final PASS（unexpected=0）；单卡小样本 GPU benchmark 已归档。
    **G1 阻断项已关闭、验收条件已具备；G0 仍缺大样本性能基线（真实多卡 GPU 门禁已由
    2×A100-40GB 验证归档，2026-12-20，job 1216779/1231296），G0/G1 尚未正式签收（正式签收由
    维护者确认）。** 以上为 M1 底座修复（hotfix 前）的历史
    门禁；M2 hotfix 后最终门禁见上方 M2 hotfix 条目（CPU 794/63/1、纯 host 11975 checks、
    单卡 GPU 775/10/1、post-hotfix M1 A/B PASS）。
  - 文档状态统一：`doc/architecture-m1-notes.md` §7、`doc/architecture-m1-baseline.md`
    （B4 已修、单卡 CUDA 已验；多卡后续已由 2×A100-40GB 验证（2026-12-20，job
    1216779/1231296）、§8.1 xfail/skip 现状、最终门禁表）、
    `ARCHITECTURE_REFACTOR_PLAN.md` 顶部、`doc/architecture-m2-notes.md` §3/§3.5 与
    `doc/architecture-m1-ab.md` §9/§11 同步。
- **模型-运行期架构 M2 / Phase 2B（G2B）**：
  - 新增不可变 `EventData`（四动量/权重所有权/Σw/resident 布局/几何）与 `AnalysisState`
    （θ/A/Gram + epoch/版本/ready；`ensureAmplitudes`/`ensureGram` 两级同步、异常失效恢复）；
    `FitSnapshot` 为调用作用域只读视图（非 owning、weak token、版本检查、不进公共 API/Writer）。
  - `analysis` 改为 `EventData + AnalysisState + 唯一 AmplitudeRuntime`（`RuntimeBuilder::makeFitRuntime`）：
    模型只在 runtime 展开一次，移除 `calculateAmplitudes`/`AmpCasDecay`/`Amp2BD` 二次展开；
    `getIntensity`/`generateMC` 走独立 batch 上下文，不触碰 resident A/Gram/state。
  - 统一状态协议迁移 `getNLL/getHessian/reCalcAmp/writeResult/writeInterfResult/getFitFractions/
    getEfficiency/computeMatrixErrors`：free-θ NLL 只 `ensureAmplitudes`、不重建 Gram；
    `getHessian` 成功后 θ/A/Gram 统一在 params θ（修复 B4 混参）；份额/效率缺省 Hessian 时
    `ensureGram`（修复陈旧 Gram 误差）；写结果在 `FitSnapshot` 作用域内构建 host `FitResult`，
    EventData resident layout 不再被临时改写。
  - `NLLFunction`/`FullHessian` 纯化：删除内部 `reComputeAmps`/`rebuildPhspGram`，由 state 唯一更新；
    新增 `FitAllocationAdapter`（PHASE 2B TEMPORARY，集中既有分配公式，**已由 Phase 2C 删除**）。
  - `writeInterfResult` 保留并标 `[deprecated]`（C++ 注释与 Python docstring/help）。
  - 新增/改写 G2B 测试：`test_state_interleaving.py`（B4 转正、Gram 陈旧回归）、
    `test_m2_state_protocol.py`、`test_m2_write_interf.py`、`test_m2_boundaries.py`、
    `test_fit_state_purity.py`、`tests/cpu_backend/test_analysis_state.cpp`；详见
    `doc/architecture-m2-notes.md` §2。
- **模型-运行期架构 M2 / Phase 2A（G2A）**：
  - 新增独立于数据与 `analysis` 的振幅运行时：`RuntimeBuilder`（`DecayInfo + ParameterPlan` →
    不可变 host `AmpProgram`）、`AmplitudeRuntime`（独占 AmpCalc/AmpCasDecay/A 表/batch workspace）、
    公共 move-only owning `AmpEvaluator`（PImpl，窄接口仅 `intensity`）；不暴露 workspace，
    `RuntimeBuilder` 无单例，每次 `makeRuntime/makeEvaluator` 创建独立 runtime。
  - 新增最小 `RuntimeSpec`/`ResolvedRuntimeSpec`/`BatchExecutionPlan` 与 `resolveRuntimeSpec()`/
    `buildBatchExecutionPlan()`；A 表、强度输出与 workspace 分配按计划字节/偏移；Phase 2A 限
    `device=0, n_gpus=1`、batch 模式；`batch_size` 超限显式报错，空 batch 合法。
  - `AmpGen` 支撑接口：`AmpCasDecay::setNGpuTables()`/`prepareModelIndices()`、
    `AmpCalc::invalidateBatchCaches()`（跨 batch 复用前清 d_dF/d_prop6/d_T/d_kin/d_static 并保留
    blocks/slots/JIT 计划）、`reComputeAmps` 容量不足重分配。
  - Python 绑定：`RuntimeSpec`/`RuntimeBuilder`/`AmpEvaluator`/`AmplitudeRuntime`/
    `AmplitudeDerivativeBlock`；torch.Tensor 与 nested list 均可作为 momenta/params 入参。
  - `DecayInfo` 新增只读 `configParser()/dataOrder()/globalMaxL()` 供宿主构建 runtime。
  - 新增 `tests/test_runtime_{evaluator,isolation,boundaries,core,program}.py`；CPU/GPU 各 121 passed。
  - 详见 `doc/architecture-m2-notes.md` §1（运行期接口、验证与限制）。
- **模型-运行期架构 M1（Phase 0 + Phase 1 / G0 + G1）**：
  - `DecayInfo` 改为不可变 PImpl 静态模型（`shared_ptr<const Plan>`），物理链/共振/JP/SL/
    全同组/nSigma/振幅名与耦合映射只在构造期展开一次；新增 `Profile` 静态计数。
  - 新增 `ParameterizationSpec`（`FREEPARAMS` / `VSPACE`）与 `DecayInfo::parameterPlan(spec)`
    返回不可变 `ParameterPlan`（`CouplingMap` + `ThetaBindings` + 每 block 参数元数据）。
    `analysis` 的参数向量、名字、theta 槽与耦合映射统一从计划读取；VSPACE 只重算耦合映射，
    不重新展开物理模型。
  - 修正 `DecayInfo.resonanceParamNames()` 在 Custom/`fix_var`/`free_var`/`var_equal`/`trans`
    下与实际 `AmpCalc` slots 不一致的问题；`analysis.getParamNames()` 与计划逐项一致。
  - `ConfigParser` 解析/校验分离：显式声明的外部文件（`Resonances` / `Constraints.chains` /
    `chains_exact`）缺失、空或非法，以及结构/类型错误均记录为失败（`isValid()==false` +
    `errors()`），不再只打印 warning 后保留半配置。
  - `ResultBuilder` / `PhspGramBuild` 不再反向 include `Analysis.h`；host helper 与 phsp 流式
    设备 helper 迁到独立 `AppSupport.h` / `PhspStreaming.h`。
  - 新增 Python 公开接口：`DecayInfo.errors()/profile()/parameterPlan()`、
    `ParameterizationSpec`、`ParameterPlan`/`CouplingMap`/`ThetaBindings`/`Profile`，
    以及 `analysis.getDecayInfo()`。
  - 新增 Phase 0 基线 golden/回归测试、配置负例测试、参数一致性测试、边界审计测试与
    `doc/architecture-m1-notes.md` / `doc/architecture-m1-baseline.md`。
- **模块化收尾（第一阶段）**：`HessianWorkspace` 已真正接入
  `analysis::getHessian` 并按容量跨调用复用；`ComputeNLL.cu` 的函数级
  `static` 设备缓存迁入按 analysis 持有的
  `NLLPersistentWorkspace::device_scratch`，随 `analysis::release()` 释放。
  新增 host 端工作区复用测试与 release 后设备分配归零回归。
- **模块化收尾（第二阶段）**：`ChainInfo` / `MemoryLayout` 现在携带真实的
  链×JP `nSigma`（由 `PermTopology` 在模型构建期算出），预检的 SL 表
  峰值计入置换拓扑；`MemoryLayout` 统一给出 momenta/T/权重/梯度/phsp 矩阵
  （含流式 double 矩阵）的字节计算，`DeviceManager::estimate` 全部走该布局，
  旧签名委托到同一实现。
- **模块化收尾（第三阶段）**：`MultiGpuStorage` 增加每卡统一分配、从指针
  广播、按卡归约（`reduce_sum_to`）和字节台账；`AmpGen` 的参数广播与每卡
  梯度缓冲迁移到该容器，梯度归并改为 P2P→`daxpy`（不再逐卡做 D2H/H2D
  往返）；`FullHessian` 的每卡 v 副本也改用广播接口。
- **模块化收尾（第四阶段）**：`NLLPersistentWorkspace` 的 `d_P_part` /
  `d_grad_per_gpu` 迁入 `MultiGpuStorage`（bkg 梯度独立归并，取 -1），
  删除 `d_P_peer` / `d_grad_buf` 两个手工归并缓冲；`CouplingHessian`、
  `FullHessian`、`PhspGram`、`PhspGramBuild`、`AmpGen` 的散落 peer 拷贝
  全部走 `multi_gpu_add_peer` / `reduce_sum_to`，源码里不再有裸
  `cudaMemcpyPeer`（除 `MultiGpuStorage` 内部）。
- **模块化收尾（第五阶段）**：`phspGramPartKernel` 模板化输入振幅类型；
  double `.so` + hybrid float2 A 的 `nA==1` 路径恢复 fused kernel（直接读
  float2，不再先上转再 CGEMM），原生 float/double 路径不变。
- **模块化收尾（第六阶段）**：抽出 `AnalysisContext`（共享状态视图）、
  `ResultBuilder`（writeResult 的逐事件结果/归一化/观测直方图构建）与
  `MatrixIntegrator`（干涉矩阵积分）；`writeResult` 现在只负责参数展开、
  `RootResultWriter` 写出与误差/积分汇总，`AnalysisWrite.cu` 从 1154 行
  降到约 580 行。
- **模块化收尾（第七阶段）**：`generateMC` / `writeMC` 的生成循环下沉到
  `ctpwa::ToyMCContext` / `generateMC` / `writeMC`（`io/ToyMC`），analysis
  只保留兼容包装；`Analysis.h` 去掉对 `RejectionSampler` / `PhaseSpace`
  的直接包含，ToyMC 模块可只凭 `ConfigParser` + intensity 回调运行。

### Fixed

- **无效配置不再生成“有效但空”的 analysis**：`analysis(config)` 对解析/模型校验失败或非法
  `fit_mode` 在构造期抛 `RuntimeError`；`ConfigParser`/`DecayInfo` 可查询具体 `errors()`。
  这是有意的行为变化（此前打印 warning 后返回 `isValid()==false` 的半初始化对象）。
- **缺失的数据动量文件不再被当成 0 事例继续运行**：`Data.data`/`Data.phsp`（及声明的 `bkg`）
  文件缺失时在读取前显式抛 `RuntimeError`；空文件仍按原语义允许。
- `example/config.yml` 补齐 `K1_1410` 共振态定义（旧版因未定义被静默丢弃 R_Keta 链，
  严格校验后会报错）。
- `analysis.setFitMode` 不再产生“`getFitMode()` 已改但参数化未生效”的不一致状态：
  异模式/非法值显式抛 `RuntimeError`（原 warning-only 行为删除）；相应更新
  `tests/test_fit_mode.py`。
- 显存预检不再对 `fix_var` 等约束下的 early static SL 保留量保守高估（改用
  `ParameterPlan` 判定；不改变 `MemoryLayout` 公式）。
- `example/config.yml` 的 `K1_1410` 补充物理确认（`J^P=1^-` K*(1410)-like；历史命名保留）
  与有效配置回归测试。
- `tests/baselines/benchmark_baseline.py` 的 `multi_gpu_boundary.note` 按 backend 区分：
  CPU 保留原说明；CUDA 明确标注“single-GPU small-sample benchmark，非大样本/多卡 Gate”
  （结构化字段 `gpu_path_tested`/`multi_gpu_tested` 不变）。

### Added

- `tests/test_config_validation.py`、`tests/test_parameter_plan.py`、
  `tests/test_architecture_boundaries.py`、`tests/test_model_host_only.py` 等 M1 门禁测试。
- M1 复核：`scripts/ab_m1_capture.py`、`scripts/ab_m1_parent_vs_head.py`、
  `tests/baselines/ab_m1/`（parent/HEAD fingerprint、静态/打印/ROOT 比较与 manifest）、
  `doc/architecture-m1-ab.md`、纯 host 测试 `tests/cpu_backend/test_model_host_only.cpp` /
  `tests/test_pure_host_model.py`、预检单测 `tests/cpu_backend/test_precheck_plan.cpp` /
  `tests/test_m2_precheck_plan.py`、`tests/baselines/benchmark_baseline_gpu_sm120.json`
  （GPU 单卡小样本 benchmark：`simple`/`with_trans`/`eff2`/`ident4`；最新 captured
  `2026-12-18T13:49:45Z`（M2 hotfix 构建重跑覆盖）；M1 首次归档 captured
  `2026-12-17T17:23:08Z` 仅作历史）。

## [v0.3.30] - 2026-12-16

### Fixed

- **`writeResult` 的模型直方图与 `saved_weight` 树补上 `phsp_weights`**：
  `hfit`、`h_<分波>`、`saved_weight` 的 `totalweight`/`weight_i` 以及
  `writeInterfResult` 的逐事件量现在与 NLL 同口径（`w·|A|²`）。此前带权
  phsp（效率修正/加权 MC）的模型谱形与逐事件权重都是无权的，而总面积仍被
  `normFactor` 归一到达 `dataIntegral`，只看总数发现不了。
- **`legends` 规则按中间态内容匹配**：`legends` 列表顺序与 `DecayChains`
  下 channel 顺序不一致时，不再把规则错配给别的链、静默丢掉后续链的图例
  （用户 config 中只有第一条 decay chain 有图例的问题）。`example/plot.py`
  有实际分波曲线时直接用曲线自身的 handle 建图例，`legends` 条数不足也不会
  把后面的分波从图例里漏掉。

## [v0.3.28] - 2026-12-03

### Fixed

- **重复 `getHessian` 的显存泄漏**：`BlockTemp` 的 `d_res_off` / `d_res_cnt` 在
  每个事件窗口 × 每个 block × 每张 GPU 都会分配，但释放循环里漏了这两个指针。
  单次泄漏只有几十字节，小统计量测试完全看不出来；真实分析一次 Hessian 有
  成千上万个窗口 × block，几次调用后就是持续的显存碎片，最终 OOM。
- **多卡对等归并的设备作用域**：`DevBuffer` 的 `DeviceGuard` 在分配结束时恢复的是
  *调用前*的设备（副卡），所以构造 peer 缓冲之后的 `cudaMemcpyPeer` + `cublasDaxpy`
  实际在副卡上执行、操作主卡指针，产生**异步** illegal memory access——
  报错往往出现在后续无关的 kernel 里。归并段现在显式 `DeviceGuard` 到主卡。
- **单卡/多卡梯度一致性**：`NLL` 梯度里 `(N_eff−bkg)/phsp_factor` 不再先窄化成
  float 再乘。抵消项在 1e4 量级，float 的 1 ULP 会把单/多卡归约的微小差异放大成
  ~1e-4 的梯度跳变（固定参考振幅方向的假信号由 1e-4 降到 1e-11）。
- **混合精度 + 单振幅时的 phsp Gram**：`n_amplitudes == 1` 走自建 Gram 内核的前提
  补上"振幅不是 float2"；否则 double `.so` + `precision:auto/hybrid` 会把 float2
  缓冲当 `double2` 读，B̄ 静默算错。

### Changed

- **`writeResult` 不再输出 `mass0_*` / `cosbeta0_*` / `dalitz0_*` 三套遗留直方图。**
  它们的功能已被 `Plot` 段的 1D/2D 观测直方图（`<obs>/hdata`、`hfit`、每个分波的
  `h_<波名>`）完全覆盖。**若下游脚本按老目录名取图，需要改用 `Plot` 名称。**
- 内部结构重构（对用户不可见）：`analysis` 成员 42 → 26（`EventLayout` /
  `AmplitudeStore` / `FitState`），构造期 B̄ 构建下沉到 `fit/PhspGramBuild`，
  跨卡归约下沉到 `fit/EventCounts`，强度计算下沉到 `io/IntensityEvaluator`，
  舍选抽样下沉到 `io/RejectionSampler`，ROOT 写出集中在 `output/RootResultWriter`。

### Added

- **设备显存泄漏检测**（`tests/test_device_leak.py`）：按"存活分配个数"判定，
  8 字节级泄漏也能抓住；CUDA 构建与 CPU 构建都跑，所以没有 GPU 的 CI 同样能拦住。
- `generateMC` 的舍选循环抽成独立的 `runRejectionSampler`，新增同 seed 可复现、
  weighted 权重有限性、以及"生成前后 NLL 逐位不变"的回归用例。
- `example/gen_toy_mc.py`：`--params-from` 支持复数向量 / dict / (Re,Im) 矩阵，
  `--batch` 默认自动，新增 `--batch-max`、`--threads`、`--auto-threads`、
  `--estimate`、`--verify-output`。


## [v0.3.27] - 2026-11-27

### Fixed

- **内存预检误报（双卡仍按单卡大表拒绝）**：
  - `d_all_amplitudes` 按运行时实际存储大小估算；double `.so` 的
    `precision:auto/hybrid` 是 float2 8 B，不再按 16 B 高估一倍；
  - 按每 GPU 的 phsp+data+bkg 总事件数估算常驻振幅，而不是最大单样本；
  - 某张 GPU 失败后继续估算其余 GPU，不再把 GPU1 显示成 `0 B`；
  - 失败信息打印总预计值和逐 buffer 明细；
  - 新增 `CTPWA_SKIP_MEM_CHECK=1` 应急开关，设置后预检失败仍继续，
    真实显存不足由 `cudaMalloc` 报错。
- **大模型 SL 静态表峰值**：按独立 chain×JP 计数 SL 表，不再按重复展开的
  总振幅数估算；无 `trans/var_equal` 时，固定 JP 的 SL 表在振幅物化后立即
  释放，预检按真实构造峰值估算。`CTPWA_KEEP_SLAMP=1` 可关闭该优化做对照。
- **大 `nPolar×nAmp` 的 phsp Gram 分块**：块大小改为按当前空闲显存自适应，
  单块不超过 512 MiB 且不超过空闲显存的 1/8；相关分配全部改为带错误检查的
  `ctpwaCheckedMalloc`。
- **大 n Hessian 的 shared memory 超限**：新增 global-memory B 的回退 kernel，
  只将 `v/Bu/S` 放入 shared；根据设备 `MaxSharedMemoryPerBlockOptin` 自动
  在普通 kernel 与大 n kernel 之间切换，修复 V100/A100 上 n 较大时的
  shared memory 超限。
- **阈值处 `q0=0` 的 BWR 奇点**：BWR 模板与解析导数在 `q0=0` 时按极限取
  `(q/q0)^n=1`，并跳过 `1/q0` 相关项，避免阈值态产生 NaN。

### Added

- 新增 `MODULARIZATION.md`：设备/内存布局、资源所有权、错误处理和后续拆分方案。
- 新增 `scripts/cluster/job_sanitize.sh`：单测试 compute-sanitizer 作业模板。

## [v0.3.26] - 2026-11-26

### Fixed

- **`writeResult` 在 Hessian 病态时被 `eigvalsh` 抛异常打断**：`computeMatrixErrors`
  的正定判据直接调 `torch::linalg_eigvalsh`，病态输入会抛 `LinAlgError`
  （实测 `ls_filter` 类配置在随机参数点取 Hessian 就能触发）。现在捕获异常，
  按"非正定"处理并跳过误差矩阵，不让整个写文件崩掉。
- **干涉矩阵和误差矩阵口径**：流式 phsp 的 double Gram 使用与常驻 B̄ 相同的
  `w/Σw` 归一化，`W_rec` 不再放大样本数倍，非均匀权重下 rec 矩阵不再退化为无权；
  耦合误差改用完整自由 Hessian 逆的耦合块（θ 边际化），并检查完整自由块正定性；
  reader 的逐波效率补回 `W_rec/W_gen`。
- **原生 `CTPWA_COMPLEX=float`**：修正上转缓冲按 8B 分配却按 16B 写入、以及
  complex64 被当 complex128 读取的越界/错读；矩阵收缩按实际精度转换。
- **多 GPU 设备与生命周期**：主设备统一为 `cuda:0`；fixed-θ 二次型固定在主卡执行；
  副卡 Hessian/梯度缓冲在所属设备释放；`analysis` 正常析构时释放振幅、Gram、
  权重、ResBlock/JIT 和耦合表，并恢复进入前的 current device。修复长进程反复
  构造 analysis 时显存持续增长和 `primary=1` 错卡。
- **空样本与异常恢复**：空 `phsp`/`phsp_truth` 只跳过对应矩阵和误差，不再让整个
  `writeResult` 失败；ROOT 文件、offsets 和 host 缓冲使用 RAII 清理。
- `cudaMemGetInfo()` 失败时报告真实 CUDA 错误，不再把异步 illegal access
  误报成"显存只剩 0 MiB"。

### Added

- **测试构建默认打开 `-D_GLIBCXX_ASSERTIONS`**（`scripts/run_tests.sh` 已设置
  `CTPWA_GLIBCXX_ASSERTIONS=1`）：`std::vector::operator[]` 越界会直接 abort，
  而不是静默读相邻内存。v0.3.25 那个 `B̄` 越界正是靠"没崩"漏过测试的。
  发布构建默认关闭（`setup.py` 里由环境变量控制，无额外开销）。
- 新增多 LS、流式加权矩阵、空样本、资源释放、原生 float 和多 GPU 回归。
- 新增 `scripts/cluster/multigpu_results.py`：跨进程比较 1 卡 vs N 卡的加权
  rec/gen 矩阵、误差、N/W、streaming Gram、小批次 truth 和内部 Hessian。
- `scripts/run_tests_float.sh` 纳入仓库，作为原生 float 构建门禁。

## [v0.3.25] - 2026-11-25

### Fixed

- **`writeResult` 在"分波内含多个 LS 组合"的配置上崩溃**（`std::vector` 越界）。
  `computeMatrixErrors` 里把常驻 `B̄` 按 `npartials × npartials` 拷贝，但 `B̄` 实际是
  `n_amplitudes_ × n_amplitudes_`；当 `n_amplitudes_ > npartials`（同一分波有多个
  L/S，例如 5 体分析 `P2_etap3pi`：`npartials=13`、`n_amplitudes_=20`）时索引越界。
  改用 `n_amplitudes_` 做 `B̄` 的维度，矩阵维度仍是 `npartials`。
  回归：`tests/test_matrix_errors.py::test_error_matrix_with_multi_ls_partials`
  （`ls_filter`：4 个 LS 合成 1 行，误差矩阵必须是 1×1）。

## [v0.3.24] - 2026-11-24

### Fixed

- **干涉矩阵维度错了**：常驻 `B̄` 的收缩原来按"逐 SL 振幅"做，导致同一分波的多个
  L/S 组合各占一行。现在按 `nSLvectors_` **合并 LS**（与
  `ComputeResults.cu::computeModWithInterference` 的口径一致：分波 = 链 × 共振态组合，
  内部 LS 相干求和）：
  `ls_filter` 4×4 → **1×1**、`eff2` 2×2、`with_trans` 6×6。

### Removed

- **`getFitFractionMatrix` / `getFitFractionMatrixErrors` 公共 API 删除**。矩阵与
  误差统一由 `writeResult` 写进 `weight_best.root`（`interference_rec/gen`、
  `interference_*_err`、`integrals`）。C++ 侧改为内部函数
  `matrixForSample()` / `computeMatrixErrors()`。
- 测试同步迁移：`tests/conftest.py` 提供 `fit_fraction_matrix()` /
  `matrix_errors()`，通过"写一次 ROOT 再读回"复现原 API 的返回值，
  5 个测试文件共 30 余处调用全部改为读 ROOT。

### Known limitation

- `interference_*_err` 目前**只含耦合方向**的参数误差。θ 方向的有限差分在
  `M ~ 1e4`、宽度 4.5 MeV 时被舍入噪声主导（实测与参考差 300 倍），必须走
  逐事例 `d_dF` 的解析路线（表已在 `reComputeAmps` 里生成，待接进扫描）。

## [v0.3.23] - 2026-11-23

### Changed（性能）

- **重建侧干涉矩阵改用常驻 `B̄`**：`writeResult` 与
  `getFitFractionMatrix("phsp")` 不再读 phsp 文件、不再重算振幅，而是
  `M_ij = 2Re(v_i v_j* B̄_ij)`（`B̄ = Σ_e (w_e/W_total) A_e A_e^H`，NLL 的 phsp
  分母，本来就在显存里）。1M 事例下 `writeResult` 47.4 s → 24.3 s，剩下的
  24 s 全是 `phsp_truth` 那一趟（truth 没有常驻表，省不掉）。
  文件路径已删除（`getFitFractionMatrix("phsp")` 现在走常驻 Gram）。

- **误差矩阵改为解析传播（耦合方向）**：`getFitFractionMatrixErrors` 不再对
  每个自由方向跑两趟全样本扫描（`4·n_free` 趟），改成
  - 重建侧：`B̄` 收缩（0 趟）；
  - 产生侧：一趟 `computeFileBatchIntegrals`，通过已有的
    `ev_perturbed_p/m` 通道复用同一批振幅算出所有方向的导数；
  - `Cov = H[coupling, coupling]⁻¹`，自由块只取耦合。
  200k 事例（2 个自由耦合）实测 40.05 s → 1.89 s（**21×**）；趟数从
  `4·n_free` 降到 `1`，与耦合数无关。
  **θ 方向暂不传播**（等 `Hm = Σ w(∂_θA A^H + A ∂_θA^H)` 接进同一趟）。

### Fixed

- **θ 变了 `B̄` 不重建**：重建逻辑从 `getHessian` 抽成 `rebuildPhspGram()`，
  `reCalcAmp(θ)`、`writeResult(θ)` 与 `getHessian` 都调用它。此前只有
  `getHessian` 会刷新，`reCalcAmp` 之后份额/矩阵会拿到旧 θ 的 `B̄`。

### Changed（日志）

- 去掉 `[writeResult] ...`、`[phsp] events: ...` 这类带方括号的进度打印；
  计时行只在 `CTPWA_VERBOSE=1` 时输出，事件数只在真正读文件时打印。

## [v0.3.22] - 2026-11-22

### Deprecated / 待删（只是标记，行为不变）

为后续"程序减负"先在源码里标出来（`src/Analysis.cu` 函数前 + `src/main.cu` 的
pybind docstring 都有 `[可删·v0.3.22 标记]`）：

- `getFitFractions(v[, H])` — 中心值 = `diag(interference_gen)/Σdiag`，已经由
  `writeResult` 写进 `weight_best.root`（实测两条路径一致到 2e-15）；它的误差按
  "非相干分母"传播，与 ROOT 里相干口径的 `interference_gen_err` 不是同一个量
  （0.0476 vs 0.2797），而该口径本身不是文献定义。删除前先把 `example/fit.py`
  的调用改成读 ROOT 或走矩阵 API。
- `writeInterfResult` — 逐事例干涉树，且树名 `saved_weight` 与 `writeResult` 的
  重名；建议合并成 `writeResult(..., pairs=[[i,j],...])`。当前无调用方。
- `saveSLAmps` / `getSLAmpsTensor` / `getDataTensor` / `getBkgTensor` /
  `getBkgWeightsTensor` — 零消费的调试接口（后三个只差一个 offset，可合并成
  `getAmpTensor(sample=...)`；`getBkgWeightsTensor` 还返回 float32，与全库口径不一致）。
- 暂留：`getEfficiency` 的中心值可由 ROOT 直接算，但 **MC 统计误差只在那里**；
  把 MC 误差也写进 ROOT 之后即可与 `getFitFractions` 一起删。

### Fixed

- **Fitted resonance parameters (θ) now reach the truth / efficiency integrals.**
  `getFitFractions`, `getEfficiency`, `getFitFractionMatrix` and the raw matrices
  written by `writeResult` rebuild the amplitudes from the configured particle
  objects, whose m0/Γ0 are the *config* values — `reCalcAmp(θ)` only updated the
  resident amplitudes. With free resonance parameters every derived quantity was
  therefore evaluated at the initial θ (a 10% shift of φ(1020)'s mass moved the
  integrals by <1e-14), and the θ derivative was identically zero, so θ
  parameter errors could not propagate either. `calculateAmplitudes` now takes
  an explicit θ and applies it to the freshly built `Resonance` copies through
  `AmpCalc::paramBindings(block)` (free slots + `var_equal` ghosts +
  conjugate/same-name broadcast), and `analysis` tracks the current θ from
  `reCalcAmp`, `getNLL`, `getHessian` and `writeResult`. Validated against an
  independent reconstruction from the resident (device) amplitudes — agreement
  1e-14 on single-chain, two-chain+`trans` and `var_equal` configs — see
  `tests/test_theta_propagation.py`. Note: θ still does not enter the *parameter
  error* propagation (Jacobian is coupling-only); that is the next step.

- `computeResults` no longer accumulates an interference matrix for `writeResult` /
  `writeInterfResult` (neither consumed it): the matrix argument now accepts `nullptr`
  and the per-event `n(n+1)/2` atomics are skipped. The matrices come from
  `computeFileBatchIntegrals` instead.

### Added

- **Two symmetric interference matrices in `weight_best.root`**, each normalised by
  its own coherent total (entries are O(1) fractions, `trace + Σ_{i<j} = 1`):
  `interference_rec` (reconstructed, efficiency-weighted MC) and `interference_gen`
  (generated, `phsp_truth`). `diag = Σw|A_i|²/W`, `off = Σw·2Re(A_iA_j*)/W`, with the
  same weights as the fit (`phsp_weights` / `phsp_truth_weights` now apply — the old
  `interference` matrix ignored them). The companion tree `integrals` stores
  `N_rec`/`N_gen` (Σw) and `W_rec`/`W_gen`, so the raw integrals are one multiplication
  away; the diagonal of `interference_gen` is the literature fit fraction `F_i` and the
  upper triangle its interference term `I_ij`. The old `interference` object and the
  redundant `amplitude_names` tree were dropped. `CTPWA_WR_NO_INTEGRALS=1` skips both
  passes (and then writes neither the matrices nor the tree).
- **`interference_rec_err` / `interference_gen_err`** — parameter-error matrices for the
  two tables, obtained by linearised propagation `σ(F_ij) = sqrt(J·Cov·Jᵀ)` with
  `Cov = H[free,free]⁻¹` over the free couplings (reference directions masked) plus the
  free θ directions (`∂/∂m₀`, `∂/∂Γ₀` now reach the integrals after the θ fix above).
  Cost is `2·n_free` integral passes; `writeResult(..., hessian=H)` reuses the fit
  Hessian (omitting it computes one internally), `CTPWA_WR_NO_ERR=1` skips them. A
  non-positive-definite Hessian yields no matrices plus a warning instead of a bogus
  number. New API `getFitFractionMatrixErrors(params, hessian)` returns the same two
  matrices for scripting; see `tests/test_matrix_errors.py` (validated against an
  independent finite-difference implementation).
- **`getFitFractionMatrix(vector, sample="truth"|"phsp")`** returns the raw integral
  matrix of either sample (truth = `phsp_truth`, phsp = the efficiency-weighted MC;
  divided by its coherent total it reproduces the `interference_gen` / `interference_rec`
  objects written by `writeResult`, verified element by element). See
  `doc/branching_fraction_recipe.md` for the literature formulas
  (Laura++ Eq. 22-23, LHCb Eq. 4-5, Eq. 21-22/25) and for which matrix is needed
  to turn fit fractions into branching fractions.
- **`getFitFractionMatrix(vector)`** returns the raw truth-sample integral matrix
  behind `getFitFractions`: `M[i][i] = Σw|A_i|²` (the quantity the built-in fit
  fractions divide) and `M[i][j] = Σw·2Re(A_iA_j*)` (the interference integral the
  kernel already computed and then discarded). With `W = trace(M) + Σ_{i<j} M[i][j]`
  both conventions come out of one matrix — ctpwa's `FF_i = M_ii/Σ_j M_jj`
  (incoherent denominator, `Σ FF_i = 1`) and tf-pwa's
  `FF_i = M_ii/W`, `FF_ij = M_ij/W` (coherent denominator, table closes to 1).
  See `doc/fitfraction_vs_tfpwa.md` for the full comparison with
  `/home/whitewash/pkgs/tf-pwa`.
- **Per-event weights for the truth sample** (`phsp_truth_weights`). `phsp_truth`
  is what fit fractions and per-wave efficiencies integrate over; it previously
  always ran equal-weight, so a generator-level sample produced with a (small)
  model could not stand in for flat phase space. The new key takes the same
  forms as `data_weights` / `phsp_weights` (constant `[2.0]`, `[dat, file]` with
  one weight per line, or `[ROOT, file, tree, branch]`) and changes the truth
  integrals to `Σ w|A|²`, the normalization to `Σ w`, and the MC statistical
  error of the efficiency to `Σ(w|A|²)²` — matching tf-pwa's
  `_eval_integral` (`Σ w·f`, `Σ(w·f)²`). A model-generated MC with
  `w ∝ 1/|M_gen|²` therefore behaves as flat phase-space MC.
  `phsp_weights` now also enters the *numerator* of `getEfficiency` (it used to
  apply to the fit NLL only, so the efficiency ratio mixed weighted and
  unweighted samples); a constant weight leaves every result unchanged.
  Weighting is batched per GPU and reuses one workspace, so a 15M-event truth
  sample costs one extra `double` buffer per GPU.
- `phsp_truth` / `phsp` may now be ROOT ntuples in the batched integrals: the
  entry count comes from the `TTree` and `readMomentaFromDat` honours the
  `offset` argument on the ROOT path (it used to ignore it, silently re-reading
  the first batch for every batch beyond the first). DIYMC output
  (`[ROOT, file, "mc"]` plus `[ROOT, file, "mc", "weight"]`) can therefore be
  fed straight back as a weighted truth sample.

### Improved

- **Fixed-node budget (static chain factors).** A decay node whose parameters are
  all fixed *and* whose daughters are not free resonances contributes a
  θ-independent factor, so the product over all such nodes is materialised once
  per (σ, event, SL) into a table (`d_static`) at initialisation. The amplitude
  kernel then only loops over the remaining free nodes and multiplies the chain
  amplitude by that table — `dF = F_total × dln` stays exact because the static
  nodes contribute nothing to `dln`. Node classification is conservative: nodes
  whose daughter is a free resonance stay in the hot loop (their `q0` moves with
  θ), and only BWR(2-parameter)/`Bf`/unity factors are foldable — Custom, Interp,
  GS and `ONE` nodes stay in the loop. `CTPWA_NO_STATIC=1` forces the old
  all-nodes path (bitwise A/B, used in the review). On the 5-body benchmark with
  one free resonance per chain: 193 → 113 ms (1.7×, RTX 5060); the all-free
  benchmark is unchanged (no table is built).
  A/B parity vs `CTPWA_NO_STATIC=1`: NLL identical to 1e-16 relative, gradients
  2.6e-15 maximum relative deviation (CUDA and CPU backends).
- The contraction is now generic: `buildLiftedAux()` takes the model's "shell"
  expression (lifted quantities referenced as placeholder parameters) plus the
  list of lifted sub-expressions, and assembles every derivative segment from
  the multivariate chain rule. Each model only declares *what* to lift
  (BWR/GS are ~30 lines each now) and lift-to-lift dependencies are resolved
  automatically (BWR's `gamma` is built from the `Bf` table).
- Symbolic differentiation can now be *contracted*: expensive model factors
  (`Bf`, the `(q/q0)^{2L+1}` factor, the BWR width `gamma`, and the GS
  coefficients `d/m0`, `f/g0`, `(q/q0)^3 m0/m`) are lifted into a per-node
  derivative table that is evaluated once per event/SL, and the node's
  derivative segments are assembled from it by the chain rule instead of
  expanding every factor again. BWR `d2F` drops from 21k to 4.3k bytecode
  instructions, GS from 264k to 35k.
  The contracted variant is only used by the second-order (`Hessian`) path;
  amplitude/gradient paths keep the original `aux`. GS Hessian is ~4.8x faster
  (RTX 5060, `tests/configs/gs.yml`: 588 -> 123 ms); BWR keeps its analytic
  specialisation and is unchanged. Disable with `CTPWA_NO_LIFT=1`.

### Fixed

- The BWR contraction used a single `Bf` table for both the width (`Lmin`) and the
  vertex (runtime `L`); they only coincide when `L == Lmin`. The vertex barrier
  factor is now its own lifted quantity.
- `evalCustomAll` passed `lifts = nullptr` while evaluating the lift tables, so
  a lifted quantity that referenced an earlier one (BWR `gamma` using `B`) read
  zero. This silently zeroed the imaginary part of the amplitude and made the
  Hessian's q0 finite-difference terms explode to ~1e11.
- `addModelQ0HessianTerms` now evaluates its base value from the same `aux` as
  the perturbed ones; previously the base came from the caller (possibly a
  different path) and the mismatch was amplified by `1/h^2`.

## [v0.3.21] - 2026-11-16

### Fixed

- Stop `writeResult` / `writeInterfResult` from exhausting device memory on
  analyses with slightly more than 50 partial waves. `computeModWithInterference`
  kept a per-thread `npartials*(npartials+1)/2` accumulator in local memory even
  when no per-event interference was requested, and CUDA reserves local memory for
  the maximum resident thread count (V100: 2048 x 80 threads). The 200-slot bucket
  therefore demanded ~25 GiB of local memory at kernel launch while the amplitude
  tables were resident, so the fit ran fine and only the result-writing step died
  with `computeModWithInterference failed: out of memory`. The accumulator is now
  compiled out when no per-event export is requested (164 KB -> 3.2 KB per thread)
  and otherwise bounded by the number of exported pairs (32/128/512/2048 buckets,
  at most 2048 pairs per call).
- Warn when a result-writing kernel's local-memory pool would exceed a quarter of
  the free device memory, so the failure points at the partial-wave count instead
  of the phase-space sample size.

### Improved

- Report the partial-wave count in the initialization banner and print the SL
  amplitude count next to it. The line previously printed only the SL amplitude
  count under the label "Number of partial waves", which hid which
  `computeModWithInterference` bucket a configuration lands in.

## [v0.3.20] - 2026-11-13

### Fixed

- Apply `data_weights` when filling data histograms in `writeResult`. Previously the
  fitted model and background histograms used the weighted event yield, but `hdata`
  used raw event counts, so weighted datasets produced inconsistent plots.
- Keep unweighted data behavior unchanged: a missing per-GPU data-weight pointer is
  treated as weight 1.

## [v0.3.19] - 2026-11-08

### Fixed

- Initialize the host interference-matrix accumulator in `writeResult`. Previously,
  uninitialized memory could contaminate arbitrary matrix elements, producing NaN or
  values above `1e170` even when the fitted amplitudes were finite.
- Keep off-diagonal interference calculations in double precision instead of temporarily
  narrowing the partial-wave amplitudes to `float`. This affects both the saved matrix and
  event-by-event interference output.
- Complete model-`q0` derivative and Hessian terms for nested resonances with free masses,
  while avoiding double counting of vertex barrier-factor contributions.
- Enable JIT compilation for built-in BWR/GS derivative segments and make JIT activation
  explicit.
- Remove a double free in `releaseStaticData` for identical-particle permutation momenta.
- Correct CPU-side Hessian checks in `getFitFractions`/`getEfficiency` and handle missing
  `phsp_truth` earlier.
- Follow the extension complex dtype in the example fit and apply a scale-aware rank threshold.

### Improved

- Evaluate BWR through native functions instead of the bytecode interpreter, reducing the
  amplitude-path runtime by about 32% in the development benchmark.
- Add AD kernel timing breakdowns and skip unnecessary polar-angle work for built-in models.
- Add a benchmark script separating NLL and NLL-plus-gradient costs for free parameters.
- Improve documentation of device-dependent random parameter initialization in tests.

### Documentation

- Reorganize the README around the project purpose, features, installation, backend selection,
  quick start, and common APIs.
- Add a separate English README and cross-links between the Chinese and English versions.
