# v0.3.31rc3（预览版 / Release Candidate）

> 在 `v0.3.31rc2` 基础上，将 `refactor/rootio-v2` 合并入 main：主扩展与
> `ctpwa-rootio-helper` 不再编译或链接 ROOT；ROOT 文件 I/O 改由随包分发的
> `ctpwa/rootio_src/rootio.cpp` 在目标 ROOT 环境现场编译，默认在干净的 helper 子进程中
> 运行。同时并入空 JP 块跳过、多卡 Hessian 显存预检/peer 同步、rootio 读取修复，
> 并重做 wheel 构建 CI。

## 1. 安装与升级

### 1.1 安装

```bash
python -m pip install torch==2.12.0+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install ctpwa
```

导入 `ctpwa`、CPU/GPU 数值计算、`.dat` 数据的分析不需要安装 ROOT，也不要求预先
`source thisroot.sh`。GPU 用户仍需匹配的 NVIDIA 驱动/CUDA 运行环境。

### 1.2 ROOT I/O（`.root` 输入/结果、`tgen`）

首次使用 ROOT I/O 时，需要目标机器提供：

- ROOT **6.40 / 6.42**（已验证）、ROOT 头文件、`root-config` 与 C++17 `g++`；
- rootio 会按当前 `root-config` 编译根包内的 `ctpwa/rootio_src/rootio.cpp` 并缓存；
  默认在隔离的 `ctpwa-rootio-helper` 进程（不链接 ROOT/Python/torch）中加载；
- 若目标机器不能现场编译，可在同目标 ROOT 环境预热共享缓存，或用
  `CTPWA_ROOTIO_SO` 指向同 root 身份的预编译产物（仍需通过产物准入/自检）；
- 相关环境变量：`CTPWA_ROOT_CONFIG`、`CTPWA_ROOTIO_CACHE`、`CTPWA_ROOTIO_MODE`
  （默认 `helper`；`inprocess` 需显式 opt-in 且通过真实环境探针）、
  `CTPWA_ROOTIO_SO`。独立命令行入口为 `ctpwa-rootio-runtime`。

### 1.3 与 rc2 的行为变化

- rc2 将 wheel 与构建期 ROOT 6.40.02 的 C++ ABI 绑定；rc3 的主扩展和 helper 不再
  依赖构建期 ROOT，同一 wheel 可用于 ROOT 6.40 / 6.42 目标环境（rootio 在目标环境
  现场编译，不是预编译跨版本矩阵）。
- `ctpwa.build_info()` 不再返回构建期 `root_version`（构建时不再读 `root-config`）；
  目标 ROOT 版本请从 `ctpwa._internal.rootio_info()["root_version"]` 或
  `ctpwa-rootio-runtime --ensure` 的 descriptor 查看。
- 默认 ROOT I/O 走 helper 子进程；主进程不加载 `libCore`。`inprocess` 仅在显式
  opt-in 且通过探针时启用。

## 2. 本版主要变更

### 2.1 rootio v2 合入主程序

- **主扩展零 ROOT**：`setup.py` 不再查找/链接 ROOT；`_cpu.so`/`_cuda.so` 无 ROOT
  include/DT_NEEDED/未定义符号；`RootResultWriter` 等改为经 rootio facade。
- **随包源码 + 运行期编译**：`ctpwa/rootio_src/` 提供句柄式 C ABI（reader/result/tgen、
  `rootio_write_mc_events`、版本/自检/诊断），输出 schema 保持 v1.0 兼容；
  `ctpwa/rootio_runtime.py` 负责发现目标 ROOT、缓存 key、flock 原子发布、暖缓存自检
  与产物准入。
- **默认 helper 后端**：最小 C++ `ctpwa-rootio-helper` 随 wheel 分发，只 `dlopen`
  目标 rootio；`ctpwa_rootio_runtime.py` 提供独立 `ctpwa-rootio-runtime` 入口。
- **兼容性修复**：`DataReader` `fileinfo` 分支覆盖 off-by-one（`>= 3 + N`）；
  默认 helper 产物自检改在 helper 内完成（修复异 OpenSSL 栈误杀）；`RootIOError`
  携带 `ROOTIO_E*` 错误码并按码分流；helper 自检子进程通过只含目标 ROOT env
  `libstdc++/libgcc_s` 的窄 `LD_LIBRARY_PATH` 启动（不继承宿主、不整体暴露
  root_libdir），避免 AlmaLinux 9 系统 libstdc++ 缺少 `GLIBCXX_3.4.31` 时 conda ROOT
  libCore 在自检阶段 dlopen 失败。

### 2.2 配置与拟合修复

- **空 JP 块/空中间态**：显式空 JP 块或空中间态不再误杀整条 chain；只忽略空块并在
  链内无可用共振态时跳过该 chain（warning），非空块的未知/非法配置仍硬报错。
- **多卡 Hessian 显存预检**：改用阶段并发峰值 `precheck_peak_bytes()`（常驻区 +
  Hessian 阶段第二份 runtime cache + 各阶段瞬态峰值 max），不再把互斥的 19 个 region
  预算直接相加；`hessian_transient` 的 segment 预算按实际 fast/fallback 路径选择
  （含 `n_polar∉[2,10]` 回退 legacy）；写出阶段计入 `writeResult` 的 result 全量分支与
  常驻 `nll/hessian_workspace`；`writeInterfResult` 完整 `output_full` 由
  `precheck_peak_bytes(true)` 覆盖。
- **3 卡 peer scratch 同步**：修复 `FullHessian` vv 段 peer 归并复用/释放 scratch 时
  的异步竞争；`multi_gpu_add_peer` 统一在异步 `daxpy` 返回前同步，覆盖 unified
  Hessian / CouplingHessian / PhspGram。
- **rootio 读取修复**：`TLorentzVector` 对象分支改为每分支独立堆对象，避免 ROOT
  `TLeafObject::ReadBasket` delete 当前对象导致 helper `free(): invalid pointer`；
  `saved_weight` 写完后 `Flush`，使写盘错误在本次 write 调用即暴露。

### 2.3 CI / 发布流程重做

- **零 ROOT 构建**：`build` job 不再在 conda 环境安装 ROOT/设置 `ROOTSYS`，并显式断言
  构建环境无 `root-config`；继续使用 AlmaLinux 9（glibc 2.34）、CUDA 12.9、torch
  `2.12.0+cu126`、静态 yaml-cpp 与 manylinux_2_34 标签重写。
- **wheel 审计**：新增 `scripts/ci/wheel_audit.py`，断言 wheel 内含 `_cpu.so`/`_cuda.so`、
  rootio 源码、helper 与独立 runtime 入口；主扩展无 ROOT DT_NEEDED/未定义符号；
  helper 仅链接基础系统库；WHEEL 标签按完整 `cp312-cp312-manylinux_2_34_x86_64`
  解析 platform 后缀，并校验 wheel 文件名标签。
- **无 ROOT 冒烟**：构建环境安装 wheel 后运行 `scripts/ci/wheel_smoke.py --mode no-root`
  （导入/后端/惰性 rootio/`.dat` 数值路径/`ctpwa-rootio-runtime --version|--help`）。
  注意不能从仓库根 `python -c "import ctpwa"`：`-c` 会把 cwd 加入 `sys.path`，命中
  源码树（CI checkout 未构建 `_cpu/_cuda.so`），而不是已安装 wheel；安装自检改在
  `$RUNNER_TEMP` 或 `wheel_smoke.py` 内完成并断言模块路径。
- **目标 ROOT 冒烟矩阵**：独立 Python/torch 环境与独立 ROOT 环境（6.40.02、6.42.02），
  在全新 cache 冷编译 wheel 内 rootio，验证 helper 隔离、ROOT 输入 NLL 与 DAT 一致、
  `writeResult` v1.0 schema（uproot 读回）。
- **发布门禁**：`publish` 依赖 build + 全部 smoke-root 成功，且仅在 tag 触发时上传
  PyPI；`workflow_dispatch` 只跑构建与冒烟，不发布。wheel artifact 在冒烟前上传，
  冒烟失败时输出 `::error::` 尾部摘要，便于下载同一 wheel 本地复现。
- **AlmaLinux 9 运行库基线**：build 环境使用 pip 版 `ninja` 且断言 conda env 无
  `libstdc++.so*`，避免 conda-forge `libstdcxx-16` 被链入主扩展（rootio v2 的
  `std::condition_variable::wait` 否则会要求 `GLIBCXX_3.4.30`，超过 Alma9 系统
  libstdc++ 的 3.4.29）；`wheel_audit.py` 强制检查 `GLIBCXX ≤ 3.4.29`、`GLIBC ≤ 2.34`。
  smoke-root 的目标 ROOT 环境名改为 `rootenv`（conda 保留 `root` 环境名）。

## 3. 合并范围与验证

- 本次合并只带入主程序、example、CI 与 tests 相关代码；`doc/` 下的开发/测试设计与
  实施文档（包括 rootio 设计/实施笔记）以及 `tests/README.md` 的更新未随 main 发布，
  保留在开发分支。
- 本地验证（合并后）：CPU/CUDA 重建；`tests/cpu_backend/build_and_run.sh` 全部通过；
  `tests/contracts` 138 项、rootio/functional/plan/plot 255 项通过；GPU 冒烟
  （RTX 5060）18 项通过；`check_test_migration.py --strict` 803/803；新构建 wheel 通过
  `wheel_audit`、no-root 冒烟与 ROOT 6.40.02 / 6.42.02 冒烟。
- CI 在 tag `v0.3.31rc3` 上执行零 ROOT 构建、wheel 审计、no-root 冒烟以及
  ROOT 6.40.02 / 6.42.02 的 helper 全链路冒烟。
