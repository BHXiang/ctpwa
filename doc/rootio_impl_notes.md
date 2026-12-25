# rootio v2 实施记录（对照 `MAIN_PROGRAM_ROOTIO_REDESIGN.md` Draft v0.2.7）

> 日期：2026-12-24；工作分支：`refactor/rootio-v2`（基线 `docs/rootio-redesign` @ `82a9abd`）。
> 目的：记录实施中的具体接口/实现决策、与设计稿的偏差、以及本地验证结论，便于回溯与复核。

## 1. 交付物地图

| 模块 | 位置 |
|---|---|
| rootio v2 C ABI 实现 | `ctpwa/rootio_src/rootio.cpp`、`ctpwa/rootio_src/rootio_abi.h`（权威 ABI 头，随 wheel 分发） |
| C++ facade 公共头 | `include/rootio/RootIO.h`、`include/rootio/rootio_abi.h`（转发） |
| helper RPC 协议 | `include/rootio/RootIOProtocol.h`（header-only：32B header、分块帧、payload 编解码、超时） |
| facade 实现 | `src/rootio/RootIO.cpp`（状态机/RAII/路径/fallback）、`RootIOBackendHelper.cpp`、`RootIOBackendInprocess.cpp`、`RootIOInternal.h` |
| pybind 胶水 + 回调 | `src/app/RootIOPyBindGlue.cu`、`include/rootio/RootIOPyBindGlue.h`、`ctpwa/rootio_builder.py` |
| 最小 helper | `src/rootio/helper_main.cpp` → 构建为 `ctpwa/bin/ctpwa-rootio-helper`（`setup.py` 自动构建，随 wheel 分发） |
| runtime / 入口 | `ctpwa/rootio_runtime.py`（自包含 stdlib）、`ctpwa_rootio_runtime.py`（console `ctpwa-rootio-runtime`） |
| 迁移的消费者 | `DataReader`、`BatchIntegrals`、`EventWriter`、`TGenPhaseSpaceSource`、`RootResultWriter`、`AnalysisWrite`、`ResultBuilder`、`Figure` |
| 测试 | `tests/rootio/`（ABI/runtime/helper）、`tests/contracts/test_rootio_static.py`、`tests/functional/test_rootio_e2e.py`、`test_rootio_inprocess.py`、`test_data_reader_root.py`、`tests/cpu_backend/test_result_writer.cpp` + `rootio_test_harness.h` + `verify_result_writer.py` |

## 2. 与设计稿的偏差 / 补充决定

1. **链接库增加 `libMathCore`**（设计稿 §7.1 列了 `Core/RIO/Tree/Hist/Matrix/Physics`）：
   `TGenPhaseSpace` 在 `libPhysics`，但 `gRandom`/`TRandom3` 在 `libMathCore`；在
   `-Wl,-z,defs` 下必须显式链接。`root-config` 6.40.02 / 6.42.02 实测均通过；直接
   `DT_NEEDED` 为 `libCore, libRIO, libTree, libHist, libMatrix, libPhysics, libMathCore`
   （`--as-needed` 未带入 `Imt/Net/MultiProc`）。
2. **helper 传输采用“通用分块帧”而非按命令分段**：`RootIOProtocol.h` 的
   `send_message/recv_message` 自动把任意逻辑 payload 拆成 ≤64MB 的帧（`kFlagMore`），
   接收端逐帧校验 `payload_len <= max_frame_bytes` 后重组；这样 reader/result/mc/tgen
   全部命令共享同一套上限保护，无需为每个命令单独定义流式协议。默认
   `max_frame_bytes=512MB`，可由 `CTPWA_ROOTIO_MAX_FRAME_BYTES` 覆盖；`--io-timeout`
   通过 `poll` 实施，连接 socket 设为 `O_NONBLOCK`（`MSG_NOSIGNAL` 发送）。
3. **HELLO 同时承载版本与日志信息**：除协议/ABI/ROOT build/runtime 版本外，回传
   `helper_log`、`rootio_so`、`helper_pid`、`parent_pid`；client 二次校验并据此在
   helper 意外退出时读取日志尾部（64KB）拼入错误。
4. **`rootio_check` 缓存成功结果**：在同一进程内重复调用直接 OK；校验 TROOT/Cling
   （`ProcessLine("1+1;")`）与 `TLorentzVector` 字典。build/runtime 版本一致性由
   loader/backend 校验（不放在 `rootio_check` 里，避免每次库版本升级都重编 cache）。
5. **结果写错误捕获**：`rootio_result_write_*` 及 `rootio_result_close` 通过 RAII
   ROOT error-handler 捕获 `kError`/`kSysError` 及以上错误，并检查 `Fill/Write` 返回值；
   一旦出现写错误，句柄被标记，后续 `close()` 仍返回 `ROOTIO_EWRITE` 并带错误摘要。
   对 `/dev/full`、只读目录、`RLIMIT_FSIZE` 等均有测试。
6. **`RootResultWriter` 的 plot 目录**：`writePlotTitles` 仅在 `display.size()>=2` 时调用
   `write_axis_labels`；旧实现在 `display.size()<2` 时仍会 `mkdir` 空目录，现改为由后续
   直方图写入创建。所有真实 plot 都有 `nbins>0`，默认输出对象/目录一致。
7. **`DataReader` 读 ROOT 模型**：沿用 `.dat` 语义与“打印错误 + 返回已读部分/空 map”的
   非抛异常约定；面向 `BatchIntegrals` 的共享 reader 通过可选尾部参数
   `rootio::Reader* shared_reader` 传入（调用方在同一顶层调用内用栈上 RAII 对象持有，
   绝不做跨调用 static 缓存）；四动量按 100k 事件分块读取以限制单次传输/缓冲。
8. **`tgen` 语义**：`TGenPhaseSpaceSource` 保留 2..18 校验、`seed=0` 映射（
   `0x9E3779B97F4A7C15ULL`，低 32 位生效）、`weightMax` 缓存、跨批 RNG 与 `gRandom`
   诊断；错误路径先通过 `rootio_tgen_diagnostics` 回读并更新 `lastGRandomSwapped/
   Restored/gRandomRestoreCount` 再抛错。helper 模式下这些字段是 helper 进程内的计数。
9. **`schema_profile`**：`writeResult` / `writeInterfResult` 追加尾部可选参数
   `schema_profile="1.0"`（C++ 默认与 pybind kwarg 均有），目前只接受 `"1.0"`；其它值在
   任何状态变更/文件创建前抛错。`rootio_result_open(mode="UPDATE")` 已在 ABI/helper/
   facade 实现并有测试；本轮未新增 Python 层 `schema_profile>1.0` 的写出路径（留给后续
   schema 版本独立冻结）。
10. **缓存默认路径与本地验证**：默认 `~/.cache/ctpwa/rootio`（与设计一致）；本机沙箱
    `$HOME` 只读，因此测试/conftest 使用仓库内 `build/rootio_cache`（
    `tests/conftest.py` 在未设置 `CTPWA_ROOTIO_CACHE` 时默认为此；也可显式设置环境变量）。
11. **`setup.py` 构建 helper**：`build_py` 与 `build_ext` 均调用幂等的
    `build_rootio_helper()`，在打包 package_data 前产出 `ctpwa/bin/ctpwa-rootio-helper`；
    sdist 通过 `MANIFEST.in` 带 `ctpwa/rootio_src/*`、`ctpwa_rootio_runtime.py` 与
    `src/rootio/helper_main.cpp`。
12. **未改动公开 Python API**：`ctpwa.__all__` 不变；新增 `_internal.rootio_info(connect=True)`
    仅作诊断/测试用；`ctpwa/__init__.py` 只写入 `CTPWA_PYTHON_EXE`/`CTPWA_ROOTIO_RUNTIME`/
    `CTPWA_ROOTIO_HELPER` 环境变量（`setdefault`，不覆盖用户显式设置）。
13. **纯 C++ fallback 的 fork 安全门禁（§4.3）**：无 Python 回调且显式
    `CTPWA_ROOTIO_MODE=inprocess` 时，`ensure_bound()` 需 fork/exec 独立 runtime CLI。
    `RootIO.cpp` 在 fork 前检查 `/proc/self/maps`（`libcuda/libcudart/libcublas/libc10_cuda`）
    与 `/proc/self/task` 线程数：若已映射 CUDA 库或多线程（>1），**明确拒绝**并提示在
    初始化 CUDA/启动线程之前触发自举，或改用显式 `bind(desc)`/helper harness；不会在
    不安全状态下 fork。Python builder 路径（默认 helper / inprocess 探针）不经过该
    fallback。
14. **测试隔离修正**：`tests/rootio/test_runtime.py` 的两个进程级 memo 用例在断言
    “首次不命中、第二次命中”前显式清空 `_PROBE_MEMO`/`_SELF_CHECK_MEMO`，避免受前序
    用例（`real_ensure` 等）预热影响而依赖执行顺序。
15. **集群预检脚本（P4 准备）**：新增 `scripts/cluster/rootio_precheck.sh`：检查
    python/g++/root-config/ROOT 头文件/libCore/缓存可写性，运行 runtime `--ensure`
    （编译或命中缓存 + 干净自检 + 产物准入），审计 helper `ldd` 不含 ROOT/Python/torch，
    可选 `--inprocess-probe` 显式跑同栈探针；输出 PASS/WARN/FAIL 与退出码。按 v0.2.5
    “本地优先”，集群作业/矩阵验证留待后续集群统一测试阶段。
16. **P0 修复：默认 helper 产物自检改在最小 C++ helper 内完成**：复查发现 conda
    `python3` 可执行文件带旧式 `DT_RPATH=$ORIGIN/../lib`，会传给间接依赖并抢先解析
    `libcrypto`；原 `self_check_so` 用宿主 Python `ctypes` 做“干净环境自检”，在
    “宿主 Python（OpenSSL 3.5）+ 目标 conda ROOT（OpenSSL 3.6）”场景下把正确构建误判
    为坏缓存（`OPENSSL_3.6.0 not found`，默认 helper 起不来）。修复：
    - `ctpwa-rootio-helper --self-check --rootio-so <abs> [--expect-version V] [--root-libdir D]`
      一次性干净环境自检（dlopen + ABI/版本/libCore 检查 + `rootio_check` + 最小
      TLV/weight 读写回环），输出单行 JSON；不经宿主 Python 进程；
    - `rootio_runtime.self_check_so` 统一调用 helper（memo key 含 helper 身份），
      freshly built / 热缓存 / `CTPWA_ROOTIO_SO` 准入全部走同一路径；`--self-check-so`
      CLI 同样委托 helper；`--probe-run` 仍保留 Python 真实环境探针；
    - `run_inprocess_probe` 增加 OpenSSL 冲突预检：父进程映射的 `libssl/libcrypto`
      若来自非目标目录、且目标 ROOT libdir 自带同名库，则拒绝 in-process（避免
      host 3.5 与目标需要 3.6 的混用），错误信息指向默认 helper；
    - 新增回归：`tests/rootio/test_runtime.py`（自检 runner=helper、root640 异栈
      ensure/self-check、异栈 inprocess 报探针而非坏缓存）、
      `tests/functional/test_rootio_inprocess.py`（root640 异栈默认 helper 全链路
      writeResult）。
17. **`RootIOError` 携带错误码**：`RootIOError(int code, msg)` + `code()`（取值同
    `rootio_abi.h` 的 `ROOTIO_E*`；0 表示未分类）。helper/in-process backend 在
    C ABI 返回非零时保留 rc；`DataReader` / `BatchIntegrals` 改为按 `code()` 区分
    ENOTFOUND（缺树）与 EIO/ETYPE，删除错误文本嗅探（`rootioErrorIsMissingTree`）。
18. **测试辅助修正**：`tests/functional/test_rootio_e2e.py::_root_libdir()` 与
    `tests/rootio/_fixtures.py::root_config_path` 优先读取 `CTPWA_ROOT_CONFIG`（与
    runtime `discover_root_config` 一致），避免用非默认 ROOT 跑测试时取错期望 libdir。
19. **TLorentzVector 对象分支读取修复（2026-12-25）**：ROOT `TLeafObject::ReadBasket`
    会 delete 当前对象；原 `rootio_reader_read_tlv_block` 把 `std::vector<TLorentzVector>`
    元素地址交给 `SetBranchAddress`，ROOT 会把它当独立对象 delete → helper
    `free(): invalid pointer`。现每分支分配独立堆 `TLorentzVector`，`BranchStatusGuard`
    先复位分支地址、`TlvBuffer` 后释放；`rootio_result_write_saved_weight` 在
    `TTree::Write` 后 `TFile::Flush()`，让写盘错误在本次 write 调用即暴露。回归：
    `tests/rootio` + `tests/functional/test_data_reader_root.py` +
    `test_result_writer`/`test_data_reader`（纯 host harness）全部通过。

### 2.1 本轮未实现 / 明确延后的可选项

- **Python/config 层原子写选项**（临时路径 + close 后 rename、符号链接/权限处理）：
  设计稿 §8.4 将其定为默认输出之外的 Python 层可选能力；本轮默认 `RECREATE` 直写与
  v1.0 schema 保持不变，未新增该 Python 选项。
- **schema >1.0 元数据写出**：`rootio_result_open(mode="UPDATE")` 与 C ABI/helper/facade
  已实现并有测试；Python 层按 `schema_profile` 升版并写自描述元数据/适配旧文件的路径
  尚未实现（当前 `schema_profile` 仅接受 `"1.0"`）。
- **集群 precheck 与矩阵**：只准备 `rootio_precheck.sh`；集群登录/计算节点矩阵、X06
  集群组合与真实作业 smoke 留待后续阶段（本地优先）。

## 3. 本地验证摘要

- 构建：`CTPWA_BACKEND=cpu` 与 `CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST=12.0` 均可在无 ROOT
  构建配置下编译；`readelf -d ctpwa/_cpu.so` 无 ROOT `DT_NEEDED`；`nm -u` 无 ROOT 符号。
- helper：`ldd ctpwa/bin/ctpwa-rootio-helper` 仅 `libstdc++/libgcc_s/libc/libm/ld-linux`。
- 默认 helper 全链路：`import ctpwa` 不触发 rootio；首次 `.root` I/O 经 Python builder →
  runtime 编译/缓存 rootio → 启动常驻 helper → HELLO → RPC；主进程 `/proc/self/maps`
  不含 `libCore`。
- in-process opt-in：`CTPWA_ROOTIO_MODE=inprocess` 在同 ABI 环境探针通过后 `backend=inprocess`
  且写出正常；异 prefix 伪 `ROOT` 在 builder 门禁被拒绝并提示改用默认 helper；默认 helper
  不受其影响。异库栈（宿主 OpenSSL 3.5 + conda ROOT 6.40 OpenSSL 3.6）下，默认 helper
  自检通过；in-process 探针按外源 OpenSSL 冲突预检拒绝并提示 helper（不再先报坏缓存）。
- 跨版本：rootio 在 6.40.02 与 6.42.02 下均可编译；ABI 测试与最小读写自检两版本均通过；
  `test_result_writer`（C++/helper/uproot）与 `test_plot_obs.py`（Python writeResult）在
  6.42.02 下均通过，6.40/6.42 缓存 key 不同。
- 回归（本机 CPU，默认 helper；P0 修复后重跑）：
  - `pytest tests/contracts tests/rootio -q`：234 passed（含 root640 异栈自检/ensure/
    inprocess 负向、helper runner 锁定、host C++ 编译合同、超时/崩溃/探针/memo/并发）；
  - `scripts/run_tests.sh --no-build --profile functional`：590 passed；
  - `scripts/run_tests_parallel.sh tests/scenarios`（JOBS=3）：211 passed, 7 skipped, 0 failed；
  - `scripts/run_tests.sh --no-build --profile debug-extended`：162 passed, 1 skipped（无 CUDA 设备）；
  - `bash tests/cpu_backend/build_and_run.sh`：全部目标通过（含纯 host `test_result_writer`
    → `verify_result_writer.py`、`test_data_reader`、`test_model_host_only` 11975 checks）；
  - `python scripts/check_test_migration.py --strict`：792/792 covered；
  - wheel 打包验证：`bdist_wheel` 产出含 `_cpu.so`/`_cuda.so`、`ctpwa/bin/ctpwa-rootio-helper`、
    `ctpwa/rootio_src/*`、`ctpwa/rootio_runtime.py`、`ctpwa_rootio_runtime.py`；安装到临时
    target 后：① 6.40 默认 ROOT 下从 wheel 内 `rootio_src` 冷编译、`writeResult` 成功；
    ② **P0 回归**：`CTPWA_ROOT_CONFIG=.../envs/root640`（OpenSSL 3.6）+ CTPWA Python
    （OpenSSL 3.5）下用 wheel 内 helper/runtime 冷编译并成功 `writeResult`，主进程 maps
    无 `libCore`。
- GPU 运行态（gpu-jobs，RTX 5060 8 GB / sm_120，root 6.40.02）：
  - 冒烟：CUDA 后端 + CUDA context 初始化后默认 helper 正常、主进程无 `libCore`；in-process
    opt-in 通过探针（默认 root 自身不带 OpenSSL 冲突）；
  - `test_rootio_e2e`/`test_rootio_inprocess`/`test_data_reader_root`/`test_plot_obs`：18 passed；
  - `test_toymc_process`/`test_identical`/`test_fit_fraction_api`：32 passed；
  - 完整 `functional-cuda` 在 8 GB 卡上跑到 363 passed 后于 `test_precision_modes` 因显存
    被 session 级 analysis 缓存占满（7680/8151 MiB、可用 0 MiB）而失败；单跑 precision
    12 passed、`perf_smoke+precision` 32 passed——属测试夹具/8 GB 显存容量问题，非 rootio
    缺陷；完整 GPU 回归需 ≥16 GB 卡或清理 session 级显存缓存。
