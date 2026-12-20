# scripts/cluster —— 集群（多 GPU 节点）验证工具

本目录随 repo 入库：**集群上 `git pull` 一次即可获得全部工具与 tests/，无需再手工 scp**。
集群上仓库布局与本地一致：`tests/{debug,functional,scenarios,contracts,hardware,support,...}` +
`scripts/cluster/`。probe 脚本按 `__file__` 定位仓库根（不硬编码本机路径）；SLURM job 脚本因
spool 副本无法用 `$0`，沿用 `CTPWA_ROOT`（按集群既有惯例，固定为集群路径）。

| 文件 | 用途 |
|---|---|
| `job_validate_all.sh` | 统一验证作业：重编 `_cuda.so` → 全量 `pytest tests`（写报告 + 汇总 skip/NOT_EVALUATED）→ 三档精度 → 三档显存/性能探针 → 多卡 NLL/梯度及派生量一致性 → 可选真实分析 CONFIG 单步 NLL。SLURM 双卡（默认 v100:2；gpupwa 空闲 A100 可用命令行覆盖，见下） |
| `multigpu_parity.py` | 多卡一致性断言：子进程 `CUDA_VISIBLE_DEVICES=0` 取单卡参考，与 N 卡结果的 NLL/全梯度逐项比（超差 exit 1）。单卡机器自动跳过，`MGP_FORCE=1` 可强制自检脚本本身 |
| `multigpu_results.py` | 1 卡 vs N 卡的加权 rec/gen 矩阵、误差、N/W、streaming Gram、单事件 truth 及内部 Hessian 对照；同时检查 `reCalcAmp` 设备恢复和故障后的 NLL。超差 exit 1，`MGR_FORCE=1` 可做 1卡/1卡自检 |
| `mem_probe.py` | 分阶段显存探针（config 解析/积分/A/hessian），物理卡 nvidia-smi 交叉核对 |
| `perf_probe.py` | 三档（float/hybrid/double）各段耗时/显存基准（NLL ×10 / Hessian ×3）；精确 benchmark 工具，不进 pytest |
| `ff_eff_probe.py` | float 档 FF/EFF/writeResult 冒烟（回归已并入 `tests/functional/test_precision_modes.py` 与 `tests/scenarios/test_fit_fraction.py`，保留作独立定向工具） |
| `job_sanitize.sh` | 对单个 pytest 用例跑 compute-sanitizer memcheck（默认 `tests/scenarios/test_streaming_phsp.py::test_free_phsp_weighted_matrix_matches_resident`，可用 `SANITIZE_TEST=` 覆盖） |
| `debug_tests.sh` | 单卡调试作业：转发任意 pytest 参数（`--tb=long` 拿完整 traceback；默认跑 `tests/functional/test_precision_modes.py`，调试入口推荐 `tests/debug -m debug_core`） |
| `sync_to_cluster.sh` | 后备通道（集群无法访问 GitHub 时）：`pack` 生成 `build/cluster-sync/`（`tests/` + `scripts/cluster/`），`push`/`pull` 做文件级同步；`pull` 拉回 `log_*.out` |

> 常规多卡 pytest 门禁不在本目录：在仓库根跑 `scripts/run_tests_multigpu.sh`
> （`multigpu_parity.py` + `multigpu_results.py` + `tests/hardware/multigpu` 的 8–12 例；
> 单卡报告 `NOT_EVALUATED` exit 0，双卡 CI 用 `--require-multigpu`；超时记 `TIMEOUT`）。
> 单卡 GPU 门禁是 `scripts/run_tests_gpu.sh`（marker/目录驱动，按文件分批，失败保留完整日志，
> 附带 parity/results；不再手工维护 13 批）。

> SLURM 头（V100 节点）一律用：
> `#SBATCH --partition=gpu` `#SBATCH --qos=pwanormal` `#SBATCH --account=gpupwa`
>
> 资源：脚本用 `--cpus-per-task=16 --mem=50000` + `MAX_JOBS=8`（不要用
> `--mem-per-cpu=50000 --ntasks=1`：MaxMemPerCPU=40960 下只分到 2 个 CPU，CUDA 构建极慢）。
> gpu 分区 V100 队列常 100+ pending 时，可用空闲的 gpupwa A100-40GB（命令行覆盖）：
> `sbatch --partition=gpupwa --qos=pwadedicate --gres=gpu:a100:2 scripts/cluster/job_validate_all.sh`

## 集群一次性设置（把已有目录变成 git 仓库）

集群 CTPWA_ROOT（`/hpcfs/bes/gpupwa/bhxiang/pwatest/ctpwa`）如已是手工同步的文件拷贝，转换：

```bash
cd /hpcfs/bes/gpupwa/bhxiang/pwatest/ctpwa
git init . && git remote add origin git@github.com:BHXiang/ctpwa.git
git fetch origin
git diff origin/main --stat          # 先看本地与 GitHub 的差异（本地未入库修改会在此列出）
git checkout -f -B main origin/main  # 已跟踪文件以 GitHub 为准；.so/build/ 等 untracked 保留
```

> 注意：`checkout -f` 只覆盖**已跟踪**文件（源码/tests），不删除 untracked（`ctpwa.so`、
> `build/`、日志、`_gen_*.yml` 等运行产物都保留）。若集群源码有过未 push 的本地修改，
> 上面的 `git diff` 会先列出来，必要时自行备份。之后集群编译 `.so` 照旧：
> `MAX_JOBS=4 python3 setup.py build_ext --inplace`。
> 新测试体系的三层目录（`tests/debug`、`tests/functional`、`tests/scenarios`）与
> `tests/contracts`/`tests/hardware` 随 `git pull` 一并到位；旧根 `tests/test_*.py` 已退役。

## 日常流程（每次跑验证）

```bash
cd /hpcfs/bes/gpupwa/bhxiang/pwatest/ctpwa
git pull                      # 代码 + tests/（新三层目录）+ 本工具一次到位
sbatch scripts/cluster/job_validate_all.sh   # 日志 ./log_validate_all.out
```

> `job_validate_all.sh` 第 1 步是全量 `pytest tests`，报告写入
> `build/pytest-artifacts/validate-all-<runid>-{full,summary}.json`，并打印 skip 原因 /
> `NOT_EVALUATED`；第 3、3.5 步的 mem/perf 探针与第 4 步临时配置在 `tests/` 下生成
> `_gen_*.yml`（已被 gitignore），不污染跟踪文件。
>
> 双卡节点若只跑常规多卡门禁（不跑全量）：
> `bash scripts/run_tests_multigpu.sh --require-multigpu`（在 repo 根执行，带 provenance 校验）。

真实分析对照（可选）：

```bash
export CONFIG=/path/to/analysis/config.yml
sbatch scripts/cluster/job_validate_all.sh
```

日志回传本地（本机执行，走集群登录节点）：

```bash
bash scripts/cluster/sync_to_cluster.sh pull   # 拉到 scripts/cluster/logs/
# 或手动: scp 集群:.../log_validate_all.out .
```

后备同步（集群无法访问 GitHub 时）：

```bash
bash scripts/cluster/sync_to_cluster.sh pack   # 生成 build/cluster-sync/{tests,scripts/cluster}
rsync -av build/cluster-sync/ <user>@<host>:/hpcfs/bes/gpupwa/bhxiang/pwatest/ctpwa/
```

## 不再需要的手工同步

旧流程（tests_cluster/ 散文件 scp 到集群 tests/）已废弃：tests/ 已入库，集群是 git 仓库后
`git pull` 取代一切文件搬运。历史归档见仓库内 `tests_cluster/_archive_old_debug/` 与本地
`~/pwa/debug/tests_archive_*/`。
