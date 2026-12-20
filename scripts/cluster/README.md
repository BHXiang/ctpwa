# scripts/cluster —— 集群（多 GPU 节点）验证工具

本目录随 repo 入库：**集群上 `git pull` 一次即可获得全部工具与 tests/，无需再手工 scp**。
probe 脚本均按"自身所在目录"定位（job 脚本内 `HERE=` 解析），不依赖手工摆放位置。

| 文件 | 用途 |
|---|---|
| `job_validate_all.sh` | 统一验证作业：先重编 `_cuda.so`（避免 git pull 后跑旧库），再跑全量 pytest + 三档数值一致性 + mem_probe 显存 + perf_probe 性能 + 多卡 NLL/梯度及派生量一致性 + 可选真实分析 CONFIG 单步 NLL。SLURM 双卡（默认 v100:2；gpupwa 空闲 A100 可用命令行覆盖，见下） |
| `multigpu_parity.py` | 多卡一致性断言：子进程 `CUDA_VISIBLE_DEVICES=0` 取单卡参考，与 N 卡结果的 NLL/全梯度逐项比（超差 exit 1）。单卡机器自动跳过，`MGP_FORCE=1` 可强制自检脚本本身 |
| `multigpu_results.py` | 1 卡 vs N 卡的加权 rec/gen 矩阵、误差、N/W、streaming Gram、单事件 truth 及内部 Hessian 对照；同时检查 `reCalcAmp` 设备恢复和故障后的 NLL。超差 exit 1，`MGR_FORCE=1` 可做 1卡/1卡自检 |
| `mem_probe.py` | 分阶段显存探针（config 解析/积分/A/hessian），物理卡 nvidia-smi 交叉核对 |
| `perf_probe.py` | 各段耗时/显存基准（NLL ×10 / Hessian ×3） |
| `ff_eff_probe.py` | float 档 FF/EFF/writeResult 冒烟（单测已并入 test_float_mode.py，保留作独立工具） |
| `sync_to_cluster.sh` | 后备通道（集群无法访问 GitHub 时）：pack/push/pull 文件级同步；`pull` 模式可拉回 `log_*.out` |
| `debug_tests.sh` | 单卡调试作业：转发任意 pytest 参数（`--tb=long` 拿完整 traceback） |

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

## 日常流程（每次跑验证）

```bash
cd /hpcfs/bes/gpupwa/bhxiang/pwatest/ctpwa
git pull                      # 代码 + tests/ + 本工具一次到位
sbatch scripts/cluster/job_validate_all.sh   # 日志 ./log_validate_all.out
```

> 单卡 GPU 门禁 `scripts/run_tests_gpu.sh` 现在也会在 13 批之后自动调用
> `multigpu_parity.py` 与 `multigpu_results.py`（单卡自动跳过，双卡实际断言）；
> `job_validate_all.sh` 里仍单独跑第 5/5.5 步，两者幂等。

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

## 不再需要的手工同步

旧流程（tests_cluster/ 散文件 scp 到集群 tests/）已废弃：tests/ 已入库，集群是 git 仓库后
`git pull` 取代一切文件搬运。历史归档见仓库内 `tests_cluster/_archive_old_debug/` 与本地
`~/pwa/debug/tests_archive_*/`。
