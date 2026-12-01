# 拟合内循环性能：现状测量与优化清单

> 目的：给"矩阵化 + 共享中间量"这类优化一个**可验证的起点**。
> 没有数字就先改代码，是这个仓库历史上出现过"换写法导致慢几十倍"的原因。
> 测量工具：`scripts/bench_fitloop.py`（可存基线、可对比、可设减速阈值）。

## 1. 怎么测

```bash
# 记录基线（每个 backend × config 一份 JSON）
CTPWA_DEVICE=cuda python3 scripts/bench_fitloop.py tests/configs/flatte.yml \
    --reps 30 --out bench/gpu-flatte.json

# 与基线对比：任何一项超过 1.25× 直接退出码 1
CTPWA_DEVICE=cuda python3 scripts/bench_fitloop.py tests/configs/flatte.yml \
    --reps 30 --compare bench/gpu-flatte.json --max-slowdown 1.25
```

取 **median**，跳过 2 次 warmup，GPU 上每段前后 `torch.cuda.synchronize()`
（否则测到的是入队时间）。

## 2. 稳态数字（RTX 5060 / sm_120，2026-12）

| config | nv | nt | NLL | NLL+grad | Hessian |
|---|---|---|---|---|---|
| `simple` | 1 | 2 | 1.20 ms | 1.99 ms | **50.8 ms** |
| `flatte` | 1 | 3 | 4.03 ms | 2.83 ms | **82.6 ms** |
| `simple`（CPU） | 1 | 2 | 1.33 ms | 1.26 ms | 15.7 ms |

**使用模式（用户确认）**：BFGS 拟合用假 Hessian（只走 NLL+grad，几十~几百次迭代），
收敛后再用**真 Hessian polish ~100 次**。所以：

* 每次迭代的成本 = NLL+grad（1–3 ms）→ BFGS 阶段总成本很低；
* polish 阶段 = 100 × Hessian（~87 ms）= **~9 s**，这才是 Hessian 优化的目标；
* 而且 polish 每次 θ 都变 → **"缓存上次结果"没有收益**，必须降低单次 Hessian 成本。

**结论一：拟合内循环（NLL+grad）很薄**，1–3 ms/次；Hessian 是 NLL 的 **25–40 倍**。

## 3. Hessian 的 ~87 ms 花在哪（`flatte`，稳态，`CTPWA_PROF=1`）

> 记一笔方法论教训：原来的 `CTPWA_PROF` 检查点标错了——`H.reAmp` 实际测的是
> `rebuildPhspGram`，`H.phspM` 其实是 θ 段准备。我第一次读到的 27.7 / 14.0 就是被
> 这个错标签误导的。现在已经把 `reComputeAmps` 与 `rebuildPhspGram` **各自单独计时**
> （都带 `cudaDeviceSynchronize`，否则异步 kernel 会漏记）。

| 阶段 | 耗时 | 占比 | 说明 |
|---|---|---|---|
| **`rebuildPhspGram`** | **28.7 ms** | **33%** | 流式重算 phsp 振幅并累加 B̄ = Σ A A† |
| `UH vv` | 39.8 ms | 46% | data 11.2 + bkg 6.7（仅 100 事件！）+ **phsp 21.0** |
| θ 段准备 | 15.1 ms | 17% | 混合块/θθ 的前置 |
| `reComputeAmps` | **0.83 ms** | 1% | 比原以为的小 30 倍 |
| 合计 | ~87 ms | | |

**关键发现：phsp 振幅被算了两遍。**

* `rebuildPhspGram` 扫一遍 phsp（10k 事件）算出 B̄ —— 28.7 ms；
* `computeUnifiedHessian` 的 phsp 段又扫一遍同样的 phsp 事件 —— 21.0 ms。

两者用的是同一批 phsp 事件、同一份 θ，中间量（每事件的振幅向量）完全可以共用。

**另一个异常**：`UH bkg` 只有 100 个事件却要 6.7 ms，而 data 1000 事件 11.2 ms。
按事件数线性拟合，每次 `computeUnifiedHessian` 调用的固定开销约 **6 ms**（临时 buffer
分配 + kernel 启动），而现在被调了 3 次。

## 4. 优化清单（按 收益/风险 排序）

### 已完成

| 步骤 | 内容 | 实测 |
|---|---|---|
| **Step 1** | 合并 data+bkg 两次 `computeUnifiedHessian` 为一次（bkg 紧接 data，权重在 host 侧拼 `[w_data, -w_bkg]`） | `UH-call data+bkg` **8.9 ms**（原 data 11.2 + bkg 6.7 = **17.9 ms**）；Hessian 总量 82.6 → **77.7 ms**（×0.94）；`bench --compare` 全项 ok；CPU/GPU A/B 均一致 |

### 阶段 3 进展（FitWorkspace）

| 提交 | 内容 | 门禁 | bench(CPU) | bench(GPU) | A/B |
|---|---|---|---|---|---|
| `e4f2bbc` | 每卡 Hessian 累加缓冲 → `DevBuffer` | ✅ | ×1.02/1.09/1.07 | — | ✅ |
| `e209e3e` | 新增 `HessianWorkspace`；θ 分支 4 缓冲 | ✅ | ×0.93/1.01/1.04 | — | ✅ |
| `6e5e60c` | 约束投影 + phsp 归一化缓冲 | ✅ | ×0.92/1.10/1.07 | — | ✅ |
| `119c742` | 二次型 matvec + 合并权重 | ✅ | ×1.01/1.04/1.09 | — | ✅ |
| `6f7ea66` | 耦合分支梯度缓冲（`FullHessian.cu` 裸分配归零） | ✅ | ×0.89/1.04/1.18 | 0.79/1.02/**0.90** | ✅ |
| `d4f7270` | NLL 持久工作区 → DevBuffer（保住"够用不重分配"） | ✅ | ×0.97/1.05/1.02 | **0.42**/0.79/0.92 | ✅ |

| `9cfeede` | 写出分块缓冲 → `OutputWorkspace`；窗口按空闲显存定 | ✅ | — | — | ✅（GPU write_result 20 passed） |
| `a6ec199` | 窗口算术 host 单测 + 修 test_dev_buffer | ✅ | — | — | — |
| `dd6d306` | `HessianWorkspace` 提升为 analysis 成员（复用 + 隔离） | ✅ | ×1.02/1.13 | 0.91/0.80/**0.91** | ✅ |

`d4f7270` 在 GPU 上 NLL 从 4.03 → **1.7~2.3 ms**（多次重复 1.69/1.76/2.29）。
原因不是"加了缓存"，而是**原来那套 `w_buf_sizes` / `alloc_sz` 判断在某些路径上与
实际缓冲对不上**，导致每次 forward 重新 cudaMalloc；改成读 `DevBuffer::size()` 后
判断恒正确。这类"大小变量与指针分离"的 bug 正是这次所有权改造顺带消灭的。

`src/fit/FullHessian.cu` 里 `cudaMalloc(&` / `cudaFree(` 的 grep 计数已经为 **0**。

后面的阶段 3 待办：NLL 的 `NLLPersistentWorkspace`（持久缓冲，改成 DevBuffer 时要保住
"跨调用复用"的语义，不能每次 forward 重新分配）、输出路径的上转窗口、以及
workspace 跨调用复用 + 按 analysis 隔离。

### 2b 修正版（已做）：换掉病态 cuBLAS 调用

**原计划的前提是错的。** 我以为"phsp 振幅算了两遍"，实测：`rebuildPhspGram` 与
Hessian 的 phsp 段都是读**常驻**的 `d_all_amplitudes`，没有重复计算。

profile 分段（copy/scale/gemm）显示真正的浪费：

| 段 | 耗时 |
|---|---|
| copy | 2.3 ms |
| scale | 0.05 ms |
| **gemm（cuBLAS cgemm）** | **24.5 ms** |

nA=1、K=30000 的 cgemm 在这张卡上要 24.5 ms，而 K=300000 只要 0.035 ms
（`torch.mm` 复现同样的病态：nA=1/K=30k 384 ms，nA=8 同 K 反而 0.66 ms）——
cuBLAS 的启发式给这个形状选了灾难性的 kernel。

改用自家 kernel（每个 (i,j) 一个工作项、按事件顺序累加）：

| 指标 | 前 | 后 |
|---|---|---|
| `rebuildPhspGram` | 28.4 ms | **8.4 ms** |
| **Hessian total（GPU bench）** | **82.6 ms** | **56.5 ms（×0.68）** |
| NLL / grad | — | ×0.69 / ×0.91 |

限制：只对 `n_amplitudes == 1` 生效（nA>1 时 trans 折叠的布局与内核假设不一致，
实测 with_trans 的 Hessian 差 1e-1 量级），nA>1 仍走 cuBLAS。

### 待做（原清单保留）

### A. 合并三次 `computeUnifiedHessian` 调用（低风险，预计 −10~13 ms）

data / bkg / phsp 三段共用同一套 block 临时缓冲。现在每段都重新 `cudaMalloc` + 启动
同一组 kernel。改成一次调用传入三段（不同 `default_weight` 与事件偏移），固定开销从 3 份变 1 份。
**判据**：`H.vv-bkg` 的每事件成本应回落到与 data 同量级。

### B. phsp 单遍融合（中高风险，**预计 −20 ms，收益不依赖调用模式**）

把 `rebuildPhspGram` 与 `computeUnifiedHessian` 的 phsp 段合成**一次**遍历：
每个 phsp chunk 算一次振幅，同时累加 B̄ 和 Hessian 的 phsp 项。省掉重复的 21 ms。
注意：不能改成"把 phsp 振幅常驻"——那正是用户指出的显存压力来源，必须保持分块流式。

### B'. Hessian 复用 NLL 刚算过的中间量（中风险，仅当 Hessian 被重复调用）

用户的实际流程是 BFGS 拟合 + 收敛后用真 Hessian polish ~100 次，**每次 θ 都变**，
所以"版本戳复用"收益为零；这条只对 Minuit Hesse 这类同 θ 多次求导的场景有用。
原本设想的那 42 ms 重复（
NLL 前向刚刚做过同样的事。做法是给 `analysis` 加一个**θ 版本戳**：

```text
getNLL   → 若 θ 变了：reComputeAmps + 更新版本戳
getHessian → 版本戳一致则跳过 reAmp/phspM
```

风险主要在缓存失效判断：θ 必须**逐值比较**（或由设置 θ 的唯一入口递增版本号），不能用
"指针变了"这种粗糙判据。**这一条只有在 Minuit `Hesse`/误差估计这类"同 θ 多次 Hessian"
的场景才有收益；如果每次 Hessian 都换 θ，收益为零**——所以先测真实调用模式再决定。

### C. vv 块矩阵化（中高风险，收益取决于形状）

当前每事件算 `dS`（一阶）与 `d2S`（二阶，Npr²）再累加。Npr≤16、nSL 与 nPolar 都不大时，
可以把每个 block 的 `R[e][j] = ∂I/∂θ_j` 物化成 `nEv × Npr` 矩阵，二阶项用 `Rᵀ·diag(w)·R`
类的 GEMM 折叠。收益要实测：**当 nEv ≫ Npr 时是纯赚**，当 Npr 接近 nEv 时物化反而更贵。

### D. `freeParams` 的 d_F 表（显存换时间，需先定策略）

`d_F` 表 = `nEv × nSL × nFree × nSigma × 16 B`。它被 `resonanceGradient` 读、被 Hessian 重算。
可选策略：
- **常驻**：省一次重算，但大统计量下显存吃紧（用户已指出这点）；
- **分段流式**：按 batch 重算，峰值降下来但每 batch 多一次 AD；
- **按需**：当前做法。

选哪条取决于"显存余量 vs 每轮多算一次 AD"的实测比值，**不能拍脑袋**。

## 5. 本次没有做的事（以及为什么）

没有改动任何 kernel 或工作区结构——上面的 A/B 都需要先知道**真实的 Hessian 调用模式**
（一次？每轮？Minuit Hesse 期间？），而这一点我在本机无法代表真实 workload。
先把测量工具和分解留下来，下一步按 A → B → C 的顺序做，每步都用
`scripts/bench_fitloop.py --compare` 卡住 1.25× 的减速阈值。

## 6. 结构化 vs 优化：先做哪个

问题：`computeUnifiedHessian` 现在住在 `src/amplitude/AmpGen.cu`（AmpCalc 的成员），
但语义上属于 `fit/`。要不要先把它搬过去再优化？

**实测它现在的依赖**：607 行、引用 10 个 AmpCalc 成员
（`blocks_ / slots_ / cas_list_ / res_dF_count_ / d_param_map_ / h_templates_ /
conjugate_broadcast_ / var_equal_ghosts_ / float_amps_ / float_out_`）、启动 7 个 kernel。

这 10 个成员里，`blocks_ / slots_ / cas_list_ / h_templates_` 就是"振幅怎么拼"的
内部状态——也就是说 **UH 现在是"拿着 SL 表在算导数"，不是一个干净的 fit 层函数**。
直接搬 = 给 AmpCalc 造一个几乎等于它自己的 ctx，属于"搬了个空壳"。

**结论：分两类处理。**

| 步骤 | 该不该先结构化 | 理由 |
|---|---|---|
| Step 1 合并三次 `computeUnifiedHessian` 调用 | **不需要**，可以直接做 | 只动 `FullHessian.cu` 的调用点和 UH 的入参，与模块归属无关 |
| Step 2 phsp 单遍融合 | **需要**，但只抽一条缝 | 融合的前提是"按 chunk 产出 phsp 振幅"这个接口独立出来；抽这条缝本身就是结构化，且它同时是优化的前提 |
| UH 整体搬进 `fit/` | **先别做** | 要先把 SL 表/共振导数的访问变成显式接口（P4 里同款 ctx 手法），那是独立的一步，和速度无关 |

所以顺序是：

1. **Step 1**（合并调用，纯优化，独立）
2. **Step 2a**（抽出"phsp 振幅 chunk 源"接口 → 结构化）
3. **Step 2b**（用 2a 做单遍融合 → 优化）
4. 之后才是 UH 的模块搬迁，或按需做 vv 矩阵化

先把优化做在"该在的位置"上，再搬，避免同一段 607 行代码改两遍。

## 7. 阶段 3 的所有权判据（小结）

每一处"裸指针 → 所有权对象"都按同一条判据做：

1. **谁分配、谁释放**：`DevBuffer` 记住分配时的设备，析构在**同一张卡**上释放，
   不再依赖"调用方先把 current device 切回去"。
2. **复用判据用 `size()`，不用旁边的大小变量**。实测 `d4f7270` 之所以让 GPU NLL
   从 4.03 → 1.7 ms，就是因为原来的 `w_buf_sizes` / `alloc_sz` 与实际缓冲不同步，
   导致每轮 forward 重新 `cudaMalloc`。**"大小变量与指针分离"本身是 bug 温床**。
3. **作用域即生命周期**：调用内的临时缓冲（`HessianWorkspace` 的 vv/θ 段）随调用结束
   释放；跨调用要复用的（NLL 持久缓冲、Hessian 复用缓冲）挂在 `analysis` 上，
   `release()` 统一回收 → 多 analysis 交替调用互不影响。
4. **窗口类缓冲按空闲显存定尺寸并可通过 `CTPWA_PROF` 诊断**（`writeResultWindowEvents`）。
5. **异常安全**：任何提前 return / 抛异常都不再漏缓冲（原来靠"在后面某处 free"）。
