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
