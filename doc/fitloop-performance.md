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

**结论一：拟合内循环（NLL+grad）很薄**，1–3 ms/次；Hessian 是 NLL 的 **25–40 倍**。

## 3. Hessian 的 84 ms 花在哪（`flatte`，稳态，`CTPWA_PROF=1`）

| 阶段 | 耗时 | 占比 | 说明 |
|---|---|---|---|
| `H.reAmp` | 27.7 ms | **33%** | `reComputeAmps`：按当前 θ 重算全部振幅 + d_F 表 |
| `H.phspM` | 14.0 ms | **17%** | `rebuildPhspGram`：重建 B̄（Σ A A† 的 phsp 加权矩阵） |
| `H.vv` | 39.0 ms | 46% | 统一 Hessian 的 vv 块：data 10.3 + bkg 6.6 + phsp 20.4 |
| `H.vth+θθ+cpl` | 3.5 ms | 4% | 混合块与耦合块 |

同一份 profile 里 NLL 前向的分解（稳态）：

```
f.reAmp+T 0.97 | f.phspFactor+dPvec 0.32 | f.nll 0.65 | f.gradRes 0.37   (合计 ~1.3 ms)
```

### 一个立刻可见的异常

`H.vv-bkg` 只用 **100 个事件**却花了 **6.6 ms**，而 `H.vv-data` 用 1000 个事件花 10.3 ms
（每事件 10.3 µs）。bkg 的每事件成本是 data 的 **6.5 倍** → 说明这块不是算法成本，
而是**每次 `computeUnifiedHessian` 调用的固定开销**（每块的临时 buffer 分配 + 多次 kernel 启动）。
`computeUnifiedHessian` 目前被调 3 次（data / bkg / phsp），固定开销 ×3。

## 4. 优化清单（按 收益/风险 排序）

### A. 合并三次 `computeUnifiedHessian` 调用（低风险，预计 −10~13 ms）

data / bkg / phsp 三段共用同一套 block 临时缓冲。现在每段都重新 `cudaMalloc` + 启动
同一组 kernel。改成一次调用传入三段（不同 `default_weight` 与事件偏移），固定开销从 3 份变 1 份。
**判据**：`H.vv-bkg` 的每事件成本应回落到与 data 同量级。

### B. Hessian 复用 NLL 刚算过的中间量（中风险，预计 −42 ms，仅当 Hessian 被重复调用）

`H.reAmp + H.phspM = 42 ms`（占 50%）在"同一 θ 下连续算 Hessian"时是纯重复：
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
