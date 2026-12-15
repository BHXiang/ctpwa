# v0.3.30

## 修复

- **`writeResult` / `writeInterfResult` 的逐事件输出应用 `phsp_weights`**：
  Plot 的 `hfit`、`h_<分波>`，`saved_weight` 树的 `totalweight` / 逐分波权重，
  以及 `writeInterfResult` 的逐事件 total/partial/interf 都与 NLL 的 `Σ w·|A|²`
  同口径。此前带权 phsp（效率修正/加权 MC）的模型谱形与逐事件权重是无权的。
- **`legends` 规则按占位符中间态匹配**：`legends` 列表顺序与 `DecayChains`
  下 channel 顺序不一致时，不再把规则错配给别的链并静默丢掉后续链图例。
  `example/plot.py` 有实际分波曲线时直接用曲线自身的 handle 建图例，
  `legends` 条数不足时也不会把后面的分波从图例里漏掉。
