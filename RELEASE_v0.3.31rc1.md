# v0.3.31rc1

预览版（Release Candidate）。在 `v0.3.30` 之后合并了模型-运行期重构与 ToyMC GPU 批处理：

- 独立 `decayinfo` / `dev` / `analysis` / `toymc` 公共门面与 `_internal` 诊断接口；
- PR1 direct total intensity（自动 direct/cuBLAS 分发）；
- PR2 任意 θ forward-only（value kernel）、device-intensity 与 device-momenta；
- PR3 内部 GPU mask/compaction 舍选（默认 host；`CTPWA_TOYMC_SAMPLER=gpu` 可选）；
- 三层 pytest 测试体系与本地/集群门禁脚本；
- native float 构建修复与 session-69ecb397 复审加固。

该版本为预览版，用于验证 wheel 构建/发布流程与近期重构；正式版将在后续发布。
