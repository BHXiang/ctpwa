# v0.3.31rc2

预览版（Release Candidate）。在 `v0.3.31rc1` 基础上，将 wheel 构建使用的 ROOT 固定为 conda-forge `6.40.02`，避免 CI 自动跟随 conda 升级到 6.42 后在 6.40 环境上因 ROOT C++ ABI 不兼容而失败。

- CI 固定 `root=6.40.02` 并校验 `root-config --version`；
- `ctpwa.build_info()` 新增 `root_version`（构建期 ROOT 版本）；
- 文档明确 wheel 与构建 ROOT 版本绑定，集群/目标环境需使用同一版本（推荐在 ctpwa 的 conda env 中安装 `root=6.40.02`）。

数值计算逻辑相对 rc1 无变化。
