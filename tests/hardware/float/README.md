# hardware/float

原生 `CTPWA_COMPLEX=float` 构建的 opt-in 回归由 `scripts/run_tests_float.sh` 驱动：

- 需要原生 float `.so` 的用例（`native_float` marker）：`tests/scenarios/test_native_float.py`；
- 触及 float 上转 / 矩阵 / 写出路径的用例：`tests/scenarios/test_streaming_phsp.py`、
  `tests/scenarios/test_fit_fraction.py`、`tests/functional/test_fit_fraction_api.py`、
  `tests/functional/test_write_robustness.py`。

这些用例在默认 double 构建上由 `native_float` / staging 选择自然 skip，不放进默认 L1–L3 门禁；
float 构建门禁按 `scripts/run_tests_float.sh` 的显式目标列表运行并保留报告。
float 构建的专项 job/日志放 `build/pytest-artifacts/`，不把二进制按架构缓存进本目录。
