# hardware/real_data

集群真实数据子集的门禁入口：

- 用例：`tests/scenarios/test_real_data.py`（`real_data` marker，缺 `tests/data/real_*.dat` 时 auto-skip）；
- 数据准备：`tests/prepare_real_data.py`（集群上运行，产物在 `tests/data/real_*.dat`）；
- 拟合基准：`tests/fit_benchmark.py` 生成 `tests/golden/fit_real.txt`。

真实数据结果只在本目录/作业日志归档证据，不随库提交；默认本地/PR 门禁只验证 auto-skip 语义。
