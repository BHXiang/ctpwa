# pytest 三层重构执行约定（实施期工作文档）

> 设计依据：`doc/pytest-development-guide.md`（v4）。本文是执行期协作约定，
> 记录目录/marker/support 接口、迁移纪律与验证方式，供并行迁移子任务对齐；
> 迁移完成后由最终报告取代/精简。

## 1. 目录与 marker（已落地）

```text
tests/
  conftest.py          # 全局 fixtures / 自动层 marker / 环境快照 / 报告 hook（勿改）
  support/             # 共享 helper（勿改；缺 helper 先本地实现并告知 lead）
    paths.py configs.py params.py root_io.py fd.py ledger.py static_audit.py
    perf.py artifacts.py reporting.py asserts.py golden.py multigpu.py provenance.py
  debug/               # L1：debug_core（≤60s） + debug_extended（其余）
  functional/          # L2：功能/数值/API + perf smoke
  scenarios/           # L3：物理过程/状态/IO
  contracts/           # 静态/架构/文档/构建合同（三层之外）
  hardware/            # 非默认硬件/审计/多卡专项
    multigpu/ audit/ float/ real_data/
```

- 层 marker 由 `conftest.py` 按目录自动附加（`debug` / `functional` / `scenario` / `contract`）；
  `hardware/` 自动加 `hardware`，`hardware/multigpu/` 自动加 `multigpu`，`hardware/audit/` 自动加 `audit`。
- 正交 marker（写在 `pytestmark` 或单测上）：`debug_core`、`cpu_only`、`cuda_required`、
  `multigpu`、`large_mem`、`native_float`、`real_data`、`cuda_artifact`、`perf`、`slow`、
  `statistical`、`internal`、`audit`。
- 后端选择：**不标 `cpu_only`/`cuda_required` 即后端通用**，用 `dev` fixture；
  真 GPU 必需才标 `cuda_required` + 用 `cuda_device`；CPU 构建专属标 `cpu_only`。
- 旧 `skipif(CPU_BUILD, ...)` / `skipif(backend != cuda)` 改用对应 marker（由 conftest 自动 skip）。

## 2. support 接口速查

```python
from support.paths import REPO_ROOT, TESTS_DIR, CONFIGS_DIR, DATA_DIR, GOLDEN_DIR, \
    BASELINES_DIR, ARTIFACTS_DIR, PYTEST_ARTIFACTS_DIR, config_path, data_path
from support.params import SEED, make_params, coupling_from_params, complex_dtype
from support.configs import read_config, write_config, derive_config, replace_exact, \
    inject_precision, absolutize_data_paths
from support.root_io import unified_params, root_keys, read_interference_matrix, \
    read_root_matrices, read_saved_weight, resident_phsp_numpy, fit_fraction_matrix, matrix_errors
from support.golden import load_golden, save_golden
from support.fd import compare_hessian, eig_min_report, fd_hessian, analysis_grad_fn, ...
from support.ledger import fit_plan, memory_ledger, alloc_ledger, ledger_rows, region_bytes, ...
from support.static_audit import strip_comments, mask_strings, includes, \
    build_local_include_index, transitive_reaches, external_includes, read_repo, rel_repo_path
from support.asserts import assert_close, assert_finite, assert_all
from support.artifacts import set_context, write_context_artifact
from support.perf import measure, evaluate, write_results, enforce, ...
from support.multigpu import require_multigpu, per_gpu_layout, single_gpu_reference, assert_1vsN
```

- fixtures：`dev`（后端自适应）、`cuda_device`/`device`（真 GPU）、`make_analysis`/`shared_analysis`
  （session 共享，只读查询）、`fresh_analysis`（function 新建 + teardown release，状态/write/注入用）、
  `base_params`、`config_paths`、`real_data_available`、`cpu_device`。
- **禁止** `from conftest import ...`；全部改为从 `support.*` 导入。
- **禁止** `Path(__file__).resolve().parent / "configs"` 之类相对定位；改用 `support.paths`。
- 临时配置/输出一律 `tmp_path` / `tmp_path_factory`；**禁止** import 期写仓库文件。
- `make_params` 已在 CPU 生成再 `.to(device)`；跨后端比较统一用它或 `coupling_from_params`。
- 环境变量用 `monkeypatch.setenv`；需要手动设置时确保测试内恢复（conftest 另有快照兜底）。

## 3. 迁移纪律

1. **保留旧测试函数名**：迁移/拆分的测试函数优先沿用原名，便于 invariant 覆盖清单逐项核对；
   只有旧测试被合并/重写或 L1 新增最小 smoke 时才起新名。拆分/合并/改名必须在汇报里列出
   `旧文件::旧测试 → 新文件::新测试`。
2. **旧文件暂不删除**：`tests/test_*.py` 根目录文件由 lead 在所有迁移完成并核对后统一删除。
   子任务只创建/编辑自己负责的新文件，**不要**动其他子任务的 target，也不要改
   `tests/conftest.py`、`pyproject.toml`、`tests/support/*`、`scripts/*`、`doc/*`。
3. **静态扫描进 `contracts/`**：源码/AST/docstring/头文件/架构/构建产物检查不要留在行为测试里；
   从你负责的旧文件中抽出到指定 `contracts/test_*_static.py`（或任务指定的 contracts 文件），
   断言语义而非空白/文案细节；公共 helper 用 `support.static_audit`。
4. **行为断言不丢失**：迁移优先保语义；不因"重构"删除尚未被替代的断言。确需删除/合并时说明理由。
5. **清理环境/产物副作用**：旧测试写 `tests/outputs`、`tests/configs/_gen_*.yml`、不恢复的 env、
   模块级 analysis 缓存等，能在迁移时一并修掉就修（用 `tmp_path`、`fresh_analysis`、`monkeypatch`）；
   不改变数值判据与测试覆盖。
6. **慢/统计/内部/硬件标 marker**：如实的 `slow`、`statistical`、`internal`、`perf`、`hardware` 等；
   `internal` 用于任何使用 `_fit_plan`/`_memory_ledger`/`_alloc_ledger`/`_internal` 的测试。
7. **验证**：只跑自己负责的新文件（从仓库根运行 `CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest <targets> -q --tb=short`；
   GPU-only 用例在 CPU 构建应 auto-skip）。确保收集数与迁移前同文件用例数一致（拆分后合计），
   无 collection error、无仓库产物残留。汇报中给命令、passed/skipped/failed 数与 warning。

## 4. 汇报格式（子任务完成时）

```text
TASK: <id>
TARGETS: <new files>
MAPPING: old_file::old_test -> new_file::new_test (仅拆分/合并/改名；其余按原名迁移)
COUNTS: old <N> -> new <M>（按目标文件）
VALIDATION: <command> -> <passed/skipped/failed>
DEFERRED/ISSUES: ...
```

## 5. 常用命令

```bash
# 单文件
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/functional/test_x.py -q --tb=short
# 分层 marker 检查
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/debug -m debug_core -q
# 只收集
CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests/functional/test_x.py --collect-only -q
```
