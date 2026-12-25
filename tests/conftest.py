"""ctpwa pytest 全局 fixtures / marker / 环境隔离（doc/pytest-development-guide.md §9.1）。

约定：
- 层由目录决定（``debug/`` / ``functional/`` / ``scenarios/`` / ``contracts/``），
  ``pytest_collection_modifyitems`` 自动附加层 marker；``hardware/`` 自动加
  ``hardware``，``hardware/multigpu/`` 自动加 ``multigpu``，``hardware/audit/``
  自动加 ``audit``。
- 后端选择用排除法：不标 ``cpu_only``/``cuda_required`` 的测试是**后端通用**的，
  用 ``dev`` fixture，CPU/CUDA 构建都应运行。
- 业务 helper 全部在 ``tests/support/``；conftest 只放全局 fixture、marker 与运行期
  环境管理。
- 过渡期仍把 cwd 固定到 ``tests/``（config 内 ``./data/...`` 相对路径依赖它）；
  新测试请用 ``support.paths`` 的绝对路径，不要新增 cwd 依赖。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
# 保证从任意 cwd 运行 pytest 都导入仓库内 ctpwa（而不是 site-packages 旧安装）
for _p in (str(REPO_ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# rootio 运行期 fixture：缓存/日志落在仓库 build/ 下（本机 $HOME/.cache 可能只读；
# 受限环境里 /tmp 也可能不跨调用持久，仓库内 build/ 可写且可复现）。只设默认值，
# 不覆盖用户/CI 显式设置的 CTPWA_ROOTIO_CACHE。
os.environ.setdefault("CTPWA_ROOTIO_CACHE", str(REPO_ROOT / "build" / "rootio_cache"))

from support import artifacts, reporting  # noqa: E402
from support.params import make_params  # noqa: E402
from support.paths import CONFIGS_DIR, DATA_DIR  # noqa: E402

# ---------------------------------------------------------------------------
# 后端 / 构建事实
# ---------------------------------------------------------------------------
try:
    import ctpwa

    CPU_BUILD = ctpwa.backend() == "cpu"
    INFO = dict(ctpwa.build_info())
except Exception as _exc:  # noqa: BLE001
    CPU_BUILD = False
    INFO = {}
    _IMPORT_ERROR = _exc
else:
    _IMPORT_ERROR = None

_CUDA_AVAILABLE = bool(torch.cuda.is_available())
_CUDA_COUNT = int(torch.cuda.device_count()) if _CUDA_AVAILABLE else 0
_COMPLEX_BYTES = int(INFO.get("complex_bytes", 16))
_REAL_DATA = (DATA_DIR / "real_phsp.dat").exists() and (
    DATA_DIR / "real_data.dat"
).exists()


def is_cuda_build() -> bool:
    return not is_cpu_build()


def is_cpu_build() -> bool:
    return bool(CPU_BUILD)


def _total_gpu_memory_gb() -> float:
    if not _CUDA_AVAILABLE:
        return 0.0
    try:
        return torch.cuda.get_device_properties(0).total_memory / 1024**3
    except Exception:  # noqa: BLE001
        return 0.0


# ---------------------------------------------------------------------------
# 层 / 正交 marker 自动附加 + 环境 skip
# ---------------------------------------------------------------------------
_LAYER_DIRS = {
    "debug": "debug",
    "functional": "functional",
    "scenarios": "scenario",
    "contracts": "contract",
}


def _auto_markers_for_path(path: Path) -> list[str]:
    try:
        rel = path.resolve().relative_to(TESTS_DIR.resolve())
    except ValueError:
        return []
    parts = rel.parts
    if not parts:
        return []
    out: list[str] = []
    top = parts[0]
    if top in _LAYER_DIRS:
        out.append(_LAYER_DIRS[top])
    if top == "hardware":
        out.append("hardware")
        rest = "/".join(parts[1:])
        if "multigpu" in rest:
            out.append("multigpu")
        if "audit" in rest:
            out.append("audit")
        if "large_mem" in rest:
            out.append("large_mem")
    return out


def _env_skip_reason(markers: set[str]) -> str | None:
    if "cpu_only" in markers and not CPU_BUILD:
        return f"cpu_only: 仅 CPU 后端构建（当前 backend={INFO.get('backend')}）"
    if "cuda_required" in markers:
        if not (_CUDA_AVAILABLE and INFO.get("backend") == "cuda"):
            return (
                "cuda_required: 需要 CUDA 后端与可用 GPU"
                f"（backend={INFO.get('backend')}, cuda_available={_CUDA_AVAILABLE}）"
            )
    if "multigpu" in markers:
        if not (_CUDA_AVAILABLE and INFO.get("backend") == "cuda" and _CUDA_COUNT >= 2):
            return (
                f"multigpu: 需要 >=2 张 CUDA GPU（可见卡数={_CUDA_COUNT}, "
                f"backend={INFO.get('backend')}）"
            )
    if "large_mem" in markers:
        mem_gb = _total_gpu_memory_gb()
        if (
            INFO.get("backend") != "cuda"
            or not _CUDA_AVAILABLE
            or mem_gb < 39.0
        ):
            return (
                f"large_mem: 需要 >=40GB 级 GPU"
                f"（backend={INFO.get('backend')}, cuda_available={_CUDA_AVAILABLE}, "
                f"total={mem_gb:.1f}GB）"
            )
    if "native_float" in markers and _COMPLEX_BYTES != 8:
        return (
            "native_float: 需要原生 CTPWA_COMPLEX=float 构建"
            f"（complex_bytes={_COMPLEX_BYTES}）"
        )
    if "real_data" in markers and not _REAL_DATA:
        return (
            "real_data: 缺少 tests/data/real_phsp.dat / real_data.dat"
            "（集群上先跑 prepare_real_data.py）"
        )
    return None


def pytest_itemcollected(item):
    """在 `-m` 过滤（pytest_collection_modifyitems）**之前**附加自动 marker。

    `pytest_itemcollected` 逐项收集时触发；若放到 `pytest_collection_modifyitems`
    里（尤其 trylast），`_pytest.mark` 的 deselect_by_mark 会先执行，`-m debug`
    /`-m functional` 这类按目录自动 marker 的选择会全部失配。
    """
    path = getattr(item, "path", None) or Path(str(item.fspath))
    markers = {m.name for m in item.iter_markers()}
    for name in _auto_markers_for_path(path):
        if name not in markers:
            item.add_marker(getattr(pytest.mark, name))
            markers.add(name)
    reason = _env_skip_reason(markers)
    if reason:
        item.add_marker(pytest.mark.skip(reason=reason))


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    # 此时 items 已由 pytest 的 -m/-k 过滤完毕，报告只记录真正被收集的用例。
    reporting.on_collection(config, items)


def pytest_runtest_logreport(report):
    # config 不在 report 里；由 pytest_configure 存到模块级当前 config。
    cfg = _CURRENT_CONFIG[0]
    if cfg is not None:
        reporting.on_logreport(cfg, report)


_CURRENT_CONFIG = [None]


def pytest_configure(config):
    _CURRENT_CONFIG[0] = config


def pytest_sessionfinish(session, exitstatus):
    reporting.finish(session.config, exitstatus)


# ---------------------------------------------------------------------------
# 会话级环境：cwd + CTPWA_* 快照/恢复
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session", autouse=True)
def _chdir_tests_dir():
    """过渡期：将 cwd 固定到 tests/（config 内相对数据路径依赖它）。"""
    old = os.getcwd()
    os.chdir(TESTS_DIR)
    yield
    os.chdir(old)


@pytest.fixture(autouse=True)
def _restore_ctpwa_env():
    """只快照/恢复本测试改变的 CTPWA_* 变量（不做 blanket 清空）。

    保护用户的 CTPWA_DEVICE/精度/调试开关；同时防止测试设置的环境变量泄漏到
    后续测试（顺序/并行敏感问题）。
    """
    before = {k: v for k, v in os.environ.items() if k.startswith("CTPWA_")}
    artifacts.clear_context()
    yield
    after = {k: v for k, v in os.environ.items() if k.startswith("CTPWA_")}
    for k in after.keys() - before.keys():
        os.environ.pop(k, None)
    for k, v in before.items():
        if after.get(k) != v:
            os.environ[k] = v
    artifacts.clear_context()


@pytest.fixture(autouse=True)
def _restore_shared_analysis_state():
    """恢复 session 共享 analysis 的 recorded theta（防跨用例状态污染）。

    ``getNLL``/``getHessian``/``reCalcAmp`` 会把 analysis 的 recorded theta 更新为
    传入参数；FD/拟合/扰动 θ 的用例若直接复用共享 ``make_analysis``，会把扰动后的
    θ 留给后续用例（``getFitFractions``/``getEfficiency`` 读 recorded theta），在
    单进程全量 ``pytest tests`` 中表现为顺序依赖失败。这里在 teardown 把被改写的
    共享 analysis 复位到名义 θ；真正的状态型用例仍应优先用 ``fresh_analysis``。
    """
    yield
    for guard in list(_SHARED_GUARDS):
        try:
            guard.restore()
        except Exception:  # noqa: BLE001 - 恢复失败不掩盖原测试结论
            pass


# ---------------------------------------------------------------------------
# 配置路径
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def config_paths():
    return {
        "simple": str(CONFIGS_DIR / "simple.yml"),
        "no_trans": str(CONFIGS_DIR / "no_trans.yml"),
        "with_trans": str(CONFIGS_DIR / "with_trans.yml"),
        "with_deep_trans": str(CONFIGS_DIR / "with_deep_trans.yml"),
        "hess_mult": str(CONFIGS_DIR / "hess_mult.yml"),
        "static_nodes": str(CONFIGS_DIR / "static_nodes.yml"),
    }


def _resolve_config_arg(config_key, fit_mode: int = 0, **kwargs):
    """配置键/文件名/绝对路径 → ctpwa.analysis 参数。"""
    key = str(config_key)
    if key in ("simple", "no_trans", "with_trans", "with_deep_trans",
               "hess_mult", "static_nodes"):
        path = CONFIGS_DIR / f"{key}.yml"
    else:
        p = Path(key)
        if p.is_absolute():
            path = p
        elif (CONFIGS_DIR / p).exists():
            path = CONFIGS_DIR / p
        elif (TESTS_DIR / p).exists():
            path = TESTS_DIR / p
        else:
            path = CONFIGS_DIR / (key if key.endswith(".yml") else f"{key}.yml")
    return str(path), int(fit_mode), kwargs


_SHARED_GUARDS: list = []


def _backend_torch_device():
    return torch.device("cuda:0") if INFO.get("backend") == "cuda" else torch.device("cpu")


class _SharedAnalysisGuard:
    """``make_analysis`` 返回的共享 analysis 代理：跟踪/恢复 recorded θ。

    pybind11 的 ``analysis`` 类型不能 monkeypatch 方法，因此用薄代理转发属性，
    仅在传入的 θ 与名义 θ 不同时标记 dirty，并在用例 teardown 用
    ``reCalcAmp(名义 θ)`` 复位（同时重建 A/Gram）；不改变任何公开方法语义。
    """

    __slots__ = ("_ana", "_nv", "_nt", "_nominal_theta", "_dirty")

    def __init__(self, ana):
        object.__setattr__(self, "_ana", ana)
        nv = int(ana.getNVector())
        nt = int(ana.getNFreeTheta())
        object.__setattr__(self, "_nv", nv)
        object.__setattr__(self, "_nt", nt)
        nominal = None
        if nt > 0:
            nominal = ana.getFreeResParams()[0].detach().cpu().double().clone()
        object.__setattr__(self, "_nominal_theta", nominal)
        object.__setattr__(self, "_dirty", False)

    def _update_dirty_from_params(self, params, *, theta_only: bool = False):
        nt = object.__getattribute__(self, "_nt")
        nominal = object.__getattribute__(self, "_nominal_theta")
        if nt <= 0 or nominal is None:
            return
        try:
            flat = params.detach().cpu().double().reshape(-1)
            if theta_only:
                theta = flat
            else:
                nv = object.__getattribute__(self, "_nv")
                if flat.numel() != 2 * nv + nt:
                    return
                theta = flat[2 * nv :]
            if theta.numel() != nt:
                return
            object.__setattr__(self, "_dirty", not torch.equal(theta, nominal))
        except Exception:  # noqa: BLE001 - 未知参数形态：保守视为 dirty
            object.__setattr__(self, "_dirty", True)

    def _mark_dirty(self, *_a, **_kw):
        object.__setattr__(self, "_dirty", True)

    def restore(self):
        if not object.__getattribute__(self, "_dirty"):
            return
        ana = object.__getattribute__(self, "_ana")
        nominal = object.__getattribute__(self, "_nominal_theta")
        try:
            if nominal is not None:
                ana.reCalcAmp(
                    nominal.to(device=_backend_torch_device(), dtype=torch.float64)
                )
        finally:
            object.__setattr__(self, "_dirty", False)

    def __getattr__(self, name):
        ana = object.__getattribute__(self, "_ana")
        attr = getattr(ana, name)
        if name in ("getNLL", "getHessian"):
            def _wrapped(params, *a, **kw):
                self._update_dirty_from_params(params)
                return attr(params, *a, **kw)
            return _wrapped
        if name == "reCalcAmp":
            def _wrapped(params, *a, **kw):
                self._update_dirty_from_params(params, theta_only=True)
                return attr(params, *a, **kw)
            return _wrapped
        if name in (
            "writeResult",
            "writeInterfResult",
            "generateMC",
            "getIntensity",
            "setFitMode",
        ):
            def _wrapped(*a, **kw):
                self._mark_dirty()
                return attr(*a, **kw)
            return _wrapped
        return attr


@pytest.fixture(scope="session")
def make_analysis():
    """共享 analysis 工厂（session 缓存）。

    约定（guide §9.1）：只用于**不修改状态**的纯查询/重复求值；交错调用、
    writeResult/generateMC、故障注入、release、多实例隔离请用 ``fresh_analysis``。
    返回的代理会在用例 teardown 自动恢复被 FD/扰动/拟合改写的 recorded θ
    （见 ``_restore_shared_analysis_state``），作为顺序无关性的兜底。
    """
    _cache = {}
    _created = []

    def _make(config_key: str, reuse: bool = True, fit_mode: int = 0, **kwargs):
        # 缓存键必须含 fit_mode：FREEPARAMS 与 VSPACE 是同一 config 的两个不同实例。
        extra_key = tuple(sorted((k, repr(v)) for k, v in kwargs.items()))
        key = (
            (str(config_key), int(fit_mode), extra_key)
            if reuse
            else f"{config_key}_{len(_created)}"
        )
        if reuse and key in _cache:
            return _cache[key]
        path, fm, extra = _resolve_config_arg(config_key, fit_mode, **kwargs)
        ana = ctpwa.analysis(path, fm, **extra)
        if reuse:
            guard = _SharedAnalysisGuard(ana)
            _SHARED_GUARDS.append(guard)
            _cache[key] = guard
            ana = guard
        else:
            _created.append(ana)
        return ana

    yield _make
    shared_raw = [
        object.__getattribute__(g, "_ana") if isinstance(g, _SharedAnalysisGuard) else g
        for g in _cache.values()
    ]
    for ana in shared_raw + _created:
        try:
            ana.release()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture(scope="session")
def shared_analysis(make_analysis):
    """共享只读 analysis 工厂（同 ``make_analysis``）。"""
    return make_analysis


@pytest.fixture
def fresh_analysis():
    """函数级全新 analysis 工厂：teardown 统一 release。

    用于交错 state/write/release/故障注入/generateMC/多实例隔离等会改变状态的用例。
    """
    created = []

    def _make(config_key: str, fit_mode: int = 0, **kwargs):
        path, fm, extra = _resolve_config_arg(config_key, fit_mode, **kwargs)
        ana = ctpwa.analysis(path, fm, **extra)
        created.append(ana)
        return ana

    yield _make
    for ana in reversed(created):
        try:
            ana.release()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 设备 fixture
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def cpu_device():
    return torch.device("cpu")


@pytest.fixture(scope="session")
def dev():
    """后端自适应设备：CUDA 构建 → cuda:0；CPU 构建 → cpu（后端通用测试用）。"""
    if INFO.get("backend") == "cuda":
        return torch.device("cuda:0")
    return torch.device("cpu")


@pytest.fixture(scope="session")
def cuda_device():
    """真 GPU 必需：无可用 CUDA 设备时 skip（配合 ``cuda_required`` marker）。"""
    if not (_CUDA_AVAILABLE and INFO.get("backend") == "cuda"):
        pytest.skip(
            "需要 CUDA GPU（当前无可用设备或非 CUDA 后端）；"
            f"backend={INFO.get('backend')}, cuda_available={_CUDA_AVAILABLE}"
        )
    return torch.device("cuda:0")


@pytest.fixture(scope="session")
def device(cuda_device):
    """旧名兼容：等价于 ``cuda_device``；新测试请用 ``dev`` 或 ``cuda_device``。"""
    return cuda_device


@pytest.fixture(scope="session")
def real_data_available():
    return _REAL_DATA


@pytest.fixture(scope="session")
def base_params(make_analysis, dev):
    """simple config 的合法初始参数（golden 测试用）。"""
    ana = make_analysis("simple")
    return make_params(ana, dev)
