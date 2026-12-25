"""ctpwa.rootio_builder — rootio 运行期描述符构建（被 pybind 回调调用）。

职责（doc/MAIN_PROGRAM_ROOTIO_REDESIGN.md §4.3，CONTRACT §4.3）：

* 读取 ``CTPWA_ROOTIO_MODE``（默认 ``helper``；``helper`` / ``inprocess``；
  ``auto`` 视为 ``helper``；其它值报错）；
* 通过**独立** runtime 脚本（``ctpwa/rootio_runtime.py``，不 import ctpwa 包）执行
  ``--ensure --format tsv --mode <mode> --parent-pid <os.getpid()>``；
* ``inprocess``：先 ``--print-plan --format tsv`` 拿 root prefix/libdir，检查
  ``sys.modules`` 中已加载的 ``ROOT``/``cppyy``/``cppjit`` 是否来自目标 prefix
  （异 prefix 直接拒绝并提示改用默认 helper）；
* ``helper``：按文件路径加载 runtime 模块并调用 ``launch_helper(desc, pid)``，
  把 ``endpoint`` / ``helper_log`` 写入描述符；
* 返回 ``BuildDescriptor`` 字段组成的 dict。

本模块不 import 重量级模块（torch/ctpwa），仅用 stdlib + importlib 按路径加载。
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

#: 包内自包含 runtime 脚本（不 import ctpwa；由独立 Python 解释器直接执行）。
_RUNTIME_SCRIPT = Path(__file__).with_name("rootio_runtime.py")

_ENSURE_TIMEOUT_SEC = 300.0
_PRINT_PLAN_TIMEOUT_SEC = 60.0
_STDERR_TAIL_CHARS = 4096

_REQUIRED_ENSURE_KEYS = (
    "so_path",
    "root_prefix",
    "root_libdir",
    "root_version",
    "abi_version",
    "abi_major",
    "protocol_version",
    "mode",
)

_RUNTIME_MODULE_CACHE = None


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _python_exe() -> str:
    """当前解释器（可能由 CTPWA_PYTHON_EXE 覆盖，但默认就是 sys.executable）。"""
    return sys.executable or os.environ.get("CTPWA_PYTHON_EXE") or "python3"


def _runtime_script() -> Path:
    """定位独立 runtime 脚本：CTPWA_ROOTIO_RUNTIME 优先，其次包内同名文件。"""
    env_path = os.environ.get("CTPWA_ROOTIO_RUNTIME", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p.resolve()
        raise RuntimeError(
            f"CTPWA_ROOTIO_RUNTIME={env_path!r} 不存在（应指向 ctpwa/rootio_runtime.py）"
        )
    if _RUNTIME_SCRIPT.is_file():
        return _RUNTIME_SCRIPT.resolve()
    raise RuntimeError(
        f"找不到 rootio runtime 脚本 {str(_RUNTIME_SCRIPT)!r}；"
        "请确认 ctpwa 包安装完整，或设置 CTPWA_ROOTIO_RUNTIME 指向 rootio_runtime.py"
    )


def _tail(text: str, limit: int = _STDERR_TAIL_CHARS) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[-limit:]


def _run_runtime(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    script = _runtime_script()
    cmd = [_python_exe(), str(script), *args]
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        stdout = exc.stdout
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        raise RuntimeError(
            f"rootio runtime 命令超时（{timeout:.0f}s）: {' '.join(cmd)}; "
            f"stderr tail:\n{_tail(stderr or '')}\nstdout tail:\n{_tail(stdout or '', 1024)}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"无法启动 rootio runtime 命令 {' '.join(cmd)}: {exc}"
        ) from exc


def _check_runtime_result(proc: subprocess.CompletedProcess, what: str) -> None:
    if proc.returncode == 0:
        return
    raise RuntimeError(
        f"rootio runtime {what} 失败（exit code {proc.returncode}）; "
        f"stderr tail:\n{_tail(proc.stderr)}\nstdout tail:\n{_tail(proc.stdout, 1024)}"
    )


def _parse_tsv(text: str, what: str) -> dict[str, str]:
    """解析 ``key<TAB>value`` 行（忽略空行）。"""
    out: dict[str, str] = {}
    for lineno, line in enumerate((text or "").splitlines(), 1):
        if not line.strip():
            continue
        if "\t" not in line:
            raise RuntimeError(
                f"rootio runtime {what} 输出第 {lineno} 行缺少 TAB 分隔符: "
                f"{line[:200]!r}"
            )
        key, value = line.split("\t", 1)
        out[key.strip()] = value
    return out


def _parse_int(kv: dict[str, str], key: str, what: str) -> int:
    if key not in kv:
        raise RuntimeError(f"rootio runtime {what} 输出缺少字段 {key!r}")
    try:
        return int(kv[key])
    except ValueError as exc:
        raise RuntimeError(
            f"rootio runtime {what} 输出字段 {key!r} 不是整数: {kv[key]!r}"
        ) from exc


def _parse_descriptor(kv: dict[str, str], what: str) -> dict:
    missing = [k for k in _REQUIRED_ENSURE_KEYS if k not in kv]
    if missing:
        raise RuntimeError(
            f"rootio runtime {what} 输出缺少字段: {', '.join(missing)}"
        )
    desc = {
        "so_path": kv["so_path"],
        "root_prefix": kv["root_prefix"],
        "root_libdir": kv["root_libdir"],
        "root_version": kv["root_version"],
        "abi_version": kv["abi_version"],
        "abi_major": _parse_int(kv, "abi_major", what),
        "protocol_version": _parse_int(kv, "protocol_version", what),
        "mode": kv["mode"],
    }
    # 可选诊断字段（存在则保留，便于错误定位/测试）。
    for opt in ("cache_key", "cache_hit", "compile_seconds", "helper_path",
                "helper_log_dir"):
        if opt in kv:
            desc[opt] = kv[opt]
    return desc


# ---------------------------------------------------------------------------
# 模式 / in-process 门禁
# ---------------------------------------------------------------------------

def _resolve_mode() -> str:
    raw = os.environ.get("CTPWA_ROOTIO_MODE", "helper").strip().lower()
    if raw in ("", "helper", "auto"):
        return "helper"
    if raw == "inprocess":
        return "inprocess"
    raise RuntimeError(
        f"CTPWA_ROOTIO_MODE={raw!r} 无效；只能是 'helper' | 'inprocess'（或 'auto'→helper）"
    )


def _is_under_dir(path: str, directory: str) -> bool:
    try:
        real_path = os.path.realpath(path)
        real_dir = os.path.realpath(directory)
    except OSError:
        return False
    if os.path.commonpath([real_path, real_dir]) == real_dir:
        return True
    return False


def _collect_module_paths(mod) -> list[str]:
    """收集一个 Python 模块/包的磁盘路径（__file__ / __path__ / spec）。"""
    paths: list[str] = []
    try:
        f = getattr(mod, "__file__", None)
        if isinstance(f, str) and f:
            paths.append(f)
        p = getattr(mod, "__path__", None)
        if p is not None:
            try:
                for item in list(p):
                    if isinstance(item, str) and item:
                        paths.append(item)
            except Exception:
                pass
        spec = getattr(mod, "__spec__", None)
        if spec is not None:
            locs = getattr(spec, "submodule_search_locations", None)
            if locs:
                for item in list(locs):
                    if isinstance(item, str) and item:
                        paths.append(item)
            origin = getattr(spec, "origin", None)
            if isinstance(origin, str) and origin and origin not in ("built-in", "frozen"):
                paths.append(origin)
    except Exception:
        pass
    # 去重保序
    seen: set[str] = set()
    out: list[str] = []
    for item in paths:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _check_inprocess_module_prefixes(root_prefix: str) -> None:
    """in-process 门禁：sys.modules 里的 ROOT/cppyy/cppjit 必须来自目标 prefix。"""
    target = os.path.realpath(root_prefix)
    offenders: list[str] = []
    for name in list(sys.modules.keys()):
        if not (
            name in ("ROOT", "cppyy", "cppjit")
            or name.startswith("ROOT.")
            or name.startswith("cppyy.")
            or name.startswith("cppjit.")
        ):
            continue
        mod = sys.modules.get(name)
        if mod is None:
            continue
        paths = _collect_module_paths(mod)
        if not paths:
            offenders.append(
                f"{name}（已加载，但无法确定其磁盘位置，不能证明属于目标 prefix）"
            )
            continue
        for path in paths:
            if not _is_under_dir(path, target):
                offenders.append(
                    f"{name} -> {path}（realpath {os.path.realpath(path)}）"
                )
    if offenders:
        raise RuntimeError(
            "in-process rootio 被拒绝：以下 ROOT/cppyy/cppjit 模块已从目标 prefix "
            f"({target}) 之外加载: " + "; ".join(offenders) +
            "。请改用默认 helper 后端（取消 CTPWA_ROOTIO_MODE=inprocess 或设 "
            "CTPWA_ROOTIO_MODE=helper），helper 在干净子进程中加载目标 ROOT，"
            "不受宿主 PyROOT 影响。"
        )


def _print_plan() -> dict[str, str]:
    proc = _run_runtime(["--print-plan", "--format", "tsv"], _PRINT_PLAN_TIMEOUT_SEC)
    _check_runtime_result(proc, "--print-plan")
    kv = _parse_tsv(proc.stdout, "--print-plan")
    for key in ("root_prefix", "root_libdir"):
        if key not in kv or not kv[key]:
            raise RuntimeError(
                f"rootio runtime --print-plan 输出缺少字段 {key!r}"
            )
    return kv


# ---------------------------------------------------------------------------
# runtime 模块按路径加载（helper 启动）
# ---------------------------------------------------------------------------

def _load_runtime_module():
    global _RUNTIME_MODULE_CACHE
    if _RUNTIME_MODULE_CACHE is not None:
        return _RUNTIME_MODULE_CACHE
    script = _runtime_script()
    mod_name = "_ctpwa_rootio_runtime_by_path"
    spec = importlib.util.spec_from_file_location(mod_name, str(script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法按路径加载 rootio runtime 模块: {script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    _RUNTIME_MODULE_CACHE = mod
    return mod


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------

def build_descriptor() -> dict:
    """构建 BuildDescriptor 字段 dict（由 src/app/RootIOPyBindGlue.cu 回调调用）。"""
    mode = _resolve_mode()

    plan: dict[str, str] | None = None
    if mode == "inprocess":
        # 先拿 root 发现结果（不编译），用同一目标 prefix 做 sys.modules 门禁，
        # 失败时尽早报错、不触发编译/探针。
        plan = _print_plan()
        _check_inprocess_module_prefixes(plan["root_prefix"])

    ensure_args = [
        "--ensure",
        "--format",
        "tsv",
        "--mode",
        mode,
        "--parent-pid",
        str(os.getpid()),
    ]
    proc = _run_runtime(ensure_args, _ENSURE_TIMEOUT_SEC)
    _check_runtime_result(proc, f"--ensure --mode {mode}")
    kv = _parse_tsv(proc.stdout, "--ensure")
    desc = _parse_descriptor(kv, "--ensure")

    if desc["mode"] and desc["mode"] != mode:
        raise RuntimeError(
            f"rootio runtime --ensure 返回 mode={desc['mode']!r}，与请求 {mode!r} 不一致"
        )

    if mode == "inprocess":
        assert plan is not None
        # 门禁用的 plan prefix 必须与 ensure 返回的目标一致（防止发现结果漂移）。
        if os.path.realpath(plan["root_prefix"]) != os.path.realpath(desc["root_prefix"]) or \
                os.path.realpath(plan["root_libdir"]) != os.path.realpath(desc["root_libdir"]):
            raise RuntimeError(
                "rootio runtime --print-plan 与 --ensure 的 root 发现结果不一致: "
                f"plan=({plan['root_prefix']}, {plan['root_libdir']}) vs "
                f"ensure=({desc['root_prefix']}, {desc['root_libdir']})"
            )
        desc["backend"] = "inprocess"
        desc["endpoint"] = ""
        desc["helper_log"] = ""
    else:
        runtime_mod = _load_runtime_module()
        launch = getattr(runtime_mod, "launch_helper", None)
        if launch is None:
            raise RuntimeError(
                "rootio runtime 模块缺少 launch_helper(desc, parent_pid)；无法启动 helper"
            )
        info = launch(desc, os.getpid())
        if not isinstance(info, dict):
            raise RuntimeError(
                f"rootio runtime launch_helper 返回类型异常: {type(info).__name__}"
            )
        endpoint = info.get("endpoint", "")
        helper_log = info.get("helper_log", "") or ""
        if not isinstance(endpoint, str) or not endpoint:
            raise RuntimeError(
                f"rootio runtime launch_helper 未返回有效 endpoint: {endpoint!r}"
            )
        desc["backend"] = "helper"
        desc["endpoint"] = endpoint
        desc["helper_log"] = str(helper_log)

    return {
        "so_path": desc["so_path"],
        "root_prefix": desc["root_prefix"],
        "root_libdir": desc["root_libdir"],
        "root_version": desc["root_version"],
        "abi_version": desc["abi_version"],
        "backend": desc["backend"],
        "endpoint": desc["endpoint"],
        "helper_log": desc["helper_log"],
        "protocol_version": desc["protocol_version"],
        "abi_major": desc["abi_major"],
    }


__all__ = ["build_descriptor"]
