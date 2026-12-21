"""Contracts：CUDA kernel 静态资源合同（STACK / REG / SHARED / MAX_THREADS）。

背景（doc/pytest-development-guide.md §6.2.2）：我们曾因 ``computeModWithInterference``
在栈上放每线程局部数组（``partial_real/partial_imag`` + 逐事件干涉累加器）而踩到
真实 OOM：ptxas 的 STACK（局部帧）按“每线程字节 × 最大常驻线程数”整块预留，与
grid 大小无关；一个 51 分波的写权重任务落进 ``<200>`` 桶就要 25 GiB 局部内存。
本文件用 **工具输出**（``cuobjdump``）而不是源码字符串匹配，钉住：

1. ``computeModWithInterference<N_PARTIALS, N_PAIRS>`` 的 STACK 规则
   （N_PAIRS=0 桶 ≤32 KB、``(200,0)`` ≤8 KB、导出桶单调且 <64 KB、导出对上限
   2048 与编译出的桶集合一致）；
2. 同一 kernel 的 REG / SHARED 上限（按实测留 2–3× 余量）；
3. amp / Hessian / NLL / write 热 kernel 家族的 STACK/REG/SHARED/MAX_THREADS
   预算（阈值与实测值统一在 ``tests/baselines/kernel_resources_baseline.json``）；
4. ``EIATTR_MAX_THREADS``（有 ``__launch_bounds__`` 才导出）：任何 kernel 不得超过
   硬件上限 1024，且目标 kernel 若声明上限不得低于其 launch block size。

可执行性：需要 ``ctpwa/_cuda.so``（CUDA 构建产物）与 ``cuobjdump``；纯 CPU 构建
（无 ``_cuda.so``）或缺少 ``cuobjdump`` 时整模块 skip 并打印原因（不假绿），标
``cuda_artifact`` marker。本机无 GPU 也可运行（只读静态二进制）。

来源：``tests/test_mod_kernel_local_mem.py`` 的 3 个用例（保留原测试名；其中
``test_pair_export_limit_documented`` 原断言中文源码报错文本，按“不靠源码字符串
匹配”改为编译产物导出桶合同，并另设语义化 guard 测试
``test_pair_export_limit_guard_present`` 守住显式抛错路径）。扩展项为 Track B
新增（见 ``tests/migration_map.yaml`` 的 ``new_invariants``）。
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from support.paths import BASELINES_DIR, REPO_ROOT
from support.static_audit import read_repo, strip_comments

SO = REPO_ROOT / "ctpwa" / "_cuda.so"
BASELINE_PATH = BASELINES_DIR / "kernel_resources_baseline.json"
COMPUTE_RESULTS_CU = "src/fit/ComputeResults.cu"


# ---------------------------------------------------------------------------
# 工具与 marker：纯 CPU 构建 / 缺 cuobjdump 时整模块 skip（原因可见）
# ---------------------------------------------------------------------------
def _find_cuobjdump() -> str | None:
    """定位 cuobjdump：显式 env → PATH → CUDA_HOME/CUDA_PATH → 常见安装目录。"""
    for env in ("CUOBJDUMP", "CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env)
        if not val:
            continue
        cand = Path(val)
        if env == "CUOBJDUMP" and cand.is_file():
            return str(cand)
        if env != "CUOBJDUMP" and (cand / "bin" / "cuobjdump").is_file():
            return str(cand / "bin" / "cuobjdump")
    exe = shutil.which("cuobjdump")
    if exe:
        return exe
    cands = [Path("/usr/local/cuda/bin/cuobjdump")]
    cands += [Path(p) for p in sorted(
        glob.glob("/usr/local/cuda-*/bin/cuobjdump"), reverse=True
    )]
    for cand in cands:
        if cand.is_file():
            return str(cand)
    return None


_CUOBJDUMP = _find_cuobjdump()


def _artifact_skip_reason() -> str | None:
    if not SO.exists():
        return (
            "cuda_artifact: 缺少 ctpwa/_cuda.so（纯 CPU 构建或未构建 CUDA 后端），"
            "无法读取 kernel 资源报告；请在带 CUDA 构建产物的环境运行"
        )
    if _CUOBJDUMP is None:
        return (
            "cuda_artifact: 未找到 cuobjdump（需 CUDA toolkit；可用 CUOBJDUMP=/path/to/cuobjdump 指定），"
            "无法检查 kernel 资源"
        )
    return None


_SKIP_REASON = _artifact_skip_reason()

pytestmark = [
    pytest.mark.cuda_artifact,
    pytest.mark.skipif(_SKIP_REASON is not None, reason=_SKIP_REASON or ""),
]


# ---------------------------------------------------------------------------
# cuobjdump 输出解析（工具输出，不匹配源码字符串）
# ---------------------------------------------------------------------------
_FUNC_RE = re.compile(r"^\s*Function\s+(\S+):\s*$")
_RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")
_MOD_RE = re.compile(r"computeModWithInterferenceILi(\d+)ELi(\d+)E")


def parse_res_usage(text: str) -> dict[str, dict[str, int]]:
    """解析 ``cuobjdump -res-usage`` 输出。

    返回 ``{mangled_kernel_name: {"reg", "stack", "shared", "local"}}``。
    若 fatbin 内含多个 arch（同名函数多次出现），逐字段取最大值（最坏情况）。
    """
    usage: dict[str, dict[str, int]] = {}
    current: str | None = None
    for line in text.splitlines():
        m = _FUNC_RE.match(line)
        if m:
            current = m.group(1)
            continue
        m = _RES_RE.search(line)
        if m and current is not None:
            reg, stack, shared, local = (int(x) for x in m.groups())
            prev = usage.get(current)
            if prev is None:
                usage[current] = {
                    "reg": reg, "stack": stack, "shared": shared, "local": local,
                }
            else:
                for key, val in (
                    ("reg", reg), ("stack", stack), ("shared", shared), ("local", local),
                ):
                    prev[key] = max(prev[key], val)
            current = None
    return usage


def compute_mod_instances(
    usage: dict[str, dict[str, int]],
) -> dict[tuple[int, int], dict[str, int]]:
    """从资源表抽出 ``computeModWithInterference`` 桶：``(N_PARTIALS, N_PAIRS) -> 资源``。"""
    out: dict[tuple[int, int], dict[str, int]] = {}
    for name, res in usage.items():
        m = _MOD_RE.search(name)
        if m:
            key = (int(m.group(1)), int(m.group(2)))
            prev = out.get(key)
            if prev is None:
                out[key] = dict(res)
            else:
                for k, v in res.items():
                    prev[k] = max(prev[k], v)
    return out


def _parse_max_threads_stream(lines, *, stop_at_text: bool) -> dict[str, int]:
    """从 ``cuobjdump -elf`` 文本流解析 ``EIATTR_MAX_THREADS``（x 维）。

    只看 ``.nv.info.<kernel>`` 段里的 ``EIATTR_MAX_THREADS`` 属性；没有该属性的
    kernel（无 ``__launch_bounds__``）不出现，即无编译期线程上限。
    """
    declared: dict[str, int] = {}
    current: str | None = None
    in_attr = False
    seen_info = False
    for raw in lines:
        line = raw.rstrip("\n")
        if line.startswith(".nv.info."):
            current = line[len(".nv.info."):]
            in_attr = False
            seen_info = True
            continue
        # .nv.info.* 段在 .text.* SASS 段之前；命中 SASS 即可提前停止（保持秒级）。
        if stop_at_text and seen_info and re.match(r"^\.(text|rela|nv\.constant)", line):
            break
        if "EIATTR_MAX_THREADS" in line:
            m = re.search(r"Value:\s*([0-9a-fx ]+)", line)
            if m:
                _record_max_threads(declared, current, m.group(1))
                in_attr = False
            else:
                in_attr = True
            continue
        if in_attr:
            m = re.search(r"Value:\s*([0-9a-fx ]+)", line)
            if m:
                _record_max_threads(declared, current, m.group(1))
                in_attr = False
    return declared


def _record_max_threads(declared: dict[str, int], current: str | None, raw_vals: str) -> None:
    vals = [int(x, 16) for x in raw_vals.split()]
    if current and vals:
        declared[current] = max(declared.get(current, 0), vals[0])


def parse_max_threads(so_path: Path, cuobjdump: str) -> dict[str, int]:
    """解析 ``_cuda.so`` 所有 cubin 的 ``EIATTR_MAX_THREADS``（无则空 dict）。

    优先 ``cuobjdump -xelf all`` 提取每个 arch 的 cubin，再逐个 ``cuobjdump -elf``
    流式解析并在 ``.text`` 前提前停止（多 arch 也快）；提取失败时退回完整
    ``cuobjdump -elf <so>``（较慢但正确）。
    """
    declared: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="ctpwa-kernel-res-") as tmpdir:
        proc = subprocess.run(
            [cuobjdump, "-xelf", "all", str(so_path)],
            cwd=tmpdir,
            capture_output=True,
            text=True,
        )
        cubins = sorted(Path(tmpdir).glob("*.cubin"))
        if proc.returncode == 0 and cubins:
            for cubin in cubins:
                p = subprocess.Popen(
                    [cuobjdump, "-elf", str(cubin)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                try:
                    found = _parse_max_threads_stream(p.stdout, stop_at_text=True)
                finally:
                    p.kill()
                    p.wait()
                for name, val in found.items():
                    declared[name] = max(declared.get(name, 0), val)
            return declared

    # 回退：完整 ELF 输出（不提前停止）
    full = subprocess.run(
        [cuobjdump, "-elf", str(so_path)],
        capture_output=True,
        text=True,
    )
    assert full.returncode == 0, f"cuobjdump -elf 失败: {full.stderr[-2000:]}"
    return _parse_max_threads_stream(full.stdout.splitlines(), stop_at_text=False)


# ---------------------------------------------------------------------------
# fixtures（模块级缓存：单次解析 <1s）
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def baseline() -> dict:
    assert BASELINE_PATH.exists(), (
        f"缺少 kernel 资源基线 {BASELINE_PATH}（应随仓库提交；"
        "含 STACK/REG/SHARED/MAX_THREADS 阈值与实测值）"
    )
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert data.get("schema_version") == 1, (
        f"kernel 资源基线 schema_version 应为 1，实际 {data.get('schema_version')!r}"
    )
    return data


@pytest.fixture(scope="module")
def usage() -> dict[str, dict[str, int]]:
    proc = subprocess.run(
        [_CUOBJDUMP, "-res-usage", str(SO)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"cuobjdump -res-usage 失败 (rc={proc.returncode}):\n{proc.stderr[-2000:]}"
    )
    parsed = parse_res_usage(proc.stdout)
    assert parsed, f"未从 {SO} 的 cuobjdump -res-usage 输出解析到任何 kernel"
    return parsed


@pytest.fixture(scope="module")
def mod_usage(usage) -> dict[tuple[int, int], dict[str, int]]:
    mod = compute_mod_instances(usage)
    assert mod, (
        "没有从 _cuda.so 里解析到 computeModWithInterference 实例；"
        "请确认 _cuda.so 为当前源码的 CUDA 构建产物"
    )
    return mod


@pytest.fixture(scope="module")
def declared_max_threads() -> dict[str, int]:
    return parse_max_threads(SO, _CUOBJDUMP)


# ---------------------------------------------------------------------------
# 1) 旧 test_mod_kernel_local_mem.py 的 3 个用例（保留原名）
# ---------------------------------------------------------------------------
def test_no_export_buckets_have_small_local_frame(mod_usage, baseline):
    """N_PAIRS=0（writeResult 路径）各桶的局部帧必须远低于旧实现的 164 KB。"""
    rules = baseline["compute_mod_with_interference"]["stack_rules"]
    # 文档/旧门禁的硬规则必须原样保留（防止基线被悄悄放宽）。
    assert rules["no_export_max_bytes"] == 32 * 1024
    assert rules["no_export_200_max_bytes"] == 8 * 1024
    no_export = {k: v for k, v in mod_usage.items() if k[1] == 0}
    assert no_export, "缺少 N_PAIRS=0（writeResult 路径）的实例"
    for (npart, _), res in sorted(no_export.items()):
        stack = res["stack"]
        assert stack <= rules["no_export_max_bytes"], (
            f"N_PARTIALS={npart} 的局部帧 {stack} B 超过 "
            f"{rules['no_export_max_bytes']} B；常驻线程数一乘就是 GiB 级显存"
        )
    # 最常见的 51~200 分波区间必须远低于旧实现的 164 KB
    assert (200, 0) in no_export, "缺少 (200, 0) 桶实例"
    stack_200 = no_export[(200, 0)]["stack"]
    assert stack_200 <= rules["no_export_200_max_bytes"], (
        f"(200,0) 局部帧 {stack_200} B > {rules['no_export_200_max_bytes']} B"
    )


def test_export_bucket_is_bounded(mod_usage, baseline):
    """导出桶（N_PAIRS>0）的局部帧有界、随导出对数单调增长且远小于 64 KB。"""
    rules = baseline["compute_mod_with_interference"]["stack_rules"]
    assert rules["export_200_max_bytes"] == 32 * 1024
    assert rules["export_max_bytes"] == 64 * 1024
    if (200, 2048) not in mod_usage:
        pytest.skip("未编出导出桶实例")
    stack_200_2048 = mod_usage[(200, 2048)]["stack"]
    assert stack_200_2048 <= rules["export_200_max_bytes"], (
        f"(200,2048) 局部帧 {stack_200_2048} B > {rules['export_200_max_bytes']} B"
    )
    # 导出桶必须单调增长且远小于旧的 ninterference 累加器(200 波 ≈ 160 KB)
    s0 = mod_usage[(200, 0)]["stack"]
    s32 = mod_usage[(200, 32)]["stack"]
    assert s0 < s32 < stack_200_2048 < rules["export_max_bytes"], (
        f"导出桶栈帧应单调且 <{rules['export_max_bytes']} B："
        f"(200,0)={s0}, (200,32)={s32}, (200,2048)={stack_200_2048}"
    )


def test_pair_export_limit_documented(mod_usage, baseline):
    """导出对上限 2048 刻在编译产物的桶集合里（不再匹配源码中文报错文本）。

    旧实现断言 ``src/fit/ComputeResults.cu`` 含中文错误文案；这里改为资源合同：
    编译出的 ``N_PAIRS`` 桶集合恰为基线记录的导出桶，最大桶 == 2048，且不存在
    超过上限的实例。显式抛错路径另由 ``test_pair_export_limit_guard_present`` 守。
    """
    cm = baseline["compute_mod_with_interference"]
    rules = cm["stack_rules"]
    export_pairs = sorted({k[1] for k in mod_usage if k[1] > 0})
    expected = sorted(p for p in cm["pair_buckets"] if p > 0)
    assert export_pairs == expected, (
        f"编译出的导出对桶 {export_pairs} 与基线 pair_buckets {cm['pair_buckets']} 不一致"
    )
    assert max(export_pairs) == rules["export_max_pairs"] == 2048, (
        f"导出对上限应为 2048，实际桶上限 {max(export_pairs)}、基线 {rules['export_max_pairs']}"
    )
    over = sorted(k for k in mod_usage if k[1] > rules["export_max_pairs"])
    assert not over, f"存在超过 {rules['export_max_pairs']} 对上限的导出桶实例: {over}"


# ---------------------------------------------------------------------------
# 2) Track B 扩展：显式上限 guard、桶矩阵、REG/SMEM/MAX_THREADS 预算
# ---------------------------------------------------------------------------
def test_pair_export_limit_guard_present():
    """超过 2048 对必须在 host 侧显式抛错（不是静默降级/截断）。

    资源合同只能看到编译期桶上限；“收到 >2048 对时抛错”是控制流语义，无法从
    cuobjdump 读出，因此单独做语义化源码审计（去注释后匹配结构，**不匹配中文文案**）。
    """
    code = strip_comments(read_repo(COMPUTE_RESULTS_CU))
    assert re.search(r"npairs_exported\s*<=\s*2048", code), (
        f"{COMPUTE_RESULTS_CU} 缺少 npairs_exported <= 2048 的导出桶上限判断"
    )
    # 桶选择只允许 32/128/512/2048（另有初始值 0），不得出现无界桶。
    buckets = {int(x) for x in re.findall(r"\bpair_bucket\s*=\s*(\d+)", code)}
    assert buckets == {0, 32, 128, 512, 2048}, (
        f"{COMPUTE_RESULTS_CU} 的 pair_bucket 取值异常: {sorted(buckets)}"
    )
    # <=2048 分支赋值 2048 后，else 分支必须显式 throw，而不是静默落到默认桶。
    m = re.search(
        r"npairs_exported\s*<=\s*2048\s*\)\s*pair_bucket\s*=\s*2048\s*;"
        r"\s*else\s*\{(?P<else>.*?)\n\s*\}",
        code,
        flags=re.S,
    )
    assert m, (
        f"{COMPUTE_RESULTS_CU} 未找到 'npairs_exported <= 2048' 桶选择后的 else 分支"
    )
    assert re.search(r"\bthrow\s+std::runtime_error\b", m.group("else")), (
        "npairs_exported > 2048 的 else 分支必须显式 throw（不能静默截断/降级）"
    )


def test_compute_mod_instance_matrix_and_budgets(mod_usage, baseline):
    """桶矩阵完整 = partial_buckets × pair_buckets；每个实例的 STACK/REG/SHARED 在预算内。"""
    cm = baseline["compute_mod_with_interference"]
    rules = cm["stack_rules"]
    expected = {
        (np_, npair)
        for np_ in cm["partial_buckets"]
        for npair in cm["pair_buckets"]
    }
    actual = set(mod_usage)
    assert actual == expected, (
        f"computeModWithInterference 桶矩阵不完整：缺 {sorted(expected - actual)}，"
        f"多 {sorted(actual - expected)}"
    )
    for key in sorted(actual):
        res = mod_usage[key]
        spec = cm["instances"][f"{key[0]},{key[1]}"]
        assert res["stack"] <= spec["stack_max"], (
            f"computeMod({key}) STACK={res['stack']} B > 预算 {spec['stack_max']} B"
        )
        assert res["reg"] <= spec["reg_max"], (
            f"computeMod({key}) REG={res['reg']} > 预算 {spec['reg_max']}"
        )
        assert res["shared"] <= spec["shared_max"], (
            f"computeMod({key}) SHARED={res['shared']} B > 预算 {spec['shared_max']} B"
        )
    # 导出桶在所有 N_PARTIALS 区间内都必须随 N_PAIRS 单调（防某桶跨度回退）。
    if rules.get("export_monotonic_in_pairs", True):
        for np_ in cm["partial_buckets"]:
            seq = [mod_usage[(np_, p)]["stack"] for p in cm["pair_buckets"]]
            assert seq == sorted(seq), (
                f"N_PARTIALS={np_} 的导出桶 STACK 不单调: "
                f"{dict(zip(cm['pair_buckets'], seq))}"
            )
            assert seq[-1] < rules["export_max_bytes"], (
                f"N_PARTIALS={np_} 最大导出桶 STACK={seq[-1]} B 应 < {rules['export_max_bytes']} B"
            )


def test_hot_kernel_families_within_resource_budget(usage, baseline):
    """amp / Hessian / NLL / write 热 kernel 家族的 STACK/REG/SHARED 预算。"""
    families = baseline["hot_kernels"]
    assert families, "基线缺少 hot_kernels 预算"
    for key, spec in families.items():
        pattern = spec["pattern"]
        matches = {n: r for n, r in usage.items() if pattern in n}
        assert len(matches) >= spec["measured"]["count"], (
            f"热 kernel 家族 {key!r} 匹配数 {len(matches)} < 基线 {spec['measured']['count']}；"
            f"可能模板实例缺失或编译配置变化：{sorted(matches)[:5]}"
        )
        limits = spec["limits"]
        for name, res in sorted(matches.items()):
            assert res["stack"] <= limits["stack_max"], (
                f"{key} 实例 {name} STACK={res['stack']} B > 预算 {limits['stack_max']} B"
            )
            assert res["reg"] <= limits["reg_max"], (
                f"{key} 实例 {name} REG={res['reg']} > 预算 {limits['reg_max']}"
            )
            assert res["shared"] <= limits["shared_max"], (
                f"{key} 实例 {name} SHARED={res['shared']} B > 预算 {limits['shared_max']} B"
            )


def test_max_threads_contract(usage, declared_max_threads, baseline):
    """MAX_THREADS：无 ``__launch_bounds__`` 即不受限；声明值须在 [block_size, 1024]。

    目标 kernel 的 launch block size 记在基线里（computeModWithInterference=128、
    computeBFKernel=128、其余 amp/Hessian/NLL 热 kernel=256）。若将来有人加
    ``__launch_bounds__(< 低于实际 block size>)``，这里会立刻失败（否则 launch
    会在运行期报 invalid configuration）。
    """
    hw = baseline["hardware"]
    hw_limit = int(hw["max_threads_per_block"])
    assert hw_limit == baseline["max_threads"]["hardware_limit"] == 1024, (
        "MAX_THREADS 硬件上限基线应为 1024"
    )

    # 1) 所有声明了 EIATTR_MAX_THREADS 的 kernel 不得超过硬件上限。
    for name, value in sorted(declared_max_threads.items()):
        assert 1 <= value <= hw_limit, (
            f"{name} EIATTR_MAX_THREADS={value} 超出硬件上限 {hw_limit}"
        )

    # 2) 目标 kernel：若声明了上限，不得低于其 launch block size；
    #    当前均未声明（无 launch_bounds），因此是 None。
    cm = baseline["compute_mod_with_interference"]
    cm_targets = [n for n in usage if _MOD_RE.search(n)]
    assert len(cm_targets) == len(cm["instances"]), (
        f"computeMod 实例数 {len(cm_targets)} != 基线 {len(cm['instances'])}"
    )
    for name in cm_targets:
        declared = declared_max_threads.get(name)
        assert declared is None or declared >= cm["max_threads_min"], (
            f"computeModWithInterference 实例声明 MAX_THREADS={declared} < "
            f"launch block size {cm['max_threads_min']}（{name}）"
        )
        assert declared is None or declared <= cm["max_threads_max"], (
            f"computeModWithInterference 实例声明 MAX_THREADS={declared} > "
            f"{cm['max_threads_max']}（{name}）"
        )

    for key, spec in baseline["hot_kernels"].items():
        pattern = spec["pattern"]
        limits = spec["limits"]
        for name in usage:
            if pattern not in name:
                continue
            declared = declared_max_threads.get(name)
            assert declared is None or limits["max_threads_min"] <= declared <= limits["max_threads_max"], (
                f"热 kernel 家族 {key} 实例 {name} 声明 MAX_THREADS={declared} 不在 "
                f"[{limits['max_threads_min']}, {limits['max_threads_max']}]"
            )


def test_baseline_limits_are_conservative_and_within_hardware_caps(baseline):
    """基线自检：阈值 ≥ 实测、留有 ≥2× 余量（硬件封顶/旧紧规则除外）、不超硬件上限。"""
    hw_max_regs = int(baseline["hardware"]["max_regs_per_thread"])
    assert hw_max_regs == 255
    cm = baseline["compute_mod_with_interference"]
    rules = cm["stack_rules"]
    # 旧 STACK 硬规则集合：逐实例预算只能是这些值的组合。
    allowed_stack_budgets = {
        rules["no_export_max_bytes"],
        rules["no_export_200_max_bytes"],
        rules["export_max_bytes"],
        rules["export_200_max_bytes"],
    }
    # 旧 STACK 规则仍写在基线中，且阈值不低于对应桶的实测值。
    for key, spec in cm["instances"].items():
        measured_stack = spec["stack"]
        assert spec["stack_max"] >= measured_stack, f"computeMod({key}) stack_max < 实测"
        assert spec["stack_max"] in allowed_stack_budgets, (
            f"computeMod({key}) stack_max={spec['stack_max']} 不在约定预算集合 "
            f"{sorted(allowed_stack_budgets)} 内"
        )
        if key == "200,2048":
            # 旧门禁的 32 KB 紧规则：余量 1.67×（实测 19600 B），单独放宽到 ≥1.5×。
            assert spec["stack_max"] >= 1.5 * measured_stack, (
                f"computeMod({key}) stack_max={spec['stack_max']} 相对实测 "
                f"{measured_stack} 余量不足 1.5×"
            )
        else:
            # 其余每线程局部内存预算至少留 2× 余量。
            assert spec["stack_max"] >= 2 * measured_stack, (
                f"computeMod({key}) stack_max={spec['stack_max']} 相对实测 "
                f"{measured_stack} 余量不足 2×"
            )
        assert spec["shared_max"] >= max(2 * spec["shared"], 4096)
        assert spec["shared_max"] >= spec["shared"]
        assert spec["reg_max"] >= spec["reg"]
        assert spec["reg_max"] <= hw_max_regs
        if spec["reg_max"] < hw_max_regs:
            assert spec["reg_max"] >= 2 * spec["reg"], (
                f"computeMod({key}) reg_max={spec['reg_max']} 相对实测 {spec['reg']} 余量不足 2×"
            )
    assert cm["instances"]["200,0"]["stack"] <= rules["no_export_200_max_bytes"]
    assert cm["instances"]["200,2048"]["stack"] <= rules["export_200_max_bytes"]
    assert cm["instances"]["200,0"]["stack_max"] == rules["no_export_200_max_bytes"]
    assert cm["instances"]["200,2048"]["stack_max"] == rules["export_200_max_bytes"]

    for key, spec in baseline["hot_kernels"].items():
        meas, lim = spec["measured"], spec["limits"]
        assert lim["stack_max"] >= 2 * meas["max_stack"] and lim["stack_max"] >= meas["max_stack"], (
            f"热 kernel 家族 {key} stack_max={lim['stack_max']} 余量不足"
        )
        assert lim["shared_max"] >= max(2 * meas["max_shared"], 4096), (
            f"热 kernel 家族 {key} shared_max={lim['shared_max']} 余量不足"
        )
        assert lim["reg_max"] >= meas["max_reg"] and lim["reg_max"] <= hw_max_regs, (
            f"热 kernel 家族 {key} reg_max={lim['reg_max']} 越界"
        )
        if lim["reg_max"] < hw_max_regs:
            assert lim["reg_max"] >= 2 * meas["max_reg"], (
                f"热 kernel 家族 {key} reg_max={lim['reg_max']} 相对实测 {meas['max_reg']} 余量不足 2×"
            )
        assert lim["max_threads_min"] <= lim["max_threads_max"] <= (
            baseline["hardware"]["max_threads_per_block"]
        )
        assert lim["max_threads_min"] >= 128
    assert cm["max_threads_min"] >= 128
    assert cm["max_threads_max"] == baseline["hardware"]["max_threads_per_block"]


def test_cuda_so_is_not_stale_for_kernel_resource_audit():
    """``_cuda.so`` 不得比 include/src/setup.py 旧（防拿旧产物做资源“假绿”）。

    若源码已改而未重编，ptxas 资源（STACK/REG/MAX_THREADS）仍是旧值；此时资源合同
    即使通过也不能代表当前源码。修复：按目标架构重建 CUDA 后端（见 guide §7.4.3）。
    注意：纯 CPU 构建/无 `_cuda.so` 时模块级 skip 已生效；fresh clone 中 `.so`
    不在版本库，需先构建。
    """
    newest_source = max(
        [p for p in (REPO_ROOT / "include").rglob("*") if p.is_file()]
        + [p for p in (REPO_ROOT / "src").rglob("*") if p.is_file()]
        + [REPO_ROOT / "setup.py"],
        key=lambda p: p.stat().st_mtime,
    )
    so_mtime = SO.stat().st_mtime
    assert so_mtime >= newest_source.stat().st_mtime, (
        f"_cuda.so 比源码旧，资源合同测的是旧构建产物: so={SO} "
        f"(mtime={so_mtime:.0f}) < newest={newest_source.relative_to(REPO_ROOT)} "
        f"(mtime={newest_source.stat().st_mtime:.0f})；请重建 CUDA 后端"
        "（CTPWA_BACKEND=cuda TORCH_CUDA_ARCH_LIST=<arch> python3 setup.py build_ext --inplace）"
    )
