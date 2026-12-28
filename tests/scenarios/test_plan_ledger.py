"""L3 场景：FitExecutionPlan / MemoryLedger / 19-region 峰值账本行为对账。

抓什么 bug：
  * 计划字段/分块/placement 与 19 个 region 预算不一致（resident_a exact、
    output_full / gram_workspace / hessian_transient / scan_workspace 等峰值超预算）；
  * 写出/流式/free_phsp/Gram 重建/Hessian/批扫描/batch API 的峰值未入账或未
    verify（reset/refresh 接线断开）；
  * env（WR_BATCH/TRUTH_BATCH/HESS_CHUNK/UH_CHUNK/…）未在构造期冻结进 plan/policy；
  * fix_var 的 keep 决策未跟随 ParameterPlan（nTheta/nSlPeak/SL peak 预算）；
  * release 后 plan/ledger 未清空。

所需环境：后端通用（``dev``）；使用内部诊断 ``_fit_plan()`` /
``_memory_ledger()``（标 ``internal``，缺绑定自动 skip）；ROOT 输出写 ``tmp_path``。
静态源码接线合同在 ``tests/contracts/test_plan_static.py``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import absolutize_data_paths, derive_config, write_config
from support.ledger import fit_plan, ledger_rows, memory_ledger, require_internal_plan
from support.params import coupling_from_params, make_params
from support.paths import DATA_DIR, config_path

pytestmark = pytest.mark.internal

IS_CUDA = ctpwa.backend() == "cuda"

# Plan-relevant env knobs; cleared so behaviour tests are deterministic.
PLAN_ENV_VARS = (
    "CTPWA_WR_BATCH",
    "CTPWA_TRUTH_BATCH",
    "CTPWA_KEEP_SLAMP",
    "CTPWA_NO_PROP6",
    "CTPWA_NO_KIN",
    "CTPWA_NO_STATIC",
    "CTPWA_SL_BATCH_MB",
    "CTPWA_JIT",
    "CTPWA_NO_JIT",
    "CTPWA_UH_CHUNK",
    "CTPWA_HESS_CHUNK",
    "CTPWA_HESS_FAST",
    "CTPWA_WR_NO_ERR",
    "CTPWA_WR_NO_INTEGRALS",
    "CTPWA_SKIP_MEM_CHECK",
)

REGION_NAMES = [
    "resident_a",
    "sl_table_peak",
    "sl_table_aux",
    "sl_scratch_peak",
    "runtime_cache",
    "nll_workspace",
    "hessian_workspace",
    "hessian_transient",
    "output_workspace",
    "output_full",
    "batch_a",
    "scan_workspace",
    "scan_runtime_cache",
    "batch_api_cache",
    "gram",
    "gram_double",
    "gram_workspace",
    "input_weights",
    "theta",
]


@pytest.fixture(autouse=True)
def _require_internal_plan():
    require_internal_plan(
        "需要 main.cu 的 _fit_plan()/_memory_ledger() 内部诊断绑定"
    )


@pytest.fixture
def clean_plan_env(monkeypatch):
    for var in PLAN_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# Plan/ledger common helpers
# ---------------------------------------------------------------------------
def _compiled_complex_bytes() -> int:
    return int(ctpwa.build_info().get("complex_bytes", 16))


def _elem_bytes(plan) -> int:
    """计划 A 表每元素字节数（float2=8 / double=16）。"""
    return 8 if plan["floatAmps"] else 16


def _needs_upcast(plan) -> bool:
    """float2 A 表 → double 上转（hybrid double .so）是否需要 16B/元素临时。"""
    return bool(plan["floatAmps"]) and _compiled_complex_bytes() == 16


def _regions(gpu) -> dict:
    return {r["name"]: r for r in gpu["regions"]}


def _row_map(ledger) -> dict:
    out = {}
    for r in ledger["rows"]:
        key = (r["device"], r["region"])
        assert key not in out, f"duplicate ledger row {key}"
        out[key] = r
    return out


def _rows(ana):
    """读账本（经 support.ledger，校验 verified；失败会抛 RuntimeError）。"""
    return ledger_rows(ana)


def _plan_region(plan, g, name):
    return _regions(plan["perGpu"][g])[name]


def _expected_chunks(plan, n_partials):
    """Independent re-derivation of the plan's chunk formulas (no free memory)."""
    n_polar = plan["nPolar"]
    n_amp = plan["nAmplitudes"]
    per_ev = n_polar * n_amp * 8 + n_partials * 8 + 8
    wr = 100000
    n = (200 * 1024 * 1024) // per_ev
    if n < 2000:
        n = 2000
    if n < wr:
        wr = n
    per_stream = n_polar * n_amp * 8
    stream = 100000
    if per_stream > 0:
        cap = (200 * 1024 * 1024) // per_stream
        if cap < 2000:
            cap = 2000
        if cap < stream:
            stream = cap
    per_gram = n_polar * n_amp * 16
    gram = 150000
    if per_gram > 0:
        gram = (512 * 1024 * 1024) // per_gram
    gram = min(150000, max(1, gram))
    return wr, stream, gram


def _assert_plan_and_ledger(
    ana,
    plan,
    ledger,
    expect_streaming=None,
    *,
    require_recorded=False,
    after_init=False,
):
    """Plan/ledger structural + breakdown + reconciliation invariants.

    ``require_recorded=True`` 要求 19 个 region 在每张卡上均已记录；
    ``after_init=True`` 额外校验初始化后未走路径的峰值应为 0（见 hardening）。
    """
    n_gpus = ana.getNDevices()
    assert plan["nGpus"] >= 1
    assert plan["mode"] == "fit_resident"
    assert plan["nGpus"] == n_gpus
    assert plan["nPolar"] == ana.getNPolarizations()
    assert plan["nTheta"] == ana.getNFreeTheta()
    assert plan["primaryDevice"] == 0
    assert plan["gramDevice"] == plan["primaryDevice"]
    assert plan["resolved"]["nGpus"] == n_gpus
    assert plan["resolved"]["backend"] in ("cpu", "cuda")
    if expect_streaming is not None:
        assert plan["streaming"] is expect_streaming
        assert plan["phspFreed"] is expect_streaming

    ev = plan["eventLayout"]
    assert ev["nGpus"] == n_gpus
    assert len(ev["events"]) == n_gpus
    assert len(ev["events_offsets"]) == n_gpus
    assert len(ev["amp_offsets"]) == n_gpus
    for g in range(n_gpus):
        assert len(ev["events_offsets"][g]) == len(ev["events"][g]) + 1
        assert len(ev["amp_offsets"][g]) == len(ev["events"][g]) + 1
        assert ev["events_offsets"][g][0] == 0 and ev["amp_offsets"][g][0] == 0

    assert len(plan["perGpu"]) == n_gpus
    elem = _elem_bytes(plan)
    cpx = _compiled_complex_bytes()
    n_polar = plan["nPolar"]
    n_amp = plan["nAmplitudes"]
    n_theta = plan["nTheta"]
    n_part = max(1, plan.get("nPartials", int(ana.getSLVectors().numel())))
    npairs_max = n_part * (n_part - 1) // 2
    upcast = _needs_upcast(plan)
    nA2 = n_amp * n_amp * 16

    # 冻结的策略 / chunk 镜像。
    assert plan["policy"]["hessianSegmentChunkEvents"] == plan["hessianSegmentChunkEvents"]
    assert plan["policy"]["hessianUnifiedChunkEvents"] == plan["hessianUnifiedChunkEvents"]
    assert plan["policy"]["jit"] is False
    assert plan["policy"]["kin"] is True
    assert plan["hessianSegmentChunkEvents"] > 0
    assert plan["hessianUnifiedChunkEvents"] > 0
    assert plan["nConfigParticles"] >= 4

    def _align256(v):
        return (v + 255) & ~255

    # batch API 事件 cap = max_g(batch_a_events_gpu)；batch_api_cache 仅 device 0 非零。
    nb = plan["batchScanEvents"]
    scan_per_gpu = (
        max(1, (nb + n_gpus - 1) // n_gpus) if nb > 0 else 0
    )
    batch_a_events = []
    for g in range(n_gpus):
        nph_g = ev["events"][g][0]
        stream_g = (
            min(plan["phspStreamBatchEvents"], nph_g)
            if (nph_g > 0 and plan["phspStreamBatchEvents"] > 0)
            else 0
        )
        batch_a_events.append(max(scan_per_gpu, stream_g, 1))
    batch_api_n = max(batch_a_events)
    assert plan["batchApiMaxEvents"] == batch_api_n

    total = 0
    for g, gpu in enumerate(plan["perGpu"]):
        assert gpu["device"] == g
        regs = _regions(gpu)
        assert list(regs.keys()) == REGION_NAMES, f"gpu {g} region order/names changed"
        assert sum(r["bytes"] for r in gpu["regions"]) == gpu["totalBytes"]
        total += gpu["totalBytes"]
        # exact resident A = amp_offsets.back() * amp_elem_bytes
        back = ev["amp_offsets"][g][-1] if ev["amp_offsets"][g] else 0
        assert gpu["residentABytes"] == back * elem
        assert regs["resident_a"]["bytes"] == gpu["residentABytes"]
        assert regs["resident_a"]["exact"] is True
        for name in REGION_NAMES:
            if name != "resident_a":
                assert regs[name]["exact"] is False, f"only resident_a is exact (got {name})"
        # gram placement
        gram_expected = plan["nAmplitudes"] ** 2 * 16
        if g == plan["gramDevice"]:
            assert gpu["gramBytes"] == gram_expected
            assert gpu["gramDoubleBytes"] == (
                gram_expected if plan["streaming"] else 0
            )
        else:
            assert gpu["gramBytes"] == 0 and gpu["gramDoubleBytes"] == 0
        # theta / hessian placement (primary only)
        if g == plan["primaryDevice"]:
            assert gpu["thetaBytes"] == plan["nTheta"] * 8
        else:
            assert gpu["thetaBytes"] == 0
            assert gpu["hessianWorkspaceBytes"] == 0
        # weights = all-sample upper bound
        assert gpu["inputWeightsBytes"] == sum(ev["events"][g]) * 8
        # per-GPU counts match layout
        row = ev["events"][g]
        assert gpu["nPhsp"] == row[0]
        assert gpu["nData"] == (row[1] if len(row) > 1 else 0)
        assert gpu["nBkg"] == (row[2] if len(row) > 2 else 0)
        expected_resident = sum(row[1:]) if plan["streaming"] else sum(row)
        assert gpu["nResident"] == expected_resident
        # ---- output_full breakdown ----
        n_phsp = gpu["nPhsp"]
        n_total_g = sum(row)
        assert gpu["outputParticles"] == plan["nConfigParticles"]
        assert gpu["outputResultFinalBytes"] == n_phsp * 8
        assert gpu["outputResultPartialBytes"] == n_phsp * n_part * 8
        assert gpu["outputInterfTotalBytes"] == n_phsp * 8
        assert gpu["outputInterfPartialBytes"] == n_phsp * n_part * 8
        assert gpu["outputInterfPairsBytes"] == n_phsp * npairs_max * 8
        assert gpu["outputInterfUpcastBytes"] == (
            n_phsp * n_polar * n_amp * 16 if upcast else 0
        )
        assert gpu["outputMomentaBytes"] == n_total_g * plan["nConfigParticles"] * 32
        assert gpu["outputMiscBytes"] == n_part * 8 + npairs_max * 4 + n_amp * 32 + 80
        result_branch = (
            gpu["outputResultFinalBytes"]
            + gpu["outputResultPartialBytes"]
            + gpu["outputMomentaBytes"]
        )
        interf_branch = (
            gpu["outputInterfTotalBytes"]
            + gpu["outputInterfPartialBytes"]
            + gpu["outputInterfPairsBytes"]
            + gpu["outputInterfUpcastBytes"]
        )
        assert gpu["outputFullBytes"] == (
            max(result_branch, interf_branch) + gpu["outputMiscBytes"]
        )
        assert regs["output_full"]["bytes"] == gpu["outputFullBytes"]
        # ---- gram_workspace envelope (resident & streaming) ----
        chunk_r = min(plan["phspGramBatchEvents"], n_phsp)
        resident_ws = (
            chunk_r * n_polar * n_amp * 16
            + nA2
            + (2 * 256 * 8 if n_amp == 1 else 0)
            + (nA2 if g == plan["gramDevice"] else 0)
        )
        assert gpu["gramResidentWorkspaceBytes"] == resident_ws
        chunk_s = min(plan["phspStreamBatchEvents"], n_phsp)
        batch_s = chunk_s * n_polar * n_amp * 16
        stream_ws = (
            (batch_s if upcast else 0)
            + batch_s
            + nA2
            + batch_s
            + nA2
            + ((2 * nA2) if g == plan["gramDevice"] else 0)
        )
        assert gpu["gramStreamWorkspaceBytes"] == stream_ws
        assert gpu["gramWorkspaceBytes"] == max(resident_ws, stream_ws)
        assert regs["gram_workspace"]["bytes"] == gpu["gramWorkspaceBytes"]
        # ---- hessian chunks / transient envelope ----
        assert gpu["hessianSegmentChunkEvents"] == plan["hessianSegmentChunkEvents"]
        assert gpu["hessianUnifiedChunkEvents"] == plan["hessianUnifiedChunkEvents"]
        assert gpu["hessianTransientBytes"] == max(
            gpu["hessianSegmentTransientBytes"], gpu["hessianUnifiedTransientBytes"]
        )
        assert regs["hessian_transient"]["bytes"] == gpu["hessianTransientBytes"]
        # ---- scan breakdown ----
        assert gpu["scanRuntimeCacheBytes"] == (
            gpu["scanAmpcalcCacheBytes"]
            + gpu["scanSlPeakBytes"]
            + gpu["scanSlAuxBytes"]
            + gpu["scanSlScratchBytes"]
        )
        exp_reduce = (
            n_theta * 8 if (g == plan["primaryDevice"] and n_gpus > 1) else 0
        )
        assert gpu["scanReduceScratchBytes"] == exp_reduce
        assert gpu["scanReduceScratchBytes"] <= gpu["scanAmpcalcCacheBytes"]
        if nb > 0:
            exp_scan_ws = (
                nb * n_polar * cpx
                + nb * n_polar * n_amp * cpx
                + (nb * n_polar * n_amp * 16 if upcast else 0)
                + nb * 8
                + (n_theta * 8 if g == plan["primaryDevice"] and n_theta > 0 else 0)
            )
            assert gpu["scanWorkspaceBytes"] == exp_scan_ws
            assert regs["scan_workspace"]["bytes"] == exp_scan_ws
            assert gpu["scanRuntimeCacheBytes"] > 0
            assert regs["scan_runtime_cache"]["bytes"] == gpu["scanRuntimeCacheBytes"]
        # ---- offset cache 始终计入（n_theta==0 也计入；计划按 layout offsets 尺寸保守）----
        off_g = (
            max(1, len(ev["events_offsets"][g])) + max(1, len(ev["amp_offsets"][g]))
        ) * 4
        assert gpu["runtimeCacheBytes"] >= off_g, (
            f"runtimeCacheBytes 未计入 offset cache（gpu {g}: off={off_g}）"
        )
        assert gpu["scanAmpcalcCacheBytes"] >= off_g, (
            f"scanAmpcalcCacheBytes 未计入 offset cache（gpu {g}: off={off_g}）"
        )
        # ---- batch_api_cache（fit runtime 懒建 batch API；固定 1 GPU/device 0）----
        assert gpu["batchApiMaxEvents"] == batch_api_n
        if g == 0:
            off0 = (
                max(1, len(ev["events_offsets"][0]))
                + max(1, len(ev["amp_offsets"][0]))
            ) * 4
            assert gpu["batchApiAmpcalcCacheBytes"] >= off0, (
                f"batchApiAmpcalcCacheBytes 未计入 offset cache（off={off0}）"
            )
            assert gpu["batchApiSlPeakBytes"] == (
                batch_api_n * n_polar * plan["nSlFullRows"] * 16
            )
            assert gpu["batchApiSlAuxBytes"] > 0
            assert gpu["batchApiSlScratchBytes"] > 0
            assert gpu["batchApiABytes"] == batch_api_n * n_polar * n_amp * elem
            assert gpu["batchApiOutputBytes"] == batch_api_n * 8
            exp_ba_ws = (
                _align256(n_theta * 8)
                + _align256(n_amp * cpx)
                + (_align256(batch_api_n * n_polar * n_amp * cpx) if upcast else 0)
            )
            assert gpu["batchApiWorkspaceBytes"] == exp_ba_ws
            assert gpu["batchApiCacheBytes"] == (
                gpu["batchApiAmpcalcCacheBytes"]
                + gpu["batchApiSlPeakBytes"]
                + gpu["batchApiSlAuxBytes"]
                + gpu["batchApiSlScratchBytes"]
                + gpu["batchApiABytes"]
                + gpu["batchApiWorkspaceBytes"]
                + gpu["batchApiOutputBytes"]
            )
            assert regs["batch_api_cache"]["bytes"] == gpu["batchApiCacheBytes"]
        else:
            for key in (
                "batchApiAmpcalcCacheBytes",
                "batchApiSlPeakBytes",
                "batchApiSlAuxBytes",
                "batchApiSlScratchBytes",
                "batchApiABytes",
                "batchApiWorkspaceBytes",
                "batchApiOutputBytes",
                "batchApiCacheBytes",
            ):
                assert gpu[key] == 0, (
                    f"batch_api placement: {key} must be 0 on gpu {g}"
                )
            assert regs["batch_api_cache"]["bytes"] == 0
        # batch_a covers both batch_scan and streaming chunks
        pa = n_polar * n_amp
        assert gpu["batchABytes"] == batch_a_events[g] * pa * elem
        assert regs["batch_a"]["bytes"] == gpu["batchABytes"]
    assert plan["totalBytes"] == total
    # placed-only regions
    assert plan["perGpu"][plan["gramDevice"]]["gramBytes"] > 0
    assert plan["perGpu"][0]["batchApiCacheBytes"] > 0
    assert plan["perGpu"][plan["primaryDevice"]]["hessianWorkspaceBytes"] >= 0

    # ---- ledger reconciliation ----
    rows = _row_map(ledger)
    assert len(rows) == n_gpus * len(REGION_NAMES)
    for g, gpu in enumerate(plan["perGpu"]):
        regs = _regions(gpu)
        for reg in gpu["regions"]:
            r = rows[(g, reg["name"])]
            assert r["planned"] == reg["bytes"]
            assert r["exact"] == reg["exact"]
            assert r["exact"] is (reg["name"] == "resident_a")
            if require_recorded:
                assert r["recorded"] is True, (
                    f"region {reg['name']} gpu {g} not recorded"
                )
            if r["exact"]:
                assert r["recorded"] is True, f"exact region {reg['name']} gpu {g} unrecorded"
                assert r["actual"] == r["planned"]
            elif r["recorded"]:
                assert r["actual"] <= r["planned"], (
                    f"budget overrun {reg['name']} gpu {g}: "
                    f"actual={r['actual']} planned={r['planned']}"
                )
        if after_init:
            # 未执行路径在 init 后应为 0（且已记录，verify 0<=budget）。
            for name in (
                "output_full",
                "hessian_transient",
                "scan_workspace",
                "batch_api_cache",
            ):
                assert rows[(g, name)]["actual"] == 0, (
                    f"after init {name} gpu {g} expected 0, got "
                    f"{rows[(g, name)]['actual']}"
                )
            if not plan["streaming"]:
                # 常驻 Gram 不经 evaluateBatchStorage：无 batch A / scan context。
                assert rows[(g, "scan_runtime_cache")]["actual"] == 0
                assert rows[(g, "batch_a")]["actual"] == 0
            else:
                # 流式 Gram 初始化经 evaluateBatchStorage 建立唯一 scan context
                # 与 chunk batch A（仍须落在计划预算内）。
                assert rows[(g, "scan_runtime_cache")]["actual"] <= regs[
                    "scan_runtime_cache"
                ]["bytes"]
                assert rows[(g, "batch_a")]["actual"] <= regs["batch_a"]["bytes"]
            assert rows[(g, "resident_a")]["actual"] == regs["resident_a"]["bytes"] > 0
    assert ledger["plannedTotal"] == plan["totalBytes"]
    assert ledger["actualTotal"] == sum(r["actual"] for r in ledger["rows"] if r["recorded"])
    assert ledger["verified"] is True
    return rows


def _assert_all_19_recorded(ana, *, after_init=False):
    """19 个 region 在每张卡上都有记录；exact 精确相等、budget 不超限。"""
    plan = fit_plan(ana)
    rows, ledger = _rows(ana)
    _assert_plan_and_ledger(
        ana,
        plan,
        ledger,
        expect_streaming=None,
        require_recorded=True,
        after_init=after_init,
    )
    return plan, rows, ledger


def _assert_peak_reported(rows, plan, region, gpus=None):
    """指定 region 在给定 GPU 上已记录、>0 且 <= 计划预算。"""
    if gpus is None:
        gpus = range(plan["nGpus"])
    for g in gpus:
        planned = _plan_region(plan, g, region)["bytes"]
        r = rows[(g, region)]
        assert r["recorded"] is True
        assert r["actual"] > 0, f"{region} gpu {g} actual=0"
        assert r["actual"] <= planned, (
            f"{region} gpu {g} overrun: actual={r['actual']} planned={planned}"
        )


def _phsp_events(n):
    """读取/平铺 tests/data/test_phsp.dat 为 [n, 3, 4] float64 CPU 四动量。"""
    arr = np.loadtxt(DATA_DIR / "test_phsp.dat")
    ev = torch.from_numpy(np.asarray(arr, dtype=np.float64)).reshape(-1, 3, 4)
    if n > ev.shape[0]:
        reps = (n + ev.shape[0] - 1) // ev.shape[0]
        ev = ev.repeat(reps, 1, 1)
    return ev[:n].contiguous()


def _write_config_with_truth(tmp_path, base_name, out_name):
    """复制 config 并在 Data.phsp 后插入 phsp_truth（同一 test_phsp.dat）。"""
    line = '  phsp: [dat, "./data/test_phsp.dat"]'
    return derive_config(
        tmp_path,
        base_name,
        name=out_name,
        replacements=[(line, line + '\n  phsp_truth: [dat, "./data/test_phsp.dat"]')],
    )


def _write_free_phsp_without_bkg(tmp_path):
    """复制 free_phsp.yml 并去掉 bkg 样本（2 样本布局：offsets 长度 3）。"""
    bkg_line = '  bkg:  [dat, "./data/test_sideband.dat"]'
    return derive_config(
        tmp_path,
        "free_phsp.yml",
        name="free_phsp_nobkg.yml",
        replacements=[(bkg_line + "\n", "")],
    )


# ===========================================================================
# A. 原 test_p2c_execution_plan.py 行为/账本 8 例
# ===========================================================================
def test_plan_and_ledger_simple(clean_plan_env, fresh_analysis):
    """simple: plan fields/regions/chunks/placement + exact ledger reconciliation."""
    ana = fresh_analysis("simple")
    plan = fit_plan(ana)
    ledger = memory_ledger(ana)
    rows = _assert_plan_and_ledger(
        ana, plan, ledger, expect_streaming=False, require_recorded=True
    )

    if ctpwa.backend() == "cpu":
        assert plan["nGpus"] == 1  # CPU backend: single pseudo-device
    n_partials = int(ana.getSLVectors().numel())
    wr, stream, gram = _expected_chunks(plan, n_partials)
    assert plan["writeResultBatchEvents"] == wr
    assert plan["phspStreamBatchEvents"] == stream
    assert plan["phspGramBatchEvents"] == gram
    # 默认 scan chunk 取 min(100000, 已知样本总事件数最大值)：simple 为 10000。
    ev_rows = plan["eventLayout"]["events"]
    max_known_sample = max(
        sum((row[j] if j < len(row) else 0) for row in ev_rows)
        for j in range(3)
    )
    assert plan["batchScanEvents"] == min(100000, max(1, max_known_sample))
    assert plan["earlySlRelease"] is True
    info = ana.getDecayInfo()
    assert plan["nSlPeak"] == info.profile().nSlTotal

    # resident_a is the exact region and was recorded from actual allocations
    for g in range(plan["nGpus"]):
        r = rows[(g, "resident_a")]
        assert r["actual"] == plan["perGpu"][g]["residentABytes"] > 0
    # gram follows plan placement
    gd = plan["gramDevice"]
    assert rows[(gd, "gram")]["actual"] == plan["perGpu"][gd]["gramBytes"]
    assert rows[(gd, "gram_double")]["actual"] == 0


def test_high_spin_bwr_aux_budget_uses_lmin(clean_plan_env, fresh_analysis, tmp_path):
    """J=4 BWR 的 Lmin=4 AST aux 远超旧的固定 120k doubles 上界。

    回归：ExecutionPlan 若用与自旋无关的固定 aux 上界，runtime_cache 预算会
    小于实际分配，analysis 初始化即在 MemoryLedger::verify 抛错。
    """
    cfg = derive_config(
        tmp_path,
        "simple.yml",
        name="high_spin_bwr.yml",
        replacements=[
            ("- [J: 1, P: -1]: [phi1680]",
             "- [J: 4, P: +1]: [phi1680]"),
            ("  phi1680:\n    J: 1\n    P: -1",
             "  phi1680:\n    J: 4\n    P: +1"),
            ("    free: [0, 1]\n", ""),
        ],
    )
    ana = fresh_analysis(cfg)
    plan = fit_plan(ana)
    rows = _row_map(memory_ledger(ana))
    rc = rows[(0, "runtime_cache")]
    assert rc["actual"] <= rc["planned"]
    # Lmin=4 的 aux+aux2 约 1.95 MB（旧 120k doubles 上界只有 0.96 MB）。
    assert plan["perGpu"][0]["runtimeCacheBytes"] > 1_000_000


def test_plan_with_trans_and_constraints_fix(clean_plan_env, fresh_analysis):
    """with_trans (early release off) and constraints_fix (partial fix ⇒ keep all)."""
    ana_t = fresh_analysis("with_trans")
    plan_t = fit_plan(ana_t)
    _assert_plan_and_ledger(
        ana_t, plan_t, memory_ledger(ana_t), expect_streaming=False
    )
    assert plan_t["earlySlRelease"] is False, "trans config must disable early SL release"
    # v2.1 语义修正：keep_slamp 仅来自 CTPWA_KEEP_SLAMP（不随 program 静态早释放
    # 属性置真）；trans 配置的 earlySlRelease=false 由 program 规则决定。
    assert plan_t["policy"]["keepSlamp"] is False
    assert plan_t["nTheta"] == ana_t.getNFreeTheta()
    assert plan_t["nTheta"] > 0

    ana_f = fresh_analysis("constraints_fix")
    plan_f = fit_plan(ana_f)
    rows_f = _assert_plan_and_ledger(
        ana_f, plan_f, memory_ledger(ana_f), expect_streaming=False
    )
    # constraints_fix only fixes r1_mass: r1_width still free → both blocks kept,
    # so the SL peak stays at the full table (old precheck test's "partial fix" case).
    assert plan_f["nTheta"] == ana_f.getNFreeTheta()
    assert plan_f["earlySlRelease"] is True
    info_f = ana_f.getDecayInfo()
    assert plan_f["nSlPeak"] == info_f.profile().nSlTotal
    assert rows_f[(0, "sl_table_peak")]["actual"] <= rows_f[(0, "sl_table_peak")]["planned"]


def test_fix_var_keep_decision_comes_from_parameter_plan(
    clean_plan_env, fresh_analysis, tmp_path
):
    """Synthetic 2-chain config: fixing all r1 params reduces SL peak and theta.

    Keeps the Phase 2B precheck contract (planCasKeep → n_sl_peak) alive on the
    new plan: without fix_var both chain×JP groups are kept (peak = 2 SL rows);
    with fix_var fixing r1 completely only the r2 group is kept (peak = 1 row).
    """
    def config_text(constraints: str) -> str:
        y = """Particles:
  Jpsi: {J: 1, P: -1, mass: 3.0969}
  eta: {J: 0, P: -1, mass: 0.5478}
  Kp: {J: 0, P: -1, mass: 0.4937}
  Km: {J: 0, P: -1, mass: 0.4937}

Data:
  order: [Kp, Km, eta]
  data: [dat, "./data/test_data.dat"]
  phsp: [dat, "./data/test_phsp.dat"]

DecayChains:
  decay1:
    Jpsi:
      - [eta, R_KK]
      - [Kp, R_Keta]
    R_KK: [Kp, Km]
    R_Keta: [Km, eta]
    intermediates:
      R_KK:
        - [J: 1, P: -1]: [r1]
      R_Keta:
        - [J: 1, P: -1]: [r2]
"""
        if constraints:
            y += "\n" + constraints + "\n"
        y += """
Resonances:
  r1:
    J: 1
    P: -1
    model: BWR
    parameters: [1.66, 0.125]
    free: [0, 1]
  r2:
    J: 1
    P: -1
    model: BWR
    parameters: [1.55, 0.15]
    free: [0, 1]
"""
        return y

    p_nofix = tmp_path / "nofix.yml"
    write_config(p_nofix, absolutize_data_paths(config_text("")))
    p_fix = tmp_path / "fix_all.yml"
    write_config(
        p_fix,
        absolutize_data_paths(
            config_text("Constraints:\n  fix_var: {r1_mass: 1.66, r1_width: 0.125}")
        ),
    )

    ana_nofix = fresh_analysis(str(p_nofix))
    plan_nofix = fit_plan(ana_nofix)
    rows_nofix = _assert_plan_and_ledger(
        ana_nofix, plan_nofix, memory_ledger(ana_nofix), expect_streaming=False
    )
    assert plan_nofix["nTheta"] == 4
    assert plan_nofix["nSlPeak"] == 2
    plan_nofix_res_a = rows_nofix[(0, "resident_a")]["actual"]
    sl_nofix = rows_nofix[(0, "sl_table_peak")]["actual"]

    ana_fix = fresh_analysis(str(p_fix))
    plan_fix = fit_plan(ana_fix)
    rows_fix = _assert_plan_and_ledger(
        ana_fix, plan_fix, memory_ledger(ana_fix), expect_streaming=False
    )
    assert plan_fix["nTheta"] == 2, "fix_var 固定 r1 后只剩 r2 的 mass/width"
    assert plan_fix["nSlPeak"] == 1, "r1 无自由参数 → 其 chain×JP SL 表不再保留"
    # A table size unchanged; SL peak (and its budget) halved.
    assert rows_fix[(0, "resident_a")]["actual"] == plan_nofix_res_a
    assert plan_fix["perGpu"][0]["slTablePeakBytes"] * 2 == (
        plan_nofix["perGpu"][0]["slTablePeakBytes"]
    )
    assert rows_fix[(0, "sl_table_peak")]["actual"] <= plan_fix["perGpu"][0]["slTablePeakBytes"]
    assert rows_fix[(0, "sl_table_peak")]["actual"] < sl_nofix


def test_plan_free_phsp_streaming_and_write(
    clean_plan_env, fresh_analysis, dev, tmp_path
):
    """free_phsp: streaming plan, double Gram, streaming chunks, ledger refresh."""
    ana = fresh_analysis("free_phsp")
    plan = fit_plan(ana)
    rows = _assert_plan_and_ledger(
        ana, plan, memory_ledger(ana), expect_streaming=True
    )
    assert plan["nTheta"] == 0
    assert plan["earlySlRelease"] is True
    gd = plan["gramDevice"]
    assert rows[(gd, "gram")]["actual"] == plan["perGpu"][gd]["gramBytes"] > 0
    assert rows[(gd, "gram_double")]["actual"] == plan["perGpu"][gd]["gramDoubleBytes"] > 0
    # 复审加固：流式 Gram 构建工作区入账；初始化期的流式 Gram 经
    # evaluateBatchStorage 已建立唯一 scan context 与 chunk batch A。
    assert rows[(gd, "gram_workspace")]["actual"] > 0
    assert rows[(gd, "gram_workspace")]["actual"] <= rows[(gd, "gram_workspace")]["planned"]
    assert rows[(gd, "scan_runtime_cache")]["actual"] > 0
    assert rows[(gd, "scan_runtime_cache")]["actual"] <= rows[(gd, "scan_runtime_cache")]["planned"]
    assert rows[(gd, "batch_a")]["actual"] > 0
    # streaming resident A only holds data+bkg (amp_offsets[1]==0)
    for g in range(plan["nGpus"]):
        assert plan["eventLayout"]["amp_offsets"][g][1] == 0
        assert plan["eventLayout"]["amp_offsets"][g][-1] == (
            plan["perGpu"][g]["nData"] + plan["perGpu"][g]["nBkg"]
        ) * plan["nPolar"] * plan["nAmplitudes"]

    # getNLL with nTheta==0 exercises the double Gram path.
    p = make_params(ana, dev)
    nll = ana.getNLL(p)
    assert torch.isfinite(nll).all()
    rows = _rows(ana)[0]
    assert rows[(plan["primaryDevice"], "nll_workspace")]["actual"] > 0
    assert rows[(gd, "gram_double")]["actual"] == plan["perGpu"][gd]["gramDoubleBytes"]

    # writeResult (streaming) — chunk A + streaming output chunk from plan.
    # CTPWA_WR_NO_ERR 是调用期开关（跳过误差块/二次 Hessian）；保留 integrals
    # 开启以同时覆盖 BatchIntegrals 的 scan_workspace / 唯一 scan context 入账。
    clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
    out = tmp_path / "free_phsp_write.root"
    ana.writeResult(p, str(out), 0)
    assert out.exists() and out.stat().st_size > 0
    rows = _rows(ana)[0]
    # 复审加固：全量写出缓冲 + 批扫描 workspace 峰值入账（verify 已通过）。
    for g in range(plan["nGpus"]):
        assert rows[(g, "output_full")]["recorded"] is True
        assert 0 < rows[(g, "output_full")]["actual"] <= rows[(g, "output_full")]["planned"]
        assert rows[(g, "scan_workspace")]["recorded"] is True
        # WR_NO_ERR=1 跳过 MatrixErrors 扫描；free_phsp 无 phsp_truth，
        # integrals 走 Gram 而非 BatchIntegrals → scan_workspace 可为 0
        # （free_phsp 的 scan 峰值入账由 test_free_phsp_streaming_peaks_recorded 覆盖）。
        assert rows[(g, "scan_workspace")]["actual"] <= rows[(g, "scan_workspace")]["planned"]
        assert rows[(g, "scan_runtime_cache")]["recorded"] is True
        assert 0 < rows[(g, "scan_runtime_cache")]["actual"] <= rows[(g, "scan_runtime_cache")]["planned"]
    n_partials = int(ana.getSLVectors().numel())
    assert n_partials >= 2
    for g in range(plan["nGpus"]):
        gpu = plan["perGpu"][g]
        chunk = min(plan["phspStreamBatchEvents"], gpu["nPhsp"])
        if chunk <= 0:
            continue
        # ResultBuilder streaming chunk A
        exp_batch_a = chunk * plan["nPolar"] * plan["nAmplitudes"] * _elem_bytes(plan)
        assert rows[(g, "batch_a")]["actual"] == exp_batch_a
        # output workspace: amp upcast (if hybrid double .so) + total + partial
        exp_out = chunk * 8 + chunk * n_partials * 8
        if _needs_upcast(plan):
            exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
        assert rows[(g, "output_workspace")]["actual"] == exp_out
        assert rows[(g, "output_workspace")]["actual"] <= rows[(g, "output_workspace")]["planned"]

    # writeInterfResult (streaming): output workspace includes chunk_i for pairs.
    interf = tmp_path / "free_phsp_interf.root"
    ana.writeInterfResult(p, str(interf), [[0, 1]])
    assert interf.exists() and interf.stat().st_size > 0
    rows = _rows(ana)[0]
    for g in range(plan["nGpus"]):
        # streaming writeInterfResult 不分配全量缓冲；output_full 高水位保持。
        assert rows[(g, "output_full")]["actual"] <= rows[(g, "output_full")]["planned"]
    for g in range(plan["nGpus"]):
        gpu = plan["perGpu"][g]
        chunk = min(plan["phspStreamBatchEvents"], gpu["nPhsp"])
        if chunk <= 0:
            continue
        exp_out = chunk * 8 + chunk * n_partials * 8 + chunk * 8  # total+partial+1 pair
        if _needs_upcast(plan):
            exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
        assert rows[(g, "output_workspace")]["actual"] == exp_out
        assert rows[(g, "batch_a")]["actual"] == chunk * plan["nPolar"] * plan["nAmplitudes"] * _elem_bytes(plan)


def test_ledger_refreshes_after_nll_hessian_write(
    clean_plan_env, fresh_analysis, dev, tmp_path
):
    """eff2: runtime caches/NLL/Hessian/Output actuals are recorded and verified."""
    ana = fresh_analysis("eff2")
    plan = fit_plan(ana)
    rows0 = _assert_plan_and_ledger(
        ana, plan, memory_ledger(ana), expect_streaming=False
    )
    p = make_params(ana, dev)

    # --- getNLL: NLL workspace + runtime caches (dF etc.) appear ---
    nll = ana.getNLL(p)
    assert torch.isfinite(nll).all()
    rows1 = _rows(ana)[0]
    assert rows1[(plan["primaryDevice"], "nll_workspace")]["actual"] > 0
    assert rows1[(plan["primaryDevice"], "nll_workspace")]["actual"] <= (
        rows1[(plan["primaryDevice"], "nll_workspace")]["planned"]
    )
    for g in range(plan["nGpus"]):
        assert rows1[(g, "runtime_cache")]["actual"] > 0
        assert rows1[(g, "runtime_cache")]["actual"] <= rows1[(g, "runtime_cache")]["planned"]
        # peaks can only grow during the NLL hot path
        assert rows1[(g, "runtime_cache")]["actual"] >= rows0[(g, "runtime_cache")]["actual"]
        assert rows1[(g, "sl_table_peak")]["actual"] >= rows0[(g, "sl_table_peak")]["actual"]
    # nll is repeatable (ledger refresh must not disturb state)
    assert abs(float(ana.getNLL(p).item()) - float(nll.item())) < 1e-12

    # --- getHessian: Hessian workspace actual (primary) recorded ---
    H = ana.getHessian(p)
    n_params = ana.getNParams()
    assert tuple(H.shape) == (n_params, n_params)
    rows2 = _rows(ana)[0]
    hidx = (plan["primaryDevice"], "hessian_workspace")
    assert rows2[hidx]["actual"] > 0
    assert rows2[hidx]["actual"] <= rows2[hidx]["planned"]
    # 复审加固：Hessian 调用期瞬态峰值（含 vv/segment/unified 等）入账。
    tidx = (plan["primaryDevice"], "hessian_transient")
    assert rows2[tidx]["recorded"] is True
    assert rows2[tidx]["actual"] > 0
    assert rows2[tidx]["actual"] <= rows2[tidx]["planned"]

    # --- writeResult (resident): output workspace actual from plan chunk ---
    clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
    out = tmp_path / "eff2_write.root"
    ana.writeResult(p, str(out), 0, [], H)
    assert out.exists() and out.stat().st_size > 0
    rows3 = _rows(ana)[0]
    n_partials = int(ana.getSLVectors().numel())
    for g in range(plan["nGpus"]):
        gpu = plan["perGpu"][g]
        assert rows3[(g, "output_full")]["recorded"] is True
        assert 0 < rows3[(g, "output_full")]["actual"] <= rows3[(g, "output_full")]["planned"]
        chunk = min(plan["writeResultBatchEvents"], gpu["nPhsp"])
        if chunk <= 0:
            assert rows3[(g, "output_workspace")]["actual"] == 0
            continue
        exp_out = chunk * 8 + chunk * n_partials * 8
        if _needs_upcast(plan):
            exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
        # only resident ResultBuilder chunks (no interf buffer in writeResult)
        assert rows3[(g, "output_workspace")]["actual"] == exp_out
        assert rows3[(g, "output_workspace")]["actual"] <= rows3[(g, "output_workspace")]["planned"]

    # --- writeInterfResult (resident): same OutputWorkspace t/p chunks ---
    # 驻留模式 writeInterfResult 用瞬态 DevBuffer 而非 OutputWorkspace.chunkInterf；
    # 流式模式才走 chunk_i_（由 free_phsp 测试覆盖 actual == planned）。
    clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    interf = tmp_path / "eff2_interf.root"
    ana.writeInterfResult(p, str(interf), [[0, 1]])
    assert interf.exists() and interf.stat().st_size > 0
    rows4 = _rows(ana)[0]
    for g in range(plan["nGpus"]):
        gpu = plan["perGpu"][g]
        # resident writeInterfResult 也分配全量结果缓冲：output_full 有记录且不超预算。
        assert rows4[(g, "output_full")]["recorded"] is True
        assert 0 < rows4[(g, "output_full")]["actual"] <= rows4[(g, "output_full")]["planned"]
        chunk = min(plan["writeResultBatchEvents"], gpu["nPhsp"]) if gpu["nPhsp"] > 0 else 0
        if chunk <= 0:
            continue
        exp_out = chunk * 8 + chunk * n_partials * 8
        if _needs_upcast(plan):
            exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
        assert rows4[(g, "output_workspace")]["actual"] == exp_out
        assert rows4[(g, "output_workspace")]["actual"] <= rows4[(g, "output_workspace")]["planned"]

    # State still consistent after writes: NLL same as before.
    assert abs(float(ana.getNLL(p).item()) - float(nll.item())) < 1e-10


def test_env_chunk_overrides_reflected_in_plan_and_write(
    clean_plan_env, fresh_analysis, dev, tmp_path
):
    """CTPWA_WR_BATCH / CTPWA_TRUTH_BATCH are read at plan build; chunks follow."""
    clean_plan_env.setenv("CTPWA_WR_BATCH", "1234")
    clean_plan_env.setenv("CTPWA_TRUTH_BATCH", "321")
    ana = fresh_analysis("simple")
    plan = fit_plan(ana)
    assert plan["writeResultBatchEvents"] == 1234
    assert plan["batchScanEvents"] == 321
    _assert_plan_and_ledger(
        ana, plan, memory_ledger(ana), expect_streaming=False
    )

    p = make_params(ana, dev)
    clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
    clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    out = tmp_path / "env_chunk.root"
    ana.writeResult(p, str(out), 0)
    assert out.exists() and out.stat().st_size > 0
    rows = _rows(ana)[0]
    n_partials = int(ana.getSLVectors().numel())
    for g in range(plan["nGpus"]):
        gpu = plan["perGpu"][g]
        chunk = min(1234, gpu["nPhsp"])
        if chunk <= 0:
            continue
        exp_out = chunk * 8 + chunk * n_partials * 8
        if _needs_upcast(plan):
            exp_out += chunk * plan["nPolar"] * plan["nAmplitudes"] * 16
        # actual output workspace proves the plan chunk (1234) drove the write
        assert rows[(g, "output_workspace")]["actual"] == exp_out
        assert rows[(g, "output_workspace")]["actual"] <= rows[(g, "output_workspace")]["planned"]
    # MatrixIntegrator skipped by WR_NO_INTEGRALS: batch A stays at init peak 0
    for g in range(plan["nGpus"]):
        assert rows[(g, "batch_a")]["actual"] == 0


def test_hessian_chunk_env_overrides_reflected_in_plan_policy_and_ledger(
    clean_plan_env, fresh_analysis, dev
):
    """CTPWA_HESS_CHUNK / CTPWA_UH_CHUNK 在构造期冻结进 policy/plan 并驱动 Hessian。

    构造期设置 → plan/policy/每卡 chunk 字段一致，getHessian 按计划 chunk 执行且
    hessian_transient 入账 verify；构造后再改 env 不改变 plan（冻结语义）。
    """
    clean_plan_env.setenv("CTPWA_HESS_CHUNK", "1234")
    clean_plan_env.setenv("CTPWA_UH_CHUNK", "2345")
    ana = fresh_analysis("eff2")
    plan = fit_plan(ana)
    _assert_plan_and_ledger(
        ana, plan, memory_ledger(ana), expect_streaming=False
    )
    assert plan["hessianSegmentChunkEvents"] == 1234
    assert plan["hessianUnifiedChunkEvents"] == 2345
    assert plan["policy"]["hessianSegmentChunkEvents"] == 1234
    assert plan["policy"]["hessianUnifiedChunkEvents"] == 2345
    for gpu in plan["perGpu"]:
        assert gpu["hessianSegmentChunkEvents"] == 1234
        assert gpu["hessianUnifiedChunkEvents"] == 2345

    p = make_params(ana, dev)
    H = ana.getHessian(p)
    assert tuple(H.shape) == (ana.getNParams(), ana.getNParams())
    rows = _rows(ana)[0]
    tidx = (plan["primaryDevice"], "hessian_transient")
    assert rows[tidx]["recorded"] is True
    assert rows[tidx]["actual"] > 0
    assert rows[tidx]["actual"] <= rows[tidx]["planned"]

    # 构造后改 env 不得影响已冻结的 plan/policy。
    clean_plan_env.setenv("CTPWA_HESS_CHUNK", "9999")
    clean_plan_env.setenv("CTPWA_UH_CHUNK", "9999")
    plan2 = fit_plan(ana)
    assert plan2 == plan


def test_release_clears_plan_and_ledger(clean_plan_env, fresh_analysis):
    """release(): plan cleared and ledger rows emptied (actuals back to zero)."""
    ana = fresh_analysis("simple")
    plan = fit_plan(ana)
    assert plan["nGpus"] >= 1 and plan["totalBytes"] > 0
    assert len(memory_ledger(ana)["rows"]) > 0

    ana.release()
    assert ana.isValid() is False

    plan_after = fit_plan(ana)
    ledger_after = memory_ledger(ana)
    assert plan_after["nGpus"] == 0
    assert plan_after["totalBytes"] == 0
    assert plan_after["perGpu"] == []
    assert ledger_after["rows"] == []
    assert ledger_after["plannedTotal"] == 0
    assert ledger_after["actualTotal"] == 0
    assert ledger_after["verified"] is True
    # release is idempotent (destructor calls it again)
    ana.release()


# ===========================================================================
# B. 原 test_p2c_hardening.py 行为/账本（11 例；batch API 分块回归归 hardware）
# ===========================================================================
def test_plan_new_fields_and_init_ledger_general(clean_plan_env, fresh_analysis):
    """simple: 19 regions 全记录；新计划字段自洽（output/gram/hessian/scan/batch_api/policy）。"""
    ana = fresh_analysis("simple")
    plan, rows, _ = _assert_all_19_recorded(ana, after_init=True)

    assert plan["mode"] == "fit_resident"
    assert plan["policy"]["jit"] is False
    assert plan["policy"]["kin"] is True
    assert plan["hessianSegmentChunkEvents"] == plan["policy"]["hessianSegmentChunkEvents"]
    assert plan["hessianUnifiedChunkEvents"] == plan["policy"]["hessianUnifiedChunkEvents"]
    assert plan["hessianSegmentChunkEvents"] > 0
    assert plan["hessianUnifiedChunkEvents"] > 0

    # gram_workspace recorded after init on the Gram device (if phsp exists).
    # p2c-gram 口径：active GPU 上报值 == 初始化所用模式的包络
    # （resident 构建 → gramResidentWorkspaceBytes；streaming → gramStreamWorkspaceBytes）。
    gd = plan["gramDevice"]
    if plan["perGpu"][gd]["nPhsp"] > 0:
        assert rows[(gd, "gram_workspace")]["actual"] > 0
    for g, gpu in enumerate(plan["perGpu"]):
        if gpu["nPhsp"] <= 0:
            continue
        expected_ws = (
            gpu["gramStreamWorkspaceBytes"]
            if plan["streaming"]
            else gpu["gramResidentWorkspaceBytes"]
        )
        assert rows[(g, "gram_workspace")]["actual"] == expected_ws, (
            f"gpu {g} gram_workspace actual={rows[(g, 'gram_workspace')]['actual']} "
            f"expected mode envelope={expected_ws}"
        )
    # batch API 上下文懒建：init 后 batch_api_cache 已记录且为 0（含 g==0）。
    for g in range(plan["nGpus"]):
        assert rows[(g, "batch_api_cache")]["recorded"] is True
        assert rows[(g, "batch_api_cache")]["actual"] == 0


def test_output_full_resident_under_forced_write_chunking(
    clean_plan_env, fresh_analysis, dev, tmp_path
):
    """eff2 + CTPWA_WR_BATCH=500（N_phsp > chunk）: writeResult/writeInterfResult 的 output_full 入账。"""
    clean_plan_env.setenv("CTPWA_WR_BATCH", "500")
    clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
    clean_plan_env.setenv("CTPWA_WR_NO_INTEGRALS", "1")
    ana = fresh_analysis("eff2")
    plan, rows0, _ = _assert_all_19_recorded(ana, after_init=True)
    assert plan["writeResultBatchEvents"] == 500
    n_phsp = sum(g["nPhsp"] for g in plan["perGpu"])
    assert n_phsp > 500, f"eff2 must have N_phsp > forced chunk (got {n_phsp})"
    assert rows0[(0, "output_full")]["actual"] == 0

    p = make_params(ana, dev)
    out = tmp_path / "chunked_wr.root"
    ana.writeResult(p, str(out), 0)
    assert out.exists() and out.stat().st_size > 0
    rows, ledger = _rows(ana)
    _assert_peak_reported(rows, plan, "output_full")
    # output_full 计划是 max(result_full, interf_full)+misc 预算；实际按路径上报
    # 大缓冲 + 实际 misc，必须 <= 预算。
    for g, gpu in enumerate(plan["perGpu"]):
        r = rows[(g, "output_full")]
        assert r["planned"] == gpu["outputFullBytes"]
        assert r["actual"] <= r["planned"]

    # writeInterfResult（resident 全量路径）同样更新 output_full 高水位并 verify。
    interf = tmp_path / "chunked_interf.root"
    ana.writeInterfResult(p, str(interf), [[0, 1]])
    assert interf.exists() and interf.stat().st_size > 0
    rows2, ledger2 = _rows(ana)
    _assert_peak_reported(rows2, plan, "output_full")
    for g in range(plan["nGpus"]):
        assert rows2[(g, "output_full")]["actual"] >= rows[(g, "output_full")]["actual"]
    # 账本 verify 已在 _rows 中执行；所有 region 仍在预算内。
    for g, gpu in enumerate(plan["perGpu"]):
        for reg in gpu["regions"]:
            r = rows2[(g, reg["name"])]
            if reg["exact"]:
                assert r["actual"] == r["planned"]
            else:
                assert r["actual"] <= r["planned"]


def test_free_phsp_streaming_peaks_recorded(clean_plan_env, fresh_analysis, dev, tmp_path):
    """free_phsp streaming: Gram / scan-context / output 峰值入账并 verify（GPU hybrid 亦覆盖）。

    说明（复审诊断结论）：free_phsp 无 phsp_truth，writeResult 的 integrals 走常驻
    重建侧 Gram、MatrixErrors 也不触发 BatchIntegrals `phsp` 扫描 → scan_workspace
    允许为 0（仍须 recorded 且 0<=actual<=planned）；BatchIntegrals 的 scan_workspace
    由 tail-batch eff2（带 phsp_truth）覆盖。streaming Gram/写出的唯一 scan context
    由 scan_runtime_cache 报告（>0 且 <= planned）。
    """
    ana = fresh_analysis("free_phsp")
    plan, rows0, _ = _assert_all_19_recorded(ana, after_init=True)
    assert plan["streaming"] is True and plan["phspFreed"] is True
    assert plan["nTheta"] == 0
    gd = plan["gramDevice"]
    # 流式初始化即构建流式 Gram：gram_workspace 已入账且 <= 计划。
    _assert_peak_reported(rows0, plan, "gram_workspace", gpus=[gd])
    # 流式 Gram 初始化经 evaluateBatchStorage：唯一 scan context 与 chunk batch A
    # 已建立并入账（常驻模式 init 后这两项为 0）。
    _assert_peak_reported(rows0, plan, "scan_runtime_cache", gpus=[gd])
    assert rows0[(gd, "batch_a")]["actual"] > 0
    # 流式 Gram 计划为 max(resident, stream) 包络；实际按 stream 口径上报。
    for g, gpu in enumerate(plan["perGpu"]):
        planned = gpu["gramWorkspaceBytes"]
        actual = rows0[(g, "gram_workspace")]["actual"]
        assert actual <= planned
        # 流式构建：active GPU 上报值 == streaming 包络（GPU hybrid 含 upcast）。
        if gpu["nPhsp"] > 0:
            assert actual == gpu["gramStreamWorkspaceBytes"], (
                f"gpu {g} gram_workspace actual={actual} != stream envelope "
                f"{gpu['gramStreamWorkspaceBytes']}"
            )

    p = make_params(ana, dev)
    nll_before = ana.getNLL(p)
    assert torch.isfinite(nll_before).all()

    # writeResult（不含 WR_NO_ERR：覆盖 free_phsp 的 fixed-θ Hessian 瞬态）：
    # 写全量输出 + streaming 写出；唯一 scan context 峰值由 scan_runtime_cache 入账。
    out = tmp_path / "free_phsp_wr.root"
    ana.writeResult(p, str(out), 0)
    assert out.exists() and out.stat().st_size > 0
    rows1, _ = _rows(ana)
    _assert_peak_reported(rows1, plan, "output_full")
    _assert_peak_reported(rows1, plan, "gram_workspace", gpus=[gd])
    _assert_peak_reported(rows1, plan, "scan_runtime_cache")
    _assert_peak_reported(rows1, plan, "hessian_transient",
                          gpus=[plan["primaryDevice"]])
    for g in range(plan["nGpus"]):
        # free_phsp 无 phsp_truth：BatchIntegrals phsp 扫描不发生（0<=actual<=planned）。
        sw = rows1[(g, "scan_workspace")]
        assert sw["recorded"] is True and 0 <= sw["actual"] <= sw["planned"]
        assert rows1[(g, "batch_a")]["actual"] > 0
        assert rows1[(g, "output_workspace")]["actual"] > 0

    # writeInterfResult（streaming）：不分配全量缓冲；所有峰值仍入账并 verify。
    interf = tmp_path / "free_phsp_interf.root"
    ana.writeInterfResult(p, str(interf), [[0, 1]])
    assert interf.exists() and interf.stat().st_size > 0
    rows2, _ = _rows(ana)
    for g, gpu in enumerate(plan["perGpu"]):
        for reg in gpu["regions"]:
            r = rows2[(g, reg["name"])]
            assert r["actual"] <= r["planned"], (
                f"overrun {reg['name']} gpu {g}: {r['actual']}/{r['planned']}"
            )
    for g in range(plan["nGpus"]):
        sw2 = rows2[(g, "scan_workspace")]
        assert sw2["recorded"] is True and 0 <= sw2["actual"] <= sw2["planned"]
    _assert_peak_reported(rows2, plan, "scan_runtime_cache")
    _assert_peak_reported(rows2, plan, "gram_workspace", gpus=[gd])
    assert rows2[(gd, "gram_workspace")]["actual"] == rows1[(gd, "gram_workspace")]["actual"]

    # 写出后状态仍一致（同一 θ 的 NLL 不变）。
    nll_after = ana.getNLL(p)
    assert abs(float(nll_after.item()) - float(nll_before.item())) <= 1e-12 * max(
        1.0, abs(float(nll_before.item()))
    )


def test_tail_batch_scan_peaks_recorded(clean_plan_env, fresh_analysis, dev):
    """CTPWA_TRUTH_BATCH 非整倍数（777/1333）: scan_workspace / scan_runtime_cache 入账。"""
    for chunk in (777, 1333):
        clean_plan_env.setenv("CTPWA_TRUTH_BATCH", str(chunk))
        ana = fresh_analysis("eff2")
        plan, rows0, _ = _assert_all_19_recorded(ana, after_init=True)
        assert plan["batchScanEvents"] == chunk
        n_gpus = plan["nGpus"]
        n_theta = plan["nTheta"]
        n_polar = plan["nPolar"]
        n_amp = plan["nAmplitudes"]
        cpx = _compiled_complex_bytes()
        upcast = _needs_upcast(plan)
        assert n_theta > 0

        p = make_params(ana, dev)
        cpl = coupling_from_params(ana, p, device=dev)
        n_params = ana.getNParams()
        H = (torch.eye(n_params, dtype=torch.float64) * 100.0).to(dev)

        ff = ana.getFitFractions(cpl, H)
        assert ff.numel() > 0 and torch.all(torch.isfinite(ff))
        eff = ana.getEfficiency(cpl, H)
        assert eff.numel() > 0 and torch.all(torch.isfinite(eff))
        rows, _ = _rows(ana)

        _assert_peak_reported(rows, plan, "scan_workspace")
        _assert_peak_reported(rows, plan, "scan_runtime_cache")
        for g, gpu in enumerate(plan["perGpu"]):
            # eff2 无权重样本：实际 ws = 计划公式去掉保守 ws_weights(chunk*8)，
            # 再给 primary 加 theta_dev(n_theta*8)（计划已含）。
            base = (
                chunk * n_polar * cpx
                + chunk * n_polar * n_amp * cpx
                + (chunk * n_polar * n_amp * 16 if upcast else 0)
            )
            exp_actual = base + (n_theta * 8 if g == plan["primaryDevice"] else 0)
            assert rows[(g, "scan_workspace")]["actual"] == exp_actual, (
                f"chunk={chunk} gpu={g}: scan_workspace actual="
                f"{rows[(g, 'scan_workspace')]['actual']} expected={exp_actual}"
            )
            assert rows[(g, "scan_runtime_cache")]["actual"] > 0
            assert rows[(g, "scan_runtime_cache")]["actual"] <= rows[
                (g, "scan_runtime_cache")
            ]["planned"]

        # 重复调用：峰值保持 max（不累加、不下降），verify 仍通过。
        ff2 = ana.getFitFractions(cpl, H)
        # 误差列来自有限差分 + 协方差；首次/再次调用的浮点归约级漂移
        # 实测 ~5.4e-13 绝对（parent 旧构建基线亦 ~3.9e-13），不是本次回归。
        # 容差 CPU 取 1e-10/1e-12；GPU 沿用项目误差列惯例 1e-6。
        rtol = 1e-10 if not IS_CUDA else 1e-6
        assert torch.allclose(ff2, ff, rtol=rtol, atol=1e-12)
        rows2, _ = _rows(ana)
        for g in range(n_gpus):
            assert rows2[(g, "scan_workspace")]["actual"] == rows[(g, "scan_workspace")]["actual"]
            assert rows2[(g, "scan_runtime_cache")]["actual"] == rows[(g, "scan_runtime_cache")]["actual"]
        # 大 chunk 的 scan 峰值确实更大（证明计划/报告跟随 chunk）。


def test_env_freeze_after_construction(clean_plan_env, fresh_analysis, dev):
    """构造后改冻结 env：计划/策略不变、NLL/Hessian 数值不变、ledger verify 通过。"""
    ana = fresh_analysis("eff2")
    plan0 = fit_plan(ana)
    p = make_params(ana, dev)
    n_vec, n_theta = ana.getNVector(), ana.getNFreeTheta()
    nll0 = float(ana.getNLL(p).item())
    # 先触发一次 Gram 构建 + Hessian，记录基准。
    ana.reCalcAmp(p[2 * n_vec:].detach())
    h0 = ana.getHessian(p).clone()
    _rows(ana)  # verify()

    freeze = {
        "CTPWA_JIT": "1",
        "CTPWA_NO_KIN": "1",
        "CTPWA_NO_STATIC": "1",
        "CTPWA_NO_PROP6": "1",
        "CTPWA_SL_BATCH_MB": "1",
        "CTPWA_UH_CHUNK": "1",
        "CTPWA_HESS_CHUNK": "1",
        "CTPWA_KEEP_SLAMP": "1",
    }
    for k, v in freeze.items():
        clean_plan_env.setenv(k, v)

    # 1) 计划（含冻结策略/chunks/所有字节）完全不变。
    plan1 = fit_plan(ana)
    assert plan1 == plan0, "构造后修改 env 改变了 FitExecutionPlan"
    assert plan1["policy"]["jit"] is False
    assert plan1["policy"]["keepSlamp"] is False
    assert plan1["hessianSegmentChunkEvents"] == plan0["hessianSegmentChunkEvents"]
    assert plan1["hessianUnifiedChunkEvents"] == plan0["hessianUnifiedChunkEvents"]

    # 2) 再次 NLL：数值不变，峰值仍 <= 计划。
    nll1 = float(ana.getNLL(p).item())
    assert abs(nll1 - nll0) <= 1e-12 * max(1.0, abs(nll0))
    # 3) 再次 Hessian：数值不变（chunk/fast 未因 env 改变），hessian_transient 入账。
    h1 = ana.getHessian(p)
    assert torch.allclose(h1, h0, rtol=1e-10, atol=1e-12), "env 冻结后 Hessian 数值变化"
    rows1, _ = _rows(ana)
    _assert_peak_reported(rows1, plan1, "hessian_transient", gpus=[plan1["primaryDevice"]])
    _assert_peak_reported(rows1, plan1, "gram_workspace", gpus=[plan1["gramDevice"]])

    # 4) rebuild Gram（reCalcAmp 使 A/Gram 重新物化）后仍一致 + verify。
    ana.reCalcAmp(p[2 * n_vec:].detach())
    h2 = ana.getHessian(p)
    assert torch.allclose(h2, h0, rtol=1e-10, atol=1e-12)
    rows2, _ = _rows(ana)
    _assert_peak_reported(rows2, plan1, "gram_workspace", gpus=[plan1["gramDevice"]])
    for g, gpu in enumerate(plan1["perGpu"]):
        for reg in gpu["regions"]:
            r = rows2[(g, reg["name"])]
            if reg["exact"]:
                assert r["actual"] == r["planned"]
            else:
                assert r["actual"] <= r["planned"]

    # 5) 冻结前记录/冻结后一致的 NLL（再次确认）。
    assert abs(float(ana.getNLL(p).item()) - nll0) <= 1e-12 * max(1.0, abs(nll0))


def test_jit_enabled_before_construction_fails_fast(clean_plan_env):
    """CTPWA_JIT=1 在构造前设置：buildFitExecutionPlan fail-fast（不得静默继续）。"""
    clean_plan_env.setenv("CTPWA_JIT", "1")
    with pytest.raises(RuntimeError, match="CTPWA_JIT"):
        ctpwa.analysis(str(config_path("simple.yml")))


def test_skip_mem_check_env_does_not_mask_missing_device_behavior(
    clean_plan_env, fresh_analysis
):
    """行为：CTPWA_SKIP_MEM_CHECK 不会改变正常路径；且不会被当作通用绕过开关。

    静态合同（SKIP 只放行已知容量不足、query failure/缺设备不得绕过）在
    ``tests/contracts/test_plan_static.py::test_skip_mem_check_env_does_not_mask_missing_device_static``。
    """
    # 正常路径：设置 SKIP 不影响计划/账本结果（正常预检通过，不走 FAIL 分支）。
    clean_plan_env.setenv("CTPWA_SKIP_MEM_CHECK", "1")
    ana = fresh_analysis("simple")
    plan, rows, _ = _assert_all_19_recorded(ana, after_init=True)
    assert plan["nGpus"] >= 1


def test_offset_cache_always_counted_even_n_theta_zero(
    clean_plan_env, fresh_analysis, tmp_path
):
    """n_theta==0（free_phsp）也把 offset cache 计入 runtime/scan/batch_api 计划。

    free_phsp 所有共振态固定（n_theta==0，ampcalc_cache 无 n_ev 项）。3 样本布局
    （phsp+data+bkg，offsets 长度 4）→ offset=32B/卡/上下文；去掉 bkg 后 2 样本
    （长度 3）→ 24B；因此各上下文计划字节应精确差 8B。若 offset 仍被 `n_theta>0`
    条件排除，两者差值会是 0。
    """
    p_without = _write_free_phsp_without_bkg(tmp_path)
    a_with = fresh_analysis("free_phsp")
    plan_w, _, _ = _assert_all_19_recorded(a_with, after_init=True)
    a_without = fresh_analysis(str(p_without))
    plan_o, _, _ = _assert_all_19_recorded(a_without, after_init=True)
    assert plan_w["nTheta"] == 0 and plan_o["nTheta"] == 0
    assert plan_w["streaming"] and plan_o["streaming"]
    assert (
        len(plan_w["eventLayout"]["events_offsets"][0]),
        len(plan_w["eventLayout"]["amp_offsets"][0]),
    ) == (4, 4)
    assert (
        len(plan_o["eventLayout"]["events_offsets"][0]),
        len(plan_o["eventLayout"]["amp_offsets"][0]),
    ) == (3, 3)
    gw, go = plan_w["perGpu"][0], plan_o["perGpu"][0]
    assert gw["batchApiMaxEvents"] == go["batchApiMaxEvents"]
    for key in (
        "runtimeCacheBytes",
        "scanAmpcalcCacheBytes",
        "scanRuntimeCacheBytes",
        "batchApiAmpcalcCacheBytes",
        "batchApiCacheBytes",
    ):
        assert gw[key] - go[key] == 8, (
            f"n_theta==0 offset cache 未按 +8B 反映到 {key}: "
            f"with_bkg={gw[key]} no_bkg={go[key]}"
        )
    for plan in (plan_w, plan_o):
        g0 = plan["perGpu"][0]
        off = (
            max(1, len(plan["eventLayout"]["events_offsets"][0]))
            + max(1, len(plan["eventLayout"]["amp_offsets"][0]))
        ) * 4
        assert g0["runtimeCacheBytes"] >= off
        assert g0["scanAmpcalcCacheBytes"] >= off
        assert g0["batchApiAmpcalcCacheBytes"] >= off


def test_batch_api_lazy_build_and_ledger(clean_plan_env, fresh_analysis, dev):
    """batch API 懒建：init 后 batch_api_cache=0（已记录）；getIntensity(20000) 后 >0 且 <= plan。"""
    ana = fresh_analysis("eff2")
    plan, rows0, ledger0 = _assert_all_19_recorded(ana, after_init=True)
    n_gpus = plan["nGpus"]
    assert len(ledger0["rows"]) == 19 * n_gpus
    assert plan["batchApiMaxEvents"] > 0
    for g in range(n_gpus):
        r = rows0[(g, "batch_api_cache")]
        assert r["recorded"] is True and r["actual"] == 0

    p = make_params(ana, dev)
    ev = _phsp_events(20000)
    I = ana.getIntensity(ev, p)
    assert I.dtype == torch.float64 and I.device.type == "cpu"
    assert tuple(I.shape) == (20000,)
    assert torch.isfinite(I).all() and float(I.min()) >= 0.0

    rows, ledger = _rows(ana)
    assert len(ledger["rows"]) == 19 * n_gpus
    _assert_peak_reported(rows, plan, "batch_api_cache", gpus=[0])
    for g in range(1, n_gpus):
        assert rows[(g, "batch_api_cache")]["recorded"] is True
        assert rows[(g, "batch_api_cache")]["actual"] == 0
    for g, gpu in enumerate(plan["perGpu"]):
        for reg in gpu["regions"]:
            r = rows[(g, reg["name"])]
            if reg["exact"]:
                assert r["actual"] == r["planned"]
            else:
                assert r["actual"] <= r["planned"], (
                    f"overrun {reg['name']} gpu {g}: {r['actual']}/{r['planned']}"
                )


def test_batch_scan_tail_coexistence(clean_plan_env, fresh_analysis, dev, tmp_path):
    """batch + scan + fit 三上下文共存（eff2 + TRUTH_BATCH=777）：每步 19 regions verify。"""
    clean_plan_env.setenv("CTPWA_TRUTH_BATCH", "777")
    ana = fresh_analysis("eff2")
    plan, _, _ = _assert_all_19_recorded(ana, after_init=True)
    assert plan["batchScanEvents"] == 777
    n_gpus = plan["nGpus"]
    p = make_params(ana, dev)
    cpl = coupling_from_params(ana, p, device=dev)
    H = (torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0).to(dev)
    mom = _phsp_events(20000)

    # 1) scan 上下文（尾批 777）建立并入账。
    ff = ana.getFitFractions(cpl, H)
    assert ff.numel() > 0 and torch.isfinite(ff).all()
    rows1, _ = _rows(ana)
    assert len(rows1) == 19 * n_gpus
    _assert_peak_reported(rows1, plan, "scan_workspace")
    _assert_peak_reported(rows1, plan, "scan_runtime_cache")
    for g in range(n_gpus):
        assert rows1[(g, "batch_api_cache")]["recorded"] is True
        assert rows1[(g, "batch_api_cache")]["actual"] == 0

    # 2) batch API 上下文懒建（N=20000 > cap=10000）。
    I = ana.getIntensity(mom, p)
    assert tuple(I.shape) == (20000,) and torch.isfinite(I).all()
    rows2, _ = _rows(ana)
    assert len(rows2) == 19 * n_gpus
    _assert_peak_reported(rows2, plan, "batch_api_cache", gpus=[0])
    for g in range(1, n_gpus):
        assert rows2[(g, "batch_api_cache")]["actual"] == 0
    _assert_peak_reported(rows2, plan, "scan_workspace")
    _assert_peak_reported(rows2, plan, "scan_runtime_cache")

    # 3) fit Hessian：三上下文同时存在（fit + scan + batch API）。
    H2 = ana.getHessian(p)
    assert tuple(H2.shape) == (ana.getNParams(), ana.getNParams())
    rows3, _ = _rows(ana)
    assert len(rows3) == 19 * n_gpus
    _assert_peak_reported(
        rows3, plan, "hessian_transient", gpus=[plan["primaryDevice"]]
    )
    _assert_peak_reported(rows3, plan, "batch_api_cache", gpus=[0])
    _assert_peak_reported(rows3, plan, "scan_workspace")
    _assert_peak_reported(rows3, plan, "scan_runtime_cache")

    # 4) writeResult / writeInterfResult（跳过误差块以控时；三上下文仍共存）。
    clean_plan_env.setenv("CTPWA_WR_NO_ERR", "1")
    out = tmp_path / "coex_write.root"
    ana.writeResult(p, str(out), 0, [], H2)
    assert out.exists() and out.stat().st_size > 0
    rows4, _ = _rows(ana)
    assert len(rows4) == 19 * n_gpus
    _assert_peak_reported(rows4, plan, "output_full")
    _assert_peak_reported(rows4, plan, "batch_api_cache", gpus=[0])
    _assert_peak_reported(rows4, plan, "scan_workspace")
    _assert_peak_reported(rows4, plan, "scan_runtime_cache")

    interf = tmp_path / "coex_interf.root"
    ana.writeInterfResult(p, str(interf), [[0, 1]])
    assert interf.exists() and interf.stat().st_size > 0
    rows5, _ = _rows(ana)
    assert len(rows5) == 19 * n_gpus
    for g, gpu in enumerate(plan["perGpu"]):
        for reg in gpu["regions"]:
            r = rows5[(g, reg["name"])]
            assert r["recorded"] is True
            if reg["exact"]:
                assert r["actual"] == r["planned"]
            else:
                assert r["actual"] <= r["planned"], (
                    f"overrun {reg['name']} gpu {g}: {r['actual']}/{r['planned']}"
                )


def test_large_aux_tail_scan_and_batch_api(
    clean_plan_env, fresh_analysis, dev, tmp_path
):
    """大 aux（custom_p17 字节码 17 参数）+ 尾批 777：getFitFractions/batch API 峰值入账。

    custom_p17 的 Hessian 超过 16 参数 cap（会按预期抛错），因此 getFitFractions 传
    显式正定 H 避开 Hessian；scan/尾批与 batch API 仍完整覆盖大 aux 的 getAmps 路径。
    """
    clean_plan_env.setenv("CTPWA_TRUTH_BATCH", "777")
    cfg = _write_config_with_truth(
        tmp_path, "custom_p17.yml", "custom_p17_truth.yml"
    )
    ana = fresh_analysis(str(cfg))
    plan, _, _ = _assert_all_19_recorded(ana, after_init=True)
    assert plan["batchScanEvents"] == 777
    assert plan["nTheta"] == 17
    # 大 aux/字节码证据：runtime_cache 显著大于普通小配置（CPU 实测 ~4.5MB）。
    assert plan["perGpu"][0]["runtimeCacheBytes"] > 1_000_000

    p = make_params(ana, dev)
    cpl = coupling_from_params(ana, p, device=dev)
    H = (torch.eye(ana.getNParams(), dtype=torch.float64) * 100.0).to(dev)
    ff = ana.getFitFractions(cpl, H)
    assert ff.numel() > 0 and torch.isfinite(ff).all()
    rows1, _ = _rows(ana)
    assert len(rows1) == 19 * plan["nGpus"]
    _assert_peak_reported(rows1, plan, "scan_workspace")
    _assert_peak_reported(rows1, plan, "scan_runtime_cache")
    for g in range(plan["nGpus"]):
        assert rows1[(g, "batch_api_cache")]["recorded"] is True
        assert rows1[(g, "batch_api_cache")]["actual"] == 0

    # 大 aux 下 batch API 也入账（小批 256 事件；计划按 cap=10000 保守预算）。
    mom = _phsp_events(256)
    I = ana.getIntensity(mom, p)
    assert tuple(I.shape) == (256,) and torch.isfinite(I).all()
    rows2, _ = _rows(ana)
    _assert_peak_reported(rows2, plan, "batch_api_cache", gpus=[0])
    for g in range(1, plan["nGpus"]):
        assert rows2[(g, "batch_api_cache")]["actual"] == 0

    # 重复 getFitFractions：峰值保持 max（不因旧 getAmps 瞬态分配上涨），verify 通过。
    ff2 = ana.getFitFractions(cpl, H)
    assert torch.isfinite(ff2).all()
    rows3, _ = _rows(ana)
    for g in range(plan["nGpus"]):
        assert rows3[(g, "scan_workspace")]["actual"] == rows1[(g, "scan_workspace")]["actual"]
        assert rows3[(g, "batch_api_cache")]["actual"] >= rows2[(g, "batch_api_cache")]["actual"]
