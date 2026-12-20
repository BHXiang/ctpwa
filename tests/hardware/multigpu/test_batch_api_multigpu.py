"""多卡（hardware/multigpu）：batch API 分块回归（迁移自 ``test_p2c_hardening``）。

原用例：``tests/test_p2c_hardening.py::test_batch_api_chunking_equivalence_and_generate_mc``。
历史失败点（``e67e767``）：单卡全过、2 卡失败——``eff2`` 每卡 5000 事件，
``batchApiMaxEvents`` 是 ``max_g(batch_a_events_gpu)``（2 卡 = 5000，不是单卡 10000），
测试里写死的 cap 假设错了。本回归钉住：
  * ``cap == max_g(batch_a_events_gpu)``（ExecutionPlan 同口径），2 卡时 cap<20000；
  * ``getIntensity(N=20000)`` 跨块结果 == 逐段 ``getIntensity(chunk)`` 拼接；
  * 非整倍尾块（cap + cap//2）一致；
  * ``generateMC`` 仍正常（内部经 getIntensity 懒建/分块）；
  * ``batch_api_cache`` 记账只在 device 0 非零、actual>0 且 <= 计划。

所需环境：>=2 张真实 CUDA GPU（自动 skip）；使用 ``_fit_plan``/``_memory_ledger``
→ 标 ``internal``。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_finite
from support.ledger import fit_plan, ledger_rows, region
from support.params import make_params
from support.paths import CONFIGS_DIR, DATA_DIR

pytestmark = [pytest.mark.hardware, pytest.mark.multigpu, pytest.mark.internal]


def _phsp_events(n: int) -> torch.Tensor:
    arr = np.loadtxt(DATA_DIR / "test_phsp.dat")
    ev = torch.from_numpy(np.asarray(arr, dtype=np.float64)).reshape(-1, 3, 4)
    if n > ev.shape[0]:
        reps = (n + ev.shape[0] - 1) // ev.shape[0]
        ev = ev.repeat(reps, 1, 1)
    return ev[:n].contiguous()


def _params(ana, seed: int = 42):
    return make_params(ana, torch.device("cuda:0"), seed=seed)


def test_batch_api_chunking_equivalence_and_generate_mc(record_mgpu):
    """fit runtime batch API 按 cap=max_g(batch_a_events_gpu) 分块：N=20000 与逐段调用一致。

    cap 依赖卡数：单卡 eff2 为 10000；多卡事件按卡切分后 cap 会变小（2 卡 = 5000）。
    断言 cap 与计划同口径，且 N=20000 确实跨块；generateMC 仍正常。
    """
    cfg = CONFIGS_DIR / "eff2.yml"
    ana = ctpwa.analysis(str(cfg))
    try:
        payload = record_mgpu(ana, "batch-api", config=str(cfg))
        plan = fit_plan(ana)
        n_gpus = int(plan["nGpus"])
        assert n_gpus >= 2, f"多卡用例应在 >=2 卡上运行: nGpus={n_gpus}"
        assert int(ana.getNDevices()) == n_gpus

        # cap = max_g(batch_a_events_gpu)（ExecutionPlan 同口径）：
        #   max(ceil(batchScanEvents/n_gpus), 每卡 streaming chunk, 1)
        nb = int(plan["batchScanEvents"])
        scan_per_gpu = max(1, (nb + n_gpus - 1) // n_gpus) if nb > 0 else 0
        stream_events = [
            min(int(plan["phspStreamBatchEvents"]), int(row[0]))
            if (int(row[0]) > 0 and int(plan["phspStreamBatchEvents"]) > 0)
            else 0
            for row in plan["eventLayout"]["events"]
        ]
        expected_cap = max([scan_per_gpu, 1, *stream_events])
        cap = int(plan["batchApiMaxEvents"])
        ctx = {
            "nGpus": n_gpus,
            "config": str(cfg),
            "cap": cap,
            "expected_cap": expected_cap,
            "batchScanEvents": nb,
            "phspStreamBatchEvents": int(plan["phspStreamBatchEvents"]),
            "per_gpu_events": plan["eventLayout"]["events"],
        }
        assert cap == expected_cap, (
            f"eff2 batch API cap 应 = max_g(batch_a_events_gpu)={expected_cap}"
            f"（got {cap}, nGpus={n_gpus}） | {ctx}"
        )
        assert 0 < cap < 20000, f"20000 事件应跨块（cap={cap}） | {ctx}"
        assert payload["plan"]["batchApiMaxEvents"] == cap

        p = _params(ana)
        ev = _phsp_events(20000)
        rtol = 1e-5
        atol = 1e-7

        def _split(x):
            return torch.cat(
                [ana.getIntensity(x[i : i + cap], p) for i in range(0, len(x), cap)]
            )

        full = ana.getIntensity(ev, p)
        split = _split(ev)
        assert tuple(full.shape) == tuple(split.shape) == (20000,), (
            f"getIntensity shape mismatch: full={tuple(full.shape)} split={tuple(split.shape)} | {ctx}"
        )
        assert_finite(full, name="getIntensity(20000) full", context=ctx)
        assert_finite(split, name="getIntensity(20000) split", context=ctx)
        assert torch.allclose(full, split, rtol=rtol, atol=atol), (
            "getIntensity(N>cap) 分块结果与逐段调用不一致："
            f"max_abs={(full - split).abs().max().item()} cap={cap} nGpus={n_gpus} | {ctx}"
        )

        # 非整倍尾块：cap + cap//2（单卡 15000；2 卡 7500；3 卡 5001）。
        n_tail = min(len(ev), cap + max(1, cap // 2))
        ev_tail = ev[:n_tail]
        full_tail = ana.getIntensity(ev_tail, p)
        split_tail = _split(ev_tail)
        assert tuple(full_tail.shape) == tuple(split_tail.shape) == (n_tail,), (
            f"尾块 shape mismatch: full={tuple(full_tail.shape)} "
            f"split={tuple(split_tail.shape)} n_tail={n_tail} | {ctx}"
        )
        assert torch.allclose(full_tail, split_tail, rtol=rtol, atol=atol), (
            "getIntensity 尾块（非整倍 cap）分块结果与逐段调用不一致："
            f"n_tail={n_tail}, cap={cap}, max_abs={(full_tail - split_tail).abs().max().item()}"
            f" | {ctx}"
        )

        # generateMC 仍正常（小 n/batch；内部经 getIntensity 懒建/分块）。
        res = ana.generateMC(20, p, seed=123, mode="unweighted", batch=2000)
        events = res["events"]
        assert tuple(events.shape) == (20, 3, 4), (
            f"generateMC events shape={tuple(events.shape)} != (20,3,4) | {ctx}"
        )
        assert events.dtype == torch.float64, f"generateMC dtype={events.dtype} | {ctx}"
        assert_finite(events, name="generateMC events", context=ctx)
        assert int(res.get("stats", {}).get("n_events", 20)) == 20, (
            f"generateMC stats 异常: {res.get('stats')} | {ctx}"
        )

        # 账本：batch_api_cache 只在 device 0 非零，actual>0 且 <= 计划。
        rows, ledger = ledger_rows(ana)
        assert int(ledger["verified"]) is True
        assert len(ledger["rows"]) == 19 * n_gpus, (
            f"memory ledger rows={len(ledger['rows'])} != 19*nGpus={19 * n_gpus} | {ctx}"
        )
        planned = int(region(plan, 0, "batch_api_cache")["bytes"])
        r0 = rows[(0, "batch_api_cache")]
        assert r0["recorded"] is True, f"batch_api_cache 未记录 | {ctx}"
        assert int(r0["actual"]) > 0, (
            f"batch_api_cache actual=0（getIntensity 懒建/分块未入账？） | {ctx}"
        )
        assert int(r0["actual"]) <= planned, (
            f"batch_api_cache 超计划: actual={r0['actual']} planned={planned} | {ctx}"
        )
        for g in range(1, n_gpus):
            rg = rows[(g, "batch_api_cache")]
            assert rg["recorded"] is True and int(rg["actual"]) == 0, (
                f"batch_api_cache 应只在 device 0 非零: gpu={g} actual={rg['actual']} | {ctx}"
            )
        print(
            f"[multigpu] batch-api ok: nGpus={n_gpus} cap={cap} "
            f"batch_api_cache={r0['actual']}/{planned} n_tail={n_tail}"
        )
    finally:
        ana.release()
