"""多卡（hardware/multigpu）：事件切分、两种"空分片"合同与每卡布局。

抓什么 bug（guide §7.4.1/§7.4.4）：
  * **resident 空分片**：``N < nGpus`` 时 ``splitEventsAcrossGpus`` 会让某张卡
    ``n_resident == 0``；runtime 明确**不支持**空 GPU 分片，必须在部分初始化/分配
    之前显式失败（``0 resident events`` / ``empty GPU shards unsupported``），
    且失败后不泄漏显存、不污染 current device、不破坏后续构造。
  * **tail batch**：``batchScanEvents < nGpus`` 或最后一批 ``n_batch``/尾块少于卡数时
    ``active_gpus = min(n_gpus, n_batch) < cap`` 是**支持**的；本文件用
    ``phsp_truth = 2*nGpus+1`` + ``CTPWA_TRUTH_BATCH=2`` 覆盖"整批 active_gpus=cap"
    与"1 事件尾批 active_gpus=1"两种路径，并与单卡子进程参考值比对
    ``getFitFractions`` / ``getEfficiency`` / NLL / 梯度。
  * **事件切分/偏移/驻留张量**：对 ``N ∈ {nGpus, nGpus+1, 2*nGpus-1, 2*nGpus,
    2*nGpus+1}`` 构造 data=N / phsp=2N+1 / bkg=N 的非对称样本；校验每卡
    ``events`` / ``events_offsets`` / ``amp_offsets``、``getPhspTensor(g)`` 逐卡拼接
    与单卡参考前缀一致、GPU0 ``getDataTensor()`` 是单卡 data 振幅前缀、
    NLL/梯度 1-vs-N 一致（NLL rtol 1e-8，grad rtol 2e-7，沿用
    ``multigpu_parity.py`` 的 hybrid 阈值；单卡参考在独立子进程
    ``CUDA_VISIBLE_DEVICES=0`` 现算）。

API 事实（写测试时核对源码 ``include/app/Analysis.h`` / ``src/app/EventData.cu``）：
  * ``getPhspTensor(g)`` 支持按 GPU 读取；``getDataTensor()`` **只暴露 GPU0**（无
    gpu 参数），所以 data 侧以 "GPU0 前缀 + 整模型 NLL/grad 1-vs-N" 覆盖，
    没有伪造不存在的 ``getDataTensor(g)``。
  * ``getFreeBlockInfo()``/``describeFreeBlocks(0)`` 是 GPU0 视角；本文件布局断言
    直接用 ``_fit_plan()["eventLayout"]``（internal）。

所需环境：>=2 张真实 CUDA GPU（``hardware`` + ``multigpu`` 自动 skip）；使用
``_fit_plan()`` 诊断 → 标 ``internal``。
"""

from __future__ import annotations

import gc
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close, assert_finite
from support.configs import absolutize_data_paths, read_config, replace_exact, write_config
from support.ledger import fit_plan
from support.multigpu import single_gpu_reference
from support.params import coupling_from_params, make_params
from support.paths import DATA_DIR

pytestmark = [pytest.mark.hardware, pytest.mark.multigpu, pytest.mark.internal]

_DEV = "cuda:0"
_EMPTY_SHARD_RE = re.compile(r"0 resident events|empty GPU shards", re.I)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _write_events_dat(path: Path, n_events: int, source: str = "test_phsp.dat",
                      n_final: int = 3, offset_events: int = 0) -> Path:
    """从指定数据文件取 [offset, offset+n_events) 个事件写出合法 dat 文件。

    各样本来自不同文件/区间（data=test_data、bkg=test_sideband、phsp/test_phsp），
    避免 ``bkg == data`` 导致 NLL 恒 0、梯度恒 0（1-vs-N 会退化成"0==0"假通过）。
    """
    lines = (DATA_DIR / source).read_text(encoding="utf-8").splitlines()
    start = int(offset_events) * n_final
    end = start + int(n_events) * n_final
    assert end <= len(lines), (
        f"{source} 只有 {len(lines) // n_final} 个事件，无法取 offset={offset_events} "
        f"n={n_events}"
    )
    path.write_text("\n".join(lines[start:end]) + "\n", encoding="utf-8")
    return path


def _derive_config(tmp_path: Path, name: str, counts: dict[str, int], *,
                   base: str = "simple", with_truth: bool = False) -> Path:
    """基于 base 派生临时配置：替换 data/phsp/bkg（可选 phsp_truth）为绝对路径。

    各样本取 test_phsp.dat 的不同事件区间（避免 bkg==data 导致 NLL 恒 0）。
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    # (源文件, 事件起始 offset)：data/bkg 用独立样本文件；phsp_truth 独立区间。
    sample_sources = {
        "phsp": ("test_phsp.dat", 0),
        "data": ("test_data.dat", 0),
        "bkg": ("test_sideband.dat", 0),
        "phsp_truth": ("test_phsp.dat", 5000),
    }
    files = {
        key: _write_events_dat(
            tmp_path / f"{name}_{key}.dat",
            int(n),
            source=sample_sources.get(key, ("test_phsp.dat", 0))[0],
            offset_events=sample_sources.get(key, ("test_phsp.dat", 0))[1],
        )
        for key, n in counts.items()
    }
    text = read_config(base)
    for key, path in files.items():
        pat = re.compile(rf'^(\s*{key}\s*:\s*)\[dat,\s*"[^"]+"\]$', re.M)
        m = pat.search(text)
        if m is None and key == "phsp_truth" and with_truth:
            phsp_line = re.search(r'^(\s*phsp\s*:\s*\[dat,\s*"[^"]+"\])$', text, re.M)
            assert phsp_line is not None, f"{base}: 缺少 Data.phsp 行，无法插入 phsp_truth"
            old = phsp_line.group(1)
            new = old + f'\n  phsp_truth: [dat, "{path}"]'
            text = replace_exact(text, old, new, label="Data.phsp+phsp_truth")
            continue
        assert m is not None, f"{base}: 配置缺少 Data.{key} 行"
        text = replace_exact(
            text, m.group(0), f'{m.group(1)}[dat, "{path}"]', label=f"Data.{key}"
        )
    text = absolutize_data_paths(text)
    return write_config(tmp_path / f"{name}.yml", text)


def _params(ana, seed: int = 42):
    return make_params(ana, torch.device(_DEV), seed=seed)


def _nll_and_grad(ana, p):
    q = p.detach().clone().requires_grad_(True)
    loss = ana.getNLL(q)
    grad, = torch.autograd.grad(loss, q)
    return float(loss.detach().cpu()), grad.detach().cpu().double().numpy().tolist()


def _split_counts(sample_events: dict[str, int], n_gpus: int) -> list[list[int]]:
    """镜像 ExecutionPlan.cu::splitEventsAcrossGpus：每个样本独立均分，余数给低编号卡。"""
    order = ("phsp", "data", "bkg")
    rows = [[0, 0, 0] for _ in range(n_gpus)]
    for idx, key in enumerate(order):
        val = int(sample_events.get(key, 0))
        base, rem = divmod(val, n_gpus)
        for g in range(n_gpus):
            rows[g][idx] = base + (1 if g < rem else 0)
    return rows


def _expected_offsets(counts_row: list[int], n_polar: int, n_amp: int):
    ev_offsets = [0, counts_row[0], counts_row[0] + counts_row[1],
                  counts_row[0] + counts_row[1] + counts_row[2]]
    amp_offsets = [x * n_polar * n_amp for x in ev_offsets]
    return ev_offsets, amp_offsets


def _complex_tensor_summary(t: torch.Tensor) -> dict:
    c = t.detach().cpu().to(torch.complex128)
    return {
        "shape": list(c.shape),
        "re": c.real.reshape(-1).numpy().tolist(),
        "im": c.imag.reshape(-1).numpy().tolist(),
    }


_REF_CODE = """
n = ana.getNVector()
A = ana.getPhspTensor()
D = ana.getDataTensor()
out["phsp_shape"] = list(A.shape)
out["data_shape"] = list(D.shape)
Are = A.detach().cpu().to(torch.complex128)
Dre = D.detach().cpu().to(torch.complex128)
out["phsp_re"] = Are.real.reshape(-1).tolist()
out["phsp_im"] = Are.imag.reshape(-1).tolist()
out["data_re"] = Dre.real.reshape(-1).tolist()
out["data_im"] = Dre.imag.reshape(-1).tolist()
out["nll"] = float(ana.getNLL(p))
q = p.detach().clone().requires_grad_(True)
loss = ana.getNLL(q)
g, = torch.autograd.grad(loss, q)
out["grad"] = g.detach().cpu().double().tolist()
"""


def _compare_tensor_full(compare_ref, name, ref: dict, ana, n_polar: int, n_amp: int,
                         n_gpus: int, expected_rows: list[list[int]], ctx: dict):
    """比较：getPhspTensor(g) 逐卡拼接 == 单卡参考；各卡为参考切片；
    GPU0 getDataTensor() == 单卡 data 振幅前缀。

    注意 API 契约：``getPhspTensor(g)`` / ``getDataTensor()`` 返回**扁平** 1-D
    张量（长度 = nEv_g * nPolar * nAmp；实测见 ``ampSegmentToTensor``），且
    ``getPhspTensor(g)`` 位于 GPU g 上；``getDataTensor()`` 只有 GPU0 版本。
    """
    ref_phsp = np.asarray(ref["phsp_re"]) + 1j * np.asarray(ref["phsp_im"])
    ref_data = np.asarray(ref["data_re"]) + 1j * np.asarray(ref["data_im"])
    n_amp_flat = n_polar * n_amp
    ref_phsp_numel = int(np.asarray(ref["phsp_shape"]).prod())
    ref_data_numel = int(np.asarray(ref["data_shape"]).prod())
    assert ref_phsp_numel == ref_phsp.size, (
        f"单卡参考 phsp shape={ref['phsp_shape']} 与元素数 {ref_phsp.size} 不一致 | {ctx}"
    )
    assert ref_data_numel == ref_data.size, (
        f"单卡参考 data shape={ref['data_shape']} 与元素数 {ref_data.size} 不一致 | {ctx}"
    )

    parts = []
    for g in range(n_gpus):
        Ag = ana.getPhspTensor(g).detach().cpu().to(torch.complex128).reshape(-1)
        expected_numel = int(expected_rows[g][0]) * n_amp_flat
        assert Ag.numel() == expected_numel, (
            f"getPhspTensor({g}) 元素数={Ag.numel()} != nPhsp_g*nPolar*nAmp="
            f"{expected_rows[g][0]}*{n_amp_flat}={expected_numel} | {ctx}"
        )
        parts.append(Ag)
    A_concat = torch.cat(parts, dim=0)
    got = _complex_tensor_summary(A_concat)
    compare_ref(
        name,
        {
            "phsp_shape": [ref_phsp_numel],
            "phsp_re": ref["phsp_re"],
            "phsp_im": ref["phsp_im"],
        },
        {"phsp_shape": got["shape"], "phsp_re": got["re"], "phsp_im": got["im"]},
        rtol=1e-6,
        atol=1e-8,
        context=ctx,
    )

    # 每卡张量 = 单卡参考按 GPU 事件偏移的切片（前缀/顺序一致）。
    off_events = 0
    for g, Ag in enumerate(parts):
        n_ev_g = int(expected_rows[g][0])
        lo = off_events * n_amp_flat
        hi = lo + n_ev_g * n_amp_flat
        expected_slice = ref_phsp[lo:hi]
        assert expected_slice.size == Ag.numel(), (
            f"GPU{g} phsp 切片长度不匹配: slice={expected_slice.size} got={Ag.numel()} | {ctx}"
        )
        a = Ag.reshape(-1).numpy()
        assert_close(
            a.real,
            expected_slice.real,
            rtol=1e-6,
            atol=1e-8,
            name=f"getPhspTensor({g}) 实部切片",
            context={**ctx, "gpu": g, "event_offset": off_events},
        )
        assert_close(
            a.imag,
            expected_slice.imag,
            rtol=1e-6,
            atol=1e-8,
            name=f"getPhspTensor({g}) 虚部切片",
            context={**ctx, "gpu": g, "event_offset": off_events},
        )
        off_events += n_ev_g

    # data 振幅：API 只暴露 GPU0（无 getDataTensor(g)）；GPU0 应为单卡 data 前缀。
    expected_data_gpu0 = int(expected_rows[0][1])
    D0 = ana.getDataTensor().detach().cpu().to(torch.complex128).reshape(-1)
    expected_data_numel = expected_data_gpu0 * n_amp_flat
    assert D0.numel() == expected_data_numel, (
        f"getDataTensor() 元素数={D0.numel()} != nData_gpu0*nPolar*nAmp="
        f"{expected_data_gpu0}*{n_amp_flat}={expected_data_numel} | {ctx}"
    )
    assert_close(
        D0.real.numpy(),
        ref_data[:expected_data_numel].real,
        rtol=1e-6,
        atol=1e-8,
        name="getDataTensor() GPU0 前缀（实部）",
        context=ctx,
    )
    assert_close(
        D0.imag.numpy(),
        ref_data[:expected_data_numel].imag,
        rtol=1e-6,
        atol=1e-8,
        name="getDataTensor() GPU0 前缀（虚部）",
        context=ctx,
    )
    return expected_data_gpu0


# ---------------------------------------------------------------------------
# 合同 ①：resident 空分片（某卡 0 事件）→ 显式拒绝 + 无泄漏
# ---------------------------------------------------------------------------
def test_resident_empty_gpu_shard_rejected_explicitly(tmp_path, mgpu_env, record_mgpu):
    """resident ``N < nGpus``：必须显式报错（不支持空卡继续算）、失败前无分配/无泄漏。"""
    n_gpus = int(mgpu_env["nGpus"])
    ctx = {"nGpus": n_gpus, "devices": mgpu_env["device_names"], "backend": mgpu_env["backend"]}
    # 每个样本都只有 N<nGpus 个事件 → 低编号卡拿 1 个、高编号卡拿 0 个；
    # 若所有样本在某卡都是 0，则 resident 总事件为 0 → 应被 plan 拒绝。
    n_values = sorted({1, max(1, n_gpus - 1)})
    # 预初始化所有卡的 CUDA context，避免把首次 context 初始化误算成泄漏。
    for i in range(n_gpus):
        torch.cuda.set_device(i)
        _ = torch.empty(1, device=f"cuda:{i}").zero_()
        torch.cuda.synchronize(i)
        del _
    torch.cuda.set_device(0)

    for n in n_values:
        cfg = _derive_config(
            tmp_path, f"empty_shard_n{n}", {"phsp": n, "data": n, "bkg": n}
        )
        torch.cuda.synchronize()
        before = {
            i: {
                "free": int(torch.cuda.mem_get_info(i)[0]),
                "torch_alloc": int(torch.cuda.memory_allocated(i)),
            }
            for i in range(n_gpus)
        }
        with pytest.raises(RuntimeError, match=_EMPTY_SHARD_RE) as excinfo:
            ctpwa.analysis(str(cfg))
        msg = str(excinfo.value)
        gc.collect()
        for i in range(n_gpus):
            torch.cuda.synchronize(i)
        after = {
            i: {
                "free": int(torch.cuda.mem_get_info(i)[0]),
                "torch_alloc": int(torch.cuda.memory_allocated(i)),
            }
            for i in range(n_gpus)
        }
        # 失败发生在部分初始化/分配之前：raw free 显存与 Torch allocator 都不应下降。
        for i in range(n_gpus):
            leaked = max(0, before[i]["free"] - after[i]["free"])
            assert leaked <= 8 * 1024**2, (
                f"空分片拒绝后 GPU{i} raw free 显存下降 {leaked / 1024**2:.1f} MiB "
                f"(before={before[i]['free']} after={after[i]['free']})；"
                f"失败应在部分初始化前发生 | config={cfg} n_events={n} "
                f"nGpus={n_gpus} err={msg!r}"
            )
            assert after[i]["torch_alloc"] == before[i]["torch_alloc"], (
                f"空分片拒绝后 GPU{i} Torch allocator 残留: "
                f"before={before[i]['torch_alloc']} after={after[i]['torch_alloc']} | "
                f"config={cfg} n_events={n}"
            )
        assert torch.cuda.current_device() == 0, (
            f"空分片拒绝后 current device 被污染: {torch.cuda.current_device()} | "
            f"config={cfg} err={msg!r}"
        )
        print(
            f"[multigpu] empty-shard rejected as expected: n_events={n} nGpus={n_gpus} "
            f"err={msg[:160]!r}"
        )

    # 拒绝路径不能污染进程：N=nGpus 的合法边界配置应能构造、求值、释放。
    valid_cfg = _derive_config(
        tmp_path, "valid_min", {"phsp": n_gpus, "data": n_gpus, "bkg": n_gpus}
    )
    ana = ctpwa.analysis(str(valid_cfg))
    try:
        assert int(ana.getNDevices()) == n_gpus
        payload = record_mgpu(ana, "empty-shard-recovery", config=str(valid_cfg))
        resident = payload["plan"].get("perGpu_events")
        assert resident == [
            {"device": g, "nPhsp": 1, "nData": 1, "nBkg": 1, "nResident": 3}
            for g in range(n_gpus)
        ], f"N=nGpus 时每卡应各 1 个样本事件: {resident}"
        p = _params(ana)
        nll, grad = _nll_and_grad(ana, p)
        assert math.isfinite(nll), f"恢复构造后 NLL 非有限: {nll}"
        assert_finite(grad, name="recovery grad", context={"config": str(valid_cfg)})
    finally:
        ana.release()


# ---------------------------------------------------------------------------
# 合同 ②：事件切分/偏移/驻留张量/前缀/1-vs-N NLL+grad（N 围绕 nGpus 边界）
# ---------------------------------------------------------------------------
def test_event_split_counts_offsets_and_phsp_concat(tmp_path, mgpu_env, compare_ref,
                                                    record_mgpu):
    """非对称样本 N 扫描：每卡 counts/offsets、逐卡 phsp 拼接、data 前缀、1-vs-N NLL/grad。"""
    n_gpus = int(mgpu_env["nGpus"])
    # data=N / phsp=2N+1 / bkg=N：N 覆盖 gpus、gpus+1、2*gpus±1；phsp 为奇数/非整倍。
    n_values = sorted({n_gpus, n_gpus + 1, 2 * n_gpus - 1, 2 * n_gpus, 2 * n_gpus + 1})
    for idx, n in enumerate(n_values):
        counts = {"phsp": 2 * n + 1, "data": n, "bkg": n}
        cfg = _derive_config(tmp_path, f"split_{idx}_n{n}", counts)
        expected_rows = _split_counts(counts, n_gpus)
        ctx = {
            "nGpus": n_gpus,
            "devices": mgpu_env["device_names"],
            "config": str(cfg),
            "sample_events": counts,
            "expected_per_gpu": expected_rows,
        }
        ana = ctpwa.analysis(str(cfg))
        try:
            payload = record_mgpu(ana, f"event-split N={n}", config=str(cfg))
            plan = fit_plan(ana)
            assert int(ana.getNDevices()) == n_gpus, (
                f"getNDevices()={ana.getNDevices()} != {n_gpus} | {ctx}"
            )
            assert int(plan["nGpus"]) == n_gpus, f"plan nGpus 不一致 | {ctx}"
            assert plan["eventLayout"]["events"] == expected_rows, (
                f"每卡 events 与 splitEventsAcrossGpus 派生不一致: "
                f"actual={plan['eventLayout']['events']} expected={expected_rows} | {ctx}"
            )
            n_polar = int(ana.getNPolarizations())
            n_amp = int(len(ana.getAmplitudeNames()))
            for g, row in enumerate(expected_rows):
                off, amp_off = _expected_offsets(row, n_polar, n_amp)
                got_off = plan["eventLayout"]["events_offsets"][g]
                got_amp_off = plan["eventLayout"]["amp_offsets"][g]
                assert got_off == off, (
                    f"GPU{g} events_offsets={got_off} != {off} | {ctx}"
                )
                assert got_amp_off == amp_off, (
                    f"GPU{g} amp_offsets={got_amp_off} != {amp_off} | {ctx}"
                )
                gpu_plan = plan["perGpu"][g]
                assert [int(gpu_plan["nPhsp"]), int(gpu_plan["nData"]),
                        int(gpu_plan["nBkg"])] == row, (
                    f"perGpu[{g}] nPhsp/nData/nBkg 与 eventLayout 不一致 | {ctx}"
                )
                assert int(gpu_plan["nResident"]) == sum(row), (
                    f"perGpu[{g}].nResident={gpu_plan['nResident']} != {sum(row)} | {ctx}"
                )
                assert int(gpu_plan["nResident"]) > 0, (
                    f"GPU{g} 无 resident 事件（应被拒绝而非继续） | {ctx}"
                )

            # 单卡参考（独立子进程，CUDA_VISIBLE_DEVICES=0）
            ref = single_gpu_reference(str(cfg), code=_REF_CODE)
            # 逐卡 phsp 拼接 / 切片 / data GPU0 前缀
            n_data_gpu0 = _compare_tensor_full(
                compare_ref,
                f"event-split N={n}",
                ref,
                ana,
                n_polar,
                n_amp,
                n_gpus,
                expected_rows,
                ctx,
            )
            assert n_data_gpu0 == expected_rows[0][1], (
                f"getDataTensor() GPU0 事件数={n_data_gpu0} != expected "
                f"{expected_rows[0][1]} | {ctx}"
            )
            # 1-vs-N：NLL（hybrid rtol 1e-8）+ 全梯度（rtol 2e-7），沿用 multigpu_parity 阈值
            p = _params(ana, seed=42)
            nll, grad = _nll_and_grad(ana, p)
            assert math.isfinite(nll), f"NLL 非有限: {nll} | {ctx}"
            compare_ref(
                f"event-split N={n}",
                {"nll": ref["nll"], "grad": ref["grad"]},
                {"nll": nll, "grad": grad},
                rtol=2e-7,
                atol=1e-10,
                context=ctx,
            )
            compare_ref(
                f"event-split N={n} nll",
                {"nll": ref["nll"]},
                {"nll": nll},
                rtol=1e-8,
                atol=1e-10,
                context=ctx,
            )
            print(
                f"[multigpu] event-split N={n}: perGpu={expected_rows} "
                f"phsp_concat_numel={ana.getPhspTensor(0).numel()} ok"
            )
        finally:
            ana.release()
            gc.collect()


# ---------------------------------------------------------------------------
# 合同 ②：tail batch active_gpus < cap（n_batch < nGpus）
# ---------------------------------------------------------------------------
def test_tail_batch_active_gpus_less_than_cap(tmp_path, mgpu_env, compare_ref,
                                              record_mgpu, monkeypatch):
    """``phsp_truth=2*nGpus+1`` + ``CTPWA_TRUTH_BATCH=2``：整批 active=cap，尾批 1<cap。

    尾批只给 active_gpus 张卡事件（``BatchIntegrals``），必须与单卡参考的
    FF / efficiency / NLL / 梯度一致，且不越界/不丢尾。
    """
    n_gpus = int(mgpu_env["nGpus"])
    truth_n = 2 * n_gpus + 1
    assert truth_n % 2 == 1 and truth_n // 2 >= n_gpus, (
        f"测试前提：truth_n={truth_n} 应使批大小 2 出现 1 事件尾批且整批覆盖所有卡"
    )
    counts = {"phsp": 65, "data": 17, "bkg": 9, "phsp_truth": truth_n}
    cfg = _derive_config(
        tmp_path, "tail_batch", counts, base="eff2", with_truth=True
    )
    monkeypatch.setenv("CTPWA_TRUTH_BATCH", "2")
    ctx = {
        "nGpus": n_gpus,
        "devices": mgpu_env["device_names"],
        "config": str(cfg),
        "truth_events": truth_n,
        "truth_batch": 2,
        "tail_batch": truth_n % 2,
    }
    code = """
n = ana.getNVector()
dt = torch.float32 if int(ctpwa.build_info()["complex_bytes"]) == 8 else torch.float64
cpl = torch.complex(p[:n].to(dt), p[n:2 * n].to(dt)).contiguous().to("cuda:0")
H = torch.eye(p.numel(), dtype=torch.float64, device="cuda:0") * 100.0
ff = ana.getFitFractions(cpl, H).detach().cpu().double()
eff = ana.getEfficiency(cpl, H).detach().cpu().double()
out["ff_center"] = ff[:, 0].tolist()
out["ff_err"] = ff[:, 1].tolist()
out["eff_center"] = eff[:, 0].tolist()
out["eff_err"] = eff[:, 1].tolist()
out["nll"] = float(ana.getNLL(p))
q = p.detach().clone().requires_grad_(True)
loss = ana.getNLL(q)
g, = torch.autograd.grad(loss, q)
out["grad"] = g.detach().cpu().double().tolist()
"""
    ana = ctpwa.analysis(str(cfg))
    try:
        payload = record_mgpu(ana, "tail-batch truth=2*nGpus+1 batch=2", config=str(cfg))
        plan = fit_plan(ana)
        assert int(plan["batchScanEvents"]) == 2, (
            f"CTPWA_TRUTH_BATCH=2 未进入计划: batchScanEvents={plan['batchScanEvents']} | {ctx}"
        )
        expected_rows = _split_counts(
            {"phsp": counts["phsp"], "data": counts["data"], "bkg": counts["bkg"]},
            n_gpus,
        )
        assert plan["eventLayout"]["events"] == expected_rows, (
            f"resident 事件分卡不符: actual={plan['eventLayout']['events']} "
            f"expected={expected_rows} | {ctx}"
        )
        for g, row in enumerate(expected_rows):
            assert sum(row) > 0, f"GPU{g} resident 为空（应被拒绝） | {ctx}"

        p = _params(ana, seed=42)
        nll_before = float(ana.getNLL(p))
        cpl = coupling_from_params(ana, p, _DEV)
        H = torch.eye(int(p.numel()), dtype=torch.float64, device=_DEV) * 100.0
        ff = ana.getFitFractions(cpl, H).detach().cpu().double()
        eff = ana.getEfficiency(cpl, H).detach().cpu().double()

        n_amp = int(len(ana.getAmplitudeNames()))
        assert tuple(ff.shape) == (n_amp, 2), (
            f"getFitFractions shape={tuple(ff.shape)} != ({n_amp},2) | {ctx}"
        )
        assert tuple(eff.shape) == (n_amp, 2), (
            f"getEfficiency shape={tuple(eff.shape)} != ({n_amp},2) | {ctx}"
        )
        assert_finite(ff, name="tail-batch ff", context=ctx)
        assert_finite(eff, name="tail-batch eff", context=ctx)
        assert_close(
            ff[:, 0].sum().item(),
            1.0,
            rtol=1e-8,
            atol=1e-10,
            name="tail-batch FF 闭合 Σcenter=1",
            context=ctx,
        )
        nll_after = float(ana.getNLL(p))
        assert math.isfinite(nll_before), f"初始 NLL 非有限: {nll_before} | {ctx}"
        assert math.isfinite(nll_after), f"batch scan 后 NLL 非有限: {nll_after} | {ctx}"
        assert_close(
            nll_after,
            nll_before,
            rtol=1e-8,
            atol=1e-10,
            name="tail-batch scan 不应改变 NLL",
            context=ctx,
        )

        # 1-vs-N：单卡参考（同一 truth 样本、同一 TRUTH_BATCH=2）
        ref = single_gpu_reference(str(cfg), code=code)
        compare_ref(
            "tail-batch ff/eff",
            {
                "ff_center": ref["ff_center"],
                "ff_err": ref["ff_err"],
                "eff_center": ref["eff_center"],
                "eff_err": ref["eff_err"],
            },
            {
                "ff_center": ff[:, 0].numpy().tolist(),
                "ff_err": ff[:, 1].numpy().tolist(),
                "eff_center": eff[:, 0].numpy().tolist(),
                "eff_err": eff[:, 1].numpy().tolist(),
            },
            rtol=2e-6,
            atol=2e-8,
            context=ctx,
        )
        _, grad = _nll_and_grad(ana, p)
        compare_ref(
            "tail-batch nll",
            {"nll": ref["nll"]},
            {"nll": nll_after},
            rtol=1e-8,
            atol=1e-10,
            context=ctx,
        )
        compare_ref(
            "tail-batch grad",
            {"grad": ref["grad"]},
            {"grad": grad},
            rtol=2e-7,
            atol=1e-10,
            context=ctx,
        )
        print(
            f"[multigpu] tail-batch ok: truth={truth_n} batch=2 "
            f"(tail={truth_n % 2} < nGpus={n_gpus}), eff={eff[:,0].tolist()}"
        )
    finally:
        ana.release()
