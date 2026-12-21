"""多卡（hardware/multigpu）：派生量接口 1-vs-N（fit fraction / efficiency / writeResult）。

与 ``scripts/cluster/multigpu_results.py`` 分工：脚本做全场景（weighted/free_phsp/
small_truth/auto_hessian）的批量 parity；本文件只保留 2 例接口/ROOT/边界回归：
  1. ``getFitFractions`` / ``getEfficiency``（含误差列）1 卡 vs N 卡；
  2. ``writeResult`` 的 rec/gen 矩阵、integrals（N/W/npartials）、误差矩阵与
     saved_weight 汇总 1 卡 vs N 卡。

样本取小规模派生 eff2（``phsp=1025/data=129/bkg=33/phsp_truth=513``）以控制多卡
门禁耗时；物理/权重全场景仍由 ``multigpu_results.py`` 覆盖。参考值在独立子进程
``CUDA_VISIBLE_DEVICES=0`` 现算（``support.multigpu.single_gpu_reference``），
容差沿用 hybrid 口径（矩阵/NLL 2e-7/2e-9；误差/权重汇总 2e-6/2e-8，仍远小于漏项、
重复计数或错批等真实错误）。

所需环境：>=2 张真实 CUDA GPU（自动 skip）；使用 ``_fit_plan``/layout 诊断 → ``internal``。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.asserts import assert_close, assert_finite
from support.configs import absolutize_data_paths, read_config, replace_exact, write_config
from support.root_io import read_root_matrices, read_saved_weight, root_keys
from support.multigpu import single_gpu_reference
from support.params import coupling_from_params, make_params
from support.paths import DATA_DIR

pytestmark = [pytest.mark.hardware, pytest.mark.multigpu, pytest.mark.internal]

_DEV = "cuda:0"
#: 小规模 eff2 派生样本：phsp/truth 不同数量（efficiency 路径非退化），各样本 >=2 卡。
DERIVED_COUNTS = {"phsp": 1025, "data": 129, "bkg": 33, "phsp_truth": 513}

_REF_CODE = """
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

import tempfile, uproot
with tempfile.TemporaryDirectory() as td:
    root = os.path.join(td, "wr.root")
    ana.writeResult(p, root, 1, [], H)
    with uproot.open(root) as f:
        keys = {k.split(";")[0] for k in f.keys()}
        out["keys"] = sorted(keys)
        for tag, name in (
            ("rec", "interference_rec"),
            ("gen", "interference_gen"),
            ("rec_err", "interference_rec_err"),
            ("gen_err", "interference_gen_err"),
        ):
            o = f[name]
            nr, nc = int(o.member("fNrows")), int(o.member("fNcols"))
            out[tag] = [
                float(x)
                for x in np.asarray(o.member("fElements"), dtype=float).reshape(nr, nc).reshape(-1)
            ]
            out[tag + "_shape"] = [nr, nc]
        meta = f["integrals"].arrays(library="np")
        out["integrals"] = {
            k: float(meta[k][0])
            for k in ("N_rec", "W_rec", "N_gen", "W_gen", "npartials")
        }
        tree = f["saved_weight"]
        branches = list(tree.keys())
        tw = np.asarray(tree["totalweight"].array(), dtype=np.float64)
        out["sw_n"] = int(len(tw))
        out["sw_sum"] = float(tw.sum())
        out["sw_min"] = float(tw.min()) if len(tw) else 0.0
        out["sw_max"] = float(tw.max()) if len(tw) else 0.0
        out["sw_branches"] = sorted(branches)
        out["sw_weight_sums"] = {
            b: float(np.asarray(tree[b].array(), dtype=np.float64).sum())
            for b in branches
            if b.startswith("weight_")
        }
"""


def _derive_derived_config(tmp_path: Path) -> Path:
    """基于 eff2 派生小规模配置（phsp/data/bkg/phsp_truth 用不同样本/区间，全部绝对路径）。"""
    sources = {
        "phsp": ("test_phsp.dat", 0),
        "data": ("test_data.dat", 0),
        "bkg": ("test_sideband.dat", 0),
        "phsp_truth": ("test_phsp.dat", 5000),
    }
    files = {}
    for key, n in DERIVED_COUNTS.items():
        src, offset = sources[key]
        lines = (DATA_DIR / src).read_text(encoding="utf-8").splitlines()
        lo = offset * 3
        hi = lo + n * 3
        assert hi <= len(lines), (
            f"{src} 事件不足: 需要 [{offset}, {offset + n})，仅 {len(lines) // 3} 个事件"
        )
        p = tmp_path / f"derived_{key}.dat"
        p.write_text("\n".join(lines[lo:hi]) + "\n", encoding="utf-8")
        files[key] = p
    text = read_config("eff2")
    for key, path in files.items():
        pat = re.compile(rf'^(\s*{key}\s*:\s*)\[dat,\s*"[^"]+"\]$', re.M)
        m = pat.search(text)
        assert m is not None, f"eff2 配置缺少 Data.{key} 行"
        text = replace_exact(
            text, m.group(0), f'{m.group(1)}[dat, "{path}"]', label=f"Data.{key}"
        )
    text = absolutize_data_paths(text)
    return write_config(tmp_path / "derived_eff2.yml", text)


def _saved_weight_summary(path) -> dict:
    sw = read_saved_weight(path)
    tw = np.asarray(sw["totalweight"], dtype=np.float64)
    return {
        "sw_n": int(tw.size),
        "sw_sum": float(tw.sum()),
        "sw_min": float(tw.min()) if tw.size else 0.0,
        "sw_max": float(tw.max()) if tw.size else 0.0,
        "sw_branches": sorted(sw["branches"]),
        "sw_weight_sums": {
            branch: float(np.asarray(arr, dtype=np.float64).sum())
            for branch, arr in sw["weights"].items()
        },
    }


@pytest.fixture(scope="module")
def derived_env(tmp_path_factory, mgpu_env):
    """构造派生配置 + 多卡 analysis + 单卡参考值（模块内共享；teardown release）。"""
    tmp = tmp_path_factory.mktemp("derived_multigpu")
    cfg = _derive_derived_config(tmp)
    ana = ctpwa.analysis(str(cfg))
    p = make_params(ana, torch.device(_DEV), seed=42)
    H = torch.eye(int(p.numel()), dtype=torch.float64, device=torch.device(_DEV)) * 100.0
    ref = single_gpu_reference(str(cfg), code=_REF_CODE)
    try:
        yield {"cfg": cfg, "ana": ana, "p": p, "H": H, "ref": ref}
    finally:
        ana.release()


def test_fit_fractions_and_efficiency_1vsN(derived_env, compare_ref, record_mgpu):
    """``getFitFractions`` / ``getEfficiency``（center+error）1 卡 vs N 卡一致。"""
    ana = derived_env["ana"]
    p, H, ref = derived_env["p"], derived_env["H"], derived_env["ref"]
    cfg = derived_env["cfg"]
    payload = record_mgpu(ana, "derived-ff-eff", config=str(cfg))
    n_gpus = int(payload["nGpus"])
    assert n_gpus >= 2, f"需要 >=2 卡: nGpus={n_gpus}"
    ctx = {"nGpus": n_gpus, "config": str(cfg), "counts": dict(DERIVED_COUNTS)}

    cpl = coupling_from_params(ana, p, _DEV)
    ff = ana.getFitFractions(cpl, H).detach().cpu().double()
    eff = ana.getEfficiency(cpl, H).detach().cpu().double()
    n_amp = int(len(ana.getAmplitudeNames()))
    assert tuple(ff.shape) == (n_amp, 2), (
        f"getFitFractions shape={tuple(ff.shape)} != ({n_amp},2) | {ctx}"
    )
    assert tuple(eff.shape) == (n_amp, 2), (
        f"getEfficiency shape={tuple(eff.shape)} != ({n_amp},2) | {ctx}"
    )
    assert_finite(ff, name="multi-GPU getFitFractions", context=ctx)
    assert_finite(eff, name="multi-GPU getEfficiency", context=ctx)
    assert_close(
        ff[:, 0].sum().item(),
        1.0,
        rtol=1e-8,
        atol=1e-10,
        name="FF 闭合 Σcenter=1",
        context=ctx,
    )

    compare_ref(
        "derived ff center",
        {"ff_center": ref["ff_center"]},
        {"ff_center": ff[:, 0].numpy().tolist()},
        rtol=2e-7,
        atol=2e-9,
        context=ctx,
    )
    compare_ref(
        "derived ff err",
        {"ff_err": ref["ff_err"]},
        {"ff_err": ff[:, 1].numpy().tolist()},
        rtol=2e-6,
        atol=2e-8,
        context=ctx,
    )
    compare_ref(
        "derived eff center",
        {"eff_center": ref["eff_center"]},
        {"eff_center": eff[:, 0].numpy().tolist()},
        rtol=2e-7,
        atol=2e-9,
        context=ctx,
    )
    compare_ref(
        "derived eff err",
        {"eff_err": ref["eff_err"]},
        {"eff_err": eff[:, 1].numpy().tolist()},
        rtol=2e-6,
        atol=2e-8,
        context=ctx,
    )
    print(
        f"[multigpu] derived FF/eff ok: nGpus={n_gpus} "
        f"ff={ff[:,0].tolist()} eff={eff[:,0].tolist()}"
    )


def test_write_result_rec_gen_1vsN(derived_env, compare_ref, record_mgpu, tmp_path):
    """``writeResult`` rec/gen/误差矩阵、integrals 与 saved_weight 汇总 1 卡 vs N 卡。"""
    ana = derived_env["ana"]
    p, H, ref = derived_env["p"], derived_env["H"], derived_env["ref"]
    cfg = derived_env["cfg"]
    payload = record_mgpu(ana, "derived-writeResult", config=str(cfg))
    n_gpus = int(payload["nGpus"])
    assert n_gpus >= 2, f"需要 >=2 卡: nGpus={n_gpus}"
    ctx = {"nGpus": n_gpus, "config": str(cfg), "counts": dict(DERIVED_COUNTS)}

    out = tmp_path / "derived_multigpu.root"
    ana.writeResult(p, str(out), 1, [], H)
    assert out.exists() and out.stat().st_size > 0, f"writeResult 未写出 {out} | {ctx}"

    keys = root_keys(out)
    required = {
        "integrals",
        "interference_rec",
        "interference_gen",
        "interference_rec_err",
        "interference_gen_err",
        "saved_weight",
    }
    assert required <= keys, (
        f"writeResult ROOT 缺少关键对象: missing={sorted(required - keys)} keys={sorted(keys)} | {ctx}"
    )
    ref_keys = set(ref["keys"])
    assert required <= ref_keys, (
        f"单卡参考 ROOT 缺少对象: missing={sorted(required - ref_keys)} | {ctx}"
    )

    mats = read_root_matrices(out)
    assert "rec" in mats and "gen" in mats, f"ROOT 缺少 interference 矩阵: {sorted(mats)} | {ctx}"
    for tag in ("rec", "gen", "rec_err", "gen_err"):
        M = mats[tag]
        assert M.shape == (2, 2), f"{tag} shape={M.shape} != (2,2) | {ctx}"
        assert np.isfinite(M).all(), f"{tag} 含非有限值 | {ctx}"
    integrals = mats["integrals"]
    assert int(round(integrals["N_rec"])) == DERIVED_COUNTS["phsp"], (
        f"N_rec={integrals['N_rec']} != phsp={DERIVED_COUNTS['phsp']} | {ctx}"
    )
    assert int(round(integrals["N_gen"])) == DERIVED_COUNTS["phsp_truth"], (
        f"N_gen={integrals['N_gen']} != phsp_truth={DERIVED_COUNTS['phsp_truth']} | {ctx}"
    )
    assert int(round(integrals["npartials"])) == 2, (
        f"npartials={integrals['npartials']} != 2 | {ctx}"
    )

    got_matrices = {
        tag: np.asarray(mats[tag], dtype=float).reshape(-1).tolist()
        for tag in ("rec", "gen")
    }
    got_err = {
        tag: np.asarray(mats[tag], dtype=float).reshape(-1).tolist()
        for tag in ("rec_err", "gen_err")
    }
    compare_ref(
        "derived writeResult matrices",
        {"rec": ref["rec"], "gen": ref["gen"]},
        got_matrices,
        rtol=2e-7,
        atol=2e-9,
        context=ctx,
    )
    compare_ref(
        "derived writeResult err matrices",
        {"rec_err": ref["rec_err"], "gen_err": ref["gen_err"]},
        got_err,
        rtol=2e-6,
        atol=2e-8,
        context=ctx,
    )
    compare_ref(
        "derived writeResult integrals",
        {"integrals": ref["integrals"]},
        {"integrals": integrals},
        rtol=2e-7,
        atol=2e-9,
        context=ctx,
    )

    sw = _saved_weight_summary(out)
    assert set(sw["sw_branches"]) == set(ref["sw_branches"]), (
        f"saved_weight 分支集合与单卡不一致: got={sw['sw_branches']} "
        f"ref={ref['sw_branches']} | {ctx}"
    )
    compare_ref(
        "derived writeResult saved_weight",
        {
            "sw_n": ref["sw_n"],
            "sw_sum": ref["sw_sum"],
            "sw_min": ref["sw_min"],
            "sw_max": ref["sw_max"],
            "sw_weight_sums": ref["sw_weight_sums"],
        },
        {
            "sw_n": sw["sw_n"],
            "sw_sum": sw["sw_sum"],
            "sw_min": sw["sw_min"],
            "sw_max": sw["sw_max"],
            "sw_weight_sums": sw["sw_weight_sums"],
        },
        rtol=2e-6,
        atol=2e-8,
        context=ctx,
    )
    print(
        f"[multigpu] derived writeResult ok: nGpus={n_gpus} "
        f"N_rec={integrals['N_rec']} N_gen={integrals['N_gen']} sw_n={sw['sw_n']}"
    )
