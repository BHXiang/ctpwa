"""L2 功能：总强度 direct 路径的独立对照、自动选择与回退（PR1）。

抓什么 bug：
  * ``computeTotalIntensity`` 的 direct kernel 与旧 cuBLAS 路径数值不一致
    （尤其多极化下“先相干求和再取模”的经典错误）；
  * 自动分发阈值失效：小 ngls 没走 direct，或大 ngls 没回退 cuBLAS；
  * 内部 A/B 开关（``CTPWA_TOTAL_INTENSITY_PATH``）被静默忽略或异常后状态损坏。

独立参考：强制 ``CTPWA_TOTAL_INTENSITY_PATH=legacy`` 走旧 cuBLAS + 旧
``computeModTotalWeight``，与强制 ``direct`` 的新 kernel 对比；默认（未设置）
输出必须与分发目标逐位相同，以证明阈值分支真的生效。

所需环境：后端通用（``dev``）；无需数据文件，使用 ``tests/data`` 的公开 phsp 样例；
覆盖 double/hybrid（当前 double `.so`）与原生 float（容差放宽）。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import ctpwa
from support.paths import DATA_DIR, config_path
from support.runtime import (
    _assert_close_with,
    _build_evaluator_only,
    _decay_info,
    _make_params,
    _requested_spec,
)

pytestmark = pytest.mark.internal

_ENV = "CTPWA_TOTAL_INTENSITY_PATH"

# 每个 config 的末态顺序与 phsp 样例文件（与 config.yml Data.order 一致）。
_CASES = {
    "simple": ("simple.yml", 3, "test_phsp.dat"),
    "eff2": ("eff2.yml", 3, "test_phsp.dat"),
    "with_trans": ("with_trans.yml", 3, "test_phsp.dat"),
    "custom": ("custom.yml", 3, "test_phsp.dat"),
    "interp": ("interp.yml", 3, "test_phsp.dat"),
    "hess_mult": ("hess_mult.yml", 4, "test_4body_phsp.dat"),
    # npolar=243、nAmplitudes=144：每线程工作量 34992 > 8192 → 默认回退 cuBLAS
    "pol243": ("pol243.yml", 6, "pol243_phsp.dat"),
}

# 小工作量用例（每线程 npolar*ngls <= 8192 且总量 <= 3.2e7）默认应走 direct；
# pol243 走 cuBLAS。
_SMALL_CASES = ["simple", "eff2", "with_trans", "custom", "interp", "hess_mult"]

# 与生产实现相同的实测自动阈值（故意在测试中独立写出，避免测试自比较）。
_MAX_WORK_PER_THREAD = 8192
_MAX_TOTAL_WORK = 32_000_000


def _precision_modes():
    build = ctpwa.build_info()["precision"]
    if build == "double":
        return ["auto", "double"]
    return ["auto", "float"]


def _momenta(case: str, n: int = 64) -> torch.Tensor:
    _cfg, nfinal, fname = _CASES[case]
    raw = np.loadtxt(DATA_DIR / fname, dtype=np.float64)
    ev = torch.from_numpy(raw.copy()).reshape(-1, nfinal, 4)[:n]
    assert ev.shape == (n, nfinal, 4)
    return ev


def _evaluator(case: str, precision: str):
    cfg = config_path(_CASES[case][0])
    return _build_evaluator_only(cfg, _requested_spec(precision=precision))


def _params(case: str) -> torch.Tensor:
    info = _decay_info(_CASES[case][0])
    return _make_params(info.parameterPlan(0), seed=17, theta_shift=0.2)


def _intensity(ev, mom, params, path, monkeypatch) -> torch.Tensor:
    if path == "auto":
        monkeypatch.delenv(_ENV, raising=False)
    else:
        monkeypatch.setenv(_ENV, path)
    return ev.intensity(mom, params)


def _rel_tol(case: str, precision: str) -> tuple[float, float]:
    if ctpwa.build_info()["precision"] == "double":
        # double/hybrid: 算法差（cuBLAS 分块 vs 逐项）只在 1e-15 量级
        return 1e-10, 1e-12
    # 原生 float .so: 独立容差，不承诺逐位一致
    return 1e-4, 1e-5


def _assert_close(got, ref, case, precision, ctx):
    rtol, atol = _rel_tol(case, precision)
    scale = max(1.0, float(ref.abs().max())) if ref.numel() else 1.0
    _assert_close_with(
        got, ref, rtol, atol * scale, f"{ctx}[{case}/{precision}]", precision=precision
    )


@pytest.mark.parametrize("precision", _precision_modes())
@pytest.mark.parametrize("case", list(_CASES))
def test_direct_matches_cublas_legacy(case, precision, monkeypatch):
    """强制 direct 与强制 legacy（旧 cuBLAS）在任意 θ、多极化下数值一致。"""
    ev = _evaluator(case, precision)
    mom = _momenta(case)
    params = _params(case)

    legacy = _intensity(ev, mom, params, "legacy", monkeypatch)
    direct = _intensity(ev, mom, params, "direct", monkeypatch)
    auto = _intensity(ev, mom, params, "auto", monkeypatch)

    assert torch.isfinite(direct).all() and torch.isfinite(legacy).all()
    assert (direct >= -1e-12).all() and (legacy >= -1e-12).all()
    _assert_close(direct, legacy, case, precision, "direct vs legacy")
    _assert_close(auto, legacy, case, precision, "auto vs legacy")


@pytest.mark.parametrize("case", _SMALL_CASES + ["pol243"])
def test_auto_dispatch_selection(case, monkeypatch):
    """默认分发：小 ngls 与 direct 逐位相同；大 ngls 与 cuBLAS 逐位相同。"""
    ev = _evaluator(case, "auto")
    mom = _momenta(case)
    params = _params(case)
    summary = ev.programSummary
    n_amps = summary["nAmplitudes"]
    n_polar = summary["nPolarizations"]
    work_per_thread = n_polar * n_amps
    total_work = mom.size(0) * work_per_thread

    legacy = _intensity(ev, mom, params, "legacy", monkeypatch)
    direct = _intensity(ev, mom, params, "direct", monkeypatch)
    auto = _intensity(ev, mom, params, "auto", monkeypatch)

    expect_direct = (
        work_per_thread <= _MAX_WORK_PER_THREAD and total_work <= _MAX_TOTAL_WORK
    )
    if expect_direct:
        assert torch.equal(auto, direct), (
            f"{case}: npolar*ngls={work_per_thread}, total={total_work} 在 direct 阈值内，"
            "默认应走 direct（输出应与 direct 逐位相同）"
        )
    else:
        assert torch.equal(auto, legacy), (
            f"{case}: npolar*ngls={work_per_thread}, total={total_work} 超 direct 阈值，"
            "默认应回退 cuBLAS（输出应与 legacy 逐位相同）"
        )


def test_invalid_path_override_is_explicit_error_and_recovers(monkeypatch):
    """非法开关值显式报错，不静默退回；异常后下一次合法调用仍正常。"""
    ev = _evaluator("simple", "auto")
    mom = _momenta("simple")
    params = _params("simple")

    monkeypatch.setenv(_ENV, "bogus")
    with pytest.raises(RuntimeError, match="CTPWA_TOTAL_INTENSITY_PATH"):
        ev.intensity(mom, params)

    monkeypatch.setenv(_ENV, "direct")
    out = ev.intensity(mom, params)
    assert out.shape == (mom.size(0),)
    assert torch.isfinite(out).all()
    assert torch.equal(out, _intensity(ev, mom, params, "direct", monkeypatch))


def test_toymc_weighted_uses_same_intensity_under_both_paths(monkeypatch):
    """公共 ToyMC 编排在 direct/legacy 下生成相同候选与数值一致的权重。"""
    cfg = str(config_path("simple.yml"))
    info = ctpwa.decayinfo(cfg)
    params = _make_params(info.parameterPlan(0), seed=5, theta_shift=0.1)
    tmc = ctpwa.toymc(cfg)

    monkeypatch.setenv(_ENV, "legacy")
    a = tmc.generate(200, params, seed=9, mode="weighted", batch=100)
    monkeypatch.setenv(_ENV, "direct")
    b = tmc.generate(200, params, seed=9, mode="weighted", batch=100)

    assert torch.equal(a["events"], b["events"]), (
        f"同一 seed 的相空间源候选应逐位相同（source={tmc.sourceName}）"
    )
    _assert_close(b["weights"], a["weights"], "simple", "auto", "ToyMC weights")
