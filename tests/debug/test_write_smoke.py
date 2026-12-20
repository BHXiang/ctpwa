"""L1 debug 层：小样本 writeResult 产生可读 ROOT / 关键树 / 不污染仓库。

层：debug（debug_core）。抓的 bug：writeResult 不产出文件或损坏、缺关键对象
（integrals / interference_rec / legends / saved_weight）、写出内容非有限、
写出把临时/结果文件写进仓库（tests/outputs、_gen_*）。
环境：后端通用（``dev`` fixture；config=simple，小样本；输出只进 ``tmp_path``）。
时间目标 ≤5s；完整写出/权重/多卡恢复在 functional / scenarios / hardware。
"""

import numpy as np
import pytest

import ctpwa
from support.asserts import assert_close, assert_finite
from support.params import make_params
from support.paths import TESTS_DIR
from support.root_io import read_root_matrices, read_saved_weight

pytestmark = pytest.mark.debug_core


def _repo_artifact_snapshot() -> dict:
    """仓库内可能被测试误写的产物目录快照（输出/_gen_* 配置）。"""
    paths = []
    outputs = TESTS_DIR / "outputs"
    if outputs.exists():
        paths.extend(p for p in outputs.rglob("*") if p.is_file())
    paths.extend(p for p in TESTS_DIR.glob("_gen_*") if p.is_file())
    paths.extend(p for p in (TESTS_DIR / "configs").glob("_gen_*") if p.is_file())
    return {
        str(p.relative_to(TESTS_DIR)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(paths)
    }


def test_write_result_readable_root_smoke(tmp_path, fresh_analysis, dev):
    """writeResult(is_saved_weight=1) 产出可读 ROOT/关键树，且仓库无新增产物。"""
    # writeResult 可能改变分析内部状态 → 按 guide 用函数级 fresh_analysis（teardown release）。
    ana = fresh_analysis("simple")
    p = make_params(ana, dev)
    out = tmp_path / "write_smoke.root"
    ctx = {
        "backend": ctpwa.backend(),
        "config": "simple",
        "output": str(out),
        "params_shape": tuple(p.shape),
    }
    before = _repo_artifact_snapshot()

    ana.writeResult(p, str(out), 1)  # is_saved_weight=1：额外导出 saved_weight TTree

    after = _repo_artifact_snapshot()
    assert before == after, (
        f"writeResult 污染了仓库产物（新增/改动）: "
        f"added={sorted(set(after) - set(before))}, "
        f"removed={sorted(set(before) - set(after))}, "
        f"changed={sorted(k for k in set(before) & set(after) if before[k] != after[k])}; "
        f"{ctx}"
    )
    assert out.exists() and out.stat().st_size > 0, (
        f"writeResult 未产生有效 ROOT 文件: exists={out.exists()}; {ctx}"
    )

    # 1) 关键对象：归一化积分树 / 干涉矩阵 / 图例 / 逐事件权重树
    mats = read_root_matrices(out)
    keys = set(mats["_keys"])
    required = {"integrals", "interference_rec", "legends", "saved_weight"}
    assert required <= keys, f"ROOT 缺关键对象: missing={sorted(required - keys)}; {ctx}"

    integrals = mats.get("integrals", {})
    for field in ("N_rec", "W_rec", "N_gen", "W_gen", "npartials"):
        assert field in integrals, f"integrals 缺字段 {field}: {integrals}; {ctx}"
    assert integrals["N_rec"] > 0 and integrals["W_rec"] > 0, (
        f"integrals 计数/权重非正: {integrals}; {ctx}"
    )
    assert_finite(
        [integrals[k] for k in ("N_rec", "W_rec", "N_gen", "W_gen", "npartials")],
        name="integrals", context=ctx,
    )

    n = ana.getNVector()
    rec = mats["rec"]
    assert rec.shape == (n, n), f"interference_rec shape={rec.shape}, 期望 ({n},{n}); {ctx}"
    assert_finite(rec, name="interference_rec", context=ctx)
    # rec_raw = rec * W_rec（support.root_io 口径）
    assert_close(
        mats["rec_raw"], rec * integrals["W_rec"], rtol=1e-9, atol=1e-9,
        name="interference_rec_raw == interference_rec * W_rec", context=ctx,
    )

    # 2) saved_weight：逐事件总权重与分波权重长度一致、有限。
    sw = read_saved_weight(out)
    total = sw["totalweight"]
    assert total.size > 0, f"saved_weight.totalweight 为空; {ctx}"
    assert np.isfinite(total).all(), f"saved_weight.totalweight 非有限; {ctx}"
    assert "weight_0" in sw["weights"], (
        f"saved_weight 缺 weight_0 分支: branches={sw['branches']}; {ctx}"
    )
    w0 = sw["weights"]["weight_0"]
    assert w0.shape == total.shape, (
        f"weight_0 长度 {w0.shape} != totalweight {total.shape}; {ctx}"
    )
    assert np.isfinite(w0).all(), f"saved_weight.weight_0 非有限; {ctx}"
