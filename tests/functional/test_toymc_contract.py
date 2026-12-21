"""L2 功能合同：独立 ToyMC 的公共绑定、无 data 构造、参数化、seed 与构造选项。

抓什么 bug：
  * 顶层公共 API 泄漏旧 ToyMC/Source 类，或 ``ctpwa.toymc`` 丢失；
  * 无 data/phsp/bkg 时 ToyMC 构造/生成/写出被 analysis/data reader 拖死；
  * FREEPARAMS/VSPACE 参数化与 RuntimeBuilder/analysis 不一致、参数长度错配/顺序
    错配未显式报错；
  * seed 重置/连续推进语义错误、构造形式/简化 source 字符串/max_trials/max_weight
    选项或 intensity 输入形式不符合合同。

所需环境：后端通用（``dev``）；写 ROOT/读权重需 uproot（缺失自动 skip）；临时输出
写 ``tmp_path``。使用 ``ctpwa._internal`` 的用例标 ``internal``。

来源：``tests/test_phase3_toymc.py`` 的绑定/无 data/参数化/seed/构造选项等 L2 用例。
过程/权重/统计/TGen 用例在 ``tests/scenarios/test_toymc_process.py``；静态边界在
``tests/contracts/test_toymc_static.py``。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from support.configs import read_config, replace_exact, write_config
from support.paths import DATA_DIR, config_path

FINAL_STATE_ORDER = ["Kp", "Km", "eta"]

# 后端相关数值容差：CPU（全 double）应几乎逐位一致；CUDA 默认 hybrid 档允许 ≤1e-6。
_IS_CPU = ctpwa.backend() == "cpu"
_INT_RTOL = 1e-10 if _IS_CPU else 1e-5
_INT_ATOL = 1e-12 if _IS_CPU else 1e-7
_STRICT_RTOL = 1e-12 if _IS_CPU else 1e-6
_STRICT_ATOL = 1e-12 if _IS_CPU else 1e-7


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _runtime_backend() -> str:
    return "cpu" if ctpwa.backend() == "cpu" else "cuda"


def _requested_spec(**overrides):
    kw = dict(backend=_runtime_backend(), device=0, precision="auto",
              batch_size=0, n_gpus=1, mode="toymc")
    kw.update(overrides)
    return ctpwa._internal.RuntimeSpec(**kw)


def _spec_dict(**overrides):
    kw = dict(backend=_runtime_backend(), device=0, precision="auto",
              batch_size=0, n_gpus=1, mode="toymc")
    kw.update(overrides)
    return kw


def _decay_info(name: str) -> ctpwa.decayinfo:
    info = ctpwa.decayinfo(str(config_path(name)))
    assert info.isValid(), f"{name}: DecayInfo 无效: {info.errors()}"
    assert info.errors() == [], f"{name}: errors() 非空: {info.errors()}"
    return info


def _make_params(plan, *, seed: int = 7, theta_shift: float = 0.0,
                 coupling_scale: float = 0.35) -> torch.Tensor:
    """构造合法 CPU 参数向量 [Re(v), Im(v), theta]（与 test_runtime_evaluator 同语义）。"""
    nv, nt = plan.nVector(), plan.nTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    if nv:
        p[0] = 1.0
        if nv > 1:
            g = torch.Generator().manual_seed(seed)
            p[1:nv] = torch.rand(nv - 1, generator=g) * coupling_scale
            p[nv + 1:2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * coupling_scale
    for i, slot in enumerate(plan.theta.slots):
        span = float(slot.upper) - float(slot.lower)
        p[2 * nv + i] = float(slot.initValue) + theta_shift * span
    return p


def _load_momenta(n: int) -> torch.Tensor:
    raw = np.loadtxt(DATA_DIR / "test_phsp.dat", dtype=np.float64)
    ev = torch.from_numpy(raw.copy()).reshape(-1, 3, 4)[:n].clone()
    assert ev.shape == (n, 3, 4)
    return ev


def _toy_params(info: ctpwa.decayinfo, mode: int = 0, *, seed: int = 7,
                theta_shift: float = 0.0) -> torch.Tensor:
    return _make_params(info.parameterPlan(mode), seed=seed, theta_shift=theta_shift)


def _missing_data_config(tmp_path: Path, base: str = "simple.yml") -> Path:
    """复制 config，但 data/phsp/bkg 指向不存在的绝对路径（ToyMC 不应读取它们）。"""
    text = read_config(base)
    for rel in ("./data/test_data.dat", "./data/test_phsp.dat", "./data/test_sideband.dat"):
        missing = tmp_path / ("missing_" + Path(rel).name)
        text = replace_exact(text, rel, str(missing))
    cfg = tmp_path / ("no_data_" + base)
    write_config(cfg, text)
    return cfg


def _assert_conservation(events: torch.Tensor, mother_mass: float, masses,
                         atol: float = 1e-8) -> None:
    e = events[..., 0]
    p = events[..., 1:]
    torch.testing.assert_close(
        e.sum(dim=1), torch.full_like(e.sum(dim=1), mother_mass), atol=atol, rtol=0
    )
    assert p.sum(dim=1).abs().max().item() < atol
    m2 = e**2 - (p**2).sum(dim=-1)
    exp = torch.tensor(masses, dtype=torch.float64).pow(2).expand_as(m2)
    torch.testing.assert_close(m2, exp, atol=atol * 10, rtol=0)


# ---------------------------------------------------------------------------
# 1) 绑定与无 data 构造
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_phase3_public_bindings_exist():
    # 公共 API 只保留小写 `toymc`；来源/批次/旧生成器属于内部实现（_internal）。
    assert hasattr(ctpwa, "toymc"), "ctpwa.toymc 缺失"
    for old in ("ToyMC", "PhaseSpaceBatch", "PhaseSpaceSource",
                "GenbodPhaseSpaceSource", "TGenPhaseSpaceSource",
                "PhaseSpaceGenerator", "writeMC"):
        assert not hasattr(ctpwa, old), f"{old} 不应是顶层公共 API"
        assert hasattr(ctpwa._internal, old), f"ctpwa._internal.{old} 缺失"
    # 兼容 API 仍在（方法，不被模块级 writeMC 覆盖）
    assert callable(getattr(ctpwa.analysis, "generateMC", None))
    assert callable(getattr(ctpwa.analysis, "writeMC", None))
    assert callable(getattr(ctpwa._internal, "writeMC", None))
    assert callable(getattr(ctpwa._internal, "PhaseSpaceGenerator", None))


@pytest.mark.internal
def test_toymc_works_without_analysis_or_data_files(tmp_path):
    cfg = _missing_data_config(tmp_path, "simple.yml")
    info = ctpwa.decayinfo(str(cfg))
    assert info.isValid() and info.errors() == []
    # 反证：该 config 无法初始化 analysis（数据文件不存在）。
    with pytest.raises(RuntimeError):
        ctpwa.analysis(str(cfg), 0)

    plan = info.parameterPlan(0)
    tmc = ctpwa.toymc(str(cfg))
    assert tmc.nVector == plan.nVector()
    assert tmc.nTheta == plan.nTheta()
    assert tmc.nParams == plan.nParams()
    assert list(tmc.finalStateOrder) == FINAL_STATE_ORDER
    assert tmc.parameterization == "FREEPARAMS"
    assert tmc.sourceName == "genbod"
    assert tmc.frame == "mother_rest"
    assert tmc.paramNames == plan.paramNames()
    assert tmc.spec.mode == "toymc"

    params = _toy_params(info, 0, seed=3, theta_shift=0.1)
    res = tmc.generate(40, params, seed=5, mode="unweighted", batch=1000)
    assert set(res) == {"events", "weights", "stats"}
    ev, w, st = res["events"], res["weights"], res["stats"]
    assert ev.shape == (40, 3, 4) and ev.dtype == torch.float64 and ev.device.type == "cpu"
    assert w.numel() == 0
    assert st["mode"] == "unweighted" and st["n_events"] == 40
    assert st["generator"] == "genbod" and st["frame"] == "mother_rest"
    assert st["final_state_order"] == FINAL_STATE_ORDER
    assert st["base_weights"] is False
    assert st["parameterization"] == "FREEPARAMS"
    assert st["n_params"] == tmc.nParams
    assert st["truncated"] is False
    _assert_conservation(ev, 3.0969, [0.4937, 0.4937, 0.5478])

    # 强度窄接口：有限、非负、确定；与 RuntimeBuilder evaluator 一致
    I = tmc.intensity(ev, params)
    assert I.shape == (40,) and I.dtype == torch.float64 and I.device.type == "cpu"
    assert torch.isfinite(I).all() and (I >= -1e-12).all() and I.max() > 0
    ev_rt = ctpwa._internal.RuntimeBuilder(info, plan).makeEvaluator(_requested_spec())
    I_rt = ev_rt.intensity(ev, params)
    torch.testing.assert_close(I, I_rt, rtol=_INT_RTOL, atol=_INT_ATOL)
    torch.testing.assert_close(I, tmc.intensity(ev, params), rtol=_STRICT_RTOL, atol=_STRICT_ATOL)

    # 写出：ToyMC.write / 模块级 writeMC 的 DAT + ROOT；ROOT 权重分支
    dat1 = tmp_path / "tmc.dat"
    dat2 = tmp_path / "mc_module.dat"
    tmc.write(ev, str(dat1))
    ctpwa._internal.writeMC(str(cfg), ev, str(dat2))
    raw = np.loadtxt(dat1).reshape(-1, 3, 4)
    np.testing.assert_allclose(raw, ev.numpy(), atol=1e-15, rtol=0)
    assert dat1.read_text() == dat2.read_text()

    dat3 = tmp_path / "mc_info.dat"
    ctpwa._internal.writeMC(info, ev, str(dat3))
    assert dat1.read_text() == dat3.read_text()

    uproot = pytest.importorskip("uproot")
    root1 = tmp_path / "tmc_weighted.root"
    wres = tmc.generate(25, params, seed=6, mode="weighted", batch=1000)
    w = wres["weights"]
    tmc.write(wres["events"], str(root1), w)
    with uproot.open(str(root1)) as f:
        tree = f["mc"]
        assert tree.num_entries == 25
        assert {"Kp", "Km", "eta", "weight"} <= set(tree.keys())
        back_w = np.asarray(tree["weight"].array(), dtype=np.float64)
        np.testing.assert_allclose(back_w, w.numpy(), atol=1e-15, rtol=0)
    # DAT + weights 显式报错
    with pytest.raises(RuntimeError, match="DAT output does not support"):
        tmc.write(ev, str(tmp_path / "bad.dat"), torch.ones(40, dtype=torch.float64))
    # data 文件仍不存在（ToyMC 从未读取/创建）
    assert not (tmp_path / "missing_test_data.dat").exists()
    assert not (tmp_path / "missing_test_phsp.dat").exists()
    assert not (tmp_path / "missing_test_sideband.dat").exists()


# ---------------------------------------------------------------------------
# 2) 参数化一致性：FREEPARAMS/VSPACE 与 RuntimeBuilder/analysis/兼容包装
# ---------------------------------------------------------------------------
@pytest.mark.internal
@pytest.mark.slow  # RTX 5060: FREEPARAMS/VSPACE 各 ~71–81 s；默认 functional profile 排除，full/--include-slow 覆盖
@pytest.mark.parametrize("mode", [0, 1], ids=["FREEPARAMS", "VSPACE"])
def test_toymc_parameterization_matches_runtime_and_analysis(mode, fresh_analysis, dev):
    info = _decay_info("with_trans.yml")
    plan = info.parameterPlan(mode)
    ana = fresh_analysis("with_trans.yml", fit_mode=mode)
    ev = _load_momenta(64)
    params = _make_params(plan, seed=9, theta_shift=0.07)

    tmc = ctpwa.toymc(info, plan=mode, spec=_spec_dict())
    assert tmc.parameterization == ("FREEPARAMS" if mode == 0 else "VSPACE")
    assert tmc.nVector == plan.nVector() and tmc.nTheta == plan.nTheta()
    assert tmc.nParams == plan.nParams() and tmc.nParams == ana.getNParams()
    assert tmc.paramNames == plan.paramNames() == ana.getParamNames()
    assert tmc.resolvedSpec["precision"] in ("double", "hybrid", "float")
    assert tmc.spec.mode == "toymc"

    I_tmc = tmc.intensity(ev, params)
    # 与 RuntimeBuilder/AmpEvaluator 一致
    rt_ev = ctpwa._internal.RuntimeBuilder(info, plan).makeEvaluator(_requested_spec())
    I_rt = rt_ev.intensity(ev, params)
    torch.testing.assert_close(I_tmc, I_rt, rtol=_INT_RTOL, atol=_INT_ATOL)
    # 与 analysis.getIntensity（同一 plan/params）一致
    params_dev = params.to(dev)
    I_ana = ana.getIntensity(ev, params_dev)
    rtol = 1e-10 if ctpwa.backend() == "cpu" else 1e-5
    atol = 1e-12 if ctpwa.backend() == "cpu" else 1e-7
    torch.testing.assert_close(I_tmc, I_ana, rtol=rtol, atol=atol)

    # 参数计划形式等价：int / ParameterizationSpec / ParameterPlan / None
    spec_forms = [
        (mode, tmc.parameterization),
        (ctpwa._internal.ParameterizationSpec.VSPACE if mode == 1
         else ctpwa._internal.ParameterizationSpec.FREEPARAMS, tmc.parameterization),
        (plan, tmc.parameterization),
    ]
    if mode == 0:
        spec_forms.append((None, "FREEPARAMS"))
    for plan_arg, expected_name in spec_forms:
        t = ctpwa.toymc(info, plan=plan_arg)
        assert t.parameterization == expected_name
        assert t.nParams == plan.nParams()
        torch.testing.assert_close(t.intensity(ev, params), I_tmc,
                                   rtol=_STRICT_RTOL, atol=_STRICT_ATOL)

    # 兼容包装（analysis.generateMC）在同一 plan/seed/batch 下与独立 ToyMC 一致
    # （含 VSPACE：参数向量解释必须由同一 ParameterPlan 决定）。
    res_ana = ana.generateMC(20, params_dev, seed=77, mode="unweighted", batch=200)
    res_tmc = tmc.generate(20, params, seed=77, mode="unweighted", batch=200)
    if _IS_CPU:
        assert torch.equal(res_ana["events"], res_tmc["events"])
    else:
        same = (res_ana["events"] == res_tmc["events"]).all(dim=(1, 2)).double().mean()
        assert float(same) > 0.90, f"GPU 下 VSPACE 事件一致率 {float(same):.4f}"
    assert res_ana["stats"]["parameterization"] == tmc.parameterization
    assert res_ana["stats"]["n_params"] == tmc.nParams
    assert res_ana["stats"]["seed"] == res_tmc["stats"]["seed"] == 77

    # 参数长度错配显式报错（P3.2）
    with pytest.raises((RuntimeError, ValueError)):
        tmc.intensity(ev, params[:-1])
    with pytest.raises((RuntimeError, ValueError)):
        tmc.generate(5, params[:-1], seed=1, batch=100)
    bad_extra = torch.cat([params, torch.zeros(1, dtype=torch.float64)])
    with pytest.raises((RuntimeError, ValueError)):
        tmc.generate(5, bad_extra, seed=1, batch=100)


@pytest.mark.internal
def test_toymc_vspace_and_freeparams_same_physics_counts():
    info = _decay_info("with_trans.yml")
    p0 = info.parameterPlan(0)
    p1 = info.parameterPlan(1)
    assert p0.nTheta() == p1.nTheta() and p0.profile.nAmplitudes == p1.profile.nAmplitudes
    assert p0.couplingParamNames() != p1.couplingParamNames(), "测试前提：FREEPARAMS/VSPACE 名称应不同"
    t0 = ctpwa.toymc(info, plan=ctpwa._internal.ParameterizationSpec.FREEPARAMS)
    t1 = ctpwa.toymc(info, plan=ctpwa._internal.ParameterizationSpec.VSPACE)
    assert t0.nParams == p0.nParams() and t1.nParams == p1.nParams()
    assert t0.paramNames == p0.paramNames() and t1.paramNames == p1.paramNames()
    ev = _load_momenta(32)
    I0 = t0.intensity(ev, _make_params(p0, seed=4))
    I1 = t1.intensity(ev, _make_params(p1, seed=4))
    assert torch.isfinite(I0).all() and torch.isfinite(I1).all()
    assert float(I0.max()) > 0 and float(I1.max()) > 0


@pytest.mark.internal
def test_toymc_source_order_mismatch_raises(tmp_path):
    info = _decay_info("simple.yml")
    base = read_config("simple.yml")
    # 同样的粒子/链，但 Data.order 换序：source 与 evaluator 的 final_state_order 不一致
    swapped = replace_exact(base, "order: [Kp, Km, eta]", "order: [eta, Kp, Km]")
    cfg = tmp_path / "swapped.yml"
    write_config(cfg, swapped)
    src = ctpwa._internal.GenbodPhaseSpaceSource(str(cfg))
    assert list(src.finalStateOrder) == ["eta", "Kp", "Km"]
    with pytest.raises(RuntimeError, match="final_state_order"):
        ctpwa.toymc(info, source=src)


# ---------------------------------------------------------------------------
# 3) RNG / seed 语义（ToyMC 层）
# ---------------------------------------------------------------------------
def test_toymc_seed_reset_and_continuation_semantics():
    info = _decay_info("simple.yml")
    params = _toy_params(info, 0, seed=21)
    tmc = ctpwa.toymc(info, seed=10)
    n = 80

    a = tmc.generate(n, params, seed=11, mode="unweighted", batch=500)
    assert a["stats"]["seed"] == 11 and tmc.lastSeed == 11
    b = tmc.generate(n, params, seed=11, mode="unweighted", batch=500)
    assert torch.equal(a["events"], b["events"])
    assert a["stats"]["max_weight"] == b["stats"]["max_weight"]
    assert a["stats"]["seed"] == b["stats"]["seed"] == 11

    # 连续调用 seed=None：继续 source RNG，接受/拒绝 seed 自增；不重复
    c = tmc.generate(n, params, seed=None, mode="unweighted", batch=500)
    assert c["stats"]["seed"] == 12 and tmc.lastSeed == 12
    assert not torch.equal(a["events"], c["events"])
    d = tmc.generate(n, params, seed=None, mode="unweighted", batch=500)
    assert d["stats"]["seed"] == 13 and tmc.lastSeed == 13
    assert not torch.equal(c["events"], d["events"])

    # 显式 seed 再次重置 source + 接受 RNG，可复现 a
    e = tmc.generate(n, params, seed=11, mode="unweighted", batch=500)
    assert torch.equal(a["events"], e["events"])
    assert e["stats"]["seed"] == 11

    # 同一批内不同 batch 小批不重复整段候选；事件行唯一
    f = tmc.generate(120, params, seed=31, mode="weighted", batch=30)
    assert f["events"].shape == (120, 3, 4)
    rows = f["events"].reshape(120, -1)
    assert len({tuple(r.tolist()) for r in rows}) == 120, "连续 batch 出现重复事件"
    assert f["stats"]["n_source_batches"] == 4
    assert f["stats"]["n_genbod_trials"] >= 120
    assert torch.isfinite(f["weights"]).all() and (f["weights"] > 0).all()

    # 加权模式 seed 复现
    g = tmc.generate(120, params, seed=31, mode="weighted", batch=30)
    assert torch.equal(f["events"], g["events"])
    torch.testing.assert_close(f["weights"], g["weights"],
                               rtol=_STRICT_RTOL, atol=_STRICT_ATOL)


# ---------------------------------------------------------------------------
# 4) 构造形式、source 简化入口与 generate 选项
# ---------------------------------------------------------------------------
@pytest.mark.internal
def test_toymc_constructor_forms_and_generate_options(tmp_path):
    """构造形式（DecayInfo/config path/spec RuntimeSpec/plan=None）与 generate 选项
    （max_weight / max_trials / batch）契约。"""
    cfg = str(config_path("simple.yml"))
    info = _decay_info("simple.yml")
    plan = info.parameterPlan(0)
    params = _make_params(plan, seed=14)

    # 来源可由 DecayInfo 或 config path 构造，同 seed 逐事件一致
    for src_cls in (ctpwa._internal.GenbodPhaseSpaceSource, ctpwa._internal.TGenPhaseSpaceSource):
        a = src_cls(info, seed=5)
        b = src_cls(cfg, seed=5)
        ba, bb = a.next(25), b.next(25)
        assert torch.equal(ba.momenta, bb.momenta)
        assert torch.equal(ba.base_weights, bb.base_weights)
        assert a.weightMax == pytest.approx(b.weightMax, rel=1e-15)

    # ToyMC 构造：DecayInfo、config path、spec=RuntimeSpec、plan=None 等价
    t_cfg = ctpwa.toymc(cfg)
    t_info = ctpwa.toymc(info)
    t_spec = ctpwa.toymc(info, spec=ctpwa._internal.RuntimeSpec(
        backend=_runtime_backend(), device=0, precision="auto",
        batch_size=0, n_gpus=1, mode="toymc"))
    t_none = ctpwa.toymc(info, plan=None)
    assert t_cfg.spec.mode == t_info.spec.mode == t_spec.spec.mode == "toymc"
    assert t_none.parameterization == "FREEPARAMS"
    ev = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=2).next(16).momenta
    I_ref = t_cfg.intensity(ev, params)
    for t in (t_info, t_spec, t_none):
        assert t.nParams == plan.nParams() == 4
        torch.testing.assert_close(t.intensity(ev, params), I_ref,
                                   rtol=_STRICT_RTOL, atol=_STRICT_ATOL)

    # 公共简化入口：source 字符串选择内建来源（不必接触 _internal 类型）
    t_genbod = ctpwa.toymc(info, source="genbod")
    assert t_genbod.sourceName == "genbod"
    t_gw = ctpwa.toymc(info, source="genbod-weighted")
    assert t_gw.sourceName == "genbod-weighted"
    r_gw = t_gw.generate(12, params, seed=9, mode="weighted", batch=12)
    assert r_gw["stats"]["base_weights"] is True
    assert r_gw["stats"]["generator"] == "genbod-weighted"
    t_tgen = ctpwa.toymc(info, source="tgen")
    assert t_tgen.sourceName == "tgenphasespace"
    r_tgen = t_tgen.generate(10, params, seed=9, mode="weighted", batch=10)
    assert r_tgen["stats"]["base_weights"] is True
    assert r_tgen["stats"]["generator"] == "tgenphasespace"
    for bad_source in ("nope", "root"):
        with pytest.raises(ValueError, match="unknown source"):
            ctpwa.toymc(info, source=bad_source)
    # 内部 source 对象仍可显式注入（高级用法）
    t_obj = ctpwa.toymc(info, source=ctpwa._internal.GenbodPhaseSpaceSource(info, seed=3, weighted_proposal=True))
    assert t_obj.sourceName == "genbod-weighted"

    # 显式 plan 来自另一 config（物理 profile/参数不一致）时构造期显式报错
    other_plan = _decay_info("constraints.yml").parameterPlan(0)
    with pytest.raises(RuntimeError):
        ctpwa.toymc(info, plan=other_plan)

    # max_trials 截断与 max_weight 自适应抬高（binding 参数透传）
    t = ctpwa.toymc(info)
    res = t.generate(1000, params, seed=3, mode="unweighted", batch=50,
                     max_trials=60)
    assert res["stats"]["truncated"] is True
    assert res["stats"]["n_flat"] <= 60
    assert res["events"].size(0) < 1000

    # 已知 max_weight 偏低（1e-6）：Imax 自适应抬高，仍能抽满
    res2 = t.generate(20, params, seed=4, mode="unweighted", batch=500,
                      max_weight=1e-6, max_trials=20000)
    assert res2["events"].shape == (20, 3, 4)
    assert res2["stats"]["truncated"] is False
    assert res2["stats"]["max_weight"] > 1e-6
    assert res2["stats"]["seed"] == 4

    # writeMC 关键字参数名与任务合同一致（decay_info_or_config）
    out = tmp_path / "mc_kw.dat"
    ctpwa._internal.writeMC(decay_info_or_config=cfg, events=res2["events"], filename=str(out))
    raw = np.loadtxt(out).reshape(-1, 3, 4)
    np.testing.assert_allclose(raw, res2["events"].numpy(), atol=1e-15, rtol=0)


def test_toymc_intensity_input_forms_and_params_device(dev):
    """intensity 接受 CPU momenta tensor / 嵌套 list；params 接受 CPU 或后端设备张量。"""
    info = _decay_info("simple.yml")
    tmc = ctpwa.toymc(info)
    plan = info.parameterPlan(0)
    params = _make_params(plan, seed=12)
    ev = _load_momenta(12)
    I_t = tmc.intensity(ev, params)
    I_l = tmc.intensity(ev.tolist(), params.tolist())
    torch.testing.assert_close(I_l, I_t, rtol=1e-12, atol=1e-12)
    # params 在分析设备上（CUDA 构建为 CUDA 张量）也接受并统一转 CPU
    I_dev = tmc.intensity(ev, params.to(dev))
    torch.testing.assert_close(I_dev, I_t, rtol=1e-12, atol=1e-12)
    # 非 CPU momenta 显式报错（若当前构建有 CUDA，可用 cuda 张量验证）
    if dev.type == "cuda":
        with pytest.raises(RuntimeError):
            tmc.intensity(ev.to(dev), params)
