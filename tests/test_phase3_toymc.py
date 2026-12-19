"""M3 / G3 (Phase 3) — 独立 ToyMC、PhaseSpaceSource/PhaseSpaceBatch、TGenPhaseSpace
适配器、base_weights 统一权重语义与兼容包装验收。

覆盖 ARCHITECTURE_REFACTOR_PLAN.md §1.3（决定 16）、§3.3.6、§5 Phase 3 与 Gate G3：
  1. 无 analysis、无 data/phsp/bkg 的进程可构造独立 ToyMC 并生成/写出事件；
  2. PhaseSpaceBatch 契约（momenta/base_weights/final_state_order/frame/trials）与
     source 自有 RNG 状态推进（setSeed 重置、连续 next 不重复、不同 batch 不重复整批）；
  3. GENBOD flat / weighted_proposal 与 legacy PhaseSpaceGenerator 的逐事件一致性；
  4. TGenPhaseSpace 适配器：base_weights=Generate()（保留、≤GetWtMax()、非恒定）、
     同 seed 可复现、连续 next 推进、gRandom 交换/恢复、>18 末态显式报错、与 GENBOD
     权重/统计分布一致；
  5. 统一权重语义：weighted weights = base_weight * intensity；unweighted 接受概率 ∝
     w_eff/Imax（含非平坦 base weight；忽略 base weight 的分布明显偏离）；
  6. P3.2 参数化一致性：FREEPARAMS/VSPACE 下 ToyMC 参数数/强度与 RuntimeBuilder/
     analysis 一致；参数长度错配显式报错；source final_state_order 错配显式报错；
  7. RNG/seed 语义：generate(seed=k) 重置可复现；seed=None 连续调用不重复；
  8. 兼容包装：analysis.generateMC 与独立 ToyMC 同 plan/seed/batch/source 下事件/
     统计一致；analysis.writeMC / ToyMC.write / 模块级 writeMC 的 DAT/ROOT 输出兼容；
  9. 静态边界：io ToyMC / PhaseSpaceSource 实现不依赖 Analysis/DataReader。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
import torch

import ctpwa
from conftest import CONFIGS_DIR, make_params

TESTS_DIR = Path(__file__).resolve().parent
REPO = TESTS_DIR.parent
DATA_DIR = TESTS_DIR / "data"
FINAL_STATE_ORDER = ["Kp", "Km", "eta"]

pytestmark = []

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


def _analysis_device() -> torch.device:
    return torch.device("cuda:0") if _runtime_backend() == "cuda" else torch.device("cpu")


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
    info = ctpwa.decayinfo(str(CONFIGS_DIR / name))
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


def _missing_data_config(tmp_path: Path, base: str = "simple.yml") -> Path:
    """复制 config，但 data/phsp/bkg 指向不存在的绝对路径（ToyMC 不应读取它们）。"""
    text = (CONFIGS_DIR / base).read_text(encoding="utf-8")
    for rel in ("./data/test_data.dat", "./data/test_phsp.dat", "./data/test_sideband.dat"):
        missing = tmp_path / ("missing_" + Path(rel).name)
        text = text.replace(rel, str(missing))
    cfg = tmp_path / ("no_data_" + base)
    cfg.write_text(text, encoding="utf-8")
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


def _m2_pair(events: torch.Tensor, i: int, j: int) -> np.ndarray:
    s = events[:, i, :] + events[:, j, :]
    return (s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2 - s[:, 3] ** 2).numpy()


def _norm_hist(x: np.ndarray, weights: np.ndarray | None, lo: float, hi: float,
               bins: int = 16) -> np.ndarray:
    h, _ = np.histogram(x, bins=bins, range=(lo, hi), weights=weights)
    total = h.sum()
    assert total > 0
    return h / total


def _assert_hist_close(a: np.ndarray, b: np.ndarray, ctx: str,
                       max_diff: float = 0.06) -> None:
    diff = float(np.abs(a - b).max())
    assert diff < max_diff, (
        f"{ctx}: max |Δhist| = {diff:.4f} >= {max_diff}; a={np.round(a, 3)}, "
        f"b={np.round(b, 3)}"
    )


def _toy_params(info: ctpwa.decayinfo, mode: int = 0, *, seed: int = 7,
                theta_shift: float = 0.0) -> torch.Tensor:
    return _make_params(info.parameterPlan(mode), seed=seed, theta_shift=theta_shift)


@pytest.fixture(scope="module")
def analysis_env():
    """按 (config, mode) 缓存的 analysis/info/plan；模块结束统一 release。"""
    cache: dict[tuple[str, int], tuple] = {}

    def get(name: str, mode: int = 0):
        key = (name, int(mode))
        if key not in cache:
            info = _decay_info(name)
            plan = info.parameterPlan(int(mode))
            ana = ctpwa.analysis(str(CONFIGS_DIR / name), int(mode))
            cache[key] = (ana, info, plan)
        return cache[key]

    yield get
    for ana, _, _ in cache.values():
        try:
            ana.release()
        except Exception:  # noqa: BLE001 — 清理失败不掩盖结论
            pass
    cache.clear()


# ---------------------------------------------------------------------------
# 1) 绑定与静态边界
# ---------------------------------------------------------------------------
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


def test_phase3_io_does_not_depend_on_analysis_or_data_reader():
    """G3 静态边界：独立 ToyMC/来源实现不得依赖 Analysis.h / DataReader / 数据读取。"""
    files = [
        "include/io/PhaseSpaceSource.h",
        "include/io/TGenPhaseSpaceSource.h",
        "include/io/EventWriter.h",
        "include/io/ToyMC.h",
        "src/io/PhaseSpaceSource.cu",
        "src/io/TGenPhaseSpaceSource.cu",
        "src/io/EventWriter.cu",
        "src/io/ToyMC.cu",
    ]
    inc_re = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', flags=re.M)
    forbidden_inc = re.compile(r"(^|/)(Analysis\.h|DataReader\.h|IntensityEvaluator\.h|app/)")
    forbidden_code = re.compile(
        r"\b(readMomentaFromDat|readMomentaFromRoot|readWeightsFromFile|DataReader|"
        r"analysis::|EventData|FitSnapshot)\b"
    )
    for rel in files:
        p = REPO / rel
        assert p.exists(), f"缺少 {rel}"
        text = p.read_text(encoding="utf-8")
        for inc in inc_re.findall(text):
            assert not forbidden_inc.search(inc), f"{rel} 不应 include {inc}"
        # 去注释后检查实现内没有数据读取/analysis 调用
        code = re.sub(r"//.*", "", text)
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
        hits = forbidden_code.findall(code)
        assert not hits, f"{rel} 含禁止的 analysis/数据读取符号: {hits}"


def test_phase3_metadata_validation_wiring_static():
    """复审加固（task-44）：ToyMC/sampler 必须走共享元数据校验 helper，并逐批校验
    期望 order/frame；当前仅支持 mother_rest 参考系。"""
    phase_h = (REPO / "include/io/PhaseSpaceSource.h").read_text(encoding="utf-8")
    assert "validatePhaseSpaceSourceMetadata" in phase_h
    assert "validatePhaseSpaceReferenceFrame" in phase_h
    assert "kMotherRestFrameName" in phase_h and "mother_rest" in phase_h
    # helper 明确拒绝非 mother_rest frame 且提示仅支持 mother_rest
    assert "only '" in phase_h and "currently supported" in phase_h

    rs_h = (REPO / "include/io/RejectionSampler.h").read_text(encoding="utf-8")
    assert "expected_final_state_order" in rs_h and "expected_frame" in rs_h

    toy_cu = (REPO / "src/io/ToyMC.cu").read_text(encoding="utf-8")
    code_toy = re.sub(r"//.*", "", toy_cu)
    assert code_toy.count("validatePhaseSpaceSourceMetadata") >= 2, (
        "ToyMC 构造与 runToyMCGenerate 应共用 validatePhaseSpaceSourceMetadata"
    )
    assert "expected_final_state_order" in code_toy
    assert "expected_frame" in code_toy
    assert "kMotherRestFrameName" in code_toy

    rs_cu = (REPO / "src/io/RejectionSampler.cu").read_text(encoding="utf-8")
    code_rs = re.sub(r"//.*", "", rs_cu)
    for token in ("expected_final_state_order", "expected_frame",
                  "validatePhaseSpaceReferenceFrame", "batch_where",
                  "formatFinalStateOrder"):
        assert token in code_rs, f"RejectionSampler.cu 缺少逐批元数据校验 token: {token}"


# ---------------------------------------------------------------------------
# 2) 无 data/无 analysis：独立 ToyMC 初始化、生成、强度、写出
# ---------------------------------------------------------------------------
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
# 3) GENBOD source 契约、状态推进与 legacy 逐事件一致
# ---------------------------------------------------------------------------
def test_genbod_source_batch_contract_and_stateful_rng():
    cfg = str(CONFIGS_DIR / "simple.yml")
    pg = ctpwa._internal.PhaseSpaceGenerator(cfg)

    # flat：与 legacy PhaseSpaceGenerator.generate 逐事件一致
    src = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=7)
    assert src.name == "genbod" and not src.weightedProposal
    assert list(src.finalStateOrder) == FINAL_STATE_ORDER
    assert src.frame == "mother_rest" and src.nFinal == 3
    assert abs(src.weightMax - pg.weightMax()) < 1e-15
    b1 = src.next(200)
    legacy = pg.generate(200, seed=7)
    assert torch.equal(b1.momenta, legacy)
    assert b1.base_weights.numel() == 0
    assert b1.trials == pg.lastTrials() and b1.trials >= 200
    assert list(b1.final_state_order) == FINAL_STATE_ORDER and b1.frame == "mother_rest"
    assert b1.n_events == 200 and b1.n_final == 3
    _assert_conservation(b1.momenta, 3.0969, [0.4937, 0.4937, 0.5478])

    # 连续 next 不重复；setSeed 重置后可重放同一序列
    b2 = src.next(200)
    assert not torch.equal(b1.momenta, b2.momenta)
    assert b2.trials >= 200
    src.setSeed(7)
    c1 = src.next(200)
    c2 = src.next(200)
    assert torch.equal(c1.momenta, b1.momenta)
    assert torch.equal(c2.momenta, b2.momenta)

    # 空批次契约
    b0 = src.next(0)
    assert b0.n_events == 0 and b0.n_final == 3
    assert b0.momenta.shape == (0, 3, 4) and b0.trials == 0

    # weighted_proposal：base_weights = GENBOD 权重（保留、非恒定、≤weightMax）
    wsrc = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=123, weighted_proposal=True)
    assert wsrc.name == "genbod-weighted" and wsrc.weightedProposal
    wb = wsrc.next(1000)
    legacy_ev, legacy_w = pg.generateWeighted(1000, seed=123)
    assert torch.equal(wb.momenta, legacy_ev)
    assert torch.equal(wb.base_weights, legacy_w)
    assert wb.base_weights.numel() == 1000 and wb.trials == 1000
    assert torch.isfinite(wb.base_weights).all() and (wb.base_weights > 0).all()
    assert float(wb.base_weights.max()) <= wsrc.weightMax * (1 + 1e-12)
    assert float(wb.base_weights.min()) < 0.5 * float(wb.base_weights.max()), (
        "weighted_proposal 的 GENBOD 权重应非恒定"
    )


# ---------------------------------------------------------------------------
# 4) TGenPhaseSpaceSource：base_weights、gRandom 恢复、可复现与限制
# ---------------------------------------------------------------------------
def test_tgen_source_weights_repro_and_grandom_restore():
    cfg = str(CONFIGS_DIR / "simple.yml")
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=123)
    assert tsrc.name == "tgenphasespace"
    assert list(tsrc.finalStateOrder) == FINAL_STATE_ORDER
    assert tsrc.frame == "mother_rest" and tsrc.nFinal == 3
    assert tsrc.mother == "Jpsi" and abs(tsrc.motherMass - 3.0969) < 1e-12
    # ROOT TGenPhaseSpace GetWtMax（与内建 GENBOD weightMax 同值）
    assert abs(tsrc.weightMax - 0.6393028545698538) < 1e-9
    assert abs(tsrc.weightMax - ctpwa._internal.GenbodPhaseSpaceSource(cfg).weightMax) < 1e-9

    b = tsrc.next(2000)
    assert b.momenta.shape == (2000, 3, 4) and b.momenta.dtype == torch.float64
    assert b.base_weights.shape == (2000,) and b.trials == 2000
    assert b.base_weights.numel() == 2000
    assert torch.isfinite(b.base_weights).all() and (b.base_weights > 0).all()
    assert float(b.base_weights.max()) <= tsrc.weightMax * (1 + 1e-12)
    assert float(b.base_weights.min()) < 0.5 * float(b.base_weights.max()), (
        "TGenPhaseSpace proposal weight 应非恒定"
    )
    _assert_conservation(b.momenta, 3.0969, [0.4937, 0.4937, 0.5478])
    # gRandom 接管/恢复：确实 swap 到自有 RNG，且调用方 gRandom 指针/seed 未变
    assert tsrc.lastGRandomSwapped is True
    assert tsrc.lastGRandomRestored is True
    assert tsrc.gRandomRestoreCount == 1

    # 同 seed 可复现（新实例 + setSeed 重置）
    tsrc2 = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=123)
    b2 = tsrc2.next(2000)
    assert torch.equal(b.momenta, b2.momenta)
    assert torch.equal(b.base_weights, b2.base_weights)
    assert tsrc2.lastGRandomRestored is True

    # 连续 next 不重复（source 自有 RNG 持续推进），gRandom 仍恢复
    b3 = tsrc.next(2000)
    assert not torch.equal(b.momenta, b3.momenta)
    assert not torch.equal(b.base_weights, b3.base_weights)
    assert tsrc.gRandomRestoreCount == 2
    assert tsrc.lastGRandomRestored is True

    tsrc.setSeed(123)
    b4 = tsrc.next(2000)
    assert torch.equal(b4.momenta, b.momenta), (
        "TGenPhaseSpaceSource.setSeed(123) 后应重放同一批事件"
    )
    assert torch.equal(b4.base_weights, b.base_weights), (
        "TGenPhaseSpaceSource.setSeed(123) 后应重放同一批 base_weights"
    )
    assert tsrc.gRandomRestoreCount == 3
    assert tsrc.lastGRandomRestored is True

    # 不同 seed 不同；seed=0 映射到固定非零种子（TRandom3::SetSeed(0) 非确定）
    tsrc_a = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=0)
    tsrc_b = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=0)
    ba, bb = tsrc_a.next(50), tsrc_b.next(50)
    assert torch.equal(ba.momenta, bb.momenta)
    assert torch.equal(ba.base_weights, bb.base_weights)
    bc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=1).next(50)
    assert not torch.equal(ba.momenta, bc.momenta)
    bc2 = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=124).next(50)
    assert not torch.equal(b.momenta[:50], bc2.momenta)

    # 空批次：不 swap gRandom，也不改变调用方状态
    tsrc.setSeed(5)
    e0 = tsrc.next(0)
    assert e0.n_events == 0 and e0.momenta.shape == (0, 3, 4) and e0.trials == 0


def test_tgen_rejects_more_than_18_final_states(tmp_path):
    n_final = 19
    masses = [0.1] * n_final
    names = [f"P{i}" for i in range(n_final)]
    particles = "\n".join(
        f"  {nm}: {{J: 0, P: -1, mass: {m}}}" for nm, m in zip(names, masses)
    )
    cfg = tmp_path / "n19.yml"
    cfg.write_text(
        f"""
Particles:
  X: {{J: 1, P: -1, mass: 6.0}}
{particles}
Data:
  order: [{', '.join(names)}]
""",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="18"):
        ctpwa._internal.TGenPhaseSpaceSource(str(cfg), "X")
    # 内建 GENBOD 无 18 体上限（两套生成器能力差异显式可观察）
    gen = ctpwa._internal.GenbodPhaseSpaceSource(str(cfg), "X", seed=1)
    assert gen.nFinal == n_final
    assert gen.nFinal == 19 and gen.finalStateOrder == names
    assert gen.weightMax > 0.0 and np.isfinite(gen.weightMax)
    # 注：19 体 GENBOD 平坦拒绝接受率极低（E[weight]~1e-19），不做 flat 抽样（否则
    # 实际上不可行）；TGenPhaseSpace 的 18 体上限在构造期显式报错，GENBOD 接口无上限。


# ---------------------------------------------------------------------------
# 5) 统一权重语义：w_eff = base_weight * intensity（TGen/GENBOD weighted）
# ---------------------------------------------------------------------------
def test_weighted_mode_weights_equal_base_weight_times_intensity():
    info = _decay_info("simple.yml")
    cfg = str(CONFIGS_DIR / "simple.yml")
    params = _toy_params(info, 0, seed=5, theta_shift=0.05)
    n = 800

    # GENBOD weighted_proposal：weights == base_weights * intensity（精确）
    gsrc = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=77, weighted_proposal=True)
    gb = gsrc.next(n)
    tmc_g = ctpwa.toymc(info, source=gsrc)
    res_g = tmc_g.generate(n, params, seed=77, mode="weighted", batch=n)
    assert torch.equal(res_g["events"], gb.momenta)
    I_g = tmc_g.intensity(res_g["events"], params)
    torch.testing.assert_close(res_g["weights"], gb.base_weights * I_g,
                               rtol=_STRICT_RTOL, atol=_STRICT_ATOL)
    assert res_g["stats"]["base_weights"] is True
    assert res_g["stats"]["n_flat"] == n
    assert res_g["stats"]["acceptance"] == pytest.approx(1.0)
    assert res_g["stats"]["max_weight"] == pytest.approx(
        float(res_g["weights"].max()), rel=1e-12
    )
    assert res_g["stats"]["source_weight_max"] == pytest.approx(gsrc.weightMax, rel=1e-15)
    # 与忽略 base weight 的 weights=I 明显不同（base weight 非恒定）
    assert float((res_g["weights"] - I_g).abs().max()) > 1e-3 * float(I_g.max())

    # TGenPhaseSpace：weights == base_weights(Generate) * intensity（精确）
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=88)
    tb = tsrc.next(n)
    tmc_t = ctpwa.toymc(info, source=tsrc)
    res_t = tmc_t.generate(n, params, seed=88, mode="weighted", batch=n)
    assert torch.equal(res_t["events"], tb.momenta)
    I_t = tmc_t.intensity(res_t["events"], params)
    torch.testing.assert_close(res_t["weights"], tb.base_weights * I_t,
                               rtol=_STRICT_RTOL, atol=_STRICT_ATOL)
    assert res_t["stats"]["generator"] == "tgenphasespace"
    assert res_t["stats"]["base_weights"] is True
    assert res_t["stats"]["base_weight_max"] <= tsrc.weightMax * (1 + 1e-9)
    assert float((res_t["weights"] - I_t).abs().max()) > 1e-3 * float(I_t.max())

    # 平权来源（默认 GENBOD flat）：weights == intensity（base_weights 空 ⇒ 全 1）
    tmc_f = ctpwa.toymc(info)
    res_f = tmc_f.generate(n, params, seed=55, mode="weighted", batch=n)
    I_f = tmc_f.intensity(res_f["events"], params)
    torch.testing.assert_close(res_f["weights"], I_f, rtol=_STRICT_RTOL, atol=_STRICT_ATOL)
    assert res_f["stats"]["base_weights"] is False


def test_tgen_vs_genbod_weight_and_distribution_consistency():
    """TGenPhaseSpace 与内建 GENBOD：proposal 权重分布一致；同强度下加权/无权重
    分布一致（不要求逐事件相同）。用双波 constraints.yml 使强度强烈随相空间变化。"""
    info = _decay_info("constraints.yml")
    cfg = str(CONFIGS_DIR / "constraints.yml")
    params = _toy_params(info, 0, seed=13, theta_shift=0.12)
    tmc_f = ctpwa.toymc(info)

    # (a) proposal 权重分布：TGen base_weights vs GENBOD weighted_proposal base_weights
    n_w = 12000
    tsrc = ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=201)
    gsrc = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=202, weighted_proposal=True)
    tb = tsrc.next(n_w)
    gb = gsrc.next(n_w)
    assert tb.base_weights.numel() == n_w and gb.base_weights.numel() == n_w
    assert abs(float(tb.base_weights.mean()) - float(gb.base_weights.mean())) < 0.01
    qs = [0.1, 0.25, 0.5, 0.75, 0.9]
    qt = torch.quantile(tb.base_weights, torch.tensor(qs, dtype=torch.float64))
    qg = torch.quantile(gb.base_weights, torch.tensor(qs, dtype=torch.float64))
    assert float((qt - qg).abs().max()) < 0.02, (
        f"TGen/GENBOD proposal 权重分位数差异过大: {qt.tolist()} vs {qg.tolist()}"
    )
    assert abs(float(tb.base_weights.max()) - float(gb.base_weights.max())) < 0.03

    # (a2) 纯相空间基数校验：TGen proposal 非平坦；乘 base_weight 后应变平（=GENBOD
    # flat / TGen 与 GENBOD weighted_proposal 互相一致）。若丢掉 base_weight，TGen 的
    # proposal 分布与平坦 dPhi 明显不同（max|Δhist| ~0.06）。
    xt0 = _m2_pair(tb.momenta, 0, 1)
    xg0 = _m2_pair(gb.momenta, 0, 1)
    xf0 = _m2_pair(ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=203).next(n_w).momenta, 0, 1)
    lo0 = min(xt0.min(), xg0.min(), xf0.min())
    hi0 = max(xt0.max(), xg0.max(), xf0.max())
    h_t_unw = _norm_hist(xt0, None, lo0, hi0, bins=12)
    h_g_unw = _norm_hist(xg0, None, lo0, hi0, bins=12)
    h_t_bw = _norm_hist(xt0, tb.base_weights.numpy(), lo0, hi0, bins=12)
    h_g_bw = _norm_hist(xg0, gb.base_weights.numpy(), lo0, hi0, bins=12)
    h_flat = _norm_hist(xf0, None, lo0, hi0, bins=12)
    _assert_hist_close(h_t_unw, h_g_unw, "TGen/GENBOD proposal 无权重分布", 0.03)
    _assert_hist_close(h_t_bw, h_g_bw, "TGen/GENBOD base_weight 加权分布", 0.03)
    _assert_hist_close(h_t_bw, h_flat, "TGen base_weight 加权 vs GENBOD flat", 0.03)
    base_effect = float(np.abs(h_t_unw - h_t_bw).max())
    assert base_effect > 0.04, (
        f"TGen base_weight 对相空间分布影响仅 {base_effect:.4f}（应明显非平坦）"
    )

    # (b) 同强度下加权分布：TGen weighted vs GENBOD weighted vs flat 平坦加权参考
    n_ev = 6000
    res_t = ctpwa.toymc(info, source=tsrc).generate(
        n_ev, params, seed=301, mode="weighted", batch=n_ev)
    res_g = ctpwa.toymc(info, source=gsrc).generate(
        n_ev, params, seed=302, mode="weighted", batch=n_ev)
    flat_b = ctpwa._internal.GenbodPhaseSpaceSource(cfg, seed=303).next(n_ev)
    I_flat = tmc_f.intensity(flat_b.momenta, params)

    x_t = _m2_pair(res_t["events"], 0, 1)
    x_g = _m2_pair(res_g["events"], 0, 1)
    x_f = _m2_pair(flat_b.momenta, 0, 1)
    lo = min(x_t.min(), x_g.min(), x_f.min())
    hi = max(x_t.max(), x_g.max(), x_f.max())
    ref = _norm_hist(x_f, I_flat.numpy(), lo, hi)
    h_t = _norm_hist(x_t, res_t["weights"].numpy(), lo, hi)
    h_g = _norm_hist(x_g, res_g["weights"].numpy(), lo, hi)
    _assert_hist_close(h_t, ref, "TGen weighted vs flat weighted", 0.06)
    _assert_hist_close(h_g, ref, "GENBOD weighted vs flat weighted", 0.06)
    _assert_hist_close(h_t, h_g, "TGen weighted vs GENBOD weighted", 0.06)
    # 注：丢弃 base_weight 的严格可检测性由 (a2) 纯相空间基数、精确 weights==base*I
    # 相等性测试（test_weighted_mode_weights_equal_base_weight_times_intensity）与
    # C++ 1-D 玩具（test_rejection_sampler）共同保证；这里做统计分布一致性。

    # (c) unweighted：TGen 候选上的接受概率 ∝ base_weight*I/Imax；结果分布与参考一致
    tmc_tgen2 = ctpwa.toymc(info, source=ctpwa._internal.TGenPhaseSpaceSource(cfg, seed=404))
    n_ar = 2500
    res_u = tmc_tgen2.generate(n_ar, params, seed=405, mode="unweighted",
                               batch=30000)
    assert res_u["events"].shape == (n_ar, 3, 4)
    assert res_u["weights"].numel() == 0
    assert res_u["stats"]["base_weights"] is True
    assert res_u["stats"]["truncated"] is False
    x_u = _m2_pair(res_u["events"], 0, 1)
    h_u = _norm_hist(x_u, None, lo, hi)
    _assert_hist_close(h_u, ref, "TGen unweighted vs flat weighted", 0.07)


def test_genbod_flat_unweighted_vs_weighted_distribution():
    """内建 flat 候选上的 unweighted AR 分布应与 I 加权分布一致（控制组）。"""
    info = _decay_info("simple.yml")
    params = _toy_params(info, 0, seed=17, theta_shift=0.08)
    tmc = ctpwa.toymc(info)
    ar = tmc.generate(3000, params, seed=71, mode="unweighted", batch=40000)
    wt = tmc.generate(6000, params, seed=72, mode="weighted", batch=6000)
    x_ar = _m2_pair(ar["events"], 0, 1)
    x_wt = _m2_pair(wt["events"], 0, 1)
    lo, hi = min(x_ar.min(), x_wt.min()), max(x_ar.max(), x_wt.max())
    h_ar = _norm_hist(x_ar, None, lo, hi)
    h_wt = _norm_hist(x_wt, wt["weights"].numpy(), lo, hi)
    _assert_hist_close(h_ar, h_wt, "GENBOD flat unweighted vs weighted", 0.07)


# ---------------------------------------------------------------------------
# 6) P3.2 参数化一致性：FREEPARAMS/VSPACE 与 RuntimeBuilder/analysis
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", [0, 1], ids=["FREEPARAMS", "VSPACE"])
def test_toymc_parameterization_matches_runtime_and_analysis(mode, analysis_env):
    ana, info, plan = analysis_env("with_trans.yml", mode)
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
    params_dev = params.to(_analysis_device())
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


def test_toymc_source_order_mismatch_raises():
    info = _decay_info("simple.yml")
    base = (CONFIGS_DIR / "simple.yml").read_text(encoding="utf-8")
    # 同样的粒子/链，但 Data.order 换序：source 与 evaluator 的 final_state_order 不一致
    swapped = base.replace("order: [Kp, Km, eta]", "order: [eta, Kp, Km]")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        cfg = Path(d) / "swapped.yml"
        cfg.write_text(swapped, encoding="utf-8")
        src = ctpwa._internal.GenbodPhaseSpaceSource(str(cfg))
        assert list(src.finalStateOrder) == ["eta", "Kp", "Km"]
        with pytest.raises(RuntimeError, match="final_state_order"):
            ctpwa.toymc(info, source=src)


# ---------------------------------------------------------------------------
# 7) RNG / seed 语义（ToyMC 层）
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
# 8) 兼容包装：analysis.generateMC / writeMC 与独立 ToyMC 一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", ["simple", "constraints"])
def test_analysis_generate_mc_matches_independent_toymc(case, analysis_env):
    ana, info, plan = analysis_env(f"{case}.yml", 0)
    params_cpu = _make_params(plan, seed=6, theta_shift=0.06)
    params_dev = params_cpu.to(_analysis_device())
    tmc = ctpwa.toymc(info)  # FREEPARAMS 默认 plan

    # unweighted：跨多个 source batch；同一 seed/plan/batch 下应与兼容包装一致
    n, batch = 90, 400
    res_ana = ana.generateMC(n, params_dev, seed=42, mode="unweighted", batch=batch)
    res_tmc = tmc.generate(n, params_cpu, seed=42, mode="unweighted", batch=batch)
    assert set(res_ana) == {"events", "weights", "stats"}
    assert set(res_tmc) == {"events", "weights", "stats"}
    ev_a, ev_t = res_ana["events"], res_tmc["events"]
    assert ev_a.shape == ev_t.shape == (n, 3, 4)
    if ctpwa.backend() == "cpu":
        assert torch.equal(ev_a, ev_t), "CPU 下兼容包装与独立 ToyMC 应逐事件一致"
    else:
        # GPU 默认 hybrid 档：两套 runtime 的强度可能有 ≤1e-6 的相对差，极少数
        # 临界 u 可能翻转；候选/接受 RNG 相同，故要求绝大多数事件逐事件一致
        # （若 seed/source/编排不一致，一致率会接近 0）。
        same = (ev_a == ev_t).all(dim=(1, 2)).double().mean().item()
        assert same > 0.90, f"GPU 下兼容包装与独立 ToyMC 事件一致率 {same:.4f}"
    assert torch.isfinite(ev_a).all()
    assert res_ana["weights"].numel() == 0 and res_tmc["weights"].numel() == 0

    sa, st = res_ana["stats"], res_tmc["stats"]
    for key in ("mode", "n_requested", "n_events", "n_flat", "n_genbod_trials",
                "n_accepted", "acceptance", "flat_acceptance", "truncated",
                "seed", "generator", "frame", "final_state_order", "base_weights",
                "parameterization", "n_params", "n_vector", "n_theta",
                "source_weight_max", "n_source_trials", "n_source_batches",
                "batch"):
        assert key in sa and key in st, f"stats 缺少 {key}"
    deterministic_keys = ("mode", "n_requested", "n_events", "n_accepted",
                          "seed", "generator", "frame", "final_state_order",
                          "base_weights", "parameterization", "n_params",
                          "n_vector", "n_theta", "batch", "truncated")
    for key in deterministic_keys:
        assert sa[key] == st[key], f"{case} stats[{key}]: {sa[key]} vs {st[key]}"
    events_equal = torch.equal(ev_a, ev_t)
    if ctpwa.backend() == "cpu" or events_equal:
        for key in ("n_flat", "n_genbod_trials", "acceptance",
                    "flat_acceptance", "source_weight_max", "n_source_trials",
                    "n_source_batches"):
            assert sa[key] == st[key], (
                f"{case} unweighted stats[{key}]: {sa[key]} vs {st[key]}"
            )
        assert sa["max_weight"] == pytest.approx(
            st["max_weight"], rel=_STRICT_RTOL, abs=_STRICT_ATOL)

    # weighted：事件逐事件一致；weights = intensity（CPU 精确，GPU 容差）
    res_ana_w = ana.generateMC(n, params_dev, seed=7, mode="weighted", batch=30)
    res_tmc_w = tmc.generate(n, params_cpu, seed=7, mode="weighted", batch=30)
    assert torch.equal(res_ana_w["events"], res_tmc_w["events"])
    rtol = 1e-12 if ctpwa.backend() == "cpu" else 1e-5
    atol = 1e-12 if ctpwa.backend() == "cpu" else 1e-7
    torch.testing.assert_close(res_ana_w["weights"], res_tmc_w["weights"],
                               rtol=rtol, atol=atol)
    assert res_ana_w["stats"]["n_source_batches"] == 3
    assert res_ana_w["stats"]["parameterization"] == "FREEPARAMS"
    assert res_ana_w["stats"]["max_weight"] == pytest.approx(
        res_tmc_w["stats"]["max_weight"], rel=_INT_RTOL, abs=_INT_ATOL)

    # 兼容包装仍保留旧 stats 键
    for key in ("mode", "n_requested", "n_events", "n_flat", "n_genbod_trials",
                "n_accepted", "acceptance", "flat_acceptance", "max_weight",
                "truncated", "seed"):
        assert key in res_ana_w["stats"]


def test_write_mc_outputs_compatible_with_old_analysis_write(tmp_path, analysis_env):
    ana, info, plan = analysis_env("simple.yml", 0)
    params_cpu = _make_params(plan, seed=8)
    params_dev = params_cpu.to(_analysis_device())
    res = ana.generateMC(30, params_dev, seed=9, mode="unweighted", batch=1000)
    ev = res["events"]
    tmc = ctpwa.toymc(info)
    cfg = str(CONFIGS_DIR / "simple.yml")

    # DAT：三种入口内容一致
    p_ana = tmp_path / "ana.dat"
    p_tmc = tmp_path / "tmc.dat"
    p_mod = tmp_path / "mod.dat"
    p_row = tmp_path / "row.dat"
    ana.writeMC(ev, str(p_ana))
    tmc.write(ev, str(p_tmc))
    ctpwa._internal.writeMC(cfg, ev, str(p_mod))
    ctpwa._internal.writeMC(info, ev, str(p_row))
    raws = []
    for p in (p_ana, p_tmc, p_mod, p_row):
        raw = np.loadtxt(p).reshape(-1, 3, 4)
        raws.append(raw)
        np.testing.assert_allclose(raw, ev.numpy(), atol=1e-15, rtol=0)
    for raw in raws[1:]:
        np.testing.assert_array_equal(raw, raws[0])
    assert p_ana.read_text() == p_tmc.read_text() == p_mod.read_text() == p_row.read_text()

    # DAT + weights 报错（旧行为保留）
    w = torch.linspace(1.0, 2.0, 30, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="DAT output does not support"):
        ana.writeMC(ev, str(tmp_path / "bad.dat"), w)

    # ROOT：旧 analysis.writeMC / ToyMC.write / 模块 writeMC 输出分支与权重一致
    uproot = pytest.importorskip("uproot")
    prior = tmp_path / "root_ana.root"
    proot = tmp_path / "root_tmc.root"
    pmodr = tmp_path / "root_mod.root"
    ana.writeMC(ev, str(prior), w)
    tmc.write(ev, str(proot), w)
    ctpwa._internal.writeMC(cfg, ev, str(pmodr), w)
    ref = None
    for p in (prior, proot, pmodr):
        with uproot.open(str(p)) as f:
            tree = f["mc"]
            assert tree.num_entries == 30
            assert {"Kp", "Km", "eta", "weight"} <= set(tree.keys())
            payload = {
                "weight": np.asarray(tree["weight"].array(), dtype=np.float64),
            }
            for a, name in enumerate(FINAL_STATE_ORDER):
                arr = tree[name].array()
                payload[name] = np.stack([
                    np.asarray(arr["fE"], dtype=np.float64),
                    np.asarray(arr["fP"]["fX"], dtype=np.float64),
                    np.asarray(arr["fP"]["fY"], dtype=np.float64),
                    np.asarray(arr["fP"]["fZ"], dtype=np.float64),
                ], axis=1)
                np.testing.assert_allclose(payload[name], ev[:, a, :].numpy(),
                                           atol=1e-12, rtol=0)
            np.testing.assert_allclose(payload["weight"], w.numpy(), atol=1e-15, rtol=0)
            if ref is None:
                ref = payload
            else:
                for k in ref:
                    np.testing.assert_allclose(payload[k], ref[k], atol=1e-12, rtol=0)

    # 无权重 ROOT 不写 weight 分支（旧行为保留）
    p_now = tmp_path / "root_now.root"
    ana.writeMC(ev, str(p_now))
    with uproot.open(str(p_now)) as f:
        assert "weight" not in set(f["mc"].keys())


def test_toymc_constructor_forms_and_generate_options(tmp_path):
    """构造形式（DecayInfo/config path/spec RuntimeSpec/plan=None）与 generate 选项
    （max_weight / max_trials / batch）契约。"""
    cfg = str(CONFIGS_DIR / "simple.yml")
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


def test_toymc_intensity_input_forms_and_params_device():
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
    I_dev = tmc.intensity(ev, params.to(_analysis_device()))
    torch.testing.assert_close(I_dev, I_t, rtol=1e-12, atol=1e-12)
    # 非 CPU momenta 显式报错（若当前构建有 CUDA，可用 cuda 张量验证）
    if ctpwa.backend() == "cuda":
        with pytest.raises(RuntimeError):
            tmc.intensity(ev.cuda(), params)
