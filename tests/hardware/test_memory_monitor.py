"""硬件门禁（hardware/large_mem/perf）：40GB 级显存监控 + writeResult 峰值增量门禁。

背景（迁移自 ``tests/test_memory_monitor.py``）：A100-40GB 上真实分析（phsp 518 万 ×
29 波）``writeResult`` 时显存从 27GB 突涨到 35GB 后 OOM——根因是驻留模式整表
double upcast + computeResults 内部整段临时（各 ~7GB）。已改按批处理（峰值 ~批内
0.3GB）。本测试把"writeResult 显存突然放大"变成可回归门禁：

  1. 构造足够大的 phsp（默认按卡容量自适应让稳态驻留 ~20%；40GB 卡约 400 万事件 ×
     6 波），若未来退回整表物化，writeResult 峰值增量会再次 ~1.5× 常驻 → 断言红；
  2. 分阶段采样（ctor / getNLL / Hessian / writeResult 峰值）并打印表格；
  3. 硬性门禁：全程峰值不超卡显存 ``MAX_PEAK_FRAC``；writeResult 峰值增量
     ≤ 常驻 ``WRITE_DELTA_FRAC``；常驻 < ``MAX_STEADY_FRAC``。

环境/阈值环境化（默认值即原 40GB 卡门禁语义）：
  * ``CTPWA_MEMMON_MIN_GB``（默认 39.0）：卡总显存低于此值显式 skip；
  * ``MEMMON_PHSP_MULT``：显式覆盖 phsp 放大倍数（原测试已有）；
  * ``CTPWA_MEMMON_MAX_STEADY_FRAC``（默认 0.85）；
  * ``CTPWA_MEMMON_WRITE_DELTA_FRAC``（默认 0.30）；
  * ``CTPWA_MEMMON_MAX_PEAK_FRAC``（默认 0.90）；
  * ``CTPWA_MEMMON_DIR``：产物目录（默认 ``build/test-artifacts/memmon``，不再写
    ``tests/outputs/``）。

实现：ctpwa 用裸 cudaMalloc（不经 torch caching allocator），torch 侧 mem_get_info
看不到；writeResult 是长时间持 GIL 的 C++ 调用 → 用独立 nvidia-smi 子进程采样
（不受 GIL 影响）。

所需环境：>=40GB 级 CUDA GPU（``large_mem`` marker 由根 conftest 自动 skip 条件；
纯 CPU 构建/显存不足不会假跑）。耗时分钟级 → 不进默认的 debug/functional/scenarios 三层。
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import pytest
import torch

import ctpwa
from support import artifacts
from support.params import make_params
from support.paths import ARTIFACTS_DIR, DATA_DIR

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.large_mem,
    pytest.mark.perf,
    pytest.mark.slow,
]

#: 门禁默认阈值（可用 env 覆写；数值保持原 40GB A100 回归语义）。
_DEFAULT_MIN_GPU_GB = 39.0
_DEFAULT_MAX_STEADY_FRAC = 0.85
_DEFAULT_WRITE_DELTA_FRAC = 0.30
_DEFAULT_MAX_PEAK_FRAC = 0.90
_BASE_PHSP_EVENTS = 10000
#: 原注释：实测驻留 ~1.9 KB/事件；自适应倍数让稳态驻留约 20% 卡容量。
_BYTES_PER_EVENT_EST = 1900


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return float(default)
    try:
        val = float(raw)
    except ValueError:
        raise AssertionError(f"环境变量 {name}={raw!r} 不是合法浮点数") from None
    assert val > 0, f"环境变量 {name}={val!r} 必须为正"
    return val


def _phsp_mult() -> int:
    """放大倍数：test_phsp.dat = 1e4 事件。按卡容量自适应（默认稳态驻留 ~20%）。

    ``MEMMON_PHSP_MULT`` 可显式覆盖；固定 400 倍（4e6 事件）是按 40GB 卡写的：
    8GB 卡上光 ctor/getNLL 就会顶满，所以默认按当前卡总显存自适应。
    """
    env = os.environ.get("MEMMON_PHSP_MULT")
    if env:
        return max(1, int(env))
    try:
        _, total = torch.cuda.mem_get_info(0)
    except Exception:  # noqa: BLE001 - 无卡时夹具已被 marker skip，这里只取保守默认
        return 400
    return int(max(40, min(1000, 0.20 * total / (_BASE_PHSP_EVENTS * _BYTES_PER_EVENT_EST))))


def _output_dir() -> Path:
    raw = os.environ.get("CTPWA_MEMMON_DIR")
    return Path(raw) if raw else (ARTIFACTS_DIR / "memmon")


def _used_mib() -> float:
    """当前主卡已用显存 (MiB)。"""
    free, total = torch.cuda.mem_get_info(0)
    return (total - free) / 1048576.0


def _nvsmi_used_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return int(out.stdout.split()[0])
    except Exception:  # noqa: BLE001
        return None


def _gen_phsp(path: Path, base_path: Path, mult: int) -> None:
    """放大 phsp：重复 test_phsp.dat（运动学合法，重复事件对显存测试无害）。"""
    expected = base_path.stat().st_size * mult
    if path.exists() and path.stat().st_size == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = base_path.read_bytes()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        for _ in range(mult):
            f.write(data)
    tmp.replace(path)


def _write_config(phsp_path: Path, config_path: Path) -> Path:
    """5 波 [1-]（2 波 free）config：data/bkg 用绝对路径，phsp 指放大文件。"""
    data_dat = DATA_DIR / "test_data.dat"
    bkg_dat = DATA_DIR / "test_sideband.dat"
    cfg = f"""Particles:
  Jpsi: {{J: 1, P: -1, mass: 3.0969, tex: ['J/\\\\psi']}}
  eta:  {{J: 0, P: -1, mass: 0.5478, tex: ['\\\\eta']}}
  Kp:   {{J: 0, P: -1, mass: 0.4937, tex: ['K^{{+}}']}}
  Km:   {{J: 0, P: -1, mass: 0.4937, tex: ['K^{{-}}']}}

Data:
  order: [Kp, Km, eta]
  data: [dat, "{data_dat}"]
  phsp: [dat, "{phsp_path}"]
  bkg:  [dat, "{bkg_dat}"]

DecayChains:
  chain1:
    decay:
      - Jpsi: [eta, R_KK]
      - R_KK: [Kp, Km]
    R_KK:
      - [J: 1, P: -1]: [r1, r2, r3, r4, r5]
    legend: [R_KK, " ", eta]

Resonances:
  r1: {{J: 1, P: -1, model: BWR, parameters: [1.02, 0.0045], free: [0, 1], tex: ["r1"]}}
  r2: {{J: 1, P: -1, model: BWR, parameters: [1.66, 0.125], free: [0, 1], tex: ["r2"]}}
  r3: {{J: 1, P: -1, model: BWR, parameters: [1.72, 0.25], tex: ["r3"]}}
  r4: {{J: 1, P: -1, model: BWR, parameters: [1.95, 0.30], tex: ["r4"]}}
  r5: {{J: 1, P: -1, model: BWR, parameters: [2.20, 0.35], tex: ["r5"]}}
"""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(cfg, encoding="utf-8")
    return config_path


class _PeakMonitor:
    """nvidia-smi 子进程轮询：抓 writeResult 等持 GIL 调用的显存峰值。"""

    def __init__(self):
        self.peak = None
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            v = _nvsmi_used_mib()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            time.sleep(0.02)

    def __enter__(self):
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=2)


def _mem_row(stage: str, used_mib, peak_mib=None, dt=None):
    extra = f" | 峰值 {peak_mib:.0f}" if peak_mib else ""
    extra += f" | Δ {dt:+.0f}" if dt is not None else ""
    print(f"  [MEM] {stage:28s} used={used_mib:8.1f} MiB{extra}", flush=True)


@pytest.fixture(scope="module")
def memmon_env():
    """放大 phsp + config；产物写在 ``build/test-artifacts/memmon``（或 CTPWA_MEMMON_DIR）。"""
    mult = _phsp_mult()
    n_phsp = _BASE_PHSP_EVENTS * mult
    out_dir = _output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_phsp = DATA_DIR / "test_phsp.dat"
    assert base_phsp.exists(), f"缺少基础 phsp 文件 {base_phsp}"
    phsp = out_dir / f"mem_phsp_{n_phsp // 1000}k.dat"
    _gen_phsp(phsp, base_phsp, mult)
    cfg = _write_config(phsp, out_dir / "memmon.yml")
    return {
        "cfg": str(cfg),
        "phsp": str(phsp),
        "n_phsp": int(n_phsp),
        "mult": int(mult),
        "out_dir": out_dir,
        "out_root": str(out_dir / "memmon_result.root"),
    }


def test_memory_monitor(memmon_env):
    """40GB 级显存门禁：writeResult 峰值增量 ≤ 常驻 30%，全程峰值 < 卡容量 90%。"""
    min_gpu_gb = _env_float("CTPWA_MEMMON_MIN_GB", _DEFAULT_MIN_GPU_GB)
    max_steady_frac = _env_float("CTPWA_MEMMON_MAX_STEADY_FRAC", _DEFAULT_MAX_STEADY_FRAC)
    write_delta_frac = _env_float("CTPWA_MEMMON_WRITE_DELTA_FRAC", _DEFAULT_WRITE_DELTA_FRAC)
    max_peak_frac = _env_float("CTPWA_MEMMON_MAX_PEAK_FRAC", _DEFAULT_MAX_PEAK_FRAC)

    if not torch.cuda.is_available():
        pytest.skip("large_mem: CUDA 不可用")
    _, total_bytes = torch.cuda.mem_get_info(0)
    total_mib = total_bytes / 1048576.0
    total_gb = total_bytes / 1024**3
    if total_gb < min_gpu_gb:
        pytest.skip(
            f"large_mem: GPU 总显存 {total_gb:.1f} GB < CTPWA_MEMMON_MIN_GB={min_gpu_gb:g} GB"
        )
    cfg = memmon_env["cfg"]
    n_phsp = memmon_env["n_phsp"]
    mult = memmon_env["mult"]
    out_root = memmon_env["out_root"]
    artifacts.set_context(
        config=cfg,
        n_phsp=n_phsp,
        phsp_mult=mult,
        gpu_total_gb=round(total_gb, 2),
        min_gpu_gb=min_gpu_gb,
        thresholds={
            "max_steady_frac": max_steady_frac,
            "write_delta_frac": write_delta_frac,
            "max_peak_frac": max_peak_frac,
        },
        out_root=out_root,
    )
    print(f"\n  [MEM] 规模: phsp={n_phsp} 事件 (x{mult}), 6 波, pol=3", flush=True)
    print(
        f"  [MEM] 阈值: steady<{max_steady_frac:.2f}, writeΔ≤{write_delta_frac:.2f}, "
        f"peak<{max_peak_frac:.2f} of {total_mib:.0f} MiB",
        flush=True,
    )

    ana = None
    try:
        # 阶段 0: ctor
        t0 = time.time()
        ana = ctpwa.analysis(cfg)
        u0 = _used_mib()
        _mem_row("ctor 后", u0, dt=u0)
        params = make_params(ana, torch.device("cuda:0"))

        # 阶段 1: getNLL（free-θ 含 reComputeAmps + dF 常驻分配）
        _ = float(ana.getNLL(params))
        torch.cuda.synchronize()
        u1 = _used_mib()
        _mem_row("getNLL 后", u1, dt=u1 - u0)

        # 阶段 2: Hessian（临时应在调用后释放; 只记信息）
        _ = ana.getHessian(params.detach())
        torch.cuda.synchronize()
        u2 = _used_mib()
        _mem_row("getHessian 后", u2, dt=u2 - u1)

        # 硬性门禁 1: 常驻总量必须远小于卡显存（否则后续无意义）
        steady = max(u0, u1)
        assert steady < max_steady_frac * total_mib, (
            f"常驻显存 {steady:.0f} MiB 已超卡容量 {max_steady_frac:.0%} "
            f"({total_mib:.0f} MiB) | config={cfg} n_phsp={n_phsp}"
        )

        # 阶段 3: writeResult 峰值（独立进程采样）
        u_before = _used_mib()
        if os.path.exists(out_root):
            os.remove(out_root)
        with _PeakMonitor() as mon:
            ana.writeResult(params, out_root, 0)
        peak_wr = mon.peak if mon.peak is not None else _used_mib()
        _mem_row("writeResult 峰值", peak_wr, dt=peak_wr - u_before)

        # 硬性门禁 2: writeResult 峰值增量 ≤ 常驻 WRITE_DELTA_FRAC（批模式实测 ~6%；
        # 若退回整表 double upcast + 整段临时，增量 ~0.43-0.6 → 红；阈值留足批抖动余量）
        rel_delta = (peak_wr - u_before) / max(steady, 1.0)
        assert rel_delta <= write_delta_frac, (
            f"writeResult 显存突增 {rel_delta * 100:.0f}% (u_before={u_before:.0f} "
            f"→ peak={peak_wr:.0f} MiB; 阈值 ≤{write_delta_frac:.0%}) —— "
            f"疑似退回整表物化/大临时分配 | config={cfg} n_phsp={n_phsp}"
        )
        # 硬性门禁 3: 全程峰值不超 MAX_PEAK_FRAC
        assert peak_wr < max_peak_frac * total_mib, (
            f"writeResult 峰值 {peak_wr:.0f} MiB 超过卡容量 "
            f"{max_peak_frac:.0%} ({total_mib:.0f} MiB) | config={cfg} n_phsp={n_phsp}"
        )
        print(
            f"  [MEM] 通过: writeResult 增量 {rel_delta * 100:.1f}% ≤ "
            f"{write_delta_frac * 100:.0f}%, 峰值 {peak_wr:.0f}/{total_mib:.0f} MiB",
            flush=True,
        )
    finally:
        if ana is not None:
            try:
                ana.release()
            except Exception:  # noqa: BLE001 - teardown 不掩盖原失败
                pass
