#!/usr/bin/env python3
"""M1 Phase 0 (P0.6): large-sample / representative benchmark baseline (not a pytest test).

Records, for representative configs:
  * event counts per sample (data / phsp / phsp_truth / bkg), nAmp, nPolar, nSL;
  * model dimensions and the current runtime amplitude-kernel launch estimate
    (formula taken from src/amplitude/AmpGen.cu; see caveat below);
  * initialization time, NLL / autograd-gradient / Hessian / fit-fraction /
    writeResult timings (median over repeats);
  * peak host RSS (delta over a torch+ctpwa baseline; one child process per
    config so configs do not share memory) and, on CUDA builds, peak allocated
    GPU bytes (torch.cuda.max_memory_allocated) plus DeviceManager snapshot;
  * DeviceManager estimateMemory/checkCapacity output for the same dimensions.

Caveats (also written to doc/architecture-m1-baseline.md):
  * On the CPU backend the "kernels" are host loops; CUDA launch config is
    compile-time / per-cas in AmpGen.cu and not exposed via the Python API.
    `amp_kernel_launch_estimate` derives grid/block/pol-mode from the published
    source formula for the free blocks that Python exposes (getFreeBlockInfo);
    it must be confirmed on a GPU host with the profiler before being treated
    as a CUDA baseline.
  * CPU timing/RSS baselines are machine- and load-dependent; compare only on
    the same host/environment.
  * This script is intentionally NOT named test_*.py and is not collected by
    pytest; run it manually (it takes ~10-20 s on CPU for the default configs).

Usage:
    python tests/baselines/benchmark_baseline.py
    python tests/baselines/benchmark_baseline.py --configs simple,eff2 --repeats 7
    python tests/baselines/benchmark_baseline.py --quick
    python tests/baselines/benchmark_baseline.py --include-heavy   # adds slow configs
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = ROOT / "tests"
CONFIGS_DIR = TESTS_DIR / "configs"
DATA_DIR = TESTS_DIR / "data"
DEFAULT_OUT_DIR = TESTS_DIR / "baselines"

DEFAULT_CONFIGS = ["simple", "with_trans", "eff2", "ident4"]
HEAVY_CONFIGS = ["with_deep_trans", "trans_multi_step", "trans_multi", "no_trans"]
SEED = 20240917


def _ensure_paths():
    for p in (str(ROOT), str(TESTS_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _quiet_call(fn):
    """Silence C++ fd-level stdout/stderr during ctpwa calls."""
    with open(os.devnull, "w") as devnull:
        old_out, old_err = os.dup(1), os.dup(2)
        try:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            return fn()
        finally:
            os.dup2(old_out, 1)
            os.dup2(old_err, 2)
            os.close(old_out)
            os.close(old_err)


def _rss_mb() -> float:
    # Linux ru_maxrss is KiB; macOS is bytes.  This baseline is Linux-oriented.
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


def _event_counts(cfg_path: Path):
    """Count events per Data sample from .dat files referenced by the config."""
    text = cfg_path.read_text(encoding="utf-8")
    m = re.search(r"order:\s*\[([^\]]*)\]", text)
    n_final = len([x for x in m.group(1).split(",") if x.strip()]) if m else 0
    counts = {}
    for key in ("phsp", "phsp_truth", "data", "bkg"):
        mm = re.search(
            rf"^\s*{key}\s*:\s*\[\s*dat\s*,\s*\"([^\"]+)\"\s*\]", text, flags=re.M
        )
        if not mm:
            counts[key] = None
            continue
        raw = Path(mm.group(1))
        cand = raw if raw.is_absolute() else (TESTS_DIR / raw)
        if not cand.exists():
            cand = DATA_DIR / raw.name
        if cand.exists() and n_final > 0:
            n_lines = sum(1 for line in cand.read_text(encoding="utf-8").splitlines() if line.strip())
            counts[key] = n_lines // n_final
        else:
            counts[key] = None
    counts["n_final"] = n_final
    counts["total"] = sum(v for k, v in counts.items() if k != "n_final" and v is not None)
    return counts


def _pol_mode_name(n_polar: int) -> str:
    """Mirror polMode() auto dispatch in src/amplitude/AmpGen.cu."""
    if n_polar <= 256:
        return "A256"
    if n_polar <= 512:
        return "A512"
    if n_polar <= 1024:
        return "A1024"
    return "B16"


def _amp_launch_estimate(ana, blocks=None):
    """Derive amplitude-kernel launch estimate from exposed free blocks.

    In AmpGen.cu: blockDim=256; gridDim=ceil(nSLCombs*nEvents/256); polMode auto
    selects A256/A512/A1024/B16 from nPolar.  This is a *derived estimate* from
    the source formula for the free blocks exposed by Python; full per-cas
    launch list requires C++/profiler instrumentation on a GPU host.
    """
    if blocks is None:
        blocks = ana.getFreeBlockInfo()
    per_block = []
    for b in blocks:
        nsl = int(b.get("nSL", 0))
        nev = int(b.get("nEv", 0))
        npol = int(b.get("nPolar", 0))
        grid = (nsl * nev + 255) // 256 if nsl > 0 and nev > 0 else 0
        per_block.append(
            {
                "cas_idx": int(b.get("cas_idx", -1)),
                "site": int(b.get("site", -1)),
                "nSL": nsl,
                "nEv": nev,
                "nPolar": npol,
                "nSigma": int(b.get("nSigma", 1)),
                "gridDim": grid,
                "blockDim": 256,
                "pol_mode": _pol_mode_name(npol),
            }
        )
    return {
        "derived_from_source": "src/amplitude/AmpGen.cu (blockDim=256, gridDim=ceil(nSL*nEv/256), polMode auto)",
        "python_exposes_only_free_blocks": True,
        "note": (
            "CPU backend: amplitude kernels are host loops, no CUDA launch is executed. "
            "On a GPU host, confirm the full per-cas launch list with a profiler."
        ),
        "per_free_block": per_block,
    }


def _make_params(ana, device):
    import torch

    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    p = torch.zeros(2 * nv + nt, dtype=torch.float64)
    p[0] = 1.0
    g = torch.Generator().manual_seed(SEED)
    if nv > 1:
        p[1:nv] = torch.rand(nv - 1, generator=g) * 0.4
        p[nv + 1 : 2 * nv] = (torch.rand(nv - 1, generator=g) - 0.5) * 0.4
    if nt:
        p[2 * nv :] = ana.getFreeResParams()[0].double()
    return p.to(device)


def _median_ms(fn, repeats: int, warmup: int = 1):
    """Return (median_ms, min_ms, all_ms) after warmup calls."""
    for _ in range(warmup):
        fn()
    vals = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vals.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": float(statistics.median(vals)),
        "min_ms": float(min(vals)),
        "mean_ms": float(statistics.fmean(vals)),
        "samples_ms": [float(v) for v in vals],
        "repeats": int(repeats),
        "warmup": int(warmup),
    }


def benchmark_single(name: str, repeats: int, hessian_repeats: int):
    """Benchmark one config in the current process; returns a JSON-able dict."""
    _ensure_paths()
    os.chdir(TESTS_DIR)
    import torch
    import ctpwa

    cfg_path = CONFIGS_DIR / f"{name}.yml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing config: {cfg_path}")

    backend = ctpwa.backend()
    dev = torch.device("cuda:0") if backend == "cuda" else torch.device("cpu")
    dm = ctpwa.devicemanager()
    dm.detect()
    n_devices = int(dm.numDevices())
    cuda_active = bool(backend == "cuda" and torch.cuda.is_available())
    if cuda_active:
        torch.cuda.reset_peak_memory_stats()

    rss_baseline = _rss_mb()
    t0 = time.perf_counter()
    ana = _quiet_call(lambda: ctpwa.analysis(str(cfg_path), 0))
    init_ms = (time.perf_counter() - t0) * 1000.0
    rss_after_init = _rss_mb()
    try:
        params = _make_params(ana, dev)
        nv, nt = ana.getNVector(), ana.getNFreeTheta()
        sl_vectors = [int(x) for x in ana.getSLVectors().tolist()]
        n_amp = len(ana.getAmplitudeNames())
        n_polar = int(ana.getNPolarizations())
        counts = _event_counts(cfg_path)
        blocks = ana.getFreeBlockInfo()
        free_block_slots_initial = [list(b.get("slot_names", [])) for b in blocks]
        n_sigma_max = max((int(b.get("nSigma", 1)) for b in blocks), default=None)

        # --- timings ------------------------------------------------------
        nll_timing = _median_ms(lambda: ana.getNLL(params), repeats=repeats, warmup=1)

        def grad_fn():
            p = params.detach().clone().requires_grad_(True)
            loss = ana.getNLL(p)
            return torch.autograd.grad(loss, p)[0]

        grad_timing = _median_ms(grad_fn, repeats=max(2, repeats), warmup=1)

        hessian_holder = {}

        def hess_fn():
            H = ana.getHessian(params)
            hessian_holder["H"] = H.detach()
            return H

        hessian_timing = _median_ms(hess_fn, repeats=hessian_repeats, warmup=1)
        H = hessian_holder.get("H")

        ff_timing = None
        ff_shape = None
        if counts.get("phsp_truth") is not None:
            cpl_dtype = (
                torch.complex128 if ctpwa.build_info()["complex_bytes"] == 16 else torch.complex64
            )
            cpl = torch.complex(params[:nv], params[nv : 2 * nv]).to(dtype=cpl_dtype).to(dev).contiguous()

            def ff_fn():
                return ana.getFitFractions(cpl, H if H is not None else torch.Tensor())

            ff_timing = _median_ms(ff_fn, repeats=2, warmup=1)
            ff_shape = [int(x) for x in _quiet_call(ff_fn).shape]

        write_result_timing = None
        with tempfile.TemporaryDirectory() as td:
            out_root = str(Path(td) / f"{name}_bench.root")

            def wr_fn():
                ana.writeResult(params, out_root, 0, [], H if H is not None else None)

            write_result_timing = _median_ms(wr_fn, repeats=1, warmup=0)

        rss_peak = _rss_mb()
        cuda_peak = None
        if cuda_active:
            cuda_peak = int(torch.cuda.max_memory_allocated())
        # Diagnostics: getFreeBlockInfo() can grow after the first forward on
        # trans-linked duplicate-resonance models (known baseline observation,
        # see doc/architecture-m1-baseline.md); the launch estimate above uses
        # the pre-forward block list.
        free_block_slots_after_fit = [
            list(b.get("slot_names", [])) for b in ana.getFreeBlockInfo()
        ]

        # --- memory pre-check / estimate ----------------------------------
        n_events_total = counts.get("total") or 0
        has_bkg = bool(counts.get("bkg"))
        dm_args = {
            "n_events": n_events_total,
            "n_amps": n_amp,
            "n_pol": n_polar,
            "n_sl": len(sl_vectors),
            "n_part": counts.get("n_final", 0),
            "has_bkg": has_bkg,
        }
        try:
            est_gpu, est_other = dm.estimateMemory(
                n_events_total, n_amp, n_polar, len(sl_vectors), counts.get("n_final", 0), has_bkg
            )
            estimate = {
                "args": dm_args,
                "total_bytes_gpu": float(est_gpu),
                "total_bytes_other": float(est_other),
            }
        except Exception as exc:  # noqa: BLE001
            estimate = {"args": dm_args, "error": f"{type(exc).__name__}: {exc}"}

        try:
            cap_status, cap_dev, cap_buf, cap_need, cap_avail = dm.checkCapacity(
                [n_events_total], n_amp, n_polar, len(sl_vectors), counts.get("n_final", 0), has_bkg
            )
            capacity = {
                "overall": int(cap_status),
                "failing_device": int(cap_dev),
                "failing_buffer": str(cap_buf),
                "required_bytes": float(cap_need),
                "available_bytes": float(cap_avail),
            }
        except Exception as exc:  # noqa: BLE001
            capacity = {"error": f"{type(exc).__name__}: {exc}"}

        return {
            "config": f"tests/configs/{name}.yml",
            "event_counts": counts,
            "model": {
                "n_amplitudes": int(n_amp),
                "n_polarizations": int(n_polar),
                "n_vector": int(nv),
                "n_free_theta": int(nt),
                "n_params": int(ana.getNParams()),
                "sl_vectors": sl_vectors,
                "n_sl_groups": len(sl_vectors),
                "n_sigma_max_from_free_blocks": n_sigma_max,
            },
            "amplitude_kernel_launch_estimate": _amp_launch_estimate(ana, blocks=blocks),
            "free_block_slots_initial": free_block_slots_initial,
            "free_block_slots_after_fit": free_block_slots_after_fit,
            "estimate_memory": estimate,
            "check_capacity": capacity,
            "timings_ms": {
                "init": float(init_ms),
                "nll": nll_timing,
                "grad": grad_timing,
                "hessian": hessian_timing,
                "fit_fractions": ff_timing,
                "write_result": write_result_timing,
            },
            "shapes": {
                "hessian": [int(x) for x in H.shape] if H is not None else None,
                "fit_fractions": ff_shape,
            },
            "values": {
                "nll": float(_quiet_call(lambda: ana.getNLL(params))),
                "grad_l2_norm": float(torch.linalg.vector_norm(grad_fn())),
            },
            "memory": {
                "rss_baseline_mb": float(rss_baseline),
                "rss_after_init_mb": float(rss_after_init),
                "rss_peak_mb": float(rss_peak),
                "rss_delta_peak_mb": float(rss_peak - rss_baseline),
                "cuda_peak_allocated_bytes": cuda_peak,
                "note": (
                    "RSS includes the Python/torch/ROOT process baseline; compare deltas "
                    "and absolute values only across identical environments."
                ),
            },
        }
    finally:
        ana.release()


def _run_child(name: str, repeats: int, hessian_repeats: int):
    """Run one config in an isolated child process and return its result dict."""
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "result.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single",
            name,
            "--repeats",
            str(repeats),
            "--hessian-repeats",
            str(hessian_repeats),
            "--out-json",
            str(out_json),
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"benchmark child for {name} failed (rc={proc.returncode}):\n"
                f"stdout tail:\n{proc.stdout[-2000:]}\nstderr tail:\n{proc.stderr[-3000:]}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", default="", help="comma-separated config names")
    parser.add_argument("--include-heavy", action="store_true", help="add slow configs to the default set")
    parser.add_argument("--repeats", type=int, default=5, help="NLL/grad timing repeats (default 5)")
    parser.add_argument("--hessian-repeats", type=int, default=3, help="Hessian timing repeats (default 3)")
    parser.add_argument("--quick", action="store_true", help="short run: simple+eff2, repeats=2/1")
    parser.add_argument("--out", default="", help="output JSON path")
    parser.add_argument("--single", default="", help=argparse.SUPPRESS)
    parser.add_argument("--out-json", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    _ensure_paths()
    if args.single:
        result = benchmark_single(args.single, args.repeats, args.hessian_repeats)
        Path(args.out_json).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0

    configs = list(DEFAULT_CONFIGS)
    if args.include_heavy:
        configs += [c for c in HEAVY_CONFIGS if c not in configs]
    if args.quick:
        configs = ["simple", "eff2"]
        args.repeats = min(args.repeats, 2)
        args.hessian_repeats = 1
    if args.configs:
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if not (CONFIGS_DIR / f"{c}.yml").exists()]
    if unknown:
        print(f"[bench] ERROR: unknown configs: {unknown}", file=sys.stderr)
        return 2

    import ctpwa
    import torch

    backend = ctpwa.backend()
    out_path = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"benchmark_baseline_{backend}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    for i, name in enumerate(configs, 1):
        t0 = time.perf_counter()
        print(f"[bench] [{i}/{len(configs)}] {name} ...", file=sys.stderr)
        try:
            results[name] = _run_child(name, args.repeats, args.hessian_repeats)
        except Exception as exc:  # noqa: BLE001
            results[name] = {"config": f"tests/configs/{name}.yml", "error": str(exc)[:1500]}
        print(f"[bench] [{i}/{len(configs)}] {name}: {time.perf_counter() - t0:.2f}s", file=sys.stderr)

    dm = ctpwa.devicemanager()
    dm.detect()
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
        "torch_num_threads": int(torch.get_num_threads()),
        "devices": {
            "num_devices": int(dm.numDevices()),
            "names": [str(dm.deviceName(i)) for i in range(dm.numDevices())],
            "compute_capability": [list(dm.deviceComputeCapability(i)) for i in range(dm.numDevices())],
            "memory_total": [int(dm.deviceMemoryTotal(i)) for i in range(dm.numDevices())],
            "memory_free": [int(dm.deviceMemoryFree(i)) for i in range(dm.numDevices())],
        },
    }
    payload = {
        "schema_version": 1,
        "benchmark": "phase0-m1-baseline",
        "captured_at_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": backend,
        "build_info": ctpwa.build_info(),
        "environment": env,
        "method": {
            "configs": configs,
            "configs_default": DEFAULT_CONFIGS,
            "configs_heavy": HEAVY_CONFIGS,
            "repeats_nll": args.repeats,
            "repeats_grad": max(2, args.repeats),
            "repeats_hessian": args.hessian_repeats,
            "params_seed": SEED,
            "single_process_per_config": True,
            "note": (
                "CPU baseline is machine/load-dependent. One child process per config "
                "isolates RSS/timing; GPU launch config needs a GPU host + profiler."
            ),
        },
        "multi_gpu_boundary": {
            "num_devices": int(dm.numDevices()),
            "backend": backend,
            "gpu_path_tested": bool(backend == "cuda"),
            "multi_gpu_tested": bool(backend == "cuda" and dm.numDevices() > 1),
            "note": (
                "Only single-device CPU pseudo-device verified in this environment. "
                "Multi-GPU must be run on a real multi-card host; do not claim multi-GPU coverage from this file."
                if backend != "cuda" else
                "CUDA backend: single-GPU small-sample benchmark (num_devices="
                f"{int(dm.numDevices())}); this is NOT a large-sample performance baseline "
                "and NOT a multi-GPU gate. Multi-GPU must be run on a real multi-card host; "
                "do not claim multi-GPU coverage from this file."
            ),
        },
        "configs": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[bench] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
