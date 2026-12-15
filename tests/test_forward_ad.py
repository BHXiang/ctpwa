"""Forward AD（CTPWA_AD 默认开启）与 Custom 参数上限的回归。

- Flatte / GS / Flatte 4ch / nested_free：默认（AD）与 CTPWA_AD=0（字节码）
  的 NLL/梯度对拍。CTPWA_AD 是 addBlock 的 static，必须用子进程切。
- Custom：P=32 可用、P=33 拒绝、P=32 梯度 FD、P=17 Hessian 显式报错。
"""

import json
import math
import os
import subprocess
import sys

import pytest
import torch

import ctpwa
from conftest import CONFIGS_DIR, TESTS_DIR

AD_CONFIGS = ["flatte.yml", "gs.yml", "flatte4.yml", "nested_free.yml"]

_CHILD = r"""
import json, torch, ctpwa
ana = ctpwa.analysis({cfg!r})
nv, nt = ana.getNVector(), ana.getNFreeTheta()
dev = torch.device("cuda:0" if ctpwa.backend() == "cuda" else "cpu")
p = torch.zeros(2*nv + nt, dtype=torch.float64, device=dev); p[0] = 1.0
if nt:
    p[2*nv:] = ana.getFreeResParams()[0].to(dev, torch.float64)
nll = ana.getNLL(p)
pr = p.clone().requires_grad_(True)
g = torch.autograd.grad(ana.getNLL(pr), pr)[0]
print(json.dumps({{"nll": float(nll), "grad": g.detach().cpu().tolist()}}))
"""


def _run(config, ad_on):
    env = dict(os.environ)
    env.pop("CTPWA_AD", None)
    if not ad_on:
        env["CTPWA_AD"] = "0"
    cfg = str(CONFIGS_DIR / config)
    r = subprocess.run([sys.executable, "-c", _CHILD.format(cfg=cfg)],
                       cwd=str(TESTS_DIR), env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"{config}: {r.stderr[-1200:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def _assert_close(a, b, nll_tol=1e-10, grad_tol=1e-9):
    dn = abs(a["nll"] - b["nll"]) / max(1.0, abs(a["nll"]))
    assert dn < nll_tol, f"NLL rel={dn:.3e}"
    mg = max(abs(x - y) for x, y in zip(a["grad"], b["grad"]))
    sg = max(1.0, max(abs(x) for x in a["grad"]))
    assert mg / sg < grad_tol, f"grad rel={mg / sg:.3e}"


@pytest.mark.parametrize("cfg", AD_CONFIGS)
def test_default_ad_matches_bytecode(cfg):
    off = _run(cfg, ad_on=False)
    on = _run(cfg, ad_on=True)
    _assert_close(off, on)


def _make_analysis(config):
    return ctpwa.analysis(str(CONFIGS_DIR / config))


def _params(ana):
    nv, nt = ana.getNVector(), ana.getNFreeTheta()
    dev = torch.device("cuda:0" if ctpwa.backend() == "cuda" else "cpu")
    p = torch.zeros(2 * nv + nt, dtype=torch.float64, device=dev)
    p[0] = 1.0
    if nt:
        p[2 * nv:] = ana.getFreeResParams()[0].to(dev, torch.float64)
    return p


def test_custom_p32_finite():
    r = _run("custom_p32.yml", ad_on=False)
    assert math.isfinite(r["nll"])
    assert all(math.isfinite(x) for x in r["grad"])
    assert any(abs(x) > 0 for x in r["grad"])


def test_custom_p33_rejected():
    with pytest.raises(RuntimeError, match="at most 32 free params"):
        _make_analysis("custom_p33.yml")


def test_custom_p32_gradient_fd():
    ana = _make_analysis("custom_p32.yml")
    p = _params(ana)
    pr = p.clone().requires_grad_(True)
    g = torch.autograd.grad(ana.getNLL(pr), pr)[0]
    k = 2 * ana.getNVector()          # 第一个自由参数 m0
    h = 1e-4
    pp, pm = p.clone(), p.clone()
    pp[k] += h; pm[k] -= h
    fd = (ana.getNLL(pp) - ana.getNLL(pm)) / (2 * h)
    rel = abs(float(fd) - float(g[k])) / max(1.0, abs(float(g[k])))
    assert rel < 1e-5, f"Custom P=32 FD rel={rel:.3e}"


def test_custom_p17_hessian_rejected():
    ana = _make_analysis("custom_p17.yml")
    p = _params(ana)
    with pytest.raises(RuntimeError, match="Hessian path supports at most 16"):
        ana.getHessian(p)


@pytest.mark.parametrize("cfg,nt", [("flatte4.yml", 5), ("flatte8.yml", 9)])
def test_flatte_multi_channel_hessian(cfg, nt):
    """多通道 Flatte 的 Hessian 回归：P=5 / P=9，检查可启动、有限、形状正确。"""
    ana = _make_analysis(cfg)
    assert ana.getNFreeTheta() == nt
    p = _params(ana)
    H = ana.getHessian(p)
    n = 2 * ana.getNVector() + nt
    assert tuple(H.shape) == (n, n)
    assert torch.isfinite(H).all()
