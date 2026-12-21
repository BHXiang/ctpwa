"""Forward AD（CTPWA_AD 默认开启）与 Custom 参数上限的回归。

功能层（后端通用）覆盖：
- Flatte / GS / Flatte 4ch / nested_free：默认（AD）与 CTPWA_AD=0（字节码）
  的 NLL/梯度对拍。CTPWA_AD 是 addBlock 的 static，必须用子进程切。
- Custom：P=32 可用、P=33 拒绝、P=32 梯度 FD、P=17 Hessian 显式报错。

子进程显式把仓库根与 tests/ 放进 PYTHONPATH（cwd 固定 tests/ 以解析 config 内
``./data/...`` 相对路径），避免子进程误导入 site-packages 里的旧 ctpwa 构建。
多通道 Flatte Hessian 与 BWR 解析特化的场景回归在
``tests/scenarios/test_precision_special.py``。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest
import torch

from support.params import make_params
from support.paths import CONFIGS_DIR, REPO_ROOT, TESTS_DIR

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


def _child_env(ad_on: bool) -> dict:
    """子进程环境：把仓库根与 tests/ 放进 PYTHONPATH，并切换 CTPWA_AD。"""
    env = dict(os.environ)
    env.pop("CTPWA_AD", None)
    if not ad_on:
        env["CTPWA_AD"] = "0"
    paths = [str(REPO_ROOT), str(TESTS_DIR)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _run(config, ad_on):
    cfg = str(CONFIGS_DIR / config)
    r = subprocess.run(
        [sys.executable, "-c", _CHILD.format(cfg=cfg)],
        cwd=str(TESTS_DIR), env=_child_env(ad_on),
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


def test_custom_p32_finite():
    r = _run("custom_p32.yml", ad_on=False)
    assert math.isfinite(r["nll"])
    assert all(math.isfinite(x) for x in r["grad"])
    assert any(abs(x) > 0 for x in r["grad"])


def test_custom_p33_rejected(fresh_analysis):
    with pytest.raises(RuntimeError, match="at most 32 free params"):
        fresh_analysis(str(CONFIGS_DIR / "custom_p33.yml"))


def test_custom_p32_gradient_fd(fresh_analysis, dev):
    ana = fresh_analysis(str(CONFIGS_DIR / "custom_p32.yml"))
    p = make_params(ana, dev)
    pr = p.clone().requires_grad_(True)
    g = torch.autograd.grad(ana.getNLL(pr), pr)[0]
    k = 2 * ana.getNVector()          # 第一个自由参数 m0
    h = 1e-4
    pp, pm = p.clone(), p.clone()
    pp[k] += h; pm[k] -= h
    fd = (ana.getNLL(pp) - ana.getNLL(pm)) / (2 * h)
    rel = abs(float(fd) - float(g[k])) / max(1.0, abs(float(g[k])))
    assert rel < 1e-5, f"Custom P=32 FD rel={rel:.3e}"


def test_custom_p17_hessian_rejected(fresh_analysis, dev):
    ana = fresh_analysis(str(CONFIGS_DIR / "custom_p17.yml"))
    p = make_params(ana, dev)
    with pytest.raises(RuntimeError, match="Hessian path supports at most 16"):
        ana.getHessian(p)
