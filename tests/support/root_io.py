"""ROOT 读取与 fit fraction / 效率 / 矩阵 helper（从 conftest 与各测试去重迁入）。

权重-直方图合同、interference_* 矩阵、integrals 树、saved_weight 树的读取都走
这里；测试里不再各写一份 ``uproot.open``。
"""

from __future__ import annotations

import os
import tempfile

import numpy as np


def _as_uproot_file(path_or_file):
    import uproot

    return path_or_file, isinstance(path_or_file, (str, os.PathLike))


def root_keys(path) -> set[str]:
    import uproot

    with uproot.open(str(path)) as f:
        return {k.split(";")[0] for k in f.keys()}


def read_interference_matrix(path_or_file, name: str = "interference_rec") -> np.ndarray:
    """读 TMatrixD 风格的 interference_* 对象为 ``[n, n]`` numpy 数组。"""
    import uproot

    if isinstance(path_or_file, (str, os.PathLike)):
        with uproot.open(str(path_or_file)) as f:
            return _matrix_from_file(f, name)
    return _matrix_from_file(path_or_file, name)


def _matrix_from_file(f, name: str) -> np.ndarray:
    o = f[name]
    nrows = int(o.member("fNrows"))
    ncols = int(o.member("fNcols"))
    return np.asarray(o.member("fElements"), dtype=float).reshape(nrows, ncols)


def read_saved_weight(path) -> dict:
    """读 saved_weight 树：branches / totalweight / weights / interf_*。"""
    import uproot

    with uproot.open(str(path)) as f:
        tree = f["saved_weight"]
        branches = list(tree.keys())
        out = {
            "branches": branches,
            "totalweight": np.asarray(tree["totalweight"].array(), dtype=np.float64),
            "weights": {
                b: np.asarray(tree[b].array(), dtype=np.float64)
                for b in branches
                if b.startswith("weight_")
            },
        }
        for b in branches:
            if b.startswith("interf_"):
                out[b] = np.asarray(tree[b].array(), dtype=np.float64)
    return out


def unified_params(ana, cpl_or_params):
    """耦合向量 -> 统一参数 ``[Re p, Im p, θ]``；已是 ``(2n+nθ)`` 则原样返回。"""
    import torch

    n = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    t = cpl_or_params
    if t.dtype in (torch.complex128, torch.complex64):
        p = torch.zeros(2 * n + n_theta, dtype=torch.float64)
        p[:n] = t.detach().cpu().real
        p[n : 2 * n] = t.detach().cpu().imag
        if n_theta:
            p[2 * n :] = ana.getFreeResParams()[0].detach().cpu().double()
        return p
    return t


def read_root_matrices(path) -> dict:
    """读取 interference_rec/gen（及 err）与 integrals；同时返回 ``_keys``。

    与原 conftest 口径一致：``out[tag + "_raw"] = out[tag] * W[tag]``
    （乘回 W 后的原始积分）。
    """
    import uproot

    out: dict = {}
    with uproot.open(str(path)) as f:
        keys = {k.split(";")[0] for k in f.keys()}
        out["_keys"] = keys
        W: dict[str, float] = {}
        if "integrals" in keys:
            meta = f["integrals"].arrays(library="np")
            W = {"rec": float(meta["W_rec"][0]), "gen": float(meta["W_gen"][0])}
            out["integrals"] = {
                k: float(meta[k][0])
                for k in ("N_rec", "W_rec", "N_gen", "W_gen", "npartials")
                if k in meta
            }
        for tag, name in (
            ("rec", "interference_rec"),
            ("gen", "interference_gen"),
            ("rec_err", "interference_rec_err"),
            ("gen_err", "interference_gen_err"),
        ):
            if name in keys:
                out[tag] = _matrix_from_file(f, name)
        for pair in ("rec", "gen"):
            if pair in out and W.get(pair, 0.0) > 0.0:
                out[pair + "_raw"] = out[pair] * W[pair]
    return out


def resident_phsp_numpy(ana):
    """返回**所有 GPU** 的 phsp 驻留振幅，供独立矩阵重建使用。"""
    parts = [ana.getPhspTensor(g).cpu().numpy() for g in range(ana.getNDevices())]
    return np.concatenate(parts).astype(np.complex128)


def _backend_device():
    import torch

    import ctpwa

    return torch.device("cuda:0" if ctpwa.backend() == "cuda" else "cpu")


def fit_fraction_matrix(ana, cpl, sample: str = "truth", hessian=None):
    """写一次 ROOT 再读回干涉矩阵（未归一化、已乘回 W）。

    ``sample``: ``"truth"/"gen"`` -> interference_gen；``"phsp"/"rec"`` -> interference_rec。
    """
    import torch

    params = unified_params(ana, cpl)
    dev = _backend_device()
    params = params.to(dev)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.root")
        if hessian is None:
            ana.writeResult(params, path, 0)
        else:
            ana.writeResult(params, path, 0, [], hessian.to(dev))
        mats = read_root_matrices(path)
    key = "gen" if str(sample).lower() in ("truth", "gen", "phsp_truth") else "rec"
    if key + "_raw" not in mats:
        return torch.zeros(0, 0, dtype=torch.float64)
    return torch.tensor(mats[key + "_raw"], dtype=torch.float64)


def matrix_errors(ana, params, hessian):
    """写 ROOT 后读 interference_*_err，返回 ``[rec_err, gen_err]``。"""
    import torch

    p = unified_params(ana, params).to(_backend_device())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "e.root")
        ana.writeResult(p, path, 0, [], hessian.to(_backend_device()))
        mats = read_root_matrices(path)
    er = torch.tensor(mats.get("rec_err", np.zeros((0, 0))), dtype=torch.float64)
    eg = torch.tensor(mats.get("gen_err", np.zeros((0, 0))), dtype=torch.float64)
    return [er, eg]
