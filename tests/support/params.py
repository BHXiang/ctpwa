"""参数向量构造 helper：**先在 CPU 生成再 `.to(device)`**。

跨后端比较必须用同一组参数：``torch.Generator(device=device)`` 在 CPU 与 CUDA
上的随机流不同，直接按目标设备生成会让同一 seed 得到不同耦合初值，把
"不同参数点"误判成"后端数值不一致"（历史上曾因此误报 5–7%）。
"""

from __future__ import annotations

import torch

SEED = 42


def make_params(ana, device="cpu", seed: int = SEED, *, requires_grad: bool = False):
    """构造合法初始参数向量 ``[Re(v), Im(v), theta]``。

    布局: ``v_0 = 1.0 + 0.0i`` 固定参考振幅，其余耦合随机（固定 seed），
    theta 用 ``getFreeResParams()`` 的初始化值。

    参数一律在 CPU 生成后搬到 ``device``（backend-generic 测试传 ``dev``）。
    """
    n_vec = ana.getNVector()
    n_theta = ana.getNFreeTheta()
    n_total = 2 * n_vec + n_theta
    params = torch.zeros(n_total, dtype=torch.float64)

    params[0] = 1.0
    params[n_vec] = 0.0

    g = torch.Generator(device="cpu").manual_seed(seed)
    if n_vec > 1:
        params[1:n_vec] = torch.rand(n_vec - 1, generator=g) * 0.5
        params[n_vec + 1 : 2 * n_vec] = (
            torch.rand(n_vec - 1, generator=g) - 0.5
        ) * 0.5
    if n_theta > 0:
        free_res = ana.getFreeResParams()  # [3, n_res]: init, lower, upper
        params[2 * n_vec :] = free_res[0].detach().cpu().to(dtype=torch.float64)
    if device is not None:
        params = params.to(torch.device(device))
    if requires_grad:
        params = params.requires_grad_(True)
    return params


def complex_dtype() -> torch.dtype:
    """按当前 .so 的编译复数精度给 complex64 / complex128。"""
    import ctpwa

    cb = int(ctpwa.build_info().get("complex_bytes", 16))
    return torch.float64 if cb == 16 else torch.float32


def coupling_from_params(ana, params, device=None):
    """从统一参数向量取耦合复向量（按 .so 精度构造，默认放到后端设备）。"""
    n = ana.getNVector()
    if device is None:
        import ctpwa

        device = "cuda:0" if ctpwa.backend() == "cuda" else "cpu"
    p = params.detach().cpu()
    dt = complex_dtype()
    return torch.complex(p[:n].to(dt), p[n : 2 * n].to(dt)).contiguous().to(device)
