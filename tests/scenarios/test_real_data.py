"""L3 真实数据子集冒烟与拟合收敛基准（集群发布前验证）。

抓的 bug：真实数据 NLL 出现 NaN、拟合收敛性退化（梯度方向错/NaN 传播）。
需要 ``tests/data/real_phsp.dat`` + ``real_data.dat`` 与
``tests/configs/real_data.yml``；缺数据时由 ``real_data`` marker 自动 skip。
拟合基准需要 ``tests/golden/fit_real.txt``（由 tests/fit_benchmark.py 在集群上生成）。

迁移自 tests/test_endtoend.py 的真实数据用例；输出不落仓库固定路径。
"""

from __future__ import annotations

import pytest
import torch

from support.params import make_params
from support.paths import CONFIGS_DIR

pytestmark = pytest.mark.real_data


def _real_config_path():
    return CONFIGS_DIR / "real_data.yml"


def test_real_data_smoke(dev, real_data_available, fresh_analysis):
    """真实数据子集存在时，跑一次完整 NLL（集群发布前验证）。

    本地无真实数据时自动跳过（marker 与函数内 skip 双重保护）。
    """
    if not real_data_available:
        pytest.skip("需要真实数据子集 tests/data/real_*.dat（集群上生成）")

    cfg_path = _real_config_path()
    if not cfg_path.exists():
        pytest.skip("tests/configs/real_data.yml 不存在")
    ana = fresh_analysis(str(cfg_path))
    params = make_params(ana, dev)
    nll = ana.getNLL(params).item()
    assert torch.isfinite(torch.tensor(nll)), f"真实数据 NLL 非有限: {nll}"


@pytest.mark.slow
def test_real_fit_benchmark(dev, real_data_available, fresh_analysis):
    """真实数据拟合收敛基准（集群发布前验证）。

    与 fit_benchmark.py 生成的基准对比：
    - 从同一起点（固定 seed）拟合同样步数
    - 收敛 NLL 应 ≤ 基准值 + 容差

    回归案例：数值优化破坏收敛性（梯度方向错、NaN 传播等）。
    """
    if not real_data_available:
        pytest.skip("需要真实数据子集（集群上先跑 prepare_real_data.py）")

    from fit_benchmark import load_benchmark

    bench = load_benchmark()
    if bench is None:
        pytest.skip("缺少基准 tests/golden/fit_real.txt（集群上先跑 fit_benchmark.py）")

    nll_init_ref, nll_final_ref, _ = bench
    cfg = _real_config_path()
    if not cfg.exists():
        pytest.skip("tests/configs/real_data.yml 不存在，先跑 prepare_real_data.py")

    ana = fresh_analysis(str(cfg))
    params = make_params(ana, dev).requires_grad_(True)

    n_vec = ana.getNVector()
    nll0 = ana.getNLL(params).item()
    assert nll0 == pytest.approx(nll_init_ref, rel=1e-6), (
        f"初始 NLL 与基准不符: {nll0:.6f} vs {nll_final_ref:.6f}"
    )

    # 用与 fit_benchmark 相同的参数拟合（steps=200, lr=5e-3）
    lr = 5e-3
    for step in range(200):
        nll = ana.getNLL(params)
        grad = torch.autograd.grad(nll, params)[0]
        assert torch.isfinite(grad).all(), f"step{step}: 梯度非有限"
        updated = (params - lr * grad).detach()
        if ana.getNFreeTheta() > 0:
            free_res = ana.getFreeResParams()
            lower = free_res[1].to(device=dev, dtype=torch.float64)
            upper = free_res[2].to(device=dev, dtype=torch.float64)
            updated[2 * n_vec:] = torch.clamp(updated[2 * n_vec:], lower, upper)
        params = updated.requires_grad_(True)

    final_nll = ana.getNLL(params).item()
    assert final_nll <= nll_final_ref * (1 + 1e-4), (
        f"收敛 NLL 未达基准: {final_nll:.6f} vs 基准 {nll_final_ref:.6f}"
    )
