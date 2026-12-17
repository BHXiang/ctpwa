"""fit_mode 构造参数：0=FREEPARAMS (chain×step, 默认), 1=VSPACE (逐振幅)。

回归防线：fit_mode 只在构造期 initializeDecayChains() 被消费（参数化由构造期
ParameterPlan 一次性固定）：getFitMode() 返回构造期固定模式，getNVector/
getNFreeTheta/getParamNames 读取同一份冻结计划。因此 VSPACE 必须通过
``ctpwa.analysis(config, 1)`` 选择，且默认参数保持 0 以兼容旧脚本。

构造后 setFitMode 的 API 合同（fail-fast）：
  * 传入与构造期相同的模式 → no-op（幂等，getFitMode/参数化不变）；
  * 传入不同模式或非法 mode → 显式抛 RuntimeError（C++ std::runtime_error），
    消息说明构造期已固定、需在 ctpwa.analysis(config, mode) 指定；
    失败后 getFitMode()/getNVector()/getParamNames() 均保持原值。
"""
from pathlib import Path

import pytest

import ctpwa

REPO = Path(__file__).resolve().parent.parent


def test_default_fit_mode_is_zero():
    """后向兼容：不传 fit_mode 与显式 0 等价（旧脚本 analysis(config) 不受影响）。"""
    a = ctpwa.analysis("configs/simple.yml")
    b = ctpwa.analysis("configs/simple.yml", 0)
    assert a.getFitMode() == 0 and b.getFitMode() == 0
    assert a.getNVector() == b.getNVector()
    assert a.getParamNames() == b.getParamNames()


def test_vspace_changes_parameterization():
    """多步链 with_deep_trans: VSPACE 逐振幅参数与 chain×step 确实不同。

    该配置 mode 0 = 4 个 chain×step 参数, mode 1 = 8 个逐振幅参数——若
    setFitMode 只在构造后调用（旧行为），两模式会给出同一个数。
    """
    a0 = ctpwa.analysis("configs/with_deep_trans.yml", 0)
    a1 = ctpwa.analysis("configs/with_deep_trans.yml", 1)
    assert a0.getFitMode() == 0 and a1.getFitMode() == 1
    assert a1.getNVector() != a0.getNVector(), (
        "VSPACE 未生效：两模式自由参数数相同 "
        f"(mode0={a0.getNVector()}, mode1={a1.getNVector()})"
    )
    assert len(a1.getParamNames()) == a1.getNVector() + a1.getNFreeTheta()


def test_post_construction_setfitmode_same_mode_is_noop():
    """同模式 setFitMode 是幂等 no-op（不抛错，也不改变冻结的计划）。"""
    a = ctpwa.analysis("configs/simple.yml")   # 构造期模式 0
    nvec, theta, names = a.getNVector(), a.getNFreeTheta(), a.getParamNames()
    a.setFitMode(0)
    assert a.getFitMode() == 0
    assert a.getNVector() == nvec
    assert a.getNFreeTheta() == theta
    assert a.getParamNames() == names

    a1 = ctpwa.analysis("configs/simple.yml", 1)   # 构造期模式 1
    nvec1, names1 = a1.getNVector(), a1.getParamNames()
    a1.setFitMode(1)
    assert a1.getFitMode() == 1
    assert a1.getNVector() == nvec1
    assert a1.getParamNames() == names1


def test_post_construction_setfitmode_different_mode_raises():
    """构造后切到不同模式 → RuntimeError；getFitMode 与参数化保持构造期值。"""
    a = ctpwa.analysis("configs/simple.yml")   # 构造期模式 0
    nvec, theta, names = a.getNVector(), a.getNFreeTheta(), a.getParamNames()
    with pytest.raises(RuntimeError, match=r"setFitMode\(1\)") as exc:
        a.setFitMode(1)
    msg = str(exc.value)
    assert "构造期" in msg, f"错误消息应说明构造期已固定: {msg}"
    assert "ctpwa.analysis(config, 1)" in msg, (
        f"错误消息应提示用 ctpwa.analysis(config, 1) 选择模式: {msg}"
    )
    # 失败不得留下“getFitMode 变了、实际参数化没变”的不一致状态。
    assert a.getFitMode() == 0
    assert a.getNVector() == nvec
    assert a.getNFreeTheta() == theta
    assert a.getParamNames() == names

    # 反向：VSPACE 实例不能降级回 FREEPARAMS。
    a1 = ctpwa.analysis("configs/with_deep_trans.yml", 1)
    nvec1, names1 = a1.getNVector(), a1.getParamNames()
    with pytest.raises(RuntimeError, match=r"setFitMode\(0\)"):
        a1.setFitMode(0)
    assert a1.getFitMode() == 1
    assert a1.getNVector() == nvec1
    assert a1.getParamNames() == names1


@pytest.mark.parametrize("bad_mode", [-1, 2, 7])
def test_post_construction_setfitmode_invalid_value_raises(bad_mode):
    """非法 mode 同样显式抛 RuntimeError（不再 warning 后污染 getFitMode）。"""
    a = ctpwa.analysis("configs/simple.yml")   # 构造期模式 0
    with pytest.raises(RuntimeError, match=r"setFitMode") as exc:
        a.setFitMode(bad_mode)
    assert "非法" in str(exc.value), f"非法 mode 应在消息中明确标注: {exc.value}"
    assert a.getFitMode() == 0


def test_fit_mode_fail_fast_contract_in_binding_and_readme():
    """main.cu 绑定 docstring 与 example/README 必须与 fail-fast 行为一致（防过时描述）。"""
    set_doc = ctpwa.analysis.setFitMode.__doc__ or ""
    assert "RuntimeError" in set_doc, f"setFitMode docstring 未说明抛 RuntimeError: {set_doc!r}"
    assert "no-op" in set_doc, f"setFitMode docstring 未说明同模式 no-op: {set_doc!r}"
    assert "只改 getNVector/getParamNames 语义" not in set_doc
    init_doc = ctpwa.analysis.__init__.__doc__ or ""
    assert "fit_mode" in init_doc and "构造期" in init_doc

    readme = (REPO / "example" / "README.md").read_text(encoding="utf-8")
    assert "setFitMode(mode)" in readme
    assert "RuntimeError" in readme
    assert "构造后 `setFitMode` 改不了参数化" not in readme, (
        "example/README 仍有旧版 setFitMode 描述（应更新为 fail-fast）"
    )
