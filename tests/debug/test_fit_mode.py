"""L1 debug 层：fit_mode 构造参数与 setFitMode fail-fast 行为。

层：debug（extended，后端通用；不需要数据/GPU）。抓的 bug：fit_mode 只在构造期 initializeDecayChains
被消费，若构造后 setFitMode 静默改 getFitMode 或改参数化，会出现“getFitMode 变了、
实际参数化没变”的不一致状态；VSPACE 未生效时两模式给出同一 nVector。
环境：CPU 构建即可；只依赖 config 与构造期参数计划，不涉及数值/数据设备。

构造代价说明：with_deep_trans 构造约 6s/次。本文件用 module 级 fixture 复用
analysis 对象；默认模式 0 的两个基线复用 conftest 的 ``make_analysis``（只读查询
契约），其余按需构造并在 teardown 统一 release。被复用的用例只做只读 getter 或
fail-fast/no-op 调用（测试自身断言状态未变），不会引入状态串扰。
"""

import pytest

import ctpwa
from support.paths import CONFIGS_DIR


@pytest.fixture(scope="module")
def fit_mode_analyses(make_analysis):
    """构造期冻结的 analysis（simple / with_deep_trans 各模式）与默认参数构造。"""
    created = []

    def _open(name, mode=None):
        path = str(CONFIGS_DIR / f"{name}.yml")
        ana = ctpwa.analysis(path) if mode is None else ctpwa.analysis(path, mode)
        created.append(ana)
        return ana

    out = {
        "simple_default": _open("simple"),
        # 显式 mode 0 与共享只读基线等价（make_analysis 内部以 ctpwa.analysis(path, 0) 构造）
        "simple0": make_analysis("simple"),
        "simple1": _open("simple", 1),
        "deep0": make_analysis("with_deep_trans"),
        "deep1": _open("with_deep_trans", 1),
    }
    try:
        yield out
    finally:
        for ana in reversed(created):
            try:
                ana.release()
            except Exception:  # noqa: BLE001
                pass


def test_default_fit_mode_is_zero(fit_mode_analyses):
    """后向兼容：不传 fit_mode 与显式 0 等价（旧脚本 analysis(config) 不受影响）。"""
    a = fit_mode_analyses["simple_default"]
    b = fit_mode_analyses["simple0"]
    assert a.getFitMode() == 0 and b.getFitMode() == 0, (
        f"default mode={a.getFitMode()}, explicit 0 mode={b.getFitMode()}"
    )
    assert a.getNVector() == b.getNVector(), (
        f"default nVector={a.getNVector()} != explicit 0 nVector={b.getNVector()}"
    )
    assert a.getParamNames() == b.getParamNames(), "default/explicit-0 参数名不一致"


def test_vspace_changes_parameterization(fit_mode_analyses):
    """多步链 with_deep_trans: VSPACE 逐振幅参数与 chain×step 确实不同。

    该配置 mode 0 = 4 个 chain×step 参数, mode 1 = 8 个逐振幅参数——若
    setFitMode 只在构造后调用（旧行为），两模式会给出同一个数。
    """
    a0 = fit_mode_analyses["deep0"]
    a1 = fit_mode_analyses["deep1"]
    assert a0.getFitMode() == 0 and a1.getFitMode() == 1, (
        f"mode0={a0.getFitMode()}, mode1={a1.getFitMode()}"
    )
    assert a1.getNVector() != a0.getNVector(), (
        "VSPACE 未生效：两模式自由参数数相同 "
        f"(mode0={a0.getNVector()}, mode1={a1.getNVector()})"
    )
    assert len(a1.getParamNames()) == a1.getNVector() + a1.getNFreeTheta(), (
        f"VSPACE 参数名数 {len(a1.getParamNames())} != "
        f"nVector {a1.getNVector()} + nTheta {a1.getNFreeTheta()}"
    )


def test_post_construction_setfitmode_same_mode_is_noop(fit_mode_analyses):
    """同模式 setFitMode 是幂等 no-op（不抛错，也不改变冻结的计划）。"""
    a = fit_mode_analyses["simple0"]
    nvec, theta, names = a.getNVector(), a.getNFreeTheta(), a.getParamNames()
    a.setFitMode(0)
    assert a.getFitMode() == 0
    assert a.getNVector() == nvec
    assert a.getNFreeTheta() == theta
    assert a.getParamNames() == names

    a1 = fit_mode_analyses["simple1"]
    nvec1, names1 = a1.getNVector(), a1.getParamNames()
    a1.setFitMode(1)
    assert a1.getFitMode() == 1
    assert a1.getNVector() == nvec1
    assert a1.getParamNames() == names1


def test_post_construction_setfitmode_different_mode_raises(fit_mode_analyses):
    """构造后切到不同模式 → RuntimeError；getFitMode 与参数化保持构造期值。"""
    a = fit_mode_analyses["simple0"]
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
    a1 = fit_mode_analyses["deep1"]
    nvec1, names1 = a1.getNVector(), a1.getParamNames()
    with pytest.raises(RuntimeError, match=r"setFitMode\(0\)"):
        a1.setFitMode(0)
    assert a1.getFitMode() == 1
    assert a1.getNVector() == nvec1
    assert a1.getParamNames() == names1


@pytest.mark.parametrize("bad_mode", [-1, 2, 7])
def test_post_construction_setfitmode_invalid_value_raises(fit_mode_analyses, bad_mode):
    """非法 mode 同样显式抛 RuntimeError（不再 warning 后污染 getFitMode）。"""
    a = fit_mode_analyses["simple0"]
    with pytest.raises(RuntimeError, match=r"setFitMode") as exc:
        a.setFitMode(bad_mode)
    assert "非法" in str(exc.value), f"非法 mode 应在消息中明确标注: {exc.value}"
    assert a.getFitMode() == 0, (
        f"非法 setFitMode({bad_mode}) 后 getFitMode 被污染为 {a.getFitMode()}"
    )
