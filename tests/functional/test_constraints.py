"""L2 约束结构不变量：fix_var/free_var/var_range/var_equal 的 theta 槽布局。

baseline: constraints.yml — r1/r2 两个共振态各 2 个自由参数 (mass, width) → 4 theta。
变体 config 与 baseline 唯一区别是 Constraints 键。

本文件只验证**结构**（自由参数数、参数名、边界数组形状/覆盖）；var_equal/gauss_constr
的数值一致性由 L3 `tests/scenarios/test_constraints_numeric.py` 覆盖。
"""

import pytest


def test_constraints_baseline(make_analysis):
    """baseline: 4 个自由 theta 参数，参数名与数量一致。"""
    ana = make_analysis("constraints")
    assert ana.getNFreeTheta() == 4
    names = ana.getParamNames()
    assert len(names) == ana.getNVector() + ana.getNFreeTheta()


def test_fix_var_reduces_free(make_analysis):
    """fix_var: r1_mass 固定 → 3 theta，参数名不含固定名。"""
    ana = make_analysis("constraints_fix")
    assert ana.getNFreeTheta() == 3
    names = ana.getParamNames()
    assert len(names) == ana.getNVector() + ana.getNFreeTheta()
    assert not any("r1_mass" in n for n in names), "固定参数不应出现在参数名中"
    # 固定值应生效: r1 的初值信息中不应再有 r1_mass（被固定即无槽）
    info = ana.getFreeResParams()
    assert info.shape[1] == 3


def test_free_var_cancels_fix(make_analysis):
    """fix_var + free_var: r2_width 恢复自由 → 3 theta，名字保留 r2_width。"""
    ana = make_analysis("constraints_free")
    assert ana.getNFreeTheta() == 3
    names = ana.getParamNames()
    assert not any("r1_mass" in n for n in names), "r1_mass 仍应固定"
    assert any("r2_width" in n for n in names), "free_var 应恢复 r2_width 自由"


def test_var_range_override(make_analysis):
    """var_range: r1_mass 边界覆盖为 [1.5, 1.9]。"""
    ana = make_analysis("constraints_range")
    assert ana.getNFreeTheta() == 4
    n_vec = ana.getNVector()
    theta_names = ana.getParamNames()[n_vec:]
    i = theta_names.index("r1_mass")
    info = ana.getFreeResParams()  # [3, n]: init, lower, upper
    assert info[1, i].item() == pytest.approx(1.5)
    assert info[2, i].item() == pytest.approx(1.9)
    # 其他参数边界不变
    j = theta_names.index("r2_mass")
    assert info[1, j].item() == pytest.approx(1.55 - 0.5 * 1.55)
    assert info[2, j].item() == pytest.approx(1.55 + 0.5 * 1.55)


def test_var_equal_reduces_free(make_analysis):
    """var_equal: r1_mass 与 r2_mass 共享 → 3 theta。"""
    ana = make_analysis("constraints_equal")
    assert ana.getNFreeTheta() == 3
    names = ana.getParamNames()
    assert len(names) == ana.getNVector() + ana.getNFreeTheta()
    assert not any("r2_mass" in n for n in names), "共享成员不应有独立参数槽"
