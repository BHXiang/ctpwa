"""Contracts：NLLFunction / FullHessian 的 state-purity 与调用方 ensure 前置条件。

Phase 2B 把 θ/A/Gram 更新协议收进 ``AnalysisState``：

* ``NLLFunction::forward``（``include/fit/NLLFunction.h``）不得调用
  ``amp_calc->reComputeAmps(...)``；调用方（``analysis::getNLL``）必须先跑
  ``AnalysisState::ensureAmplitudes(theta)``，让驻留 A 与 ``∂A/∂θ`` 属于同一个 θ 点。
* ``ctpwa::getHessian``（``src/fit/FullHessian.cu``）不得调用
  ``amp_calc->reComputeAmps(...)`` 或 ``rebuildPhspGram(...)``；调用方
  （``analysis::getHessian``）先 ``ensureAmplitudes(theta)`` 再 ``ensureGram()``。
  phsp 流式 / 固定 Gram 路径（``phsp_freed``）保持原语义：Gram 构造期建一次，
  不在 Hessian 内重建。
* 两个文件必须写明 ``ensureAmplitudes`` / ``ensureGram`` 前置条件；振幅导数 /
  Hessian 数值路径与 autograd 签名/返回元数不变。

这些是源码级合同（不跑数值、不依赖重建的 .so）；动态交错 NLL/梯度/Hessian
不混 θ 的回归在 ``tests/scenarios/test_state_lifecycle.py``。公共静态 helper 来自
``support.static_audit``。

来源：``tests/test_fit_state_purity.py`` 的 4 个静态用例（保留原名）。
"""

from __future__ import annotations

import re

from support.static_audit import read_repo, strip_comments_and_strings

NLL_H = "include/fit/NLLFunction.h"
HESS_H = "include/fit/FullHessian.h"
HESS_CU = "src/fit/FullHessian.cu"


def _code(rel: str) -> str:
    """去注释并屏蔽字符串字面量（只审计可执行代码）。"""
    return strip_comments_and_strings(read_repo(rel))


def _top_level_commas(text: str) -> int:
    """Count commas at bracket depth 0 (for arity checks of C++ signatures)."""
    depth = 0
    n = 0
    for ch in text:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        elif ch == "," and depth == 0:
            n += 1
    return n


# ---------------------------------------------------------------------------
# Static purity / precondition audit
# ---------------------------------------------------------------------------
def test_nll_function_has_no_internal_amplitude_recompute():
    code = _code(NLL_H)
    assert not re.search(r"\breComputeAmps\s*\(", code), (
        "NLLFunction.h 仍调用 reComputeAmps：A 的更新必须由 "
        "AnalysisState::ensureAmplitudes 在 forward 之前完成"
    )
    assert not re.search(r"\brebuildPhspGram\s*\(", code), (
        "NLLFunction.h 不应重建 phsp Gram（free-θ 融合扫描 / 调用方 ensureGram）"
    )
    # amp_calc 仍用于共振态梯度与 float 输出；free-θ 判据仍依赖其槽数。
    for sym in ("computeResonanceGradient", "floatOutput", "nFreeResParams"):
        assert re.search(rf"\b{sym}\s*\(", code), (
            f"NLLFunction.h 不应移除 amp_calc->{sym}()（forward 仍需它）"
        )


def test_full_hessian_has_no_internal_recompute_or_gram_rebuild():
    code = _code(HESS_CU)
    assert not re.search(r"\breComputeAmps\s*\(", code), (
        "FullHessian.cu 仍调用 reComputeAmps：A/dF 必须由 ensureAmplitudes 就绪"
    )
    assert not re.search(r"\brebuildPhspGram\s*\(", code), (
        "FullHessian.cu 仍调用 rebuildPhspGram：Gram 必须由 ensureGram 就绪"
    )
    # Hessian 数值路径本身保持不变（耦合/θ 块仍由 runtime 的 AmpCalc 计算）。
    assert re.search(r"\bcomputeUnifiedHessian\s*\(", code), (
        "FullHessian.cu 不再计算 θ Hessian（computeUnifiedHessian 丢失）"
    )
    assert re.search(r"\bctx\.d_phsp_matrix\b", code), (
        "FullHessian.cu 不再读 ctx.d_phsp_matrix（固定/已 ensure 的 Gram）"
    )
    assert re.search(r"\bctx\.phsp_freed\b", code), (
        "FullHessian.cu 应保留 phsp_freed（构造期固定 Gram）语义"
    )
    # 只读消费：不得在文件内给 A 指针表或 Gram 指针重新赋值。
    assert not re.search(r"ctx\.d_all_amplitudes\s*=", code), (
        "FullHessian.cu 不应改写 ctx.d_all_amplitudes"
    )
    assert not re.search(r"ctx\.d_phsp_matrix\s*=", code), (
        "FullHessian.cu 不应改写 ctx.d_phsp_matrix"
    )


def test_caller_ensure_precondition_is_documented():
    nll_text = read_repo(NLL_H)
    hess_h_text = read_repo(HESS_H)
    hess_cu_text = read_repo(HESS_CU)

    assert "ensureAmplitudes" in nll_text, "NLLFunction.h 缺 ensureAmplitudes 前置条件说明"
    assert "ensureGram" in nll_text, "NLLFunction.h 缺 fixed-θ ensureGram 前置条件说明"
    assert "ensureAmplitudes" in hess_h_text, "FullHessian.h 缺 ensureAmplitudes 前置条件说明"
    assert "ensureGram" in hess_h_text, "FullHessian.h 缺 ensureGram 前置条件说明"
    assert "ensureAmplitudes" in hess_cu_text, "FullHessian.cu 缺 ensureAmplitudes 前置条件说明"
    assert "ensureGram" in hess_cu_text, "FullHessian.cu 缺 ensureGram 前置条件说明"
    # phsp 流式（固定 Gram）语义仍须在接口/实现说明中体现。
    assert "phsp_freed" in hess_h_text
    assert "phsp_freed" in hess_cu_text


def test_nll_autograd_signature_and_return_arity_unchanged():
    """forward 的裸参数个数必须与 backward 返回的梯度张量个数一致。"""
    code = _code(NLL_H)
    fwd = re.search(r"static\s+torch::Tensor\s+forward\s*\((.*?)\)\s*\{", code, re.S)
    assert fwd is not None, "找不到 NLLFunction::forward 签名"
    fwd_params = fwd.group(1)
    # 含 AutogradContext* ctx 共 17 项；去掉 ctx 的 16 个输入各对应 backward 一项。
    fwd_arity = _top_level_commas(fwd_params) + 1
    assert fwd_arity == 17, (
        f"NLLFunction::forward 参数数变为 {fwd_arity}（含 ctx）；"
        "若有意扩展签名，请同步更新 backward 返回表与本测试"
    )

    bwd = re.search(
        r"static\s+torch::autograd::tensor_list\s+backward\s*\(.*?\)\s*\{(.*?)return\s*\{(.*?)\};",
        code,
        re.S,
    )
    assert bwd is not None, "找不到 NLLFunction::backward 返回表"
    ret = bwd.group(2)
    # 返回表元素为 `grad_params * grad_outputs[0]` 与若干 `torch::Tensor()`。
    ret_arity = _top_level_commas(ret) + 1
    assert ret_arity == fwd_arity - 1, (
        f"backward 返回 {ret_arity} 项 != forward 非 ctx 参数 {fwd_arity - 1} 项"
    )
