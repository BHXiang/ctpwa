"""M2 / Phase 2B (P2B.3, P2B.5): NLLFunction / FullHessian state purity.

Phase 2B moves the theta/A/Gram update protocol into ``AnalysisState``:

* ``NLLFunction::forward`` (``include/fit/NLLFunction.h``) must stop calling
  ``amp_calc->reComputeAmps(...)``; the caller (``analysis::getNLL``) first runs
  ``AnalysisState::ensureAmplitudes(theta)`` so the resident A and
  ``partial A/partial theta`` tables belong to the same theta point.
* ``ctpwa::getHessian`` (``src/fit/FullHessian.cu``) must stop calling
  ``amp_calc->reComputeAmps(...)`` and ``rebuildPhspGram(...)``; the caller
  (``analysis::getHessian``) first runs ``ensureAmplitudes(theta)`` followed by
  ``ensureGram()``.  The phsp streaming / fixed-Gram path (``phsp_freed``)
  remains unchanged: its Gram is built once at construction and is not rebuilt.
* Both files must document the ``ensureAmplitudes`` / ``ensureGram``
  precondition; the amplitude-derivative / Hessian numerical paths and the
  autograd signature/return arity stay unchanged.

The dynamic test at the bottom guards the G2B no-mixed-theta contract through
the public API: interleaving NLL/gradient and Hessian at two theta points must
not reuse stale A/dF/Gram.  It requires the analysis-side ensure integration
(task-14); until that lands, only the static tests are expected to pass:

    PYTHONPATH=.. CTPWA_QUIET=1 python3 -m pytest tests/test_fit_state_purity.py -v

It runs on both the CPU and CUDA backends (via the ``dev`` fixture).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import torch

import ctpwa

REPO = Path(__file__).resolve().parent.parent
NLL_H = REPO / "include" / "fit" / "NLLFunction.h"
HESS_H = REPO / "include" / "fit" / "FullHessian.h"
HESS_CU = REPO / "src" / "fit" / "FullHessian.cu"


def _strip_comments(text: str) -> str:
    """Remove C/C++ comments (keep strings/newlines; static audit only)."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _code(path: Path) -> str:
    return _strip_comments(_read(path))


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
    nll_text = _read(NLL_H)
    hess_h_text = _read(HESS_H)
    hess_cu_text = _read(HESS_CU)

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


# ---------------------------------------------------------------------------
# Dynamic G2B guard: interleaved NLL/gradient and Hessian must not mix theta
# ---------------------------------------------------------------------------
def _nll_and_grad(ana, params):
    q = params.detach().clone().requires_grad_(True)
    nll = ana.getNLL(q)
    grad = torch.autograd.grad(nll, q)[0].detach()
    return nll.detach(), grad


def test_interleaved_nll_gradient_and_hessian_do_not_mix_theta(dev, make_analysis):
    """getNLL/getHessian at different theta points must not reuse stale A/dF/Gram.

    The tested instance is first moved to theta2 (via getHessian) and then asked
    for the NLL/gradient at theta1; afterwards it is moved by getNLL(theta2) and
    asked for the Hessian at theta1.  Both results must match a fresh instance
    evaluated directly at theta1.  With the internal recompute blocks removed
    from NLLFunction/FullHessian this only passes when the analysis wrapper
    ensures A(+dF)/Gram for the requested theta before calling the fit kernels.
    """
    from conftest import make_params

    ana = make_analysis("simple", reuse=False)
    ref = make_analysis("simple", reuse=False)
    try:
        nv, nt = ana.getNVector(), ana.getNFreeTheta()
        assert nt > 0, "本测试需要 free θ 配置（simple）"
        p1 = make_params(ana, dev)
        p2 = p1.clone()
        p2[2 * nv:] = p1[2 * nv:] * 1.15

        # Fresh reference point: NLL + gradient at theta1, Hessian at theta1.
        nll_ref, grad_ref = _nll_and_grad(ref, p1)
        H_ref = ref.getHessian(p1).detach().cpu().double()

        # 1) getHessian(theta2) -> getNLL/gradient(theta1)
        ana.getHessian(p2)
        nll1, grad1 = _nll_and_grad(ana, p1)
        torch.testing.assert_close(
            nll1.cpu().double(), nll_ref.cpu().double(), rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            grad1.cpu().double(), grad_ref.cpu().double(), rtol=1e-9, atol=1e-11
        )

        # 2) getNLL(theta2) -> getHessian(theta1)
        ana.getNLL(p2)
        H1 = ana.getHessian(p1).detach().cpu().double()
        # CUDA double .so 默认 hybrid（A 存 float2）：不同实例/不同重算顺序间的
        # Hessian 舍入差实测 ~5e-11（近零元素相对差可 >1）；混参错误会带来
        # 1e-3 级以上的偏差，因此 hybrid 用 1e-7/1e-9、double 仍用 1e-9/1e-11。
        if ctpwa.backend() == "cuda":
            torch.testing.assert_close(H1, H_ref, rtol=1e-7, atol=1e-9)
        else:
            torch.testing.assert_close(H1, H_ref, rtol=1e-9, atol=1e-11)
    finally:
        ana.release()
        ref.release()
