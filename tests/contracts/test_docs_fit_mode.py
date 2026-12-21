"""文档/绑定合同：fit_mode 构造期冻结 + setFitMode fail-fast 的描述不得过时。

层：contracts（三层之外）。抓的 bug：main.cu 绑定 docstring 或 example/README
仍写旧行为（“构造后 setFitMode 改参数化”），与运行时 fail-fast 行为不一致，
误导使用者。环境：无 GPU、不读数据；只读绑定 docstring 与 README 文本。
"""

import ctpwa
from support.paths import REPO_ROOT


def test_fit_mode_fail_fast_contract_in_binding_and_readme():
    """main.cu 绑定 docstring 与 example/README 必须与 fail-fast 行为一致（防过时描述）。"""
    set_doc = ctpwa.analysis.setFitMode.__doc__ or ""
    assert "RuntimeError" in set_doc, f"setFitMode docstring 未说明抛 RuntimeError: {set_doc!r}"
    assert "no-op" in set_doc, f"setFitMode docstring 未说明同模式 no-op: {set_doc!r}"
    assert "只改 getNVector/getParamNames 语义" not in set_doc
    init_doc = ctpwa.analysis.__init__.__doc__ or ""
    assert "fit_mode" in init_doc and "构造期" in init_doc

    readme = (REPO_ROOT / "example" / "README.md").read_text(encoding="utf-8")
    assert "setFitMode(mode)" in readme
    assert "RuntimeError" in readme
    assert "构造后 `setFitMode` 改不了参数化" not in readme, (
        "example/README 仍有旧版 setFitMode 描述（应更新为 fail-fast）"
    )
