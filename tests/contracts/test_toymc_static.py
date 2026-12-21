"""Contracts：独立 ToyMC / PhaseSpaceSource 的静态边界与元数据校验接线。

来源：``tests/test_phase3_toymc.py`` 的 2 个静态扫描用例。行为/过程测试在
``tests/functional/test_toymc_contract.py`` 与 ``tests/scenarios/test_toymc_process.py``。
"""

from __future__ import annotations

import re

from support.paths import REPO_ROOT
from support.static_audit import includes, read_repo, strip_comments


def test_phase3_io_does_not_depend_on_analysis_or_data_reader():
    """G3 静态边界：独立 ToyMC/来源实现不得依赖 Analysis.h / DataReader / 数据读取。"""
    files = [
        "include/io/PhaseSpaceSource.h",
        "include/io/TGenPhaseSpaceSource.h",
        "include/io/EventWriter.h",
        "include/io/ToyMC.h",
        "include/io/ToyMCBatchPlan.h",
        "include/io/GPUBatchSampler.h",
        "src/io/PhaseSpaceSource.cu",
        "src/io/TGenPhaseSpaceSource.cu",
        "src/io/EventWriter.cu",
        "src/io/GPUBatchSampler.cu",
        "src/io/ToyMC.cu",
    ]
    forbidden_inc = re.compile(r"(^|/)(Analysis\.h|DataReader\.h|IntensityEvaluator\.h|app/)")
    forbidden_code = re.compile(
        r"\b(readMomentaFromDat|readMomentaFromRoot|readWeightsFromFile|DataReader|"
        r"analysis::|EventData|FitSnapshot)\b"
    )
    for rel in files:
        p = REPO_ROOT / rel
        assert p.exists(), f"缺少 {rel}"
        for inc in includes(p):
            assert not forbidden_inc.search(inc), f"{rel} 不应 include {inc}"
        # 去注释后检查实现内没有数据读取/analysis 调用
        code = strip_comments(read_repo(rel))
        hits = forbidden_code.findall(code)
        assert not hits, f"{rel} 含禁止的 analysis/数据读取符号: {hits}"


def test_phase3_metadata_validation_wiring_static():
    """复审加固（task-44）：ToyMC/sampler 必须走共享元数据校验 helper，并逐批校验
    期望 order/frame；当前仅支持 mother_rest 参考系。"""
    phase_h = read_repo("include/io/PhaseSpaceSource.h")
    assert "validatePhaseSpaceSourceMetadata" in phase_h
    assert "validatePhaseSpaceReferenceFrame" in phase_h
    assert "kMotherRestFrameName" in phase_h and "mother_rest" in phase_h
    # helper 明确拒绝非 mother_rest frame 且提示仅支持 mother_rest
    assert "only '" in phase_h and "currently supported" in phase_h

    rs_h = read_repo("include/io/RejectionSampler.h")
    assert "expected_final_state_order" in rs_h and "expected_frame" in rs_h

    toy_cu = read_repo("src/io/ToyMC.cu")
    code_toy = strip_comments(toy_cu)
    assert code_toy.count("validatePhaseSpaceSourceMetadata") >= 2, (
        "ToyMC 构造与 runToyMCGenerate 应共用 validatePhaseSpaceSourceMetadata"
    )
    assert "expected_final_state_order" in code_toy
    assert "expected_frame" in code_toy
    assert "kMotherRestFrameName" in code_toy

    rs_cu = read_repo("src/io/RejectionSampler.cu")
    code_rs = strip_comments(rs_cu)
    for token in ("expected_final_state_order", "expected_frame",
                  "validatePhaseSpaceReferenceFrame", "batch_where",
                  "formatFinalStateOrder"):
        assert token in code_rs, f"RejectionSampler.cu 缺少逐批元数据校验 token: {token}"
