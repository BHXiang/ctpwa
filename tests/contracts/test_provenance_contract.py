"""Contracts：provenance 记录/校验合同（guide §7.4.3，CUDA arch/device 校验）。

纯函数单测（不触发构建/GPU）：验证 ``compare_provenance`` 能抓
1. sm_80 构建误跑 sm_120 的**目标架构不兼容**；
2. 本机→集群换卡重建时默认放行（硬件不同但构建与设备匹配），
   ``require_same_hardware=True`` 时严格比对设备/构建目标；
3. commit、tests 树、build_info 等原有字段仍生效，且 ``collect_provenance``
   输出包含 CUDA ``build_targets``（fatbin/env 记录）。
"""

from __future__ import annotations

import copy

import pytest

from support.paths import REPO_ROOT
from support.provenance import collect_provenance, compare_provenance


def _base_prov() -> dict:
    return {
        "schema": 1,
        "git": {"head": "a" * 40, "dirty": False, "status": []},
        "tests_tree": {"sha256": "b" * 64, "files": 100},
        "build": {
            "backend": "cuda",
            "build_info": {
                "backend": "cuda",
                "precision": "double",
                "complex_bytes": 16,
                "has_cuda": True,
                "git_revision": "a" * 40,
                "build_time": "2026-12-20T00:00:00Z",
            },
        },
        "cuda": {
            "torch_cuda_arch_list": "12.0",
            "cuda_available": True,
            "device_count": 1,
            "devices": [
                {"index": 0, "name": "NVIDIA GeForce RTX 5060", "capability": "sm120", "total_gb": 8.0}
            ],
            "build_targets": {
                "so_path": "ctpwa/_cuda.so",
                "exists": True,
                "mtime": "2026-12-20T00:00:00+00:00",
                "source": "cuobjdump",
                "arches": ["sm_120"],
            },
        },
    }


def test_compare_provenance_checks_cuda_build_targets_against_devices():
    expected = _base_prov()
    actual = _base_prov()
    # 同架构 → 无问题
    assert compare_provenance(expected, actual) == []

    # sm_80 的 _cuda.so 拿到 sm_120 卡上跑：必须报架构不兼容
    stale = _base_prov()
    stale["cuda"]["build_targets"]["arches"] = ["sm_80"]
    stale["cuda"]["torch_cuda_arch_list"] = "8.0"
    problems = compare_provenance(expected, stale)
    assert any("CUDA 架构不匹配" in p and "sm_120" in p and "sm_80" in p for p in problems), problems

    # 构建目标包含多架构（fatbin 同时带 sm_80/sm_120）→ 覆盖设备，放行
    multi = _base_prov()
    multi["cuda"]["build_targets"]["arches"] = ["sm_80", "sm_120"]
    assert compare_provenance(expected, multi) == []


def test_compare_provenance_hardware_change_allowed_but_strict_flags():
    expected = _base_prov()
    # 本机 RTX 5060(sm120) → 集群 A100(sm80)，集群按目标架构重建：默认应放行
    cluster = _base_prov()
    cluster["cuda"]["devices"] = [
        {"index": 0, "name": "NVIDIA A100-SXM4-40GB", "capability": "sm80", "total_gb": 40.0}
    ]
    cluster["cuda"]["device_count"] = 1
    cluster["cuda"]["build_targets"]["arches"] = ["sm_80"]
    cluster["cuda"]["torch_cuda_arch_list"] = "8.0"
    assert compare_provenance(expected, cluster) == []

    strict = compare_provenance(expected, cluster, require_same_hardware=True)
    assert any("CUDA 设备不一致" in p for p in strict), strict
    assert any("构建目标架构不一致" in p for p in strict), strict

    # 严格模式下硬件完全相同 → 通过
    assert compare_provenance(expected, copy.deepcopy(expected), require_same_hardware=True) == []


def test_compare_provenance_keeps_commit_tree_and_build_checks():
    expected = _base_prov()
    actual = _base_prov()
    actual["git"]["head"] = "c" * 40
    actual["tests_tree"]["sha256"] = "d" * 64
    actual["build"]["build_info"]["precision"] = "float"
    actual["build"]["build_info"]["git_revision"] = "c" * 40
    problems = compare_provenance(expected, actual)
    assert any("git head 不一致" in p for p in problems), problems
    assert any("tests 树 hash 不一致" in p for p in problems), problems
    assert any("build_info.precision 不一致" in p for p in problems), problems
    assert any("build_info.git_revision 不一致" in p for p in problems), problems

    # dirty 后缀不应制造假 commit 不一致
    dirty = _base_prov()
    dirty["build"]["build_info"]["git_revision"] = "a" * 40 + "-dirty"
    assert compare_provenance(expected, dirty) == []


def test_collect_provenance_records_cuda_build_targets():
    """collect_provenance 必须带 CUDA build_targets 字段（架构可追溯）。"""
    info = collect_provenance()
    cuda = info.get("cuda") or {}
    bt = cuda.get("build_targets") or {}
    assert set(("so_path", "exists", "source", "arches", "mtime")) <= set(bt), bt
    # 本仓库当前工作树有 _cuda.so（CPU 构建也保留 sm_120 产物）；至少 schema 合法
    if bt.get("exists") and bt.get("arches"):
        assert all(a.startswith("sm_") for a in bt["arches"]), bt["arches"]
    # 工作树 dirty 时 build_info.git_revision 可能带 -dirty，compare 须能接受
    assert (REPO_ROOT / "tests").is_dir()
