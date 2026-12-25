#!/usr/bin/env python3
"""校验 pytest 迁移映射（tests/migration_map.yaml）与旧/新测试集合的一致性。

背景：doc/pytest-development-guide.md §9.3 要求建立机器可读 invariant 清单：
  * 73 个旧测试文件全部有归属；
  * 每个旧测试函数都有新目标（或显式 ``replaced_by`` 说明）；
  * 每个映射的新 ``file::test`` 在 pytest 收集结果中存在；
  * 每个新收集用例要么被映射、要么在 ``new_invariants``（Track B 新增）里，
    要么在 ``unmapped_new`` 里带理由显式列出；
  * 旧根 ``tests/test_*.py`` 迁移完成后应清理（strict 作为 gap 报出）。

旧测试清单来源：
  * 迁移期：``git show HEAD:tests/<oldfile>``（不依赖工作树旧文件是否已删）；
  * 旧根文件删除/提交后（或 fresh clone / 仅同步 tests+scripts）：回退到入库快照
    ``tests/baselines/old_test_functions.json``（73 文件/569 函数；不再依赖 build/ 产物）。

新测试清单来自一次真实收集：
    CTPWA_DEVICE=cpu CTPWA_QUIET=1 python3 -m pytest tests --collect-only -q

用法::

    python3 scripts/check_test_migration.py              # 人类可读摘要（有 gap 仍 exit 0）
    python3 scripts/check_test_migration.py --strict     # 有 gap 则 exit 1
    python3 scripts/check_test_migration.py --json       # 机器可读 JSON
    python3 scripts/check_test_migration.py --strict --json
    python3 scripts/check_test_migration.py --collected-file build/pytest-artifacts/new_collected.txt

退出码：0 = 完成（非 strict 允许 gap）；1 = strict 且存在 gap；2 = 结构/工具错误。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML 是仓库依赖
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAP = REPO_ROOT / "tests" / "migration_map.yaml"
OLD_SNAPSHOT = REPO_ROOT / "tests" / "baselines" / "old_test_functions.json"

_OLD_FILE_RE = re.compile(r"^tests/test_[^/]+\.py$")
_OLD_TEST_DEF_RE = re.compile(r"^def (test_\w+)\s*\(", re.M)
_NODEID_OLD_ROOT_RE = re.compile(r"^tests/test_[^/]+\.py::")
_NEW_DIRS = ("debug", "functional", "scenarios", "contracts", "hardware", "rootio")
_TARGET_RE = re.compile(r"^(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)$")
_ALLOWED_LAYERS = ("debug", "functional", "scenario", "contracts", "hardware")


# ---------------------------------------------------------------------------
# 数据收集
# ---------------------------------------------------------------------------
def _run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd, cwd=str(cwd), env=env, capture_output=True, text=True,
    )


def _read_old_snapshot(path: Path) -> dict[str, list[str]] | None:
    """读取入库旧测试快照 ``{old_path: [test_fn, ...]}``；不存在返回 None。"""
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} 顶层必须是 JSON object")
    inv: dict[str, list[str]] = {}
    for rel, fns in sorted(data.items()):
        if not _OLD_FILE_RE.match(rel):
            continue
        if not isinstance(fns, list) or not all(isinstance(x, str) for x in fns):
            raise RuntimeError(f"{path}: {rel} 的函数清单必须是字符串 list")
        inv[rel] = list(fns)
    if not inv:
        raise RuntimeError(f"{path} 未包含任何 tests/test_*.py 旧测试函数")
    return inv


def load_old_inventory(root: Path) -> tuple[dict[str, list[str]], str, list[str]]:
    """解析 73 个旧根测试文件 → ``({old_file: [test_fn, ...]}, source, warnings)``。

    迁移期优先用 ``git show HEAD:tests/<oldfile>``（以 HEAD 自校验）；旧根文件删除并
    提交后（或 fresh clone/仅同步 tests+scripts）回退到入库快照
    ``tests/baselines/old_test_functions.json``。两者都不可用才失败。
    """
    warnings: list[str] = []
    snapshot = _read_old_snapshot(root / "tests" / "baselines" / "old_test_functions.json")

    git_inventory: dict[str, list[str]] | None = None
    try:
        tree = _run(["git", "ls-tree", "-r", "--name-only", "HEAD", "tests/"], root)
    except OSError:
        tree = None
    if tree is not None and tree.returncode == 0:
        old_files = sorted(
            f for f in tree.stdout.splitlines() if _OLD_FILE_RE.match(f.strip())
        )
        if old_files:
            parsed: dict[str, list[str]] = {}
            ok = True
            for rel in old_files:
                try:
                    shown = _run(["git", "show", f"HEAD:{rel}"], root)
                except OSError:
                    ok = False
                    break
                if shown.returncode != 0:
                    ok = False
                    break
                parsed[rel] = _OLD_TEST_DEF_RE.findall(shown.stdout)
            if ok:
                git_inventory = parsed

    if git_inventory is not None:
        if snapshot is not None and snapshot != git_inventory:
            warnings.append(
                "tests/baselines/old_test_functions.json 与 git HEAD 旧测试清单不一致；"
                "以 git HEAD 为准（请更新入库快照）"
            )
        source = (
            "git HEAD + tests/baselines/old_test_functions.json"
            if snapshot is not None else "git HEAD"
        )
        return git_inventory, source, warnings
    if snapshot is not None:
        return snapshot, "tests/baselines/old_test_functions.json", warnings
    raise RuntimeError(
        "无法获取旧测试清单：git HEAD 无旧 tests/test_*.py，且缺少入库快照 "
        f"{OLD_SNAPSHOT.relative_to(REPO_ROOT)}"
    )


def canonical_nodeid(nodeid: str) -> tuple[str, str]:
    """``tests/x.py::test_a[p]`` → ``("tests/x.py", "test_a")``（去掉参数化后缀）。"""
    file_part, test_part = nodeid.split("::", 1)
    test_part = test_part.split("[", 1)[0].strip()
    return file_part, test_part


def collect_new_tests(
    root: Path, collected_file: str | None = None
) -> tuple[list[str], dict[str, set[str]], dict[str, str], list[str]]:
    """收集新测试目录的用例。

    返回 ``(raw_nodeids, defs_by_file, file_to_case_count, warnings)``；
    排除了旧根 ``tests/test_*.py``（迁移期仍可能留在工作树）。
    """
    warnings: list[str] = []
    if collected_file:
        text = Path(collected_file).read_text(encoding="utf-8")
        rc = 0
        stderr = ""
    else:
        env = dict(os.environ)
        env["CTPWA_DEVICE"] = "cpu"
        env["CTPWA_QUIET"] = "1"
        proc = _run(
            [sys.executable, "-m", "pytest", "tests", "--collect-only", "-q"],
            root,
            env=env,
        )
        text, rc, stderr = proc.stdout, proc.returncode, proc.stderr
    if rc != 0:
        raise RuntimeError(
            "pytest --collect-only 失败（rc=%d）:\n%s\n%s"
            % (rc, text[-2000:], stderr[-2000:])
        )

    nodeids: list[str] = []
    defs_by_file: dict[str, set[str]] = defaultdict(set)
    case_count: dict[str, int] = defaultdict(int)
    for raw in text.splitlines():
        line = raw.strip()
        if "::" not in line:
            continue
        if _NODEID_OLD_ROOT_RE.match(line):
            continue  # 旧根测试（迁移期残留）不计入新收集集合
        if not line.startswith("tests/"):
            continue
        file_part, test_part = canonical_nodeid(line)
        nodeids.append(line)
        defs_by_file[file_part].add(test_part)
        case_count[file_part] += 1

    # 磁盘上有、但收集不到的新测试文件（importorskip / 条件收集等）
    on_disk: list[str] = []
    for sub in _NEW_DIRS:
        base = root / "tests" / sub
        if base.is_dir():
            for p in base.rglob("test_*.py"):
                on_disk.append(p.relative_to(root).as_posix())
    uncollected = sorted(set(on_disk) - set(defs_by_file))
    if uncollected:
        warnings.append(
            f"{len(uncollected)} 个新测试文件未收集到任何用例（可能 importorskip/条件收集）: "
            + ", ".join(uncollected)
        )
    return nodeids, defs_by_file, case_count, warnings


# ---------------------------------------------------------------------------
# 映射校验
# ---------------------------------------------------------------------------
def _normalize_target(raw) -> tuple[str | None, str | None]:
    """把映射目标规范化为 (file::test, error)。"""
    if isinstance(raw, str):
        raw = raw.strip()
    if not isinstance(raw, str) or not raw:
        return None, f"映射目标不是非空字符串: {raw!r}"
    m = _TARGET_RE.match(raw)
    if not m:
        return None, f"映射目标格式应为 tests/<dir>/<file>.py::<test_fn>: {raw!r}"
    file_part, test_part = m.group(1), m.group(2)
    if _OLD_FILE_RE.match(file_part):
        return None, f"映射目标不得指向旧根 tests/test_*.py: {raw!r}"
    return f"{file_part}::{test_part}", None


def _normalize_invariant(raw) -> tuple[str | None, str | None]:
    """new_invariants/unmapped_new 条目支持字符串或 dict（test + source/note/reason）。"""
    if isinstance(raw, str):
        target = raw.strip()
    elif isinstance(raw, dict):
        target = raw.get("test")
        if not isinstance(target, str) or not target.strip():
            return None, f"条目缺少非空 test 字段: {raw!r}"
        target = target.strip()
    else:
        return None, f"条目应为字符串或 dict: {raw!r}"
    m = _TARGET_RE.match(target)
    if not m:
        return None, f"条目格式应为 tests/<dir>/<file>.py::<test_fn>: {target!r}"
    if _OLD_FILE_RE.match(m.group(1)):
        return None, f"条目不得指向旧根 tests/test_*.py: {target!r}"
    return f"{m.group(1)}::{m.group(2)}", None


def _normalize_invariant_file(raw) -> tuple[str | None, str | None]:
    """new_invariants 支持文件级条目 ``{file: "tests/<dir>/<file>.py", ...}``（Track B 新文件）。"""
    if not isinstance(raw, dict) or "file" not in raw:
        return None, None
    file_rel = raw.get("file")
    if not isinstance(file_rel, str) or not file_rel.strip():
        return None, f"file 级 new_invariants 条目缺少非空 file: {raw!r}"
    file_rel = file_rel.strip()
    if not re.match(
        r"^tests/(debug|functional|scenarios|contracts|hardware|rootio)/"
        r"[A-Za-z0-9_./-]+\.py$",
        file_rel,
    ):
        return None, f"file 级条目格式应为 tests/<dir>/<file>.py: {file_rel!r}"
    return file_rel, None


def _defined_test_names(path: Path) -> set[str] | None:
    """静态读取文件里定义的 ``def test_*``（仅用于诊断：目标定义了但未被收集）。"""
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return set(re.findall(r"^\s*(?:async\s+)?def (test_\w+)\s*\(", text, flags=re.M))


def validate_map(
    root: Path,
    map_path: Path,
    old_inventory: dict[str, list[str]],
    old_source: str,
    new_cases: list[str],
    new_defs: dict[str, set[str]],
    case_count: dict[str, int],
    collect_warnings: list[str],
) -> dict:
    """执行全部校验，返回结构化报告（stats + gaps + warnings）。"""
    gaps: dict[str, list] = defaultdict(list)
    warnings: list[str] = list(collect_warnings)
    if yaml is None:
        raise RuntimeError("缺少 PyYAML，无法读取 migration_map.yaml")
    if not map_path.exists():
        raise RuntimeError(f"迁移映射文件不存在: {map_path}")
    data = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RuntimeError(f"{map_path} 顶层必须是 mapping")
    for key in ("old_files", "new_invariants"):
        if key not in data:
            raise RuntimeError(f"{map_path} 缺少顶层字段 {key!r}")
    old_files_map = data["old_files"]
    if not isinstance(old_files_map, dict):
        raise RuntimeError("old_files 必须是 mapping")
    new_invariants = data.get("new_invariants") or []
    unmapped_new = data.get("unmapped_new") or []
    if not isinstance(new_invariants, list):
        raise RuntimeError("new_invariants 必须是 list")
    if not isinstance(unmapped_new, list):
        raise RuntimeError("unmapped_new 必须是 list")

    collected_targets: set[str] = set()
    collected_files_with_cases: set[str] = set()
    for file_part, fns in new_defs.items():
        collected_files_with_cases.add(file_part)
        for fn in fns:
            collected_targets.add(f"{file_part}::{fn}")

    # ---- 旧 → 新 ----
    old_set = set(old_inventory)
    map_set = set(old_files_map)
    for rel in sorted(old_set - map_set):
        gaps["old_file_missing"].append(rel)
    for rel in sorted(map_set - old_set):
        gaps["old_file_extra"].append(rel)

    mapped_targets: set[str] = set()
    mapped_from_map: dict[str, list[str]] = defaultdict(list)  # target -> old test refs
    old_tests_total = sum(len(v) for v in old_inventory.values())
    old_tests_mapped = 0
    old_tests_replaced = 0
    old_tests_unmapped: list[str] = []
    files_covered = 0

    for rel in sorted(old_set & map_set):
        entry = old_files_map[rel]
        if not isinstance(entry, dict):
            gaps["map_entry_invalid"].append(f"{rel}: 条目必须是 mapping")
            continue
        old_fns = old_inventory[rel]
        layer = entry.get("layer")
        if not isinstance(layer, str) or layer not in _ALLOWED_LAYERS:
            gaps["map_entry_invalid"].append(
                f"{rel}: layer 应为 {list(_ALLOWED_LAYERS)} 之一，实际 {layer!r}"
            )
        layer_list = entry.get("layers")
        if layer_list is not None:
            if (
                not isinstance(layer_list, list)
                or not layer_list
                or any(not isinstance(x, str) or x not in _ALLOWED_LAYERS for x in layer_list)
                or len(set(layer_list)) != len(layer_list)
            ):
                gaps["map_entry_invalid"].append(
                    f"{rel}: layers 应为 {list(_ALLOWED_LAYERS)} 的非空去重 list，"
                    f"实际 {layer_list!r}"
                )
            elif isinstance(layer, str) and layer not in layer_list:
                gaps["map_entry_invalid"].append(
                    f"{rel}: layer={layer!r} 不在 layers={layer_list} 中"
                )
        new_files = entry.get("new_files")
        if not isinstance(new_files, list) or not all(isinstance(x, str) for x in new_files):
            gaps["map_entry_invalid"].append(f"{rel}: new_files 必须是字符串 list")
            new_files = []
        for nf in new_files:
            if not (root / nf).is_file():
                gaps["new_file_missing"].append(f"{rel}: {nf}")
        tests_map = entry.get("tests")
        if not isinstance(tests_map, dict):
            gaps["map_entry_invalid"].append(f"{rel}: tests 必须是 mapping")
            tests_map = {}
        replaced_by = entry.get("replaced_by") or {}
        if not isinstance(replaced_by, dict):
            gaps["map_entry_invalid"].append(f"{rel}: replaced_by 必须是 mapping")
            replaced_by = {}

        for fn in sorted(set(tests_map) - set(old_fns)):
            gaps["map_extra_old_test"].append(f"{rel}::{fn}")
        for fn in sorted(set(replaced_by) - set(old_fns)):
            gaps["map_extra_old_test"].append(f"{rel}::{fn} (replaced_by)")

        file_actually_mapped = 0
        target_files_for_file: set[str] = set()
        for fn in old_fns:
            raw_targets = tests_map.get(fn, [])
            if raw_targets is None:
                raw_targets = []
            if not isinstance(raw_targets, list):
                gaps["map_entry_invalid"].append(f"{rel}::{fn}: 目标必须是 list")
                raw_targets = []
            good_targets: list[str] = []
            for raw in raw_targets:
                target, err = _normalize_target(raw)
                if err:
                    gaps["target_invalid"].append(f"{rel}::{fn}: {err}")
                    continue
                file_part, test_fn = target.split("::", 1)
                if file_part not in collected_files_with_cases:
                    if (root / file_part).is_file():
                        gaps["mapping_target_file_not_collected"].append(
                            f"{rel}::{fn} -> {target}"
                        )
                    else:
                        gaps["mapping_target_missing_file"].append(
                            f"{rel}::{fn} -> {target}"
                        )
                    continue
                if test_fn not in new_defs.get(file_part, set()):
                    defined = _defined_test_names(root / file_part)
                    hint = ""
                    if defined is not None and test_fn in defined:
                        hint = "（文件里有定义但未被收集：importorskip/条件收集？）"
                    elif defined is not None and test_fn not in defined:
                        hint = "（文件里没有该 test 定义）"
                    gaps["mapping_target_not_collected"].append(
                        f"{rel}::{fn} -> {target}{hint}"
                    )
                    continue
                good_targets.append(target)
                mapped_targets.add(target)
                mapped_from_map[target].append(f"{rel}::{fn}")
                target_files_for_file.add(file_part)
            if good_targets:
                old_tests_mapped += 1
                file_actually_mapped += 1
            elif fn in replaced_by:
                reason = replaced_by.get(fn)
                if not isinstance(reason, str) or not reason.strip():
                    gaps["replaced_by_missing_reason"].append(f"{rel}::{fn}")
                else:
                    old_tests_replaced += 1
                    file_actually_mapped += 1
                    if fn in tests_map and raw_targets:
                        gaps["map_entry_invalid"].append(
                            f"{rel}::{fn}: 同时给了目标和 replaced_by"
                        )
            else:
                gaps["old_test_unmapped"].append(f"{rel}::{fn}")
                old_tests_unmapped.append(f"{rel}::{fn}")
        # new_files 必须等于实际目标文件集合（replaced_by 条目可把替代文件列进 new_files，
        # 但此时应把替代目标写进 tests；否则 new_files 为空）。
        if set(new_files) != target_files_for_file:
            gaps["new_files_mismatch"].append(
                f"{rel}: new_files={sorted(set(new_files))} 与目标文件集合 "
                f"{sorted(target_files_for_file)} 不一致"
            )
        if file_actually_mapped == len(old_fns) and old_fns:
            files_covered += 1
        elif not old_fns:
            warnings.append(f"{rel}: 旧文件未解析到任何 test_* 函数（请核对）")

    # ---- new_invariants / unmapped_new ----
    invariant_targets: set[str] = set()
    invariant_files: set[str] = set()
    invariant_entries = 0
    for entry in new_invariants:
        invariant_entries += 1
        file_rel, file_err = _normalize_invariant_file(entry)
        if file_err:
            gaps["new_invariant_invalid"].append(file_err)
            continue
        if file_rel is not None:
            if not (root / file_rel).is_file():
                gaps["new_invariant_file_missing"].append(file_rel)
                continue
            invariant_files.add(file_rel)
            file_targets = {
                f"{file_rel}::{fn}" for fn in new_defs.get(file_rel, set())
            }
            if not file_targets:
                warnings.append(
                    f"file 级 new_invariants 条目 {file_rel} 没有收集到任何用例"
                )
            invariant_targets |= file_targets
            continue
        target, err = _normalize_invariant(entry)
        if err:
            gaps["new_invariant_invalid"].append(err)
            continue
        if target in invariant_targets:
            gaps["new_invariant_duplicate"].append(target)
        invariant_targets.add(target)
        if target not in collected_targets:
            gaps["new_invariant_not_collected"].append(target)
    unmapped_targets: set[str] = set()
    for entry in unmapped_new:
        target, err = _normalize_invariant(entry)
        if err:
            gaps["unmapped_new_invalid"].append(err)
            continue
        if isinstance(entry, dict):
            reason = entry.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                gaps["unmapped_new_missing_reason"].append(target)
        else:
            gaps["unmapped_new_missing_reason"].append(f"{target}（需 dict 并给 reason）")
        if target in unmapped_targets:
            gaps["unmapped_new_duplicate"].append(target)
        unmapped_targets.add(target)
        if target not in collected_targets:
            gaps["unmapped_new_not_collected"].append(target)

    # ---- 新收集用例覆盖 ----
    mapped_collected = mapped_targets & collected_targets
    covered_by_invariants = invariant_targets & collected_targets
    covered_by_unmapped = unmapped_targets & collected_targets
    uncovered = sorted(
        collected_targets - mapped_collected - covered_by_invariants - covered_by_unmapped
    )
    for target in uncovered:
        gaps["new_test_uncovered"].append(target)

    # 一个 target 被多个旧测试引用（合并场景允许，但记录）
    for target, refs in sorted(mapped_from_map.items()):
        if len(refs) > 1:
            warnings.append(f"新测试被多个旧测试映射: {target} <- {', '.join(refs)}")

    # 旧根 tests/test_*.py 是否已清理
    old_root_remaining = sorted(
        p.relative_to(root).as_posix() for p in (root / "tests").glob("test_*.py")
    )
    if old_root_remaining:
        gaps["old_root_files_remaining"] = old_root_remaining

    # 结构/完整性硬缺口（非 strict 也算失败信号，但 exit 仍按 strict 语义）
    hard_gaps = {
        "old_file_missing",
        "old_file_extra",
        "map_entry_invalid",
        "target_invalid",
    }

    new_files_on_disk = sorted({
        p.relative_to(root).as_posix()
        for sub in _NEW_DIRS
        if (root / "tests" / sub).is_dir()
        for p in (root / "tests" / sub).rglob("test_*.py")
    })
    stats = {
        "old_files_total": len(old_set),
        "old_files_covered": files_covered,
        "old_tests_total": old_tests_total,
        "old_tests_mapped": old_tests_mapped,
        "old_tests_replaced_by": old_tests_replaced,
        "old_tests_unmapped": len(old_tests_unmapped),
        "new_files_on_disk": len(new_files_on_disk),
        "new_files_collected": len(collected_files_with_cases),
        "new_cases_collected": sum(case_count.values()),
        "new_tests_collected": len(collected_targets),
        "new_tests_mapped": len(mapped_collected),
        "new_tests_new_invariants": len(covered_by_invariants),
        "new_tests_unmapped_new": len(covered_by_unmapped),
        "new_tests_uncovered": len(uncovered),
        "invariants_total": len(invariant_targets),
        "invariant_entries": invariant_entries,
        "invariant_files": sorted(invariant_files),
        "old_root_files_remaining": len(old_root_remaining),
        "collect_backend": "cpu",
        "old_inventory_source": old_source,
    }
    structural_gap_count = sum(
        len(v) for k, v in gaps.items() if k in hard_gaps
    )
    return {
        "ok": not gaps,
        "strict_pass": not gaps,
        "structural_ok": structural_gap_count == 0,
        "stats": stats,
        "gaps": {k: v for k, v in sorted(gaps.items()) if v},
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_human(report: dict, strict: bool) -> None:
    s = report["stats"]
    print("== pytest migration invariant check ==")
    print(
        f"old files : {s['old_files_covered']}/{s['old_files_total']} fully mapped "
        f"(inventory: {s['old_inventory_source']})"
    )
    print(
        f"old tests : {s['old_tests_mapped']} mapped + {s['old_tests_replaced_by']} replaced_by "
        f"= {s['old_tests_mapped'] + s['old_tests_replaced_by']}/{s['old_tests_total']} "
        f"(unmapped {s['old_tests_unmapped']})"
    )
    print(
        f"new tests : {s['new_cases_collected']} cases / {s['new_tests_collected']} funcs "
        f"in {s['new_files_collected']} collected files"
    )
    print(
        f"coverage  : mapped {s['new_tests_mapped']} + new_invariants {s['new_tests_new_invariants']} "
        f"+ unmapped_new {s['new_tests_unmapped_new']} "
        f"= {s['new_tests_mapped'] + s['new_tests_new_invariants'] + s['new_tests_unmapped_new']}/"
        f"{s['new_tests_collected']} (uncovered {s['new_tests_uncovered']})"
    )
    print(
        f"old root  : {s['old_root_files_remaining']} tests/test_*.py 仍留在工作树"
        + ("（strict 要求清理）" if s["old_root_files_remaining"] else "（已清理）")
    )
    print(f"result    : {'OK' if report['ok'] else 'GAPS'} (strict={strict})")
    if report["warnings"]:
        print("\n-- warnings --")
        for w in report["warnings"]:
            print(f"  ! {w}")
    for key, items in report["gaps"].items():
        print(f"\n-- gap: {key} ({len(items)}) --")
        for item in items:
            print(f"  - {item}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", default=str(DEFAULT_MAP), help="migration_map.yaml 路径")
    parser.add_argument("--root", default=str(REPO_ROOT), help="仓库根目录")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--strict", action="store_true", help="存在 gap 时以非零退出")
    parser.add_argument(
        "--collected-file",
        default=None,
        help="复用已保存的 `pytest --collect-only -q` 输出（不再启动 pytest）",
    )
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    map_path = Path(args.map)
    if not map_path.is_absolute():
        map_path = root / map_path

    try:
        old_inventory, old_source, inv_warnings = load_old_inventory(root)
        new_cases, new_defs, case_count, collect_warnings = collect_new_tests(
            root, args.collected_file
        )
        report = validate_map(
            root,
            map_path,
            old_inventory,
            old_source,
            new_cases,
            new_defs,
            case_count,
            inv_warnings + collect_warnings,
        )
    except Exception as exc:  # noqa: BLE001 - CLI 需给清晰硬错误
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report, args.strict)
    if not report["structural_ok"]:
        return 2
    if args.strict and not report["strict_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
