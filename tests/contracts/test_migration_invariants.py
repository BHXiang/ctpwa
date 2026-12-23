"""Contracts：pytest 迁移 invariant 清单（guide §9.3）的快速结构/覆盖合同。

不启动 pytest 子进程、不跑任何行为测试，只读：

* ``tests/migration_map.yaml``（机器可读 old→new 映射 + ``new_invariants``）；
* 旧测试清单：迁移期来自 ``git show HEAD:tests/test_*.py``，旧根文件删除/提交后
  （或 fresh clone / 仅同步 tests+scripts）回退到入库快照
  ``tests/baselines/old_test_functions.json``（73 文件/569 函数）；
* 新目录 ``tests/{debug,functional,scenarios,contracts,hardware,rootio}/**/test_*.py``
  的静态 AST（收集 ``def test_*``）；``tests/rootio/`` 是 rootio v2 专用测试
  （不来自旧根测试迁移），在 ``new_invariants`` 里以 file 级条目登记。

校验内容：
  1. 73 个旧文件全部有归属，旧文件函数集合与 HEAD 一致；每个旧测试要么有非空
     新目标（``file::test`` 且目标真实定义），要么有显式 ``replaced_by`` 说明；
  2. 每个映射的新目标与 ``new_invariants`` / ``unmapped_new`` 条目合法；
  3. 每个新测试函数（静态扫描）都被映射、``new_invariants`` 或带理由的
     ``unmapped_new`` 覆盖——不静默丢覆盖；
  4. 迁移完成后旧根 ``tests/test_*.py`` 已清理（若仍在工作树，等待 lead 统一
     删除期间本用例 skip 并说明；strict 检查脚本会把它列为 gap）。

真实收集结果（含参数化/importorskip）的逐项校验由
``scripts/check_test_migration.py`` 负责（它会运行一次 ``pytest --collect-only``）。
"""

from __future__ import annotations

import ast
import json
import re
import subprocess

import pytest
import yaml

from support.paths import REPO_ROOT, TESTS_DIR

MAP_PATH = TESTS_DIR / "migration_map.yaml"
OLD_SNAPSHOT = TESTS_DIR / "baselines" / "old_test_functions.json"

_OLD_FILE_RE = re.compile(r"^tests/test_[^/]+\.py$")
_OLD_TEST_DEF_RE = re.compile(r"^def (test_\w+)\s*\(", re.M)
_TARGET_RE = re.compile(r"^(tests/[A-Za-z0-9_./-]+\.py)::([A-Za-z_]\w*)$")
_NEW_DIRS = ("debug", "functional", "scenarios", "contracts", "hardware", "rootio")
_ALLOWED_LAYERS = ("debug", "functional", "scenario", "contracts", "hardware")


# ---------------------------------------------------------------------------
# 数据读取（无 pytest 子进程）
# ---------------------------------------------------------------------------
def _read_old_snapshot() -> dict[str, list[str]] | None:
    """读取入库旧测试快照 ``tests/baselines/old_test_functions.json``。"""
    if not OLD_SNAPSHOT.is_file():
        return None
    data = json.loads(OLD_SNAPSHOT.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{OLD_SNAPSHOT.name} 顶层必须是 JSON object"
    inv: dict[str, list[str]] = {}
    for rel, fns in sorted(data.items()):
        if not _OLD_FILE_RE.match(rel):
            continue
        assert isinstance(fns, list) and all(isinstance(x, str) for x in fns), (
            f"{OLD_SNAPSHOT.name}: {rel} 的函数清单必须是字符串 list"
        )
        inv[rel] = list(fns)
    return inv


def _old_inventory() -> tuple[dict[str, list[str]], str]:
    """读取 73 个旧测试文件及其 test_* 函数。

    迁移期优先 ``git show HEAD:tests/test_*.py``（以 HEAD 自校验）；旧根文件删除并
    提交后（或 fresh clone/仅同步 tests+scripts）回退到入库快照
    ``tests/baselines/old_test_functions.json``。两者都不可用才失败。
    """
    snapshot = _read_old_snapshot()
    git_inventory: dict[str, list[str]] | None = None
    try:
        tree = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", "HEAD", "tests/"],
            cwd=str(REPO_ROOT), capture_output=True, text=True,
        )
    except OSError:
        tree = None
    if tree is not None and tree.returncode == 0:
        old_files = sorted(
            f for f in tree.stdout.splitlines() if _OLD_FILE_RE.match(f.strip())
        )
        if old_files:
            inv: dict[str, list[str]] = {}
            ok = True
            for rel in old_files:
                try:
                    shown = subprocess.run(
                        ["git", "show", f"HEAD:{rel}"],
                        cwd=str(REPO_ROOT), capture_output=True, text=True,
                    )
                except OSError:
                    ok = False
                    break
                if shown.returncode != 0:
                    ok = False
                    break
                inv[rel] = _OLD_TEST_DEF_RE.findall(shown.stdout)
            if ok:
                git_inventory = inv
    if git_inventory is not None:
        if snapshot is not None:
            assert snapshot == git_inventory, (
                "tests/baselines/old_test_functions.json 与 git HEAD 旧测试清单不一致；"
                "请更新入库快照"
            )
            return git_inventory, "git HEAD + tests/baselines/old_test_functions.json"
        return git_inventory, "git HEAD"
    if snapshot is not None:
        return snapshot, "tests/baselines/old_test_functions.json"
    pytest.fail(
        "无法获取旧测试清单：git HEAD 无旧 tests/test_*.py，且缺少入库快照 "
        "tests/baselines/old_test_functions.json"
    )


def _new_test_defs() -> dict[str, set[str]]:
    """静态扫描新测试目录：``{file: {test_fn, ...}}``（AST，不导入模块）。"""
    defs: dict[str, set[str]] = {}
    for sub in _NEW_DIRS:
        base = TESTS_DIR / sub
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("test_*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            names: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                    names.add(node.name)
            defs[rel] = names
    return defs


def _parse_target(raw) -> tuple[str, str] | None:
    """``tests/<dir>/<file>.py::test_fn`` → ``(file, fn)``；不合法返回 None。"""
    if not isinstance(raw, str):
        return None
    m = _TARGET_RE.match(raw.strip())
    if not m or _OLD_FILE_RE.match(m.group(1)):
        return None
    return m.group(1), m.group(2)


def _load_map() -> dict:
    assert MAP_PATH.is_file(), f"缺少迁移映射 {MAP_PATH}"
    data = yaml.safe_load(MAP_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "migration_map.yaml 顶层必须是 mapping"
    for key in ("old_files", "new_invariants"):
        assert key in data, f"migration_map.yaml 缺少 {key!r}"
    return data


def _invariant_entries(data: dict):
    """展开 new_invariants：返回 (per_test: set[str], file_level: set[str], entries)。"""
    per_test: set[str] = set()
    file_level: set[str] = set()
    entries = data.get("new_invariants") or []
    assert isinstance(entries, list), "new_invariants 必须是 list"
    for entry in entries:
        if isinstance(entry, dict) and "file" in entry and "test" not in entry:
            file_level.add(str(entry["file"]))
        elif isinstance(entry, str):
            per_test.add(entry)
        elif isinstance(entry, dict) and isinstance(entry.get("test"), str):
            per_test.add(entry["test"])
        else:
            pytest.fail(f"非法 new_invariants 条目: {entry!r}")
    return per_test, file_level, entries


# ---------------------------------------------------------------------------
# 1) 旧文件/旧测试 → 新目标覆盖
# ---------------------------------------------------------------------------
def test_migration_map_covers_all_73_old_files_and_tests():
    inventory, source = _old_inventory()
    assert len(inventory) == 73, f"git HEAD 旧测试文件应为 73 个（来源 {source}），实际 {len(inventory)}"
    assert sum(len(v) for v in inventory.values()) == 569, (
        "旧测试函数总数应为 569（以 git HEAD 自校验）"
    )

    data = _load_map()
    old_files = data["old_files"]
    assert isinstance(old_files, dict)
    assert set(old_files) == set(inventory), (
        f"old_files 与 HEAD 旧文件集合不一致：缺 {sorted(set(inventory)-set(old_files))}，"
        f"多 {sorted(set(old_files)-set(inventory))}"
    )

    new_defs = _new_test_defs()
    missing_targets: list[str] = []
    uncovered_old: list[str] = []
    bad_new_files: list[str] = []
    for rel, old_fns in sorted(inventory.items()):
        entry = old_files[rel]
        assert isinstance(entry, dict), f"{rel}: 条目必须是 mapping"
        assert entry.get("layer") in _ALLOWED_LAYERS, (
            f"{rel}: layer 应为 {list(_ALLOWED_LAYERS)} 之一，实际 {entry.get('layer')!r}"
        )
        layers = entry.get("layers")
        if layers is not None:
            assert (
                isinstance(layers, list)
                and layers
                and all(x in _ALLOWED_LAYERS for x in layers)
                and len(set(layers)) == len(layers)
            ), f"{rel}: layers 非法: {layers!r}"
            assert entry["layer"] in layers, (
                f"{rel}: layer={entry['layer']!r} 不在 layers={layers} 中"
            )
        new_files = entry.get("new_files")
        assert isinstance(new_files, list), f"{rel}: new_files 必须是 list"
        for nf in new_files:
            if not (REPO_ROOT / nf).is_file():
                bad_new_files.append(f"{rel} -> {nf}")

        tests_map = entry.get("tests") or {}
        replaced_by = entry.get("replaced_by") or {}
        assert isinstance(tests_map, dict), f"{rel}: tests 必须是 mapping"
        assert isinstance(replaced_by, dict), f"{rel}: replaced_by 必须是 mapping"
        # 旧测试函数集合不得被静默丢弃，也不得夹带旧文件里不存在的函数。
        for fn in old_fns:
            if fn in replaced_by:
                assert isinstance(replaced_by[fn], str) and replaced_by[fn].strip(), (
                    f"{rel}::{fn}: replaced_by 说明不能为空"
                )
                assert not tests_map.get(fn), f"{rel}::{fn}: 不能同时给目标和 replaced_by"
                continue
            targets = tests_map.get(fn)
            if not targets:
                uncovered_old.append(f"{rel}::{fn}")
                continue
            assert isinstance(targets, list), f"{rel}::{fn}: 目标必须是 list"
            for raw in targets:
                parsed = _parse_target(raw)
                assert parsed is not None, f"{rel}::{fn}: 非法目标 {raw!r}"
                tfile, tfn = parsed
                assert tfile in new_defs, f"{rel}::{fn}: 目标文件不在新目录/不存在: {tfile}"
                if tfn not in new_defs[tfile]:
                    missing_targets.append(f"{rel}::{fn} -> {raw}")
        extra = sorted(set(tests_map) - set(old_fns))
        assert not extra, f"{rel}: tests 含旧文件不存在的测试: {extra}"

        target_files = sorted({
            raw.split("::", 1)[0] for targets in tests_map.values() for raw in (targets or [])
        })
        assert set(new_files) == set(target_files), (
            f"{rel}: new_files={sorted(set(new_files))} 与实际目标文件 {target_files} 不一致"
        )

    assert not uncovered_old, f"以下旧测试没有目标也没有 replaced_by: {uncovered_old}"
    assert not missing_targets, f"以下映射目标在新文件中未定义: {missing_targets}"
    assert not bad_new_files, f"以下 new_files 不存在: {bad_new_files}"


# ---------------------------------------------------------------------------
# 2) new_invariants / unmapped_new 合法性
# ---------------------------------------------------------------------------
def test_new_invariants_and_unmapped_new_are_valid():
    data = _load_map()
    new_defs = _new_test_defs()
    per_test, file_level, entries = _invariant_entries(data)
    assert entries, "new_invariants 不能为空（Track B / debug smoke / 扩展合同需登记）"

    missing: list[str] = []
    for raw in sorted(per_test):
        parsed = _parse_target(raw)
        assert parsed is not None, f"new_invariants 非法条目: {raw!r}"
        tfile, tfn = parsed
        if tfile not in new_defs or tfn not in new_defs.get(tfile, set()):
            missing.append(raw)
    for f in sorted(file_level):
        assert (REPO_ROOT / f).is_file(), f"file 级 new_invariants 文件不存在: {f}"
        assert f in new_defs, f"file 级 new_invariants 文件不在新测试目录: {f}"
    assert not missing, f"new_invariants 指向未定义测试: {missing}"

    unmapped = data.get("unmapped_new") or []
    assert isinstance(unmapped, list), "unmapped_new 必须是 list"
    for entry in unmapped:
        assert isinstance(entry, dict), f"unmapped_new 条目需为 dict 并带 reason: {entry!r}"
        parsed = _parse_target(entry.get("test"))
        assert parsed is not None, f"unmapped_new 非法条目: {entry!r}"
        assert isinstance(entry.get("reason"), str) and entry["reason"].strip(), (
            f"unmapped_new 缺少 reason: {entry!r}"
        )
        tfile, tfn = parsed
        assert tfile in new_defs and tfn in new_defs[tfile], (
            f"unmapped_new 指向未定义测试: {entry['test']}"
        )


# ---------------------------------------------------------------------------
# 3) 每个新测试函数都必须被映射 / new_invariants / unmapped_new 覆盖
# ---------------------------------------------------------------------------
def test_every_new_test_function_is_accounted_for():
    data = _load_map()
    old_files = data["old_files"]
    new_defs = _new_test_defs()
    assert new_defs, "未发现任何新测试文件"

    mapped: set[str] = set()
    for rel, entry in old_files.items():
        for targets in (entry.get("tests") or {}).values():
            for raw in targets or []:
                parsed = _parse_target(raw)
                if parsed:
                    mapped.add(f"{parsed[0]}::{parsed[1]}")

    per_test, file_level, _ = _invariant_entries(data)
    invariants = set(per_test)
    for f in file_level:
        invariants |= {f"{f}::{fn}" for fn in new_defs.get(f, set())}

    unmapped: set[str] = set()
    for entry in data.get("unmapped_new") or []:
        parsed = _parse_target(entry.get("test") if isinstance(entry, dict) else None)
        if parsed:
            unmapped.add(f"{parsed[0]}::{parsed[1]}")

    all_new = {f"{f}::{fn}" for f, fns in new_defs.items() for fn in fns}
    uncovered = sorted(all_new - mapped - invariants - unmapped)
    assert not uncovered, (
        f"{len(uncovered)} 个新测试函数既未映射也未登记 new_invariants/unmapped_new: "
        f"{uncovered}"
    )

    # 目标/不变式不能 phantom：每个都被映射或登记。
    phantom = sorted((mapped | invariants) - all_new)
    assert not phantom, f"映射/不变式指向文件里不存在的 test_*: {phantom}"


# ---------------------------------------------------------------------------
# 4) 旧根 tests/test_*.py 清理状态（lead 统一删除后应 pass）
# ---------------------------------------------------------------------------
def test_old_root_test_files_removed():
    remaining = sorted(p.name for p in TESTS_DIR.glob("test_*.py"))
    if remaining:
        pytest.skip(
            f"旧根 tests/test_*.py 仍有 {len(remaining)} 个留在工作树（由 lead 迁移完成后统一删除）；"
            "strict 检查脚本已把它们列为 old_root_files_remaining gap。示例: "
            + ", ".join(remaining[:5])
        )
    assert not remaining
