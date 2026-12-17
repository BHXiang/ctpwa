#!/usr/bin/env python3
"""M1 clean-parent (b901672) vs HEAD 的 A/B 驱动与比较器。

流程（默认全部执行，`--reuse` 只重跑比较）：

1. 在 clean-parent worktree（`build/ab_parent`，detached @ `b901672`）与当前 HEAD
   工作树上，分别以各自 `tests/` 为 cwd、各自仓库根为 `PYTHONPATH` 运行
   `scripts/ab_m1_capture.py`，抓取：
   - 17 配置的公开静态摘要 + `print*` 输出（B2 / K1_1410 / M1 新 API）；
   - 4 配置的 `writeResult` ROOT 输出（`is_saved_weight=0/1`）并提取对象/分支/数值。
2. 在两个环境分别用 `scripts/ab_fingerprint.py` 生成 7 配置数值指纹；
   比较 parent ↔ head，并分别与历史 `fingerprint-baseline-v0.3.27.json` 比较。
3. 比较并**分类**差异：
   - 预期有意差异（B2 theta 修正、`print(3)` 的 Theta params 段、`example` K1_1410
     恢复、M1 新增 API 字段、parent 无新字段）；
   - 非预期回归（任何未命中预期规则的字段/打印/ROOT/数值差异）。
4. 将**紧凑**产物写入 `tests/baselines/ab_m1/`（完整捕获与原始 ROOT 留在 ignored
   的 `build/ab_m1_artifacts/`，不提交、不复制大文件）。

可复现示例：
    # 构建 parent（一次性；独立 worktree / build 目录，不动主工作树）
    git worktree add --detach build/ab_parent b901672
    (cd build/ab_parent && CTPWA_BACKEND=cpu MAX_JOBS=4 python3 setup.py build_ext --inplace)
    # 运行 A/B（parent 与当前 HEAD 各自 .so 需已构建）
    python3 scripts/ab_m1_parent_vs_head.py
    # 只复用 build/ab_m1_artifacts/ 现有捕获重跑比较
    python3 scripts/ab_m1_parent_vs_head.py --reuse

退出码：0 = 无未预期差异（允许预期差异）；1 = 存在未预期回归或运行失败。
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ab_m1_capture as capmod  # noqa: E402  （同目录；只用常量/配置解析）

DEFAULT_STATIC_CONFIGS = list(capmod.DEFAULT_STATIC_CONFIGS)
DEFAULT_ROOT_CONFIGS = list(capmod.DEFAULT_ROOT_CONFIGS)
# 与 scripts/ab_fingerprint.py 的 DEFAULT_CONFIGS 一致（7 配置）
DEFAULT_FINGERPRINT_CONFIGS = ["simple", "with_trans", "flatte", "gs", "interp", "ident2", "ident3"]

# ab_fingerprint.py 的比较判据（见该脚本文件头）
FP_REL_TOL = 1e-7
FP_ATOL_SCALE = 1e-8
FP_ABS_FLOOR = 1e-10

# B2（DecayInfo theta 列表修正）预期差异：config -> 规则。
# 依据 doc/architecture-m1-baseline.md §3.7 与 doc/architecture-m1-notes.md §3.3。
B2_CONFIGS = {
    "with_trans": ("dedup", "旧版把 trans 重复的 K1_1410 theta 各列两次；HEAD 去重为 4 项"),
    "no_trans": ("dedup", "旧版把同名共振态 theta 各列两次；HEAD 去重为 4 项"),
    "constraints_fix": ("drop", "旧版把 fix_var 固定的 r1_mass 仍列为自由 theta；HEAD 不再列出"),
    "constraints_equal": ("drop", "旧版把 var_equal 的 ghost r2_mass 仍列为自由 theta；HEAD 不再列出"),
}
B2_DROP_NAMES = {"constraints_fix": ["r1_mass"], "constraints_equal": ["r2_mass"]}

# print(0/1/2/3)、printParamNames 中只随 B2 theta 修正变化的行
B2_PRINT_PATTERNS = [
    re.compile(r"^Constraints: .*Resonance theta: \d+ \(unique \d+\)$"),
    re.compile(r"^# param names: .*\| theta: \d+$"),
    re.compile(r"^\s*\[\s*\d+\]\s*\(theta\)\s+\S+$"),
    re.compile(r"^Theta params \(\d+\):$"),
]

# print(3) 在 HEAD 中于原输出末尾追加 `Theta params (N):` 段（含 0 项）；parent 无此段。
THETA_BLOCK_RE = re.compile(r"Theta params \(\d+\):(\n  \[\d+\] [^\n]+)*\n?$")


def strip_theta_block(text: str) -> str:
    """去掉 HEAD print(3) 末尾新增的 `Theta params (N):` 段（M1 打印增强）。"""
    m = THETA_BLOCK_RE.search(text)
    return text[:m.start()] if m else text


def difflines(a: str, b: str, a_name="parent", b_name="head", max_lines=120):
    d = list(difflib.unified_diff(a.splitlines(), b.splitlines(),
                                  a_name, b_name, lineterm="", n=2))
    return d[:max_lines]


def changed_lines(a: str, b: str):
    d = list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0))
    removed = [l[1:] for l in d if l.startswith("-") and not l.startswith("---")]
    added = [l[1:] for l in d if l.startswith("+") and not l.startswith("+++")]
    return removed, added


def canonical_sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# 运行捕获 / 指纹
# ---------------------------------------------------------------------------
def _env_for(root: Path):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    env["CTPWA_QUIET"] = "1"
    return env


def _run(cmd, cwd, env, log_path: Path):
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(f"$ cd {cwd}\n$ {' '.join(str(c) for c in cmd)}\n\n")
        lf.flush()
        p = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=lf,
                           stderr=subprocess.STDOUT, text=True)
    return p.returncode, round(time.time() - t0, 2)


def run_capture(label, root: Path, work_dir: Path, capture_script: Path,
                static_configs, root_configs, skip_static=False, skip_root=False):
    out_json = work_dir / f"capture_{label}.json"
    root_dir = work_dir / f"root_{label}"
    log_path = work_dir / f"capture_{label}.log"
    cmd = [sys.executable, str(capture_script), "--label", label,
           "--out", str(out_json), "--root-dir", str(root_dir),
           "--static-configs", ",".join(static_configs),
           "--root-configs", ",".join(root_configs)]
    if skip_static:
        cmd.append("--skip-static")
    if skip_root:
        cmd.append("--skip-root")
    rc, elapsed = _run(cmd, root / "tests", _env_for(root), log_path)
    if rc != 0:
        raise RuntimeError(f"capture({label}) failed rc={rc}; see {log_path}")
    cap = json.loads(out_json.read_text(encoding="utf-8"))
    # sanity：确认真加载了目标树的 ctpwa
    mod = Path(cap["ctpwa"]["file"]).resolve()
    if root.resolve() not in mod.parents:
        raise RuntimeError(f"capture({label}) loaded ctpwa from {mod}, expected under {root}")
    return cap, {"label": label, "root": str(root), "capture_json": str(out_json),
                 "root_dir": str(root_dir), "log": str(log_path),
                 "elapsed_s": elapsed, "command": cmd}


def run_fingerprint(label, root: Path, work_dir: Path, fp_script: Path, configs):
    out_json = work_dir / f"fingerprint_{label}.json"
    log_path = work_dir / f"fingerprint_{label}.log"
    cmd = [sys.executable, str(fp_script), "--out", str(out_json), "--configs", *configs]
    rc, elapsed = _run(cmd, root / "tests", _env_for(root), log_path)
    if rc != 0:
        raise RuntimeError(f"fingerprint({label}) failed rc={rc}; see {log_path}")
    data = json.loads(out_json.read_text(encoding="utf-8"))
    return data, {"label": label, "root": str(root), "fingerprint_json": str(out_json),
                  "log": str(log_path), "elapsed_s": elapsed, "command": cmd}


def run_fp_compare(fp_script: Path, a: Path, b: Path, out_txt: Path):
    cmd = [sys.executable, str(fp_script), "--compare", str(a), str(b)]
    p = subprocess.run(cmd, cwd=str(a.parent), capture_output=True, text=True)
    out_txt.write_text(f"$ python3 {fp_script} --compare {a} {b}\n\n" + p.stdout +
                       (f"\n[stderr]\n{p.stderr}" if p.stderr else ""), encoding="utf-8")
    return {"command": cmd, "returncode": p.returncode, "text_file": out_txt.name}


def fp_numeric_table(fp_a, fp_b):
    """按 ab_fingerprint 同一判据计算逐配置/字段 max|Δ| 与坏点数。"""
    ea = {e.get("config"): e for e in fp_a["entries"]}
    eb = {e.get("config"): e for e in fp_b["entries"]}
    out = {}
    bad_total = 0
    for name in sorted(set(ea) & set(eb)):
        x, y = ea[name], eb[name]
        fields = {}
        for field in ("nll", "grad", "hess"):
            if field not in x or field not in y:
                continue
            va = x[field] if isinstance(x[field], list) else [x[field]]
            vb = y[field] if isinstance(y[field], list) else [y[field]]
            skipped = ""
            if field == "grad" and x.get("n_vec") == 1 and len(va) > 1:
                va, vb = va[1:], vb[1:]
                skipped = "grad[0] skipped (single-coupling global phase)"
            if len(va) != len(vb):
                fields[field] = {"length_mismatch": [len(va), len(vb)], "bad": 1,
                                 "status": "MISMATCH"}
                bad_total += 1
                continue
            vscale = max((abs(v) for v in va), default=0.0)
            atol_eff = max(FP_ATOL_SCALE * vscale, FP_ABS_FLOOR)
            bad = 0
            max_abs = 0.0
            max_rel = 0.0
            for p, q in zip(va, vb):
                d = abs(p - q)
                scale = max(abs(p), abs(q))
                max_abs = max(max_abs, d)
                if scale > 0:
                    max_rel = max(max_rel, d / scale)
                if d > atol_eff + FP_REL_TOL * scale:
                    bad += 1
            bad_total += bad
            fields[field] = {"max_abs": max_abs, "max_rel": max_rel, "bad": bad,
                             "status": "ok" if bad == 0 else "MISMATCH",
                             "note": skipped}
        out[name] = {"n_vec": x.get("n_vec"), "n_theta": x.get("n_theta"),
                     "fields": fields}
    return {"configs": out, "bad_total": bad_total,
            "status": "ok" if bad_total == 0 else "mismatch",
            "criterion": {"rel_tol": FP_REL_TOL, "atol_scale": FP_ATOL_SCALE,
                          "abs_floor": FP_ABS_FLOOR}}


# ---------------------------------------------------------------------------
# 静态 / 打印比较
# ---------------------------------------------------------------------------
FIELD_ORDER = ["isValid", "nAmplitudes", "nFreeParams", "amplitudeNames",
               "resonanceNames", "paramNames", "resonanceParamNames",
               "hasCouplingMatrix", "exactchains", "amplitudes", "chains"]
EXAMPLE_ALLOWED_DIFF_FIELDS = {
    "nAmplitudes", "nFreeParams", "amplitudeNames", "resonanceNames",
    "paramNames", "resonanceParamNames", "amplitudes", "chains",
}
EXAMPLE_MUST_EQUAL_FIELDS = {"isValid", "hasCouplingMatrix", "exactchains"}

EXAMPLE_PRINT_ALLOWED = [
    # 总览/标题计数行（K1_1410 恢复后 Amplitudes/Param names/theta 计数变化）
    re.compile(r"^Chains: \d+ \| Amplitudes: \d+ \| Exact chains: \d+$"),
    re.compile(r"^Constraints: \d+ \| Param names: \d+ \| Resonance theta: \d+ \(unique \d+\)$"),
    re.compile(r"^# param names: .*$"),
    re.compile(r"^Amplitudes \(\d+\):$"),
    re.compile(r"^Param names \(\d+\):$"),
    re.compile(r"^Theta params \(\d+\):$"),
    re.compile(r"^\s+Amplitudes \(\d+\):$"),
    # K1_1410 恢复导致 R_Keta 链 waves 0→1 与列表重排
    re.compile(r"^Chain: .*\(ints=1 res=1 chains=1 waves=\d+\)$"),
    re.compile(r"^\s*\[\s*\d+\]\s*decay1_R_Keta_[01]: .*$"),
    re.compile(r"^\s*\[\s*\d+\]\s+.*$"),   # 重排/新增的振幅/参数/theta 条目（含 rho_770 等移位）
    re.compile(r"^.*K1_1410.*$"),
    re.compile(r"^.*K_1.*$"),
    re.compile(r"^.*R_Keta.*$"),
]


def _chain_field_diffs(pchains, hchains):
    diffs = []
    if len(pchains) != len(hchains):
        return [{"field": "chain_count", "parent": len(pchains), "head": len(hchains)}]
    for i, (a, b) in enumerate(zip(pchains, hchains)):
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                diffs.append({"chain_index": i, "field": k,
                              "parent": a.get(k), "head": b.get(k)})
    return diffs


def _b2_rparam_relation(cfg, parent_names, head_names):
    """检查 parent→head 的 resonanceParamNames 是否确实是文档所述 B2 修正。"""
    if cfg not in B2_CONFIGS:
        return False
    kind = B2_CONFIGS[cfg][0]
    if not isinstance(parent_names, list) or not isinstance(head_names, list):
        return False
    if kind == "dedup":
        return head_names == list(dict.fromkeys(parent_names)) and len(head_names) < len(parent_names)
    if kind == "drop":
        drops = set(B2_DROP_NAMES[cfg])
        return head_names == [n for n in parent_names if n not in drops] and len(head_names) < len(parent_names)
    return False


def _classify_b2_print(a, b):
    """B2 配置的打印差异是否只由 theta 计数/列表引起。"""
    removed, added = changed_lines(a, b)
    if not removed and not added:
        return True
    # print(3) 的 Theta params 段是独立预期扩展，先剥掉再看剩余行
    a2, b2 = strip_theta_block(a), strip_theta_block(b)
    if a2 == b2:
        return True
    r2, a2l = changed_lines(a2, b2)
    for line in r2 + a2l:
        if not any(p.match(line) for p in B2_PRINT_PATTERNS):
            return False
    return True


def _classify_example_print(a, b):
    removed, added = changed_lines(a, b)
    for line in removed + added:
        if not any(p.match(line) for p in EXAMPLE_PRINT_ALLOWED):
            return False
    return True


def _check_example_evidence(pc, hc):
    """验证 example 的差异确实来自 K1_1410 恢复（而不是其它回归）。"""
    problems = []
    pf, hf = pc["fields"], hc["fields"]
    for f in EXAMPLE_MUST_EQUAL_FIELDS:
        if pf.get(f) != hf.get(f):
            problems.append(f"must-equal field {f} changed")
    p_amp, h_amp = pf.get("amplitudeNames", []), hf.get("amplitudeNames", [])
    if any("K1_1410" in a for a in p_amp):
        problems.append("parent already has K1_1410 amplitudes")
    if sum("K1_1410" in a for a in h_amp) != 2:
        problems.append("head expected 2 K1_1410 amplitudes")
    p_res, h_res = pf.get("resonanceNames", []), hf.get("resonanceNames", [])
    if any("K1_1410" in r for r in p_res) or sum("K1_1410" in r for r in h_res) != 2:
        problems.append("resonanceNames K1_1410 count unexpected")
    p_pn, h_pn = pf.get("paramNames", []), hf.get("paramNames", [])
    if any("K1_1410" in x for x in p_pn) or sum("K1_1410" in x for x in h_pn) != 1:
        problems.append("paramNames K1_1410 count unexpected")
    p_rp, h_rp = pf.get("resonanceParamNames", []), hf.get("resonanceParamNames", [])
    if any("K1_1410" in x for x in p_rp):
        problems.append("parent already has K1_1410 theta")
    if not {"K1_1410_mass", "K1_1410_width"} <= set(h_rp):
        problems.append("head missing K1_1410 theta")
    pch, hch = pf.get("chains", []), hf.get("chains", [])
    if len(pch) != 4 or len(hch) != 4:
        problems.append(f"chain count {len(pch)}/{len(hch)}")
    else:
        for i in range(4):
            for k in ("name", "topology", "steps", "intermediates", "exactchains"):
                if pch[i].get(k) != hch[i].get(k):
                    problems.append(f"chain[{i}].{k} changed")
            if pch[i].get("counts") != hch[i].get("counts"):
                if i not in (1, 2):
                    problems.append(f"chain[{i}].counts changed unexpectedly")
                else:
                    if pch[i]["counts"][-1] != 0 or hch[i]["counts"][-1] != 1:
                        problems.append(f"chain[{i}].counts not 0->1: {pch[i]['counts']}->{hch[i]['counts']}")
            if pch[i].get("amplitude_names") != hch[i].get("amplitude_names"):
                if i not in (1, 2):
                    problems.append(f"chain[{i}].amplitude_names changed unexpectedly")
    # 构造期告警：parent 应提示 R_Keta_0/R_Keta_1 未匹配，HEAD 应无此告警
    p_stderr = pc["construct"].get("stderr", "")
    h_stderr = hc["construct"].get("stderr", "")
    if "R_Keta_0" not in p_stderr or "未匹配到任何链" not in p_stderr:
        problems.append("parent construct stderr missing R_Keta unmatched warnings")
    if "R_Keta" in h_stderr or "未匹配到任何链" in h_stderr:
        problems.append("head construct stderr still has R_Keta unmatched warnings")
    return problems


def _check_head_m1_consistency(cfg, hc):
    """HEAD 新增 API（errors/profile/parameterPlan）自洽性检查。"""
    problems = []
    f = hc["fields"]
    m = hc["m1_added"]
    if not all(m["api_present"].values()):
        problems.append(f"api_present={m['api_present']}")
        return problems
    if m["errors"] != []:
        problems.append(f"errors not empty: {m['errors']}")
    prof = m["profile"]
    if prof["nChains"] != len(f["chains"]):
        problems.append(f"profile.nChains {prof['nChains']} != chains {len(f['chains'])}")
    if prof["nAmplitudes"] != f["nAmplitudes"]:
        problems.append(f"profile.nAmplitudes {prof['nAmplitudes']} != {f['nAmplitudes']}")
    if prof["nTheta"] != len(f["resonanceParamNames"]):
        problems.append(f"profile.nTheta {prof['nTheta']} != rparam {len(f['resonanceParamNames'])}")
    if prof["nWaves"] != prof["nBlocks"]:
        problems.append("profile.nWaves != nBlocks")
    for mode in ("0", "1"):
        pl = m["parameterPlan"][mode]
        if "error" in pl:
            problems.append(f"plan{mode} error: {pl['__error__']}")
            continue
        exp_names = pl["couplingParamNames"] + pl["thetaParamNames"]
        if pl["paramNames"] != exp_names:
            problems.append(f"plan{mode}.paramNames != couplingParamNames+thetaParamNames")
        if pl["thetaParamNames"] != f["resonanceParamNames"]:
            problems.append(f"plan{mode}.thetaParamNames != resonanceParamNames")
        if len(pl["couplingParamNames"]) != pl["nVector"]:
            problems.append(f"plan{mode} couplingParamNames len != nVector")
        if pl["nParams"] != 2 * pl["nVector"] + pl["nTheta"]:
            problems.append(f"plan{mode}.nParams != 2*nVector+nTheta")
        if pl["nTheta"] != len(f["resonanceParamNames"]):
            problems.append(f"plan{mode}.nTheta mismatch")
        if pl["thetaNames"] != pl["thetaParamNames"]:
            problems.append(f"plan{mode}.theta.names mismatch")
        if pl["profile"] != prof:
            problems.append(f"plan{mode}.profile != DecayInfo.profile")
        if pl["thetaSlots"] and len(pl["thetaSlots"]) != pl["nTheta"]:
            problems.append(f"plan{mode}.thetaSlots len mismatch")
        for s in pl["thetaSlots"]:
            if not (s["lower"] <= s["initValue"] <= s["upper"]):
                problems.append(f"plan{mode} theta slot {s['name']} bounds")
            if s["paramIndex"] < 0:
                problems.append(f"plan{mode} theta slot {s['name']} paramIndex < 0")
        # 第一版 CouplingMap：FREEPARAMS 的 chain×step 乘法结构 vs VSPACE 复线性
        if pl["coupling"]["nAmps"] != f["nAmplitudes"]:
            problems.append(f"plan{mode} coupling.nAmps != nAmplitudes")
    p0, p1 = m["parameterPlan"]["0"], m["parameterPlan"]["1"]
    # 默认 FREEPARAMS 语义保持：paramNames 为耦合名，nVector == nFreeParams
    if p0["couplingParamNames"] != f["paramNames"]:
        problems.append("plan0.couplingParamNames != DecayInfo.paramNames")
    if p0["nVector"] != f["nFreeParams"]:
        problems.append("plan0.nVector != nFreeParams")
    # VSPACE 不重展开物理模型：theta 与 Profile 不变，耦合名换成振幅名
    if p1["nTheta"] != p0["nTheta"]:
        problems.append("FREEPARAMS/VSPACE nTheta differ")
    if p1["thetaParamNames"] != p0["thetaParamNames"]:
        problems.append("FREEPARAMS/VSPACE theta names differ")
    if p1["profile"] != p0["profile"]:
        problems.append("FREEPARAMS/VSPACE profile differ")
    if p1["couplingParamNames"] and p1["couplingParamNames"] != f["amplitudeNames"]:
        # VSPACE 耦合名与振幅名同序（trans 折叠后 nVector 可能 < nAmplitudes，故只做集合包含检查）
        if not set(p1["couplingParamNames"]) <= set(f["amplitudeNames"]):
            problems.append("VSPACE couplingParamNames not subset of amplitudeNames")
    if p1["couplingParamNames"] == p1["thetaParamNames"]:
        problems.append("VSPACE coupling/theta names collide")
    return problems


def compare_static(pcap, hcap):
    pc = pcap.get("static", {})
    hc = hcap.get("static", {})
    order = [c for c in pcap.get("static_configs", []) if c in pc or c in hc]
    configs_out = {}
    expected_all, unexpected_all = [], []
    for cfg in order:
        if cfg not in pc or cfg not in hc:
            unexpected_all.append({"config": cfg, "kind": "missing_capture",
                                   "detail": f"parent={cfg in pc} head={cfg in hc}"})
            configs_out[cfg] = {"classification": "unexpected",
                                "unexpected": ["missing capture on one side"]}
            continue
        p, h = pc[cfg], hc[cfg]
        exp, unexp = [], []
        entry = {"config": cfg, "classification": None,
                 "expected_diffs": exp, "unexpected_diffs": unexp}
        # 构造期
        pc_ok, hc_ok = p["construct"]["ok"], h["construct"]["ok"]
        entry["construct"] = {"ok_parent": pc_ok, "ok_head": hc_ok}
        if pc_ok != hc_ok:
            unexp.append({"kind": "construct_ok", "parent": pc_ok, "head": hc_ok,
                          "parent_error": p["construct"].get("error"),
                          "head_error": h["construct"].get("error")})
        if pc_ok and hc_ok:
            for stream in ("stdout", "stderr"):
                a, b = p["construct"].get(stream, ""), h["construct"].get(stream, "")
                if a != b:
                    item = {"kind": f"construct_{stream}",
                            "parent_preview": a[:200], "head_preview": b[:200]}
                    if cfg == "example" and stream == "stderr":
                        exp.append({"kind": "construct_stderr",
                                    "reason": "parent 对 example 的 R_Keta_0/1 未匹配链给出警告；"
                                              "HEAD 恢复 K1_1410 后无此警告（预期）"})
                    else:
                        unexp.append(item)
        # 公共字段
        pf, hf = p.get("fields", {}), h.get("fields", {})
        field_entries = {}
        for f in FIELD_ORDER:
            a, b = pf.get(f), hf.get(f)
            eq = (a == b)
            fe = {"equal": eq}
            if isinstance(a, list) or isinstance(b, list):
                fe["len_parent"] = len(a) if isinstance(a, list) else None
                fe["len_head"] = len(b) if isinstance(b, list) else None
            if not eq:
                if f == "chains":
                    cd = _chain_field_diffs(a or [], b or [])
                    fe["diff_items"] = cd
                else:
                    fe["parent"] = a
                    fe["head"] = b
            field_entries[f] = fe
        entry["fields"] = field_entries
        # 字段差异分类
        field_diffs = [f for f in FIELD_ORDER if not field_entries[f]["equal"]]
        if cfg == "example":
            problems = _check_example_evidence(p, h)
            if problems:
                unexp.append({"kind": "example_evidence", "problems": problems})
            else:
                for f in field_diffs:
                    if f in EXAMPLE_ALLOWED_DIFF_FIELDS:
                        exp.append({"kind": "field", "field": f,
                                    "reason": "example K1_1410 恢复（M1 严格校验 + 取消注释）："
                                              "amps 3→5、R_Keta 链 waves 0→1、theta 7→9"})
                    else:
                        unexp.append({"kind": "field", "field": f,
                                      "parent": field_entries[f].get("parent"),
                                      "head": field_entries[f].get("head")})
        else:
            for f in field_diffs:
                if f == "resonanceParamNames" and _b2_rparam_relation(
                        cfg, pf.get(f), hf.get(f)):
                    exp.append({"kind": "field", "field": f,
                                "reason": "B2 theta 修正：" + B2_CONFIGS[cfg][1],
                                "parent": pf.get(f), "head": hf.get(f)})
                else:
                    unexp.append({"kind": "field", "field": f,
                                  "parent": pf.get(f), "head": hf.get(f)})
        # 链计数（表格用；即使相等也记录）
        entry["chain_counts"] = {
            "parent": [c.get("counts") for c in pf.get("chains", [])],
            "head": [c.get("counts") for c in hf.get("chains", [])],
            "equal": field_entries["chains"]["equal"],
        }
        # 打印输出
        pprints, hprints = p.get("prints", {}), h.get("prints", {})
        print_entries = {}
        for key in pprints:
            a = pprints[key].get("stdout", "")
            b = hprints.get(key, {}).get("stdout")
            pe = {"equal": a == (b if b is not None else ""),
                  "len_parent": len(a), "len_head": len(b) if b is not None else None}
            if b is None:
                unexp.append({"kind": "print_missing", "key": key})
            elif a != b:
                pe["diff_preview"] = difflines(a, b, max_lines=8)
                if cfg == "example":
                    if _classify_example_print(a, b):
                        exp.append({"kind": "print", "key": key,
                                    "reason": "example K1_1410 恢复导致的计数/链/theta 行变化（预期）"})
                    else:
                        unexp.append({"kind": "print", "key": key,
                                      "diff": difflines(a, b, max_lines=200)})
                else:
                    stripped_eq = strip_theta_block(a) == strip_theta_block(b)
                    if stripped_eq:
                        exp.append({"kind": "print", "key": key,
                                    "reason": "M1 print(3) 末尾新增 Theta params 段（预期）"})
                    elif cfg in B2_CONFIGS and _b2_rparam_relation(
                            cfg, pf.get("resonanceParamNames"), hf.get("resonanceParamNames")) \
                            and _classify_b2_print(a, b):
                        exp.append({"kind": "print", "key": key,
                                    "reason": "B2 theta 修正导致的计数/列表行变化（预期）"})
                    else:
                        unexp.append({"kind": "print", "key": key,
                                      "diff": difflines(a, b, max_lines=200)})
            print_entries[key] = pe
        entry["prints"] = print_entries
        # HEAD 新增 API
        pm, hm = p.get("m1_added", {}), h.get("m1_added", {})
        if any(pm.get("api_present", {}).values()):
            unexp.append({"kind": "parent_has_m1_api", "api": pm.get("api_present")})
        if not any(hm.get("api_present", {}).values()):
            unexp.append({"kind": "head_missing_m1_api", "api": hm.get("api_present")})
        else:
            probs = _check_head_m1_consistency(cfg, h)
            if probs:
                unexp.append({"kind": "head_m1_api_inconsistency", "problems": probs})
            pl0 = hm["parameterPlan"]["0"]
            pl1 = hm["parameterPlan"]["1"]
            entry["head_m1_added"] = {
                "errors": hm["errors"],
                "api_present": hm["api_present"],
                "profile": hm["profile"],
                "thetaParamNames": pl0["thetaParamNames"],
                # 紧凑槽表：[name, block, resonance, paramIndex, init, lower, upper]
                "thetaSlots": [
                    [s["name"], s["blockIndex"], s["resonanceIndex"],
                     s["paramIndex"], s["initValue"], s["lower"], s["upper"]]
                    for s in pl0["thetaSlots"]
                ],
                "parameterPlan_0": {
                    "nVector": pl0["nVector"], "nTheta": pl0["nTheta"],
                    "nParams": pl0["nParams"],
                    "couplingParamNames": pl0["couplingParamNames"],
                    "coupling_kind": pl0["coupling"]["kind"],
                    "coupling_isComplexLinear": pl0["coupling"]["isComplexLinear"],
                },
                "parameterPlan_1": {
                    "nVector": pl1["nVector"], "nTheta": pl1["nTheta"],
                    "nParams": pl1["nParams"],
                    "couplingParamNames": pl1["couplingParamNames"],
                    "coupling_kind": pl1["coupling"]["kind"],
                    "coupling_isComplexLinear": pl1["coupling"]["isComplexLinear"],
                },
            }
        entry["expected_diffs"] = exp
        entry["unexpected_diffs"] = unexp
        entry["classification"] = ("unexpected" if unexp else
                                   ("expected_diff" if exp else "identical"))
        expected_all.extend({"config": cfg, **e} for e in exp)
        unexpected_all.extend({"config": cfg, **u} for u in unexp)
        configs_out[cfg] = entry

    summary = {
        "configs_total": len(order),
        "identical": sum(1 for c in configs_out.values() if c["classification"] == "identical"),
        "expected_diff": sum(1 for c in configs_out.values() if c["classification"] == "expected_diff"),
        "unexpected": sum(1 for c in configs_out.values() if c["classification"] == "unexpected"),
        "expected_items": len(expected_all),
        "unexpected_items": len(unexpected_all),
        "expected_rule_keys": sorted({e["kind"] for e in expected_all}),
    }
    return {"configs": configs_out, "summary": summary,
            "expected_diff_list": expected_all,
            "unexpected_diff_list": unexpected_all,
            "status": "ok" if not unexpected_all else "unexpected"}


# ---------------------------------------------------------------------------
# ROOT 比较
# ---------------------------------------------------------------------------
def _get_path(obj, path):
    cur = obj
    for p in path:
        cur = cur[p]
    return cur


def _cmp_numeric_values(a, b, rtol, atol):
    """返回 (max_abs, max_rel, ok)。"""
    max_abs = 0.0
    max_rel = 0.0
    ok = True
    for x, y in zip(a, b):
        d = abs(x - y)
        max_abs = max(max_abs, d)
        sc = max(abs(x), abs(y))
        if sc > 0:
            max_rel = max(max_rel, d / sc)
        if d > atol + rtol * sc:
            ok = False
    return max_abs, max_rel, ok


def _cmp_objects_small(pobj, hobj, rtol, atol):
    """比较 TMatrix / 小 TTree 等（完整值已捕获）。"""
    out = {"equal": True, "max_abs_diff": 0.0, "max_rel_diff": 0.0}
    cls = pobj.get("class")
    if cls != hobj.get("class"):
        return {"equal": False, "class_parent": cls, "class_head": hobj.get("class")}
    if cls.startswith("TMatrixT"):
        if (pobj["rows"], pobj["cols"]) != (hobj["rows"], hobj["cols"]):
            out.update({"equal": False, "dims_parent": [pobj["rows"], pobj["cols"]],
                        "dims_head": [hobj["rows"], hobj["cols"]]})
            return out
        ma, mr, ok = _cmp_numeric_values(pobj["elements"], hobj["elements"], rtol, atol)
        out.update({"equal": ok, "max_abs_diff": ma, "max_rel_diff": mr,
                    "rows": pobj["rows"], "cols": pobj["cols"],
                    "parent_values": pobj["elements"]})
        if not ok:
            out["head_values"] = hobj["elements"]
        return out
    if cls.startswith("TTree"):
        if pobj["branch_order"] != hobj["branch_order"]:
            return {"equal": False, "branch_order_parent": pobj["branch_order"],
                    "branch_order_head": hobj["branch_order"]}
        if pobj.get("typenames") != hobj.get("typenames"):
            return {"equal": False, "typenames_parent": pobj.get("typenames"),
                    "typenames_head": hobj.get("typenames")}
        if pobj["num_entries"] != hobj["num_entries"]:
            return {"equal": False, "nentries_parent": pobj["num_entries"],
                    "nentries_head": hobj["num_entries"]}
        branches = []
        all_ok = True
        ma_max = 0.0
        for ba, bb in zip(pobj["branches"], hobj["branches"]):
            bname = ba["name"]
            bent = {"name": bname, "typename": ba.get("typename")}
            if "sha256_json" in ba or "sha256_json" in bb:
                if "values" in ba and "values" in bb:
                    ok = ba["values"] == bb["values"]
                    bent.update({"kind": "nonnumeric_small", "equal": ok,
                                 "parent_values": ba["values"]})
                    if not ok:
                        bent["head_values"] = bb["values"]
                else:
                    ok = ba.get("sha256_json") == bb.get("sha256_json")
                    bent.update({"kind": "nonnumeric_small", "equal": ok,
                                 "parent_first": ba.get("first"),
                                 "head_first": bb.get("first")})
                all_ok = all_ok and ok
            elif "values" in ba or "values" in bb:
                va, vb = ba.get("values", []), bb.get("values", [])
                ma, mr, ok = _cmp_numeric_values(va, vb, rtol, atol)
                bent.update({"kind": "numeric_small", "equal": ok,
                             "max_abs_diff": ma, "max_rel_diff": mr,
                             "parent_values": va})
                if not ok:
                    bent["head_values"] = vb
                all_ok = all_ok and ok
                ma_max = max(ma_max, ma)
            else:
                # 大数组（如 saved_weight 逐事件树）：比较采样/统计摘要
                ok = True
                ma = 0.0
                mr = 0.0
                for key in ("samples", "first", "last"):
                    if key in ba and key in bb:
                        d, r, o = _cmp_numeric_values(ba[key], bb[key], rtol, atol)
                        ma = max(ma, d)
                        mr = max(mr, r)
                        ok = ok and o
                for key in ("min", "max", "mean", "sum"):
                    if ba.get(key) is not None and bb.get(key) is not None:
                        d = abs(ba[key] - bb[key])
                        sc = max(abs(ba[key]), abs(bb[key]))
                        ma = max(ma, d)
                        if sc > 0:
                            mr = max(mr, d / sc)
                        if d > atol + rtol * sc:
                            ok = False
                sha_eq = ba.get("sha256_f64") == bb.get("sha256_f64")
                bent.update({"kind": "numeric_large", "equal": ok,
                             "max_abs_diff": ma, "n": ba.get("n"),
                             "sha256_equal": sha_eq,
                             "parent_mean": ba.get("mean")})
                if not ok:
                    bent["max_rel_diff"] = mr
                    bent["head_mean"] = bb.get("mean")
                all_ok = all_ok and ok
                ma_max = max(ma_max, ma)
            branches.append(bent)
        out = {"equal": all_ok, "max_abs_diff": ma_max, "num_entries": pobj["num_entries"],
               "branch_order": pobj["branch_order"],
               "branches": branches}
        return out
    # 通用对象（TH1/TH2 等）
    for key in ("values", "edges"):
        if key in pobj or key in hobj:
            va, vb = pobj.get(key, []), hobj.get(key, [])
            ma, mr, ok = _cmp_numeric_values(va, vb, rtol, atol)
            out["max_abs_diff"] = max(out["max_abs_diff"], ma)
            out["max_rel_diff"] = max(out["max_rel_diff"], mr)
            out["equal"] = out["equal"] and ok
    return out


def compare_root(pcap, hcap, rtol, atol):
    pc, hc = pcap.get("root", {}), hcap.get("root", {})
    out, exp_all, unexp_all = {}, [], []
    for cfg in pcap.get("root_configs", []):
        pr, hr = pc.get(cfg), hc.get(cfg)
        entry = {"config": cfg, "expected_diffs": [], "unexpected_diffs": []}
        if pr is None or hr is None:
            entry["unexpected_diffs"].append({"kind": "missing_capture"})
            out[cfg] = entry
            continue
        if pr.get("error") or hr.get("error"):
            for label, r in (("parent", pr), ("head", hr)):
                if r.get("error"):
                    entry["unexpected_diffs"].append({"kind": "analysis_error",
                                                      "side": label, "error": r["error"]})
            out[cfg] = entry
            continue
        params_equal = pr.get("params") == hr.get("params")
        entry.update({"n_vector": pr.get("n_vector"), "n_theta": pr.get("n_theta"),
                      "params": pr.get("params"), "params_equal": params_equal,
                      "params_seed": pr.get("params_seed")})
        if not params_equal:
            entry["unexpected_diffs"].append({"kind": "params",
                                              "parent": pr.get("params"),
                                              "head": hr.get("params")})
        modes = {}
        for mode in ("writeResult_0", "writeResult_sw"):
            a, b = pr.get(mode, {}), hr.get(mode, {})
            me = {"ok_parent": a.get("ok"), "ok_head": b.get("ok")}
            if not (a.get("ok") and b.get("ok")):
                me["unexpected"] = True
                entry["unexpected_diffs"].append({"kind": f"{mode}_failed",
                                                  "parent": a.get("error"),
                                                  "head": b.get("error")})
                modes[mode] = me
                continue
            ra, rb = a["root"], b["root"]
            me["file_size_parent"] = ra["file_size"]
            me["file_size_head"] = rb["file_size"]
            me["keys_parent"] = ra["keys"]
            me["keys_head"] = rb["keys"]
            if ra["keys"] != rb["keys"]:
                me["keys_equal"] = False
                entry["unexpected_diffs"].append({"kind": f"{mode}_object_keys",
                                                  "parent": ra["keys"], "head": rb["keys"]})
            else:
                me["keys_equal"] = True
            objs = {}
            for key in ra["keys"]:
                if key not in rb["objects"]:
                    entry["unexpected_diffs"].append({"kind": f"{mode}_missing_object",
                                                      "object": key})
                    continue
                po, ho = ra["objects"][key], rb["objects"][key]
                co = _cmp_objects_small(po, ho, rtol, atol)
                co["class"] = po.get("class")
                objs[key] = co
                if not co.get("equal", False):
                    entry["unexpected_diffs"].append({"kind": f"{mode}_object_diff",
                                                      "object": key,
                                                      "detail": {k: v for k, v in co.items()
                                                                 if k not in ("parent_values",
                                                                              "head_values",
                                                                              "branches")}})
            for key in rb["keys"]:
                if key not in ra["objects"]:
                    entry["unexpected_diffs"].append({"kind": f"{mode}_extra_object",
                                                      "object": key})
            me["objects"] = objs
            me["all_objects_equal"] = all(o.get("equal", False) for o in objs.values()) \
                if objs else False
            modes[mode] = me
        entry["modes"] = modes
        if not entry["unexpected_diffs"]:
            entry["classification"] = "expected_diff" if entry["expected_diffs"] else "identical"
        else:
            entry["classification"] = "unexpected"
        for u in entry["unexpected_diffs"]:
            unexp_all.append({"config": cfg, **u})
        out[cfg] = entry
    summary = {
        "configs_total": len(out),
        "identical": sum(1 for e in out.values() if e.get("classification") == "identical"),
        "unexpected": sum(1 for e in out.values() if e.get("classification") == "unexpected"),
        "unexpected_items": len(unexp_all),
        "rtol": rtol, "atol": atol,
    }
    return {"configs": out, "summary": summary,
            "unexpected_diff_list": unexp_all,
            "status": "ok" if not unexp_all else "unexpected"}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _file_info(path: Path):
    if not path.exists():
        return None
    b = path.read_bytes()
    return {"path": path.name, "bytes": len(b),
            "sha256": hashlib.sha256(b).hexdigest()}


def _git_info(root: Path):
    """记录树 HEAD 与工作区状态（只读；用于 manifest 溯源）。"""
    info = {}
    try:
        info["head"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
        st = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"], text=True,
            stderr=subprocess.DEVNULL).strip().splitlines()
        info["dirty"] = bool(st)
        info["status_short"] = st[:40]
        info["status_total"] = len(st)
    except Exception as ex:
        info["error"] = f"{type(ex).__name__}: {ex}"
    return info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent-root", default=str(REPO_ROOT / "build" / "ab_parent"))
    ap.add_argument("--head-root", default=str(REPO_ROOT))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "tests" / "baselines" / "ab_m1"))
    ap.add_argument("--work-dir", default=str(REPO_ROOT / "build" / "ab_m1_artifacts"))
    ap.add_argument("--parent-label", default="parent")
    ap.add_argument("--head-label", default="head")
    ap.add_argument("--static-configs", default=",".join(DEFAULT_STATIC_CONFIGS))
    ap.add_argument("--root-configs", default=",".join(DEFAULT_ROOT_CONFIGS))
    ap.add_argument("--fingerprint-configs", default=",".join(DEFAULT_FINGERPRINT_CONFIGS))
    ap.add_argument("--skip-root", action="store_true")
    ap.add_argument("--skip-fingerprint", action="store_true")
    ap.add_argument("--skip-static", action="store_true")
    ap.add_argument("--reuse", action="store_true",
                    help="不重跑捕获/指纹，只复用 work-dir 中已有 JSON 做比较")
    ap.add_argument("--root-rtol", type=float, default=1e-9)
    ap.add_argument("--root-atol", type=float, default=1e-12)
    ap.add_argument("--head-note", default="",
                    help="写入 manifest 的 head 构建/轮次说明（如 prefinal/final）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    parent_root = Path(args.parent_root).resolve()
    head_root = Path(args.head_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    static_cfgs = [c.strip() for c in args.static_configs.split(",") if c.strip()]
    root_cfgs = [c.strip() for c in args.root_configs.split(",") if c.strip()]
    fp_cfgs = [c.strip() for c in args.fingerprint_configs.split(",") if c.strip()]

    capture_script = head_root / "scripts" / "ab_m1_capture.py"
    fp_script = head_root / "scripts" / "ab_fingerprint.py"
    for p in (capture_script, fp_script, parent_root / "tests", head_root / "tests"):
        if not p.exists():
            raise SystemExit(f"missing required path: {p}")

    def log(msg):
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    runs = {}
    t_all = time.time()
    try:
        if not args.reuse:
            if not args.skip_static or not args.skip_root:
                log("[ab_m1] capturing parent ...")
                pcap, runs["capture_parent"] = run_capture(
                    args.parent_label, parent_root, work_dir, capture_script,
                    static_cfgs, root_cfgs, args.skip_static, args.skip_root)
                log("[ab_m1] capturing head ...")
                hcap, runs["capture_head"] = run_capture(
                    args.head_label, head_root, work_dir, capture_script,
                    static_cfgs, root_cfgs, args.skip_static, args.skip_root)
            if not args.skip_fingerprint:
                log("[ab_m1] fingerprint parent ...")
                pfp, runs["fingerprint_parent"] = run_fingerprint(
                    "parent", parent_root, work_dir, fp_script, fp_cfgs)
                log("[ab_m1] fingerprint head ...")
                hfp, runs["fingerprint_head"] = run_fingerprint(
                    "head", head_root, work_dir, fp_script, fp_cfgs)
        else:
            pcap = json.loads((work_dir / f"capture_{args.parent_label}.json").read_text(encoding="utf-8"))
            hcap = json.loads((work_dir / f"capture_{args.head_label}.json").read_text(encoding="utf-8"))
            pfp = json.loads((work_dir / "fingerprint_parent.json").read_text(encoding="utf-8"))
            hfp = json.loads((work_dir / "fingerprint_head.json").read_text(encoding="utf-8"))
            for label in (f"capture_{args.parent_label}", f"capture_{args.head_label}"):
                runs[label] = {"reused": True, "json": str(work_dir / f"{label}.json")}
            for label in ("fingerprint_parent", "fingerprint_head"):
                runs[label] = {"reused": True, "json": str(work_dir / f"{label}.json")}
    except Exception as ex:
        print(f"[ab_m1] FAILED while running captures: {ex}", file=sys.stderr)
        return 2

    # ---- 指纹比较 ----
    fp_compare = None
    fp_out = {}
    if not args.skip_fingerprint:
        cmp_txt = out_dir / "fingerprint_compare.txt"
        fp_compare = run_fp_compare(fp_script, work_dir / "fingerprint_parent.json",
                                    work_dir / "fingerprint_head.json", cmp_txt)
        fp_compare["numeric"] = fp_numeric_table(pfp, hfp)
        # 与历史 v0.3.27 基线比较
        baseline = head_root / "tests" / "baselines" / "fingerprint-baseline-v0.3.27.json"
        if baseline.exists():
            run_fp_compare(fp_script, baseline,
                           work_dir / "fingerprint_parent.json",
                           out_dir / "fingerprint_compare_v0.3.27_parent.txt")
            run_fp_compare(fp_script, baseline,
                           work_dir / "fingerprint_head.json",
                           out_dir / "fingerprint_compare_v0.3.27_head.txt")
        # 拷贝指纹事实（紧凑，~8KB/份）
        shutil.copyfile(work_dir / "fingerprint_parent.json", out_dir / "fingerprint_parent.json")
        shutil.copyfile(work_dir / "fingerprint_head.json", out_dir / "fingerprint_head.json")
        fp_out = {"compare_txt": _file_info(cmp_txt),
                  "baseline_v0327_parent_txt": _file_info(out_dir / "fingerprint_compare_v0.3.27_parent.txt"),
                  "baseline_v0327_head_txt": _file_info(out_dir / "fingerprint_compare_v0.3.27_head.txt"),
                  "parent_json": _file_info(out_dir / "fingerprint_parent.json"),
                  "head_json": _file_info(out_dir / "fingerprint_head.json")}

    # ---- 静态/打印比较 ----
    static_cmp = None
    if not args.skip_static:
        static_cmp = compare_static(pcap, hcap)
        (out_dir / "static_compare.json").write_text(
            json.dumps(static_cmp, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")

    # ---- ROOT 比较 ----
    root_cmp = None
    if not args.skip_root:
        root_cmp = compare_root(pcap, hcap, args.root_rtol, args.root_atol)
        (out_dir / "root_compare.json").write_text(
            json.dumps(root_cmp, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")

    # ---- 总体判定 ----
    problems = []
    if fp_compare is not None:
        if fp_compare["returncode"] != 0:
            problems.append("fingerprint parent vs head compare exit != 0")
        if fp_compare["numeric"]["status"] != "ok":
            problems.append(f"fingerprint numeric bad_total={fp_compare['numeric']['bad_total']}")
    if static_cmp is not None and static_cmp["status"] != "ok":
        problems.append(f"static unexpected items={static_cmp['summary']['unexpected_items']}")
    if root_cmp is not None and root_cmp["status"] != "ok":
        problems.append(f"root unexpected items={root_cmp['summary']['unexpected_items']}")

    # ---- manifest / summary ----
    manifest = {
        "schema_version": 1,
        "kind": "ab_m1_parent_vs_head",
        "generated_at_utc": utcnow(),
        "head_note": args.head_note,
        "repo_root": str(REPO_ROOT),
        "parent_root": str(parent_root),
        "head_root": str(head_root),
        "parent": {
            "build_info": pcap["ctpwa"]["build_info"],
            "ctpwa_file": pcap["ctpwa"]["file"],
            "captured_at_utc": pcap.get("captured_at_utc"),
            "git": _git_info(parent_root),
            "env": {k: pcap["env"].get(k) for k in
                    ("python", "torch", "numpy", "uproot", "platform", "cwd",
                     "PYTHONPATH", "CTPWA_QUIET", "CTPWA_BACKEND")},
        },
        "head": {
            "build_info": hcap["ctpwa"]["build_info"],
            "ctpwa_file": hcap["ctpwa"]["file"],
            "captured_at_utc": hcap.get("captured_at_utc"),
            "git": _git_info(head_root),
            "env": {k: hcap["env"].get(k) for k in
                    ("python", "torch", "numpy", "uproot", "platform", "cwd",
                     "PYTHONPATH", "CTPWA_QUIET", "CTPWA_BACKEND")},
        },
        "configs": {
            "static": static_cfgs,
            "root": root_cfgs,
            "fingerprint": fp_cfgs,
            "fingerprint_note": "与 scripts/ab_fingerprint.py DEFAULT_CONFIGS 一致（7 配置）",
        },
        "tolerances": {
            "fingerprint": {"rel_tol": FP_REL_TOL, "atol_scale": FP_ATOL_SCALE,
                            "abs_floor": FP_ABS_FLOOR,
                            "note": "逐元素 |Δ| <= max(atol_scale·‖v‖∞, abs_floor) + rel_tol·max(|a|,|b|)；"
                                    "单耦合模型跳过 grad[0]（整体相位方向，解析恒 0）"},
            "root": {"rtol": args.root_rtol, "atol": args.root_atol},
        },
        "commands": {
            "note": "所有捕获均在各自树的 tests/ 下以 PYTHONPATH=<树根> CTPWA_QUIET=1 运行；"
                    "parent 使用 clean worktree b901672 的独立 CPU 构建",
            "runs": runs,
            "rerun_compare": "python3 scripts/ab_m1_parent_vs_head.py --reuse",
            "full_rerun": "python3 scripts/ab_m1_parent_vs_head.py",
        },
        "scripts": {
            "capture_sha256": hashlib.sha256(capture_script.read_bytes()).hexdigest(),
            "fingerprint_sha256": hashlib.sha256(fp_script.read_bytes()).hexdigest(),
            "comparator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "classification_rules": {
            "expected": [
                "B2 theta 修正：with_trans/no_trans 去重、constraints_fix 去掉 fix_var 的 r1_mass、"
                "constraints_equal 去掉 var_equal ghost r2_mass（resonanceParamNames 与打印 theta 行）",
                "print(3) 末尾新增 Theta params 段（M1 打印增强，commit 83a4caf）",
                "example：parent K1_1410 被注释导致 R_Keta 链 waves=0/amps=3/theta=7 且"
                "构造期告警；HEAD 恢复后 waves=1/amps=5/theta=9（M1 严格校验 + 取消注释）",
                "HEAD 新增 M1 API（errors/profile/parameterPlan）；parent 无这些字段（N/A）",
            ],
            "unexpected": [
                "任何未命中上述规则的公共字段/打印/构造流差异",
                "ROOT 对象名/类/TTree 分支或类型/数值超出容差",
                "fingerprint 任一配置/字段坏点 > 0 或 compare 退出码非 0",
                "HEAD 新增 API 自洽性检查失败",
            ],
        },
        "results": {
            "fingerprint": (None if fp_compare is None else {
                "returncode": fp_compare["returncode"],
                "numeric_status": fp_compare["numeric"]["status"],
                "bad_total": fp_compare["numeric"]["bad_total"],
            }),
            "static": (None if static_cmp is None else static_cmp["summary"]),
            "root": (None if root_cmp is None else root_cmp["summary"]),
            "unexpected": problems,
            "overall": "PASS (expected differences only)" if not problems else "FAIL",
        },
        "outputs": {},
        "artifacts": {
            "work_dir": str(work_dir),
            "note": "完整捕获 JSON / 原始 ROOT 文件 / 构建日志留在 ignored 的 build 目录，"
                    "不提交；tests/baselines/ab_m1/ 只放紧凑比较产物。",
        },
        "reproducibility": {
            "parent_build_cmd": "git worktree add --detach build/ab_parent b901672 && "
                                "(cd build/ab_parent && CTPWA_BACKEND=cpu MAX_JOBS=4 "
                                "python3 setup.py build_ext --inplace)",
            "parent_build_log": str(parent_root / "build" / "ab_parent_build.log"),
            "parent_worktree_clean_expected": "b901672",
        },
    }
    files_for_manifest = [
        "fingerprint_parent.json", "fingerprint_head.json",
        "fingerprint_compare.txt",
        "fingerprint_compare_v0.3.27_parent.txt", "fingerprint_compare_v0.3.27_head.txt",
        "static_compare.json", "root_compare.json", "summary.txt",
    ]
    manifest["outputs"] = {f: _file_info(out_dir / f) for f in files_for_manifest}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---- 人类可读 summary ----
    sm = []
    sm.append("CTPWA M1 clean-parent A/B summary")
    sm.append(f"generated_at_utc: {manifest['generated_at_utc']}")
    sm.append(f"parent: {pcap['ctpwa']['file']} build={pcap['ctpwa']['build_info']}")
    sm.append(f"head  : {hcap['ctpwa']['file']} build={hcap['ctpwa']['build_info']}")
    if args.head_note:
        sm.append(f"head_note: {args.head_note}")
    sm.append("")
    if fp_compare is not None:
        sm.append("== fingerprint (parent vs head) ==")
        for name, e in fp_compare["numeric"]["configs"].items():
            parts = []
            for f, v in e["fields"].items():
                if "max_abs" in v:
                    parts.append(f"{f}: max|d|={v['max_abs']:.3e} bad={v['bad']}")
                else:
                    parts.append(f"{f}: length_mismatch bad={v['bad']}")
            sm.append(f"  {name:12s} " + "; ".join(parts))
        sm.append(f"  status={fp_compare['numeric']['status']} "
                  f"bad_total={fp_compare['numeric']['bad_total']} "
                  f"compare_exit={fp_compare['returncode']}")
        sm.append("")
    if static_cmp is not None:
        sm.append("== static/print (17 configs) ==")
        for name, e in static_cmp["configs"].items():
            sm.append(f"  {name:20s} {e['classification']:14s} "
                      f"expected={len(e['expected_diffs'])} unexpected={len(e['unexpected_diffs'])}")
            for x in e["expected_diffs"]:
                sm.append(f"      [expected] {x['kind']} {x.get('field') or x.get('key') or ''}: {x['reason']}")
            for x in e["unexpected_diffs"]:
                sm.append(f"      [UNEXPECTED] {x}")
        sm.append(f"  summary={static_cmp['summary']}")
        sm.append("")
    if root_cmp is not None:
        sm.append("== ROOT writeResult A/B ==")
        for name, e in root_cmp["configs"].items():
            sm.append(f"  {name:20s} {e.get('classification')} params_equal={e.get('params_equal')}")
            for mode, me in e.get("modes", {}).items():
                objs = me.get("objects", {})
                parts = []
                for k, v in objs.items():
                    parts.append(f"{k}({v.get('class')}, equal={v.get('equal')}, "
                                 f"max|d|={v.get('max_abs_diff', 0.0):.3e})")
                sm.append(f"      {mode}: keys_equal={me.get('keys_equal')} "
                          f"objects_equal={me.get('all_objects_equal')} | " + ", ".join(parts))
            for u in e.get("unexpected_diffs", []):
                sm.append(f"      [UNEXPECTED] {u}")
        sm.append(f"  summary={root_cmp['summary']}")
        sm.append("")
    sm.append(f"overall: {manifest['results']['overall']}")
    sm.append("unexpected_problems: " + (json.dumps(problems, ensure_ascii=False) if problems else "none"))
    sm.append("")
    (out_dir / "summary.txt").write_text("\n".join(sm) + "\n", encoding="utf-8")
    # summary.txt 哈希回填 manifest
    manifest["outputs"]["summary.txt"] = _file_info(out_dir / "summary.txt")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

    log(f"[ab_m1] done in {time.time() - t_all:.1f}s; out_dir={out_dir}")
    log("\n".join(sm[-4:]))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
