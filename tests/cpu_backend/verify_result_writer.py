#!/usr/bin/env python3
"""uproot 读回校验：test_result_writer 的 rootio 输出（schema v1.0 冻结契约）。

`tests/cpu_backend/test_result_writer.cpp` 是**纯 host**（不 include/link ROOT/Python/torch）
的 C++ 测试：它只负责写出文件；本脚本用 uproot 读回并逐项校验对象名/分支顺序/类型/
数值/1D+2D 直方图布局/干涉矩阵/误差矩阵/integrals/legends/saved_weight/interf 树。

用法：
    python verify_result_writer.py <result.root> <interf.root>

对应旧 test_result_writer.cpp（ROOT-linked）的全部读回断言，并补 2D 直方图布局
（TH2F 物理坐标 (ix, iy) = contents[ix*nb_y + iy]）与 schema v1.0 对象集合冻结。
"""

from __future__ import annotations

import sys

import numpy as np

failures = 0


def check(ok: bool, what: str) -> None:
    global failures
    if ok:
        print(f"  ✅ {what}")
    else:
        failures += 1
        print(f"  ❌ {what}")


def near(a, b, tol: float = 1e-12) -> bool:
    return abs(float(a) - float(b)) < tol


def keys_of(obj) -> list[str]:
    """对象 keys，去掉 ROOT cycle 后缀（`;1`）。"""
    return [str(k).split(";")[0] for k in obj.keys()]


def top_keys_of(f) -> list[str]:
    """顶层 keys（uproot 默认递归列出子目录项；这里只要顶层对象/目录）。"""
    return [str(k).split(";")[0] for k in f.keys(recursive=False)]


def is_tmatrixd(obj) -> bool:
    """ROOT `TMatrixD` 在 uproot 里是 `TMatrixT<double>`（同物异名）。"""
    cn = getattr(obj, "classname", "")
    return cn == "TMatrixD" or cn.startswith("TMatrixT")


def branch_names(tree) -> list[str]:
    return [str(k) for k in tree.keys()]


def as_float_list(tree, name: str) -> np.ndarray:
    return np.asarray(tree[name].array(library="np"), dtype=np.float64)


def matrix_of(f, name: str) -> np.ndarray:
    o = f[name]
    nrows = int(o.member("fNrows"))
    ncols = int(o.member("fNcols"))
    return np.asarray(o.member("fElements"), dtype=float).reshape(nrows, ncols)


def to_string_list(value) -> list[str]:
    """把 uproot 读出的 std::vector<std::string> 标量值规整为 Python str 列表。"""

    def dec(x):
        if isinstance(x, bytes):
            return x.decode("utf-8")
        if isinstance(x, np.bytes_):
            return bytes(x).decode("utf-8")
        return str(x)

    if isinstance(value, (bytes, str, np.bytes_)):
        return [dec(value)]
    try:
        return [dec(v) for v in value]
    except TypeError:
        return [dec(value)]


def check_hist_1d(f, path: str, expected: list[float], name: str) -> None:
    try:
        h = f[path]
    except Exception as exc:  # noqa: BLE001
        check(False, f"{path} 存在（{exc}）")
        return
    check(getattr(h, "classname", "") == "TH1F", f"{path} 是 TH1F（实际 {getattr(h, 'classname', '?')}）")
    vals = np.asarray(h.values(), dtype=np.float64)
    check(vals.shape == (len(expected),), f"{path} shape={vals.shape} == ({len(expected)},)")
    check(np.allclose(vals, expected, rtol=0, atol=1e-6),
          f"{path} bin 值 {vals.tolist()} == {expected}（1e-6）")


def check_hist_2d(f, path: str, expected_y_fast: list[float], nx: int, ny: int,
                  name: str) -> None:
    try:
        h = f[path]
    except Exception as exc:  # noqa: BLE001
        check(False, f"{path} 存在（{exc}）")
        return
    check(getattr(h, "classname", "") == "TH2F", f"{path} 是 TH2F（实际 {getattr(h, 'classname', '?')}）")
    vals = np.asarray(h.values(), dtype=np.float64)
    # uproot TH2.values() 返回 [ix, iy]（x 优先）；writer 输入是 y-fast：
    # expected 索引 k = ix*ny + iy → reshape(nx, ny) 即 [ix, iy]。
    exp = np.asarray(expected_y_fast, dtype=np.float64).reshape(nx, ny)
    check(vals.shape == (nx, ny), f"{path} shape={vals.shape} == ({nx}, {ny})")
    check(np.allclose(vals, exp, rtol=0, atol=1e-6),
          f"{path} 2D 布局/数值与 FitPlot y-fast 一致（无转置）")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: verify_result_writer.py <result.root> <interf.root>")
        return 2
    result_path, interf_path = argv[1], argv[2]
    print(f"[verify_result_writer] result={result_path} interf={interf_path}")

    import uproot

    # ------------------------------------------------------------------
    # 1) writeResult 结果文件：对象集合冻结（schema v1.0 无额外元数据）
    # ------------------------------------------------------------------
    expected_top = {
        "legends", "saved_weight", "interference_rec", "interference_gen",
        "interference_rec_err", "interference_gen_err", "integrals", "m_KK", "m2d",
    }
    with uproot.open(result_path) as f:
        top_keys = set(top_keys_of(f))
        check(top_keys == expected_top,
              f"结果文件顶层对象集合 == v1.0 冻结集合（实际多={sorted(top_keys - expected_top)}，"
              f"缺={sorted(expected_top - top_keys)}）")
        for extra in ("ctpwa_schema", "schema_version", "schema"):
            check(extra not in top_keys, f"v1.0 默认输出不写版本元数据对象 {extra}")

        # ---- legends 树 ----
        try:
            lt = f["legends"]
            check(getattr(lt, "classname", "") == "TTree", "legends 是 TTree")
            check(lt.title == "Amplitude Legends", f"legends title == 'Amplitude Legends'（{lt.title!r}）")
            check(branch_names(lt) == ["legend"], f"legends 分支顺序 == ['legend']（{branch_names(lt)}）")
            check(lt.num_entries == 1, f"legends 1 entry（{lt.num_entries}）")
            vals = lt["legend"].array()
            names = to_string_list(vals[0])
            check(names == ["wave_A", "wave_B", "wave_C"],
                  f"legends 值 == wave_A/B/C（{names}）")
            tnames = lt.typenames()
            check("string" in str(tnames.get("legend", "")).lower() or "vector" in str(tnames.get("legend", "")).lower(),
                  f"legends 分支类型为字符串向量（typenames={tnames}）")
        except Exception as exc:  # noqa: BLE001
            check(False, f"legends 树校验异常: {exc}")

        # ---- saved_weight 树（writeResult 变体 A）----
        try:
            sw = f["saved_weight"]
            check(getattr(sw, "classname", "") == "TTree", "saved_weight 是 TTree")
            check(sw.title == "fitting result weights",
                  f"saved_weight title == 'fitting result weights'（{sw.title!r}）")
            exp_branches = ["totalweight", "weight_0", "weight_1", "weight_2",
                            "Kp_px", "Kp_py", "Kp_pz", "Kp_E"]
            check(branch_names(sw) == exp_branches,
                  f"saved_weight 分支顺序 == {exp_branches}（{branch_names(sw)}）")
            check(sw.num_entries == 2, f"saved_weight 2 entries（{sw.num_entries}）")
            tw = as_float_list(sw, "totalweight")
            check(np.allclose(tw, [25.0, 50.0], rtol=0, atol=1e-12),
                  f"saved_weight.totalweight = total/phsp_integral*data_integral（{tw.tolist()}）")
            for p, exp in ((0, [0.5, 1.0]), (1, [1.5, 2.0]), (2, [2.5, 3.0])):
                v = as_float_list(sw, f"weight_{p}")
                check(np.allclose(v, exp, rtol=0, atol=1e-12),
                      f"saved_weight.weight_{p} = partials*norm_factor（{v.tolist()}）")
            for branch, exp in (("Kp_px", [2.0, 6.0]), ("Kp_py", [3.0, 7.0]),
                                ("Kp_pz", [4.0, 8.0]), ("Kp_E", [1.0, 5.0])):
                v = as_float_list(sw, branch)
                check(np.allclose(v, exp, rtol=0, atol=1e-12),
                      f"saved_weight.{branch} 动量布局 (E,px,py,pz)（{v.tolist()}）")
            tnames = sw.typenames()
            check(all(str(tnames.get(b, "")).startswith(("double", "Double_t"))
                      for b in exp_branches),
                  f"saved_weight 分支均为 double（typenames={tnames}）")
        except Exception as exc:  # noqa: BLE001
            check(False, f"saved_weight 树校验异常: {exc}")

        # ---- 干涉矩阵 ----
        try:
            rec = matrix_of(f, "interference_rec")
            exp_rec = np.array([
                [0.1, 0.05, 0.0],
                [0.05, 0.2, 0.07],
                [0.0, 0.07, 0.3],
            ])
            check(is_tmatrixd(f["interference_rec"]),
                  f"interference_rec 是 TMatrixD/TMatrixT（{getattr(f['interference_rec'], 'classname', '?')}）")
            check(rec.shape == (3, 3), f"interference_rec 3x3（{rec.shape}）")
            check(np.allclose(rec, exp_rec, rtol=0, atol=1e-12),
                  f"interference_rec 数值/对称展开正确（{rec.tolist()}）")
            gen = matrix_of(f, "interference_gen")
            exp_gen = np.array([
                [0.2, 0.015, 0.0],
                [0.015, 0.25, 0.02],
                [0.0, 0.02, 0.3],
            ])
            check(is_tmatrixd(f["interference_gen"]),
                  f"interference_gen 是 TMatrixD/TMatrixT（{getattr(f['interference_gen'], 'classname', '?')}）")
            check(np.allclose(gen, exp_gen, rtol=0, atol=1e-12),
                  f"interference_gen 数值/对称展开正确（{gen.tolist()}）")
            re_err = matrix_of(f, "interference_rec_err")
            ge_err = matrix_of(f, "interference_gen_err")
            exp_re = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
            exp_ge = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]], dtype=float)
            check(np.allclose(re_err, exp_re, rtol=0, atol=1e-12),
                  f"interference_rec_err 行主序（{re_err.tolist()}）")
            check(np.allclose(ge_err, exp_ge, rtol=0, atol=1e-12),
                  f"interference_gen_err 行主序（{ge_err.tolist()}）")
        except Exception as exc:  # noqa: BLE001
            check(False, f"干涉/误差矩阵校验异常: {exc}")

        # ---- integrals 树 ----
        try:
            it = f["integrals"]
            check(getattr(it, "classname", "") == "TTree", "integrals 是 TTree")
            check(it.title == "sum of weights and coherent totals of the interference matrices",
                  f"integrals title 精确匹配（{it.title!r}）")
            exp_br = ["N_rec", "W_rec", "N_gen", "W_gen", "npartials"]
            check(branch_names(it) == exp_br,
                  f"integrals 分支顺序 == {exp_br}（{branch_names(it)}）")
            check(it.num_entries == 1, f"integrals 1 entry（{it.num_entries}）")
            vals = {b: it[b].array(library="np") for b in exp_br}
            for b, exp in (("N_rec", 100.0), ("W_rec", 10.0),
                           ("N_gen", 200.0), ("W_gen", 20.0)):
                check(near(vals[b][0], exp), f"integrals.{b} = {exp}（{vals[b][0]}）")
            check(int(vals["npartials"][0]) == 3, f"integrals.npartials = 3（{vals['npartials'][0]}）")
            tn = it.typenames()
            check(str(tn.get("npartials", "")).startswith(("int", "Int_t")),
                  f"integrals.npartials 为整型（typenames={tn}）")
            check(all(str(tn.get(b, "")).startswith(("double", "Double_t"))
                      for b in ("N_rec", "W_rec", "N_gen", "W_gen")),
                  f"integrals N/W 分支为 double（typenames={tn}）")
        except Exception as exc:  # noqa: BLE001
            check(False, f"integrals 树校验异常: {exc}")

        # ---- 1D 直方图目录 m_KK ----
        try:
            d1 = f["m_KK"]
            k1 = set(keys_of(d1))
            exp_k1 = {"hdata", "hbkg", "hfit", "h_wave_A", "h_wave_B", "h_wave_C",
                      "xlabel", "ylabel"}
            check(k1 == exp_k1, f"m_KK 目录对象集合 == {sorted(exp_k1)}（实际 {sorted(k1)}）")
            check_hist_1d(f, "m_KK/hdata", [1.0, 2.0, 3.0, 4.0], "hdata")
            check_hist_1d(f, "m_KK/hbkg", [0.5, 1.0, 1.5, 2.0], "hbkg")
            check_hist_1d(f, "m_KK/hfit", [2.0, 4.0, 6.0, 8.0], "hfit")
            check_hist_1d(f, "m_KK/h_wave_A", [1.0, 1.0, 1.0, 1.0], "h_wave_A")
            check_hist_1d(f, "m_KK/h_wave_B", [2.0, 2.0, 2.0, 2.0], "h_wave_B")
            check_hist_1d(f, "m_KK/h_wave_C", [0.0, 0.0, 0.0, 0.0], "h_wave_C")
            # 轴标签：display={M(K+K-), Events} → xlabel/ylabel TObjString
            xl = f["m_KK/xlabel"]
            yl = f["m_KK/ylabel"]
            check(getattr(xl, "classname", "") == "TObjString", "m_KK/xlabel 是 TObjString")
            check(getattr(yl, "classname", "") == "TObjString", "m_KK/ylabel 是 TObjString")
            # uproot 的 TObjString model 继承 str，直接 str() 取内容。
            check(str(xl) == "M(K+K-)", f"m_KK/xlabel 值（{str(xl)!r}）")
            check(str(yl) == "Events", f"m_KK/ylabel 值（{str(yl)!r}）")
        except Exception as exc:  # noqa: BLE001
            check(False, f"m_KK 1D 直方图目录校验异常: {exc}")

        # ---- 2D 直方图目录 m2d（无 xlabel/ylabel；y-fast → 物理 (x,y) 不转置）----
        try:
            d2 = f["m2d"]
            k2 = set(keys_of(d2))
            exp_k2 = {"hdata", "hbkg", "hfit", "h_wave_A"}
            check(k2 == exp_k2, f"m2d 目录对象集合 == {sorted(exp_k2)}（实际 {sorted(k2)}）")
            check_hist_2d(f, "m2d/hdata", [1, 2, 3, 4, 5, 6], 2, 3, "hdata")
            check_hist_2d(f, "m2d/hbkg", [0.5, 1, 1.5, 2, 2.5, 3], 2, 3, "hbkg")
            check_hist_2d(f, "m2d/hfit", [2, 4, 6, 8, 10, 12], 2, 3, "hfit")
            check_hist_2d(f, "m2d/h_wave_A", [1, 1, 1, 2, 2, 2], 2, 3, "h_wave_A")
        except Exception as exc:  # noqa: BLE001
            check(False, f"m2d 2D 直方图目录校验异常: {exc}")

    # ------------------------------------------------------------------
    # 2) writeInterfResult 文件：saved_weight 树（干涉形状）
    # ------------------------------------------------------------------
    try:
        with uproot.open(interf_path) as fi:
            ik = set(keys_of(fi))
            check(ik == {"saved_weight"},
                  f"interf 文件顶层对象 == {{'saved_weight'}}（实际 {sorted(ik)}）")
            tree = fi["saved_weight"]
            check(getattr(tree, "classname", "") == "TTree", "interf saved_weight 是 TTree")
            check(tree.title == "interference shapes per event",
                  f"interf tree title 精确匹配（{tree.title!r}）")
            exp_br = ["totalweight", "weight_wave_A", "weight_wave_B", "weight_wave_C",
                      "interf_0_1", "interf_1_2", "Kp_px", "Kp_py", "Kp_pz", "Kp_E"]
            check(branch_names(tree) == exp_br,
                  f"interf 分支顺序 == {exp_br}（{branch_names(tree)}）")
            check(tree.num_entries == 2, f"interf 2 entries（{tree.num_entries}）")
            exp = {
                "totalweight": [5.0, 10.0],
                "weight_wave_A": [0.5, 1.0],
                "weight_wave_B": [1.5, 2.0],
                "weight_wave_C": [2.5, 3.0],
                "interf_0_1": [0.05, 0.1],
                "interf_1_2": [0.15, 0.2],
                "Kp_px": [2.0, 6.0],
                "Kp_py": [3.0, 7.0],
                "Kp_pz": [4.0, 8.0],
                "Kp_E": [1.0, 5.0],
            }
            for branch, want in exp.items():
                got = as_float_list(tree, branch)
                check(np.allclose(got, want, rtol=0, atol=1e-12),
                      f"interf.{branch}（{got.tolist()}）")
            tn = tree.typenames()
            check(all(str(tn.get(b, "")).startswith(("double", "Double_t"))
                      for b in exp_br),
                  f"interf 分支均为 double（typenames={tn}）")
    except Exception as exc:  # noqa: BLE001
        check(False, f"interf 文件校验异常: {exc}")

    if failures:
        print(f"[verify_result_writer] {failures} 项失败")
        return 1
    print("[verify_result_writer] all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
