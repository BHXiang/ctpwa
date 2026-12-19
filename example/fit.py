import torch
import numpy as np
import time
import os
import re
import sys
import csv
import argparse
import logging
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, TypedDict

# ---- 后端：`--cpu` 必须在 `import ctpwa` **之前**生效 ----
# ctpwa（≥0.3.15）在 import 期就按 `CTPWA_DEVICE` 探测并**互斥加载** `_cuda`/`_cpu`，
# import 之后再想换后端已经来不及。因此和 `--config`/`--fit-mode` 一样，先在 argv 里找它。
_ARGV = sys.argv[1:]
_FORCE_CPU = "--cpu" in _ARGV
if _FORCE_CPU:
    if os.environ.get("CTPWA_DEVICE", "").lower() == "cuda":
        print("注意：命令行 --cpu 覆盖环境变量 CTPWA_DEVICE=cuda")
    os.environ["CTPWA_DEVICE"] = "cpu"
# “显式要求 CPU”：加了 `--cpu`，或用户自己设了 `CTPWA_DEVICE=cpu`（两种都算有意为之）
_EXPLICIT_CPU = _FORCE_CPU or os.environ.get("CTPWA_DEVICE", "").lower() == "cpu"

import ctpwa
from ctpwa.diagnostics import analyze_hessian, map_errors_to_params

log = logging.getLogger("pwa-fit")

# 实际加载的后端（'cuda'/'cpu'）→ 张量设备。fit.py 的张量必须与后端同设备，
# 否则会把 CUDA 张量喂给 `_cpu.so`（反之亦然）。单测里 ctpwa 被 stub 掉，故做兜底。
try:
    _BACKEND = str(ctpwa.backend()).lower()
except Exception:  # pragma: no cover - stub/异常兜底
    _BACKEND = "cpu"
_DEV = "cuda" if _BACKEND == "cuda" else "cpu"


# ============================================================
# 类型（仅静态提示，运行时仍是普通 dict）
# ============================================================
class ErrDict(TypedDict, total=False):
    """`_errors_from_hessian` 的返回结构（可行子空间判据 + 非正定回退）。"""

    coupling_real_errors: Any
    coupling_imag_errors: Any
    res_errors: Any
    mode_used: str
    n_flat: int
    is_pd: bool
    is_pd_full: bool
    min_eig: float
    max_eig: float
    cond_num: float
    full_min_eig: float
    full_max_eig: float
    n_negative_reduced: int
    n_negative_full: int
    n_active: int
    active_params: list
    kkt_grad_max: float
    kkt_ok: bool
    diag_note: str
    cov: Any
    cov_labels: Any
    cov_mode: Any


class RunResult(TypedDict, total=False):
    """`optimize_single_run` 的返回结构。"""

    run_id: int
    final_params: torch.Tensor
    final_nll: float
    nll_history: list
    iterations: int
    evals: int
    n_iter: int
    time: float
    hessian_time: float
    optimizer_status: str
    is_positive_definite: bool
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    coupling_real_errors: Any
    coupling_imag_errors: Any
    res_errors: Any
    err_mode_used: str
    n_flat_dirs: int
    polish_status: str


# ============================================================
# 常量
# ============================================================
_REPARAM_EPS = 1e-12  # reparam 幅度 sigmoid 夹取下限
_SO_COMPLEX_DTYPE = None  # 缓存 ctpwa .so 的复数精度（None=未探测/探测失败）
_RES_NOISE_FRAC = 0.1  # 共振态初值噪声幅度（占 free_range 区间的比例）

# 输出约定（受 -v/-q 控制的是 log，print 始终可见）：
#   RESULT  → print：结果表/配置 dump/进度/落盘提示/可复现 tag（[seed]/[ensemble]/[param-err]/[ff]）
#   DIAG    → log.info：内部诊断（pLBFGS/polish 的迭代与统计）
#   VERBOSE → log.info/debug：仅在 --opt-verbose / FIT_OPT_PROF / -vv 等开关下输出
#   WARN/ERR→ log.warning/error


def _result_sort_key(res, prefer_pd=False):
    """结果排序：polish-all 可先做物理有效性筛选，再比较 NLL。"""
    nll = float(res["final_nll"])
    if prefer_pd:
        return (0 if bool(res.get("is_positive_definite", False)) else 1, nll)
    return (nll,)


# ============================================================
# 初始化分析对象
# ============================================================
def _config_path_from_argv(default: str = "config.yml") -> str:
    """在 argparse 之前取出 --config 的值（绝对路径）。

    ⚠ 分析对象在**模块导入期**构建（早于 main() 解析参数），因此必须在这里就
    取出 --config，否则 ctpwa 只会读 cwd 下的 config.yml，`--config` 会静默失效。
    """
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return os.path.abspath(argv[i + 1])
        if a.startswith("--config="):
            return os.path.abspath(a.split("=", 1)[1])
    return os.path.abspath(default)


# 调用者**原始** cwd：`--output-dir` / `--warm-start` / `--resume` 这类 CLI 路径按它固化
# （import 期我们会切到 config 目录，见下面的 `_CFG_DIR`；那时 `os.path.abspath` 就不对了）。
_ORIG_CWD = os.getcwd()


def _config_data_paths(config_path: str) -> dict:
    """粗读 config 的 `Data` 段各键的文件路径（**仅供启动自检打印**，不做 YAML 解析）。

    只认本仓库的两种写法，其它一律跳过（`{}` 或缺某些键），不会抛异常：

        key:  [dat, "path"]        # 单行 flow（也支持 [ROOT, "/x.root", ...]）
        key:                       # 块式
          [
            dat,
            "path",
          ]
    """
    keys = ("data", "phsp", "phsp_truth", "bkg", "bkg_weights")
    out: dict = {}
    try:
        with open(config_path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return out
    i0 = next((i for i, ln in enumerate(lines) if re.match(r"^Data:\s*$", ln)), None)
    if i0 is None:
        return out
    i1 = len(lines)
    for i in range(i0 + 1, len(lines)):
        ln = lines[i]
        if ln.strip() and not ln[0].isspace() and not ln.lstrip().startswith("#"):
            i1 = i
            break
    for i in range(i0 + 1, i1):
        m = re.match(r"^\s*(" + "|".join(keys) + r")\s*:(.*)$", lines[i])
        if not m:
            continue
        key, rest = m.group(1), m.group(2).strip()
        if rest:
            mm = re.search(r'"([^"]+)"', rest)
            if mm:
                out[key] = mm.group(1)
            continue
        for j in range(i + 1, min(i + 8, i1)):
            if lines[j].lstrip().startswith("#"):
                continue
            mm = re.search(r'"([^"]+)"', lines[j])
            if mm:
                out[key] = mm.group(1)
                break
    return out


def _fit_mode_from_argv(default=0):
    """在 argparse 之前取出 --fit-mode。

    ⚠ 分析对象在**模块导入期**构造，而 fit_mode 只能在构造期决定
    （构造后 setFitMode 改不了参数化）→ 必须在这里取。
    0=FREEPARAMS(chain×step), 1=VSPACE(逐振幅, Hessian 二阶项恒为 0 → 精确)。
    """
    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--fit-mode" and i + 1 < len(argv):
            return int(argv[i + 1])
        if a.startswith("--fit-mode="):
            return int(a.split("=", 1)[1])
    return int(os.environ.get("FIT_MODE", default))


# ---- config 目录：**在构造 analysis 之前**切过去 ----
# 为什么必须在构造前：C++ 在**构造期**就按 **cwd** 打开 data/phsp/bkg（Analysis.cu），
# 而 phsp_truth 是 FF/效率时才打开、Resonances/Constraints.chains 等外部文件由 C++ 按
# **config 目录**解析（Config.cu 的 parent_path）。提前 chdir 后三类口径统一为
# 「config 内的相对路径 = 相对 config 目录」，避免同一个 config 在不同目录下跑出
# 「数据读到了、效率却是 0 事件」这类不一致。
_CFG_PATH = _config_path_from_argv()
_CFG_DIR = os.path.dirname(_CFG_PATH)
if os.path.isdir(_CFG_DIR) and os.getcwd() != _CFG_DIR:
    print(f"切换到配置目录: {_CFG_DIR}")
    os.chdir(_CFG_DIR)

_FIT_MODE = _fit_mode_from_argv()
int_time1 = int(time.time())
ana = ctpwa.analysis(_CFG_PATH, _FIT_MODE)
int_time2 = int(time.time())
print(f"振幅初始化耗时: {int_time2 - int_time1} 秒")

# 参数信息
params_names = (
    ana.getParamNames()
)  # 前 n_coupling_free 个耦合名 + 后 n_res_free 个共振态名
n_coupling_free = ana.getNVector()  # 自由耦合复数参数数

# 共振态参数信息
free_res_info = ana.getFreeResParams()  # [3, n_res] float64 CPU
n_res_free = free_res_info.shape[1]

print(f"耦合参数数量: {n_coupling_free}")
print(f"共振态参数数量: {n_res_free}")


# ============================================================
# 生成初始参数（共享实现；模块级函数仅为向后兼容包装器）
# ============================================================
def _generate_initial_params(
    n_coupling_free: int,
    free_res_info: torch.Tensor,
    seed: int = 42,
    device: str = _DEV,
) -> torch.Tensor:
    """生成统一参数向量 [real_coupling | imag_coupling | theta]。

    Layout: [real_0..real_{n_free-1}, imag_0..imag_{n_free-1}, theta_0..]
    real_0=1.0, imag_0=0.0 为固定参考振幅。
    seed<=42 时共振态参数取 PDG 初值；seed>42 时在 bounds 内加 _RES_NOISE_FRAC 噪声。
    ⚠ 该函数被类方法与废弃包装器共用；抽样顺序不可改（本地 bit-exact 单测依赖）。
    """
    n_res = free_res_info.shape[1]
    n_total = 2 * n_coupling_free + n_res
    params = torch.zeros(n_total, dtype=torch.float64, device=device)

    torch.manual_seed(seed)

    # 耦合（一次性抽随机数再向量化赋值，保持旧 RNG 抽样顺序: 先全部 re 再全部 im）
    params[0] = 1.0  # 固定参考
    nvar = n_coupling_free - 1
    if nvar > 0:
        r_re = torch.rand(2 * nvar, device=device).double()
        r_im = torch.rand(2 * nvar, device=device).double()
        amp_re, ph_re = r_re[0::2] * 0.5, r_re[1::2] * 2 * torch.pi
        amp_im, ph_im = r_im[0::2] * 0.5, r_im[1::2] * 2 * torch.pi
        params[1:n_coupling_free] = amp_re * torch.cos(ph_re)
        params[n_coupling_free] = 0.0  # 固定参考
        params[n_coupling_free + 1 : 2 * n_coupling_free] = amp_im * torch.sin(ph_im)
    else:
        params[n_coupling_free] = 0.0  # 固定参考

    # 共振态参数
    if n_res > 0:
        init_vals = free_res_info[0].to(device=device, dtype=torch.float64)
        if seed > 42:
            torch.manual_seed(seed)
            lower = free_res_info[1].to(device=device, dtype=torch.float64)
            upper = free_res_info[2].to(device=device, dtype=torch.float64)
            noise = (
                (torch.rand(n_res, device=device, dtype=torch.float64) - 0.5)
                * _RES_NOISE_FRAC
                * (upper - lower)
            )
            init_vals = torch.clamp(
                init_vals + noise,
                lower + 1e-7 * (upper - lower),
                upper - 1e-7 * (upper - lower),
            )
        params[2 * n_coupling_free :] = init_vals
    return params


def generate_initial_params(
    n_coupling_free: int,
    free_res_info: torch.Tensor,
    seed: int = 42,
    device: str = _DEV,
) -> torch.Tensor:
    """向后兼容包装器。新代码请用 optimizer.generate_initial_params(seed)。"""
    import warnings

    warnings.warn(
        "generate_initial_params() 已移入 UnifiedPWAOptimizer 类方法，"
        "请直接使用 optimizer.generate_initial_params(seed=...)",
        DeprecationWarning,
        stacklevel=2,
    )
    return _generate_initial_params(n_coupling_free, free_res_info, seed, device)


# ============================================================
# 构建自由耦合参数 -> 振幅下标的映射
# ============================================================


# ============================================================
# 有界优化: projected L-BFGS（状态全程在 GPU，无 CPU<->GPU 往返）
# ============================================================
def projected_lbfgs(
    f_grad,
    x0,
    lo,
    hi,
    m=20,
    max_iter=500,
    gtol=1e-8,
    ftol=1e-12,
    max_ls=25,
    record=None,
    verbose=False,
    profile=False,
    twoloop="batched",
    names=None,
):
    """盒约束 [lo, hi] 上的 L-BFGS：投影梯度活跃集 + 可行 Armijo 线搜索。

    与 `torch.optim.LBFGS + clamp + 梯度清零` 的四点本质区别：
      1. 停机判据用**投影梯度** pg = P(x-g) - x 的无穷范数（‖pg‖=0 ⟺ KKT），
         不会被"清零后的梯度"骗成伪收敛；
      2. 活跃集（贴边且下降方向朝外）从拟牛顿方向中剔除（对应分量置 0），
         冻结坐标不再向自由坐标泄漏伪曲率；
      3. 步长先夹到第一个撞界拐点 t_max，在 [0, t_max] 内 x+t·d 严格不越界，
         目标函数沿搜索路径光滑 → Armijo 线搜索的假设成立（不需要任何 clamp）；
      4. 曲率对 (s,y) 仅在 yᵀs > 1e-10·|s||y| 时保留，保证 H 近似正定。

    f_grad(x) -> (f: float, g: Tensor)：必须返回**真实**目标值与梯度，
    不得修改 x、不得 clamp（边界由本函数负责）。

    lo/hi 与 x0 同 device/dtype；固定参数用 lo == hi 表示。
    record : 可选 list，每次函数求值的 f 会 append 进去。

    返回 (x, f, status)，status ∈
      'projected-gradient' 真 KKT 收敛
      'no-descent'          找不到下降方向（可能落在鞍点 → 该上二阶 polish）
      'ftol'                函数值相对下降小于 ftol
      'max-iter'            到达迭代上限

    性能（本版）:
      * 曲率历史常驻 (m, n) 缓冲 + 有效长度 k_hist（替代 [(s,y,rho)] 列表）；
      * two-loop 用**闭式三角求解**（第一/第二循环分别是严格上/下三角系统），
        two-loop 本身 ~110 op/次且与 m 无关；逐对 torch.dot 在 m=50 时 ≈760 op
        （GPU 上每个 op ≈ 一次 kernel launch，是主要固定开销）。整迭代
        850 → 373 ATen op（m=50），即 ≈2.3x，且不再随 m 增长；
      * 非 verbose 时不算 n_active、用浮点掩码替代布尔索引散播 + 去掉
        blocked.any()（实测 device sync 7.16 → 6.14 次/迭代）；
      * profile=True 打印 eval/house 耗时占比（env: FIT_OPT_PROF=1）。
    """
    dev, dt = x0.device, x0.dtype
    x = torch.clamp(x0.clone(), lo, hi)
    # 曲率历史: 常驻 (m, n) 缓冲（等价原 [(s, y, rho)] 列表）
    n_dim = x.numel()
    S_buf = torch.empty((m, n_dim), device=dev, dtype=dt)
    Y_buf = torch.empty_like(S_buf)
    R_buf = torch.empty((m,), device=dev, dtype=dt)
    # 滚动用的第二组缓冲（history 满时把 S[1:] 拷进 S2[:-1] 后交换，避免
    # 同张量重叠切片 copy_ 触发 "single memory location" 报错）
    S_buf2 = torch.empty_like(S_buf)
    Y_buf2 = torch.empty_like(S_buf)
    R_buf2 = torch.empty_like(R_buf)
    k_hist = 0
    I_buf = torch.eye(m, device=dev, dtype=dt)  # 闭式 two-loop 的三角求解用
    mask_f = torch.empty_like(x)  # 自由分量浮点掩码（免布尔散播/同步）
    ratio = torch.empty_like(x)  # 撞界拐点缓冲（每轮只 fill_）

    t_eval = 0.0  # f_grad 累计耗时（profile=True）
    n_eval = 0
    t_loop = time.perf_counter() if profile else 0.0
    diag = {
        "trials": {},
        "fallback": 0,
        "restart_ls": 0,
        "restart_nod": 0,
        "restart_step0": 0,
        "restart_stall": 0,
        "capped": 0,
        "max_ls_hit": 0,
    }
    slow_log = []  # profile=True 时记录"多试探迭代"的方向结构（只读诊断）
    gam_val = float("nan")

    def call(z):
        nonlocal t_eval, n_eval
        if profile:
            _t0 = time.perf_counter()
        fv, gv = f_grad(z)
        if profile:
            t_eval += time.perf_counter() - _t0
            n_eval += 1
        if record is not None:
            record.append(fv)
        return fv, gv

    f, g = call(x)
    status = "max-iter"
    n_active = 0
    restarts = 0  # 线搜索失败/方向退化时清空曲率历史重启的次数
    tiny_streak = 0  # 连续"ΔNLL≈0"的迭代数（不当作收敛）
    n_ls_fallback = 0  # 靠"回溯最优点"接受（而非 Armijo）的次数
    w = hi - lo
    thr_edge = 1e-8 * w  # 贴边判定阈值（与 x 无关，循环外算一次）
    fixed = lo >= hi  # 固定参数（lo == hi），循环不变量

    if (not torch.isfinite(g).all().item()) or not (f == f and abs(f) != float("inf")):
        # 随机初值发散（梯度/目标非有限）—— 直接判该 run 失败，不要白烧 25 次线搜索
        if verbose:
            log.info(f"    [pLBFGS] stop: status=nan-start, NLL={f}")
        return x, f, "nan-start"

    for it in range(max_iter):
        # ---- ① 停机判据: 投影梯度 (≡ KKT) ----
        pg = x - torch.clamp(x - g, lo, hi)
        pg_inf = pg.abs().max().item()
        if pg_inf <= gtol:
            status = "projected-gradient"
            break

        # ---- ② 活跃集: 贴边且下降方向 (−g) 朝外 ----
        at_lo = (x - lo) <= thr_edge
        at_hi = (hi - x) <= thr_edge
        active = ((at_lo & (g > 0)) | (at_hi & (g < 0))) & (~fixed)
        free = ~(active | fixed)
        # n_active 只服务于 verbose 日志 —— 非 verbose 时不付这次 device sync
        n_active = int(active.sum().item()) if verbose else 0
        if not bool(free.any()):
            status = "projected-gradient"  # 全部是活跃约束 → 已是 KKT
            break

        # ---- ③ 方向: two-loop recursion（冻结分量方向置零） ----
        # 闭式解: 第一循环 (I + R·U)a = R·b、第二循环 (I + R·V)β = R(γc + V a)
        # 都是单位对角三角系统，用两次 solve_triangular + 几个 matmul 完成，
        # 与逐对 torch.dot 的顺序循环**逐元素等价**（实测相对差 ~5e-16）。
        # op 数从 O(m)（m=50 时 ≈760）降到常数 ≈110，且与 m 无关。
        if k_hist == 0:
            d = -g
        elif twoloop == "legacy":
            # A/B 对照用: 逐对 torch.dot 的原始顺序循环（m=50 时 ≈760 op/次）。
            # rho 取回 Python float，保持与原实现算子数一致（多一次同步可忽略）。
            rho_l = R_buf[:k_hist].tolist()
            q = g.clone()
            alphas = []
            for i in range(k_hist - 1, -1, -1):
                a = rho_l[i] * torch.dot(S_buf[i], q)
                alphas.append(a)
                q = q - a * Y_buf[i]
            s_l, y_l = S_buf[k_hist - 1], Y_buf[k_hist - 1]
            gam_val = float(torch.dot(s_l, y_l) / torch.dot(y_l, y_l))
            q = q * gam_val
            r = q
            for i in range(k_hist):
                a = alphas[k_hist - 1 - i]
                b = rho_l[i] * torch.dot(Y_buf[i], r)
                r = r + S_buf[i] * (a - b)
            d = -r
        else:
            S = S_buf[:k_hist]
            Y = Y_buf[:k_hist]
            R = R_buf[:k_hist]
            M = S @ Y.t()  # M_ij = s_i·y_j
            I = I_buf[:k_hist, :k_hist]
            a = torch.linalg.solve_triangular(
                I + R[:, None] * torch.triu(M, 1),
                (R * (S @ g)).unsqueeze(1),
                upper=True,
            ).squeeze(1)
            q = g - Y.t() @ a
            gam = torch.dot(S[k_hist - 1], Y[k_hist - 1]) / torch.dot(
                Y[k_hist - 1], Y[k_hist - 1]
            )
            gam_val = float(gam)
            V = torch.tril(M.t(), -1)  # V_ij = y_i·s_j (j<i)
            be = torch.linalg.solve_triangular(
                I + R[:, None] * V,
                (R * (gam * (Y @ q) + V @ a)).unsqueeze(1),
                upper=False,
            ).squeeze(1)
            d = -(gam * q + S.t() @ (a - be))
        # 非自由分量置零：乘法掩码替代 d[~free]=0.0（1 op、无散播、无 any() 同步）
        # ⚠ 关键: 拟牛顿方向 d 在贴界坐标上可能指向盒外（虽然梯度指向盒内），
        #   这时 ratio=(界−x)/d=0/负 → t_break=0 → **整步被算成 0** → ΔNLL=0
        #   → 被 ftol 误判成收敛（实测: 9 次求值、|pg| 还剩 300 就"收敛"）。
        #   处理: 贴界且方向朝外的分量直接置零（这一步它本来也动不了）。
        blocked = ((at_lo & (d < 0)) | (at_hi & (d > 0))) & free
        free = free & (~blocked)  # 等价原来的 if any(): 置零 + 收窄 free
        mask_f.copy_(free)
        d = d * mask_f
        gtd = torch.dot(g, d)
        if (not bool(torch.isfinite(gtd))) or gtd >= 0:
            d = -pg * mask_f  # 退化 → 投影最速下降（在界上恒可行）
            gtd = torch.dot(g, d)
            if (not bool(torch.isfinite(gtd))) or gtd >= 0:
                # 曲线历史被污染 → 清空重来（最多 8 次）后再判定失败
                if restarts < 8 and pg_inf > gtol * 1e3:
                    k_hist = 0
                    restarts += 1
                    diag["restart_nod"] += 1
                    continue
                status = "no-descent"
                break
        if not bool(free.any()):
            # 其余方向都在界外 → 用投影最速下降/或已到 KKT
            d = -pg * mask_f
            if float(d.abs().max().item()) <= 0.0:
                status = "projected-gradient"
                break
            gtd = torch.dot(g, d)
            if gtd >= 0:
                status = "no-descent"
                break

        # ---- ④ 初始步长 + 可行步长上限 ----
        # 首轮 d=−g、|g| 可达 1e3~1e6；t0=min(1, 1/|g|_∞) 保证单个坐标首步移动
        # 不超过 1 个单位（量纲合理），避免 t=1 把线搜索炸掉回溯 20+ 次。
        if k_hist > 0:
            t = torch.ones((), device=dev, dtype=dt)
        else:
            t = torch.tensor(
                min(1.0, 1.0 / max(float(g.abs().max().item()), 1e-30)),
                device=dev,
                dtype=dt,
            )
        # 撞界拐点: t_break 会**正好**把那个坐标放到界上（下一步它就变成活跃约束）。
        # 注意不要因为 t_break 极小就去"冻结"该坐标 —— 那会让它永远到不了界。
        ratio.fill_(float("inf"))  # 复用缓冲（原来每轮 full_like 分配）
        pos = free & (d > 0)
        neg = free & (d < 0)
        ratio[pos] = (hi - x)[pos] / d[pos]
        ratio[neg] = (lo - x)[neg] / d[neg]
        t_break = ratio.min().item()
        capped = False
        if t_break < 1.0:
            t = torch.minimum(t, torch.tensor(max(t_break, 0.0), device=dev, dtype=dt))
            capped = True
            diag["capped"] += 1
        t = t.clamp(min=0.0, max=1.0)

        # ---- ⑤ Armijo 回溯（试试点一律 clamp 回盒内） ----
        accepted = False
        xn = x
        fn = f
        gn = g
        best_trial = None  # (fn, xn, gn, t) —— 回溯中目标最低的点
        n_trials = 0
        for _ in range(max_ls):
            xn = torch.clamp(x + t * d, lo, hi)
            fn, gn = call(xn)
            n_trials += 1
            if best_trial is None or fn < best_trial[0]:
                best_trial = (fn, xn, gn, t)
            if fn <= f + 1e-4 * t.item() * gtd.item():
                accepted = True
                break
            t = t * 0.5
        diag["trials"][n_trials] = diag["trials"].get(n_trials, 0) + 1
        if n_trials == max_ls:
            diag["max_ls_hit"] += 1
        if profile and n_trials >= 8:
            # 只读诊断: 多试探迭代的方向结构（哪几个坐标把 |d|∞ 顶起来了）
            absd = d.abs()
            top = torch.topk(absd, k=min(3, absd.numel()))
            slow_log.append(
                {
                    "it": it,
                    "trials": n_trials,
                    "d_inf": float(top.values[0].item()),
                    "t_acc": float(t.item()),
                    "gtd": float(gtd.item()),
                    "gam": gam_val,
                    "top": [
                        (
                            int(i),
                            float(v),
                            float(g[i].item()),
                            bool(
                                (x[i] <= lo[i] + thr_edge[i])
                                or (x[i] >= hi[i] - thr_edge[i])
                            ),
                        )
                        for v, i in zip(top.values, top.indices)
                    ],
                }
            )
        if not accepted:
            # 数值噪声底上 Armijo 可能永远无法满足（真下降被噪声掩盖）——
            # 标准做法是取回溯中"最好的点"，而不是判失败（torch 的
            # strong_wolfe 也是返回 bracket 最优点）。
            if best_trial is not None and best_trial[0] < f:
                fn, xn, gn, t = best_trial
                accepted = True
                n_ls_fallback += 1
                diag["fallback"] += 1
            elif restarts < 8 and pg_inf > gtol * 1e3:
                k_hist = 0
                restarts += 1
                diag["restart_ls"] += 1
                if verbose:
                    log.info(
                        f"    [pLBFGS] it{it}: 线搜索无下降 → 清空曲率历史重启 "
                        f"({restarts}/8)"
                    )
                continue
            else:
                status = "no-descent"
                break

        # ---- ⑥ 曲率对（正定保护） ----
        s = xn - x
        y = gn - g
        ys = torch.dot(y, s)
        if ys > 1e-8 * s.norm() * y.norm():
            if k_hist < m:
                S_buf[k_hist] = s.detach()
                Y_buf[k_hist] = y.detach()
                R_buf[k_hist] = 1.0 / ys.item()
                k_hist += 1
            elif m > 0:
                # 滚动: 丢掉最旧一对（等价 hist.pop(0)），尾部写入新对
                S_buf2[:-1].copy_(S_buf[1:])
                Y_buf2[:-1].copy_(Y_buf[1:])
                R_buf2[:-1].copy_(R_buf[1:])
                S_buf2[m - 1] = s.detach()
                Y_buf2[m - 1] = y.detach()
                R_buf2[m - 1] = 1.0 / ys.item()
                S_buf, S_buf2 = S_buf2, S_buf
                Y_buf, Y_buf2 = Y_buf2, Y_buf
                R_buf, R_buf2 = R_buf2, R_buf

        df = f - fn
        step_inf = float((t * d).abs().max().item())
        x, f, g = xn.detach(), fn, gn
        if verbose:
            log.info(
                f"    [pLBFGS] it{it:4d}  NLL={f:.6f}  Δ={-df:+.3e}  "
                f"|pg|={pg_inf:.2e}  t={t.item():.2e}  active={n_active}"
                f"{'  [capped]' if capped else ''}"
            )
        # ---- ⑦ 停机判据 ----
        # 唯一合法的收敛判据是 ① 投影梯度→0（KKT）。"一步几乎没进展"可能只是
        # 步长被截断/方向退化/噪声底，不能当作收敛：改为累计 stall，并周期性
        # 清空曲率历史重启；连续 stall 很多次才以 'stalled' 退出（明确不是收敛）。
        if step_inf <= 0.0:
            if restarts < 8:
                k_hist = 0
                restarts += 1
                diag["restart_step0"] += 1
                continue
            status = "stalled"
            break
        if df <= ftol * max(1.0, abs(f)):
            tiny_streak += 1
            if tiny_streak % 3 == 0 and restarts < 8:
                k_hist = 0  # 停滞 → 换个 H 近似再试
                restarts += 1
                diag["restart_stall"] += 1
                continue
            if tiny_streak >= 30:
                status = "stalled"  # 明确不是"收敛"
                break
        else:
            tiny_streak = 0

    if verbose:
        log.info(
            f"    [pLBFGS] stop: status={status}, NLL={f:.6f}, "
            f"active={n_active}, iter={it + 1}, evals={len(record) if record is not None else -1}"
        )
    if profile:
        n_it = it + 1 if max_iter > 0 else 0
        t_house = time.perf_counter() - t_loop - t_eval
        tot = max(t_eval + t_house, 1e-9)
        log.info(
            f"    [pLBFGS-prof] iters={n_it} evals={n_eval}  "
            f"eval={t_eval:.3f}s ({t_eval / max(n_eval, 1) * 1e3:.3f} ms/eval, "
            f"{100 * t_eval / tot:.1f}%)  "
            f"house={t_house:.3f}s ({t_house / max(n_it, 1) * 1e3:.3f} ms/iter, "
            f"{100 * t_house / tot:.1f}%)  "
            f"{n_eval / max(n_it, 1):.2f} eval/iter"
        )
        tr = diag["trials"]
        trial_hist = " ".join(f"{k}次×{tr[k]}" for k in sorted(tr))
        log.info(f"    [pLBFGS-diag] 线搜索试探分布: {trial_hist}")
        log.info(
            f"    [pLBFGS-diag] fallback={diag['fallback']} "
            f"max_ls 打满={diag['max_ls_hit']} 撞界cap={diag['capped']} "
            f"重启(线搜索)={diag['restart_ls']} 重启(无下降)={diag['restart_nod']} "
            f"重启(步长为0)={diag['restart_step0']} 重启(停滞)={diag['restart_stall']}"
        )
        if slow_log:
            log.info(
                f"    [pLBFGS-slow] 多试探迭代 {len(slow_log)} 次（≥8 次试探），"
                f"方向由哪些坐标顶起："
            )
            for r in slow_log[:30]:
                tops = "  ".join(
                    f"{(names[i] if names and i < len(names) else i)}"
                    f"(|d|={v:.2e},|g|={gv:.2e}{',贴边' if bnd else ''})"
                    for i, v, gv, bnd in r["top"]
                )
                log.info(
                    f"      it={r['it']:4d} trials={r['trials']:2d} "
                    f"t_acc={r['t_acc']:.2e} γ={r['gam']:.3e} "
                    f"gtd={r['gtd']:.3e} | {tops}"
                )
    return x, f, status


# ============================================================
# 重参数化（reparam）：把有界/半有界参数映射到无约束 u 空间
#   - 耦合: 极坐标 amp = amp_max·sigmoid(u_amp) (>0, 小幅度区≈对数幅度,
#           接近 amp_max 时自限幅), phi = u_phi (自由无界)
#   - 共振态: theta = lo + (hi-lo) * sigmoid(u_theta)
#   固定参考 re_0=1, im_0=0 不进入 u。u 布局 (长度 2*(nc-1)+n_res):
#   [u_amp_1..u_amp_{nc-1} | u_phi_1..u_phi_{nc-1} | u_theta_0..u_theta_{n_res-1}]
#   与 ptc-mle 的 sigmoid 重参数化、tf-pwa 的 Bound 软墙同源；区别是这里靠
#   autograd 自动传链式法则（无需手写 dy/dx）。
# ============================================================
def _so_complex_dtype() -> Optional[torch.dtype]:
    """返回与 ctpwa .so 编译精度匹配的 torch complex dtype（None=未知）。

    getFitFractions/getEfficiency 要求 vector 的复数 dtype 与 .so 精度一致；
    .so 为 double → complex128、float → complex64。探测失败（如 CPU 单测 stub）返回 None，
    由调用方按 params 实数精度兜底。
    """
    global _SO_COMPLEX_DTYPE
    if _SO_COMPLEX_DTYPE is not None:
        return _SO_COMPLEX_DTYPE
    try:
        prec = ctpwa.devicemanager().compiledPrecision()
        if prec == "double":
            _SO_COMPLEX_DTYPE = torch.complex128
        elif prec == "float":
            _SO_COMPLEX_DTYPE = torch.complex64
    except Exception:
        _SO_COMPLEX_DTYPE = None
    return _SO_COMPLEX_DTYPE


def _reparam_pack(
    params: torch.Tensor,
    nc: int,
    n_res: int,
    lower: torch.Tensor,
    upper: torch.Tensor,
    amp_max: float,
    eps: float = _REPARAM_EPS,
) -> torch.Tensor:
    """物理参数 -> 无约束 u。params: [re(nc) | im(nc) | theta(n_res)]。

    nc 为耦合复数个数（index 0 是固定参考）；n_res 为自由共振态参数个数。
    lower/upper 为共振态参数上下界（n_res>0 时必须给出）。
    耦合用极坐标 + sigmoid 软墙 amp=amp_max·sigmoid(u_amp)（S1）：
    小幅度区 ≈ exp(u_amp)（尺度不变），接近 amp_max 时 dρ/du→0 自限幅。
    """
    dtype, device = params.dtype, params.device
    re = params[1:nc]
    im = params[nc + 1 : 2 * nc]
    amp = torch.sqrt(re * re + im * im)
    phi = torch.atan2(im, re)
    s = (amp / amp_max).clamp(min=eps, max=1.0 - eps)
    u = [torch.log(s / (1.0 - s)), phi]
    if n_res > 0:
        lower = lower.to(dtype=dtype, device=device)
        upper = upper.to(dtype=dtype, device=device)
        span = (upper - lower).clamp(min=eps)
        sres = ((params[2 * nc :] - lower) / span).clamp(min=eps, max=1.0 - eps)
        u.append(torch.log(sres / (1.0 - sres)))
    return torch.cat(u)


def _reparam_unpack(
    u: torch.Tensor,
    nc: int,
    n_res: int,
    lower: torch.Tensor,
    upper: torch.Tensor,
    amp_max: float,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
) -> torch.Tensor:
    """无约束 u -> 物理参数（对 u 可微，供 autograd 链式法则）。

    amp = amp_max·sigmoid(u_amp) ∈ (0, amp_max)：小幅度区 ≈ exp(u_amp)，
    接近上限时梯度→0（自限幅，防对数幅度自加速失控，S1）；theta 用
    sigmoid 落在 (lo, hi) 内。
    """
    k = nc - 1
    if amp_max and amp_max > 0:
        amp = amp_max * torch.sigmoid(u[:k])
    else:
        amp = torch.exp(u[:k])
    phi = u[k : 2 * k]
    re = amp * torch.cos(phi)
    im = amp * torch.sin(phi)
    # 预分配输出、按块填充（替代 list + cat 的多次分配；autograd 经 CopySlices 传递）
    out = torch.zeros(2 * nc + n_res, dtype=dtype, device=device)
    out[0] = 1.0  # 固定参考 re_0 = 1
    out[1 : 1 + k] = re
    out[nc + 1 : nc + 1 + k] = im
    if n_res > 0:
        lower = lower.to(dtype=dtype, device=device)
        upper = upper.to(dtype=dtype, device=device)
        theta = lower + (upper - lower) * torch.sigmoid(u[2 * k :])
        out[2 * nc :] = theta
    return out


# ============================================================
# 统一拟合目标（Objective / LikelihoodTerm）兼容层（Phase 4 / G4）
# ============================================================
def _objective_attr(obj, name, default=None):
    """读取统一 Objective 的只读属性（兼容 property 或零参方法两种写法）。"""
    if not hasattr(obj, name):
        if default is not None:
            return default
        raise AttributeError(f"objective 缺少只读属性 {name!r}")
    value = getattr(obj, name)
    if callable(value) and not isinstance(value, torch.Tensor):
        value = value()
    return value


def _objective_as_scalar(value, params, what="value"):
    """把 objective 返回值规整为 float64 标量张量（保留可微 torch 图）。"""
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, dtype=torch.float64, device=params.device)
    elif value.dtype != torch.float64 or value.device != params.device:
        value = value.to(device=params.device, dtype=torch.float64)
    if value.numel() != 1:
        raise RuntimeError(
            f"objective.{what} 必须返回标量 (numel=1)，实际 shape={tuple(value.shape)}"
        )
    return value.reshape(())


def _objective_as_vector(value, params, what="gradient"):
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, dtype=torch.float64, device=params.device)
    elif value.dtype != torch.float64 or value.device != params.device:
        value = value.to(device=params.device, dtype=torch.float64)
    if value.dim() != 1 or value.shape[0] != params.numel():
        raise RuntimeError(
            f"objective.{what} 必须返回形状 [{params.numel()}]，"
            f"实际 shape={tuple(value.shape)}"
        )
    return value.detach().clone()


def _objective_as_matrix(value, params, what="hessian"):
    n = params.numel()
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value, dtype=torch.float64, device=params.device)
    elif value.dtype != torch.float64 or value.device != params.device:
        value = value.to(device=params.device, dtype=torch.float64)
    if value.dim() != 2 or tuple(value.shape) != (n, n):
        raise RuntimeError(
            f"objective.{what} 必须返回形状 [{n}, {n}]，"
            f"实际 shape={tuple(value.shape)}"
        )
    return value.detach()


def _legacy_n_params(ana) -> int:
    getter = getattr(ana, "getNParams", None)
    if callable(getter):
        return int(getter())
    n_vec = int(ana.getNVector())
    if hasattr(ana, "getNFreeTheta"):
        n_theta = int(ana.getNFreeTheta())
    elif hasattr(ana, "getFreeResParams"):
        n_theta = int(ana.getFreeResParams().shape[1])
    else:
        n_theta = 0
    return 2 * n_vec + n_theta


class _LegacyAnalysisObjective:
    """旧 analysis / 测试桩的 Objective 兼容适配器。

    只用于没有 ``getObjective`` 的旧对象（例如 tests/test_reparam.py 的 stub）。
    新代码路径一律经统一 Objective 接口；本类仅把旧的 getNLL/getHessian 包成
    value/gradient/hessian，不涉及模型/求值层重建。
    """

    def __init__(self, ana):
        self._ana = ana
        self.nModelParams = _legacy_n_params(ana)
        self.nParams = self.nModelParams
        self.nNuisanceParams = 0
        self.nuisanceNames = []
        self.hasNll = True
        try:
            self.paramNames = list(ana.getParamNames())
        except Exception:
            self.paramNames = []
        self.nVector = int(ana.getNVector()) if hasattr(ana, "getNVector") else None
        self.nTheta = (
            int(ana.getNFreeTheta()) if hasattr(ana, "getNFreeTheta") else None
        )

    def value(self, params):
        return self._ana.getNLL(params)

    def gradient(self, params):
        p = params.detach().clone().requires_grad_(True)
        nll = self._ana.getNLL(p)
        return torch.autograd.grad(nll, p)[0].detach()

    def hessian(self, params):
        return self._ana.getHessian(params)

    def valueAndGrad(self, params):
        return self.value(params), self.gradient(params)

    def evaluate(self, params, need_hessian=True):
        out = {"value": self.value(params), "gradient": self.gradient(params)}
        if need_hessian:
            out["hessian"] = self.hessian(params)
        return out


# ============================================================
# 优化器
# ============================================================
class UnifiedPWAOptimizer:
    """PWA 拟合器：目标求值/梯度/Hessian 只经统一 Objective 接口。

    ``self.analysis`` 仅用于非目标查询（份额/效率/参数名/写结果等）；拟合目标
    value/gradient/hessian 全部走 ``self.objective``（默认 ``analysis.getObjective()``，
    也可通过构造参数 ``objective=`` 注入合成/自定义 Objective）。
    nuisance/profile 参数拟合留待 F1；当前构造时要求 ``nNuisanceParams() == 0``。
    """

    def __init__(
        self,
        ana,
        free_res_info,
        params_names,
        v_max=None,
        project_grad=None,
        optimizer_kind="reparam",
        amp_max=None,
        amp_lambda=None,
        err_mode=None,
        err_tau=None,
        objective=None,
    ):
        self.analysis = ana
        self.params_names = params_names
        self.device = _DEV
        self.best_nll = float("inf")
        self.best_params = None
        self.all_results = []

        self.n_coupling_free = ana.getNVector()
        self.n_res_free = free_res_info.shape[1]
        self.n_params = 2 * self.n_coupling_free + self.n_res_free
        self.has_free_res = self.n_res_free > 0
        # 拟合目标统一经 Objective/LikelihoodTerm 接口：
        # 显式 objective= 优先；否则 analysis.getObjective()；旧对象退回兼容适配器。
        self.objective = self._resolve_objective(ana, objective, self.n_params)
        # 保存 free_res_info 供 generate_initial_params 使用
        self._free_res_info = free_res_info
        # 耦合幅度上界（防 LBFGS 放飞，实测随机初值放开共振态参数时
        # 耦合会无界增长到 1e14 → 振幅溢出）+ 投影梯度（防边界伪收敛）。
        # ⚠️ 默认 10000 而不能更小: 不同波的振幅归一化差异极大
        # （ONE 模型/弱归一化波如 PHSP 需要 |v|~300-1000，实测本模型
        # 最佳解 |A| 达 297；v_max=50 会把它们掐死在墙上，模型形状被
        # 强制扭曲 → 拟合直接失败/正 NLL）。
        # 优先级: 构造参数 > FIT_VMAX/FIT_PROJECT 环境变量 > 默认值
        self.v_max = (
            v_max if v_max is not None else float(os.environ.get("FIT_VMAX", "10000.0"))
        )
        _pg = (
            project_grad
            if project_grad is not None
            else os.environ.get("FIT_PROJECT", "1")
        )
        self.project_grad = _pg if isinstance(_pg, bool) else str(_pg) == "1"
        # reparam 幅度软墙上限（S1）: amp = amp_max·sigmoid(u_amp)，防对数幅度
        # 沿简并方向自加速失控；小幅度区仍≈exp。默认 1000（实测最佳 |A|≈297）。
        self.amp_max = (
            amp_max
            if amp_max is not None
            else float(os.environ.get("FIT_AMP_MAX", "1000.0"))
        )
        # reparam 幅度罚项（S2）: loss = NLL + λ·Σ|A_i|²，只进优化 loss，
        # 报告 NLL/Hessian 仍用真实 NLL。**默认 0（关闭）**：等价于给每个非参考
        # 耦合一个 σ=1/√(2λ) 的高斯先验，λ=1e-4 时 σ≈70.7（相对参考波 |v0|=1），
        # 对现实干涉深度（d=0.1~0.95）几乎不咬人 —— 详见 README §11。开启后可用于
        # 抑制"同共振不同 LS 两波相互抵消"的简并方向把幅度吹到 --amp-max 软墙帽。
        self.amp_lambda = (
            amp_lambda
            if amp_lambda is not None
            else float(os.environ.get("FIT_AMP_LAMBDA", "0"))
        )
        # 优化器种类（默认 "reparam"，与上游一致）:
        #   "reparam" (默认)   = 重参数化软墙（耦合 sigmoid 幅度极坐标 + 共振态
        #                        sigmoid）+ torch LBFGS(strong_wolfe)，无投影/活跃集
        #                        （推荐；配 amp_max/amp_lambda，见 README）
        #   "projected"        = projected_lbfgs —— 盒约束优化，状态全在 GPU；
        #                        KKT 判据 gtol=1e-5 本模型达不到 → 常跑到 max-iter
        #   "lbfgs"            = 旧路径 torch.optim.LBFGS + clamp + 投影梯度清零，
        #                        仅用于 A/B 对照（在边界处会静默伪收敛）
        self.optimizer_kind = str(
            optimizer_kind
            if optimizer_kind is not None
            else os.environ.get("FIT_OPTIMIZER", "reparam")
        ).lower()
        # 参数误差模式（Hessian 非正定时的回退）:
        #   auto  : PD → 直接求逆；非 PD → 自动退化 pinv
        #   strict: 原行为（非 PD 就不给误差）
        #   pinv  : 强制伪逆（丢掉 λ<τλmax 的方向）
        #   psd   : 强制把 λ 截到 τλmax 后求逆（更保守）
        # 默认策略（C）: 显式值 > FIT_ERR_MODE > (reparam→auto, 其它→strict)
        _em = err_mode if err_mode is not None else os.environ.get("FIT_ERR_MODE")
        if _em is None:
            _em = "auto" if self.optimizer_kind == "reparam" else "strict"
        _em = _em.lower()
        self.err_mode = _em if _em in ("auto", "strict", "pinv", "psd") else "strict"
        self.err_tau = (
            err_tau
            if err_tau is not None
            else float(os.environ.get("FIT_ERR_TAU", "1e-6"))
        )
        # 每轮打印 projected L-BFGS 的 |pg|/active/ΔNLL（env FIT_OPT_VERBOSE=1）
        self.optimizer_verbose = _env_bool("FIT_OPT_VERBOSE", False)
        # 打印每次 run 的 eval / housekeeping 耗时占比（env FIT_OPT_PROF=1）
        self.optimizer_prof = _env_bool("FIT_OPT_PROF", False)
        # 曲率历史上限（env FIT_OPT_M，默认 50 = 旧行为）。闭式 two-loop 后
        # 每迭代 op 数与 m 几乎无关（实测 m=15/50 都是 ≈376 op/iter），而 m 越大
        # 收敛越快（well-cond: m=15 需 167 轮, m=50 只需 118 轮）→ 不砍 m。
        self.optimizer_m = _env_int("FIT_OPT_M", 50)
        # ---- 归因实验开关（默认 = 当前行为，仅用于 A/B）----
        # two-loop 实现: batched(默认, 闭式三角求解) / legacy(逐对 torch.dot)
        self.optimizer_twoloop = str(
            os.environ.get("FIT_OPT_TWOLOOP", "batched")
        ).lower()
        # honest=0: 投影路径也用 clamp + 投影清零梯度（隔离"真实梯度"这一项）
        self.optimizer_honest = _env_bool("FIT_OPT_HONEST", True)
        # legacy_sign=1: legacy 路径恢复旧的（写反的）投影符号，用于精确复现历史行为
        self.optimizer_legacy_sign = _env_bool("FIT_OPT_LEGACY_SIGN", False)
        # polish 步数上限（默认 200；969ad28 基线是 40）
        self.optimizer_polish_steps = _env_int("FIT_OPT_POLISH_STEPS", 200)
        # polish 统计（步数 / Hessian 次数 / 求值次数），供归因日志读取
        self._polish_stats = {}
        # 统一 Hessian 缓存: 同参数点只在第一次真正计算一步 getHessian，
        # 后续（正定性判定/参数误差/分支比误差）直接复用。
        self._hess_cache = None  # (params.clone(), hessian_full)

        # ---- 参数削减 (--reduce-params): 用精确 Hessian 的有效秩构造降维基 ----
        # rank_tau: 有效秩门槛 λ_i > tau·λmax (默认 1e-3 → 保留子空间条件数 ~1e3)
        # errors_truncate: Hessian 不定时不再"拒绝给误差", 改为在有效秩子空间上做
        #                  误差传播 σ²_m = Σ_{i∈keep} E[m,i]²/λ_i (冻结组合单独列出)
        self.rank_tau = float(os.environ.get("FIT_RANK_TAU", "1e-3"))
        self.rank_iters = _env_int("FIT_RANK_ITERS", 300)
        self.rank_fixed_point = _env_int("FIT_RANK_FIXED_POINT", 1)
        self.errors_truncate = _env_bool("FIT_ERRORS_TRUNCATE", True)
        self.bound_margin = float(os.environ.get("FIT_BOUND_MARGIN", "0.02"))
        # 有效秩的尺度: max(默认) / median / p90 —— 病态点(跑飞解 λmax 被抬高几个
        # 量级)应改用 median, 否则 tau·λmax 门槛过高会把有效秩压得过小。
        self.rank_scale = str(os.environ.get("FIT_RANK_SCALE", "max")).lower()
        self._last_reduction = None
        self._last_error_truncation = None
        self.fit_mode = int(os.environ.get("FIT_MODE", "0"))

        # 共振态参数bounds (GPU)
        if self.has_free_res:
            self._lower = free_res_info[1].to(dtype=torch.float64, device=self.device)
            self._upper = free_res_info[2].to(dtype=torch.float64, device=self.device)

    # --------------------------------------------------------
    # 统一 Objective 接口（Phase 4 / G4）
    # --------------------------------------------------------
    @staticmethod
    def _resolve_objective(ana, objective, expected_n_params):
        """解析并校验拟合目标：默认 analysis.getObjective()，支持 objective= 注入。"""
        if objective is None:
            getter = getattr(ana, "getObjective", None)
            if callable(getter):
                objective = getter()
            else:
                # 旧 analysis / 测试桩兼容：仅调用旧 getNLL/getHessian。
                objective = _LegacyAnalysisObjective(ana)
        for meth in ("value", "gradient", "hessian"):
            if not callable(getattr(objective, meth, None)):
                raise TypeError(
                    f"UnifiedPWAOptimizer: objective 必须实现统一接口 {meth}(params)"
                    f"（当前 {type(objective).__name__} 缺少 {meth}）"
                )
        n_params = int(_objective_attr(objective, "nParams"))
        n_nuisance = int(_objective_attr(objective, "nNuisanceParams", 0))
        if n_nuisance != 0:
            raise ValueError(
                "UnifiedPWAOptimizer: 传入的 Objective 带有 nuisance/profile 参数 "
                f"(nNuisanceParams={n_nuisance})；fit.py 当前只支持 nNuisanceParams==0 "
                "的统一目标。nuisance/profile 拟合留待后续 feature track F1；"
                "请构造不带 nuisance_names 的 Objective（例如 analysis.getObjective()）。"
            )
        if n_params != int(expected_n_params):
            raise ValueError(
                f"UnifiedPWAOptimizer: objective.nParams={n_params} 与模型参数数 "
                f"{expected_n_params} 不一致"
            )
        return objective

    def _objective_value(self, params):
        """经统一 Objective 求标量目标值（保留可微图）。"""
        return _objective_as_scalar(self.objective.value(params), params, "value")

    def _objective_value_grad(self, params):
        """经统一 Objective 求 value + 梯度。

        优先 value + autograd（保持闭包/LBFGS 所需 torch 图，且 NLL 只需一次前向
        反向）；若 value 不可微/与参数图断开，则退回 objective.gradient(params)。
        返回的梯度为 detach 后的新张量。
        """
        p = (
            params
            if params.requires_grad
            else params.detach().clone().requires_grad_(True)
        )
        nll = _objective_as_scalar(self.objective.value(p), p, "value")
        grad = None
        if nll.requires_grad:
            grad = torch.autograd.grad(
                nll, p, retain_graph=False, allow_unused=True
            )[0]
        if grad is None:
            grad = self.objective.gradient(p)
        return nll, _objective_as_vector(grad, p, "gradient")

    def _objective_hessian(self, params):
        """经统一 Objective 求 Hessian [n_params, n_params]。"""
        return _objective_as_matrix(self.objective.hessian(params), params, "hessian")

    # --------------------------------------------------------
    def generate_initial_params(self, seed=42):
        """生成统一参数向量（实现见模块级 `_generate_initial_params`）。

        seed<=42 时共振态参数取 PDG 初值；seed>42 时在 bounds 内加 _RES_NOISE_FRAC 噪声。
        """
        params = _generate_initial_params(
            self.n_coupling_free, self._free_res_info, seed, self.device
        )
        print(
            f"生成初始参数 (seed={seed}): n_coupling={self.n_coupling_free}, "
            f"n_res={self.n_res_free}"
        )
        return params

    # --------------------------------------------------------
    def compute_loss_and_grad(self, params, honest=False):
        """计算 NLL 和梯度。params: float64, [n_params]

        honest=False : 兼容旧行为 —— 把参数 clamp 回界内，并把"指向界外"的梯度清零。
                       只给 legacy LBFGS 路径用（torch LBFGS 本身不理解 bounds）。
        honest=True  : 返回**真实梯度**、**不做任何 clamp**。给 projected L-BFGS 用：
                       边界由优化器内部的活跃集 + 可行线搜索处理，
                       这里动 x 或 g 都会破坏其收敛判据。
        """
        nc = self.n_coupling_free
        # 固定参考振幅 (1+0j)：始终钉死
        with torch.no_grad():
            params.data[0] = 1.0
            params.data[nc] = 0.0
        # 防御: projected 路径传进来的可能是普通张量；autograd.grad 需要它可求导
        if not params.requires_grad:
            params.requires_grad_(True)
        if not honest:
            with torch.no_grad():
                params.data[1:nc].clamp_(-self.v_max, self.v_max)
                params.data[nc + 1 : 2 * nc].clamp_(-self.v_max, self.v_max)
            # 共振态参数有界约束: clamp
            if self.has_free_res:
                with torch.no_grad():
                    start = 2 * nc
                    params.data[start:] = torch.clamp(
                        params.data[start:], self._lower, self._upper
                    )

        nll, grad = self._objective_value_grad(params)

        # 固定参数的梯度清零
        with torch.no_grad():
            grad[0] = 0.0
            grad[nc] = 0.0
            # legacy 路径的投影: 冻结条件 = 下降方向 (−grad) 指向盒外
            #   下界 且 grad>0 (想往下)   /   上界 且 grad<0 (想往上)
            # ⚠ 旧版写成 下界&grad<0 / 上界&grad>0，符号反了：那会冻结"从墙上
            #   回到盒内"的**合法下降方向**，使参数一旦贴边就再也回不来
            #   （实测最优解里 4/10 个自由参数钉死在 free_range 边界）。
            if not honest and self.project_grad:
                g_c = grad[1:nc]
                c = params[1:nc]
                g_i = grad[nc + 1 : 2 * nc]
                ci = params[nc + 1 : 2 * nc]
                if self.optimizer_legacy_sign:
                    # FIT_OPT_LEGACY_SIGN=1: 精确复现 969ad28 的历史行为（符号写反，
                    # 冻结了"从墙上回到盒内"的合法下降方向）——仅用于归因对照。
                    g_c[(c <= -self.v_max) & (g_c < 0)] = 0.0
                    g_c[(c >= self.v_max) & (g_c > 0)] = 0.0
                    g_i[(ci <= -self.v_max) & (g_i < 0)] = 0.0
                    g_i[(ci >= self.v_max) & (g_i > 0)] = 0.0
                    if self.has_free_res:
                        res_start = 2 * nc
                        g_r = grad[res_start:]
                        phys = params[res_start:]
                        g_r[(phys <= self._lower) & (g_r < 0)] = 0.0
                        g_r[(phys >= self._upper) & (g_r > 0)] = 0.0
                    return nll, grad
                g_c[(c <= -self.v_max) & (g_c > 0)] = 0.0
                g_c[(c >= self.v_max) & (g_c < 0)] = 0.0
                g_i[(ci <= -self.v_max) & (g_i > 0)] = 0.0
                g_i[(ci >= self.v_max) & (g_i < 0)] = 0.0
                if self.has_free_res:
                    res_start = 2 * nc
                    g_r = grad[res_start:]
                    phys = params[res_start:]
                    g_r[(phys <= self._lower) & (g_r > 0)] = 0.0
                    g_r[(phys >= self._upper) & (g_r < 0)] = 0.0

        return nll, grad

    # --------------------------------------------------------
    def bounds(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """构造 [lo, hi] 盒约束（与 params 同 device/dtype）。
        固定参数（re_0=1, im_0=0）用 lo==hi 表示。
        """
        lo = torch.full_like(like, -self.v_max)
        hi = torch.full_like(like, self.v_max)
        nc = self.n_coupling_free
        if self.has_free_res:
            s = 2 * nc
            lo[s:] = self._lower.to(like.dtype)
            hi[s:] = self._upper.to(like.dtype)
        lo[0] = hi[0] = 1.0
        lo[nc] = hi[nc] = 0.0
        return lo, hi

    # --------------------------------------------------------
    def optimize_single_run(
        self,
        initial_params: torch.Tensor,
        run_id: int = 0,
        max_iter: int = 500,
        lr: float = 1.0,
        tolerance_grad: float = 1e-8,
        tolerance_change: float = 1e-10,
        history_size: int = 100,
    ) -> "RunResult":
        """单次优化"""
        params = initial_params.clone().detach().requires_grad_(True)
        nll_history = []
        opt_status = "lbfgs"
        opt_n_iter = None  # reparam: torch LBFGS 的 n_iter（供摘要诊断）

        start_time = time.time()
        if self.optimizer_kind == "projected":
            # ---- 有界 L-BFGS：边界由活跃集 + 可行线搜索处理 ----
            lo, hi = self.bounds(params)

            def f_grad(z):
                # honest=True: 不做 clamp、不动梯度 —— 真实 f 与 g。
                # ⚠ 必须克隆成 requires_grad 的叶子：projected_lbfgs 内部传进来的
                #   是普通张量（无 grad_fn），直接送进 autograd.grad 会报
                #   "element 0 of tensors does not require grad"。
                q = z.detach().clone().requires_grad_(True)
                nll, grad = self.compute_loss_and_grad(q, honest=self.optimizer_honest)
                return nll.item(), grad.detach()

            x, final_nll, opt_status = projected_lbfgs(
                f_grad,
                params.detach(),
                lo,
                hi,
                m=min(int(history_size), int(self.optimizer_m)),
                max_iter=max_iter,
                gtol=max(tolerance_grad, 1e-10),
                ftol=1e-12,
                record=nll_history,
                verbose=(self.optimizer_verbose),
                profile=self.optimizer_prof,
                twoloop=self.optimizer_twoloop,
                names=self.params_names,
            )
            params = x.detach().requires_grad_(False)
        elif self.optimizer_kind == "reparam":
            # ---- 重参数化 + torch LBFGS(strong_wolfe)：软墙，无投影/活跃集 ----
            nc = self.n_coupling_free
            n_res = self.n_res_free
            if self.has_free_res:
                lower, upper = self._lower, self._upper
            else:
                lower = upper = torch.empty(0, dtype=torch.float64, device=self.device)

            u = _reparam_pack(
                params.detach(), nc, n_res, lower, upper, self.amp_max
            ).requires_grad_(True)
            optimizer = torch.optim.LBFGS(
                [u],
                lr=lr,
                max_iter=max_iter,
                tolerance_grad=tolerance_grad,
                tolerance_change=tolerance_change,
                history_size=history_size,
                line_search_fn="strong_wolfe",
            )

            _prof = self.optimizer_prof  # FIT_OPT_PROF=1: 记录 eval 次数/耗时
            _t_eval = 0.0
            _n_eval = 0

            def closure():
                nonlocal _t_eval, _n_eval
                _t0 = time.perf_counter() if _prof else 0.0
                optimizer.zero_grad()
                p = _reparam_unpack(
                    u,
                    nc,
                    n_res,
                    lower,
                    upper,
                    self.amp_max,
                    dtype=params.dtype,
                    device=params.device,
                )
                nll = self._objective_value(p)
                loss = nll
                if self.amp_lambda > 0:
                    # S2: 幅度罚项只进优化 loss（参考波 idx0 不计），报告仍用真实 NLL
                    re_c = p[1:nc]
                    im_c = p[nc + 1 : 2 * nc]
                    loss = nll + self.amp_lambda * (re_c * re_c + im_c * im_c).sum()
                loss.backward()
                nll_history.append(nll.item())  # 记录真实 NLL
                if _prof:
                    _t_eval += time.perf_counter() - _t0
                    _n_eval += 1
                return loss

            optimizer.step(closure)
            final_nll = nll_history[-1] if nll_history else float("inf")
            params = (
                _reparam_unpack(
                    u.detach(),
                    nc,
                    n_res,
                    lower,
                    upper,
                    self.amp_max,
                    dtype=params.dtype,
                    device=params.device,
                )
                .detach()
                .requires_grad_(False)
            )
            try:
                n_iter = (
                    optimizer.state_dict().get("state", {}).get(0, {}).get("n_iter", 0)
                )
            except Exception:
                n_iter = 0
            opt_n_iter = n_iter
            # ⚠ torch LBFGS 的容差停机 ≠ 物理空间 KKT 收敛：本模型实测约半数
            # 起点会在坏盆地"容差停机"（NLL 可比正常解差 100~700）。多起点流程
            # 请以 best-of-N 为准，勿据 status 判定单次结果成功。
            opt_status = (
                "reparam-max-iter" if n_iter >= max_iter else "reparam-tol-stop"
            )
            if _prof:
                print(
                    f"    [reparam-prof] evals={_n_eval} "
                    f"eval={_t_eval:.3f}s "
                    f"({_t_eval / max(_n_eval, 1) * 1e3:.3f} ms/eval) "
                    f"n_iter={n_iter} status={opt_status}"
                )
        else:
            # ---- legacy: torch LBFGS + clamp + 投影梯度清零（A/B 对照用） ----
            optimizer = torch.optim.LBFGS(
                [params],
                lr=lr,
                max_iter=max_iter,
                tolerance_grad=tolerance_grad,
                tolerance_change=tolerance_change,
                history_size=history_size,
                line_search_fn="strong_wolfe",
            )

            def closure():
                optimizer.zero_grad()
                nll, grad = self.compute_loss_and_grad(params)
                params.grad = grad
                nll_history.append(nll.item())
                return nll

            optimizer.step(closure)
            final_nll = nll_history[-1] if nll_history else float("inf")

        end_time = time.time()

        # 最终clamp一次确保共振态参数在界内 + 耦合在 ±v_max 内
        with torch.no_grad():
            params.data[0] = 1.0
            params.data[self.n_coupling_free] = 0.0
            params.data[1 : self.n_coupling_free].clamp_(-self.v_max, self.v_max)
            params.data[self.n_coupling_free + 1 : 2 * self.n_coupling_free].clamp_(
                -self.v_max, self.v_max
            )
            if self.has_free_res:
                start = 2 * self.n_coupling_free
                params.data[start:] = torch.clamp(
                    params.data[start:], self._lower, self._upper
                )

        final_params = params.clone().detach()

        # ---- 终态 NLL/梯度：以 final_params 为准 ----
        # nll_history[-1] 可能是 strong-Wolfe 最后一次被拒绝的试探点（实测 niter=1
        # 时会偏）；梯度还用于判“贴边参数是否真被边界钉住”（活跃集）。
        q_eval = final_params.clone().requires_grad_(True)
        nll_final_t, grad_final = self._objective_value_grad(q_eval)
        final_nll = float(nll_final_t.item())

        # Hessian
        hessian_start = time.time()
        hessian_full = self._objective_hessian(final_params)
        # print("hessian矩阵：", hessian_full)
        hessian_time = time.time() - hessian_start
        # 播种缓存: 同一最佳点后续要 Hessian（正定性/误差/分支比）直接复用
        self._hess_cache = (final_params.clone(), hessian_full)

        # 去除固定参数 (index 0 和 n_coupling_free) —— 仅用于兼容旧字段
        fixed_mask = torch.ones(self.n_params, dtype=torch.bool, device=self.device)
        fixed_mask[0] = False
        fixed_mask[self.n_coupling_free] = False
        hessian = hessian_full[fixed_mask][:, fixed_mask]

        # 正定性 + 参数误差（统一走 _errors_from_hessian：可行子空间(KKT)判据 +
        # 非正定回退 auto/有效秩截断/pinv/psd）
        err = self._errors_from_hessian(
            hessian_full, final_params, grad=grad_final, nll=final_nll
        )
        fields = self._err_fields(err)
        is_pos_def = bool(fields["is_positive_definite"])
        coupling_real_errors = err["coupling_real_errors"]
        coupling_imag_errors = err["coupling_imag_errors"]
        res_errors = err["res_errors"]

        result = {
            "run_id": run_id,
            "final_params": final_params,
            "final_nll": final_nll,
            "nll_history": nll_history,
            "time": end_time - start_time,
            "optimizer_status": opt_status,
            "hessian_time": hessian_time,
            "iterations": len(nll_history),
            # evals: 每次函数求值计数（projected 的 record / reparam 的 closure）
            "evals": len(nll_history),
            "n_iter": opt_n_iter,  # 优化器内部迭代数（reparam；其它为 None）
            "initial_params": initial_params.clone().detach(),
            "hessian_full": hessian_full,
            "hessian": hessian,
            **fields,
            "coupling_real_errors": coupling_real_errors,
            "coupling_imag_errors": coupling_imag_errors,
            "res_errors": res_errors,
            "_err_full": err,  # 完整 err（含 cov），供 best 点参数矩阵复用
        }

        if final_nll < self.best_nll:
            self.best_nll = final_nll
            self.best_params = final_params.clone()
            self.best_result = result

        return result

    # --------------------------------------------------------
    def _project_params(self, p):
        """把参数向量投影回可行域（固定参考 + 耦合 ±v_max + 共振态 bounds）"""
        with torch.no_grad():
            p.data[0] = 1.0
            p.data[self.n_coupling_free] = 0.0
            p.data[1 : self.n_coupling_free].clamp_(-self.v_max, self.v_max)
            p.data[self.n_coupling_free + 1 : 2 * self.n_coupling_free].clamp_(
                -self.v_max, self.v_max
            )
            if self.has_free_res:
                res_start = 2 * self.n_coupling_free
                p.data[res_start:].clamp_(self._lower, self._upper)

    # --------------------------------------------------------
    def polish_damped_newton(
        self,
        params_phys,
        max_steps=200,
        tol=1e-6,
        lam0=1e-2,
        tau=1e-8,
        step_cap=0.5,
        gtol=1e-6,
        verbose=True,
        coup_step_cap=0.1,
        floor_tol=1e-3,
        patience=5,
    ):
        """二阶 polish: active-set + 缩放阻尼 LM + gain-ratio + Armijo 线搜索。

        tau: 「正定」判定用的**相对噪声底** λ_min > tau·λ_max。
             它不是条件数阈值！浮点振幅(precision:float/hybrid)给出的 Hessian
             相对噪声 ~1e-7，所以取 1e-8 即"明确为正"。
             ⚠ 曾误设 1e-3：那会把 λ_min/λ_max=+1.6e-6 这种**已经正定**的点
             判成"不正定"（条件数差 ≠ 不定），还会让 polish 误以为没到极小、
             沿最平方向空转（trace 里一串 ΔNLL=-0.0000 就是它）。

        相对旧版的四点改动（旧版在强不定 H 上会"巨步→拒绝→微步"空转，40 步烧完
        只前进一点点）:
          1. **活跃集**: 贴边且下降方向朝外的坐标从 Newton 系统里剔除，
             不再被 _project_params 夹回而毁掉整个下降方向；
          2. **缩放阻尼** H + λ·diag(H)（Marquardt），替代 H + λI —— 等量 λ 对
             耦合块(~1e2)与质量/宽度块(~1e4)尺度差两个数量级，会把好方向一起压死；
          3. λ 用 **gain-ratio** 自适应 + **Armijo** 回溯，替代 accept/reject×10；
          4. 终止判据用**投影梯度** |P(x-g)-x|_∞ < gtol（真 KKT），而不是 eig_min；
             PD 只在**非活跃子空间**上判（盒约束的正确二阶条件）。

        S4（reparam 防幅度放飞）: 耦合步长/负曲率逃逸步按当前 |A| 夹
        （coup_step_cap），候选点硬帽 amp_cap，连续 patience 步 ΔNLL<floor_tol
        即停（噪声底漂移）。

        返回 (params, nll, is_pos_def)。
        """
        dev, nc = self.device, self.n_coupling_free
        # S4: reparam 下按「幅度」而非 v_max(=20000) 限制耦合步长/逃逸步，
        # 并对候选点做 amp_max 硬帽；非 reparam 保持原行为（amp_cap=v_max 等价）。
        amp_cap = self.amp_max if self.optimizer_kind == "reparam" else self.v_max
        use_amp_cap = self.optimizer_kind == "reparam" and nc > 1

        def _max_amp(p):
            if nc <= 1:
                return 0.0
            r = p[1:nc]
            i = p[nc + 1 : 2 * nc]
            return float(torch.sqrt(r * r + i * i).max().item())

        mask = torch.ones(self.n_params, dtype=torch.bool, device=dev)
        mask[0] = False
        mask[nc] = False

        x = params_phys.clone().detach()
        self._project_params(x)
        lo, hi = self.bounds(x)
        w = (hi - lo).clamp(min=1e-30)
        n_evals = [0]  # 归因用: polish 内部求值次数
        n_hess = [0]  # 归因用: 精确 Hessian 次数

        def fg(p):
            n_evals[0] += 1
            q = p.detach().clone().requires_grad_(True)
            n, g = self._objective_value_grad(q)
            return n.item(), g

        def pg_of(p, g):
            return p - torch.clamp(p - g, lo, hi)

        def active_of(p, g):
            at_lo = (p - lo) <= 1e-8 * w
            at_hi = (hi - p) <= 1e-8 * w
            return ((at_lo & (g > 0)) | (at_hi & (g < 0))) & mask

        f, g = fg(x)
        lam = lam0
        n_step = 0
        tiny_streak = 0

        for step in range(max_steps):
            n_step = step + 1
            act = active_of(x, g)
            free = mask & (~act)
            pg = pg_of(x, g)
            if not bool(free.any()):
                if verbose:
                    log.info(f"[polish] step{step}: 全部为活跃约束 → KKT")
                break
            pg_inf = pg[free].abs().max().item()

            H = self._objective_hessian(x)[free][:, free].double()
            n_hess[0] += 1
            gf = g[free].double()
            ev_all, Q_all = torch.linalg.eigh(H)
            lmax_all = ev_all[-1].abs().clamp(min=1e-30)
            at_min = bool((ev_all[0] > tau * lmax_all).item())

            if pg_inf <= gtol and at_min:
                if verbose:
                    log.info(
                        f"[polish] step{step}: 真局部极小 |pg|={pg_inf:.2e}, "
                        f"active={int(act.sum())}"
                    )
                break

            if pg_inf <= gtol and not at_min:
                # 定了但 Hessian 仍不定 = 驻定鞍点（g≈0 ⇒ LM/Newton 步为 0，
                # 必须显式沿负曲率方向逃逸，否则会原地判"收敛"）
                v = Q_all[:, 0]
                base = max(
                    (0.1 * w[free] / v.abs().clamp(min=1e-30)).min().item(), 1e-12
                )
                if use_amp_cap:
                    # 逃逸步也按幅度夹：v 在 free 子空间，映射回全向量取耦合分量
                    v_full = torch.zeros_like(x)
                    v_full[free] = v
                    v_coup = max(
                        v_full[1:nc].abs().max().item(),
                        v_full[nc + 1 : 2 * nc].abs().max().item(),
                    )
                    if v_coup > 0:
                        base = min(base, coup_step_cap * max(_max_amp(x), 1.0) / v_coup)
                cand_best = None
                for sgn in (1.0, -1.0):
                    cand = x.clone()
                    cand[free] = x[free] + sgn * base * v
                    self._project_params(cand)
                    if use_amp_cap and _max_amp(cand) > amp_cap:
                        continue
                    fn, gn = fg(cand)
                    if cand_best is None or fn < cand_best[0]:
                        cand_best = (fn, cand, gn)
                if cand_best is None:
                    # 两个方向的逃逸点都被 amp_cap 拒绝 → 无法逃逸，保留当前点
                    break
                if cand_best[0] < f - max(tol, 0.0):
                    f, x, g = cand_best[0], cand_best[1], cand_best[2]
                    if verbose:
                        log.info(
                            f"[polish] step{step}: 负曲率逃逸 "
                            f"(λmin/λmax={ev_all[0].item() / lmax_all.item():.2e}) "
                            f"→ NLL={f:.6f}"
                        )
                    continue
                break  # 逃不出去 → 放弃

            dg = torch.diag(H).abs()
            # Marquardt 缩放；对角退化(≈0)时用谱尺度兜底，否则 λ·dg 永远压不住
            # 负曲率方向（会一直在"非下降方向"分支里空转）
            dg = dg.clamp(min=max(1e-3 * lmax_all.item(), 1e-30))

            accepted = False
            for _ in range(25):  # λ 自适应
                # 用 diag 视图加阻尼，避免 torch.diag(lam*dg) 的 n×n 分配
                M = H.clone()
                M.diagonal().add_(lam * dg)
                try:
                    d = torch.linalg.solve(M, -gf)
                except Exception:
                    d = torch.linalg.lstsq(M, -gf).solution
                gd = torch.dot(gf, d)
                gd_v = float(gd.item())  # 一次同步，Armijo 内复用
                if (not bool(torch.isfinite(gd))) or gd_v >= 0:  # 非下降 → 加阻尼
                    lam *= 4.0
                    continue
                # 物理步长帽（相对 free_range 宽度），避免巨步
                t = min(
                    1.0, (step_cap * w[free] / d.abs().clamp(min=1e-30)).min().item()
                )
                if use_amp_cap:
                    # S4: 耦合步长按「当前幅度」夹，单步最多涨 coup_step_cap 比例
                    d_full = torch.zeros_like(x)
                    d_full[free] = d
                    d_coup = max(
                        d_full[1:nc].abs().max().item(),
                        d_full[nc + 1 : 2 * nc].abs().max().item(),
                    )
                    if d_coup > 0:
                        t = min(t, coup_step_cap * max(_max_amp(x), 1.0) / d_coup)
                for _ in range(30):  # Armijo 回溯
                    cand = x.clone()
                    cand[free] = x[free] + t * d
                    self._project_params(cand)
                    if use_amp_cap and _max_amp(cand) > amp_cap:
                        t *= 0.5
                        continue
                    fn, gn = fg(cand)
                    if fn <= f - 1e-4 * abs(t * gd_v):
                        pred = -(t * gd_v + 0.5 * t * t * torch.dot(d, H @ d).item())
                        rho = (f - fn) / pred if pred > 0 else 1.0
                        lam = max(
                            lam * (0.5 if rho > 0.75 else (2.0 if rho < 0.25 else 1.0)),
                            1e-10,
                        )
                        accepted = True
                        break
                    t *= 0.5
                if accepted:
                    break
                lam *= 4.0
                if lam > 1e12:
                    break
            if not accepted:
                if verbose:
                    log.info(
                        f"[polish] step{step}: stall (λ={lam:.1e}, |pg|={pg_inf:.2e}, "
                        f"active={int(act.sum())})"
                    )
                break

            df = f - fn
            x, f, g = cand, fn, gn
            if verbose:
                log.info(
                    f"[polish] step{step}: λ={lam:.2e} α={t:.2e} ΔNLL={-df:+.4f} "
                    f"|pg|={pg_inf:.2e} active={int(act.sum())} maxA={_max_amp(x):.3e}"
                )
            if df <= 1e-9 * max(1.0, abs(f)):
                break
            # S4: 连续处于数值噪声底 → 停机，避免沿简并方向做微小累积漂移
            if df < floor_tol:
                tiny_streak += 1
                if tiny_streak >= patience:
                    if verbose:
                        log.info(
                            f"[polish] stop: 噪声底 (连续 {tiny_streak} 步 ΔNLL<{floor_tol})"
                        )
                    break
            else:
                tiny_streak = 0

        # ---- 终态: 重算活跃集, 只在非活跃子空间判 PD ----
        act = active_of(x, g)
        free = mask & (~act)
        pg = pg_of(x, g)
        pg_inf = pg[free].abs().max().item() if bool(free.any()) else 0.0
        H_final = self._objective_hessian(x)
        n_hess[0] += 1
        # 归因统计（供 fit.py 汇总/日志读取；不改变行为）
        self._polish_stats = {
            "steps": n_step,
            "n_hess": n_hess[0],
            "n_evals": n_evals[0],
        }
        if bool(free.any()):
            eig_f = torch.linalg.eigvalsh(H_final[free][:, free].double())
            lmax = eig_f[-1].abs().clamp(min=1e-30)
            pd = bool((eig_f[0] > tau * lmax).item())
            ratio = eig_f[0].item() / lmax.item()
        else:
            # 自由子空间为空: 全部方向都是活跃约束 —— 空矩阵是"正定"的（虚真），
            # 但该点上的参数误差无定义（这些参数只由边界决定）
            eig_f = torch.zeros(1, dtype=torch.float64, device=dev)
            lmax = eig_f[-1].abs().clamp(min=1e-30)  # 供下方 verbose 日志使用
            pd, ratio = True, float("nan")
        # 播种缓存: 抛光终点的 Hessian 供误差/分支比复用
        self._hess_cache = (x.clone(), H_final)
        if verbose:
            log.info(
                f"[polish] done: NLL={f:.6f}, PD(free)={pd}, "
                f"λmin={eig_f[0].item():.3e} λmax={lmax.item():.3e} "
                f"λmin/λmax={ratio:.2e}, "
                f"active={int(act.sum())}/{int(mask.sum())}, |pg|={pg_inf:.2e}, "
                f"steps={n_step}"
            )
            if not bool(free.any()):
                log.info(
                    "[polish] 注意: 所有自由方向都是活跃约束 → "
                    "参数误差无定义，只能报单侧限制"
                )
        return x, f, pd

    # --------------------------------------------------------
    def _get_hessian_cached(self, params):
        """统一 Hessian（带缓存）: 参数与上次完全相同时直接复用，否则计算。
        fit.py 在多处（正定性/参数误差/分支比误差）会在同一最佳点上要 Hessian,
        只算一次即可。"""
        if (
            self._hess_cache is not None
            and self._hess_cache[0].shape == params.shape
            and torch.equal(self._hess_cache[0], params)
        ):
            return self._hess_cache[1]
        h = self._objective_hessian(params)
        self._hess_cache = (params.clone(), h)
        return h

    # --------------------------------------------------------
    def _hessian_diagnosis(
        self,
        params,
        hessian_full=None,
        grad=None,
        nll=None,
        tau=1e-8,
        bound_margin=1e-8,
        kkt_tol=1e-2,
    ):
        """在**有界拟合的正确子空间**上判 Hessian 正定。

        旧实现直接对 ``hessian[fixed_mask]`` 取 ``eigvalsh`` 并判 ``all(>0)``：
        * 固定参考耦合（Re_0/Im_0）的两行/列是恒零，必须去掉；
        * 贴边且梯度朝外的参数（free_range 钉住）对应的"朝外方向"不可行，
          它的负曲率是**边界效应**，不是拟合点不稳定。

        这里复用 ``ctpwa.diagnostics.analyze_hessian``：返回的 ``reduced_pd``
        才是 KKT 二阶条件；``free_pd`` 保留旧口径供对照。
        """
        if hessian_full is None:
            hessian_full = self._get_hessian_cached(params)
        if grad is None or nll is None:
            q = params.detach().clone().requires_grad_(True)
            nll_t, grad_t = self._objective_value_grad(q)
            grad = grad_t
            nll = float(nll_t.item())
        lo, hi = self.bounds(params)
        fixed = torch.zeros(self.n_params, dtype=torch.bool, device=self.device)
        fixed[0] = True
        fixed[self.n_coupling_free] = True
        report = analyze_hessian(
            hessian_full,
            params,
            grad,
            lo,
            hi,
            fixed_mask=fixed,
            tau=tau,
            bound_margin=bound_margin,
            kkt_tol=kkt_tol,
        )
        return report, grad, nll

    @staticmethod
    def _err_fields(err: "ErrDict") -> dict:
        """把 err dict 的可行子空间/误差字段摊平成 result 与摘要字段。"""
        return {
            "is_positive_definite": bool(err["is_pd"]),
            "is_positive_definite_full": bool(err["is_pd_full"]),
            "min_eigenvalue": err["min_eig"],
            "max_eigenvalue": err["max_eig"],
            "condition_number": err["cond_num"],
            "full_min_eigenvalue": err["full_min_eig"],
            "full_max_eigenvalue": err["full_max_eig"],
            "n_negative_reduced": err["n_negative_reduced"],
            "n_negative_full": err["n_negative_full"],
            "n_active": err["n_active"],
            "active_params": err["active_params"],
            "kkt_grad_max": err["kkt_grad_max"],
            "kkt_ok": err["kkt_ok"],
            "err_mode_used": err["mode_used"],
            "n_flat_dirs": err["n_flat"],
        }

    # --------------------------------------------------------
    def _errors_from_hessian(
        self,
        hessian_full: torch.Tensor,
        params_phys: torch.Tensor,
        mode: Optional[str] = None,
        tau: Optional[float] = None,
        grad: Optional[torch.Tensor] = None,
        nll: Optional[float] = None,
    ) -> "ErrDict":
        """从统一 Hessian 求参数误差（可行子空间判据 + 非正定回退）。

        使用 `ctpwa.diagnostics.analyze_hessian` 得到三个子空间：
          * 固定参考 (Re_0/Im_0) → 剔除；
          * **活跃**参数（贴边且梯度朝外）→ 不计入正定判别、误差标 NaN；
          * **可行子空间** reduced_idx → 在这里判正定与求误差。
        因此 is_pd = `reduced_pd`（KKT 二阶条件，贴边参数的"朝外负曲率"不再假报警），
        is_pd_full = `free_pd`（旧口径，全自由块）供对照。
        误差只在可行子空间求逆，再按 grouped 布局
        `[Re_1..Re_{nc-1}, Im_1..Im_{nc-1}, θ_0..]` 映射
        （`map_errors_to_params`，修复旧代码把 grouped 当交错的错位）。
        按 mode 构造协方差：
          auto(默认): reduced_pd → 直接求逆；否则 → 有效秩截断传播误差
                     （σ²_m = Σ_{i∈keep} E[m,i]²/λ_i；--no-errors-truncate 可退回 pinv）
          strict    : 只有 reduced_pd 才给；否则不给误差(None)
          pinv      : 强制伪逆（丢掉 λ<τλmax 的方向）
          psd       : 强制把 λ 截到 τλmax 后求逆（更保守）
        被固定/活跃的参数返回 NaN。非 PD 走截断时，被冻结的线性组合记录在
        self._last_error_truncation（供 --reduce-params 报告与摘要使用）。

        返回 dict（含 mode_used/n_flat/is_pd/is_pd_full/min_eig/max_eig/cond_num/
        活跃列表与 KKT 诊断字段，以及 cov/cov_labels/cov_mode）。

        注：日志标签 `[param-err]` 中的 error 指**参数不确定度 (error bar)**，
        不是程序报错；它报告误差在哪个 mode / 多大简并子空间下算出。
        """
        self._last_error_truncation = None
        nc = self.n_coupling_free
        if mode is None:
            mode = self.err_mode
        if tau is None:
            tau = self.err_tau
        out: ErrDict = {
            "coupling_real_errors": None,
            "coupling_imag_errors": None,
            "res_errors": None,
            "mode_used": mode,
            "n_flat": 0,
            "is_pd": False,
            "is_pd_full": False,
            "min_eig": float("nan"),
            "max_eig": float("nan"),
            "cond_num": float("nan"),
            "full_min_eig": float("nan"),
            "full_max_eig": float("nan"),
            "n_negative_reduced": 0,
            "n_negative_full": 0,
            "n_active": 0,
            "active_params": [],
            "kkt_grad_max": float("nan"),
            "kkt_ok": False,
            "diag_note": "",
            "cov": None,
            "cov_labels": None,
            "cov_mode": None,
        }

        def _label(full_idx):
            if full_idx < nc:
                return f"Re({self.params_names[full_idx]})"
            if full_idx < 2 * nc:
                return f"Im({self.params_names[full_idx - nc]})"
            return self.params_names[full_idx - nc]

        # ---- 可行子空间诊断（固定参考 + 贴边活跃剔除；KKT 二阶条件）----
        try:
            report, _, _ = self._hessian_diagnosis(
                params_phys, hessian_full, grad=grad, nll=nll
            )
        except Exception as e:
            log.exception(f"Hessian 子空间诊断失败: {e}")
            out["mode_used"] = "diag-fail"
            return out

        fixed_mask = report.fixed_mask
        red_idx = report.reduced_idx  # 可行子空间（非固定 + 非活跃）
        act_idx = report.active_idx
        free_idx = torch.nonzero(~fixed_mask, as_tuple=False).flatten()
        # 全部非固定参数块（协方差 CSV 口径：含贴边 active）
        H_free = (
            hessian_full[~fixed_mask][:, ~fixed_mask].double()
            if int(free_idx.numel())
            else torch.zeros((0, 0), dtype=torch.float64, device=self.device)
        )
        rm, rx = report.reduced_min_eigenvalue, report.reduced_max_eigenvalue
        out.update(
            {
                "is_pd": bool(report.reduced_pd),
                "is_pd_full": bool(report.free_pd),
                "min_eig": rm,
                "max_eig": rx,
                "cond_num": (rx / rm) if (rm == rm and rm > 0) else float("inf"),
                "full_min_eig": report.free_min_eigenvalue,
                "full_max_eig": report.free_max_eigenvalue,
                "n_negative_reduced": (
                    int((report.ev_reduced < 0).sum().item())
                    if report.ev_reduced.numel()
                    else 0
                ),
                "n_negative_full": (
                    int((report.ev_free < 0).sum().item())
                    if report.ev_free.numel()
                    else 0
                ),
                "n_active": int(report.n_active),
                "active_params": [_label(int(i)) for i in act_idx.tolist()],
                "kkt_grad_max": float(report.kkt_max),
                "kkt_ok": bool(report.kkt_ok),
                "diag_note": report.note,
            }
        )
        is_pd = bool(report.reduced_pd)

        if act_idx.numel():
            _shown = ", ".join(out["active_params"][:8])
            if report.n_active > 8:
                _shown += f" …(+{report.n_active - 8})"
            print(
                f"[param-err] {report.n_active} 个参数贴边（活跃）：不计入正定判别、"
                f"误差标 NaN: {_shown}"
            )
            print(
                "[param-err]   这表示数据想把它们推到范围外 → 放宽该 free_range，"
                "或按单侧限制报告（边距与 |∂NLL/∂θ| 见 --bound-margin）"
            )

        if int(red_idx.numel()) == 0:
            log.warning(
                "可行子空间为空（所有自由方向都被固定/边界钉住），无法给出参数误差"
            )
            out["mode_used"] = "no-free"
            return out

        H_k = hessian_full[red_idx][:, red_idx].double()
        H_k = 0.5 * (H_k + H_k.t())
        try:
            eig, vec = torch.linalg.eigh(H_k)
        except Exception as e:
            log.exception(f"Hessian 特征分解失败: {e}")
            return out
        lmax = eig[-1].abs().clamp(min=1e-30)
        lmin = float(eig[0].item())
        n_flat = int((eig < tau * lmax).sum().item())
        out["n_flat"] = n_flat
        tail = f"λmin={lmin:.3e}, λmin/λmax={lmin / lmax.item():.2e}"

        eff_rank = int((eig > tau * lmax).sum().item())
        if mode == "auto":
            if is_pd:
                eff = "inv"
            elif self.errors_truncate:
                # 不定 → 有效秩截断：只保留 λ_i > tau·λmax 的方向，再把误差传播到
                # **所有**可行参数（被冻结的线性组合才是"未测定方向"）
                eff = "trunc"
            else:
                eff = "pinv"
        elif mode == "strict":
            if not is_pd:
                log.warning(f"可行子空间 Hessian 仍不定: {tail} → strict: 不给误差")
                out["mode_used"] = "strict(no-pd)"
                return out
            eff = "inv"
        else:
            eff = mode  # pinv / psd 强制

        if eff == "trunc" and eff_rank == 0:
            log.warning(f"有效秩为 0 (全部方向不定): {tail} → 无法给出误差")
            out["mode_used"] = "trunc(rank-0)"
            return out

        try:
            if eff == "inv":
                cov = torch.linalg.inv(H_k)
            elif eff == "psd":
                eig2 = torch.clamp(eig, min=tau * lmax)
                cov = (vec * (1.0 / eig2)) @ vec.t()
            else:  # pinv / trunc
                inv_eig = torch.where(
                    eig > tau * lmax, 1.0 / eig, torch.zeros_like(eig)
                )
                cov = (vec * inv_eig) @ vec.t()
            sd_keep = torch.sqrt(torch.diag(cov).clamp(min=0.0))
        except Exception as e:
            log.exception(f"参数误差协方差求逆失败: {e}")
            return out

        if eff == "trunc":
            lam_min_ret = float(eig[eig > tau * lmax][0].item())
            self._last_error_truncation = {
                "k": eff_rank,
                "n": int(eig.numel()),
                "lam_min_ret": lam_min_ret,
                "lam_min": lmin,
                "lam_max": float(eig[-1].item()),
                "tau": float(tau),
            }
            print(
                f"[param-err] ⚠ 可行子空间 Hessian 不定 ({tail}) "
                "→ 改用有效秩截断传播误差:"
            )
            print(
                f"[param-err]   保留 {eff_rank}/{int(eig.numel())} 维, "
                f"保留子空间 λmin={lam_min_ret:.3e}, "
                f"cond={eig[-1].item() / lam_min_ret:.3e}"
            )
            print(
                f"[param-err]   被冻结的 {int(eig.numel()) - eff_rank} 个线性组合"
                "(=未测定方向) 没有有限误差; 其余每个参数都有误差(由保留子空间传播)"
            )
            print("[param-err]   想看冻结组合的物理内容: 加 --reduce-params")

        out["mode_used"] = eff
        if self._last_error_truncation is None:
            print(
                f"[param-err] mode={eff} (请求 {mode}), {tail}, "
                f"flat(λ<τ·λmax)={n_flat}/{len(eig)}, "
                f"active={report.n_active}, keep={int(red_idx.numel())}"
            )

        # ---- 参数协方差矩阵（tf-pwa 口径）: 在**全部非固定参数**块上，
        # 含贴边 active（不额外剔除），供 save_param_matrices 输出 CSV。
        # 注意: 既有对角误差走可行子空间；active=0 时两者一致。
        if int(free_idx.numel()):
            try:
                eig_r, vec_r = torch.linalg.eigh(0.5 * (H_free + H_free.t()))
                lmax_r = eig_r[-1].abs().clamp(min=1e-30)
                if eff == "inv" and bool(eig_r[0] > tau * lmax_r):
                    cov_r = (vec_r * (1.0 / eig_r)) @ vec_r.t()
                    cov_mode = "inv"
                elif eff == "psd":
                    _eig2 = torch.clamp(eig_r, min=tau * lmax_r)
                    cov_r = (vec_r * (1.0 / _eig2)) @ vec_r.t()
                    cov_mode = "psd"
                else:  # pinv / trunc
                    _inv = torch.where(
                        eig_r > tau * lmax_r, 1.0 / eig_r, torch.zeros_like(eig_r)
                    )
                    cov_r = (vec_r * _inv) @ vec_r.t()
                    cov_mode = "trunc" if eff == "trunc" else "pinv"
                out["cov"] = cov_r
                out["cov_labels"] = [_label(int(j)) for j in free_idx.tolist()]
                out["cov_mode"] = cov_mode
            except Exception as e:
                log.exception(f"参数协方差矩阵构造失败: {e}")

        # ---- 映射回 grouped [Re_1.., Im_1.., θ..]（固定/活跃 → NaN；Re_0/Im_0 = 0）----
        cre, cim, res_e = map_errors_to_params(sd_keep, red_idx, nc, self.n_res_free)
        out["coupling_real_errors"] = cre
        out["coupling_imag_errors"] = cim
        out["res_errors"] = res_e
        return out

    # --------------------------------------------------------
    # 参数削减 (--reduce-params): 有效秩降维 + 降维重拟合 + 全参数误差
    # --------------------------------------------------------
    def _coord_name(self, full_idx):
        """统一参数下标 -> 可读名字 (Re(c)/Im(c)/θ 通用: 名字段都是 full_idx-nc)。"""
        j = full_idx - self.n_coupling_free
        if j < 0:
            return f"Re({self.params_names[full_idx]})"
        if j < len(self.params_names):
            tag = (
                "Re"
                if full_idx < self.n_coupling_free
                else ("Im" if full_idx < 2 * self.n_coupling_free else "θ")
            )
            return f"{tag}({self.params_names[j]})"
        return f"idx{full_idx}"

    def compute_reduction(self, params_phys, tau=None, exclude_active=True):
        """用精确 Hessian 的**有效秩**构造降维基 p = p0 + E·y。

        动机: 乘积(chain×step)参数化下数据往往只约束住 Hessian 的一部分方向,
        其余方向 (λ_i ≲ tau·λmax) 近平坦甚至微负 → 直接求逆给出天文数字误差,
        `_errors_from_hessian` 干脆拒绝给误差。把它们**冻结**在拟合值上、只保留
        stiff 子空间, 则:
          * 参数数从 n_free 降到 k (实测可到 40%~50%);
          * 保留子空间按构造正定、条件数从 ~1e7 降到 ~1e3;
          * **每个参数仍有有限误差**(由保留子空间传播), 只有被冻结的线性组合没有。

        返回 dict(k, E, p0, lam, idx, keep, cond, frozen, n_free, tau, lam_max)。
        """
        tau = self.rank_tau if tau is None else float(tau)
        hessian_full = self._get_hessian_cached(params_phys)
        nc = self.n_coupling_free
        if exclude_active:
            # 与 _errors_from_hessian / polish 同一条**可行子空间**规则
            # （ctpwa.diagnostics：剔除固定参考与"贴边且梯度朝外"的活跃参数）
            report, _, _ = self._hessian_diagnosis(params_phys, hessian_full)
            fixed = report.reduced_mask.clone()
        else:
            fixed = torch.ones(self.n_params, dtype=torch.bool, device=self.device)
            fixed[0] = False
            if self.n_params > nc:
                fixed[nc] = False
        idx = torch.nonzero(fixed, as_tuple=False).flatten()
        Hr = hessian_full[fixed][:, fixed].double()
        ev, evec = torch.linalg.eigh(Hr)  # 升序
        lmax = abs(float(ev[-1].item())) or 1e-30
        if self.rank_scale == "median":
            _pos = ev[ev > 0]
            scale = float(_pos.median().item()) if int(_pos.numel()) else lmax
        elif self.rank_scale == "p90":
            scale = (
                abs(float(torch.quantile(ev.clamp(min=0).double(), 0.9).item())) or lmax
            )
        else:
            scale = lmax
        _med = abs(float(ev.median().item())) or 1e-30
        if self.rank_scale == "max" and lmax / _med > 1e4:
            print(
                f"[reduce] ⚠ 谱病态: λmax={lmax:.3e}, λ 中位数={float(ev.median().item()):.3e} "
                f"(比 {lmax / max(abs(float(ev.median().item())), 1e-30):.1e}) → 可能有跑飞/撞边界的"
                f"自由度; 建议先看 [bounds] 或用 --rank-scale median"
            )
        keep = ev > tau * scale
        k = int(keep.sum().item())
        E = torch.zeros((self.n_params, k), dtype=torch.float64, device=self.device)
        if k > 0:
            # 保留 k 个特征向量 (evec[:, keep] 的行 = 全部自由坐标),
            # 嵌回统一参数空间(idx 给出这些自由坐标在 [Re|Im|θ] 里的位置)
            E[idx] = evec[:, keep]
        frozen = []
        for j in torch.nonzero(~keep, as_tuple=False).flatten().tolist():
            v = evec[:, j]
            top = torch.argsort(-v.abs())[:3].tolist()
            frozen.append(
                {
                    "lam": float(ev[j].item()),
                    "lam_ratio": float(ev[j].item() / lmax),
                    "top": [
                        (self._coord_name(int(idx[t].item())), float(v[t].item()))
                        for t in top
                    ],
                }
            )
        red = {
            "k": k,
            "E": E,
            "p0": params_phys.detach().clone(),
            "lam": ev,
            "idx": idx,
            "keep": keep,
            "n_free": int(idx.numel()),
            "lam_max": lmax,
            "tau": tau,
            "frozen": frozen,
            "scale": scale,
            "rank_scale": self.rank_scale,
            "cond": (float(lmax / ev[keep][0].item()) if k else float("inf")),
            "lam_min_ret": (float(ev[keep][0].item()) if k else float("nan")),
        }
        self._last_reduction = red
        return red

    def reduced_param_errors(self, red):
        """降维基下的**全参数**误差传播: σ²_m = Σ_{i∈keep} E[m,i]² / λ_i。

        返回 (coupling_real_errors, coupling_imag_errors, res_errors, sd_all)。
        冻结方向不进入 σ, 但每个参数坐标通常都有 stiff 分量 → 都有有限误差。
        """
        E, lam, keep, k = red["E"], red["lam"], red["keep"], red["k"]
        if k == 0:
            return None, None, None, None
        sd2 = (E[:, :k] ** 2) @ (1.0 / lam[keep])
        sd_all = torch.zeros(self.n_params, dtype=torch.float64, device=self.device)
        sd_all[red["idx"]] = sd2[red["idx"]].clamp(min=0.0).sqrt()
        nc = self.n_coupling_free
        cre = torch.full((nc,), float("nan"), dtype=torch.float32, device=self.device)
        cim = torch.full((nc,), float("nan"), dtype=torch.float32, device=self.device)
        if nc > 0:
            cre[0] = 0.0
            cim[0] = 0.0
        if nc > 1:
            cre[1:] = sd_all[1:nc].float()
            cim[1:] = sd_all[nc + 1 : 2 * nc].float()
        res_e = sd_all[2 * nc :].float() if self.has_free_res else None
        return cre, cim, res_e, sd_all

    def optimize_reduced(
        self, red, max_iter=None, lr=0.5, amp_lambda=None, verbose=True
    ):
        """在降维坐标 y (k 维) 里重新拟合: p = p0 + E·y。

        y 空间 Hessian = diag(保留 λ) → 按构造正定、良态, LBFGS 收敛很快。
        """
        max_iter = self.rank_iters if max_iter is None else int(max_iter)
        lam_pen = self.amp_lambda if amp_lambda is None else float(amp_lambda)
        E, p0, k = red["E"], red["p0"], red["k"]
        nc = self.n_coupling_free
        if k == 0:
            return {
                "final_params": p0.clone(),
                "final_nll": float(self._objective_value(p0).item()),
                "iterations": 0,
                "k": 0,
                "nll_history": [],
            }
        y = torch.zeros(k, dtype=torch.float64, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS(
            [y],
            lr=lr,
            max_iter=max_iter,
            tolerance_grad=1e-7,
            tolerance_change=1e-11,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        hist = []

        def closure():
            opt.zero_grad()
            p = p0 + E @ y
            nll = self._objective_value(p)
            loss = nll
            if lam_pen and lam_pen > 0 and nc > 1:
                re_c = p[1:nc]
                im_c = p[nc + 1 : 2 * nc]
                loss = nll + lam_pen * (re_c * re_c + im_c * im_c).sum()
            loss.backward()
            hist.append(float(nll.item()))
            return loss

        opt.step(closure)
        with torch.no_grad():
            p_new = (p0 + E @ y).detach()
            nll_new = float(self._objective_value(p_new).item())
        if verbose:
            print(
                f"[reduce] 降维重拟合: k={k} 实维 (≈{k / 2:.1f} 复参数), "
                f"{len(hist)} 步, NLL={nll_new:.6f}"
            )
        return {
            "final_params": p_new,
            "final_nll": nll_new,
            "k": k,
            "iterations": len(hist),
            "nll_history": hist,
        }

    def print_reduction_report(self, red, result=None):
        """打印参数削减报告: k / 条件数 / 冻结组合的物理内容 / 全参数误差。"""
        nc = self.n_coupling_free
        print("=" * 78)
        print("参数削减报告 (有效秩降维, --reduce-params)")
        print("=" * 78)
        print(f"  统一参数: {self.n_params} 实维 (复耦合 {nc} + θ {self.n_res_free})")
        _thr = red["tau"] * red.get("scale", red["lam_max"])
        print(
            f"  自由(非活跃)坐标: {red['n_free']} 实维; "
            f"有效秩门槛 tau={red['tau']:g}·{red.get('rank_scale', 'max')} "
            f"(= {_thr:.4g})"
        )
        print(
            f"  => 保留 {red['k']} 实维 (≈{red['k'] / 2:.1f} 复参数, "
            f"原自由维度的 {100.0 * red['k'] / max(red['n_free'], 1):.0f}%)  "
            f"[尺度={red.get('rank_scale', 'max')}: {red.get('scale', red['lam_max']):.4g}]"
        )
        print(
            f"  保留子空间: λmin={red['lam_min_ret']:.4g}, λmax={red['lam_max']:.4g}, "
            f"cond={red['cond']:.3g}"
        )
        if result is not None:
            print(
                f"  降维重拟合: NLL={result['final_nll']:.6f}, {result['iterations']} 步 "
                f"(k={result['k']})"
            )
        print(f"  被冻结的 {len(red['frozen'])} 个线性组合 (= 本数据未测定的方向):")
        for i, fr in enumerate(red["frozen"][:8]):
            comps = ", ".join(f"{c:+.3f}·{nm}" for nm, c in fr["top"])
            print(
                f"    [{i}] λ={fr['lam']:+.4g} (λ/λmax={fr['lam_ratio']:.1e}): {comps}"
            )
        if len(red["frozen"]) > 8:
            print(f"    ... 其余 {len(red['frozen']) - 8} 个从略")
        cre, cim, res_e, sd_all = self.reduced_param_errors(red)
        if sd_all is None:
            print("  (有效秩为 0, 无法传播误差)")
            print("=" * 78)
            return
        print(
            "  每个参数仍有有限误差(由保留子空间传播 σ²_m=Σ E[m,i]²/λ_i); "
            "只有上面那些组合没有:"
        )
        order = sorted(
            range(red["n_free"]), key=lambda i: -float(sd_all[red["idx"][i]])
        )
        for i in order[:10]:
            fi = int(red["idx"][i].item())
            print(f"    σ({self._coord_name(fi)}) = {float(sd_all[fi]):.4g}")
        if self.has_free_res:
            s = 2 * nc
            for j in range(self.n_res_free):
                print(
                    f"    σ(θ {self.params_names[nc + j]}) = {float(sd_all[s + j]):.4g}"
                )
        if self._last_error_truncation is not None:
            t = self._last_error_truncation
            print(
                f"  [注] 参数误差也走了有效秩截断: 保留 {t['k']}/{t['n']} 维, "
                f"λmin={t['lam_min']:.3e} → λmin_ret={t['lam_min_ret']:.3e}"
            )
        print("=" * 78)

    def report_bound_margins(self, params_phys, margin=None):
        """边界诊断: 列出贴住 free_range 的 θ (含 |∂NLL/∂θ|)。

        这是"假非正定"的头号来源: θ 顶到边界后 reparam 的 sigmoid 梯度→0,
        优化器容差停机, 但物理空间梯度很大 → Hessian 在非驻点/边界上被评估。
        """
        margin = self.bound_margin if margin is None else float(margin)
        p = params_phys.detach()
        q = p.clone().requires_grad_(True)
        _, g = self._objective_value_grad(q)
        flag = []
        if self.has_free_res:
            s = 2 * self.n_coupling_free
            lo, hi = self._lower, self._upper
            for j in range(self.n_res_free):
                v = float(p[s + j].item())
                l = float(lo[j].item())
                u = float(hi[j].item())
                mg = min(v - l, u - v) / max(u - l, 1e-30)
                if mg < margin:
                    flag.append(
                        (
                            self.params_names[self.n_coupling_free + j],
                            v,
                            l,
                            u,
                            mg,
                            abs(float(g[s + j].item())),
                        )
                    )
        if self.n_coupling_free > 1:
            cmax = float(p[1 : self.n_coupling_free].abs().max().item())
            if cmax > 0.99 * self.v_max:
                flag.append(
                    (
                        "coupling |c| (对照 v_max)",
                        cmax,
                        -self.v_max,
                        self.v_max,
                        0.0,
                        0.0,
                    )
                )
        if not flag:
            print(f"[bounds] 没有 θ 贴住 free_range (阈值 {100 * margin:.0f}% 宽度)")
            return []
        print(
            f"[bounds] ⚠ {len(flag)} 个参数贴住边界 (边距 < {100 * margin:.0f}% 宽度):"
        )
        for nm, v, l, u, mg, gj in flag:
            print(
                f"[bounds]   {nm}: {v:.6g} ∈ [{l:.6g}, {u:.6g}] 边距={100 * mg:5.1f}% "
                f"|∂NLL/∂θ|={gj:.4g}"
            )
        print(
            "[bounds]   → 这些自由度上的 Hessian 是在边界/非驻点评估的 → '假非正定'; "
            "报告误差时应剔除/放宽范围, 或加高斯先验"
        )
        return flag

    # --------------------------------------------------------
    def _propagation_curvature(self, params, mode=None, tau=None):
        """构造用于 FF/效率误差传播的曲率（PSD 化/回退），传给 C++。

        C++ getFitFractions/getEfficiency 只取耦合块 [0:n2]，且**只排除固定参考**
        idx 0 与 n；本函数用**与 C++ 完全相同的 free 索引**做 eigh，再按 err_mode
        重构曲率，使 inv(H_free) 等于目标协方差：
          inv（真 PD）/ pinv（丢 λ<τλmax，协方差≈0；与 `_errors_from_hessian`
          的有效秩截断数值等价）/ psd（λ 截到 τλmax，更保守）；
          strict 非 PD → 返回 None（调用方退回原 Hessian，C++ 误差自然为 0）。
        返回 (H_out 或 None, info)：H_out 为全尺寸 float64 CUDA 张量。

        与 `_errors_from_hessian` 的区别：这里**不额外剔除活跃集**，严格镜像 C++
        的 mask（耦合受 v_max/amp_max 限幅、默认 reparam 软墙下几乎不贴边）。
        """
        nc = self.n_coupling_free
        n2 = 2 * nc
        if mode is None:
            mode = self.err_mode
        if tau is None:
            tau = self.err_tau
        H = self._get_hessian_cached(params).double().clone()
        if nc <= 1:
            # 只有固定参考、无自由耦合方向 → 无需传播（C++ 误差为 0）
            return None, {
                "mode": "no-free",
                "is_pd": True,
                "n_flat": 0,
                "min_eig": float("nan"),
                "max_eig": float("nan"),
            }
        free = [j for j in range(n2) if j not in (0, nc)]
        idx = torch.tensor(free, dtype=torch.long, device=H.device)
        H_c = H[:n2, :n2]
        H_free = H_c.index_select(0, idx).index_select(1, idx)
        try:
            eig, vec = torch.linalg.eigh(H_free)
        except Exception as e:
            log.exception(f"传播曲率特征分解失败: {e}")
            return None, {
                "mode": "eigh-fail",
                "is_pd": False,
                "n_flat": 0,
                "min_eig": float("nan"),
                "max_eig": float("nan"),
            }
        lmax = eig[-1].abs().clamp(min=1e-30)
        lmin = float(eig[0].item())
        lmax_v = float(lmax.item())
        is_pd = lmin > tau * lmax_v
        n_flat = int((eig < tau * lmax).sum().item())
        if mode == "auto":
            eff = "inv" if is_pd else "pinv"
        elif mode == "strict":
            if not is_pd:
                log.warning(
                    f"[ff] strict: Hessian 非正定（λmin={lmin:.3e}, "
                    f"λmin/λmax={lmin / lmax_v:.2e}）→ 不传播误差（误差置 0）"
                )
                return None, {
                    "mode": "strict(no-pd)",
                    "is_pd": False,
                    "n_flat": n_flat,
                    "min_eig": lmin,
                    "max_eig": float(eig[-1].item()),
                }
            eff = "inv"
        else:
            eff = mode  # pinv / psd 强制
        if eff == "inv":
            H_free_new = H_free
        elif eff == "psd":
            floor = torch.maximum(
                tau * lmax, torch.tensor(1e-6, device=H.device, dtype=H.dtype)
            )
            eig2 = torch.clamp(eig, min=floor)
            H_free_new = (vec * eig2) @ vec.t()
        else:  # pinv
            eig2 = torch.where(eig > tau * lmax, eig, lmax)
            H_free_new = (vec * eig2) @ vec.t()
        H_c = H[:n2, :n2].clone()
        H_c[idx.unsqueeze(1), idx.unsqueeze(0)] = H_free_new
        H[:n2, :n2] = H_c
        log.info(
            f"[ff] 传播曲率: mode={eff}(请求 {mode}), is_pd={is_pd}, "
            f"λmin={lmin:.3e}, λmax={lmax_v:.3e}, flat(λ<τλmax)={n_flat}/{len(eig)}"
        )
        return H, {
            "mode": eff,
            "is_pd": is_pd,
            "n_flat": n_flat,
            "min_eig": lmin,
            "max_eig": lmax_v,
        }

    # --------------------------------------------------------
    def compute_param_errors(self, params_phys, tau=None):
        """在给定参数点用精确 Hessian 求参数误差（含非正定回退）。

        具体回退策略见 `_errors_from_hessian`（auto/pinv/psd/strict）。
        返回 (coupling_real_errors, coupling_imag_errors, res_errors, err_dict)；
        第 4 项为完整 err dict（含 cov，供参数矩阵输出复用，避免重复求 Hessian/特征分解）。
        """
        hessian_full = self._get_hessian_cached(params_phys)
        err = self._errors_from_hessian(hessian_full, params_phys, tau=tau)
        return (
            err["coupling_real_errors"],
            err["coupling_imag_errors"],
            err["res_errors"],
            err,
        )

    # --------------------------------------------------------
    def extract_coupling_complex(self, params: torch.Tensor) -> torch.Tensor:
        """提取复数耦合向量，dtype 必须匹配 .so 编译精度。

        `getFitFractions` / `getEfficiency` 的 C++ 入口用
        `TORCH_CHECK(vector.dtype() == TORCH_COMPLEX)`；double 编译的 .so（默认 wheel）
        要求 complex128，旧代码固定 `.float()` 得到 complex64 → 即使 config 没有
        phsp_truth 也会先在 dtype 检查处报 "vector dtype must match .so complex precision"。

        判定顺序：`ctpwa.build_info()['complex_bytes']`（16→complex128 / 8→complex64）
        → `DeviceManager().compiledPrecision()` 探针（CPU 后端/旧包无 build_info 时）
        → 按 params 实数精度兜底。
        """
        cdt = None
        try:
            complex_bytes = int(ctpwa.build_info().get("complex_bytes", 0))
            if complex_bytes == 16:
                cdt = torch.complex128
            elif complex_bytes == 8:
                cdt = torch.complex64
        except Exception:
            cdt = None
        if cdt is None:
            cdt = _so_complex_dtype()
        if cdt is None:
            cdt = torch.complex128 if params.dtype == torch.float64 else torch.complex64
        real = params[: self.n_coupling_free]
        imag = params[self.n_coupling_free : 2 * self.n_coupling_free]
        if cdt == torch.complex128:
            return torch.complex(real.double(), imag.double())
        return torch.complex(real.float(), imag.float())

    def extract_theta_phys(self, params: torch.Tensor) -> Optional[torch.Tensor]:
        """从统一参数中提取共振态物理参数"""
        if not self.has_free_res:
            return None
        return params[2 * self.n_coupling_free :]

    # --------------------------------------------------------
    def compute_efficiency(self, params=None):
        """分波效率: ε_i = (Σ_{phsp}w|A_i|²/Σw) / (Σ_{phsp_truth}w|A_i|²/Σw)。
        phsp(如 cut 后 MC)=带效率样本, phsp_truth=无效率 MC truth,
        即分波加权的探测/选择效率 ∫|A_i|²ε(x)dΦ / ∫|A_i|²dΦ (tf-pwa get_efficiency 语义)。
        权重来自 phsp_weights / phsp_truth_weights（缺省 w≡1）。
        效率依赖拟合结果(振幅形状含共振参数), 用拟合后 params 计算。
        误差 = 参数误差(拟合同源 Hessian) ⊕ MC 统计误差(tf-pwa add_int_error 同款)。
        配置缺 phsp 或 phsp_truth 时返回空张量 [0,2] → 这里自然跳过。"""
        if params is None:
            if self.best_params is None:
                log.warning("没有优化结果!")
                return None, None
            params = self.best_params

        coupling = self.extract_coupling_complex(params)
        hessian_full = self._get_hessian_cached(params)
        curv, info = self._propagation_curvature(params)
        if curv is None:
            log.warning(f"[ff] 分波效率误差不传播（{info.get('mode')}）；仅输出中心值")
            curv = hessian_full
        eff_result = self.analysis.getEfficiency(coupling, curv)
        if eff_result is None or eff_result.numel() == 0:
            log.warning(
                "跳过分波效率: 配置缺 phsp (带效率 MC) 或 phsp_truth, "
                "需要时再加入并重跑"
            )
            return None, None
        return eff_result[:, 0], eff_result[:, 1]

    # --------------------------------------------------------
    def save_parameters(
        self,
        params,
        coupling_real_err,
        coupling_imag_err,
        res_errors,
        run_id,
        filename_base,
    ):
        """保存所有参数到文件"""
        try:
            coupling = self.extract_coupling_complex(params)
            params_np = coupling.cpu().numpy()  # [n_coupling_free]
            real_err_np = (
                coupling_real_err.cpu().numpy()
                if coupling_real_err is not None
                else np.zeros(self.n_coupling_free)
            )
            imag_err_np = (
                coupling_imag_err.cpu().numpy()
                if coupling_imag_err is not None
                else np.zeros(self.n_coupling_free)
            )

            if self.has_free_res:
                theta = self.extract_theta_phys(params)
                theta_np = theta.cpu().numpy()
                lower_np = self._lower.cpu().numpy()
                upper_np = self._upper.cpu().numpy()
                res_err_np = (
                    res_errors.cpu().numpy() if res_errors is not None else None
                )

            txt_filename = f"{filename_base}.txt"
            if run_id == 0:
                with open(txt_filename, "w") as f:
                    f.write("# PWA Unified Parameters - All Runs\n")
                    f.write(f"# n_coupling_free: {self.n_coupling_free}\n")
                    f.write(f"# n_res_free: {self.n_res_free}\n")
                    f.write(f"# File generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("#" * 120 + "\n")
                    f.write("# Index  ParameterName                      ")
                    f.write("RealPart        RealError        ")
                    f.write("ImagPart        ImagError        ")
                    f.write("Magnitude       Phase(rad)      Phase(deg)\n")
                    f.write("#" * 120 + "\n")

            with open(txt_filename, "a") as f:
                f.write(f"# RUN: run_{run_id}\n")
                f.write("#" * 120 + "\n")
                for fi in range(self.n_coupling_free):
                    name = self.params_names[fi]
                    value = params_np[fi]
                    magnitude = np.abs(value)
                    phase_rad = np.angle(value)
                    phase_deg = np.degrees(phase_rad)
                    if fi == 0:
                        # 固定参考振幅 (Re=1, Im=0)：无统计误差，统一标 (fixed)
                        f.write(
                            f"{fi:4d}  {name:50s}  "
                            f"{value.real:12.8f}  {'(fixed)':>13}  "
                            f"{value.imag:12.8f}  {'(fixed)':>13}  "
                            f"{magnitude:12.8f}  {phase_rad:12.8f}  {phase_deg:12.8f}\n"
                        )
                        continue
                    re_err = real_err_np[fi]
                    im_err = imag_err_np[fi]
                    f.write(
                        f"{fi:4d}  {name:50s}  "
                        f"{value.real:12.8f} ± {re_err:12.8f}  "
                        f"{value.imag:12.8f} ± {im_err:12.8f}  "
                        f"{magnitude:12.8f}  {phase_rad:12.8f}  {phase_deg:12.8f}\n"
                    )

                if self.has_free_res:
                    for i in range(self.n_res_free):
                        idx = self.n_coupling_free + i
                        name = self.params_names[idx]
                        err_str = (
                            f"± {res_err_np[i]:12.8f}"
                            if res_err_np is not None
                            else "             "
                        )
                        f.write(
                            f"{idx:4d}  {name:50s}  "
                            f"{theta_np[i]:12.8f}  {err_str}  "
                            f"bounds=[{lower_np[i]:.6g}, {upper_np[i]:.6g}]\n"
                        )
                f.write("#" * 120 + "\n")

            if run_id == 0:
                print(f"参数文件已创建: {txt_filename}")
            return True
        except Exception as e:
            log.exception(f"保存参数失败: {e}")
            return False

    # --------------------------------------------------------
    def save_param_matrices(self, err, output_dir="results"):
        """把参数协方差/关联系数矩阵写成完整 N×N CSV（tf-pwa 口径）。

        数据来自 `_errors_from_hessian` 的 `cov`（全部非固定参数 red 子空间，含 active）。
        - `param_covariance.csv`：协方差 C_ij（物理参数基，Re/Im c、θ）。
        - `param_correlation.csv`：ρ_ij = C_ij/(σ_i σ_j)；σ=0/NaN 处置 NaN
          （pinv 丢掉的平坦方向即如此）。
        首行/首列带参数标签；log 只打印一行提醒（不打印矩阵内容）。
        非正定回退下的协方差是秩亏下的**可行估计、非严格统计误差**。
        """
        cov = err.get("cov")
        labels = err.get("cov_labels")
        if cov is None or labels is None:
            log.warning(
                "参数协方差矩阵不可用（err_mode=strict 非正定或求逆失败）→ 不输出矩阵"
            )
            return False
        try:
            cov_np = cov.detach().cpu().numpy().astype(float, copy=False)
            n = cov_np.shape[0]
            sd = np.sqrt(np.clip(np.diag(cov_np), 0.0, None))
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_sd = np.where(sd > 0, 1.0 / sd, np.nan)
                corr_np = cov_np * inv_sd[:, None] * inv_sd[None, :]
            header = (
                f"# 参数协方差/相关矩阵（完整 {n}x{n}）\n"
                f"# err_mode={err.get('mode_used')} (请求 {self.err_mode}), "
                f"τ={self.err_tau:.1e}\n"
                f"# λmin={err.get('min_eig'):.3e}, λmax={err.get('max_eig'):.3e}, "
                f"flat(λ<τλmax)={err.get('n_flat')}\n"
                f"# 子空间=全部非固定参数（排除固定参考 idx 0/{self.n_coupling_free}；"
                f"含贴边 active）\n"
                f"# 秩亏/非正定回退下的可行估计，非严格统计误差\n"
            )
            cov_file = os.path.join(output_dir, "param_covariance.csv")
            corr_file = os.path.join(output_dir, "param_correlation.csv")
            with open(cov_file, "w", newline="") as f:
                f.write(header)
                f.write("# covariance\n")
                w = csv.writer(f)
                w.writerow(["param"] + list(labels))
                for i, lab in enumerate(labels):
                    w.writerow([lab] + [f"{cov_np[i, j]:.6e}" for j in range(n)])
            with open(corr_file, "w", newline="") as f:
                f.write(header)
                f.write("# correlation\n")
                w = csv.writer(f)
                w.writerow(["param"] + list(labels))
                for i, lab in enumerate(labels):
                    w.writerow(
                        [lab]
                        + [
                            f"{corr_np[i, j]:.6e}"
                            if np.isfinite(corr_np[i, j])
                            else "nan"
                            for j in range(n)
                        ]
                    )
            log.info(
                f"[param-err] 参数协方差/相关矩阵已保存: {cov_file}, {corr_file}"
                f"（{n}x{n}，完整矩阵；秩亏下的可行估计、非严格统计误差）"
            )
            return True
        except Exception as e:
            log.exception(f"保存参数矩阵失败: {e}")
            return False

    # --------------------------------------------------------
    def save_nll_history(self, nll_history, run_id, filename_base):
        try:
            txt_filename = f"{filename_base}.txt"
            if run_id == 0:
                with open(txt_filename, "w") as f:
                    f.write("# NLL History - All Runs\n")
                    f.write(f"# Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("#" * 60 + "\n")
                    f.write("# Iteration  NLL\n")
                    f.write("#" * 60 + "\n")

            with open(txt_filename, "a") as f:
                f.write(f"# RUN: run_{run_id}\n")
                f.write("#" * 60 + "\n")
                for j, nll_val in enumerate(nll_history):
                    f.write(f"{j:8d}  {nll_val:15.8f}\n")
                f.write("#" * 60 + "\n")
            return True
        except Exception as e:
            log.exception(f"保存NLL历史失败: {e}")
            return False

    # --------------------------------------------------------
    def save_weight_file(self, params, filename, waves=None, event_data=None):
        """保存权重文件。先reCalcAmp再writeResult。
        waves: 可选分波下标子集（如 [6,7]）, 只画 |Σ_{i∈S}A_i·v_i|² 的分布,
        空=全部。优先级: 参数 > FIT_WAVES 环境变量 > 默认(全部)。
        event_data: True 时 TTree 额外含末态四动量(任意分布按需现算)。
        优先级: 参数 > FIT_EVENT_DATA 环境变量 > 默认(False)。
        逐事件干涉 (interf_<i>_<j>) 请用 write_interf_result(pairs) 按需导出。"""
        try:
            if waves is None:
                w = os.environ.get("FIT_WAVES", "").strip()
                waves = [int(x) for x in w.split(",")] if w else []
            if self.has_free_res:
                theta = self.extract_theta_phys(params)
                self.analysis.reCalcAmp(theta)
            if event_data is None:
                event_data = os.environ.get("FIT_EVENT_DATA", "0") == "1"
            flag = 1 if event_data else 0
            # 顺带写参数误差矩阵（interference_rec_err / interference_gen_err）：
            # 优先用缓存/已算过的统一 Hessian；拿不到就让 writeResult 自己算。
            hess = None
            try:
                hess = self._get_hessian_cached(params)
            except Exception as e:
                log.warning(f"Hessian 不可用，跳过矩阵误差: {e}")
            self.analysis.writeResult(params, filename, flag, waves, hess)
            if waves:
                print(
                    f"权重文件已保存: {filename} (waves 子集: {waves}, "
                    f"直方图为 |Σ_{waves}A_i·v_i|²)"
                )
            else:
                print(f"权重文件已保存: {filename}")
            return True
        except Exception as e:
            log.exception(f"保存权重文件失败 {filename}: {e}")
            return False

    # --------------------------------------------------------
    def run_multiple_optimizations(
        self,
        num_runs=10,
        warm_start=None,
        output_dir="results",
        checkpoint_interval=1,
        resume_from=None,
        seed=None,
        **kwargs,
    ):
        """多次优化运行。

        Args:
            checkpoint_interval: 每 N 轮保存一次 checkpoint（默认 1 = 每轮都存）。
            resume_from: dict，含 'start_run' 和 'all_nlls' 等续跑状态；
                         None 则从头开始。
            seed: 随机初值 base seed；run i 用 seed+i（None → 42，兼容旧行为）。
        """
        results = []
        os.makedirs(output_dir, exist_ok=True)

        params_filename = os.path.join(output_dir, "parameters.txt")
        nll_filename = os.path.join(output_dir, "nll_history.txt")
        checkpoint = os.path.join(output_dir, "best_params.pt")
        resume_file = os.path.join(output_dir, "checkpoint.pt")

        # 续跑: 恢复已有结果
        start_run = 0
        if resume_from is not None:
            start_run = resume_from.get("start_run", 0)
            self.best_nll = resume_from.get("best_nll", float("inf"))
            bp = resume_from.get("best_params")
            if bp is not None:
                self.best_params = bp.to(self.device)
            print(f"续跑: 从 run {start_run} 继续，已有 best_nll={self.best_nll:.6f}")

        for i in range(start_run, num_runs):
            print(f"\n{'=' * 80}")
            print(f"开始第 {i}/{num_runs - 1} 次优化")
            print(f"{'=' * 80}")

            run_seed = (seed if seed is not None else 42) + i
            initial_params = self.generate_initial_params(seed=run_seed)
            # warm start: run 0 从收敛解出发（耦合 + 共振态参数都带上，并夹回本
            # 轮 config 的范围内）。实测: 随机初值 + 放开共振态参数时优化器会沿
            # 平坦方向放飞（NLL 正值/贴边界）；从已收敛解出发则稳定、且这就是
            # "误差拟合"该有的初值（--runs 1 --warm-start 即一次局部重拟合）。
            if i == 0 and warm_start is not None:
                w = warm_start.to(self.device).to(initial_params.dtype)
                n_copy = min(w.numel(), initial_params.numel())
                initial_params[:n_copy] = w[:n_copy]
                lo, hi = self.bounds(initial_params)
                n_out = 0
                if self.has_free_res:
                    s = 2 * self.n_coupling_free
                    before = initial_params[s:n_copy].clone()
                    initial_params[s:n_copy] = torch.clamp(
                        initial_params[s:n_copy], lo[s:n_copy], hi[s:n_copy]
                    )
                    n_out = int((before != initial_params[s:n_copy]).sum().item())
                print(
                    f"warm start: 耦合+共振态参数全部来自收敛解"
                    f"{f'（{n_out} 个 θ 被夹回本轮 free_range）' if n_out else ''}"
                )

            try:
                result = self.optimize_single_run(initial_params, run_id=i, **kwargs)
                results.append(result)
                self.all_results.append(result)

                print(f"第 {i} 次优化完成!")
                print(f"  NLL = {result['final_nll']:.6f}")
                print(
                    f"  正定(可行子空间) = {result['is_positive_definite']} "
                    f"(全自由块={result['is_positive_definite_full']}, "
                    f"active={result['n_active']}, "
                    f"λmin_full={result['full_min_eigenvalue']:.2e}, "
                    f"|pg|={result['kkt_grad_max']:.1e})"
                )
                print(f"  优化器状态 = {result.get('optimizer_status', '?')}")
                if str(result.get("optimizer_status", "")).endswith(
                    "tol-stop"
                ) and not getattr(self, "_warned_tol_stop", False):
                    self._warned_tol_stop = True
                    print(
                        "    ⚠ reparam 由 torch LBFGS 容差停机（≠ 物理空间 KKT 收敛）:"
                        " 实测约半数起点会停在坏盆地。多起点请以 best-of-N 为准；"
                        "需要保守复核时用 --optimizer projected。"
                    )
                print(
                    f"  耗时 = {result['time']:.2f}s, Hessian = {result['hessian_time']:.2f}s"
                )
                print(f"  迭代次数 = {result['iterations']}")

                self.save_parameters(
                    result["final_params"],
                    result["coupling_real_errors"],
                    result["coupling_imag_errors"],
                    result["res_errors"],
                    i,
                    params_filename.replace(".txt", ""),
                )

                self.save_nll_history(
                    result["nll_history"], i, nll_filename.replace(".txt", "")
                )

                # checkpoint: 按间隔保存 best_params + 续跑状态
                if result["final_nll"] <= self.best_nll:
                    torch.save(result["final_params"].cpu(), checkpoint)
                if (i + 1) % checkpoint_interval == 0 or i == num_runs - 1:
                    torch.save(
                        {
                            "start_run": i + 1,
                            "best_nll": self.best_nll,
                            "best_params": self.best_params.cpu()
                            if self.best_params is not None
                            else None,
                            "all_nlls": [r["final_nll"] for r in self.all_results],
                            "seed": seed,
                        },
                        resume_file,
                    )
                    log.debug(f"checkpoint 已保存: {resume_file}")

            except Exception as e:
                log.exception(f"第 {i} 次优化失败: {e}")
                continue

        # ---- 系综统计: 前向 NLL 有混沌，单次跑会假阳性 → 看分布 ----
        if results:
            nlls = np.array([r["final_nll"] for r in results], dtype=float)
            q1, med, q3 = np.percentile(nlls, [25, 50, 75])
            print(
                f"[ensemble] n={len(nlls)}  best={nlls.min():.6f}  "
                f"median={med:.6f}  IQR=[{q1:.6f}, {q3:.6f}]  "
                f"std={nlls.std():.3f}  worst={nlls.max():.6f}"
            )
            print(
                "[ensemble] 提示: 比较不同优化器/配置时请用相同 seed 系综 + 中位数/IQR；"
                "单次 NLL 差异需大于系综 std 才可信"
                "（前向 NLL 存在数值混沌；方法学说明见 README §6）。"
            )

        return results

    # --------------------------------------------------------
    def print_optimized_parameters(
        self,
        params=None,
        coupling_real_err=None,
        coupling_imag_err=None,
        res_errors=None,
        run_id=None,
    ):
        if params is None:
            if self.best_params is None:
                log.warning("没有优化结果!")
                return
            params = self.best_params
            run_info = "最佳"
        else:
            run_info = f"第 {run_id} 次运行"

        coupling = self.extract_coupling_complex(params)
        params_np = coupling.cpu().numpy()  # [n_coupling_free]
        real_err_np = (
            coupling_real_err.cpu().numpy()
            if coupling_real_err is not None
            else np.zeros(self.n_coupling_free)
        )
        imag_err_np = (
            coupling_imag_err.cpu().numpy()
            if coupling_imag_err is not None
            else np.zeros(self.n_coupling_free)
        )

        print(f"\n{'=' * 80}")
        print(f"{run_info}优化结果:")
        print(f"{'=' * 80}")
        print(f"固定参数: {self.params_names[0]} = 1.000000 + 0.000000i")

        def _e(v, w=10):
            """数值误差格式化；被边界钉住的参数(val=NaN)显示 pinned。"""
            return (
                f"{v:{w}.6f}"
                if (v is not None and np.isfinite(v))
                else f"{'pinned':>{w}}"
            )

        for fi in range(1, self.n_coupling_free):
            name = self.params_names[fi]
            value = params_np[fi]
            re_err = real_err_np[fi]
            im_err = imag_err_np[fi]
            magnitude = np.abs(value)
            phase = np.angle(value)
            x, y = value.real, value.imag
            dx, dy = re_err, im_err
            mag_err = (
                np.sqrt((x**2 * dx**2 + y**2 * dy**2) / (x**2 + y**2))
                if magnitude > 0
                else 0.0
            )
            phase_err = (
                np.sqrt((y**2 * dx**2 + x**2 * dy**2) / (x**2 + y**2) ** 2)
                if magnitude > 0
                else 0.0
            )
            print(
                f"{fi:3d}: {name:50s} = "
                f"({value.real:10.6f} ± {_e(re_err)}) + "
                f"({value.imag:10.6f} ± {_e(im_err)})i  "
                f"(|A|={magnitude:.6f} ± {_e(mag_err)}, "
                f"φ={np.degrees(phase):.2f}° ± {_e(np.degrees(phase_err))}°)"
            )

        # 共振态参数
        if self.has_free_res:
            theta = self.extract_theta_phys(params)
            print()
            theta_np = theta.cpu().numpy()
            lower_np = self._lower.cpu().numpy()
            upper_np = self._upper.cpu().numpy()
            res_err_np = res_errors.cpu().numpy() if res_errors is not None else None
            for j in range(self.n_res_free):
                idx = self.n_coupling_free + j
                name = self.params_names[idx]
                if res_err_np is None:
                    err_str = ""
                elif np.isfinite(res_err_np[j]):
                    err_str = f" ± {res_err_np[j]:.6f}"
                else:
                    err_str = " ± pinned(no error)"
                print(
                    f"{idx:3d}: {name:50s} = {theta_np[j]:12.8f}{err_str}"
                    f"  (bounds=[{lower_np[j]:.6g}, {upper_np[j]:.6g}])"
                )

    # --------------------------------------------------------
    def save_all_results_summary(
        self,
        fit_values=None,
        fit_errors=None,
        fit_attempted=False,
        eff_values=None,
        eff_errors=None,
        output_dir="results",
        ff_requested=True,
        eff_requested=False,
        ff_note="",
    ):
        if not self.all_results:
            log.warning("没有结果!")
            return

        prefer_pd = bool(getattr(self, "prefer_pd", False))
        sorted_results = sorted(
            self.all_results, key=lambda x: _result_sort_key(x, prefer_pd)
        )
        os.makedirs(output_dir, exist_ok=True)
        summary_file = os.path.join(output_dir, "optimization_summary.txt")
        with open(summary_file, "w") as f:
            f.write("PWA优化结果\n")
            f.write("=" * 100 + "\n")
            f.write(f"总运行次数: {len(self.all_results)}\n")
            f.write(f"耦合参数数量: {self.n_coupling_free}\n")
            f.write(f"自由共振态参数: {self.n_res_free}\n")
            f.write(f"总参数维度: {self.n_params}\n")
            f.write(
                f"参数化模式: fit_mode={self.fit_mode} (0=FREEPARAMS chain×step, 1=VSPACE 逐振幅)\n"
            )
            f.write(
                f"误差: err_mode={self.err_mode}, τ={self.err_tau:.1e}, "
                f"非正定有效秩截断={'on' if self.errors_truncate else 'off'}, "
                f"正定判据=可行子空间(KKT)\n"
            )
            if self.best_result and self.best_result.get("reduced_k") is not None:
                f.write(
                    f"参数削减: 采用有效秩降维解 k={self.best_result['reduced_k']} 实维 "
                    f"(详见 param_reduction.txt)\n"
                )
            f.write(f"最佳NLL: {self.best_nll:.6f}\n")
            f.write(f"参数文件: parameters.txt\n")
            if self.best_result and self.best_result.get("ff_only"):
                f.write("NLL历史: 不适用（--ff-only 未拟合）\n")
                f.write("模式: --ff-only（未重新拟合；参数来自 best_params.pt）\n")
            else:
                f.write(f"NLL历史: nll_history.txt\n")
            f.write("\n")

            f.write("=" * 100 + "\n")
            f.write(
                "运行结果 (正定优先，再按NLL排序):\n"
                if prefer_pd
                else "运行结果 (按NLL排序):\n"
            )
            f.write("=" * 100 + "\n")
            show_polish = any(
                r.get("polish_attempted", False) for r in self.all_results
            )
            f.write(
                f"{'排名':<4} {'运行ID':<6} {'NLL':<12} {'迭代':<8} "
                f"{'eval数':<8} {'n_iter':<7} "
                f"{'耗时':<10} {'Hessian耗时':<12} {'正定(可行)':<10} {'贴边':<6} "
                f"{'误差模式':<12} {'平坦维':<6} {'优化器状态':<20}"
                + (f" {'polish':<10} {'polishΔNLL':<14}" if show_polish else "")
                + "\n"
            )
            f.write("-" * (144 if show_polish else 130) + "\n")

            for rank, res in enumerate(sorted_results):
                line = (
                    f"{rank + 1:<4} {res['run_id']:<6} {res['final_nll']:<12.6f} "
                    f"{res['iterations']:<8} "
                    f"{res.get('evals', res['iterations']):<8} "
                    f"{str(res.get('n_iter', '-')):<7} "
                    f"{res['time']:<10.2f} "
                    f"{res['hessian_time']:<12.2f} "
                    f"{str(res['is_positive_definite']):<10} "
                    f"{str(res.get('n_active', '-')):<6} "
                    f"{str(res.get('err_mode_used', '-')):<12} "
                    f"{str(res.get('n_flat_dirs', '-')):<6} "
                    f"{res.get('optimizer_status', '-'):<20}"
                )
                if show_polish:
                    line += (
                        f" {res.get('polish_status', '-'):<10} "
                        f"{res.get('polish_trial_delta_nll', float('nan')):<14.3e}"
                    )
                f.write(line + "\n")

            if fit_values is not None:
                f.write("=" * 100 + "\n")
                f.write(
                    "最佳拟合分数 (fit fractions"
                    + (f", {ff_note}" if ff_note else "")
                    + "):\n"
                )
                f.write("=" * 100 + "\n")
                for i in range(len(fit_values)):
                    if fit_errors is not None:
                        f.write(f"{i:2d}: {fit_values[i]:.6e} ± {fit_errors[i]:.6e}\n")
                    else:
                        f.write(f"{i:2d}: {fit_values[i]:.6e} ± (无误差)\n")
            elif not ff_requested:
                f.write("最佳拟合分数: 未计算（--cal-ff False）\n")
            else:
                f.write("最佳拟合分数: 未计算（见日志；大 phsp_truth 可能导致失败）\n")

            if eff_values is not None:
                f.write("=" * 100 + "\n")
                f.write("分波效率 (ε_i, phsp带效率/phsp_truth无效率 加权比值):\n")
                f.write("=" * 100 + "\n")
                for i in range(len(eff_values)):
                    f.write(f"{i:2d}: {eff_values[i]:.6e} ± {eff_errors[i]:.6e}\n")
            elif not eff_requested:
                f.write(
                    "分波效率: 未计算（--cal-eff 默认 False，加 --cal-eff True 开启）\n"
                )
            else:
                f.write("分波效率: 未计算（见日志）\n")

            if self.best_params is not None and self.has_free_res:
                f.write("=" * 100 + "\n")
                f.write("最佳共振态参数:\n")
                f.write("=" * 100 + "\n")
                theta = self.extract_theta_phys(self.best_params)
                theta_np = theta.cpu().numpy()
                lower_np = self._lower.cpu().numpy()
                upper_np = self._upper.cpu().numpy()
                f.write(
                    f"{'Index':<6} {'Name':<30} {'Value':<16} {'Lower':<16} {'Upper':<16}\n"
                )
                for i in range(self.n_res_free):
                    name = self.params_names[self.n_coupling_free + i]
                    f.write(
                        f"{i:<6} {name:<30} {theta_np[i]:<16.8f} "
                        f"{lower_np[i]:<16.8f} {upper_np[i]:<16.8f}\n"
                    )

        print(f"优化结果摘要已保存到: {summary_file}")


# ============================================================
# CLI 参数解析
# ============================================================
def _env_float(name: str, default: Optional[float]) -> Optional[float]:
    """从环境变量读 float，不存在则返回 default。"""
    v = os.environ.get(name)
    return float(v) if v is not None else default


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    """从环境变量读 int，不存在则返回 default。"""
    v = os.environ.get(name)
    return int(v) if v is not None else default


def _env_bool(name: str, default: bool) -> bool:
    """从环境变量读 bool（"1"/"true"/"yes" → True），不存在则返回 default。"""
    v = os.environ.get(name)
    if v is None:
        return default
    return v.lower() in ("1", "true", "yes")


def _env_str(name: str, default: str = "") -> str:
    """从环境变量读字符串，不存在则返回 default。"""
    return os.environ.get(name, default)


def _str2bool(v: str) -> bool:
    """argparse 类型：把 "True"/"False"（大小写不敏感，也接受 1/0）转成 bool。"""
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y"):
        return True
    if s in ("0", "false", "f", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"期望 True/False，收到: {v!r}")


def _read_root_matrix(f, name):
    """读 ROOT 里的 `TMatrixD`（`fElements` 是行主序展平数组）。"""
    obj = f[name]
    nrow = int(obj.member("fNrows"))
    ncol = int(obj.member("fNcols"))
    flat = np.asarray(obj.member("fElements"), dtype=float)
    return flat.reshape(nrow, ncol)


def _read_ff_from_root(root_path):
    """从 `weight_best.root` 读**文献口径**（相干分母）的 fit fraction。

    `writeResult` 写出的 `interference_gen`（产生侧）/ `interference_rec`（重建侧）按本样本
    相干总额 W 归一：对角 = `F_i`、上三角 = `I_ij`、`ΣF + ΣI = 1`。这里只取对角与误差矩阵
    的对角（`interference_*_err`，v0.3.23+ 仅含耦合方向；Hessian 非正定时不写）。

    返回 dict（找不到时返回 None，由调用方决定回退旧口径）：
      labels : list[str] | None
      F      : list[float]
      sigma  : list[float] | None
      sum_F, sum_I : float
      sample : "gen" | "rec"
      W, N   : float | None
    """
    try:
        import uproot
    except ImportError:
        log.warning(
            "未安装 uproot → 无法从 weight_best.root 读干涉矩阵（pip install uproot）"
        )
        return None
    if not os.path.exists(root_path):
        return None
    try:
        with uproot.open(root_path) as f:
            keys = {k.split(";")[0] for k in f.keys()}
            sample = next(
                (x for x in ("gen", "rec") if f"interference_{x}" in keys), None
            )
            if sample is None:
                return None
            M = _read_root_matrix(f, f"interference_{sample}")
            E = (
                _read_root_matrix(f, f"interference_{sample}_err")
                if f"interference_{sample}_err" in keys
                else None
            )
            labels = None
            try:
                leg = [str(x) for x in f["legends"]["legend"].array(library="np")[0]]
                if len(leg) == M.shape[0]:
                    labels = leg
            except Exception:  # noqa: BLE001 - 没有 legends 就用 wave<i>
                labels = None
            meta = {}
            if "integrals" in keys:
                t = f["integrals"].arrays(library="np")
                meta = {
                    k: (int(v[0]) if k == "npartials" else float(v[0]))
                    for k, v in t.items()
                }
    except Exception as e:  # noqa: BLE001 - ROOT 读失败不应把主流程弄挂
        log.warning(f"读 {root_path} 的干涉矩阵失败: {e}")
        return None

    n = M.shape[0]
    F = [float(M[i, i]) for i in range(n)]
    sum_F = float(sum(F))
    sum_I = float(M[np.triu_indices(n, 1)].sum()) if n > 1 else 0.0
    return {
        "labels": labels,
        "F": F,
        "sigma": [float(E[i, i]) for i in range(n)] if E is not None else None,
        "sum_F": sum_F,
        "sum_I": sum_I,
        "sample": sample,
        "W": meta.get(f"W_{sample}"),
        "N": meta.get(f"N_{sample}"),
    }


def _apply_determinism(seed=42):
    """FIT_DETERMINISTIC=1: 尽量确定性（供对比实验）。

    ⚠ 仅降低不确定性，**不保证前向 NLL 逐位可复现**（原子加 1e-11 → 拟合混沌）；
    结论仍需同 seed 系综 + 中位数/IQR。
    用 warn_only=True，避免 CUDA 扩展里的非确定算子直接抛错。
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception as e:  # 老版本 torch / 扩展不支持时退化为告警
        log.warning(f"设置确定性算法失败（忽略，继续运行）: {e}")
    log.info(
        "FIT_DETERMINISTIC=1: 已启用确定性设置（warn_only）；"
        "注意前向 NLL 仍非逐位可复现，对比请用系综。"
    )


def build_parser():
    """构建 argparse 解析器。所有参数均支持同名 FIT_* 环境变量作为 fallback。"""
    p = argparse.ArgumentParser(
        description="ctpwa PWA 拟合驱动",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
环境变量 fallback:
  每个 CLI 参数都有对应的 FIT_* 环境变量，优先级: CLI > 环境变量 > 默认值。
  FIT_RUNS, FIT_NITER, FIT_LR, FIT_TOL_GRAD, FIT_TOL_CHANGE,
  FIT_HISTORY_SIZE, FIT_VMAX, FIT_PROJECT, FIT_WAVES, FIT_EVENT_DATA,
  FIT_WARM, FIT_POLISH, FIT_CHECKPOINT_INTERVAL,
  FIT_OPTIMIZER, FIT_AMP_MAX, FIT_AMP_LAMBDA, FIT_OPT_VERBOSE, FIT_POLISH_ALL

示例:
  # 快速扫描（早期调试）
  python fit.py --runs 3 --niter 100 --no-polish

  # 正式拟合
  python fit.py --runs 10 --niter 500

  # 多起点 + 每个 run 分别做 damped-Newton polish
  python fit.py --runs 20 --niter 500 --polish-all

  # warm start 继续优化
  python fit.py --runs 5 --niter 1000 --warm-start results/best_params.pt

  # 只画特定波
  python fit.py --runs 1 --niter 500 --waves 6,7

  # 断点续跑（从上次中断处继续）
  python fit.py --runs 20 --niter 500 --resume

  # 安静模式 + 指定配置
  python fit.py -q --config /path/to/config.yml --runs 10
""",
    )

    # --- 配置 ---
    p.add_argument(
        "--config",
        type=str,
        default="config.yml",
        help="config.yml 路径 (默认: 当前目录下的 config.yml)",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        default=False,
        help="强制用 CPU 后端拟合（比 GPU 慢 20–60 倍，仅适合小样本/调试）。"
        "不加时默认要求 GPU：检测不到可用 CUDA 就直接退出",
    )

    # --- 日志 ---
    g_log = p.add_mutually_exclusive_group()
    g_log.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="增加日志详细度 (-v info, -vv debug)",
    )
    g_log.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="安静模式，只输出最终结果",
    )

    # --- 核心运行参数 ---
    p.add_argument(
        "--runs", type=int, default=None, help="优化运行次数 (env: FIT_RUNS, 默认: 10)"
    )
    p.add_argument(
        "--niter",
        type=int,
        default=None,
        help="LBFGS 最大迭代次数 (env: FIT_NITER, 默认: 500)",
    )
    p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="LBFGS 初始步长 (env: FIT_LR, 默认: 0.3；reparam/lbfgs 用)",
    )
    p.add_argument(
        "--tol-grad",
        type=float,
        default=None,
        help="梯度收敛阈值 (env: FIT_TOL_GRAD, 默认: 1e-5)",
    )
    p.add_argument(
        "--tol-change",
        type=float,
        default=None,
        help="参数变化收敛阈值 (env: FIT_TOL_CHANGE, 默认: 1e-5)",
    )
    p.add_argument(
        "--history-size",
        type=int,
        default=None,
        help="LBFGS history 大小 (env: FIT_HISTORY_SIZE, 默认: 200)",
    )

    # --- 参数削减 / 误差截断 / 边界诊断 ---
    g_red = p.add_argument_group("参数削减 / 误差截断 / 边界诊断")
    g_red.add_argument(
        "--fit-mode",
        type=int,
        choices=(0, 1),
        default=None,
        help="0=FREEPARAMS chain×step (默认), 1=VSPACE 逐振幅 "
        "(Hessian 二阶项恒为 0 → 精确; env FIT_MODE)。"
        "⚠ 只能在构造期决定, 所以由模块导入期读取本参数",
    )
    g_red.add_argument(
        "--reduce-params",
        action="store_true",
        default=None,
        help="拟合后在 Hessian 有效秩子空间里重新拟合(参数更少)并报告冻结组合",
    )
    g_red.add_argument(
        "--rank-tau",
        type=float,
        default=None,
        help="有效秩门槛 λ_i > tau·λmax (env FIT_RANK_TAU, 默认 1e-3)",
    )
    g_red.add_argument(
        "--rank-iters",
        type=int,
        default=None,
        help="降维重拟合 LBFGS 迭代上限 (env FIT_RANK_ITERS, 默认 300)",
    )
    g_red.add_argument(
        "--rank-fixed-point",
        type=int,
        default=None,
        help="降维基重算次数(基依赖拟合点; env FIT_RANK_FIXED_POINT, 默认 1)",
    )
    g_red.add_argument(
        "--no-errors-truncate",
        dest="errors_truncate",
        action="store_false",
        default=None,
        help="Hessian 不定时不改用有效秩截断传播误差(默认开启截断)",
    )
    g_red.add_argument(
        "--rank-scale",
        type=str,
        default=None,
        choices=("max", "median", "p90"),
        help="有效秩的尺度基准 (env FIT_RANK_SCALE, 默认 max; 病态点/跑飞解用 median)",
    )
    g_red.add_argument(
        "--bound-margin",
        type=float,
        default=None,
        help="θ 贴边告警阈值(相对 free_range 宽度; env FIT_BOUND_MARGIN, 默认 0.02)",
    )

    # --- 约束 / 数值稳定 ---
    p.add_argument(
        "--vmax",
        type=float,
        default=None,
        help="耦合幅度上界 |v| <= vmax (env: FIT_VMAX, 默认: 10000)",
    )
    p.add_argument(
        "--amp-max",
        type=float,
        default=None,
        help="reparam 耦合幅度软墙上限 amp=amp_max·sigmoid(u) "
        "(env: FIT_AMP_MAX, 默认: 1000)",
    )
    p.add_argument(
        "--amp-lambda",
        type=float,
        default=None,
        help="reparam 幅度罚项 λ·Σ|A|²（只进优化 loss，不进报告 NLL；"
        "env: FIT_AMP_LAMBDA, 默认: 0(关闭)；设 >0 开启，量级见 README §11）",
    )
    p.add_argument(
        "--err-mode",
        type=str,
        default=None,
        choices=["auto", "strict", "pinv", "psd"],
        help="Hessian 非正定时的参数误差回退: auto=PD 直接求逆, 否则 pinv; "
        "strict=原行为(非PD不给); pinv=伪逆(丢 λ<τλmax 方向); "
        "psd=把 λ 截到 τλmax 后求逆(更保守)。默认: reparam→auto, 其它→strict"
        " (env: FIT_ERR_MODE)",
    )
    p.add_argument(
        "--err-tau",
        type=float,
        default=None,
        help="误差回退的相对阈值 τ（λ<τ·λmax 视为平坦/不可测）"
        " (env: FIT_ERR_TAU, 默认: 1e-6)",
    )
    p.add_argument(
        "--no-project",
        action="store_true",
        default=None,
        help="关闭投影梯度 (env: FIT_PROJECT=0)；只影响 legacy lbfgs 路径",
    )
    p.add_argument(
        "--optimizer",
        type=str,
        default=None,
        choices=["reparam", "projected", "lbfgs"],
        help="优化器: reparam=重参数化软墙（默认；耦合 sigmoid 幅度"
        "极坐标 + 共振态 sigmoid）+ torch LBFGS(strong_wolfe); "
        "projected=有界 L-BFGS（投影梯度停机+活跃集+可行线搜索，"
        "本模型常跑到 max-iter）; "
        "lbfgs=旧路径 torch LBFGS+clamp（A/B 对照用） (env: FIT_OPTIMIZER)",
    )
    p.add_argument(
        "--opt-verbose",
        action="store_true",
        default=None,
        help="每轮打印 projected L-BFGS 的 |pg|/active/ΔNLL (env: FIT_OPT_VERBOSE=1)",
    )
    p.add_argument(
        "--ff-only",
        action="store_true",
        default=None,
        help="只算拟合分数/效率：跳过拟合与 polish，直接用最佳参数"
        "（--warm-start 或 <output-dir>/best_params.pt）(env: FIT_FF_ONLY=1)",
    )
    p.add_argument(
        "--cal-ff",
        type=_str2bool,
        default=True,
        metavar="{True,False}",
        help="是否计算拟合分数 FF（默认 True）",
    )
    p.add_argument(
        "--cal-eff",
        type=_str2bool,
        default=False,
        metavar="{True,False}",
        help="是否计算分波效率（默认 False；大 phsp/phsp_truth 上可能 C++ 崩溃，"
        "建议配小样本 config + --ff-only 使用）",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        metavar="<int>",
        help="随机初值 base seed（run i 用 seed+i；默认取当前 Unix 时间戳 → 每次随机，"
        "日志会打印可复现命令）(env: FIT_SEED)",
    )

    # --- Warm start ---
    p.add_argument(
        "--warm-start",
        nargs="?",
        const="auto",
        default=None,
        help="Warm start 路径。无参数时自动用 results/best_params.pt (env: FIT_WARM=1)",
    )

    # --- Polish ---
    g_polish = p.add_mutually_exclusive_group()
    g_polish.add_argument(
        "--polish",
        dest="polish",
        action="store_true",
        default=None,
        help="启用 damped Newton 抛光 (env: FIT_POLISH=1, 默认开启)",
    )
    g_polish.add_argument(
        "--no-polish", dest="polish", action="store_false", help="关闭抛光"
    )
    p.add_argument(
        "--polish-all",
        action="store_true",
        default=None,
        help="对所有 run 分别执行 damped-Newton polish；最终 best 与汇总按 "
        "正定优先、NLL 次之排序；保存逐 run 精确参数和 polish_history.json "
        "(env: FIT_POLISH_ALL=1)",
    )

    # --- 权重文件选项 ---
    p.add_argument(
        "--waves",
        type=str,
        default=None,
        help="分波下标子集，逗号分隔 (env: FIT_WAVES, 如 '6,7')",
    )
    p.add_argument(
        "--event-data",
        action="store_true",
        default=None,
        help="TTree 额外含末态四动量 (env: FIT_EVENT_DATA=1)",
    )

    # --- Checkpoint / Resume ---
    p.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="每 N 轮保存一次 checkpoint (env: FIT_CHECKPOINT_INTERVAL, 默认: 1)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="从 output-dir/checkpoint.pt 续跑",
    )

    # --- 输出 ---
    p.add_argument(
        "--output-dir", type=str, default="results", help="输出目录 (默认: results)"
    )

    return p


# ============================================================
# 最终配置：FitConfig
# ============================================================
@dataclass
class FitConfig(Mapping):
    """`resolve_args` 的返回类型：既有字段访问，也保留 dict 接口。

    实现 Mapping 以兼容历史调用方式 `cfg["key"]` / `cfg.get("key")`（大量存在）；
    新增字段请同步更新本类，否则 `FitConfig(**cfg)` 会报缺失/多余键。
    """

    num_runs: int
    max_iter: int
    lr: float
    tolerance_grad: float
    tolerance_change: float
    history_size: int
    v_max: float
    project_grad: bool
    optimizer_kind: str
    amp_max: float
    amp_lambda: float
    err_mode: str
    err_tau: float
    # 参数削减 / 误差截断 / 边界诊断（PR: 上游 0e452a1 合并）
    reduce_params: bool
    rank_tau: float
    rank_iters: int
    rank_fixed_point: int
    errors_truncate: bool
    bound_margin: float
    rank_scale: str
    polish: bool
    polish_all: bool
    warm_start_path: Optional[str]
    waves: list
    event_data: bool
    checkpoint_interval: int
    resume: bool
    ff_only: bool
    cal_ff: bool
    cal_eff: bool
    seed: Optional[int]
    seed_auto: bool
    config: str
    verbose: int
    quiet: bool
    output_dir: str

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError as e:
            raise KeyError(key) from e

    def __iter__(self):
        return iter(self.__dataclass_fields__)

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return self.__dataclass_fields__.keys()


def _absolutize_io_paths(cfg, base: Optional[str] = None):
    """把 CLI 给的文件系统路径固化成**绝对路径**（锚在调用者原始 cwd）。

    ⚠ 这里**不能**直接用 `os.path.abspath`：`resolve_args()` 是在 import 期
    chdir 到 config 目录**之后**才被调用的，用当前 cwd 会把 `--output-dir results`
    锚到 config 目录下——那正是本函数要修掉的老行为。所以显式用 `_ORIG_CWD`
    （或调用方传的 `base`，便于单测）。

    处理 `config` / `output_dir` / `warm_start_path`（`--warm-start auto` 与
    `FIT_WARM` 派生的那条也已在上游 join 过 `output_dir`，这里等价地固化）。
    """
    base = _ORIG_CWD if base is None else base

    def _abs(p):
        if not p:
            return p
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    cfg["config"] = _abs(cfg["config"])
    cfg["output_dir"] = _abs(cfg["output_dir"])
    if cfg.get("warm_start_path"):
        cfg["warm_start_path"] = _abs(cfg["warm_start_path"])
    return cfg


def resolve_args(args):
    """将 argparse Namespace 与环境变量合并，返回最终配置 FitConfig。
    优先级: CLI 显式传入 > FIT_* 环境变量 > 硬编码默认值。"""
    cfg = {}

    cfg["num_runs"] = args.runs if args.runs is not None else _env_int("FIT_RUNS", 10)
    cfg["max_iter"] = (
        args.niter if args.niter is not None else _env_int("FIT_NITER", 500)
    )
    cfg["lr"] = args.lr if args.lr is not None else _env_float("FIT_LR", 0.3)
    cfg["tolerance_grad"] = (
        args.tol_grad if args.tol_grad is not None else _env_float("FIT_TOL_GRAD", 1e-5)
    )
    cfg["tolerance_change"] = (
        args.tol_change
        if args.tol_change is not None
        else _env_float("FIT_TOL_CHANGE", 1e-5)
    )
    cfg["history_size"] = (
        args.history_size
        if args.history_size is not None
        else _env_int("FIT_HISTORY_SIZE", 200)
    )

    cfg["v_max"] = (
        args.vmax if args.vmax is not None else _env_float("FIT_VMAX", 10000.0)
    )
    cfg["amp_max"] = (
        args.amp_max if args.amp_max is not None else _env_float("FIT_AMP_MAX", 1000.0)
    )
    cfg["amp_lambda"] = (
        args.amp_lambda
        if args.amp_lambda is not None
        else _env_float("FIT_AMP_LAMBDA", 0.0)
    )
    # optimizer: CLI --optimizer > FIT_OPTIMIZER > 默认 reparam（与上游一致）
    cfg["optimizer_kind"] = (
        args.optimizer
        if args.optimizer is not None
        else os.environ.get("FIT_OPTIMIZER", "reparam")
    ).lower()

    # project_grad: CLI --no-project → False; 否则看 FIT_PROJECT
    if args.no_project is True:
        cfg["project_grad"] = False
    else:
        cfg["project_grad"] = _env_bool("FIT_PROJECT", True)

    # err_mode（策略 C）: 显式 > FIT_ERR_MODE > (reparam→auto, 其它→strict)
    if args.err_mode is not None:
        cfg["err_mode"] = args.err_mode.lower()
    elif os.environ.get("FIT_ERR_MODE") is not None:
        cfg["err_mode"] = os.environ["FIT_ERR_MODE"].lower()
    else:
        cfg["err_mode"] = "auto" if cfg["optimizer_kind"] == "reparam" else "strict"
    cfg["err_tau"] = (
        args.err_tau if args.err_tau is not None else _env_float("FIT_ERR_TAU", 1e-6)
    )
    if args.opt_verbose is True:
        os.environ["FIT_OPT_VERBOSE"] = "1"

    # polish: CLI --polish/--no-polish > FIT_POLISH > 默认 True
    if args.polish is not None:
        cfg["polish"] = args.polish
    else:
        cfg["polish"] = _env_bool("FIT_POLISH", True)
    cfg["polish_all"] = (
        bool(args.polish_all)
        if args.polish_all is not None
        else _env_bool("FIT_POLISH_ALL", False)
    )

    # warm start
    if args.warm_start is not None:
        if args.warm_start == "auto":
            cfg["warm_start_path"] = os.path.join(args.output_dir, "best_params.pt")
        else:
            cfg["warm_start_path"] = args.warm_start
    elif _env_bool("FIT_WARM", False):
        cfg["warm_start_path"] = os.path.join(args.output_dir, "best_params.pt")
    else:
        cfg["warm_start_path"] = None

    # waves
    if args.waves is not None:
        cfg["waves"] = [int(x.strip()) for x in args.waves.split(",") if x.strip()]
    else:
        w = _env_str("FIT_WAVES", "").strip()
        cfg["waves"] = [int(x) for x in w.split(",") if x.strip()] if w else []

    # event data
    if args.event_data is not None:
        cfg["event_data"] = args.event_data
    else:
        cfg["event_data"] = _env_bool("FIT_EVENT_DATA", False)

    # checkpoint interval
    cfg["checkpoint_interval"] = (
        args.checkpoint_interval
        if args.checkpoint_interval is not None
        else _env_int("FIT_CHECKPOINT_INTERVAL", 1)
    )

    cfg["reduce_params"] = (
        bool(args.reduce_params)
        if args.reduce_params is not None
        else _env_bool("FIT_REDUCE_PARAMS", False)
    )
    cfg["rank_tau"] = (
        args.rank_tau if args.rank_tau is not None else _env_float("FIT_RANK_TAU", 1e-3)
    )
    cfg["rank_iters"] = (
        args.rank_iters
        if args.rank_iters is not None
        else _env_int("FIT_RANK_ITERS", 300)
    )
    cfg["rank_fixed_point"] = (
        args.rank_fixed_point
        if args.rank_fixed_point is not None
        else _env_int("FIT_RANK_FIXED_POINT", 1)
    )
    cfg["errors_truncate"] = (
        args.errors_truncate
        if args.errors_truncate is not None
        else _env_bool("FIT_ERRORS_TRUNCATE", True)
    )
    cfg["bound_margin"] = (
        args.bound_margin
        if args.bound_margin is not None
        else _env_float("FIT_BOUND_MARGIN", 0.02)
    )
    cfg["rank_scale"] = (
        args.rank_scale
        if args.rank_scale is not None
        else os.environ.get("FIT_RANK_SCALE", "max")
    ).lower()

    cfg["resume"] = args.resume
    cfg["ff_only"] = (
        args.ff_only if args.ff_only is not None else _env_bool("FIT_FF_ONLY", False)
    )
    cfg["cal_ff"] = args.cal_ff
    cfg["cal_eff"] = args.cal_eff
    # 随机初值 base seed: CLI --seed > FIT_SEED > None(由 main 取当前时间)
    _seed = args.seed if args.seed is not None else _env_int("FIT_SEED", None)
    cfg["seed"] = _seed
    cfg["seed_auto"] = _seed is None
    cfg["config"] = args.config
    cfg["verbose"] = args.verbose
    cfg["quiet"] = args.quiet
    cfg["output_dir"] = args.output_dir

    # 把 CLI 路径固化成绝对路径（锚在**调用者原始 cwd**，见 `_absolutize_io_paths`：
    # import 期已经 chdir 到 config 目录，这里不能再用当前 cwd）
    _absolutize_io_paths(cfg, _ORIG_CWD)

    return FitConfig(**cfg)


# ============================================================
# 主程序
# ============================================================
def _setup_logging(verbose, quiet):
    """根据 -v/-q 设置日志级别。"""
    if quiet:
        level = logging.WARNING
    elif verbose >= 2:
        level = logging.DEBUG
    elif verbose >= 1:
        level = logging.INFO
    else:
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)-5s %(message)s",
        stream=sys.stdout,  # 日志也进 stdout(.log)：避免只看 .log 时漏掉警告/异常栈
        force=True,  # 覆盖可能已有的 basicConfig
    )


def _determine_base_seed(
    resume_from: Optional[dict],
    cli_seed: Optional[int],
    now: Optional[int] = None,
) -> tuple[int, str, list]:
    """决定随机初值 base seed。

    优先级: checkpoint(续跑) > CLI/env > 当前时间(now 缺省 time.time())。
    返回 (base_seed, 来源, warnings)；warnings 由调用方 log。
    """
    warnings = []
    if resume_from is not None and resume_from.get("seed") is not None:
        base = int(resume_from["seed"])
        if cli_seed is not None and int(cli_seed) != base:
            warnings.append(
                f"--resume: 以 checkpoint 的 seed={base} 为准，"
                f"忽略 --seed/FIT_SEED={cli_seed}"
            )
        return base, "checkpoint", warnings
    if cli_seed is not None:
        return int(cli_seed), "--seed/FIT_SEED", warnings
    if resume_from is not None:
        warnings.append(
            "checkpoint 未记录 seed（旧版本）→ 续跑用当前时间，"
            "随机初值可能与上一段不一致"
        )
    return int(time.time() if now is None else now), "当前时间", warnings


def _seed_message(base_seed: int, src: str) -> str:
    """构造可复现提示（seed 来源为当前时间时附带可读时间）。"""
    when = (
        f"，{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(base_seed))}"
        if src == "当前时间"
        else ""
    )
    return (
        f"[seed] base seed={base_seed}（来源: {src}{when}）; "
        f"run i 的 seed = base+i; 复现本作业请加 --seed {base_seed}"
    )


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = resolve_args(args)

    # ---- P4.3: 日志分级 ----
    _setup_logging(cfg["verbose"], cfg["quiet"])

    # ---- 可选: 确定性设置（FIT_DETERMINISTIC=1）----
    if _env_bool("FIT_DETERMINISTIC", False):
        _apply_determinism()

    # ---- P4.2: 配置文件路径 ----
    # config 已在 import 期解析成绝对路径、并已 chdir 到 config 目录（见模块顶部），
    # 这里只做存在性校验 + 兜底（若有人在 import 之后又改了 cwd）。
    config_path = os.path.abspath(cfg["config"])
    if not os.path.isfile(config_path):
        log.error(f"配置文件不存在: {config_path}")
        sys.exit(1)
    config_dir = os.path.dirname(config_path)
    if os.getcwd() != config_dir:
        print(f"切换到配置目录: {config_dir}")
        os.chdir(config_dir)

    # ---- P4.1: 后端前置检查（默认要求 GPU；显式 --cpu / CTPWA_DEVICE=cpu 才允许 CPU）----
    if _DEV != "cuda" and not _EXPLICIT_CPU:
        log.error("未检测到可用的 CUDA GPU。默认要求 GPU 拟合。")
        log.error(f"  PyTorch version: {torch.__version__}")
        log.error(f"  CUDA available:  {torch.cuda.is_available()}")
        log.error(
            "如确需在 CPU 上跑（慢 20–60 倍，仅适合小样本/调试），请加 --cpu"
            "（或 export CTPWA_DEVICE=cpu）。"
        )
        sys.exit(1)
    if _DEV != "cuda":
        log.warning(
            "使用 CPU 后端（--cpu / CTPWA_DEVICE=cpu）：比 GPU 慢 20–60 倍，"
            "仅适合小样本/调试；正式拟合请在 GPU 上跑（slurm 里 export CTPWA_DEVICE=cuda）。"
        )
        log.warning(
            f"  PyTorch version: {torch.__version__}  CUDA available: {torch.cuda.is_available()}"
        )
    # GPU 型号不打印（DeviceManager 输出已含设备信息/显存）

    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    # --ff-only 的输出落到 <output_dir>/ff_only/（best_params.pt 仍从 output_dir 读），
    # 避免覆盖原拟合的 optimization_summary.txt / 参数表。
    write_dir = os.path.join(output_dir, "ff_only") if cfg["ff_only"] else output_dir
    if write_dir != output_dir:
        os.makedirs(write_dir, exist_ok=True)

    # 打印最终配置
    print("=" * 60)
    print("PWA 拟合配置:")
    print(f"  config={config_path}")
    print(f"  runs={cfg['num_runs']}, niter={cfg['max_iter']}, lr={cfg['lr']}")
    print(
        f"  tol_grad={cfg['tolerance_grad']:.1e}, "
        f"tol_change={cfg['tolerance_change']:.1e}, "
        f"history_size={cfg['history_size']}"
    )
    print(f"  vmax={cfg['v_max']}, project_grad={cfg['project_grad']}")
    print(f"  optimizer={cfg['optimizer_kind']}")
    if cfg["optimizer_kind"] == "reparam":
        _lam = cfg["amp_lambda"]
        print(
            f"  reparam: coupling=polar(amp=sigmoid, amp_max={cfg['amp_max']}, "
            f"lambda={_lam}{'' if _lam > 0 else '(off)'}), res=sigmoid, "
            f"line_search=strong_wolfe"
        )
    print(f"  err_mode={cfg['err_mode']}, err_tau={cfg['err_tau']:.1e}")
    print(f"  polish={cfg['polish']}, polish_all={cfg['polish_all']}")
    print(f"  warm_start={cfg['warm_start_path']}")
    print(f"  waves={cfg['waves'] if cfg['waves'] else '(all)'}")
    print(f"  event_data={cfg['event_data']}")
    print(f"  checkpoint_interval={cfg['checkpoint_interval']}")
    print(f"  fit_mode={_FIT_MODE} (0=FREEPARAMS chain×step, 1=VSPACE 逐振幅)")
    try:
        _bi = ctpwa.build_info()
        print(
            f"  ctpwa={ctpwa.__file__}, backend={ctpwa.backend()}, "
            f"precision={_bi.get('precision')}, "
            f"complex_bytes={_bi.get('complex_bytes')}, has_cuda={_bi.get('has_cuda')}, "
            f"revision={_bi.get('git_revision', '?')}, "
            f"build_time={_bi.get('build_time', '?')}"
        )
        if str(ctpwa.backend()).lower() != "cuda":
            log.warning(
                f"当前用的是 {ctpwa.backend()} 后端（--cpu / CTPWA_DEVICE=cpu；比 GPU 慢 20~60 倍）；"
                "正式拟合请在 GPU 上跑（slurm 里 export CTPWA_DEVICE=cuda）。"
                f"回退原因: {getattr(ctpwa, 'FALLBACK_REASON', '')}"
            )
    except Exception as e:  # noqa: BLE001
        log.warning(f"无法获取 ctpwa 后端信息: {e}")
    print(
        f"  reduce_params={cfg['reduce_params']} (tau={cfg['rank_tau']:g}, "
        f"iters={cfg['rank_iters']}, fixed_point={cfg['rank_fixed_point']})"
    )
    print(
        f"  errors_truncate={cfg['errors_truncate']}, "
        f"bound_margin={cfg['bound_margin']:g}"
    )
    print(f"  resume={cfg['resume']}")
    print(f"  cal_ff={cfg['cal_ff']}, cal_eff={cfg['cal_eff']}")
    print(f"  output_dir={output_dir}")
    # 路径自检：config 里 Data 段各键的**解析结果**（相对 config 目录）+ 是否存在。
    # 语义：config 内的相对路径 = 相对 config 目录；CLI 路径（--output-dir/--warm-start）= 相对你调用 fit.py 的目录。
    for _k, _p in _config_data_paths(config_path).items():
        _ap = os.path.abspath(_p)
        print(f"  {_k}: {_ap}{'' if os.path.exists(_ap) else '   ← 不存在!'}")
    print("=" * 60)

    # 复用模块级已初始化的分析对象（避免二次初始化浪费显存）
    # 模块级 ana / params_names / free_res_info 在 import 时已创建
    print(f"耦合参数数量: {n_coupling_free}, 共振态参数数量: {n_res_free}")

    # 初始化优化器
    optimizer = UnifiedPWAOptimizer(
        ana,
        free_res_info,
        params_names,
        v_max=cfg["v_max"],
        project_grad=cfg["project_grad"],
        optimizer_kind=cfg["optimizer_kind"],
        amp_max=cfg["amp_max"],
        amp_lambda=cfg["amp_lambda"],
        err_mode=cfg["err_mode"],
        err_tau=cfg["err_tau"],
    )
    optimizer.rank_tau = cfg["rank_tau"]
    optimizer.rank_iters = cfg["rank_iters"]
    optimizer.rank_fixed_point = cfg["rank_fixed_point"]
    optimizer.errors_truncate = cfg["errors_truncate"]
    optimizer.bound_margin = cfg["bound_margin"]
    optimizer.rank_scale = cfg["rank_scale"]
    optimizer.fit_mode = _FIT_MODE
    # 多起点 polish 的物理结果先筛正定，再比 NLL；单-best 历史模式仍纯 NLL。
    optimizer.prefer_pd = bool(cfg["polish_all"])

    # ---- P4.4: Resume ----
    resume_from = None
    resume_file = os.path.join(output_dir, "checkpoint.pt")
    if cfg["resume"]:
        if os.path.exists(resume_file):
            ckpt = torch.load(resume_file, weights_only=False)
            resume_from = ckpt
            print(
                f"Resume: 加载 checkpoint ({resume_file}), "
                f"从 run {ckpt.get('start_run', 0)} 继续"
            )
        else:
            log.warning(f"Resume 请求但 checkpoint 不存在: {resume_file}，从头开始")

    # warm start
    warm = None
    ws_path = cfg["warm_start_path"]
    if ws_path and os.path.exists(ws_path):
        warm = torch.load(ws_path, weights_only=True)
        print(f"Warm start: 从 {ws_path} 载入耦合作为 run 0 初值")
    elif ws_path:
        log.warning(f"Warm start 文件不存在: {ws_path}，使用随机初值")

    # ---- 随机初值 base seed: CLI/env > checkpoint(续跑) > 当前时间 ----
    base_seed = None
    if not cfg["ff_only"]:
        base_seed, _seed_src, _seed_warns = _determine_base_seed(
            resume_from, cfg["seed"]
        )
        for _w in _seed_warns:
            log.warning(_w)
        print(_seed_message(base_seed, _seed_src))

    if cfg["ff_only"]:
        # ---- --ff-only: 跳过拟合与 polish，直接用最佳参数算 FF/效率 ----
        best_path = ws_path if ws_path else os.path.join(output_dir, "best_params.pt")
        if not os.path.exists(best_path):
            log.error(
                f"--ff-only 找不到最佳参数文件: {best_path}"
                "（可用 --warm-start 指定，或先正常拟合一次）"
            )
            sys.exit(1)
        ff_params = torch.load(best_path, weights_only=True)
        ff_params = ff_params.to(device=optimizer.device, dtype=torch.float64)
        print(f"[--ff-only] 载入最佳参数: {best_path}（不重新拟合、不 polish）")
        print(f"[--ff-only] 输出目录: {write_dir}")
        with torch.no_grad():
            _nll_ff = float(optimizer._objective_value(ff_params).item())
        _hess_ff = optimizer._objective_hessian(ff_params)
        optimizer._hess_cache = (ff_params.clone(), _hess_ff)
        _err_ff = optimizer._errors_from_hessian(_hess_ff, ff_params)
        best_res = {
            "run_id": 0,
            "final_params": ff_params.clone(),
            "final_nll": _nll_ff,
            "nll_history": [],
            "iterations": 0,
            "time": 0.0,
            "hessian_time": 0.0,
            "optimizer_status": "ff-only",
            "is_positive_definite": bool(_err_ff["is_pd"]),
            "min_eigenvalue": _err_ff["min_eig"],
            "max_eigenvalue": _err_ff["max_eig"],
            "condition_number": _err_ff["cond_num"],
            "coupling_real_errors": _err_ff["coupling_real_errors"],
            "coupling_imag_errors": _err_ff["coupling_imag_errors"],
            "res_errors": _err_ff["res_errors"],
            "err_mode_used": _err_ff["mode_used"],
            "n_flat_dirs": _err_ff["n_flat"],
            "polish_status": "disabled",
            "ff_only": True,
        }
        optimizer.best_params = best_res["final_params"]
        optimizer.best_nll = best_res["final_nll"]
        optimizer.best_result = best_res
        optimizer.all_results = [best_res]
        sorted_results = [best_res]
        print(f"[--ff-only] NLL = {_nll_ff:.6f}")
    else:
        # 运行优化
        results = optimizer.run_multiple_optimizations(
            num_runs=cfg["num_runs"],
            max_iter=cfg["max_iter"],
            lr=cfg["lr"],
            tolerance_grad=cfg["tolerance_grad"],
            tolerance_change=cfg["tolerance_change"],
            history_size=cfg["history_size"],
            warm_start=warm,
            output_dir=output_dir,
            checkpoint_interval=cfg["checkpoint_interval"],
            resume_from=resume_from,
            seed=base_seed,
        )

        # ---- 分析结果 ----
        if not optimizer.all_results:
            log.error("没有任何成功的优化结果!")
            sys.exit(1)

        print(f"\n{'=' * 80}")
        print("所有优化结果总结（polish 前）:")
        print(f"{'=' * 80}")

        sorted_results = sorted(
            optimizer.all_results,
            key=lambda x: _result_sort_key(x, optimizer.prefer_pd),
        )
        for i, res in enumerate(sorted_results):
            print(
                f"运行 {res['run_id']:2d}: NLL = {res['final_nll']:12.6f}, "
                f"迭代 = {res['iterations']:3d}, "
                f"耗时 = {res['time']:6.2f}s, Hessian = {res['hessian_time']:6.2f}s, "
                f"正定(active) = {res['is_positive_definite']} "
                f"[full={res.get('is_positive_definite_full', '-')}], "
                f"优化器 = {res.get('optimizer_status', '-')}"
            )

        best_res = sorted_results[0]
        print(
            f"polish 前最佳NLL: {best_res['final_nll']:.6f} "
            f"(来自第 {best_res['run_id']} 次运行)"
        )

        # ---- 精确 Hessian 抛光：默认只抛 best；--polish-all 逐 run 执行 ----
        polish_records = []

        def polish_one_result(res):
            """抛光并就地更新一个 run；采纳规则与历史单-best 路径一致。"""
            nll0 = float(res["final_nll"])
            old_pd = bool(res["is_positive_definite"])
            res["polish_attempted"] = True
            res["polish_status"] = "running"
            record = {
                "run_id": int(res["run_id"]),
                "before_nll": nll0,
                "before_pd": old_pd,
                "status": "running",
            }
            polish_records.append(record)
            print(f"\n[polish] run {res['run_id']} 开始: NLL={nll0:.6f}, PD={old_pd}")
            _tp0 = time.time()
            try:
                p2, nll2, pd2 = optimizer.polish_damped_newton(
                    res["final_params"],
                    max_steps=int(optimizer.optimizer_polish_steps),
                )
            except Exception as e:  # 一个 run 失败不应中断其它 run
                res["polish_status"] = f"failed({type(e).__name__})"
                record.update(status=res["polish_status"], error=str(e))
                log.exception(f"run {res['run_id']} 抛光失败: {e}")
                return
            _t_polish = time.time() - _tp0
            _ps = getattr(optimizer, "_polish_stats", {}) or {}
            res["polish_time"] = _t_polish
            res["polish_steps"] = int(_ps.get("steps", 0))
            res["polish_trial_nll"] = float(nll2)
            res["polish_trial_delta_nll"] = float(nll2 - nll0)
            res["polish_trial_pd"] = bool(pd2)
            record.update(
                trial_nll=float(nll2),
                trial_pd=bool(pd2),
                trial_delta_nll=float(nll2 - nll0),
                time_sec=_t_polish,
                steps=int(_ps.get("steps", 0)),
                hessian_calls=int(_ps.get("n_hess", 0)),
                n_evals=int(_ps.get("n_evals", 0)),
            )
            print(
                f"run {res['run_id']} 抛光耗时 = {_t_polish:.2f}s, "
                f"steps = {_ps.get('steps', '?')}, "
                f"Hessian 次数 = {_ps.get('n_hess', '?')}, "
                f"polish 内求值 = {_ps.get('n_evals', '?')}"
            )

            # NLL 变差不超过 1e-6 仍可采纳；若从不定变为正定，也按历史规则采纳，
            # 以便给出可行子空间误差。非有限 NLL 一律不采纳。
            accept = bool(
                np.isfinite(nll2) and (nll2 <= nll0 + 1e-6 or (pd2 and not old_pd))
            )
            res["polish_accepted"] = accept
            if accept:
                print(
                    f"run {res['run_id']} 抛光: NLL {nll0:.6f} → {nll2:.6f} "
                    f"(Δ={nll2 - nll0:+.3e}), 可行子空间正定 {old_pd} → {pd2}"
                )
                res["final_params"] = p2.clone()
                res["final_nll"] = float(nll2)
                # 子空间字段不用在这里单独刷：下面统一在**最终点**重算误差时
                # 会给出 is_positive_definite / λmin / active 等，且 polish 已把
                # 终点 Hessian 播种进缓存，不会多算一次。
            else:
                print(
                    f"run {res['run_id']} 抛光点不采纳: NLL {nll0:.6f} → {nll2:.6f}, "
                    f"PD {old_pd} → {pd2}"
                )

            # 无论是否采纳，都在**最终点**重算误差（可行子空间判据 + 非正定回退 auto/
            # 截断/pinv/psd），并把子空间字段同步回该 run —— 摘要/CSV 与最终参数一致。
            (
                res["coupling_real_errors"],
                res["coupling_imag_errors"],
                res["res_errors"],
                res["_err_full"],
            ) = optimizer.compute_param_errors(res["final_params"])
            res.update(optimizer._err_fields(res["_err_full"]))
            res["polish_status"] = "ok" if accept else "rejected"
            record["accepted"] = accept
            record["status"] = res["polish_status"]
            record["final_nll"] = float(res["final_nll"])
            record["final_pd"] = bool(res["is_positive_definite"])

        for res in optimizer.all_results:
            res.setdefault("polish_status", "disabled")
        if cfg["polish_all"] and not cfg["polish"]:
            log.warning("--polish-all 已指定，但总开关为 --no-polish；不执行任何抛光")
        if cfg["polish"]:
            polish_targets = (
                sorted(optimizer.all_results, key=lambda r: r["run_id"])
                if cfg["polish_all"]
                else [best_res]
            )
            for res in polish_targets:
                polish_one_result(res)
            print(f"polish 状态 = {best_res.get('polish_status')}")

        # polish 后重新选 best：--polish-all 时正定优先、NLL 次之；
        # 因而非原 best 的 run 也可能成为最佳，且奇异的低 NLL 点不会压过正定解。
        sorted_results = sorted(
            optimizer.all_results,
            key=lambda x: _result_sort_key(x, optimizer.prefer_pd),
        )
        best_res = sorted_results[0]
        optimizer.best_result = best_res
        optimizer.best_params = best_res["final_params"].clone()
        optimizer.best_nll = float(best_res["final_nll"])
        torch.save(
            best_res["final_params"].cpu(),
            os.path.join(output_dir, "best_params.pt"),
        )

        if polish_records:
            with open(os.path.join(output_dir, "polish_history.json"), "w") as f:
                json.dump(polish_records, f, ensure_ascii=False, indent=2)

        if cfg["polish_all"] and cfg["polish"]:
            # 保存每个 run 的完整双精度最终参数，避免 parameters.txt 的 8 位小数
            # 在 I_bkg≈0 的奇异点改变 NLL/Hessian。
            all_params_dir = os.path.join(output_dir, "all_params")
            os.makedirs(all_params_dir, exist_ok=True)
            params_base = os.path.join(output_dir, "parameters")
            for res in sorted(optimizer.all_results, key=lambda r: r["run_id"]):
                rid = int(res["run_id"])
                torch.save(
                    res["final_params"].cpu(),
                    os.path.join(all_params_dir, f"run_{rid:02d}.pt"),
                )
                # run 0 重写表头，其余按 run_id 顺序追加，保证文本表与最终点一致。
                optimizer.save_parameters(
                    res["final_params"],
                    res["coupling_real_errors"],
                    res["coupling_imag_errors"],
                    res["res_errors"],
                    rid,
                    params_base,
                )
            torch.save(
                {
                    "start_run": max(int(r["run_id"]) for r in optimizer.all_results)
                    + 1,
                    "best_nll": optimizer.best_nll,
                    "best_params": optimizer.best_params.cpu(),
                    "all_nlls": [r["final_nll"] for r in optimizer.all_results],
                },
                os.path.join(output_dir, "checkpoint.pt"),
            )

        print(f"\n{'=' * 80}")
        print(
            "最佳结果（polish 后；正定优先）:"
            if optimizer.prefer_pd
            else "最佳结果（polish 后）:"
        )
        print(f"{'=' * 80}")
        print(
            f"最佳NLL: {best_res['final_nll']:.6f} (来自第 {best_res['run_id']} 次运行)"
        )

    # ---- 参数削减: 有效秩降维 + 降维重拟合 (--reduce-params) ----
    if cfg["reduce_params"]:
        try:
            red = optimizer.compute_reduction(best_res["final_params"])
            rr = None
            for _it in range(max(1, cfg["rank_fixed_point"])):
                rr = optimizer.optimize_reduced(red, max_iter=cfg["rank_iters"])
                red = optimizer.compute_reduction(rr["final_params"])
            optimizer.print_reduction_report(red, rr)
            cre, cim, res_e, sd_all = optimizer.reduced_param_errors(red)
            if cre is not None:
                best_res["coupling_real_errors"] = cre
                best_res["coupling_imag_errors"] = cim
                best_res["res_errors"] = res_e
                # 保留子空间上按构造正定 → 后续 FF/效率/误差报告可以正常走
                best_res["is_positive_definite"] = True
                best_res["reduced_k"] = red["k"]
                # 误差口径已换成降维基传播 → 协方差 CSV 在最终点重算（避免新旧混用）
                best_res["_err_full"] = None
                log.info(
                    "[reduce] 对角误差改为有效秩降维基传播；"
                    "协方差/相关矩阵 CSV 在最终点重算"
                )
            if rr is not None and rr["final_nll"] <= best_res["final_nll"] + 1e-6:
                print(
                    f"[reduce] 采用降维解作为最终结果: k={red['k']} 实维 "
                    f"(≈{red['k'] / 2:.1f} 复参数), NLL {best_res['final_nll']:.6f} → "
                    f"{rr['final_nll']:.6f}"
                )
                best_res["final_params"] = rr["final_params"]
                best_res["final_nll"] = rr["final_nll"]
                optimizer.best_params = rr["final_params"].clone()
                optimizer.best_nll = rr["final_nll"]
                torch.save(
                    rr["final_params"].cpu(),
                    os.path.join(output_dir, "best_params_reduced.pt"),
                )
            rp = os.path.join(output_dir, "param_reduction.txt")
            with open(rp, "w") as f:
                f.write(f"cfg={config_path} fit_mode={_FIT_MODE} tau={red['tau']:g}\n")
                f.write(
                    f"n_params={optimizer.n_params} n_free={red['n_free']} k={red['k']}\n"
                )
                f.write(
                    f"lambda_min_ret={red['lam_min_ret']:.8e} "
                    f"lambda_max={red['lam_max']:.8e} cond={red['cond']:.8e}\n"
                )
                f.write(f"NLL={best_res['final_nll']:.10f}\n")
                f.write("frozen_combinations (未测定方向; 无有限误差):\n")
                for i, fr in enumerate(red["frozen"]):
                    f.write(
                        f"  [{i}] lambda={fr['lam']:+.8e} ratio={fr['lam_ratio']:.3e} : "
                        + ", ".join(f"{c:+.5f}*{nm}" for nm, c in fr["top"])
                        + "\n"
                    )
                if sd_all is not None:
                    f.write("parameter_sigma (由保留子空间传播):\n")
                    for i in range(red["n_free"]):
                        fi = int(red["idx"][i].item())
                        f.write(
                            f"  {optimizer._coord_name(fi)} {float(sd_all[fi]):.8e}\n"
                        )
            print(f"[reduce] 完整报告: {rp}")
        except Exception as e:
            log.exception(f"参数削减失败（保持原拟合结果）: {e}")

    # ---- 边界诊断 (θ 贴 free_range → 假非正定) ----
    try:
        optimizer.report_bound_margins(best_res["final_params"])
    except Exception as e:
        log.debug(f"边界诊断失败: {e}")

    # ---- 打印最佳参数 ----
    if best_res["coupling_real_errors"] is not None:
        if not best_res.get("is_positive_definite", False):
            log.warning(
                "Hessian 在非活跃子空间非正定；以下误差来自有效秩截断/PSD 回退"
                f"（err_mode={cfg['err_mode']}, τ={cfg['err_tau']:.1e}, "
                f"errors_truncate={cfg['errors_truncate']}）"
                "，是秩亏/近平坦方向下的可行估计，非严格统计误差。"
                "详见 [param-err] 日志的 λmin/λmax、保留维度与平坦方向数。"
            )
        optimizer.print_optimized_parameters(
            best_res["final_params"],
            best_res["coupling_real_errors"],
            best_res["coupling_imag_errors"],
            best_res["res_errors"],
            best_res["run_id"],
        )
    else:
        log.warning(
            "无法提供参数误差估计（err_mode=strict 且 Hessian 非正定，"
            "或所有自由方向被边界钉住）；看上面 [param-err] 的 λmin/λmax 输出"
        )
        optimizer.print_optimized_parameters(
            best_res["final_params"], run_id=best_res["run_id"]
        )
    print(f"{'=' * 80}")

    # ---- 参数协方差/相关矩阵 CSV（tf-pwa 口径；仅正常拟合输出，--ff-only 不输出）----
    # 复用 best 点已算好的完整 err（含 cov）；仅当缺失（理论上不会）才重算。
    if not cfg["ff_only"]:
        try:
            _err_best = best_res.get("_err_full")
            if _err_best is None:
                _hess_best = optimizer._get_hessian_cached(best_res["final_params"])
                _err_best = optimizer._errors_from_hessian(
                    _hess_best, best_res["final_params"]
                )
            optimizer.save_param_matrices(_err_best, write_dir)
        except Exception as e:
            log.exception(f"输出参数协方差/相关矩阵失败: {e}")

    # ---- 保存最佳权重文件（--ff-only 且已存在则跳过：参数未变，root 与上次相同）----
    best_weight_file = os.path.join(write_dir, "weight_best.root")
    if (not cfg["ff_only"]) or (not os.path.exists(best_weight_file)):
        optimizer.save_weight_file(
            best_res["final_params"],
            best_weight_file,
            waves=cfg["waves"],
            event_data=cfg["event_data"],
        )
    else:
        print(f"（--ff-only）跳过重写已存在的权重文件: {best_weight_file}")

    # ---- --ff-only：补写 parameters.txt，使 ff_only/ 目录自洽（纯 numpy/IO，不碰 CUDA）----
    if cfg["ff_only"]:
        optimizer.save_parameters(
            best_res["final_params"],
            best_res["coupling_real_errors"],
            best_res["coupling_imag_errors"],
            best_res["res_errors"],
            best_res["run_id"],
            os.path.join(write_dir, "parameters"),
        )

    # ---- 先写核心摘要（不含 FF/效率）：确保随后 FF 崩溃也不丢核心结果 ----
    optimizer.save_all_results_summary(
        None,
        None,
        fit_attempted=True,
        output_dir=write_dir,
        ff_requested=cfg["cal_ff"],
        eff_requested=cfg["cal_eff"],
    )

    # ---- 拟合分数/效率（放最后；大 phsp/phsp_truth 可能导致 C++ 崩溃）----
    # 默认只算 FF（--cal-ff True）；效率需显式 --cal-eff True（默认关）。
    ff_values = ff_errors = None
    eff_values = eff_errors = None

    if cfg["cal_ff"] or cfg["cal_eff"]:
        if not best_res.get("is_positive_definite", False):
            if cfg["err_mode"] == "strict":
                log.warning(
                    "Hessian 非正定；err_mode=strict → 严格模式：不传播误差，"
                    "拟合分数/效率仅输出中心值（误差为 0）。"
                )
            else:
                log.warning(
                    "Hessian 非正定；拟合分数/效率的误差来自 err_mode 回退曲率"
                    f"（err_mode={cfg['err_mode']}, τ={cfg['err_tau']:.1e}），"
                    "为秩亏下的可行估计、非严格统计误差；中心值不受影响。"
                )
        _what = " 和 ".join(
            [n for n, on in (("FF", cfg["cal_ff"]), ("效率", cfg["cal_eff"])) if on]
        )
        log.warning(
            f"即将输出 {_what}：FF 直接读 weight_best.root 的干涉矩阵（writeResult 已算好，"
            "不再额外扫 phsp_truth）；效率仍需扫 phsp/phsp_truth，过大时可能失败/崩溃"
            "（可加 --ff-only 跳过拟合直接重算）。"
        )
    else:
        log.info("跳过 FF/效率计算（--cal-ff False 且 --cal-eff False）。")

    ff_note = ""
    if cfg["cal_ff"]:
        ff_info = _read_ff_from_root(best_weight_file)
        if ff_info is not None:
            # 文献口径：F_i = diag(interference_gen)，ΣF + ΣI = 1（与 ROOT 里完全一致）
            F, sig = ff_info["F"], ff_info["sigma"]
            labels = ff_info["labels"] or [f"wave{i}" for i in range(len(F))]
            side = (
                "产生侧 phsp_truth"
                if ff_info["sample"] == "gen"
                else "重建侧 phsp（无 phsp_truth，退回 rec）"
            )
            print(f"\n{'=' * 80}")
            print(f"最佳结果的拟合分数 (fit fractions, 相干分母 ΣF+ΣI=1, {side}):")
            print(f"{'=' * 80}")
            for i, fi in enumerate(F):
                if sig is None:
                    print(f"{i:2d}: {fi:.6f}              {labels[i][:40]}")
                else:
                    print(f"{i:2d}: {fi:.6f} ± {sig[i]:.6f}   {labels[i][:40]}")
            print(
                f"ΣF = {ff_info['sum_F']:.6f}, ΣI = {ff_info['sum_I']:+.6f}, "
                f"闭合 (ΣF+ΣI) = {ff_info['sum_F'] + ff_info['sum_I']:.6f}"
            )
            print(
                "来源: weight_best.root 的 interference_%s；旧日志里的 fit fractions"
                "（非相干分母 Σ=1）已停用，两者相差 1/ΣF。" % ff_info["sample"]
            )
            if sig is None:
                log.warning(
                    "ROOT 里没有 interference_*_err（耦合自由块 Hessian 非正定，或设了 "
                    "CTPWA_WR_NO_ERR）→ 只给中心值"
                )
            ff_values, ff_errors = F, sig
            ff_note = "相干分母，来自 weight_best.root"
        else:
            # 不再回退旧的 getFitFractions（非相干口径已停用）：只提示缺什么
            log.warning(
                "weight_best.root 里没有 interference_gen/rec 矩阵（或未安装 uproot）"
                "→ 不输出拟合分数；旧的非相干口径已停用，不再回退计算"
            )
            print(
                "\n（未输出拟合分数：weight_best.root 里没有干涉矩阵；"
                "见 README §10.4 / read_interference.py）"
            )

    # ---- 分波效率 ----
    # 默认关闭；仅 --cal-eff True 时计算（它仍要扫 phsp/phsp_truth，且带 MC 统计误差，
    # 这些都不在 weight_best.root 里，故不能像 FF 那样改读 ROOT）。
    if not cfg["cal_eff"]:
        log.info("未计算分波效率（--cal-eff 默认 False；加 --cal-eff True 开启）。")
    else:
        try:
            eff_values, eff_errors = optimizer.compute_efficiency(
                best_res["final_params"]
            )
            if eff_values is not None:
                print(f"\n{'=' * 80}")
                print("最佳结果的分波效率 (ε_i, phsp/phsp_truth 加权比值):")
                print(f"{'=' * 80}")
                for i in range(len(eff_values)):
                    print(f"{i:2d}: {eff_values[i]:.6f} ± {eff_errors[i]:.6f}")
        except Exception as e:
            log.exception(f"计算分波效率失败: {e}")

    # ---- 重写摘要（带 FF/效率）----
    # 仅当确有结果时才重写；否则保留核心摘要——避免在已损坏的 CUDA 上下文上再跑
    # theta.cpu() 把文件截断、把进程 abort。
    if ff_values is not None or eff_values is not None:
        try:
            optimizer.save_all_results_summary(
                ff_values,
                ff_errors,
                fit_attempted=True,
                eff_values=eff_values,
                eff_errors=eff_errors,
                output_dir=write_dir,
                ff_requested=cfg["cal_ff"],
                eff_requested=cfg["cal_eff"],
                ff_note=ff_note,
            )
        except Exception as e:
            log.exception(f"写带 FF/效率的摘要失败（核心摘要已在盘上）: {e}")
    else:
        log.warning("FF/效率未产出结果；保留核心摘要（不含 FF/效率）。")


if __name__ == "__main__":
    main()
