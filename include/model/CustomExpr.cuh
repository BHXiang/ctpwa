#ifndef CUSTOM_EXPR_CUH
#define CUSTOM_EXPR_CUH

#include "CudaCompat.h"   // __host__ / __device__ 属性（CUDA 下为空操作）

#include <string>
#include <vector>

// Custom 模型参数上限：
//   F/dF/NLL 路径（parser + 主 kernel 栈数组）放到 32；
//   Hessian 仍是 16x16（d²F 随 P² 增长，单独扩展）。
constexpr int kCustomMaxParams = 32;
constexpr int kCustomMaxHessianParams = 16;

// ============================================================================
// Custom DSL（用户自定义共振态模型）
//
// 表达式语言（第一期）:
//   变量: m(不变质量), q(breakup), q0(标称), L(角动量), d(势垒半径)
//   参数: params 列表里的名字（全部视为自由参数，P ≤ 3）
//   常数: 数字, 1j(虚数单位), pi
//   运算: + - * / ^ (幂), 一元负号
//   函数: exp log sin cos sqrt pow(abs) abs Re Im conj csqrt
//
// 编译流水线（host 端，CustomModel 构造时一次完成）:
//   表达式 → AST → 符号微分(一阶+二阶, 复数域) → 字节码段
//   aux 数据布局:
//     aux[0] = P                       # 自由参数数
//     aux[1] = n_seg = 1 + P + P(P+1)/2
//     aux[2..] = 每段: [n_instr, (op,arg0,arg1) x n_instr]  (每段 3 doubles)
//   段 0 = 值 F; 段 1..P = ∂F/∂θ_j; 段 P+1.. = ∂²F/∂θ_j∂θ_k (j≤k)
//   每段执行输出 2 个 double: (re, im)
//
// 设备端: evalCustomExpr 逐段解释执行（栈式，复数运算）
// ============================================================================

// 表达式中可用的变量 id
enum CustomVarId : int {
    CVAR_M = 0,   // 不变质量
    CVAR_Q = 1,   // breakup momentum
    CVAR_Q0 = 2,  // 标称 breakup momentum
    CVAR_L = 3,   // 角动量
    CVAR_D = 4,   // 势垒半径
    CVAR_MD1 = 5, // 子粒子 1 质量（运行时提供，导数 0；内置模型 q0 链用）
    CVAR_MD2 = 6, // 子粒子 2 质量（同上）
    CVAR_P1P = 7,        CVAR_P1E = 8,        // |p1|, E1
    CVAR_P1COSTHETA = 9, CVAR_P1PHI = 10,     // cosθ1, φ1
    CVAR_P2P = 11,       CVAR_P2E = 12,       // |p2|, E2
    CVAR_P2COSTHETA = 13,CVAR_P2PHI = 14,     // cosθ2, φ2
    // 缩并"提升量"槽位：100 + k（k < 64）。值由调用方在解释某节点之前算好
    // （每个提升量贡献 V、∂V/∂p … 若干个数），经 evalCustomSeg 的 lifts 形参
    // 传入；未提供时按 0 处理（旧 aux 不会引用这些 id，行为不变）。
    CVAR_LIFT_BASE = 100
};
constexpr int CVAR_LIFT_MAX = 64;             // lifts[] 的最大长度

// 函数 id
enum CustomFuncId : int {
    CFUNC_EXP = 0,
    CFUNC_LOG = 1,
    CFUNC_SIN = 2,
    CFUNC_COS = 3,
    CFUNC_SQRT = 4,
    CFUNC_ABS = 5,
    CFUNC_RE = 6,
    CFUNC_IM = 7,
    CFUNC_CONJ = 8,
    CFUNC_CSQRT = 9,   // 复平方根
};

// 指令 opcode
enum CustomOp : int {
    COP_PUSH_NUM = 0,   // arg0 = 数值
    COP_PUSH_VAR = 1,   // arg0 = CustomVarId
    COP_PUSH_PARAM = 2, // arg0 = 参数下标
    COP_PUSH_I = 3,     // 虚数单位 1j
    COP_PUSH_PI = 4,    // π
    COP_ADD = 5,
    COP_SUB = 6,
    COP_MUL = 7,
    COP_DIV = 8,
    COP_POW = 9,
    COP_NEG = 10,
    COP_CALL = 11,      // arg0 = CustomFuncId
    COP_MODEL = 12,     // arg0 = CompositeId（一元）；pow 用 COP_POW
    COP_STORE = 13,     // arg0 = 槽位 0..63：非破坏性复制栈顶到临时槽（不弹栈）
    COP_LOAD = 14,      // arg0 = 槽位：把临时槽的值压栈
};

// 设备端解释器（定义在 src/CustomExpr.cu，ResModel.cu 调用）
// 逐段执行: seg = aux + seg_offset; 输出 out[0]=re, out[1]=im
// md1/md2: 子粒子质量（内置模型 q0 = breakup(m0, md1, md2) 链用；
//          Custom DSL 表达式不使用，可传 0）
__device__ void evalCustomSeg(
    const double* seg, int n_instr,
    double m, double q, double q0, int L, double d,
    double md1, double md2,
    double p1p, double p1e, double p1costheta, double p1phi,
    double p2p, double p2e, double p2costheta, double p2phi,
    const double* params, double* out,
    const double* lifts = nullptr);

// ---------------------------------------------------------------------------
// aux 头格式
//   旧: [P, n_seg, 段...]
//   新: [P, n_seg, AUX_MAGIC_LIFT, n_lift, {n_seg_l, n_grad_l, 段...} × n_lift, 段...]
//   n_grad_l = 梯度路径（compute_2nd=false）只用前多少段，避免白算二阶表
// 提升量（缩并）段是若干"子 aux"，在解释某节点之前算一次，结果依次写进
// lifts[0..]，节点的各段通过 CVAR_LIFT_BASE + 槽位读取。
// 用 aux[2] 的负哨兵区分新旧格式 → 旧 aux 仍逐字段可读。
// ---------------------------------------------------------------------------
constexpr double AUX_MAGIC_LIFT = -2.0;

// 节点段区的起始下标（跳过提升量区）
__host__ __device__ inline int auxSegBase(const double* aux)
{
    if (aux[2] != AUX_MAGIC_LIFT) return 2;      // 旧格式
    int n_lift = (int)aux[3];
    int off = 4;
    for (int i = 0; i < n_lift; ++i) {
        int nl = (int)aux[off];
        off += 2;                          // [n_seg, n_grad]
        for (int s = 0; s < nl; ++s) {
            int ni = (int)aux[off];
            off += 1 + 3 * ni;
        }
    }
    return off;
}

// 获取第 s 段在 aux 中的偏移（host 和 device 共用逻辑）
__host__ __device__ inline int customSegOffset(const double* aux, int s)
{
    int P = (int)aux[0];
    int off = auxSegBase(aux);
    int seg = 0;
    while (seg < s) {
        int n_instr = (int)aux[off];
        off += 1 + 3 * n_instr;
        ++seg;
    }
    return off;
}

// 全段解释器（src/CustomExpr.cu）：值段 + P 个一阶段 + P(P+1)/2 个二阶段
// 布局与 evalCustomSeg 相同；d2 按 j≤k 段序读取，对称填充 d2[k][j]=d2[j][k]
// compute_2nd=false（梯度路径）时跳过二阶段，d2Fr/d2Fi 不写（调用方不得读）
// Want2nd=false → constexpr 关掉二阶段：调用方不必为 d2 缓冲预留 local memory
// （拟合主循环只读 F/dF；实测该 kernel 因此从 20 KB 栈降到 ~6 KB）
template <bool Want2nd = true>
__device__ void evalCustomAll(
    const double* aux, int aux_offset,
    double m, double q, double q0, int L, double d,
    double md1, double md2,
    double p1p, double p1e, double p1costheta, double p1phi,
    double p2p, double p2e, double p2costheta, double p2phi,
    const double* params, int P,
    double& Fr, double& Fi,
    double* dFr, double* dFi,
    double* d2Fr, double* d2Fi,
    bool compute_2nd = true,
    const double* lifts = nullptr);

// host 端编译入口（src/CustomExpr.cu）
// expr: 表达式字符串; params: 参数名列表
// 返回 aux 段数据 [P, n_seg, 段...]；抛出 std::runtime_error 报告语法/微分错误
std::vector<double> compileCustomExpr(
    const std::string& expr,
    const std::vector<std::string>& params);

#endif // CUSTOM_EXPR_CUH
