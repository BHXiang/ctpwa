// ForwardAD.cuh — 模型专用 forward AD（Dual<P>）的 F/dF 求值
//
// 第一版只接 Flatte（P = 1 + n_channels，2..5），因为 Flatte 目前没有原生
// 特化、且 3π/KKeta 的 rho1850 是决定性的对比。BWR 保持 bwrSpecEval；GS/Custom
// 后续按同一模式加。
//
// 公式与 buildFlatteAST 同源：
//   A = m0² - s + Σ (g_i·m0/2)·Im(ρ_i)
//   B = -Σ (g_i·m0/2)·Re(ρ_i)
//   F = (A - iB)/(A²+B²) × Bf(L,q,q0,d)
//   ρ_i = csqrt(1-(ma+mb)²/s) · sqrt(clip(1-(ma-mb)²/s,0))
// q0 作为 m0 的 Dual 重新构造，顶点 Bf 的 ∂/∂m0 自动包含 q0 链。
#pragma once

#include <cmath>
#include <cuda_runtime.h>

namespace ctpwa {
namespace ad {

__device__ __forceinline__ double2 a2(double x, double y) { return make_double2(x, y); }
__device__ __forceinline__ double2 acadd(double2 a, double2 b) { return a2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ double2 acsub(double2 a, double2 b) { return a2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ double2 acmul(double2 a, double2 b) {
    return a2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 acscale(double2 a, double s) { return a2(a.x * s, a.y * s); }
__device__ __forceinline__ double2 acdiv(double2 a, double2 b) {
    const double d = b.x * b.x + b.y * b.y;
    return a2((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}
__device__ __forceinline__ double2 acsqrt(double2 z) {
    const double r = sqrt(z.x * z.x + z.y * z.y);
    const double re = sqrt(0.5 * (r + z.x));
    const double im = (z.y >= 0.0 ? 1.0 : -1.0) * sqrt(0.5 * (r - z.x));
    return a2(re, im);
}
__device__ __forceinline__ double2 azero() { return a2(0, 0); }
__device__ __forceinline__ double2 aone() { return a2(1, 0); }

template <int P> struct Dual {
    double2 v;
    double2 g[P];
};

template <int P> __device__ __forceinline__ Dual<P> dc(double2 c) {
    Dual<P> r; r.v = c;
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = azero();
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dp(double2 c, int idx) {
    Dual<P> r = dc<P>(c);
    r.g[idx] = aone();
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dadd(const Dual<P>& a, const Dual<P>& b) {
    Dual<P> r; r.v = acadd(a.v, b.v);
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acadd(a.g[i], b.g[i]);
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dsub(const Dual<P>& a, const Dual<P>& b) {
    Dual<P> r; r.v = acsub(a.v, b.v);
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acsub(a.g[i], b.g[i]);
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dmul(const Dual<P>& a, const Dual<P>& b) {
    Dual<P> r; r.v = acmul(a.v, b.v);
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acadd(acmul(a.g[i], b.v), acmul(a.v, b.g[i]));
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dscale(const Dual<P>& a, double s) {
    Dual<P> r; r.v = acscale(a.v, s);
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acscale(a.g[i], s);
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dinv(const Dual<P>& a) {
    Dual<P> r; r.v = acdiv(aone(), a.v);
    const double2 v2 = acmul(r.v, r.v);
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acscale(acmul(a.g[i], v2), -1.0);
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> ddiv(const Dual<P>& a, const Dual<P>& b) {
    return dmul(a, dinv(b));
}
template <int P> __device__ __forceinline__ Dual<P> dsqrt(const Dual<P>& a) {
    Dual<P> r; r.v = acsqrt(a.v);
    const double2 inv2v = acdiv(aone(), acscale(r.v, 2.0));
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acmul(a.g[i], inv2v);
    return r;
}


__device__ __forceinline__ double2 aclog(double2 z) {
    return a2(0.5 * log(z.x * z.x + z.y * z.y), atan2(z.y, z.x));
}
template <int P> __device__ __forceinline__ Dual<P> dlog(const Dual<P>& a) {
    Dual<P> r; r.v = aclog(a.v);
    const double2 inv = acdiv(aone(), a.v);
#pragma unroll
    for (int i = 0; i < P; ++i) r.g[i] = acmul(a.g[i], inv);
    return r;
}
template <int P> __device__ __forceinline__ Dual<P> dpow3(const Dual<P>& a) {
    return dmul(dmul(a, a), a);
}

// Blatt-Weisskopf N_L(z) 的多项式（Dual 版，L<=3；更高 L 由调用方回退）
template <int P> __device__ __forceinline__ Dual<P> bf_poly(int L, const Dual<P>& z) {
    if (L == 0) return dc<P>(aone());
    const Dual<P> z2 = dmul(z, z);
    if (L == 1) return dadd(dc<P>(aone()), z2);
    if (L == 2) {
        const Dual<P> z4 = dmul(z2, z2);
        return dadd(dadd(dc<P>(a2(9, 0)), dscale(z2, 3.0)), z4);
    }
    if (L == 3) {
        const Dual<P> z4 = dmul(z2, z2);
        const Dual<P> z6 = dmul(z4, z2);
        return dadd(dadd(dadd(dc<P>(a2(225, 0)), dscale(z2, 45.0)),
                         dscale(z4, 6.0)), z6);
    }
    return dc<P>(aone());
}

// Flatte F/dF, P = 1 + n_channels
template <int P>
__device__ __forceinline__ void flatteFdfT(const double* rp, int n_ch, const double* ch,
                                           double m, double q, double md1, double md2,
                                           int L, double d, bool has_bf,
                                           double& Fr, double& Fi, double* dFr, double* dFi) {
    const double s = m * m;
    Dual<P> m0 = dp<P>(a2(rp[0], 0), 0);
    Dual<P> sumI = dc<P>(azero());
    Dual<P> sumR = dc<P>(azero());
    for (int i = 0; i < n_ch; ++i) {
        const double ma = ch[2 * i], mb = ch[2 * i + 1];
        const double S = (ma + mb) * (ma + mb);
        const double Dm = (ma - mb) * (ma - mb);
        const double f1 = 1.0 - S / s;
        double f1r, f1i;
        if (f1 >= 0.0) { f1r = sqrt(f1); f1i = 0.0; }
        else           { f1r = 0.0; f1i = sqrt(-f1); }
        const double f2s = 1.0 - Dm / s;
        const double f2 = (f2s > 0.0) ? sqrt(f2s) : 0.0;
        const double rr = f1r * f2, ri = f1i * f2;
        Dual<P> g = dp<P>(a2(rp[1 + i], 0), 1 + i);
        sumI = dadd(sumI, dmul(g, dc<P>(a2(ri, 0))));
        sumR = dadd(sumR, dmul(g, dc<P>(a2(rr, 0))));
    }
    const Dual<P> h = dscale(m0, 0.5);
    const Dual<P> A = dadd(dsub(dmul(m0, m0), dc<P>(a2(s, 0))), dmul(h, sumI));
    const Dual<P> B = dscale(dmul(h, sumR), -1.0);
    const Dual<P> den = dadd(dmul(A, A), dmul(B, B));
    Dual<P> F = ddiv(dsub(A, dmul(dc<P>(a2(0, 1)), B)), den);

    if (has_bf && L >= 0 && L <= 3) {
        // q0(m0) = sqrt((m0²-(md1+md2)²)(m0²-(md1-md2)²))/(2m0)
        const Dual<P> s0 = dmul(m0, m0);
        const Dual<P> a2c = dc<P>(a2((md1 + md2) * (md1 + md2), 0));
        const Dual<P> b2c = dc<P>(a2((md1 - md2) * (md1 - md2), 0));
        const Dual<P> q0 = ddiv(dsqrt(dmul(dsub(s0, a2c), dsub(s0, b2c))),
                                dscale(m0, 2.0));
        const Dual<P> z0 = dscale(q0, d);
        const Dual<P> z = dc<P>(a2(q * d, 0));
        const Dual<P> n0 = bf_poly<P>(L, z0);
        const Dual<P> nq = bf_poly<P>(L, z);
        F = dmul(F, dsqrt(ddiv(n0, nq)));
    }
    Fr = F.v.x;
    Fi = F.v.y;
#pragma unroll
    for (int k = 0; k < P; ++k) {
        dFr[k] = F.g[k].x;
        dFi[k] = F.g[k].y;
    }
}


// GS F/dF, P=2 (m0, g0)；mpi = 道质量，q0 用 md1/md2 重建
template <int P>
__device__ __forceinline__ void gsFdfT(const double* rp, double mpi,
                                       double m, double q, double md1, double md2,
                                       int L, double d, bool has_bf,
                                       double& Fr, double& Fi, double* dFr, double* dFi) {
    const double pi = 3.14159265358979323846;
    Dual<P> m0 = dp<P>(a2(rp[0], 0), 0);
    Dual<P> g0 = dp<P>(a2(rp[1], 0), 1);
    const Dual<P> s = dmul(m0, m0);
    const Dual<P> a2c = dc<P>(a2((md1 + md2) * (md1 + md2), 0));
    const Dual<P> b2c = dc<P>(a2((md1 - md2) * (md1 - md2), 0));
    const Dual<P> q0 = ddiv(dsqrt(dmul(dsub(s, a2c), dsub(s, b2c))), dscale(m0, 2.0));
    const Dual<P> q0_2 = dmul(q0, q0);
    const Dual<P> q0_3 = dmul(q0_2, q0);
    const Dual<P> logArg = ddiv(dadd(m0, dscale(q0, 2.0)), dc<P>(a2(2 * mpi, 0)));
    const Dual<P> logv = dlog(logArg);
    const Dual<P> hm = dscale(dmul(ddiv(dc<P>(a2(q, 0)), dc<P>(a2(m, 0))),
                                   dlog(ddiv(dadd(dc<P>(a2(m, 0)), dc<P>(a2(2 * q, 0))),
                                             dc<P>(a2(2 * mpi, 0))))), 2.0 / pi);
    const Dual<P> dval = dsub(
        dadd(dscale(dmul(ddiv(dc<P>(a2(mpi * mpi, 0)), q0_2), logv), 3.0 / pi),
             ddiv(m0, dscale(q0, 2.0 * pi))),
        ddiv(dscale(m0, mpi * mpi), dscale(q0_3, pi)));
    const Dual<P> h0 = dscale(dmul(ddiv(q0, m0), logv), 2.0 / pi);
    const Dual<P> dh0 = dadd(
        dmul(h0, dsub(ddiv(dc<P>(aone()), dscale(q0_2, 8.0)),
                      ddiv(dc<P>(aone()), dscale(dmul(m0, m0), 2.0)))),
        ddiv(dc<P>(aone()), dscale(dmul(m0, m0), 2.0 * pi)));
    const Dual<P> qratio = ddiv(dc<P>(a2(q, 0)), q0);
    const Dual<P> gam = dmul(dmul(g0, dpow3(qratio)), ddiv(m0, dc<P>(a2(m, 0))));
    const Dual<P> f = dmul(dmul(g0, ddiv(dmul(m0, m0), q0_3)),
                           dadd(dmul(dc<P>(a2(q * q, 0)), dsub(hm, h0)),
                                dmul(dmul(dsub(dmul(m0, m0), dc<P>(a2(m * m, 0))), q0_2), dh0)));
    const Dual<P> Num = dadd(dc<P>(aone()), ddiv(dmul(dval, g0), m0));
    const Dual<P> DenRe = dadd(dsub(dmul(m0, m0), dc<P>(a2(m * m, 0))), f);
    const Dual<P> DenIm = dscale(dmul(m0, gam), -1.0);
    Dual<P> F = ddiv(Num, dadd(DenRe, dmul(dc<P>(a2(0, 1)), DenIm)));
    if (has_bf && L >= 0 && L <= 3) {
        const Dual<P> z0 = dscale(q0, d);
        const Dual<P> z = dc<P>(a2(q * d, 0));
        F = dmul(F, dsqrt(ddiv(bf_poly<P>(L, z0), bf_poly<P>(L, z))));
    }
    Fr = F.v.x; Fi = F.v.y;
#pragma unroll
    for (int k = 0; k < P; ++k) { dFr[k] = F.g[k].x; dFi[k] = F.g[k].y; }
}

__device__ __forceinline__ void gsFdf(const double* rp, double mpi,
                                      double m, double q, double md1, double md2,
                                      int L, double d, bool has_bf,
                                      double& Fr, double& Fi, double* dFr, double* dFi) {
    gsFdfT<2>(rp, mpi, m, q, md1, md2, L, d, has_bf, Fr, Fi, dFr, dFi);
}

// 运行期 n_ch 分派（P=2..5；其它情况由调用方回退到 evalCustomAll）
__device__ __forceinline__ void flatteFdf(const double* rp, int n_ch, const double* ch,
                                          double m, double q, double md1, double md2,
                                          int L, double d, bool has_bf,
                                          double& Fr, double& Fi, double* dFr, double* dFi) {
    switch (n_ch) {
    case 1: flatteFdfT<2>(rp, 1, ch, m, q, md1, md2, L, d, has_bf, Fr, Fi, dFr, dFi); break;
    case 2: flatteFdfT<3>(rp, 2, ch, m, q, md1, md2, L, d, has_bf, Fr, Fi, dFr, dFi); break;
    case 3: flatteFdfT<4>(rp, 3, ch, m, q, md1, md2, L, d, has_bf, Fr, Fi, dFr, dFi); break;
    case 4: flatteFdfT<5>(rp, 4, ch, m, q, md1, md2, L, d, has_bf, Fr, Fi, dFr, dFi); break;
    default: Fr = 0.0; Fi = 0.0; for (int k = 0; k < 8; ++k) { dFr[k] = 0.0; dFi[k] = 0.0; } break;
    }
}

}  // namespace ad
}  // namespace ctpwa
