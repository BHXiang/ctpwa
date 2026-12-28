// SLFormulas.cuh — single source of truth for elementary SL amplitude formulas.
//
// The SL amplitude kernel (FastSLAmp.cuh) precomputes event-independent tables
// (CG, spherical-harmonic normalisation, Wigner-D term tables).  Basic formulas
// that are also used by the generic helpers (MassiveTrans / MasslessTrans /
// multiplyDFuncLeft) live here so a formula change only needs one edit:
//   * CG / factorial / associated Legendre: defined in Amplitude.cu;
//   * Wigner-D d-function term enumeration: sl_dfunc_terms() below.
//
// FastSLAmp is the single production SL-amplitude kernel; the old per-element
// pwa_amp / computeSLAmpKernel implementation has been removed.
#pragma once

#include <Amplitude.cuh>

__device__ double factorial(float n);
__device__ double ClebschGordan(int dim_j1, int m1_x2, int dim_j2, int m2_x2,
                                int dim_J, int M_x2);
__device__ double associated_legendre_poly(int l, int m, double x);
__device__ void MassiveTrans(thrust::complex<double>* trans, LorentzVector p,
                             LorentzVector q, int dim,
                             thrust::complex<double>* shared_buf);
__device__ void MasslessTrans(thrust::complex<double>* trans, LorentzVector P,
                              LorentzVector p, int dim,
                              thrust::complex<double>* shared_buf);
__device__ void multiplyDFuncLeft(thrust::complex<double>* mat, int dim,
                                  double alpha, double beta, double gamma,
                                  thrust::complex<double>* shared_buf);

// One term of the Wigner small-d function:
//   D^j_{m1,m2}(beta) = sum_t coeff * cos(beta/2)^a * sin(beta/2)^b.
struct SLDFuncTerm {
    double coeff;
    int a;
    int b;
};

// Max terms needed for dim <= 32 (J <= 15.5); FastSLAmp's precomputed table only
// uses FT_MAXTERMS for dim <= FT_MAXD, while generic MassiveTrans can call this
// for any dim (dims above 32 are not supported by the generic fallback).
constexpr int SL_DFUNC_MAX_TERMS = 16;

// Enumerate terms in exactly the original DFunc order/arithmetic.  `i`/`j` are
// row/column indices with m1_x2 = dim-1-2*i, m2_x2 = dim-1-2*j.  Returns the
// number of terms, 0 for out-of-range/zero entries, or -1 if max_terms is too
// small.
__device__ __forceinline__ int sl_dfunc_terms(int dim, int i, int j,
                                              SLDFuncTerm* out,
                                              int max_terms)
{
    if (out == nullptr || max_terms <= 0) return 0;
    if (dim < 1 || i < 0 || j < 0 || i >= dim || j >= dim) return 0;
    if (dim == 1) {
        out[0].coeff = 1.0;
        out[0].a = 0;
        out[0].b = 0;
        return 1;
    }
    const int m1_x2 = dim - 1 - 2 * i;
    const int m2_x2 = dim - 1 - 2 * j;
    const float jf = (dim - 1) / 2.0f;
    const float m1 = m1_x2 / 2.0f;
    const float m2 = m2_x2 / 2.0f;
    if (fabs(m1) > jf || fabs(m2) > jf) return 0;

    // Keep float bounds/arithmetic identical to the original DFunc.
    const int k_min = (m1 < m2) ? 0 : (int)(m1 - m2);
    const int k_max = (m1 > -m2) ? (int)(jf - m2) : (int)(jf + m1);
    int t = 0;
    for (int k = k_min; k <= k_max; ++k) {
        if (t >= max_terms) return -1;
        const double term1 = factorial(jf + m2);
        const double term2 = factorial(jf - m2);
        const double term3 = factorial(jf + m1);
        const double term4 = factorial(jf - m1);
        const double numerator = term1 * term2 * term3 * term4;
        const double denom1 = factorial((float)k);
        const double denom2 = factorial(jf - m2 - k);
        const double denom3 = factorial(jf + m1 - k);
        const double denom4 = factorial(k - m1 + m2);
        const double denominator = denom1 * denom2 * denom3 * denom4;
        const double comb = sqrt(numerator) / denominator;
        const float af = 2.0f * jf + m1 - m2 - 2.0f * k;
        const float bf = 2.0f * k - m1 + m2;
        const float phf = (float)k - m1 + m2;
        const double phase = (((int)lroundf(phf)) & 1) ? -1.0 : 1.0;
        out[t].coeff = phase * comb;
        out[t].a = (int)lroundf(af);
        out[t].b = (int)lroundf(bf);
        ++t;
    }
    return t;
}

// Spherical-harmonic normalisation (Y_lm = coef * P_l^|m|(cos theta) * exp(i m phi)).
// Returns the coefficient (including Condon-Shortley phase) for (l, m).
__device__ __forceinline__ double sl_sph_norm_coef(int l, int m)
{
    if (l == 0 && m == 0) return 0.0;  // caller uses the 1/sqrt(4pi) special case
    const int abs_m = m < 0 ? -m : m;
    const double norm =
        sqrt((2.0 * l + 1.0) * factorial((float)(l - abs_m)) /
             (4.0 * M_PI * factorial((float)(l + abs_m))));
    const double phase = (m < 0 && (abs_m % 2) != 0) ? -1.0 : 1.0;
    return phase * norm;
}
