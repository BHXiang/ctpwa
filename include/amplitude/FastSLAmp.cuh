// FastSLAmp.cuh — single production SL-amplitude kernel (CUDA + CPU).
//
// Design (see DESIGN.md):
//   1. hoist per-node kinematics (angles / qs / m) once per node instead of
//      recomputing them for every (sgm,sgm1,sgm2) element (legacy: 9x for node0);
//   2. precompute SL-only CG tables and spherical-harmonic normalisation constants
//      (dimension/SL-only, event-independent) in a one-off kernel;
//   3. factor spherical harmonics by m: one P_lm + cos/sin per distinct m;
//   4. identity shortcuts for the Wigner-D transforms: dim==1 is exact identity,
//      and MassiveTrans's own collinear early-return is detected before the
//      (otherwise useless) T1*A*T2 matmuls;
//   5. direct single-axis tensor contraction (no generic contract<10> rank/index
//      bookkeeping); summation order over the contracted index is unchanged;
//   6. compact SoA scratch (amp tensors coalesced across events) + small AoS trans
//      scratch; total scratch 55 vs 71 complex/event for many12.
//
// No atomics, one thread owns all writes for its (event, SL) output slice, so the
// result is bit-repeatable across runs.  The legacy computeSLAmpKernel / pwa_amp
// implementation has been removed; FastSLAmp is the only SL-amplitude path.
// Kernel is templated on PARALLEL_SL:
//   PARALLEL_SL=0 : thread = event, serial SL loop (legacy mapping)
//   PARALLEL_SL=1 : thread = (SL, event), grid = nSL*nEvents (scheme A)
#pragma once
#include <Amplitude.cuh>
#include <AmpGen.cuh>
#include <SLAmpBudget.h>
#include <SLFormulas.cuh>
#include <Backend.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using cplx = thrust::complex<double>;


#define FAST_NODE_DESC_INTS ctpwa::kFastSLAmpNodeDescInts
#define FD_AMP 0
#define FD_DIMJ 1
#define FD_DIM1 2
#define FD_DIM2 3
#define FD_REM 4
#define FD_STRIDEA 5
#define FD_OUT 6
#define FD_CURDIMJ 7

struct FastPlan {
    int nNodes = 0;
    int nSL = 0;
    int maxAmp = 0;      // max tensor size (incl. contraction outputs)
    int transT = 0;      // max trans scratch per (event, node)
    int slCgStride = 0;
    int slSphStride = 0;
    std::vector<int> dims;    // [nNodes*3]
    std::vector<int> desc;    // [nNodes*FAST_NODE_DESC_INTS]
    std::vector<int> cgOff;   // [nSL*nNodes]
    std::vector<int> sphOff;  // [nSL*nNodes]
};

// ---------------------------------------------------------------------------
// Precomputed Wigner-D / DFunc term tables for the fast MassiveTrans path.
// Term table: for dim d, matrix index (i,j) -> m1_x2=d-1-2i, m2_x2=d-1-2j,
// D^d_{m1,m2}(beta) = sum_k coeff * cos(beta/2)^a * sin(beta/2)^b
// coeff = phase * sqrt(factorials)/factorials, built with the *same* device
// factorial() and expression order as DFunc (Amplitude.cu:272-317).
// ---------------------------------------------------------------------------
#define FT_MAXD ctpwa::kFastSLAmpMaxD
#define FT_MAXTERMS ctpwa::kFastSLAmpMaxTerms
#define FT_MAXPOW (2 * FT_MAXD)
#define FT_MAXL ctpwa::kFastSLAmpMaxL
using FTEntry = SLDFuncTerm;
static_assert(sizeof(SLDFuncTerm) == ctpwa::kFastSLAmpTermBytes,
              "SLAmpBudget table term size must match SLDFuncTerm");

__host__ __device__ __forceinline__ size_t ft_pair_index(int dim, int i, int j)
{
    return ((size_t)dim * FT_MAXD + i) * FT_MAXD * FT_MAXTERMS + (size_t)j * FT_MAXTERMS;
}

CTPWA_KERNEL void k_prep_trans_table(FTEntry* tab, int nDims)
{
    int idx = CTPWA_TID();
    int total = nDims * FT_MAXD * FT_MAXD;
    if (idx >= total) return;
    int dim = idx / (FT_MAXD * FT_MAXD);
    int rem = idx % (FT_MAXD * FT_MAXD);
    int i = rem / FT_MAXD, j = rem % FT_MAXD;
    FTEntry* e0 = tab + ft_pair_index(dim, i, j);
    for (int t = 0; t < FT_MAXTERMS; ++t) { e0[t].coeff = 0.0; e0[t].a = -1; e0[t].b = 0; }
    // Shared term enumeration (same source as DFunc in Amplitude.cu).
    SLDFuncTerm tmp[FT_MAXTERMS];
    int n = sl_dfunc_terms(dim, i, j, tmp, FT_MAXTERMS);
    if (n <= 0) return;
    for (int t = 0; t < n && t < FT_MAXTERMS; ++t) e0[t] = tmp[t];
}

__device__ __forceinline__ void ft_pow_table(double base, int maxpow, double* pw)
{
    pw[0] = 1.0;
    if (maxpow >= 1) pw[1] = base;
    for (int p = 2; p <= maxpow; ++p) pw[p] = pow(base, (double)p);
}

// Fast MassiveTrans: same inputs/output as MassiveTrans (Amplitude.cu:331), returns
// false if the matrix is exactly identity due to the collinear early return.
__device__ __forceinline__ bool fast_massive_trans(
    cplx* trans, cplx* wdscratch, LorentzVector p, LorentzVector q, int dim,
    const FTEntry* ttab)
{
    double Pp = p.P();
    double Pq = q.P();
    double hat_x = p.Py * q.Pz - p.Pz * q.Py;
    double hat_y = p.Pz * q.Px - p.Px * q.Pz;
    double hat_z = p.Px * q.Py - p.Py * q.Px;
    if (fabs(hat_x) < 1e-10 && fabs(hat_y) < 1e-10 && fabs(hat_z) < 1e-10)
        return false;  // identity
    double m1 = p.M();
    double gamma1 = p.E / m1;
    double m2 = q.M();
    double gamma2 = q.E / m2;
    double cos_angle = (p.Px * q.Px + p.Py * q.Py + p.Pz * q.Pz) / (-1.0 * Pp * Pq);
    double sin_angle = sqrt(1 - cos_angle * cos_angle);
    double norm = sqrt(hat_x * hat_x + hat_y * hat_y + hat_z * hat_z);
    double nhat_x = hat_x / norm, nhat_y = hat_y / norm, nhat_z = hat_z / norm;
    double theta = acos(nhat_z);
    double phi = atan2(nhat_y, nhat_x);
    double numerator = sin_angle * sqrt((gamma1 - 1.0) * (gamma2 - 1.0));
    double denominator = sqrt((gamma1 + 1.0) * (gamma2 + 1.0)) +
                         cos_angle * sqrt((gamma1 - 1.0) * (gamma2 - 1.0));
    double psi = 2.0 * atan2(numerator, denominator);

    cplx* wd1 = wdscratch;
    cplx* wd2 = wdscratch + dim * dim;
    int maxpow = 2 * (dim - 1);
    double cp[2][FT_MAXPOW], sp[2][FT_MAXPOW];
    // beta[0] = -theta (wd1), beta[1] = +theta (wd2)
    ft_pow_table(cos(-0.5 * theta), maxpow, cp[0]);
    ft_pow_table(sin(-0.5 * theta), maxpow, sp[0]);
    ft_pow_table(cos(0.5 * theta), maxpow, cp[1]);
    ft_pow_table(sin(0.5 * theta), maxpow, sp[1]);

    double mval[FT_MAXD];
    double c1[FT_MAXD], s1[FT_MAXD], c2[FT_MAXD], s2[FT_MAXD], c3[FT_MAXD], s3[FT_MAXD];
    for (int i = 0; i < dim; ++i) {
        mval[i] = (dim - 1 - 2 * i) / 2.0;
        double a1 = mval[i] * (-phi);
        double a2 = mval[i] * (-psi);
        double a3 = mval[i] * phi;
        c1[i] = cos(a1); s1[i] = sin(a1);
        c2[i] = cos(a2); s2[i] = sin(a2);
        c3[i] = cos(a3); s3[i] = sin(a3);
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            const FTEntry* e0 = ttab + ft_pair_index(dim, i, j);
            double dneg = 0.0, dpos = 0.0;
            for (int t = 0; t < FT_MAXTERMS; ++t) {
                const FTEntry& e = e0[t];
                if (e.a < 0) break;
                dneg += (e.coeff * cp[0][e.a]) * sp[0][e.b];
                dpos += (e.coeff * cp[1][e.a]) * sp[1][e.b];
            }
            cplx ph1(c1[i], s1[i]);
            cplx ph2(c2[j], s2[j]);
            wd1[i * dim + j] = (ph1 * cplx(dneg, 0.0)) * ph2;
            cplx ph3(c3[j], s3[j]);
            wd2[i * dim + j] = cplx(dpos, 0.0) * ph3;
        }
    }
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            cplx sum(0.0, 0.0);
            for (int k = 0; k < dim; ++k)
                sum += wd1[i * dim + k] * wd2[k * dim + j];
            trans[i * dim + j] = sum;
        }
    }
    return true;
}

static inline void desc_set(FastPlan& p, int ni, int field, int value)
{
    p.desc[(size_t)ni * FAST_NODE_DESC_INTS + field] = value;
}

// Host-side plan construction: mirrors AmpCasDecay::computeSLAmps' shape/label walk
// and its scratch accounting (AmpGen.cu:1106-1160).
inline FastPlan build_fast_plan(int nSL, const std::vector<DecayNode>& nodes,
                                const std::vector<int>& dj,
                                const std::vector<int>& dj1,
                                const std::vector<int>& dj2,
                                const std::vector<SL>& slTable)
{
    FastPlan p;
    p.nNodes = (int)nodes.size();
    p.nSL = nSL;
    p.dims.resize((size_t)p.nNodes * 3);
    p.desc.assign((size_t)p.nNodes * FAST_NODE_DESC_INTS, 0);
    std::vector<int> labels, shapes;
    std::vector<int> ampSize(p.nNodes), outSize(p.nNodes, 0), remCnt(p.nNodes, 0),
        strideA(p.nNodes, 0), curDimJ(p.nNodes, 0);

    for (int ni = 0; ni < p.nNodes; ++ni) {
        int D = dj[ni], D1 = dj1[ni], D2 = dj2[ni];
        if (D < 1 || D > 32 || D1 < 1 || D1 > 32 || D2 < 1 || D2 > 32)
            throw std::runtime_error(
                "FastSLAmp: angular-momentum dimension out of supported range "
                "(1..32; J <= 15.5)");
        p.dims[ni * 3 + 0] = D;
        p.dims[ni * 3 + 1] = D1;
        p.dims[ni * 3 + 2] = D2;
        ampSize[ni] = D * D1 * D2;
        if (ni == 0) {
            labels = {nodes[ni].mother_idx, nodes[ni].daug1_idx, nodes[ni].daug2_idx};
            shapes = {D, D1, D2};
            desc_set(p, ni, FD_AMP, ampSize[ni]);
            desc_set(p, ni, FD_DIMJ, D);
            desc_set(p, ni, FD_DIM1, D1);
            desc_set(p, ni, FD_DIM2, D2);
            continue;
        }
        int ci = -1;
        for (int j = 0; j < (int)labels.size(); ++j)
            if (labels[j] == nodes[ni].mother_idx) { ci = j; break; }
        if (ci < 0)
            throw std::runtime_error("FastSLAmp: mother particle not found in labels");
        int sa = 1;
        for (int j = ci + 1; j < (int)shapes.size(); ++j) sa *= shapes[j];
        int rem = 1;
        for (int j = 0; j < (int)shapes.size(); ++j)
            if (j != ci) rem *= shapes[j];
        curDimJ[ni] = shapes[ci];
        strideA[ni] = sa;
        remCnt[ni] = rem;
        outSize[ni] = rem * D1 * D2;
        desc_set(p, ni, FD_AMP, ampSize[ni]);
        desc_set(p, ni, FD_DIMJ, D);
        desc_set(p, ni, FD_DIM1, D1);
        desc_set(p, ni, FD_DIM2, D2);
        desc_set(p, ni, FD_REM, rem);
        desc_set(p, ni, FD_STRIDEA, sa);
        desc_set(p, ni, FD_OUT, outSize[ni]);
        desc_set(p, ni, FD_CURDIMJ, shapes[ci]);
        labels.erase(labels.begin() + ci);
        shapes.erase(shapes.begin() + ci);
        labels.push_back(nodes[ni].daug1_idx); shapes.push_back(D1);
        labels.push_back(nodes[ni].daug2_idx); shapes.push_back(D2);
    }

    int maxAmp = 1;
    int T = 1;
    for (int ni = 0; ni < p.nNodes; ++ni) {
        if (ampSize[ni] > maxAmp) maxAmp = ampSize[ni];
        if (outSize[ni] > maxAmp) maxAmp = outSize[ni];
        int D1 = dj1[ni], D2 = dj2[ni];
        int md = D1 > D2 ? D1 : D2;
        int t = D1 * D1 + D2 * D2 + 2 * md * md;
        if (t > T) T = t;
    }
    p.maxAmp = maxAmp;
    p.transT = T;

    p.cgOff.resize((size_t)nSL * p.nNodes);
    p.sphOff.resize((size_t)nSL * p.nNodes);
    int cg = 0, sph = 0;
    for (int sl = 0; sl < nSL; ++sl) {
        for (int ni = 0; ni < p.nNodes; ++ni) {
            p.cgOff[sl * p.nNodes + ni] = cg;
            cg += ampSize[ni];
            p.sphOff[sl * p.nNodes + ni] = sph;
            sph += 2 * slTable[sl * p.nNodes + ni].L + 1;
        }
    }
    p.slCgStride = cg;
    p.slSphStride = sph;
    return p;
}

// ---------------------------------------------------------------------------
// one-off table prep kernel: CG coefficients + spherical harmonic normalisation.
// Calls the *same* device helpers (ClebschGordan / factorial) as baseline, so
// CG and normalisation constants are bit-identical to baseline's per-element
// computation.
// ---------------------------------------------------------------------------
CTPWA_KERNEL void k_prep_fast_tables(
    const SL* slTable, const int* d_dims, int nNodes, int nSL,
    const int* cgOff, const int* sphOff,
    double* cg1, double* cg2, double* sph)
{
    int idx = CTPWA_TID();
    if (idx >= nNodes * nSL) return;
    int sl = idx / nNodes, ni = idx % nNodes;
    int D = d_dims[ni * 3 + 0], D1 = d_dims[ni * 3 + 1], D2 = d_dims[ni * 3 + 2];
    SL slv = slTable[idx];
    int L = slv.L, dim_S = slv.S;
    double* cg1p = cg1 + cgOff[idx];
    double* cg2p = cg2 + cgOff[idx];
    int e = 0;
    for (int sgm = 0; sgm < D; ++sgm) {
        int sgm_x2 = D - 1 - 2 * sgm;
        for (int sgm1 = 0; sgm1 < D1; ++sgm1) {
            int sgm1_x2 = D1 - 1 - 2 * sgm1;
            for (int sgm2 = 0; sgm2 < D2; ++sgm2) {
                int sgm2_x2 = D2 - 1 - 2 * sgm2;
                cg1p[e] = ClebschGordan(D1, sgm1_x2, D2, sgm2_x2, dim_S,
                                        sgm1_x2 + sgm2_x2);
                cg2p[e] = ClebschGordan(dim_S, sgm1_x2 + sgm2_x2, 2 * L + 1,
                                        sgm_x2 - sgm1_x2 - sgm2_x2, D, sgm_x2);
                ++e;
            }
        }
    }
    double* sp = sph + sphOff[idx];
    for (int m = -L; m <= L; ++m) {
        sp[m + L] = sl_sph_norm_coef(L, m);
    }
}

// ---------------------------------------------------------------------------
// fast kernel
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool fast_build_trans(
    cplx* trans, cplx* wdscratch, LorentzVector P_total, LorentzVector q,
    int dim, double mq, double phi, double theta, bool is_daug2,
    const FTEntry* ttab)
{
    // Same branch conditions as the legacy per-element transform (step 4).
    const double mass_threshold = 1e-10;
    if (dim == 1) return false;  // identity
    if (mq > mass_threshold) {
        if (dim <= FT_MAXD)
            return fast_massive_trans(trans, wdscratch, P_total, q, dim, ttab);
        double hx = P_total.Py * q.Pz - P_total.Pz * q.Py;
        double hy = P_total.Pz * q.Px - P_total.Px * q.Pz;
        double hz = P_total.Px * q.Py - P_total.Py * q.Px;
        if (fabs(hx) < 1e-10 && fabs(hy) < 1e-10 && fabs(hz) < 1e-10)
            return false;
        MassiveTrans(trans, P_total, q, dim, wdscratch);
        return true;
    }
    // massless: keep verbatim MasslessTrans + multiplyDFuncLeft (only dim>1 reaches here)
    MasslessTrans(trans, P_total, q, dim, wdscratch);
    if (!is_daug2)
        multiplyDFuncLeft(trans, dim, -phi, -theta, 0.0, wdscratch);
    else
        multiplyDFuncLeft(trans, dim, -(M_PI + phi), -(M_PI - theta), 0.0, wdscratch);
    return true;
}

template <int PARALLEL_SL>
CTPWA_KERNEL void computeSLAmpKernelFast(
    cplx* d_amp, cplx* d_scratch, cplx* d_trans,
    const DeviceMomenta* d_momenta, const DecayNode* d_nodes,
    const int* d_dims, const SL* d_sl, int nSL, int nEvents, int nPolar,
    int nNodes, const int* d_desc,
    const int* d_cgOff, const int* d_sphOff,
    const double* d_cg1, const double* d_cg2, const double* d_sph,
    const FTEntry* d_ttab,
    int maxAmp, int T, size_t slScratchStride, size_t slTransStride,
    const int* d_polarization_map, int num_polar_total,
    int nEventsTotal, int start_events)
{
    int event, sl_begin, sl_end;
    if (PARALLEL_SL) {
        int wid = CTPWA_TID();
        int sl = wid / nEvents;
        event = wid - sl * nEvents;
        if (sl >= nSL || event >= nEvents) return;
        sl_begin = sl; sl_end = sl + 1;
    } else {
        event = CTPWA_TID();
        if (event >= nEvents) return;
        sl_begin = 0; sl_end = nSL;
    }
    const size_t nEv = (size_t)nEvents;
    const size_t strideSlSoa = slScratchStride;
    const size_t strideSlTr = slTransStride;

    for (int slIdx = sl_begin; slIdx < sl_end; ++slIdx) {
        cplx* soa = d_scratch + (size_t)slIdx * strideSlSoa;
        cplx* trBase = d_trans + (size_t)slIdx * strideSlTr + (size_t)event * T;

        int currReg = -1;
        for (int ni = 0; ni < nNodes; ++ni) {
            const DecayNode& nd = d_nodes[ni];
            const int* desc = d_desc + (size_t)ni * FAST_NODE_DESC_INTS;
            int ampSize = desc[FD_AMP];
            int D = desc[FD_DIMJ], D1 = desc[FD_DIM1], D2 = desc[FD_DIM2];
            int remCount = desc[FD_REM], strideA = desc[FD_STRIDEA];
            int curDimJ = desc[FD_CURDIMJ];

            LorentzVector p1 =
                d_momenta->getMomentum(start_events + event, nd.daug1_idx);
            LorentzVector p2 =
                d_momenta->getMomentum(start_events + event, nd.daug2_idx);

            // ---- hoisted kinematics (same expressions as the legacy per-element path) ----
            double m1_cm = p1.M();
            double m2_cm = p2.M();
            double p1p2_cm = p1.Dot(p2);
            double m_cm = sqrt(m1_cm * m1_cm + m2_cm * m2_cm + 2 * p1p2_cm);
            double lamb_cm = (2 * m_cm * p1.E + m_cm * m_cm + m1_cm * m1_cm - m2_cm * m2_cm) /
                             (2 * m_cm * (m_cm + p1.E + p2.E));
            double qs_cm = sqrt(pow(m_cm, 4) + pow(m1_cm * m1_cm - m2_cm * m2_cm, 2) -
                                2 * m_cm * m_cm * (m1_cm * m1_cm + m2_cm * m2_cm)) /
                           (2 * m_cm);
            double nsx_cm = (p1.Px - lamb_cm * (p1.Px + p2.Px)) / qs_cm;
            double nsy_cm = (p1.Py - lamb_cm * (p1.Py + p2.Py)) / qs_cm;
            double nsz_cm = (p1.Pz - lamb_cm * (p1.Pz + p2.Pz)) / qs_cm;
            nsz_cm = fmax(-1.0, fmin(1.0, nsz_cm));
            double theta_cm = acos(nsz_cm);
            double phi_cm = atan2(nsy_cm, nsx_cm);
            LorentzVector P_total = p1 + p2;

            // ---- region assignment ----
            int cmfReg, tempReg, finReg;
            if (ni == 0) {
                cmfReg = 0; tempReg = 1;
            } else {
                cmfReg = (currReg == 0) ? 1 : 0;
                tempReg = 3 - currReg - cmfReg;
            }
            cplx* Rcmf = soa + ((size_t)cmfReg * maxAmp) * nEv + event;
            cplx* Rtmp = soa + ((size_t)tempReg * maxAmp) * nEv + event;

            // ---- trans matrices (only when not identity) ----
            cplx* tr1 = trBase;
            cplx* tr2 = trBase + D1 * D1;
            cplx* trM = trBase + D1 * D1 + D2 * D2;
            bool id1 = !fast_build_trans(tr1, trM, P_total, p1, D1, m1_cm,
                                         phi_cm, theta_cm, false, d_ttab);
            bool id2 = !fast_build_trans(tr2, trM, P_total, p2, D2, m2_cm,
                                         phi_cm, theta_cm, true, d_ttab);

            // ---- cmf tensor with precomputed CG tables + factored Y_lm ----
            const SL& slv = d_sl[(size_t)ni + (size_t)slIdx * nNodes];
            int L = slv.L;
            double qscale = pow(qs_cm, L) / sqrt((double)D);
            double x_lm = cos(theta_cm);
            const double* sp = d_sph + d_sphOff[(size_t)slIdx * nNodes + ni];
            const bool fast_l = (L <= FT_MAXL);
            double yre[2 * FT_MAXL + 1], yim[2 * FT_MAXL + 1];
            if (fast_l) {
                for (int m = -L; m <= L; ++m) {
                    int mi = m + L;
                    if (L == 0 && m == 0) {
                        yre[mi] = 0.5 * sqrt(1.0 / M_PI);
                        yim[mi] = 0.0;
                    } else {
                        int abs_m = m < 0 ? -m : m;
                        double P = associated_legendre_poly(L, abs_m, x_lm);
                        double m_phi = m * (-1.0 * phi_cm);
                        double amp = sp[mi] * P;
                        yre[mi] = amp * cos(m_phi);
                        yim[mi] = amp * sin(m_phi);
                    }
                }
            }
            const double* cg1p = d_cg1 + d_cgOff[(size_t)slIdx * nNodes + ni];
            const double* cg2p = d_cg2 + d_cgOff[(size_t)slIdx * nNodes + ni];
            int e = 0;
            for (int sgm = 0; sgm < D; ++sgm) {
                int sgm_x2 = D - 1 - 2 * sgm;
                for (int sgm1 = 0; sgm1 < D1; ++sgm1) {
                    int sgm1_x2 = D1 - 1 - 2 * sgm1;
                    for (int sgm2 = 0; sgm2 < D2; ++sgm2) {
                        int sgm2_x2 = D2 - 1 - 2 * sgm2;
                        int m = (sgm_x2 - sgm1_x2 - sgm2_x2) / 2;
                        double q = (qscale * cg1p[e]) * cg2p[e];
                        cplx val;
                        if (m >= -L && m <= L) {
                            if (fast_l) {
                                val = cplx(q * yre[m + L], q * yim[m + L]);
                            } else {
                                // 超大 L 的慢路径：不占固定栈表，逐元素计算 Y_lm。
                                int abs_m = m < 0 ? -m : m;
                                double P = associated_legendre_poly(L, abs_m, x_lm);
                                double m_phi = m * (-1.0 * phi_cm);
                                double amp = sp[m + L] * P;
                                val = cplx(q * amp * cos(m_phi),
                                           q * amp * sin(m_phi));
                            }
                        } else {
                            val = cplx(0.0, 0.0);
                        }
                        Rcmf[(size_t)e * nEv] = val;
                        ++e;
                    }
                }
            }

            // ---- T1 * A (step 6.1) ----
            // shared_temp index in baseline omits the sgm base (reused per sgm);
            // summing order over sgm1_old is ascending -> same FP result.
            bool needT = !(id1 && id2);
            if (!id1) {
                for (int sgm = 0; sgm < D; ++sgm) {
                    int base = sgm * D1 * D2;
                    for (int sgm1_new = 0; sgm1_new < D1; ++sgm1_new) {
                        for (int sgm2_old = 0; sgm2_old < D2; ++sgm2_old) {
                            cplx sum(0.0, 0.0);
                            for (int sgm1_old = 0; sgm1_old < D1; ++sgm1_old) {
                                int amp_idx = base + sgm1_old * D2 + sgm2_old;
                                int t1_idx = sgm1_old * D1 + sgm1_new;
                                sum += tr1[t1_idx] * Rcmf[(size_t)amp_idx * nEv];
                            }
                            int t_idx = base + sgm1_new * D2 + sgm2_old;
                            Rtmp[(size_t)t_idx * nEv] = sum;
                        }
                    }
                }
            }
            // ---- (T1*A) * T2^T (step 6.2) ----
            cplx* srcT = id1 ? Rcmf : Rtmp;
            cplx* Rfin;
            if (!id2) {
                // when id1, temp==cmf so write final into the other buffer (tempReg)
                finReg = id1 ? tempReg : cmfReg;
                Rfin = soa + ((size_t)finReg * maxAmp) * nEv + event;
                for (int sgm = 0; sgm < D; ++sgm) {
                    int base = sgm * D1 * D2;
                    for (int sgm1_new = 0; sgm1_new < D1; ++sgm1_new) {
                        for (int sgm2_new = 0; sgm2_new < D2; ++sgm2_new) {
                            cplx sum(0.0, 0.0);
                            for (int sgm2_old = 0; sgm2_old < D2; ++sgm2_old) {
                                int t_idx = base + sgm1_new * D2 + sgm2_old;
                                int t2_idx = sgm2_old * D2 + sgm2_new;
                                sum += srcT[(size_t)t_idx * nEv] * tr2[t2_idx];
                            }
                            int new_idx = base + sgm1_new * D2 + sgm2_new;
                            Rfin[(size_t)new_idx * nEv] = sum;
                        }
                    }
                }
            } else {
                finReg = id1 ? cmfReg : tempReg;
                Rfin = soa + ((size_t)finReg * maxAmp) * nEv + event;
            }
            (void)needT;
            // ---- scale x10 into final node_amp (legacy step 7) ----
            if (finReg == cmfReg && id2) {
                // identity transform: cmf is already the final amp; scale in place
                for (int i = 0; i < ampSize; ++i)
                    Rfin[(size_t)i * nEv] = Rfin[(size_t)i * nEv] * 10.0;
            } else if (id2) {
                // final lives in temp region (id1==true handled above; cannot happen)
                for (int i = 0; i < ampSize; ++i)
                    Rfin[(size_t)i * nEv] = Rfin[(size_t)i * nEv] * 10.0;
            } else {
                // final already in finReg (from T2 pass)
                for (int i = 0; i < ampSize; ++i)
                    Rfin[(size_t)i * nEv] = Rfin[(size_t)i * nEv] * 10.0;
            }

            if (ni == 0) {
                currReg = finReg;
                continue;
            }
            // ---- direct single-axis contraction ----
            int outReg = 3 - currReg - finReg;
            cplx* Rcur = soa + ((size_t)currReg * maxAmp) * nEv + event;
            cplx* Rout = soa + ((size_t)outReg * maxAmp) * nEv + event;
            for (int o = 0; o < remCount; ++o) {
                int oHigh = o / strideA;
                int oLow = o - oHigh * strideA;
                int aBase = oHigh * (strideA * curDimJ) + oLow;
                for (int b = 0; b < D1; ++b) {
                    for (int d = 0; d < D2; ++d) {
                        cplx sum(0.0, 0.0);
                        for (int m = 0; m < curDimJ; ++m) {
                            int ai = aBase + m * strideA;
                            int bi = (m * D1 + b) * D2 + d;
                            sum += Rcur[(size_t)ai * nEv] * Rfin[(size_t)bi * nEv];
                        }
                        int oi = (o * D1 + b) * D2 + d;
                        Rout[(size_t)oi * nEv] = sum;
                    }
                }
            }
            currReg = outReg;
        }

        // ---- output write (same layout as baseline) ----
        cplx* Rcur = soa + ((size_t)currReg * maxAmp) * nEv + event;
        if (d_polarization_map != nullptr) {
            for (int i = 0; i < nPolar; ++i) {
                int tensor_idx = d_polarization_map[i];
                size_t idx = (size_t)slIdx * nEventsTotal * nPolar +
                             (size_t)(start_events + event) * nPolar + i;
                d_amp[idx] = Rcur[(size_t)tensor_idx * nEv];
            }
        } else {
            for (int i = 0; i < nPolar; ++i) {
                size_t idx = (size_t)slIdx * nEventsTotal * nPolar +
                             (size_t)(start_events + event) * nPolar + i;
                d_amp[idx] = Rcur[(size_t)i * nEv];
            }
        }
    }
    (void)num_polar_total;
}
