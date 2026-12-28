#include <Amplitude.cuh>
#include <SLFormulas.cuh>
#include <cuda_runtime.h>
#include <iostream>

__device__ double factorial(float n)
{
    // 处理负数和非法输入
    if (n < 0.0 || isnan(n)) {
        return 0.0;
    }

    // 预计算查表：0.0到11.5的阶乘值
    static const double factorial_table[24] = {
        /* 0.0! */ 1.0,
        /* 0.5! */ 0.886226925452758, // sqrt(pi)/2
        /* 1.0! */ 1.0,
        /* 1.5! */ 1.329340388179137, // 3*sqrt(pi)/4
        /* 2.0! */ 2.0,
        /* 2.5! */ 3.323350970447842, // 15*sqrt(pi)/8
        /* 3.0! */ 6.0,
        /* 3.5! */ 11.63172839656745, // 105*sqrt(pi)/16
        /* 4.0! */ 24.0,
        /* 4.5! */ 52.34277778455352, // 945*sqrt(pi)/32
        /* 5.0! */ 120.0,
        /* 5.5! */ 287.8852778150444, // 10395*sqrt(pi)/64
        /* 6.0! */ 720.0,
        /* 6.5! */ 1871.254305797788, // 135135*sqrt(pi)/128
        /* 7.0! */ 5040.0,
        /* 7.5! */ 14034.40729348341, // 2027025*sqrt(pi)/256
        /* 8.0! */ 40320.0,
        /* 8.5! */ 119292.461994609, // 34459425*sqrt(pi)/512
        /* 9.0! */ 362880.0,
        /* 9.5! */ 1133278.388948785, // 654729075*sqrt(pi)/1024
        /* 10.0! */ 3628800.0,
        /* 10.5! */ 11899423.0839622, // 13749310575*sqrt(pi)/2048
        /* 11.0! */ 39916800.0,
        /* 11.5! */ 136843365.9027724 // 316234143225*sqrt(pi)/4096
    };

    // 判断是否为整数
    double rounded_int = round(n);
    bool is_integer = (fabs(n - rounded_int) < 1e-10);

    // 判断是否为半整数
    double half_rounded = round(2.0 * n) / 2.0;
    bool is_half_integer = (!is_integer && fabs(n - half_rounded) < 1e-10);

    // 处理0-11.5范围内的值（查表法）
    if (n >= 0.0 && n <= 11.5) {
        // 整数情况
        if (is_integer) {
            int int_n = static_cast<int>(rounded_int);
            if (int_n >= 0 && int_n <= 11) {
                return factorial_table[2 * int_n];
            }
        }
        // 半整数情况
        else if (is_half_integer) {
            // 计算半整数索引：n = 2*(x-0.5) = 2x-1
            int n_index = static_cast<int>(round(2.0 * n - 1.0));
            if (n_index >= 0 && n_index <= 22) {
                return factorial_table[n_index + 1]; // 半整数在表中的奇数位置
            }
        }
    }

    // 对于12及以上的整数，使用斯特林近似
    if (is_integer) {
        int int_n = static_cast<int>(rounded_int);
        if (int_n >= 12) {
            // 斯特林公式: n! ≈ sqrt(2πn) * (n/e)^n * (1 + 1/(12n))
            double stirling =
                sqrt(2.0 * M_PI * int_n) * pow(int_n / M_E, int_n);
            // 添加修正项提高精度
            double correction =
                1.0 + 1.0 / (12.0 * int_n) + 1.0 / (288.0 * int_n * int_n);
            return stirling * correction;
        }
    }

    // 对于其他情况（如大于11.5的非整数或半整数），使用Gamma函数
    // 调用原始Gamma函数
    const double g = 7.0;
    const double lanczos_coeff[] = {
        0.99999999999980993,  676.5203681218851,     -1259.1392167224028,
        771.32342877765313,   -176.61502916214059,   12.507343278686905,
        -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7};

    double x = n - 1.0;
    double a = lanczos_coeff[0];
    double t = x + g + 0.5;

    for (int i = 1; i < 9; i++) {
        a += lanczos_coeff[i] / (x + i);
    }

    return sqrt(2 * M_PI) * pow(t, x + 0.5) * exp(-t) * a;
}

__device__ double ClebschGordan(int dim_j1, int m1_x2, int dim_j2, int m2_x2,
                                int dim_J, int M_x2)
{
    float j1 = (dim_j1 - 1) / 2.0f;
    float j2 = (dim_j2 - 1) / 2.0f;
    float J = (dim_J - 1) / 2.0f;
    float m1 = m1_x2 / 2.0f;
    float m2 = m2_x2 / 2.0f;
    float M = M_x2 / 2.0f;

    // 基本检查
    if (fabs(M - (m1 + m2)) > 1e-10)
        return 0.0;
    if (J < fabs(j1 - j2) || J > j1 + j2)
        return 0.0;
    if (fabs(m1) > j1 || fabs(m2) > j2 || fabs(M) > J)
        return 0.0;

    double term1 =
        sqrt((2.0 * J + 1.0) * factorial(j1 + j2 - J) * factorial(j1 - j2 + J) *
             factorial(-j1 + j2 + J) / factorial(j1 + j2 + J + 1.0));

    double term2 =
        sqrt(factorial(J + M) * factorial(J - M) * factorial(j1 - m1) *
             factorial(j1 + m1) * factorial(j2 - m2) * factorial(j2 + m2));

    // 求和的界限
    int kmin = (int)ceil(fmax(0.0, fmax(j2 - J - m1, j1 - J + m2)));
    int kmax = (int)floor(fmin(j1 + j2 - J, fmin(j1 - m1, j2 + m2)));

    double sum = 0.0;
    for (int k = kmin; k <= kmax; k++) {
        double denominator = factorial(k) * factorial(j1 + j2 - J - k) *
                             factorial(j1 - m1 - k) * factorial(j2 + m2 - k) *
                             factorial(J - j2 + m1 + k) *
                             factorial(J - j1 - m2 + k);

        if (fabs(denominator) > 1e-15) {
            double sign = (k % 2 == 0) ? 1.0 : -1.0;
            sum += sign / denominator;
        }
    }

    return term1 * term2 * sum;
}

__device__ double associated_legendre_poly(int l, int m, double x)
{
    if (l < 0 || m < 0 || m > l)
        return 0.0;

    if (m == 0) {
        if (l == 0)
            return 1.0;
        if (l == 1)
            return x;
        if (l == 2)
            return 0.5 * (3.0 * x * x - 1.0);
        if (l == 3)
            return 0.5 * (5.0 * x * x * x - 3.0 * x);

        double P_prev2 = 1.0;
        double P_prev1 = x;
        double P_current = 0.0;

        for (int n = 2; n <= l; ++n) {
            P_current =
                ((2.0 * n - 1.0) * x * P_prev1 - (n - 1.0) * P_prev2) / n;
            P_prev2 = P_prev1;
            P_prev1 = P_current;
        }
        return P_current;
    }

    double P_mm = 1.0;
    for (int i = 1; i <= m; ++i) {
        P_mm *= (2 * i - 1) * sqrt(1.0 - x * x);
    }
    P_mm *= pow(-1.0, m);

    if (l == m)
        return P_mm;

    double P_mp1_m = x * (2.0 * m + 1.0) * P_mm;
    if (l == m + 1)
        return P_mp1_m;

    double P_prev2 = P_mm;
    double P_prev1 = P_mp1_m;
    double P_current = 0.0;

    for (int n = m + 2; n <= l; ++n) {
        P_current =
            ((2.0 * n - 1.0) * x * P_prev1 - (n + m - 1.0) * P_prev2) / (n - m);
        P_prev2 = P_prev1;
        P_prev1 = P_current;
    }

    return P_current;
}

__device__ thrust::complex<double> DFunc(int dim, int m1_x2, int m2_x2,
                                         double beta)
{
    const int i = (dim - 1 - m1_x2) / 2;
    const int j = (dim - 1 - m2_x2) / 2;
    SLDFuncTerm terms[SL_DFUNC_MAX_TERMS];
    const int n = sl_dfunc_terms(dim, i, j, terms, SL_DFUNC_MAX_TERMS);
    if (n <= 0) return thrust::complex<double>(0.0, 0.0);
    const double cos_half = cos(beta / 2.0);
    const double sin_half = sin(beta / 2.0);
    thrust::complex<double> sum(0.0, 0.0);
    for (int t = 0; t < n; ++t) {
        const double cos_term = pow(cos_half, terms[t].a);
        const double sin_term = pow(sin_half, terms[t].b);
        sum += terms[t].coeff * cos_term * sin_term;
    }
    return sum;
}

__device__ thrust::complex<double> wignerD_element(int dim, int m1_x2,
                                                   int m2_x2, double alpha,
                                                   double beta, double gamma)
{
    thrust::complex<double> d_val = DFunc(dim, m1_x2, m2_x2, beta);

    float m1 = (m1_x2) / 2.0f;
    float m2 = (m2_x2) / 2.0f;
    return thrust::exp(thrust::complex<double>(0.0, m1 * alpha)) * d_val *
           thrust::exp(thrust::complex<double>(0.0, m2 * gamma));
}

__device__ void MassiveTrans(thrust::complex<double> *trans, LorentzVector p,
                             LorentzVector q, int dim,
                             thrust::complex<double> *shared_buf)
{
    int matrix_size = dim * dim;

    // 初始化变换矩阵为单位矩阵
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            trans[i * dim + j] = (i == j) ? thrust::complex<double>(1.0, 0.0)
                                          : thrust::complex<double>(0.0, 0.0);
        }
    }

    double Pp = p.P();
    double Pq = q.P();

    double hat_x = p.Py * q.Pz - p.Pz * q.Py;
    double hat_y = p.Pz * q.Px - p.Px * q.Pz;
    double hat_z = p.Px * q.Py - p.Py * q.Px;

    if (fabs(hat_x) < 1e-10 && fabs(hat_y) < 1e-10 && fabs(hat_z) < 1e-10) {
        return;
    }

    double m1 = p.M();
    double gamma1 = p.E / m1;
    double m2 = q.M();
    double gamma2 = q.E / m2;

    double cos_angle =
        (p.Px * q.Px + p.Py * q.Py + p.Pz * q.Pz) / (-1.0 * Pp * Pq);
    double sin_angle = sqrt(1 - cos_angle * cos_angle);

    double norm = sqrt(hat_x * hat_x + hat_y * hat_y + hat_z * hat_z);
    double nhat_x = hat_x / norm;
    double nhat_y = hat_y / norm;
    double nhat_z = hat_z / norm;

    double theta = acos(nhat_z);
    double phi = atan2(nhat_y, nhat_x);

    double numerator = sin_angle * sqrt((gamma1 - 1.0) * (gamma2 - 1.0));
    double denominator = sqrt((gamma1 + 1.0) * (gamma2 + 1.0)) +
                         cos_angle * sqrt((gamma1 - 1.0) * (gamma2 - 1.0));
    double psi = 2.0 * atan2(numerator, denominator);

    // 使用共享内存存储中间矩阵
    thrust::complex<double> *wd1 = shared_buf;
    thrust::complex<double> *wd2 = wd1 + matrix_size;

    // 计算Wigner D矩阵元素
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            int m1_x2 = dim - 1 - 2 * i;
            int m2_x2 = dim - 1 - 2 * j;
            wd1[i * dim + j] =
                wignerD_element(dim, m1_x2, m2_x2, -phi, -theta, -psi);
            wd2[i * dim + j] =
                wignerD_element(dim, m1_x2, m2_x2, 0.0, theta, phi);
        }
    }

    // 矩阵乘法：trans = wd1 * wd2
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            thrust::complex<double> sum(0.0, 0.0);
            for (int k = 0; k < dim; k++) {
                sum += wd1[i * dim + k] * wd2[k * dim + j];
            }
            trans[i * dim + j] = sum;
        }
    }
}

// MasslessTrans: Lorentz transformation for massless particles
// Computes DFunc[s, 0, 0, -(psi1+psi2)] where psi1, psi2 are spinor phases
// P = total 4-momentum, p = particle 4-momentum, dim = 2s+1
__device__ void MasslessTrans(thrust::complex<double>* trans, LorentzVector P,
    LorentzVector p, int dim,
    thrust::complex<double>* shared_buf)
{
    // int matrix_size = dim * dim;

    // Initialize to identity
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            trans[i * dim + j] = (i == j) ? thrust::complex<double>(1.0, 0.0)
                : thrust::complex<double>(0.0, 0.0);
        }
    }

    double P_mag = P.P();
    if (P_mag < 1e-10) return;

    double p_mag = p.P();
    if (p_mag < 1e-10) return;

    // n1 = -P_vec / |P|
    double n1_x = -P.Px / P_mag;
    double n1_y = -P.Py / P_mag;
    double n1_z = -P.Pz / P_mag;

    // n2 = p_vec / |p|
    double n2_x = p.Px / p_mag;
    double n2_y = p.Py / p_mag;
    double n2_z = p.Pz / p_mag;

    double beta1 = P_mag / P.E;
    double gamma1 = 1.0 / sqrt(1.0 - beta1 * beta1);
    double sh1 = sqrt((gamma1 - 1.0) / 2.0);
    double ch1 = sqrt((gamma1 + 1.0) / 2.0);

    double n1_dot_n2 = n1_x * n2_x + n1_y * n2_y + n1_z * n2_z;
    double cross_z = n1_x * n2_y - n1_y * n2_x;

    double x12 = sh1 * (n1_dot_n2 - n1_z) + ch1 * (1.0 - n2_z);
    double y12 = sh1 * cross_z;
    double x22 = sh1 * (n1_dot_n2 + n1_z) + ch1 * (1.0 + n2_z);
    double y22 = -y12;

    double psi1 = atan2(y12, x12);
    double psi2 = atan2(y22, x22);
    double total_psi = -(psi1 + psi2);

    // DFunc[s, 0, 0, total_psi] = diagonal matrix: exp(i * m2 * total_psi) * delta_{m1,m2}
    for (int i = 0; i < dim; i++) {
        float m2 = (dim - 1 - 2 * i) / 2.0f;
        trans[i * dim + i] = thrust::complex<double>(cos(m2 * total_psi),
            sin(m2 * total_psi));
    }
}

// Left-multiply matrix 'mat' by DFunc(alpha, beta, gamma): mat = D * mat
// shared_buf needs 2 * dim * dim elements
__device__ void multiplyDFuncLeft(thrust::complex<double>* mat, int dim,
    double alpha, double beta, double gamma,
    thrust::complex<double>* shared_buf)
{
    int matrix_size = dim * dim;
    thrust::complex<double>* dmat = shared_buf;
    thrust::complex<double>* temp = dmat + matrix_size;

    // Compute DFunc matrix
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            int m1_x2 = dim - 1 - 2 * i;
            int m2_x2 = dim - 1 - 2 * j;
            dmat[i * dim + j] =
                wignerD_element(dim, m1_x2, m2_x2, alpha, beta, gamma);
        }
    }

    // temp = dmat * mat
    for (int i = 0; i < dim; i++) {
        for (int j = 0; j < dim; j++) {
            thrust::complex<double> sum(0.0, 0.0);
            for (int k = 0; k < dim; k++) {
                sum += dmat[i * dim + k] * mat[k * dim + j];
            }
            temp[i * dim + j] = sum;
        }
    }

    // Copy back to mat
    for (int i = 0; i < matrix_size; i++) {
        mat[i] = temp[i];
    }
}
