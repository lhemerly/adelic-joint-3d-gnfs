#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
#include <openssl/bn.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

static const int MAX_PRIMES_2000 = 303;
static const int NUM_SIEVE_PRIMES = 30;
static const int RHO_TABLE_N = 4001;
static const double RHO_STEP = 0.005;
static const int MURPHY_K = 200;
static const double B1_LOG = 20.818576363848; // ln(1.1e9)
static const double B2_LOG = 19.113827924512; // ln(2.0e8)
static const double SIEVE_AREA = 2.362e18;
// Exact half-ellipse (y > 0) radius^2 = 2 * Area / pi (matches CADO-NFS & Murphy thesis)
static const double HALF_ELLIPSE_R2 = 2.0 * SIEVE_AREA / 3.14159265358979323846;
static const double GAMMA_JOINT = 1.15;

static int h_primes_2000[MAX_PRIMES_2000];
static int h_n_primes_2000 = 0;
static double h_rho_table[RHO_TABLE_N];
static double h_alpha_G = 0.0;

__constant__ double d_rho_table[RHO_TABLE_N];
__constant__ int d_primes_2000[MAX_PRIMES_2000];
__constant__ double d_alpha_G;

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static void init_tables() {
    h_n_primes_2000 = 0;
    h_alpha_G = 0.0;
    for (int n = 2; n <= 2000; n++) {
        bool ok = true;
        for (int d = 2; d * d <= n; d++) if (n % d == 0) { ok = false; break; }
        if (ok) {
            h_primes_2000[h_n_primes_2000++] = n;
            double p = (double)n;
            h_alpha_G += (1.0 / (p - 1.0) - p / (p * p - 1.0)) * log(p);
        }
    }
    const int M = (int)round(1.0 / RHO_STEP);
    for (int i = 0; i < RHO_TABLE_N; i++) {
        double u = i * RHO_STEP;
        if (u <= 1.0) h_rho_table[i] = 1.0;
        else if (u <= 2.0) h_rho_table[i] = 1.0 - log(u);
        else {
            double s = 0.5 * h_rho_table[i - M];
            for (int k = i - M + 1; k < i; k++) s += h_rho_table[k];
            h_rho_table[i] = (RHO_STEP * s) / (u - 0.5 * RHO_STEP);
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(d_rho_table, h_rho_table, sizeof(h_rho_table)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_primes_2000, h_primes_2000, sizeof(h_primes_2000)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_alpha_G, &h_alpha_G, sizeof(double)));
}

__host__ __device__ static inline double rho_eval(double u, const double* tab) {
    if (u <= 1.0) return 1.0;
    if (u >= 20.0) return 0.0;
    double pos = u / RHO_STEP;
    int idx = (int)pos;
    if (idx >= RHO_TABLE_N - 1) return tab[RHO_TABLE_N - 1];
    double frac = pos - idx;
    return tab[idx] * (1.0 - frac) + tab[idx + 1] * frac;
}

__host__ __device__ static inline double bai_log_l2_d6(const double c[7], double s) {
    double is = 1.0 / s;
    double b0 = c[0] * (is * is * is);
    double b1 = c[1] * (is * is);
    double b2 = c[2] * is;
    double b3 = c[3];
    double b4 = c[4] * s;
    double b5 = c[5] * (s * s);
    double b6 = c[6] * (s * s * s);
    double val = 231.0*b0*b0 + 42.0*b0*b2 + 14.0*b0*b4 + 10.0*b0*b6
               + 21.0*b1*b1  + 14.0*b1*b3 + 10.0*b1*b5
               + 7.0*b2*b2   + 10.0*b2*b4 + 14.0*b2*b6
               + 5.0*b3*b3   + 14.0*b3*b5
               + 7.0*b4*b4   + 42.0*b4*b6
               + 21.0*b5*b5  + 231.0*b6*b6;
    return 0.5 * log(val * (3.14159265358979323846 / 7168.0) + 1e-300);
}

__host__ __device__ static inline double optimal_skew_bai(const double c[7]) {
    double best_ls = 0.0, best_v = 1e300;
    for (int k = 0; k <= 44; k++) {
        double ls = 0.5 * k; // 0.0 to 22.0 (s from 1 to 3.6e9)
        double v = bai_log_l2_d6(c, exp(ls));
        if (v < best_v) { best_v = v; best_ls = ls; }
    }
    double lo = fmax(0.0, best_ls - 1.0);
    double hi = best_ls + 1.0;
    const double gr = 0.6180339887498949;
    double x1 = hi - gr * (hi - lo);
    double x2 = lo + gr * (hi - lo);
    double f1 = bai_log_l2_d6(c, exp(x1));
    double f2 = bai_log_l2_d6(c, exp(x2));
    for (int it = 0; it < 32; it++) {
        if (f1 < f2) {
            hi = x2; x2 = x1; f2 = f1;
            x1 = hi - gr * (hi - lo);
            f1 = bai_log_l2_d6(c, exp(x1));
        } else {
            lo = x1; x1 = x2; f1 = f2;
            x2 = lo + gr * (hi - lo);
            f2 = bai_log_l2_d6(c, exp(x2));
        }
    }
    return exp(0.5 * (lo + hi));
}

struct Poly6 {
    const char* name;
    BIGNUM* a[7];
    BIGNUM* c0;
    BIGNUM* c1;
    double af[7];
    double c0f, c1f, s0, log_l2;
    int a_mod_p[MAX_PRIMES_2000][7];
    int c0_mod_p[MAX_PRIMES_2000];
    int c1_mod_p[MAX_PRIMES_2000];
    int a_mod_p2[5][7];
    int c0_mod_p2[5];
    int c1_mod_p2[5];
};

static double bn_to_double(const BIGNUM* bn) {
    char* s = BN_bn2dec(bn);
    double v = strtod(s, NULL);
    OPENSSL_free(s);
    return v;
}

static int bn_mod_int(const BIGNUM* bn, int m) {
    BN_ULONG rem = BN_mod_word(bn, (BN_ULONG)m);
    int r = (int)rem;
    if (BN_is_negative(bn) && r != 0) r = m - r;
    return r;
}

static void load_poly_str(Poly6* P, const char* name, const char* c_str[7], const char* m1_str, const char* m2_str) {
    P->name = name;
    P->c0 = NULL; BN_dec2bn(&P->c0, m1_str);
    P->c1 = NULL; BN_dec2bn(&P->c1, m2_str);
    for (int i = 0; i <= 6; i++) {
        P->a[i] = NULL; BN_dec2bn(&P->a[i], c_str[i]);
        P->af[i] = bn_to_double(P->a[i]);
    }
    P->c0f = bn_to_double(P->c0);
    P->c1f = bn_to_double(P->c1);
    P->s0 = optimal_skew_bai(P->af);
    P->log_l2 = bai_log_l2_d6(P->af, P->s0);
    for (int pi = 0; pi < h_n_primes_2000; pi++) {
        int pr = h_primes_2000[pi];
        for (int i = 0; i <= 6; i++) P->a_mod_p[pi][i] = bn_mod_int(P->a[i], pr);
        P->c0_mod_p[pi] = bn_mod_int(P->c0, pr);
        P->c1_mod_p[pi] = bn_mod_int(P->c1, pr);
    }
    int small_p[5] = {2, 3, 5, 7, 11};
    for (int j = 0; j < 5; j++) {
        int p2 = small_p[j] * small_p[j];
        for (int i = 0; i <= 6; i++) P->a_mod_p2[j][i] = bn_mod_int(P->a[i], p2);
        P->c0_mod_p2[j] = bn_mod_int(P->c0, p2);
        P->c1_mod_p2[j] = bn_mod_int(P->c1, p2);
    }
}

static inline int norm_mod(int64_t x, int m) {
    int r = (int)(x % m);
    return (r < 0) ? r + m : r;
}

static int mod_inv(int a, int p) {
    int t = 0, nt = 1, r = p, nr = (a % p + p) % p;
    while (nr != 0) { int q = r / nr; int tmp = t; t = nt; nt = tmp - q * nt; tmp = r; r = nr; nr = tmp - q * nr; }
    return (t < 0) ? t + p : t;
}

static double cpu_exact_alpha(const Poly6* P, int64_t u, int64_t v, int64_t w) {
    double alpha = 0.0;
    for (int j = 0; j < 5; j++) {
        int p = h_primes_2000[j], p2 = p * p;
        int c0 = P->c0_mod_p2[j], c1 = P->c1_mod_p2[j];
        int um = norm_mod(u, p2), vm = norm_mod(v, p2), wm = norm_mod(w, p2);
        int ar[7];
        for (int i = 0; i <= 6; i++) ar[i] = P->a_mod_p2[j][i];
        ar[0] = norm_mod(ar[0] - (int64_t)um * c0, p2);
        ar[1] = norm_mod(ar[1] + (int64_t)um * c1 - (int64_t)vm * c0, p2);
        ar[2] = norm_mod(ar[2] + (int64_t)vm * c1 - (int64_t)wm * c0, p2);
        ar[3] = norm_mod(ar[3] + (int64_t)wm * c1, p2);
        int n1 = 0, n2 = 0;
        for (int r = 0; r < p2; r++) {
            int val = ar[6];
            for (int k = 5; k >= 0; k--) val = (val * r + ar[k]) % p2;
            if (val % p == 0) { n1++; if (val == 0) n2++; }
        }
        for (int k = 0; k < p; k++) {
            int val = (ar[6] + ar[5] * (k * p)) % p2;
            if (val % p == 0) { n1++; if (val == 0) n2++; }
        }
        double ev = ((double)n1 + (double)n2 * ((double)p / (double)(p - 1))) / (double)(p * (p + 1));
        alpha += (1.0 / (double)(p - 1) - ev) * log((double)p);
    }
    for (int pi = 5; pi < h_n_primes_2000; pi++) {
        int p = h_primes_2000[pi];
        int c0 = P->c0_mod_p[pi], c1 = P->c1_mod_p[pi];
        int um = norm_mod(u, p), vm = norm_mod(v, p), wm = norm_mod(w, p);
        int ar[7];
        for (int i = 0; i <= 6; i++) ar[i] = P->a_mod_p[pi][i];
        ar[0] = norm_mod(ar[0] - (int64_t)um * c0, p);
        ar[1] = norm_mod(ar[1] + (int64_t)um * c1 - (int64_t)vm * c0, p);
        ar[2] = norm_mod(ar[2] + (int64_t)vm * c1 - (int64_t)wm * c0, p);
        ar[3] = norm_mod(ar[3] + (int64_t)wm * c1, p);
        int roots = (ar[6] == 0) ? 1 : 0;
        for (int r = 0; r < p; r++) {
            int val = ar[6];
            for (int k = 5; k >= 0; k--) val = (val * r + ar[k]) % p;
            if (val == 0) roots++;
        }
        double ev = (double)roots * (double)p / ((double)p * p - 1.0);
        alpha += (1.0 / (double)(p - 1) - ev) * log((double)p);
    }
    return alpha;
}

static double cpu_exact_murphy_e(const Poly6* P, int64_t u, int64_t v, int64_t w,
                                 double* out_alpha = nullptr, double* out_l2 = nullptr, double* out_s = nullptr) {
    double ar[7];
    for (int i = 0; i <= 6; i++) ar[i] = P->af[i];
    ar[0] -= (double)u * P->c0f;
    ar[1] += (double)u * P->c1f - (double)v * P->c0f;
    ar[2] += (double)v * P->c1f - (double)w * P->c0f;
    ar[3] += (double)w * P->c1f;
    double alpha = cpu_exact_alpha(P, u, v, w);
    double s = optimal_skew_bai(ar);
    if (out_alpha) *out_alpha = alpha;
    if (out_l2) *out_l2 = bai_log_l2_d6(ar, s);
    if (out_s) *out_s = s;
    double sx = sqrt(HALF_ELLIPSE_R2 * s);
    double sy = sqrt(HALF_ELLIPSE_R2 / s);
    double sum = 0.0;
    for (int k = 0; k < MURPHY_K; k++) {
        double th = (M_PI * (k + 0.5)) / (double)MURPHY_K;
        double x = sx * cos(th), y = sy * sin(th);
        double fv = 0.0, yp = 1.0;
        double xp[7]; xp[0] = 1.0;
        for (int i = 1; i <= 6; i++) xp[i] = xp[i - 1] * x;
        for (int i = 6; i >= 0; i--) { fv += ar[i] * xp[i] * yp; yp *= y; }
        double gv = P->c1f * x - P->c0f * y;
        double uf = (log(fabs(fv) + 1.0) + alpha) / B1_LOG;
        double ug = (log(fabs(gv) + 1.0) + h_alpha_G) / B2_LOG;
        sum += rho_eval(uf, h_rho_table) * rho_eval(ug, h_rho_table);
    }
    return sum / (double)MURPHY_K;
}

struct SliceWinner { float score; int32_t u; int32_t v; int32_t w; };

struct GpuPolyData {
    float af_norm[7];
    float c0_norm, c1_norm;
    float log_scale;
    float skews[8];
    int n_skews;
    double af64[7];
    double c0_64, c1_64;
    int a_mod_p2[5][7];
    int c0_mod_p2[5];
    int c1_mod_p2[5];
    int a_mod_p[MAX_PRIMES_2000][7];
    int c0_mod_p[MAX_PRIMES_2000];
    int c1_mod_p[MAX_PRIMES_2000];
    int sieve_p[NUM_SIEVE_PRIMES];
    int sieve_invP[NUM_SIEVE_PRIMES];
    int sieve_w_fixed[NUM_SIEVE_PRIMES];
    int base_u[NUM_SIEVE_PRIMES][131];
};

__global__ void adelic_sieve_kernel(const GpuPolyData* __restrict__ D,
                                    int n_v, int n_w, int v_half, int w_half,
                                    SliceWinner* __restrict__ out) {
    const int tid = threadIdx.x;
    const int iv = blockIdx.x;
    const int iw = blockIdx.y;
    const int v = iv - v_half;
    const int w = iw - w_half;
    const int KU = 16;
    const int SLOTS = 33;

    __shared__ int s_sieve[SLOTS];
    __shared__ float s_val4[4], s_val9[9];
    __shared__ int s_ucrt;
    __shared__ float s_alock;
    __shared__ float s_best_sc[33];
    __shared__ int s_best_u[33];

    if (tid < SLOTS) s_sieve[tid] = 0;

    if (tid < 13) {
        int j = (tid < 4) ? 0 : 1;
        int u_try = (tid < 4) ? tid : (tid - 4);
        int p = (j == 0) ? 2 : 3;
        int p2 = p * p;
        int c0 = D->c0_mod_p2[j], c1 = D->c1_mod_p2[j];
        int vm = ((v % p2) + p2) % p2;
        int wm = ((w % p2) + p2) % p2;
        int ar[7];
        #pragma unroll
        for (int i = 0; i <= 6; i++) ar[i] = D->a_mod_p2[j][i];
        ar[0] = ((ar[0] - u_try * c0) % p2 + p2) % p2;
        ar[1] = ((ar[1] + u_try * c1 - vm * c0) % p2 + p2) % p2;
        ar[2] = ((ar[2] + vm * c1 - wm * c0) % p2 + p2) % p2;
        ar[3] = ((ar[3] + wm * c1) % p2 + p2) % p2;
        int n1 = 0, n2 = 0;
        for (int r = 0; r < p2; r++) {
            int val = ar[6];
            #pragma unroll
            for (int k = 5; k >= 0; k--) val = (val * r + ar[k]) % p2;
            if (val % p == 0) { n1++; if (val == 0) n2++; }
        }
        for (int k = 0; k < p; k++) {
            int val = (ar[6] + ar[5] * (k * p)) % p2;
            if (val % p == 0) { n1++; if (val == 0) n2++; }
        }
        float ev = ((float)n1 + (float)n2 * ((float)p / (float)(p - 1))) / (float)(p * (p + 1));
        float a_p = (1.0f / (float)(p - 1) - ev) * logf((float)p);
        if (j == 0) s_val4[u_try] = a_p; else s_val9[u_try] = a_p;
    }
    __syncthreads();

    if (tid == 0) {
        int u4 = 0, u9 = 0;
        for (int i = 1; i < 4; i++) if (s_val4[i] < s_val4[u4]) u4 = i;
        for (int i = 1; i < 9; i++) if (s_val9[i] < s_val9[u9]) u9 = i;
        int uc = (9 * u4 + 28 * u9) % 36;
        if (uc > 18) uc -= 36;
        s_ucrt = uc;
        s_alock = s_val4[u4] + s_val9[u9];
    }
    __syncthreads();

    const int ucrt = s_ucrt;
    for (int pi = tid; pi < NUM_SIEVE_PRIMES; pi += blockDim.x) {
        int p = D->sieve_p[pi];
        int invP = D->sieve_invP[pi];
        int wf = D->sieve_w_fixed[pi];
        int vm = ((v % p) + p) % p;
        int wm = ((w % p) + p) % p;
        int uc_m = ((ucrt % p) + p) % p;
        for (int r = 0; r < p; r++) {
            int bu = D->base_u[pi][r];
            if (bu < 0) continue;
            int r2 = (r * r) % p;
            int u_req = (bu - (vm * r + wm * r2)) % p;
            if (u_req < 0) u_req += p;
            int diff = u_req - uc_m;
            if (diff < 0) diff += p;
            int k0 = (diff * invP) % p;
            int idx = (k0 + KU) % p;
            for (; idx < SLOTS; idx += p) atomicAdd(&s_sieve[idx], -wf);
        }
    }
    __syncthreads();

    if (tid < SLOTS) {
        int ku = tid - KU;
        int u = ucrt + ku * 36;
        float a[7];
        #pragma unroll
        for (int i = 0; i <= 6; i++) a[i] = D->af_norm[i];
        float uf = (float)u, vf = (float)v, wf_f = (float)w;
        a[0] -= uf * D->c0_norm;
        a[1] += uf * D->c1_norm - vf * D->c0_norm;
        a[2] += vf * D->c1_norm - wf_f * D->c0_norm;
        a[3] += wf_f * D->c1_norm;

        float best_log_l2 = 1e30f;
        int ns = D->n_skews;
        for (int si = 0; si < ns; si++) {
            float s = D->skews[si];
            float is = 1.0f / s;
            float b0 = a[0] * (is * is * is);
            float b1 = a[1] * (is * is);
            float b2 = a[2] * is;
            float b3 = a[3];
            float b4 = a[4] * s;
            float b5 = a[5] * (s * s);
            float b6 = a[6] * (s * s * s);
            float val = 231.0f*b0*b0 + 42.0f*b0*b2 + 14.0f*b0*b4 + 10.0f*b0*b6
                      + 21.0f*b1*b1  + 14.0f*b1*b3 + 10.0f*b1*b5
                      + 7.0f*b2*b2   + 10.0f*b2*b4 + 14.0f*b2*b6
                      + 5.0f*b3*b3   + 14.0f*b3*b5
                      + 7.0f*b4*b4   + 42.0f*b4*b6
                      + 21.0f*b5*b5  + 231.0f*b6*b6;
            float ll2 = 0.5f * logf(val * 4.3827564e-4f + 1e-38f) + D->log_scale;
            if (ll2 < best_log_l2) best_log_l2 = ll2;
        }
        float alpha_est = s_alock + (float)s_sieve[tid] * (1.0f / 65536.0f);
        s_best_sc[tid] = best_log_l2 + (float)GAMMA_JOINT * alpha_est;
        s_best_u[tid] = u;
    }
    __syncthreads();

    if (tid == 0) {
        int best_i = 0;
        for (int i = 1; i < SLOTS; i++) if (s_best_sc[i] < s_best_sc[best_i]) best_i = i;
        out[iw * n_v + iv] = {s_best_sc[best_i], s_best_u[best_i], v, w};
    }
}

__global__ void murphy_e_rescore_kernel(const GpuPolyData* __restrict__ D,
                                        const SliceWinner* __restrict__ finalists,
                                        int n_finalists,
                                        double* __restrict__ out_E) {
    const int fid = blockIdx.x;
    const int tid = threadIdx.x;
    if (fid >= n_finalists) return;

    const int64_t u = finalists[fid].u;
    const int64_t v = finalists[fid].v;
    const int64_t w = finalists[fid].w;

    __shared__ double s_red[128];
    __shared__ double s_alpha;
    __shared__ double s_opt_s;
    __shared__ double s_ar[7];

    double local_alpha = 0.0;
    for (int pi = tid; pi < MAX_PRIMES_2000; pi += blockDim.x) {
        int p = d_primes_2000[pi];
        if (pi < 5) {
            int p2 = p * p;
            int c0 = D->c0_mod_p2[pi], c1 = D->c1_mod_p2[pi];
            int um = (int)((u % p2 + p2) % p2);
            int vm = (int)((v % p2 + p2) % p2);
            int wm = (int)((w % p2 + p2) % p2);
            int ar[7];
            #pragma unroll
            for (int i = 0; i <= 6; i++) ar[i] = D->a_mod_p2[pi][i];
            ar[0] = (int)(((int64_t)ar[0] - (int64_t)um * c0) % p2 + p2) % p2;
            ar[1] = (int)(((int64_t)ar[1] + (int64_t)um * c1 - (int64_t)vm * c0) % p2 + p2) % p2;
            ar[2] = (int)(((int64_t)ar[2] + (int64_t)vm * c1 - (int64_t)wm * c0) % p2 + p2) % p2;
            ar[3] = (int)(((int64_t)ar[3] + (int64_t)wm * c1) % p2 + p2) % p2;
            int n1 = 0, n2 = 0;
            for (int r = 0; r < p2; r++) {
                int val = ar[6];
                #pragma unroll
                for (int k = 5; k >= 0; k--) val = (val * r + ar[k]) % p2;
                if (val % p == 0) { n1++; if (val == 0) n2++; }
            }
            for (int k = 0; k < p; k++) {
                int val = (ar[6] + ar[5] * (k * p)) % p2;
                if (val % p == 0) { n1++; if (val == 0) n2++; }
            }
            double ev = ((double)n1 + (double)n2 * ((double)p / (double)(p - 1))) / (double)(p * (p + 1));
            local_alpha += (1.0 / (double)(p - 1) - ev) * log((double)p);
        } else {
            int c0 = D->c0_mod_p[pi], c1 = D->c1_mod_p[pi];
            int um = (int)((u % p + p) % p);
            int vm = (int)((v % p + p) % p);
            int wm = (int)((w % p + p) % p);
            int ar[7];
            #pragma unroll
            for (int i = 0; i <= 6; i++) ar[i] = D->a_mod_p[pi][i];
            ar[0] = (int)(((int64_t)ar[0] - (int64_t)um * c0) % p + p) % p;
            ar[1] = (int)(((int64_t)ar[1] + (int64_t)um * c1 - (int64_t)vm * c0) % p + p) % p;
            ar[2] = (int)(((int64_t)ar[2] + (int64_t)vm * c1 - (int64_t)wm * c0) % p + p) % p;
            ar[3] = (int)(((int64_t)ar[3] + (int64_t)wm * c1) % p + p) % p;
            int roots = (ar[6] == 0) ? 1 : 0;
            for (int r = 0; r < p; r++) {
                int val = ar[6];
                #pragma unroll
                for (int k = 5; k >= 0; k--) val = (val * r + ar[k]) % p;
                if (val == 0) roots++;
            }
            double ev = (double)roots * (double)p / ((double)p * p - 1.0);
            local_alpha += (1.0 / (double)(p - 1) - ev) * log((double)p);
        }
    }
    s_red[tid] = local_alpha;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }

    if (tid == 0) {
        s_alpha = s_red[0];
        for (int i = 0; i <= 6; i++) s_ar[i] = D->af64[i];
        s_ar[0] -= (double)u * D->c0_64;
        s_ar[1] += (double)u * D->c1_64 - (double)v * D->c0_64;
        s_ar[2] += (double)v * D->c1_64 - (double)w * D->c0_64;
        s_ar[3] += (double)w * D->c1_64;
        s_opt_s = optimal_skew_bai(s_ar);
    }
    __syncthreads();

    double sx = sqrt(HALF_ELLIPSE_R2 * s_opt_s);
    double sy = sqrt(HALF_ELLIPSE_R2 / s_opt_s);
    double local_e = 0.0;
    for (int k = tid; k < MURPHY_K; k += blockDim.x) {
        double th = (3.14159265358979323846 * (k + 0.5)) / (double)MURPHY_K;
        double x = sx * cos(th), y = sy * sin(th);
        double fv = 0.0, yp = 1.0;
        double xp[7]; xp[0] = 1.0;
        #pragma unroll
        for (int i = 1; i <= 6; i++) xp[i] = xp[i - 1] * x;
        #pragma unroll
        for (int i = 6; i >= 0; i--) { fv += s_ar[i] * xp[i] * yp; yp *= y; }
        double gv = D->c1_64 * x - D->c0_64 * y;
        double uf = (log(fabs(fv) + 1.0) + s_alpha) / B1_LOG;
        double ug = (log(fabs(gv) + 1.0) + d_alpha_G) / B2_LOG;
        local_e += rho_eval(uf, d_rho_table) * rho_eval(ug, d_rho_table);
    }
    s_red[tid] = local_e;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out_E[fid] = s_red[0] / (double)MURPHY_K;
}

static void run_seed(const Poly6* P, int n_skews, int n_v, int n_w, int top_k, const char* label) {
    double t_start = now_ms();
    GpuPolyData h_poly;
    double max_c = 1.0;
    for (int i = 0; i <= 6; i++) max_c = fmax(max_c, fabs(P->af[i]));
    max_c = fmax(max_c, fabs(P->c0f)); max_c = fmax(max_c, fabs(P->c1f));
    int exp2 = 0; frexp(max_c, &exp2);
    double inv_scale = ldexp(1.0, -exp2);
    h_poly.log_scale = (float)(exp2 * log(2.0));
    for (int i = 0; i <= 6; i++) { h_poly.af_norm[i] = (float)(P->af[i] * inv_scale); h_poly.af64[i] = P->af[i]; }
    h_poly.c0_norm = (float)(P->c0f * inv_scale);
    h_poly.c1_norm = (float)(P->c1f * inv_scale);
    h_poly.c0_64 = P->c0f; h_poly.c1_64 = P->c1f;
    h_poly.n_skews = n_skews;
    if (n_skews == 1) {
        h_poly.skews[0] = (float)P->s0;
    } else {
        float wide_s[8] = {(float)P->s0, 100.0f, 1e4f, 1e6f, 1e7f, 5e7f, 1.5e8f, 5e8f};
        for (int i = 0; i < 8; i++) h_poly.skews[i] = wide_s[i];
    }
    memcpy(h_poly.a_mod_p2, P->a_mod_p2, sizeof(h_poly.a_mod_p2));
    memcpy(h_poly.c0_mod_p2, P->c0_mod_p2, sizeof(h_poly.c0_mod_p2));
    memcpy(h_poly.c1_mod_p2, P->c1_mod_p2, sizeof(h_poly.c1_mod_p2));
    memcpy(h_poly.a_mod_p, P->a_mod_p, sizeof(h_poly.a_mod_p));
    memcpy(h_poly.c0_mod_p, P->c0_mod_p, sizeof(h_poly.c0_mod_p));
    memcpy(h_poly.c1_mod_p, P->c1_mod_p, sizeof(h_poly.c1_mod_p));
    for (int s = 0; s < NUM_SIEVE_PRIMES; s++) {
        int pi = s + 2, p = h_primes_2000[pi];
        h_poly.sieve_p[s] = p;
        h_poly.sieve_invP[s] = mod_inv(36, p);
        double w = log((double)p) * (double)p / ((double)p * p - 1.0);
        h_poly.sieve_w_fixed[s] = (int)round(w * 65536.0);
        int c0 = P->c0_mod_p[pi], c1 = P->c1_mod_p[pi];
        for (int r = 0; r < p; r++) {
            int gr = ((int64_t)c1 * r - c0) % p; if (gr < 0) gr += p;
            if (gr == 0) { h_poly.base_u[s][r] = -1; continue; }
            int fr = P->a_mod_p[pi][6];
            for (int k = 5; k >= 0; k--) fr = (fr * r + P->a_mod_p[pi][k]) % p;
            h_poly.base_u[s][r] = (int)((int64_t)(p - fr) * mod_inv(gr, p) % p);
        }
    }

    size_t n_slices = (size_t)n_v * n_w;
    GpuPolyData* d_poly = nullptr; SliceWinner *d_out = nullptr, *d_fin = nullptr; double* d_E = nullptr;
    CUDA_CHECK(cudaMalloc(&d_poly, sizeof(GpuPolyData)));
    CUDA_CHECK(cudaMalloc(&d_out, n_slices * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_fin, top_k * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_E, top_k * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_poly, &h_poly, sizeof(GpuPolyData), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1, ev2, ev3;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2)); CUDA_CHECK(cudaEventCreate(&ev3));

    dim3 grid(n_v, n_w);
    CUDA_CHECK(cudaEventRecord(ev0));
    adelic_sieve_kernel<<<grid, 128>>>(d_poly, n_v, n_w, n_v / 2, n_w / 2, d_out);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    std::vector<SliceWinner> h_out(n_slices);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n_slices * sizeof(SliceWinner), cudaMemcpyDeviceToHost));
    std::nth_element(h_out.begin(), h_out.begin() + top_k, h_out.end(),
                     [](const SliceWinner& a, const SliceWinner& b) { return a.score < b.score; });

    CUDA_CHECK(cudaMemcpy(d_fin, h_out.data(), top_k * sizeof(SliceWinner), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev2));
    murphy_e_rescore_kernel<<<top_k, 128>>>(d_poly, d_fin, top_k, d_E);
    CUDA_CHECK(cudaEventRecord(ev3));
    CUDA_CHECK(cudaEventSynchronize(ev3));

    std::vector<double> h_E(top_k);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_E, top_k * sizeof(double), cudaMemcpyDeviceToHost));

    int best_i = 0;
    for (int i = 1; i < top_k; i++) if (h_E[i] > h_E[best_i]) best_i = i;
    float ms_sieve = 0, ms_rescore = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms_sieve, ev0, ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_rescore, ev2, ev3));
    double tot_ms = now_ms() - t_start;

    double a_val = 0, l2_val = 0, s_val = 0;
    double cpu_E = cpu_exact_murphy_e(P, h_out[best_i].u, h_out[best_i].v, h_out[best_i].w, &a_val, &l2_val, &s_val);
    double rel_err = fabs(h_E[best_i] - cpu_E) / fmax(cpu_E, 1e-300);
    double cands = (double)n_slices * 33.0;
    printf("  %-28s | E=%.4e | logL2=%.2f alpha=%.2f s*=%.2e | (u=%d, v=%d, w=%d) | sieve=%.1fms gpuE=%.2fms tot=%.2fs (%.1fM c/s) | relErr=%.1e\n",
           label, h_E[best_i], l2_val, a_val, s_val,
           h_out[best_i].u, h_out[best_i].v, h_out[best_i].w,
           ms_sieve, ms_rescore, tot_ms / 1000.0, (cands / 1e6) / (ms_sieve / 1000.0), rel_err);

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev2)); CUDA_CHECK(cudaEventDestroy(ev3));
    CUDA_CHECK(cudaFree(d_poly)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_fin)); CUDA_CHECK(cudaFree(d_E));
}

int main() {
    init_tables();
    const char* pub_a768_c[7] = {
        "-9045161689950071726629005834738832965305854530",
        "377093715995883343269663077625960978403307",
        "94391058239630467884134336648314151",
        "-893188977600857037294644587163",
        "11030506237737074466307",
        "288664131841057800",
        "3258961776"
    };
    const char* raw_a768_c[7] = {
        "6518955908807555569064205871887548883",
        "2885249650190088598028888005645211453",
        "2834529958404715620819873213762675365",
        "7294790451575028477050464058865868764",
        "-297351230165464732635680",
        "241012074",
        "90526716"
    };
    const char* pub_b768_c[7] = {
        "-8118770924468304419104941835765577203531011465",
        "287725415794347943853989965924714064839458",
        "-81310927091457333751052543066797504",
        "-253187194308237186134406064742",
        "74850428174211171973801",
        "33946122310442580",
        "22604400"
    };
    const char* raw_b768_c[7] = {
        "11656834361594150492420981192388245365",
        "6869814166916783294989812412963427466",
        "-9781453412190401648933585496938223891",
        "-14265589093765299499016567124341772705",
        "-1408315672283641690514244",
        "-2418388",
        "1506960"
    };

    Poly6 pubA, rawA, pubB, rawB;
    load_poly_str(&pubA, "Pub A768", pub_a768_c, "15447766910976513671275672403785068626", "3653258925429788683931");
    load_poly_str(&rawA, "Raw A768", raw_a768_c, "15447766964908044471905887663199854537", "3653258925429788683931");
    load_poly_str(&pubB, "Pub B768", pub_b768_c, "30571132577927123601048744672398340686", "5924452599136152496277");
    load_poly_str(&rawB, "Raw B768", raw_b768_c, "30571134060766694419190738395978436148", "5924452599136152496277");

    printf("=== EXACT HALF-ELLIPSE CALIBRATION (2*Area/pi, B1=1.1e9, B2=2.0e8, Area=2.362e18) ===\n");
    double a1, l1, s1;
    double epA = cpu_exact_murphy_e(&pubA, 0, 0, 0, &a1, &l1, &s1);
    printf("  Published A768       : logL2=%.2f | alpha=%.2f | E=%.4e (paper 4.42e-13)\n", l1, a1, epA);
    double epB = cpu_exact_murphy_e(&pubB, 0, 0, 0, &a1, &l1, &s1);
    printf("  Published B768       : logL2=%.2f | alpha=%.2f | E=%.4e (paper 4.52e-13)\n", l1, a1, epB);
    double evB = cpu_exact_murphy_e(&rawB, -5, -1506, -496, &a1, &l1, &s1);
    printf("  Prior Vulkan B768    : (-5,-1506,-496) | alpha=%.2f | E=%.4e (CADO-NFS 2.8010e-14)\n\n", a1, evB);

    printf("=== RAW A768 FULL-GPU (Bounded CADO-NFS 9.19s: 2.8281e-14) ===\n");
    run_seed(&rawA, 8, 4096, 2048, 2048, "MultiSkew 4096x2048 (277M)");
    run_seed(&rawA, 8, 8192, 2048, 4096, "MultiSkew 8192x2048 (554M)");

    printf("\n=== RAW B768 FULL-GPU (Bounded CADO-NFS 18.80s: 3.0155e-14) ===\n");
    run_seed(&rawB, 8, 4096, 2048, 2048, "MultiSkew 4096x2048 (277M)");
    run_seed(&rawB, 8, 8192, 2048, 4096, "MultiSkew 8192x2048 (554M)");
    return 0;
}