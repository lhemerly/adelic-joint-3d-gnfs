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
static const int SIEVE_START_PI = 8;    // prime 23
static const int NUM_SIEVE_PRIMES = 88; // primes 23..503
static const int CHUNK_SLOTS = 1024;    // 1024 consecutive ku slots per chunk (4 KB shared mem)
static const int64_t P_U = 290990700LL; // 900 * 7 * 11 * 13 * 17 * 19
static const int64_t Q_CRT = 323323LL;

static const int RHO_TABLE_N = 6001;
static const double RHO_STEP = 0.005;
static const int MURPHY_K = 200;
static const double B1_LOG = 25.328436022934504;
static const double B2_LOG = 25.328436022934504;
static const double SIEVE_AREA = 1.0e18;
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
    if (u >= 30.0) return 0.0;
    double pos = u / RHO_STEP;
    int idx = (int)pos;
    if (idx >= RHO_TABLE_N - 1) return tab[RHO_TABLE_N - 1];
    double frac = pos - idx;
    return tab[idx] * (1.0 - frac) + tab[idx + 1] * frac;
}

__host__ __device__ static inline double bai_log_l2_d6(const double c[7], double s) {
    double is = 1.0 / s;
    double b[7];
    b[0] = c[0] * (is * is * is);
    b[1] = c[1] * (is * is);
    b[2] = c[2] * is;
    b[3] = c[3];
    b[4] = c[4] * s;
    b[5] = c[5] * (s * s);
    b[6] = c[6] * (s * s * s);
    double m = 1e-300;
    #pragma unroll
    for (int i = 0; i <= 6; i++) { double ab = fabs(b[i]); if (ab > m) m = ab; }
    double im = 1.0 / m;
    #pragma unroll
    for (int i = 0; i <= 6; i++) b[i] *= im;
    double val = 231.0*b[0]*b[0] + 42.0*b[0]*b[2] + 14.0*b[0]*b[4] + 10.0*b[0]*b[6]
               + 21.0*b[1]*b[1]  + 14.0*b[1]*b[3] + 10.0*b[1]*b[5]
               + 7.0*b[2]*b[2]   + 10.0*b[2]*b[4] + 14.0*b[2]*b[6]
               + 5.0*b[3]*b[3]   + 14.0*b[3]*b[5]
               + 7.0*b[4]*b[4]   + 42.0*b[4]*b[6]
               + 21.0*b[5]*b[5]  + 231.0*b[6]*b[6];
    return 0.5 * log(val * (3.14159265358979323846 / 7168.0) + 1e-300) + log(m);
}

__host__ __device__ static inline double optimal_skew_bai(const double c[7]) {
    double best_ls = 15.7, best_v = 1e300;
    for (int k = 0; k <= 44; k++) {
        double ls = 0.5 * k;
        double v = bai_log_l2_d6(c, exp(ls));
        if (v < best_v) { best_v = v; best_ls = ls; }
    }
    double lo = fmax(0.0, best_ls - 1.0), hi = best_ls + 1.0;
    const double gr = 0.6180339887498949;
    double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
    double f1 = bai_log_l2_d6(c, exp(x1)), f2 = bai_log_l2_d6(c, exp(x2));
    for (int it = 0; it < 32; it++) {
        if (f1 < f2) { hi = x2; x2 = x1; f2 = f1; x1 = hi - gr * (hi - lo); f1 = bai_log_l2_d6(c, exp(x1)); }
        else { lo = x1; x1 = x2; f1 = f2; x2 = lo + gr * (hi - lo); f2 = bai_log_l2_d6(c, exp(x2)); }
    }
    return exp(0.5 * (lo + hi));
}

static double bn_to_double(const BIGNUM* bn) {
    char* s = BN_bn2dec(bn); double v = strtod(s, NULL); OPENSSL_free(s); return v;
}
static int bn_mod_int(const BIGNUM* bn, int m) {
    BN_ULONG rem = BN_mod_word(bn, (BN_ULONG)m);
    int r = (int)rem; if (BN_is_negative(bn) && r != 0) r = m - r; return r;
}
static int mod_inv(int a, int p) {
    int t = 0, nt = 1, r = p, nr = (a % p + p) % p;
    while (nr != 0) { int q = r / nr; int tmp = t; t = nt; nt = tmp - q * nt; tmp = r; r = nr; nr = tmp - q * nr; }
    return (t < 0) ? t + p : t;
}

struct SliceWinner { float score; int64_t u; int64_t v; };

struct GpuB1024Data {
    float a_bal[7];
    double d0_u, d1_u, d1_v, d2_v;
    float log_M;
    double af64[7];
    double c0_64, c1_64;
    int a_mod_p2[5][7];
    int c0_mod_p2[5], c1_mod_p2[5];
    int a_mod_p[MAX_PRIMES_2000][7];
    int c0_mod_p[MAX_PRIMES_2000], c1_mod_p[MAX_PRIMES_2000];
    int sieve_p[NUM_SIEVE_PRIMES];
    int sieve_invPu[NUM_SIEVE_PRIMES];
    int sieve_w_fixed[NUM_SIEVE_PRIMES];
    int base_u[NUM_SIEVE_PRIMES][503];
};

// Chunked Mega-Primorial 2D Adelic Kernel: searches ku in [ku_base, ku_base + CHUNK_SLOTS - 1]
__global__ void b1024_mega_chunk_kernel(const GpuB1024Data* __restrict__ D,
                                        int kv_start, int n_kv, int64_t ku_base,
                                        SliceWinner* __restrict__ out) {
    const int tid = threadIdx.x;
    const int ikv = blockIdx.x;
    const int mask = blockIdx.y;
    const int64_t v = (int64_t)(kv_start + ikv) * 900LL;

    __shared__ int s_sieve[CHUNK_SLOTS];
    __shared__ float s_ap_7[7], s_ap_11[11], s_ap_13[13], s_ap_17[17], s_ap_19[19];
    __shared__ int64_t s_ucrt;
    __shared__ float s_alock;
    __shared__ float s_best_sc[128];
    __shared__ int64_t s_best_u[128];

    for (int i = tid; i < CHUNK_SLOTS; i += blockDim.x) s_sieve[i] = 0;

    if (tid < 67) {
        int pi_idx, u_try;
        if (tid < 7)       { pi_idx = 3; u_try = tid; }
        else if (tid < 18) { pi_idx = 4; u_try = tid - 7; }
        else if (tid < 31) { pi_idx = 5; u_try = tid - 18; }
        else if (tid < 48) { pi_idx = 6; u_try = tid - 31; }
        else               { pi_idx = 7; u_try = tid - 48; }
        int p = d_primes_2000[pi_idx];
        int c0 = D->c0_mod_p[pi_idx], c1 = D->c1_mod_p[pi_idx];
        int vm = (int)((v % p + p) % p);
        int ar[7];
        #pragma unroll
        for (int i = 0; i <= 6; i++) ar[i] = D->a_mod_p[pi_idx][i];
        ar[0] = ((ar[0] - u_try * c0) % p + p) % p;
        ar[1] = ((ar[1] + u_try * c1 - vm * c0) % p + p) % p;
        ar[2] = ((ar[2] + vm * c1) % p + p) % p;
        int roots = (ar[6] == 0) ? 1 : 0;
        for (int r = 0; r < p; r++) {
            int val = ar[6];
            #pragma unroll
            for (int k = 5; k >= 0; k--) val = (val * r + ar[k]) % p;
            if (val == 0) roots++;
        }
        float ev = (float)roots * (float)p / ((float)p * p - 1.0f);
        float a_p = (1.0f / (float)(p - 1) - ev) * logf((float)p);
        if (pi_idx == 3) s_ap_7[u_try] = a_p;
        else if (pi_idx == 4) s_ap_11[u_try] = a_p;
        else if (pi_idx == 5) s_ap_13[u_try] = a_p;
        else if (pi_idx == 6) s_ap_17[u_try] = a_p;
        else s_ap_19[u_try] = a_p;
    }
    __syncthreads();

    if (tid == 0) {
        auto pick = [](const float* arr, int n, int want_second, float* out_a) -> int {
            int b1 = 0, b2 = 1;
            if (arr[1] < arr[0]) { b1 = 1; b2 = 0; }
            for (int i = 2; i < n; i++) {
                if (arr[i] < arr[b1]) { b2 = b1; b1 = i; }
                else if (arr[i] < arr[b2]) { b2 = i; }
            }
            int idx = want_second ? b2 : b1;
            *out_a = arr[idx];
            return idx;
        };
        float a7, a11, a13, a17, a19;
        int u7  = pick(s_ap_7,  7,  (mask >> 0) & 1, &a7);
        int u11 = pick(s_ap_11, 11, (mask >> 1) & 1, &a11);
        int u13 = pick(s_ap_13, 13, (mask >> 2) & 1, &a13);
        int u17 = pick(s_ap_17, 17, (mask >> 3) & 1, &a17);
        int u19 = pick(s_ap_19, 19, (mask >> 4) & 1, &a19);
        int64_t up = ((int64_t)((u7  * 2)  % 7)  * 230945LL
                    + (int64_t)((u11 * 5)  % 11) * 29393LL
                    + (int64_t)((u13 * 9)  % 13) * 174097LL
                    + (int64_t)((u17 * 16) % 17) * 76076LL
                    + (int64_t)((u19 * 11) % 19) * 136136LL) % Q_CRT;
        int64_t uc = 900LL * up;
        if (uc > P_U / 2) uc -= P_U;
        s_ucrt = uc;
        s_alock = -3.1968f + a7 + a11 + a13 + a17 + a19;
    }
    __syncthreads();

    const int64_t ucrt = s_ucrt;
    for (int si = tid; si < NUM_SIEVE_PRIMES; si += blockDim.x) {
        int p = D->sieve_p[si];
        int invPu = D->sieve_invPu[si];
        int wf = D->sieve_w_fixed[si];
        int vm = (int)((v % p + p) % p);
        int uc_m = (int)((ucrt % p + p) % p);
        int kub_m = (int)((ku_base % p + p) % p);
        for (int r = 0; r < p; r++) {
            int bu = D->base_u[si][r];
            if (bu < 0) continue;
            int u_req = (bu - (int)((int64_t)vm * r % p)) % p;
            if (u_req < 0) u_req += p;
            int diff = u_req - uc_m;
            if (diff < 0) diff += p;
            int k0 = (diff * invPu) % p;
            int idx = (k0 - kub_m) % p;
            if (idx < 0) idx += p;
            for (; idx < CHUNK_SLOTS; idx += p) atomicAdd(&s_sieve[idx], -wf);
        }
    }
    __syncthreads();

    float my_best = 1e30f;
    int64_t my_u = 0;
    const float ratios[3] = {0.75f, 1.0f, 1.33f};
    for (int idx = tid; idx < CHUNK_SLOTS; idx += blockDim.x) {
        int64_t ku = ku_base + (int64_t)idx;
        int64_t u = ucrt + ku * P_U;
        if (u == 0 && v == 0) continue; // skip baseline (0, 0) to hunt genuine new winners!
        float a[7];
        #pragma unroll
        for (int i = 0; i <= 6; i++) a[i] = D->a_bal[i];
        a[0] += (float)((double)u * D->d0_u);
        a[1] += (float)((double)u * D->d1_u + (double)v * D->d1_v);
        a[2] += (float)((double)v * D->d2_v);

        float best_ll2 = 1e30f;
        #pragma unroll
        for (int ri = 0; ri < 3; ri++) {
            float r = ratios[ri], ir = 1.0f / r;
            float b0 = a[0]*(ir*ir*ir), b1 = a[1]*(ir*ir), b2 = a[2]*ir, b3 = a[3];
            float b4 = a[4]*r, b5 = a[5]*(r*r), b6 = a[6]*(r*r*r);
            float val = 231.0f*b0*b0 + 42.0f*b0*b2 + 14.0f*b0*b4 + 10.0f*b0*b6
                      + 21.0f*b1*b1  + 14.0f*b1*b3 + 10.0f*b1*b5
                      + 7.0f*b2*b2   + 10.0f*b2*b4 + 14.0f*b2*b6
                      + 5.0f*b3*b3   + 14.0f*b3*b5
                      + 7.0f*b4*b4   + 42.0f*b4*b6
                      + 21.0f*b5*b5  + 231.0f*b6*b6;
            float ll2 = 0.5f * logf(val * 4.3827564e-4f + 1e-38f) + D->log_M;
            if (ll2 < best_ll2) best_ll2 = ll2;
        }
        float alpha_est = s_alock + (float)s_sieve[idx] * (1.0f / 65536.0f);
        float sc = best_ll2 + (float)GAMMA_JOINT * alpha_est;
        if (sc < my_best) { my_best = sc; my_u = u; }
    }
    s_best_sc[tid] = my_best;
    s_best_u[tid] = my_u;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride && s_best_sc[tid + stride] < s_best_sc[tid]) {
            s_best_sc[tid] = s_best_sc[tid + stride];
            s_best_u[tid] = s_best_u[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) out[(size_t)mask * n_kv + ikv] = {s_best_sc[0], s_best_u[0], v};
}

__global__ void murphy_e_rescore_kernel(const GpuB1024Data* __restrict__ D,
                                        const SliceWinner* __restrict__ finalists,
                                        int n_finalists,
                                        double* __restrict__ out_E,
                                        double* __restrict__ out_alpha) {
    const int fid = blockIdx.x;
    const int tid = threadIdx.x;
    if (fid >= n_finalists) return;
    const int64_t u = finalists[fid].u;
    const int64_t v = finalists[fid].v;

    __shared__ double s_red[128];
    __shared__ double s_alpha, s_opt_s;
    __shared__ double s_ar[7];

    double local_alpha = 0.0;
    for (int pi = tid; pi < MAX_PRIMES_2000; pi += blockDim.x) {
        int p = d_primes_2000[pi];
        if (pi < 5) {
            int p2 = p * p;
            int c0 = D->c0_mod_p2[pi], c1 = D->c1_mod_p2[pi];
            int um = (int)((u % p2 + p2) % p2);
            int vm = (int)((v % p2 + p2) % p2);
            int ar[7];
            #pragma unroll
            for (int i = 0; i <= 6; i++) ar[i] = D->a_mod_p2[pi][i];
            ar[0] = (int)(((int64_t)ar[0] - (int64_t)um * c0) % p2 + p2) % p2;
            ar[1] = (int)(((int64_t)ar[1] + (int64_t)um * c1 - (int64_t)vm * c0) % p2 + p2) % p2;
            ar[2] = (int)(((int64_t)ar[2] + (int64_t)vm * c1) % p2 + p2) % p2;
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
            int ar[7];
            #pragma unroll
            for (int i = 0; i <= 6; i++) ar[i] = D->a_mod_p[pi][i];
            ar[0] = (int)(((int64_t)ar[0] - (int64_t)um * c0) % p + p) % p;
            ar[1] = (int)(((int64_t)ar[1] + (int64_t)um * c1 - (int64_t)vm * c0) % p + p) % p;
            ar[2] = (int)(((int64_t)ar[2] + (int64_t)vm * c1) % p + p) % p;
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
        s_ar[2] += (double)v * D->c1_64;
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
    if (tid == 0) { out_E[fid] = s_red[0] / (double)MURPHY_K; out_alpha[fid] = s_alpha; }
}

static void print_rotated_poly_bn(BIGNUM* a[7], BIGNUM* c0, BIGNUM* c1, int64_t u, int64_t v) {
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* ar[7];
    for (int i = 0; i <= 6; i++) ar[i] = BN_dup(a[i]);
    auto add_s = [&](BIGNUM* dst, const BIGNUM* src, int64_t m) {
        if (m == 0) return;
        BIGNUM* t = BN_new();
        BN_set_word(t, (BN_ULONG)(m < 0 ? -m : m));
        BN_mul(t, t, src, ctx);
        if (m < 0) BN_sub(dst, dst, t); else BN_add(dst, dst, t);
        BN_free(t);
    };
    add_s(ar[0], c0, -u); add_s(ar[1], c1, u);
    add_s(ar[1], c0, -v); add_s(ar[2], c1, v);
    printf("\n--- EXACT ROTATED B1024 POLYNOMIAL (CADO-NFS FORMAT) ---\n");
    for (int i = 6; i >= 0; i--) {
        char* s = BN_bn2dec(ar[i]); printf("c%d: %s\n", i, s); OPENSSL_free(s); BN_free(ar[i]);
    }
    char* s1 = BN_bn2dec(c1); char* s0 = BN_bn2dec(c0);
    printf("Y1: %s\nY0: -%s\n", s1, s0);
    OPENSSL_free(s1); OPENSSL_free(s0);
    BN_CTX_free(ctx);
}

int main() {
    init_tables();
    const char* b1024_c[7] = {
        "-2036455889986853842081620589847440307464145259389368245154065",
        "2960963577230162324827342801968892862098552168050827156",
        "-582451394818326241473231984414006567833487818962",
        "-173695632967027892479424675727980154323516",
        "14776348389733418096949161617663667",
        "1998613099629557932800585800",
        "492999999999872400"
    };
    BIGNUM *a[7], *c0 = NULL, *c1 = NULL;
    BN_dec2bn(&c0, "3332563300755253307596506559178566254508204949738");
    BN_dec2bn(&c1, "23877076888820427604098421");
    GpuB1024Data h_D;
    for (int i = 0; i <= 6; i++) { a[i] = NULL; BN_dec2bn(&a[i], b1024_c[i]); h_D.af64[i] = bn_to_double(a[i]); }
    h_D.c0_64 = bn_to_double(c0); h_D.c1_64 = bn_to_double(c1);
    double s0 = optimal_skew_bai(h_D.af64);
    double is0 = 1.0 / s0;
    double ab[7] = {
        h_D.af64[0]*(is0*is0*is0), h_D.af64[1]*(is0*is0), h_D.af64[2]*is0,
        h_D.af64[3], h_D.af64[4]*s0, h_D.af64[5]*(s0*s0), h_D.af64[6]*(s0*s0*s0)
    };
    double M = 1e-300; for (int i = 0; i <= 6; i++) M = fmax(M, fabs(ab[i]));
    int exp2 = 0; frexp(M, &exp2); double inv_M = ldexp(1.0, -exp2);
    h_D.log_M = (float)(exp2 * log(2.0));
    for (int i = 0; i <= 6; i++) h_D.a_bal[i] = (float)(ab[i] * inv_M);
    h_D.d0_u = -(h_D.c0_64 * is0 * is0 * is0) * inv_M;
    h_D.d1_u =  (h_D.c1_64 * is0 * is0) * inv_M;
    h_D.d1_v = -(h_D.c0_64 * is0 * is0) * inv_M;
    h_D.d2_v =  (h_D.c1_64 * is0) * inv_M;

    for (int pi = 0; pi < h_n_primes_2000; pi++) {
        int pr = h_primes_2000[pi];
        for (int i = 0; i <= 6; i++) h_D.a_mod_p[pi][i] = bn_mod_int(a[i], pr);
        h_D.c0_mod_p[pi] = bn_mod_int(c0, pr); h_D.c1_mod_p[pi] = bn_mod_int(c1, pr);
    }
    int sp[5] = {2, 3, 5, 7, 11};
    for (int j = 0; j < 5; j++) {
        int p2 = sp[j] * sp[j];
        for (int i = 0; i <= 6; i++) h_D.a_mod_p2[j][i] = bn_mod_int(a[i], p2);
        h_D.c0_mod_p2[j] = bn_mod_int(c0, p2); h_D.c1_mod_p2[j] = bn_mod_int(c1, p2);
    }
    for (int si = 0; si < NUM_SIEVE_PRIMES; si++) {
        int pi = SIEVE_START_PI + si;
        int p = h_primes_2000[pi];
        h_D.sieve_p[si] = p;
        h_D.sieve_invPu[si] = mod_inv((int)(P_U % p), p);
        double w = log((double)p) * (double)p / ((double)p * p - 1.0);
        h_D.sieve_w_fixed[si] = (int)round(w * 65536.0);
        int c0m = h_D.c0_mod_p[pi], c1m = h_D.c1_mod_p[pi];
        for (int r = 0; r < p; r++) {
            int gr = ((int64_t)c1m * r - c0m) % p; if (gr < 0) gr += p;
            if (gr == 0) { h_D.base_u[si][r] = -1; continue; }
            int fr = h_D.a_mod_p[pi][6];
            for (int k = 5; k >= 0; k--) fr = (fr * r + h_D.a_mod_p[pi][k]) % p;
            h_D.base_u[si][r] = (int)((int64_t)(p - fr) * mod_inv(gr, p) % p);
        }
    }

    GpuB1024Data* d_D = nullptr;
    CUDA_CHECK(cudaMalloc(&d_D, sizeof(GpuB1024Data)));
    CUDA_CHECK(cudaMemcpy(d_D, &h_D, sizeof(GpuB1024Data), cudaMemcpyHostToDevice));

    const int TOP_K = 16384;
    SliceWinner *d_fin = nullptr; double *d_E = nullptr, *d_A = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fin, TOP_K * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_E, TOP_K * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_A, TOP_K * sizeof(double)));

    SliceWinner base_sw = {0.0f, 0, 0};
    CUDA_CHECK(cudaMemcpy(d_fin, &base_sw, sizeof(SliceWinner), cudaMemcpyHostToDevice));
    murphy_e_rescore_kernel<<<1, 128>>>(d_D, d_fin, 1, d_E, d_A);
    double base_E = 0, base_A = 0;
    CUDA_CHECK(cudaMemcpy(&base_E, d_E, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&base_A, d_A, sizeof(double), cudaMemcpyDeviceToHost));
    printf("=== B1024 BASELINE (Bai et al. 2015, 1,000 CPU-hrs) ===\n");
    printf("  (u=0, v=0) | logL2=%.4f | alpha=%.4f | E=%.6e (paper 8.86e-12)\n\n",
           bai_log_l2_d6(h_D.af64, s0), base_A, base_E);

    // 4000 v-slices x 32 CRT branches x 64 ku-chunks x 1024 slots = 8.39 BILLION mega-primorial cands!
    const int KV_START = -1000;
    const int N_KV = 4000; // v in [-900,000, +2,700,000] step 900
    const int N_BRANCHES = 32;
    const int N_CHUNKS = 64; // ku in [-32768, +32767] -> |u| <= 9.53e12
    const size_t N_BLOCKS = (size_t)N_KV * N_BRANCHES;
    const int KEEP_PER_CHUNK = 512;

    SliceWinner* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, N_BLOCKS * sizeof(SliceWinner)));
    std::vector<SliceWinner> h_out(N_BLOCKS);
    std::vector<SliceWinner> pool;
    pool.reserve((size_t)N_CHUNKS * KEEP_PER_CHUNK);

    double t0 = now_ms();
    dim3 grid(N_KV, N_BRANCHES);
    printf("Launching 100x Mega-Primorial Attack: %d chunks x %zu fibers x %d slots = %.2f BILLION cands (== 2.44e18 Euclidean pts)...\n",
           N_CHUNKS, N_BLOCKS, CHUNK_SLOTS, (double)N_CHUNKS * N_BLOCKS * CHUNK_SLOTS / 1e9);
    fflush(stdout);

    for (int ch = 0; ch < N_CHUNKS; ch++) {
        int64_t ku_base = (int64_t)(ch - N_CHUNKS / 2) * CHUNK_SLOTS;
        b1024_mega_chunk_kernel<<<grid, 128>>>(d_D, KV_START, N_KV, ku_base, d_out);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N_BLOCKS * sizeof(SliceWinner), cudaMemcpyDeviceToHost));
        std::nth_element(h_out.begin(), h_out.begin() + KEEP_PER_CHUNK, h_out.end(),
                         [](const SliceWinner& x, const SliceWinner& y) { return x.score < y.score; });
        for (int k = 0; k < KEEP_PER_CHUNK; k++) pool.push_back(h_out[k]);
        if ((ch + 1) % 8 == 0) {
            double el = (now_ms() - t0) / 1000.0;
            double done_b = (double)(ch + 1) * N_BLOCKS * CHUNK_SLOTS / 1e9;
            printf("  Chunk %02d/%d | %.2fB mega-cands scanned in %.2fs (%.1fM cands/s)\n",
                   ch + 1, N_CHUNKS, done_b, el, (done_b * 1000.0) / el);
            fflush(stdout);
        }
    }

    std::nth_element(pool.begin(), pool.begin() + TOP_K, pool.end(),
                     [](const SliceWinner& x, const SliceWinner& y) { return x.score < y.score; });

    double t_res0 = now_ms();
    CUDA_CHECK(cudaMemcpy(d_fin, pool.data(), TOP_K * sizeof(SliceWinner), cudaMemcpyHostToDevice));
    murphy_e_rescore_kernel<<<TOP_K, 128>>>(d_D, d_fin, TOP_K, d_E, d_A);
    CUDA_CHECK(cudaDeviceSynchronize());
    double rescore_ms = now_ms() - t_res0;
    double tot_s = (now_ms() - t0) / 1000.0;

    std::vector<double> h_E(TOP_K), h_A(TOP_K);
    CUDA_CHECK(cudaMemcpy(h_E.data(), d_E, TOP_K * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_A.data(), d_A, TOP_K * sizeof(double), cudaMemcpyDeviceToHost));

    std::vector<int> order(TOP_K);
    for (int i = 0; i < TOP_K; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                      [&](int i, int j) { return h_E[i] > h_E[j]; });

    printf("\n=== TOP-10 NEW CANDIDATES (8.39B mega-cands, Top-%d GPU Murphy E=%.1fms, total=%.2fs) ===\n",
           TOP_K, rescore_ms, tot_s);
    for (int r = 0; r < 10; r++) {
        int idx = order[r];
        double ar[7]; for (int i = 0; i <= 6; i++) ar[i] = h_D.af64[i];
        ar[0] -= (double)pool[idx].u * h_D.c0_64;
        ar[1] += (double)pool[idx].u * h_D.c1_64 - (double)pool[idx].v * h_D.c0_64;
        ar[2] += (double)pool[idx].v * h_D.c1_64;
        double s_opt = optimal_skew_bai(ar);
        double l2 = bai_log_l2_d6(ar, s_opt);
        printf("  #%02d | E=%.6e (%.4fx vs B1024!) | logL2=%.4f | alpha=%.4f | s*=%.2e | (u=%lld, v=%lld)\n",
               r + 1, h_E[idx], h_E[idx] / base_E, l2, h_A[idx], s_opt,
               (long long)pool[idx].u, (long long)pool[idx].v);
    }
    if (h_E[order[0]] > base_E) {
        printf("\n>>> NEW RSA-1024 RECORD BEAT B1024 BY +%.3f%%! <<<\n",
               100.0 * (h_E[order[0]] / base_E - 1.0));
        print_rotated_poly_bn(a, c0, c1, pool[order[0]].u, pool[order[0]].v);
    }

    CUDA_CHECK(cudaFree(d_D)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_fin)); CUDA_CHECK(cudaFree(d_E)); CUDA_CHECK(cudaFree(d_A));
    return 0;
}