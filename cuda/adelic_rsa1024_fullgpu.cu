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

// Bai et al. (2015) Section 4.3 exact RSA-1024 Murphy E parameters
static const int MAX_PRIMES_2000 = 303;
static const int NUM_SIEVE_PRIMES = 30; // primes 5..131 (P=36)
static const int RHO_TABLE_N = 6001;    // u in [0, 30.0], step 0.005 (extended for 1024-bit+)
static const double RHO_STEP = 0.005;
static const int MURPHY_K = 200;
static const double B1_LOG = 25.328436022934504; // ln(1e11)
static const double B2_LOG = 25.328436022934504; // ln(1e11)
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

// Overflow-proof normalized Bai et al. Eq. (2.2) circular L2-norm for degree 6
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
    double best_ls = 0.0, best_v = 1e300;
    for (int k = 0; k <= 48; k++) {
        double ls = 0.5 * k; // s from 1 to 2.6e10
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
    BIGNUM* N;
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

static void finalize_poly_tables(Poly6* P) {
    for (int i = 0; i <= 6; i++) P->af[i] = bn_to_double(P->a[i]);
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

static void load_poly_str(Poly6* P, const char* c_str[7], const char* m1_str, const char* m2_str) {
    P->N = NULL;
    P->c0 = NULL; BN_dec2bn(&P->c0, m1_str);
    P->c1 = NULL; BN_dec2bn(&P->c1, m2_str);
    for (int i = 0; i <= 6; i++) { P->a[i] = NULL; BN_dec2bn(&P->a[i], c_str[i]); }
    finalize_poly_tables(P);
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t xorshift64() {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

static BIGNUM* gen_prime_512(BN_CTX* ctx) {
    BIGNUM* p = BN_new();
    unsigned char buf[64];
    for (int i = 0; i < 64; i += 8) {
        uint64_t r = xorshift64();
        memcpy(buf + i, &r, 8);
    }
    buf[0] |= 0xC0;
    buf[63] |= 0x01;
    BN_bin2bn(buf, 64, p);
    while (BN_check_prime(p, ctx, NULL) != 1) BN_add_word(p, 2);
    return p;
}

static uint64_t pow_mod_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) res = (res * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return res;
}

static void make_rsa1024_poly(Poly6* P, uint64_t seed) {
    rng_state = seed;
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* p = gen_prime_512(ctx);
    BIGNUM* q = gen_prime_512(ctx);
    P->N = BN_new();
    BN_mul(P->N, p, q, ctx);
    BN_free(p); BN_free(q);

    // Kleinjung degree-6 for RSA-1024: a6 ~ 60 * 10^14 (~6e15), c1 ~ 10^5
    uint64_t a6_u = 60ULL * (100000000000000ULL + (xorshift64() % 200000000000000ULL));
    P->a[6] = BN_new(); BN_set_word(P->a[6], a6_u);

    double n_f = bn_to_double(P->N);
    double m_approx = pow(n_f / (double)a6_u, 1.0 / 6.0);
    BIGNUM* qN = BN_new(); BN_div(qN, NULL, P->N, P->a[6], ctx);
    BIGNUM* m = BN_new();
    char mbuf[80]; snprintf(mbuf, sizeof(mbuf), "%.0f", m_approx);
    BN_dec2bn(&m, mbuf);
    BIGNUM* t1 = BN_new(); BIGNUM* t2 = BN_new();
    BIGNUM* five = BN_new(); BN_set_word(five, 5);
    BIGNUM* six = BN_new(); BN_set_word(six, 6);
    for (int it = 0; it < 24; it++) {
        BN_exp(t1, m, five, ctx);
        BN_div(t2, NULL, qN, t1, ctx);
        BN_mul(t1, m, five, ctx);
        BN_add(t1, t1, t2);
        BN_div(m, NULL, t1, six, ctx);
    }

    uint64_t c1_u = 50003ULL + 2ULL * (xorshift64() % 50000ULL);
    uint64_t root_r = 0;
    P->c1 = BN_new();
    while (true) {
        BN_set_word(P->c1, c1_u);
        if (BN_check_prime(P->c1, ctx, NULL) == 1 && (a6_u % c1_u != 0)) {
            uint64_t n_mod = BN_mod_word(P->N, c1_u);
            uint64_t a6_mod = a6_u % c1_u;
            uint64_t target = (n_mod * pow_mod_u64(a6_mod, c1_u - 2, c1_u)) % c1_u;
            bool found = false;
            for (uint64_t r = 1; r < c1_u; r++) {
                if (pow_mod_u64(r, 6, c1_u) == target) { root_r = r; found = true; break; }
            }
            if (found) break;
        }
        c1_u += 2;
    }

    uint64_t m_mod = BN_mod_word(m, c1_u);
    uint64_t delta = (root_r + c1_u - m_mod) % c1_u;
    P->c0 = BN_dup(m);
    BN_add_word(P->c0, delta);

    BIGNUM* c0_pow[7];
    c0_pow[0] = BN_new(); BN_one(c0_pow[0]);
    for (int i = 1; i <= 6; i++) { c0_pow[i] = BN_new(); BN_mul(c0_pow[i], c0_pow[i - 1], P->c0, ctx); }
    BIGNUM* R = BN_new();
    BN_mul(t1, P->a[6], c0_pow[6], ctx);
    BN_sub(R, P->N, t1);
    BIGNUM* rem = BN_new();
    BN_div(R, rem, R, P->c1, ctx);
    if (!BN_is_zero(rem)) { fprintf(stderr, "FATAL: c1 does not divide R6!\n"); exit(1); }

    for (int i = 5; i >= 1; i--) {
        BIGNUM* qi = BN_new(); BN_div(qi, NULL, R, c0_pow[i], ctx);
        BIGNUM* c0i_m = BN_new(); BN_nnmod(c0i_m, c0_pow[i], P->c1, ctx);
        BIGNUM* inv_c0i = BN_mod_inverse(NULL, c0i_m, P->c1, ctx);
        BIGNUM* R_m = BN_new(); BN_nnmod(R_m, R, P->c1, ctx);
        BIGNUM* target_m = BN_new(); BN_mod_mul(target_m, R_m, inv_c0i, P->c1, ctx);
        BIGNUM* qi_m = BN_new(); BN_nnmod(qi_m, qi, P->c1, ctx);
        BIGNUM* diff = BN_new(); BN_mod_sub(diff, target_m, qi_m, P->c1, ctx);
        BIGNUM* half_c1 = BN_new(); BN_rshift1(half_c1, P->c1);
        if (BN_cmp(diff, half_c1) > 0) BN_sub(diff, diff, P->c1);
        P->a[i] = BN_new(); BN_add(P->a[i], qi, diff);
        BN_mul(t1, P->a[i], c0_pow[i], ctx);
        BN_sub(R, R, t1);
        BN_div(R, rem, R, P->c1, ctx);
        if (!BN_is_zero(rem)) { fprintf(stderr, "FATAL: c1 does not divide R%d!\n", i); exit(1); }
        BN_free(qi); BN_free(c0i_m); BN_free(inv_c0i); BN_free(R_m);
        BN_free(target_m); BN_free(qi_m); BN_free(diff); BN_free(half_c1);
    }
    P->a[0] = BN_dup(R);
    finalize_poly_tables(P);

    for (int i = 0; i <= 6; i++) BN_free(c0_pow[i]);
    BN_free(qN); BN_free(m); BN_free(t1); BN_free(t2); BN_free(five); BN_free(six);
    BN_free(R); BN_free(rem);
    BN_CTX_free(ctx);
}

static bool verify_rotated_bignum(const Poly6* P, int64_t u, int64_t v, int64_t w) {
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* ar[7];
    for (int i = 0; i <= 6; i++) ar[i] = BN_dup(P->a[i]);
    auto add_scaled = [&](BIGNUM* dst, const BIGNUM* src, int64_t mult) {
        if (mult == 0) return;
        BIGNUM* tmp = BN_new();
        BN_set_word(tmp, (BN_ULONG)(mult < 0 ? -mult : mult));
        BN_mul(tmp, tmp, src, ctx);
        if (mult < 0) BN_sub(dst, dst, tmp); else BN_add(dst, dst, tmp);
        BN_free(tmp);
    };
    add_scaled(ar[0], P->c0, -u); add_scaled(ar[1], P->c1, u);
    add_scaled(ar[1], P->c0, -v); add_scaled(ar[2], P->c1, v);
    add_scaled(ar[2], P->c0, -w); add_scaled(ar[3], P->c1, w);

    BIGNUM* sum = BN_new(); BN_zero(sum);
    BIGNUM* term = BN_new(); BIGNUM* c0p = BN_new(); BIGNUM* c1p = BN_new();
    for (int i = 0; i <= 6; i++) {
        BIGNUM* ei = BN_new(); BN_set_word(ei, i);
        BIGNUM* e6i = BN_new(); BN_set_word(e6i, 6 - i);
        BN_mod_exp(c0p, P->c0, ei, P->N, ctx);
        BN_mod_exp(c1p, P->c1, e6i, P->N, ctx);
        BN_mod_mul(term, c0p, c1p, P->N, ctx);
        BIGNUM* am = BN_new(); BN_nnmod(am, ar[i], P->N, ctx);
        BN_mod_mul(term, term, am, P->N, ctx);
        BN_mod_add(sum, sum, term, P->N, ctx);
        BN_free(ei); BN_free(e6i); BN_free(am);
    }
    bool ok = BN_is_zero(sum);
    for (int i = 0; i <= 6; i++) BN_free(ar[i]);
    BN_free(sum); BN_free(term); BN_free(c0p); BN_free(c1p);
    BN_CTX_free(ctx);
    return ok;
}

static void free_poly6(Poly6* P) {
    if (P->N) BN_free(P->N);
    BN_free(P->c0); BN_free(P->c1);
    for (int i = 0; i <= 6; i++) BN_free(P->a[i]);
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

struct Cand { double score; int64_t u, v, w; };

static double run_cpu_c0_baseline(const Poly6* P, double budget_ms, int64_t* best_u, int64_t* best_v) {
    double t0 = now_ms();
    const int U = 8192;
    const int LEN = 2 * U + 1;
    std::vector<float> sieve(LEN);
    const int NP = 32;
    int base_u[32][131];
    float logp_w[32];
    for (int pi = 0; pi < NP; pi++) {
        int p = h_primes_2000[pi];
        logp_w[pi] = (float)(log((double)p) * (double)p / ((double)p * p - 1.0));
        int c0 = P->c0_mod_p[pi], c1 = P->c1_mod_p[pi];
        for (int r = 0; r < p; r++) {
            int gr = ((int64_t)c1 * r - c0) % p; if (gr < 0) gr += p;
            if (gr == 0) { base_u[pi][r] = -1; continue; }
            int fr = P->a_mod_p[pi][6];
            for (int k = 5; k >= 0; k--) fr = (fr * r + P->a_mod_p[pi][k]) % p;
            base_u[pi][r] = (int)((int64_t)(p - fr) * mod_inv(gr, p) % p);
        }
    }
    std::vector<Cand> top;
    top.reserve(256);
    int v_step = 0;
    while (now_ms() - t0 < budget_ms * 0.80) {
        int v = (v_step == 0) ? 0 : ((v_step & 1) ? ((v_step + 1) / 2) : -(v_step / 2));
        v_step++;
        std::fill(sieve.begin(), sieve.end(), 0.0f);
        for (int pi = 0; pi < NP; pi++) {
            int p = h_primes_2000[pi];
            float w = logp_w[pi];
            int vm = norm_mod(v, p);
            for (int r = 0; r < p; r++) {
                int bu = base_u[pi][r];
                if (bu < 0) continue;
                int u0 = (bu - (int)((int64_t)vm * r % p)) % p;
                if (u0 < 0) u0 += p;
                int start = (u0 + U) % p;
                for (int idx = start; idx < LEN; idx += p) sieve[idx] -= w;
            }
        }
        float b1 = 1e9f, b2 = 1e9f; int i1 = U, i2 = U;
        for (int i = 0; i < LEN; i++) {
            if (sieve[i] < b1) { b2 = b1; i2 = i1; b1 = sieve[i]; i1 = i; }
            else if (sieve[i] < b2) { b2 = sieve[i]; i2 = i; }
        }
        int idxs[2] = {i1, i2}; float scs[2] = {b1, b2};
        for (int t = 0; t < 2; t++) {
            int64_t u = (int64_t)idxs[t] - U;
            if (top.size() < 48 || scs[t] < top.back().score) {
                top.push_back({(double)scs[t], u, v, 0});
                std::sort(top.begin(), top.end(), [](const Cand& a, const Cand& b){ return a.score < b.score; });
                if (top.size() > 48) top.pop_back();
            }
        }
    }
    double best_E = -1.0;
    *best_u = 0; *best_v = 0;
    for (auto& c : top) {
        double e = cpu_exact_murphy_e(P, c.u, c.v, 0);
        if (e > best_E) { best_E = e; *best_u = c.u; *best_v = c.v; }
    }
    return best_E;
}

struct SliceWinner { float score; int32_t u; int32_t v; int32_t w; };

// s0-balanced FP32 layout: immune to underflow/overflow at RSA-1024 and RSA-2048!
struct GpuPolyData {
    float a_bal[7];   // a[i] * s0^(i-3) / M
    float d0_u, d1_u, d1_v, d2_v, d2_w, d3_w; // rotation deltas in s0-balanced units
    float log_M;
    float skew_ratios[8]; // r = s / s0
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
        for (int i = 0; i <= 6; i++) a[i] = D->a_bal[i];
        float uf = (float)u, vf = (float)v, wf_f = (float)w;
        a[0] += uf * D->d0_u;
        a[1] += uf * D->d1_u + vf * D->d1_v;
        a[2] += vf * D->d2_v + wf_f * D->d2_w;
        a[3] += wf_f * D->d3_w;

        float best_log_l2 = 1e30f;
        int ns = D->n_skews;
        for (int si = 0; si < ns; si++) {
            float r = D->skew_ratios[si];
            float ir = 1.0f / r;
            float b0 = a[0] * (ir * ir * ir);
            float b1 = a[1] * (ir * ir);
            float b2 = a[2] * ir;
            float b3 = a[3];
            float b4 = a[4] * r;
            float b5 = a[5] * (r * r);
            float b6 = a[6] * (r * r * r);
            float val = 231.0f*b0*b0 + 42.0f*b0*b2 + 14.0f*b0*b4 + 10.0f*b0*b6
                      + 21.0f*b1*b1  + 14.0f*b1*b3 + 10.0f*b1*b5
                      + 7.0f*b2*b2   + 10.0f*b2*b4 + 14.0f*b2*b6
                      + 5.0f*b3*b3   + 14.0f*b3*b5
                      + 7.0f*b4*b4   + 42.0f*b4*b6
                      + 21.0f*b5*b5  + 231.0f*b6*b6;
            float ll2 = 0.5f * logf(val * 4.3827564e-4f + 1e-38f) + D->log_M;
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

struct GpuRunStats {
    double best_E;
    int64_t best_u, best_v, best_w;
    double sieve_ms, rescore_ms, total_ms;
};

static GpuRunStats run_full_gpu(const Poly6* P, int n_skews, int n_v, int n_w, int top_k,
                                GpuPolyData* d_poly, SliceWinner* d_out,
                                SliceWinner* d_fin, double* d_E,
                                std::vector<SliceWinner>& h_out) {
    double t_start = now_ms();
    GpuPolyData h_poly;
    double s0 = P->s0;
    double is0 = 1.0 / s0;
    double ab[7];
    ab[0] = P->af[0] * (is0 * is0 * is0);
    ab[1] = P->af[1] * (is0 * is0);
    ab[2] = P->af[2] * is0;
    ab[3] = P->af[3];
    ab[4] = P->af[4] * s0;
    ab[5] = P->af[5] * (s0 * s0);
    ab[6] = P->af[6] * (s0 * s0 * s0);
    double M = 1e-300;
    for (int i = 0; i <= 6; i++) M = fmax(M, fabs(ab[i]));
    int exp2 = 0; frexp(M, &exp2);
    double inv_M = ldexp(1.0, -exp2);
    h_poly.log_M = (float)(exp2 * log(2.0));
    for (int i = 0; i <= 6; i++) { h_poly.a_bal[i] = (float)(ab[i] * inv_M); h_poly.af64[i] = P->af[i]; }
    h_poly.d0_u = (float)(-(P->c0f * is0 * is0 * is0) * inv_M);
    h_poly.d1_u = (float)( (P->c1f * is0 * is0) * inv_M);
    h_poly.d1_v = (float)(-(P->c0f * is0 * is0) * inv_M);
    h_poly.d2_v = (float)( (P->c1f * is0) * inv_M);
    h_poly.d2_w = (float)(-(P->c0f * is0) * inv_M);
    h_poly.d3_w = (float)( (P->c1f) * inv_M);
    h_poly.c0_64 = P->c0f; h_poly.c1_64 = P->c1f;
    h_poly.n_skews = n_skews;
    if (n_skews == 1) {
        h_poly.skew_ratios[0] = 1.0f;
    } else {
        float ratios[8] = {0.25f, 0.5f, 0.70710678f, 1.0f, 1.41421356f, 2.0f, 4.0f, 8.0f};
        for (int i = 0; i < 8; i++) h_poly.skew_ratios[i] = ratios[i];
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

    CUDA_CHECK(cudaMemcpy(d_poly, &h_poly, sizeof(GpuPolyData), cudaMemcpyHostToDevice));
    cudaEvent_t ev0, ev1, ev2, ev3;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventCreate(&ev2)); CUDA_CHECK(cudaEventCreate(&ev3));

    dim3 grid(n_v, n_w);
    CUDA_CHECK(cudaEventRecord(ev0));
    adelic_sieve_kernel<<<grid, 128>>>(d_poly, n_v, n_w, n_v / 2, n_w / 2, d_out);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    size_t n_slices = (size_t)n_v * n_w;
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n_slices * sizeof(SliceWinner), cudaMemcpyDeviceToHost));
    std::nth_element(h_out.begin(), h_out.begin() + top_k, h_out.begin() + n_slices,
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
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev2)); CUDA_CHECK(cudaEventDestroy(ev3));

    return {h_E[best_i], h_out[best_i].u, h_out[best_i].v, h_out[best_i].w,
            ms_sieve, ms_rescore, now_ms() - t_start};
}

static double paired_t_stat(const std::vector<double>& a, const std::vector<double>& b) {
    int n = (int)a.size();
    double mean = 0.0; for (int i = 0; i < n; i++) mean += (a[i] - b[i]); mean /= n;
    double var = 0.0; for (int i = 0; i < n; i++) { double d = (a[i] - b[i]) - mean; var += d * d; } var /= (n - 1);
    return (var > 0.0) ? mean / sqrt(var / n) : 0.0;
}

int main() {
    init_tables();
    const int MAX_V = 4096, MAX_W = 2048, MAX_K = 2048;
    GpuPolyData* d_poly = nullptr; SliceWinner *d_out = nullptr, *d_fin = nullptr; double* d_E = nullptr;
    CUDA_CHECK(cudaMalloc(&d_poly, sizeof(GpuPolyData)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)MAX_V * MAX_W * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_fin, MAX_K * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_E, MAX_K * sizeof(double)));
    std::vector<SliceWinner> h_out((size_t)MAX_V * MAX_W);

    // =========================================================================
    // PART 1: Bai et al. (2015) Table 4 Published A1024 & B1024
    // =========================================================================
    const char* a1024_c[7] = {
        "24996329564944807789602917136794373782308959799485325",
        "-28313100773851304238101962712925551719741165867633",
        "-17304452519439643403755585110507512764935257500",
        "4505112021612087343709577481323301185973519",
        "691958140341173987625035104743657545537",
        "-43608157020293570037272873757855616",
        "1173597989242921482240"
    };
    const char* b1024_c[7] = {
        "-2036455889986853842081620589847440307464145259389368245154065",
        "2960963577230162324827342801968892862098552168050827156",
        "-582451394818326241473231984414006567833487818962",
        "-173695632967027892479424675727980154323516",
        "14776348389733418096949161617663667",
        "1998613099629557932800585800",
        "492999999999872400"
    };
    Poly6 A1024, B1024;
    load_poly_str(&A1024, a1024_c, "6290428606355899027255723320027391722163288699413", "1");
    load_poly_str(&B1024, b1024_c, "3332563300755253307596506559178566254508204949738", "23877076888820427604098421");

    printf("=== PART 1: BAI ET AL. (2015) TABLE 4 RSA-1024 (B1=B2=1e11, Area=1e18) ===\n");
    double a0, l0, s0;
    double eA0 = cpu_exact_murphy_e(&A1024, 0, 0, 0, &a0, &l0, &s0);
    printf("  A1024 baseline (0,0,0) : logL2=%.2f (paper 94.91) | alpha=%.2f | s=%.2e | E=%.4e\n", l0, a0, s0, eA0);
    GpuRunStats rA = run_full_gpu(&A1024, 8, 4096, 2048, 2048, d_poly, d_out, d_fin, d_E, h_out);
    double cA = cpu_exact_murphy_e(&A1024, rA.best_u, rA.best_v, rA.best_w, &a0, &l0, &s0);
    printf("  A1024 Full-GPU 277M    : logL2=%.2f | alpha=%.2f | E=%.4e (%.2fx lift!) | (%lld,%lld,%lld) | tot=%.2fs gpuE=%.2fms relErr=%.1e\n",
           l0, a0, rA.best_E, rA.best_E / eA0, (long long)rA.best_u, (long long)rA.best_v, (long long)rA.best_w,
           rA.total_ms / 1000.0, rA.rescore_ms, fabs(rA.best_E - cA) / cA);

    double eB0 = cpu_exact_murphy_e(&B1024, 0, 0, 0, &a0, &l0, &s0);
    printf("  B1024 baseline (0,0,0) : logL2=%.2f (paper 91.90) | alpha=%.2f | s=%.2e | E=%.4e (paper 8.86e-12)\n", l0, a0, s0, eB0);
    GpuRunStats rB = run_full_gpu(&B1024, 8, 4096, 2048, 2048, d_poly, d_out, d_fin, d_E, h_out);
    double cB = cpu_exact_murphy_e(&B1024, rB.best_u, rB.best_v, rB.best_w, &a0, &l0, &s0);
    printf("  B1024 Full-GPU 277M    : logL2=%.2f | alpha=%.2f | E=%.4e (%.3fx vs rec) | (%lld,%lld,%lld) | tot=%.2fs gpuE=%.2fms relErr=%.1e\n\n",
           l0, a0, rB.best_E, rB.best_E / eB0, (long long)rB.best_u, (long long)rB.best_v, (long long)rB.best_w,
           rB.total_ms / 1000.0, rB.rescore_ms, fabs(rB.best_E - cB) / cB);
    free_poly6(&A1024); free_poly6(&B1024);

    // =========================================================================
    // PART 2: 20-Polynomial RSA-1024 End-to-End Full-GPU Shootout
    // =========================================================================
    const int N_POLYS = 20, N_V = 1024, N_W = 512, TOP_K = 256;
    const double CPU_BUDGET_MS = 500.0;
    const double CANDS_PER_POLY = (double)N_V * N_W * 33.0;
    std::vector<double> e_cpu(N_POLYS), e_fix(N_POLYS), e_ms(N_POLYS);
    double tot_cpu_ms = 0, tot_fix_ms = 0, tot_ms_ms = 0, tot_sieve = 0, tot_rescore = 0;
    int bn_ok = 0, wins_cpu = 0, wins_fix = 0;
    double max_rel_err = 0.0, log_r_cpu = 0.0, log_r_fix = 0.0;

    printf("=== PART 2: 20-POLYNOMIAL RSA-1024 FULL-GPU PROOF (CPU=500ms vs GPU 1024x512=17.30M + Top-256 GPU Murphy E) ===\n");
    fflush(stdout);
    for (int i = 0; i < N_POLYS; i++) {
        Poly6 P;
        make_rsa1024_poly(&P, 0xD1B54A32D192ED03ULL * (uint64_t)(i + 1));
        double t0 = now_ms();
        int64_t cu = 0, cv = 0;
        e_cpu[i] = run_cpu_c0_baseline(&P, CPU_BUDGET_MS, &cu, &cv);
        tot_cpu_ms += (now_ms() - t0);

        GpuRunStats sf = run_full_gpu(&P, 1, N_V, N_W, TOP_K, d_poly, d_out, d_fin, d_E, h_out);
        e_fix[i] = sf.best_E; tot_fix_ms += sf.total_ms;

        GpuRunStats sm = run_full_gpu(&P, 8, N_V, N_W, TOP_K, d_poly, d_out, d_fin, d_E, h_out);
        e_ms[i] = sm.best_E; tot_ms_ms += sm.total_ms;
        tot_sieve += sm.sieve_ms; tot_rescore += sm.rescore_ms;

        if (verify_rotated_bignum(&P, sm.best_u, sm.best_v, sm.best_w)) bn_ok++;
        double chk = cpu_exact_murphy_e(&P, sm.best_u, sm.best_v, sm.best_w);
        double re = fabs(sm.best_E - chk) / fmax(chk, 1e-300);
        if (re > max_rel_err) max_rel_err = re;
        if (e_ms[i] > e_cpu[i]) wins_cpu++;
        if (e_ms[i] > e_fix[i]) wins_fix++;
        log_r_cpu += log(e_ms[i] / fmax(e_cpu[i], 1e-300));
        log_r_fix += log(e_ms[i] / fmax(e_fix[i], 1e-300));
        printf("  RSA-1024 %02d/20 | CPU=%.4e | GPU-Fix=%.4e | GPU-MS=%.4e (sieve=%.1fms, gpuE=%.2fms, tot=%.1fms) | relErr=%.1e\n",
               i + 1, e_cpu[i], e_fix[i], e_ms[i], sm.sieve_ms, sm.rescore_ms, sm.total_ms, re);
        fflush(stdout);
        free_poly6(&P);
    }
    double avg_cpu = 0, avg_fix = 0, avg_ms = 0;
    for (int i = 0; i < N_POLYS; i++) { avg_cpu += e_cpu[i]; avg_fix += e_fix[i]; avg_ms += e_ms[i]; }
    avg_cpu /= N_POLYS; avg_fix /= N_POLYS; avg_ms /= N_POLYS;
    printf("\n====================================================================================================\n");
    printf("20-POLYNOMIAL RSA-1024 FULL-GPU PROOF (P=36, ku=16, 1024x512 = 17.30M cands/poly, Top-256 GPU Murphy E)\n");
    printf("====================================================================================================\n");
    printf("  CPU C0 Baseline (500ms)          : avg E = %.4e | avg total = %6.2f ms\n", avg_cpu, tot_cpu_ms / N_POLYS);
    printf("  Full-GPU Fixed-s0  (n_skews=1)   : avg E = %.4e | avg total = %6.2f ms\n", avg_fix, tot_fix_ms / N_POLYS);
    printf("  Full-GPU MultiSkew (n_skews=8)   : avg E = %.4e | avg total = %6.2f ms (sieve=%.2f ms, GPU_MurphyE=%.2f ms, %.1fM cand/s)\n",
           avg_ms, tot_ms_ms / N_POLYS, tot_sieve / N_POLYS, tot_rescore / N_POLYS,
           (CANDS_PER_POLY / 1e6) / ((tot_sieve / N_POLYS) / 1000.0));
    printf("  >>> Full-GPU MS vs CPU C0 (500ms): Ratio = %.3fx | GeomMean = %.3fx | Wins = %d/20 | paired t = %+.2f | Wall-Time Speedup = %.2fx <<<\n",
           avg_ms / avg_cpu, exp(log_r_cpu / N_POLYS), wins_cpu, paired_t_stat(e_ms, e_cpu), tot_cpu_ms / tot_ms_ms);
    printf("  >>> Full-GPU MS vs Fixed-s0      : Ratio = %.3fx | GeomMean = %.3fx | Wins = %d/20 | paired t = %+.2f <<<\n",
           avg_ms / avg_fix, exp(log_r_fix / N_POLYS), wins_fix, paired_t_stat(e_ms, e_fix));
    printf("  >>> Verification                 : F(c0,c1)==0 mod N (1024-bit): %d/20 | GPU vs CPU max_rel_MurphyE_error = %.2e <<<\n",
           bn_ok, max_rel_err);

    CUDA_CHECK(cudaFree(d_poly)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_fin)); CUDA_CHECK(cudaFree(d_E));
    return 0;
}