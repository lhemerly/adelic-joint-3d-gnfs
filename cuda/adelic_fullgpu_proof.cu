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
static const int NUM_SIEVE_PRIMES = 30; // primes 5..131 (excluding 2,3 for P=36)
static const int RHO_TABLE_N = 4001;    // u in [0, 20.0], step 0.005
static const double RHO_STEP = 0.005;
static const int MURPHY_K = 200;
static const double B1_LOG = 20.8185763638; // ln(1.1e9)
static const double B2_LOG = 20.8185763638;
static const double SIEVE_AREA = 1e20;
static const double GAMMA_JOINT = 1.15;

static int h_primes_2000[MAX_PRIMES_2000];
static int h_n_primes_2000 = 0;
static double h_rho_table[RHO_TABLE_N];

__constant__ double d_rho_table[RHO_TABLE_N];
__constant__ int d_primes_2000[MAX_PRIMES_2000];

static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static void init_primes_and_rho() {
    h_n_primes_2000 = 0;
    for (int n = 2; n <= 2000; n++) {
        bool ok = true;
        for (int d = 2; d * d <= n; d++) if (n % d == 0) { ok = false; break; }
        if (ok) h_primes_2000[h_n_primes_2000++] = n;
    }
    // Cancellation-free Dickman rho(u) via positive integral rho(u) = (1/u) int_{u-1}^{u} rho(t) dt
    const int M = (int)round(1.0 / RHO_STEP); // 200
    for (int i = 0; i < RHO_TABLE_N; i++) {
        double u = i * RHO_STEP;
        if (u <= 1.0) {
            h_rho_table[i] = 1.0;
        } else if (u <= 2.0) {
            h_rho_table[i] = 1.0 - log(u);
        } else {
            double s = 0.5 * h_rho_table[i - M];
            for (int k = i - M + 1; k < i; k++) s += h_rho_table[k];
            h_rho_table[i] = (RHO_STEP * s) / (u - 0.5 * RHO_STEP);
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(d_rho_table, h_rho_table, sizeof(h_rho_table)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_primes_2000, h_primes_2000, sizeof(h_primes_2000)));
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

struct Poly6 {
    BIGNUM* N;
    BIGNUM* a[7];
    BIGNUM* c0;
    BIGNUM* c1;
    double af[7];
    double c0f, c1f;
    double s0;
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

__host__ __device__ static inline double log_l2_norm_d6(const double a[7], double s) {
    double inv_s = 1.0 / s;
    double b[7];
    double sm3 = inv_s * inv_s * inv_s;
    b[0] = a[0] * sm3;
    b[1] = a[1] * (inv_s * inv_s);
    b[2] = a[2] * inv_s;
    b[3] = a[3];
    b[4] = a[4] * s;
    b[5] = a[5] * (s * s);
    b[6] = a[6] * (s * s * s);
    double acc = 0.0;
    for (int i = 0; i <= 6; i++) {
        for (int j = i; j <= 6; j += 2) {
            double m = 1.0 / ((double)(i + j + 1) * (double)(13 - i - j));
            double term = b[i] * b[j] * m;
            acc += (i == j) ? term : 2.0 * term;
        }
    }
    return 0.5 * log(acc + 1e-300);
}

__host__ __device__ static inline double optimal_skew_d6(const double a[7], double s0) {
    double lo = log(fmax(s0, 1.0)) - 6.0;
    double hi = log(fmax(s0, 1.0)) + 6.0;
    if (lo < 0.0) lo = 0.0;
    const double gr = 0.6180339887498949;
    double c = hi - gr * (hi - lo);
    double d = lo + gr * (hi - lo);
    double fc = log_l2_norm_d6(a, exp(c));
    double fd = log_l2_norm_d6(a, exp(d));
    for (int it = 0; it < 36; it++) {
        if (fc < fd) {
            hi = d; d = c; fd = fc;
            c = hi - gr * (hi - lo);
            fc = log_l2_norm_d6(a, exp(c));
        } else {
            lo = c; c = d; fc = fd;
            d = lo + gr * (hi - lo);
            fd = log_l2_norm_d6(a, exp(d));
        }
    }
    return exp(0.5 * (lo + hi));
}

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t xorshift64() {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_state = x;
}

static BIGNUM* gen_prime_384(BN_CTX* ctx) {
    BIGNUM* p = BN_new();
    unsigned char buf[48];
    for (int i = 0; i < 48; i += 8) {
        uint64_t r = xorshift64();
        memcpy(buf + i, &r, 8);
    }
    buf[0] |= 0xC0;
    buf[47] |= 0x01;
    BN_bin2bn(buf, 48, p);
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

static void make_rsa768_poly(Poly6* P, uint64_t seed) {
    rng_state = seed;
    BN_CTX* ctx = BN_CTX_new();
    BIGNUM* p = gen_prime_384(ctx);
    BIGNUM* q = gen_prime_384(ctx);
    P->N = BN_new();
    BN_mul(P->N, p, q, ctx);
    BN_free(p); BN_free(q);

    // Kleinjung-style non-monic degree-6: a6 ~ 10^10, c1 ~ 10^5, c0 = m + delta (0 <= delta < c1)
    // solving a6 * c0^6 == N (mod c1) so |a5| <= 6*a6 ~ 10^11!
    uint64_t a6_u = 60ULL * (100000000ULL + (xorshift64() % 200000000ULL));
    P->a[6] = BN_new(); BN_set_word(P->a[6], a6_u);

    // Compute m = floor((N / a6)^(1/6)) exactly
    double n_f = bn_to_double(P->N);
    double m_approx = pow(n_f / (double)a6_u, 1.0 / 6.0);
    BIGNUM* qN = BN_new(); BN_div(qN, NULL, P->N, P->a[6], ctx);
    BIGNUM* m = BN_new();
    char mbuf[64]; snprintf(mbuf, sizeof(mbuf), "%.0f", m_approx);
    BN_dec2bn(&m, mbuf);
    BIGNUM* t1 = BN_new(); BIGNUM* t2 = BN_new();
    BIGNUM* five = BN_new(); BN_set_word(five, 5);
    BIGNUM* six = BN_new(); BN_set_word(six, 6);
    for (int it = 0; it < 20; it++) {
        BN_exp(t1, m, five, ctx);
        BN_div(t2, NULL, qN, t1, ctx);
        BN_mul(t1, m, five, ctx);
        BN_add(t1, t1, t2);
        BN_div(m, NULL, t1, six, ctx);
    }

    // Find prime c1 ~ 50,000..150,000 and root r of a6 * r^6 == N (mod c1)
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
                if (pow_mod_u64(r, 6, c1_u) == target) {
                    root_r = r; found = true; break;
                }
            }
            if (found) break;
        }
        c1_u += 2;
    }

    uint64_t m_mod = BN_mod_word(m, c1_u);
    uint64_t delta = (root_r + c1_u - m_mod) % c1_u;
    P->c0 = BN_dup(m);
    BN_add_word(P->c0, delta);

    // Exact recursive expansion in (c0, c1): F(c0, c1) == N identically!
    BIGNUM* c0_pow[7];
    c0_pow[0] = BN_new(); BN_one(c0_pow[0]);
    for (int i = 1; i <= 6; i++) {
        c0_pow[i] = BN_new();
        BN_mul(c0_pow[i], c0_pow[i - 1], P->c0, ctx);
    }
    BIGNUM* R = BN_new();
    BN_mul(t1, P->a[6], c0_pow[6], ctx);
    BN_sub(R, P->N, t1);
    BIGNUM* rem = BN_new();
    BN_div(R, rem, R, P->c1, ctx);
    if (!BN_is_zero(rem)) { fprintf(stderr, "FATAL: c1 does not divide R6!\n"); exit(1); }

    for (int i = 5; i >= 1; i--) {
        BIGNUM* qi = BN_new();
        BN_div(qi, NULL, R, c0_pow[i], ctx);
        BIGNUM* c0i_m = BN_new(); BN_nnmod(c0i_m, c0_pow[i], P->c1, ctx);
        BIGNUM* inv_c0i = BN_mod_inverse(NULL, c0i_m, P->c1, ctx);
        BIGNUM* R_m = BN_new(); BN_nnmod(R_m, R, P->c1, ctx);
        BIGNUM* target_m = BN_new(); BN_mod_mul(target_m, R_m, inv_c0i, P->c1, ctx);
        BIGNUM* qi_m = BN_new(); BN_nnmod(qi_m, qi, P->c1, ctx);
        BIGNUM* diff = BN_new(); BN_mod_sub(diff, target_m, qi_m, P->c1, ctx);
        BIGNUM* half_c1 = BN_new(); BN_rshift1(half_c1, P->c1);
        if (BN_cmp(diff, half_c1) > 0) BN_sub(diff, diff, P->c1);
        P->a[i] = BN_new();
        BN_add(P->a[i], qi, diff);

        BN_mul(t1, P->a[i], c0_pow[i], ctx);
        BN_sub(R, R, t1);
        BN_div(R, rem, R, P->c1, ctx);
        if (!BN_is_zero(rem)) { fprintf(stderr, "FATAL: c1 does not divide R%d!\n", i); exit(1); }
        BN_free(qi); BN_free(c0i_m); BN_free(inv_c0i); BN_free(R_m);
        BN_free(target_m); BN_free(qi_m); BN_free(diff); BN_free(half_c1);
    }
    P->a[0] = BN_dup(R);

    for (int i = 0; i <= 6; i++) P->af[i] = bn_to_double(P->a[i]);
    P->c0f = bn_to_double(P->c0);
    P->c1f = bn_to_double(P->c1);
    P->s0 = optimal_skew_d6(P->af, 1e4);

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
    add_scaled(ar[0], P->c0, -u);
    add_scaled(ar[1], P->c1, u);
    add_scaled(ar[1], P->c0, -v);
    add_scaled(ar[2], P->c1, v);
    add_scaled(ar[2], P->c0, -w);
    add_scaled(ar[3], P->c1, w);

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
    BN_free(P->N); BN_free(P->c0); BN_free(P->c1);
    for (int i = 0; i <= 6; i++) BN_free(P->a[i]);
}

static inline int norm_mod(int64_t x, int m) {
    int r = (int)(x % m);
    return (r < 0) ? r + m : r;
}

static double cpu_exact_alpha(const Poly6* P, int64_t u, int64_t v, int64_t w) {
    double alpha = 0.0;
    for (int j = 0; j < 5; j++) {
        int p = h_primes_2000[j];
        int p2 = p * p;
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

static double cpu_exact_murphy_e(const Poly6* P, int64_t u, int64_t v, int64_t w, double* out_alpha = nullptr) {
    double ar[7];
    for (int i = 0; i <= 6; i++) ar[i] = P->af[i];
    ar[0] -= (double)u * P->c0f;
    ar[1] += (double)u * P->c1f - (double)v * P->c0f;
    ar[2] += (double)v * P->c1f - (double)w * P->c0f;
    ar[3] += (double)w * P->c1f;
    double alpha = cpu_exact_alpha(P, u, v, w);
    if (out_alpha) *out_alpha = alpha;
    double s = optimal_skew_d6(ar, P->s0);
    double sx = sqrt(SIEVE_AREA * s);
    double sy = sqrt(SIEVE_AREA / s);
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
        double ug = log(fabs(gv) + 1.0) / B2_LOG;
        sum += rho_eval(uf, h_rho_table) * rho_eval(ug, h_rho_table);
    }
    return sum / (double)MURPHY_K;
}

struct Cand { double score; int64_t u, v, w; };

static int mod_inv(int a, int p) {
    int t = 0, nt = 1, r = p, nr = (a % p + p) % p;
    while (nr != 0) { int q = r / nr; int tmp = t; t = nt; nt = tmp - q * nt; tmp = r; r = nr; nr = tmp - q * nr; }
    return (t < 0) ? t + p : t;
}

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
        int idxs[2] = {i1, i2};
        float scs[2] = {b1, b2};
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

struct GpuPolyData {
    float af_norm[7];
    float c0_norm, c1_norm;
    float log_scale;
    float skews[5];
    int n_skews;
    double af64[7];
    double c0_64, c1_64, s0_64;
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
            float b[7];
            b[0] = a[0] * (is * is * is);
            b[1] = a[1] * (is * is);
            b[2] = a[2] * is;
            b[3] = a[3];
            b[4] = a[4] * s;
            b[5] = a[5] * (s * s);
            b[6] = a[6] * (s * s * s);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i <= 6; i++) {
                #pragma unroll
                for (int j = i; j <= 6; j += 2) {
                    float m = 1.0f / ((float)(i + j + 1) * (float)(13 - i - j));
                    float term = b[i] * b[j] * m;
                    acc += (i == j) ? term : 2.0f * term;
                }
            }
            float ll2 = 0.5f * logf(acc + 1e-38f) + D->log_scale;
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
        s_opt_s = optimal_skew_d6(s_ar, D->s0_64);
    }
    __syncthreads();

    double sx = sqrt(SIEVE_AREA * s_opt_s);
    double sy = sqrt(SIEVE_AREA / s_opt_s);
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
        double ug = log(fabs(gv) + 1.0) / B2_LOG;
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
    double sieve_ms;
    double rescore_ms;
    double total_ms;
};

static GpuRunStats run_full_gpu(const Poly6* P, int n_skews, int n_v, int n_w, int top_k,
                                GpuPolyData* d_poly, SliceWinner* d_out,
                                SliceWinner* d_fin, double* d_E,
                                std::vector<SliceWinner>& h_out) {
    double t_start = now_ms();
    GpuPolyData h_poly;
    double max_c = 1.0;
    for (int i = 0; i <= 6; i++) max_c = fmax(max_c, fabs(P->af[i]));
    max_c = fmax(max_c, fabs(P->c0f));
    max_c = fmax(max_c, fabs(P->c1f));
    int exp2 = 0;
    frexp(max_c, &exp2);
    double inv_scale = ldexp(1.0, -exp2);
    h_poly.log_scale = (float)(exp2 * log(2.0));
    for (int i = 0; i <= 6; i++) {
        h_poly.af_norm[i] = (float)(P->af[i] * inv_scale);
        h_poly.af64[i] = P->af[i];
    }
    h_poly.c0_norm = (float)(P->c0f * inv_scale);
    h_poly.c1_norm = (float)(P->c1f * inv_scale);
    h_poly.c0_64 = P->c0f; h_poly.c1_64 = P->c1f; h_poly.s0_64 = P->s0;
    h_poly.n_skews = n_skews;
    if (n_skews == 1) {
        h_poly.skews[0] = (float)P->s0;
    } else {
        float mults[5] = {0.5f, 0.70710678f, 1.0f, 1.41421356f, 2.0f};
        for (int i = 0; i < 5; i++) h_poly.skews[i] = (float)(P->s0 * mults[i]);
    }
    memcpy(h_poly.a_mod_p2, P->a_mod_p2, sizeof(h_poly.a_mod_p2));
    memcpy(h_poly.c0_mod_p2, P->c0_mod_p2, sizeof(h_poly.c0_mod_p2));
    memcpy(h_poly.c1_mod_p2, P->c1_mod_p2, sizeof(h_poly.c1_mod_p2));
    memcpy(h_poly.a_mod_p, P->a_mod_p, sizeof(h_poly.a_mod_p));
    memcpy(h_poly.c0_mod_p, P->c0_mod_p, sizeof(h_poly.c0_mod_p));
    memcpy(h_poly.c1_mod_p, P->c1_mod_p, sizeof(h_poly.c1_mod_p));

    for (int s = 0; s < NUM_SIEVE_PRIMES; s++) {
        int pi = s + 2;
        int p = h_primes_2000[pi];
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

    float ms_sieve = 0.0f, ms_rescore = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_sieve, ev0, ev1));
    CUDA_CHECK(cudaEventElapsedTime(&ms_rescore, ev2, ev3));
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev2)); CUDA_CHECK(cudaEventDestroy(ev3));

    GpuRunStats st;
    st.best_E = h_E[best_i];
    st.best_u = h_out[best_i].u;
    st.best_v = h_out[best_i].v;
    st.best_w = h_out[best_i].w;
    st.sieve_ms = ms_sieve;
    st.rescore_ms = ms_rescore;
    st.total_ms = now_ms() - t_start;
    return st;
}

static double paired_t_stat(const std::vector<double>& a, const std::vector<double>& b) {
    int n = (int)a.size();
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += (a[i] - b[i]);
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) { double d = (a[i] - b[i]) - mean; var += d * d; }
    var /= (n - 1);
    return (var > 0.0) ? mean / sqrt(var / n) : 0.0;
}

int main() {
    init_primes_and_rho();
    const int N_POLYS = 20;
    const int N_V = 1024, N_W = 512;
    const int TOP_K = 256;
    const double CPU_BUDGET_MS = 500.0;
    const double CANDS_PER_POLY = (double)N_V * N_W * 33.0;

    GpuPolyData* d_poly = nullptr;
    SliceWinner* d_out = nullptr;
    SliceWinner* d_fin = nullptr;
    double* d_E = nullptr;
    CUDA_CHECK(cudaMalloc(&d_poly, sizeof(GpuPolyData)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)N_V * N_W * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_fin, TOP_K * sizeof(SliceWinner)));
    CUDA_CHECK(cudaMalloc(&d_E, TOP_K * sizeof(double)));
    std::vector<SliceWinner> h_out((size_t)N_V * N_W);

    Poly6 warm;
    make_rsa768_poly(&warm, 0xCAFEBABE12345678ULL);
    run_full_gpu(&warm, 5, 128, 64, 64, d_poly, d_out, d_fin, d_E, h_out);
    free_poly6(&warm);

    std::vector<double> e_cpu(N_POLYS), e_fix(N_POLYS), e_ms(N_POLYS);
    double tot_cpu_ms = 0, tot_fix_ms = 0, tot_ms_ms = 0;
    double tot_sieve_ms = 0, tot_rescore_ms = 0;
    int bn_verified = 0, wins_vs_cpu = 0, wins_vs_fix = 0;
    double max_rel_err = 0.0;
    double log_ratio_cpu = 0.0, log_ratio_fix = 0.0;

    printf("Running 20-Polynomial RSA-768 Full-GPU Proof (CPU=%.0fms vs GPU 1024x512=%.2fM cands + Top-%d GPU Murphy E)...\n",
           CPU_BUDGET_MS, CANDS_PER_POLY / 1e6, TOP_K);
    fflush(stdout);

    for (int i = 0; i < N_POLYS; i++) {
        Poly6 P;
        make_rsa768_poly(&P, 0x9E3779B97F4A7C15ULL * (uint64_t)(i + 1));

        double t0 = now_ms();
        int64_t cu = 0, cv = 0;
        e_cpu[i] = run_cpu_c0_baseline(&P, CPU_BUDGET_MS, &cu, &cv);
        tot_cpu_ms += (now_ms() - t0);

        GpuRunStats sf = run_full_gpu(&P, 1, N_V, N_W, TOP_K, d_poly, d_out, d_fin, d_E, h_out);
        e_fix[i] = sf.best_E;
        tot_fix_ms += sf.total_ms;

        GpuRunStats sm = run_full_gpu(&P, 5, N_V, N_W, TOP_K, d_poly, d_out, d_fin, d_E, h_out);
        e_ms[i] = sm.best_E;
        tot_ms_ms += sm.total_ms;
        tot_sieve_ms += sm.sieve_ms;
        tot_rescore_ms += sm.rescore_ms;

        if (verify_rotated_bignum(&P, sm.best_u, sm.best_v, sm.best_w)) bn_verified++;
        double cpu_check_E = cpu_exact_murphy_e(&P, sm.best_u, sm.best_v, sm.best_w);
        double rel_err = fabs(sm.best_E - cpu_check_E) / fmax(cpu_check_E, 1e-300);
        if (rel_err > max_rel_err) max_rel_err = rel_err;

        if (e_ms[i] > e_cpu[i]) wins_vs_cpu++;
        if (e_ms[i] > e_fix[i]) wins_vs_fix++;
        log_ratio_cpu += log(e_ms[i] / fmax(e_cpu[i], 1e-300));
        log_ratio_fix += log(e_ms[i] / fmax(e_fix[i], 1e-300));

        printf("  Poly %02d/20 | CPU=%.4e | GPU-Fix=%.4e | GPU-MS=%.4e (sieve=%.1fms, gpuE=%.2fms, tot=%.1fms) | relErr=%.2e\n",
               i + 1, e_cpu[i], e_fix[i], e_ms[i], sm.sieve_ms, sm.rescore_ms, sm.total_ms, rel_err);
        fflush(stdout);
        free_poly6(&P);
    }

    double avg_cpu = 0, avg_fix = 0, avg_ms = 0;
    for (int i = 0; i < N_POLYS; i++) { avg_cpu += e_cpu[i]; avg_fix += e_fix[i]; avg_ms += e_ms[i]; }
    avg_cpu /= N_POLYS; avg_fix /= N_POLYS; avg_ms /= N_POLYS;
    double avg_sieve = tot_sieve_ms / N_POLYS;
    double avg_rescore = tot_rescore_ms / N_POLYS;
    double avg_tot_ms = tot_ms_ms / N_POLYS;
    double avg_tot_fix = tot_fix_ms / N_POLYS;
    double avg_tot_cpu = tot_cpu_ms / N_POLYS;

    printf("\n==================================================================================================\n");
    printf("20-POLYNOMIAL RSA-768 FULL-GPU PROOF (P=36, ku=16, 1024x512 = 17.30M cands/poly, Top-256 GPU Murphy E)\n");
    printf("==================================================================================================\n");
    printf("  CPU C0 Baseline (500ms)          : avg E = %.4e | avg total = %6.2f ms\n", avg_cpu, avg_tot_cpu);
    printf("  Full-GPU Fixed-s0  (n_skews=1)   : avg E = %.4e | avg total = %6.2f ms\n", avg_fix, avg_tot_fix);
    printf("  Full-GPU MultiSkew (n_skews=5)   : avg E = %.4e | avg total = %6.2f ms (sieve=%.2f ms, GPU_MurphyE=%.2f ms, %.1fM cand/s)\n",
           avg_ms, avg_tot_ms, avg_sieve, avg_rescore, (CANDS_PER_POLY / 1e6) / (avg_sieve / 1000.0));
    printf("  >>> Full-GPU MS vs CPU C0 (500ms): Ratio = %.3fx | GeomMean = %.3fx | Wins = %d/20 | paired t = %+.2f | Wall-Time Speedup = %.2fx <<<\n",
           avg_ms / avg_cpu, exp(log_ratio_cpu / N_POLYS), wins_vs_cpu, paired_t_stat(e_ms, e_cpu), avg_tot_cpu / avg_tot_ms);
    printf("  >>> Full-GPU MS vs Fixed-s0      : Ratio = %.3fx | GeomMean = %.3fx | Wins = %d/20 | paired t = %+.2f <<<\n",
           avg_ms / avg_fix, exp(log_ratio_fix / N_POLYS), wins_vs_fix, paired_t_stat(e_ms, e_fix));
    printf("  >>> Verification                 : F(c0,c1)==0 mod N: %d/20 | GPU vs CPU max_rel_MurphyE_error = %.2e <<<\n",
           bn_verified, max_rel_err);

    CUDA_CHECK(cudaFree(d_poly)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_fin)); CUDA_CHECK(cudaFree(d_E));
    return 0;
}
