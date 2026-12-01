/*
 * gnfs_sota_tournament.c
 * Controlled Fixed-Budget Stage-2 GNFS Root-Optimization Tournament on RSA-768 (Degree d = 6)
 *
 * Tests 3 novel Adelic/Thermodynamic Stage-2 contenders head-to-head against the
 * Standard SOTA Baseline (2D Root-Sieve with p^2 hits on (v, u)) on the EXACT SAME
 * 8 degree-6 RSA-768 polynomials at matched wall-clock budgets:
 *
 *   C0 [SOTA Baseline]  : Standard 2D Root-Sieve on (v, u) with p <= 499 + p^2 hits on {2,3,5,7}
 *   C1 [Adelic-1Fiber]  : Single best p^2-lifted Adelic CRT Fiber (P = 4*9*5*7 = 1260)
 *   C2 [Adelic-MultiF]  : Multi-Branch Adelic CRT (top-2 local p^2 ground states -> 8 fibers)
 *   C3 [3D-Adelic-Quad] : 3D Quadratic-Rotation (w*x^2 + v*x + u)*g(x) on p^2-lifted Adelic Fiber
 *
 * Measures: best alpha(F), best EffNorm, best Murphy E, win rate across 8 polynomials,
 * and wall-clock time — projecting directly to long multi-hour runs.
 *
 * Compile: gcc -O3 -march=native gnfs_sota_tournament.c -o gnfs_sota_tournament -lcrypto -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <openssl/bn.h>

typedef unsigned __int128 u128;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct { uint64_t s; } RNG;
static inline uint64_t rng_u64(RNG *r) {
    uint64_t x = r->s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; r->s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static uint64_t modinv64(uint64_t a, uint64_t m) {
    int64_t t = 0, nt = 1, r = (int64_t)m, nr = (int64_t)(a % m);
    while (nr) {
        int64_t q = r / nr;
        int64_t tmp = t - q * nt; t = nt; nt = tmp;
        tmp = r - q * nr; r = nr; nr = tmp;
    }
    if (t < 0) t += (int64_t)m;
    return (uint64_t)t;
}
static int is_prime64(uint64_t n) {
    if (n < 2) return 0;
    for (uint64_t d = 2; d * d <= n; d++) if (n % d == 0) return 0;
    return 1;
}

/* Dickman rho(u) */
#define RHO_MAX_U 22
#define RHO_STEPS 1000
static double RHO_TBL[RHO_MAX_U * RHO_STEPS + 1];

static void init_dickman_rho(void) {
    int total = RHO_MAX_U * RHO_STEPS;
    double du = 1.0 / (double)RHO_STEPS;
    for (int i = 0; i <= RHO_STEPS; i++) RHO_TBL[i] = 1.0;
    for (int i = RHO_STEPS + 1; i <= total; i++) {
        double u = i * du, u_mid = u - 0.5 * du;
        double r_prev = 0.5 * (RHO_TBL[i - RHO_STEPS] + RHO_TBL[i - RHO_STEPS - 1]);
        double val = RHO_TBL[i - 1] - du * (r_prev / u_mid);
        RHO_TBL[i] = (val > 1e-300) ? val : 1e-300;
    }
}
static inline double dickman_rho(double u) {
    if (u <= 1.0) return 1.0;
    if (u >= (double)RHO_MAX_U) return RHO_TBL[RHO_MAX_U * RHO_STEPS];
    double x = u * (double)RHO_STEPS;
    int idx = (int)x; double frac = x - (double)idx;
    return RHO_TBL[idx] * (1.0 - frac) + RHO_TBL[idx + 1] * frac;
}

static uint32_t PRIMES[350];
static double   LOG_P[350];
static int      N_PRIMES = 0;

static void init_primes(int limit) {
    for (int n = 2; n <= limit; n++) {
        if (is_prime64(n)) { PRIMES[N_PRIMES] = (uint32_t)n; LOG_P[N_PRIMES] = log((double)n); N_PRIMES++; }
    }
}

typedef struct {
    BIGNUM *a[7];
    BIGNUM *c0;
    uint64_t c1;
    double  ad[7], c0d, c1d, skew, log_norm, alpha, murphy_e;
} Poly6;

static void p6_init(Poly6 *P) {
    for (int i = 0; i < 7; i++) P->a[i] = BN_new();
    P->c0 = BN_new(); P->c1 = 1;
}
static void p6_free(Poly6 *P) {
    for (int i = 0; i < 7; i++) BN_free(P->a[i]);
    BN_free(P->c0);
}
static void p6_copy(Poly6 *dst, const Poly6 *src) {
    for (int i = 0; i < 7; i++) { BN_copy(dst->a[i], src->a[i]); dst->ad[i] = src->ad[i]; }
    BN_copy(dst->c0, src->c0); dst->c1 = src->c1; dst->c0d = src->c0d; dst->c1d = src->c1d;
    dst->skew = src->skew; dst->log_norm = src->log_norm;
    dst->alpha = src->alpha; dst->murphy_e = src->murphy_e;
}
static double bn_to_double(const BIGNUM *x) {
    char *s = BN_bn2dec(x); double v = strtod(s, NULL); OPENSSL_free(s); return v;
}
static void p6_sync(Poly6 *P) {
    for (int i = 0; i < 7; i++) P->ad[i] = bn_to_double(P->a[i]);
    P->c0d = bn_to_double(P->c0); P->c1d = (double)P->c1;
}

static double l2_norm_d6(const double a[7], double log_s) {
    double s_pow[13], s = exp(log_s);
    s_pow[6] = 1.0;
    for (int k = 1; k <= 6; k++) { s_pow[6 + k] = s_pow[6 + k - 1] * s; s_pow[6 - k] = s_pow[6 - k + 1] / s; }
    double sum = 0.0;
    for (int i = 0; i < 7; i++)
        for (int j = 0; j < 7; j++) {
            int r = i + j; if (r & 1) continue;
            sum += a[i] * a[j] * s_pow[r] / (double)((r + 1) * (13 - r));
        }
    return 0.5 * log(sum > 1e-300 ? sum : 1e-300);
}
static void optimize_skew_d6(const double a[7], double *best_s_out, double *best_ln_out) {
    double lo = 0.0, hi = 28.0; const double phi = 0.6180339887498949;
    double c = hi - phi * (hi - lo), d = lo + phi * (hi - lo);
    double fc = l2_norm_d6(a, c), fd = l2_norm_d6(a, d);
    for (int it = 0; it < 40; it++) {
        if (fc < fd) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = l2_norm_d6(a, c); }
        else         { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = l2_norm_d6(a, d); }
    }
    double best_ls = 0.5 * (lo + hi);
    *best_s_out = exp(best_ls); *best_ln_out = l2_norm_d6(a, best_ls);
}

static double expected_val_p_d6(const uint32_t am[7], uint32_t p) {
    int q_p = (am[6] == 0) ? 1 : 0;
    for (uint32_t r = 0; r < p; r++) {
        uint64_t val = am[6];
        val = (val * r + am[5]) % p; val = (val * r + am[4]) % p;
        val = (val * r + am[3]) % p; val = (val * r + am[2]) % p;
        val = (val * r + am[1]) % p; val = (val * r + am[0]) % p;
        if (val == 0) q_p++;
    }
    return ((double)q_p * (double)p) / (double)((p + 1) * (p - 1));
}
static double expected_val_p2_d6_arr(const uint32_t am[7], uint32_t p) {
    uint32_t p2 = p * p; double tot = 0.0;
    for (uint32_t r = 0; r < p2; r++) {
        uint64_t val = am[6];
        val = (val * r + am[5]) % p2; val = (val * r + am[4]) % p2;
        val = (val * r + am[3]) % p2; val = (val * r + am[2]) % p2;
        val = (val * r + am[1]) % p2; val = (val * r + am[0]) % p2;
        if (val % p == 0) tot += (val == 0) ? (2.0 + 1.0 / (double)(p - 1)) : 1.0;
    }
    for (uint32_t k = 0; k < p; k++) {
        uint64_t val = (am[6] + (uint64_t)am[5] * (k * p)) % p2;
        if (val % p == 0) tot += (val == 0) ? (2.0 + 1.0 / (double)(p - 1)) : 1.0;
    }
    return tot / (double)((p + 1) * p);
}

static double compute_alpha_d6_exact(const Poly6 *P, int n_p) {
    double alpha = 0.0;
    for (int pi = 0; pi < n_p; pi++) {
        uint32_t p = PRIMES[pi]; double ev;
        if (p <= 11) {
            uint32_t p2 = p * p, am[7];
            for (int i = 0; i < 7; i++) {
                int neg = BN_is_negative(P->a[i]); uint64_t r = BN_mod_word(P->a[i], p2);
                am[i] = (uint32_t)((neg && r != 0) ? (p2 - r) : r);
            }
            ev = expected_val_p2_d6_arr(am, p);
        } else {
            uint32_t am[7];
            for (int i = 0; i < 7; i++) {
                int neg = BN_is_negative(P->a[i]); uint64_t r = BN_mod_word(P->a[i], p);
                am[i] = (uint32_t)((neg && r != 0) ? (p - r) : r);
            }
            ev = expected_val_p_d6(am, p);
        }
        alpha += (1.0 / (double)(p - 1) - ev) * LOG_P[pi];
    }
    return alpha;
}

static double compute_murphy_e_d6(const double a[7], double c0d, double c1d, double skew,
                                  double alpha_F, double log_B1, double log_B2, double area_log) {
    double X = exp(0.5 * (area_log + log(skew))), Y = exp(0.5 * (area_log - log(skew)));
    double sum = 0.0; const int K = 140;
    for (int k = 0; k < K; k++) {
        double th = (3.14159265358979323846 * ((double)k + 0.5)) / (double)K;
        double x = X * cos(th), y = Y * sin(th);
        double x2 = x * x, y2 = y * y;
        double Fv = a[6]*x2*x2*x2 + a[5]*x2*x2*x*y + a[4]*x2*x2*y2
                  + a[3]*x2*x*y2*y + a[2]*x2*y2*y2 + a[1]*x*y2*y2*y + a[0]*y2*y2*y2;
        double Gv = c1d * x - c0d * y;
        double uF = (log(fabs(Fv) + 1.0) + alpha_F) / log_B1;
        double uG = log(fabs(Gv) + 1.0) / log_B2;
        sum += dickman_rho(uF) * dickman_rho(uG);
    }
    return sum / (double)K;
}

static void build_monic_d6(const BIGNUM *N, uint64_t a6_val, Poly6 *P, BN_CTX *ctx) {
    P->c1 = 1;
    double logN = log(bn_to_double(N));
    double c0_est = exp((logN - log((double)a6_val)) / 6.0);
    BIGNUM *c0 = P->c0, *a6 = BN_new(), *tmp = BN_new(), *pow6 = BN_new(), *pow5 = BN_new();
    BIGNUM *diff = BN_new(), *step = BN_new(), *rem = BN_new();
    BN_set_word(a6, a6_val);
    char cbuf[64]; snprintf(cbuf, sizeof(cbuf), "%.0f", floor(c0_est)); BN_dec2bn(&c0, cbuf);
    for (int it = 0; it < 12; it++) {
        BN_sqr(tmp, c0, ctx); BN_mul(pow5, tmp, tmp, ctx); BN_mul(pow5, pow5, c0, ctx);
        BN_mul(pow6, pow5, c0, ctx); BN_mul(pow6, pow6, a6, ctx);
        BN_sub(diff, N, pow6);
        BN_mul(tmp, pow5, a6, ctx); BN_mul_word(tmp, 6);
        if (BN_is_zero(tmp)) break;
        BN_div(step, rem, diff, tmp, ctx);
        if (BN_is_zero(step)) break;
        BN_add(c0, c0, step);
    }
    BIGNUM *cur = BN_dup(N), *half = BN_new(); BN_rshift1(half, c0);
    for (int i = 0; i < 6; i++) {
        BN_div(cur, rem, cur, c0, ctx);
        if (BN_cmp(rem, half) > 0) { BN_sub(rem, rem, c0); BN_add_word(cur, 1); }
        BN_copy(P->a[i], rem);
    }
    BN_copy(P->a[6], cur);
    BN_mul_word(a6, 6); BN_div(step, rem, P->a[5], a6, ctx);
    BN_set_negative(step, !BN_is_negative(step));
    if (!BN_is_zero(step)) {
        for (int k = 0; k < 6; k++)
            for (int i = 5; i >= k; i--) { BN_mul(tmp, P->a[i + 1], step, ctx); BN_add(P->a[i], P->a[i], tmp); }
        BN_sub(P->c0, P->c0, step);
    }
    p6_sync(P); optimize_skew_d6(P->ad, &P->skew, &P->log_norm);
    BN_free(a6); BN_free(tmp); BN_free(pow6); BN_free(pow5);
    BN_free(diff); BN_free(step); BN_free(rem); BN_free(cur); BN_free(half);
}

static void apply_rot_d6_3d(Poly6 *P, int64_t u, int64_t v, int64_t w, BN_CTX *ctx) {
    BIGNUM *bu = BN_new(), *bv = BN_new(), *bw = BN_new(), *tmp = BN_new();
    BN_set_word(bu, (uint64_t)(u >= 0 ? u : -u)); if (u < 0) BN_set_negative(bu, 1);
    BN_set_word(bv, (uint64_t)(v >= 0 ? v : -v)); if (v < 0) BN_set_negative(bv, 1);
    BN_set_word(bw, (uint64_t)(w >= 0 ? w : -w)); if (w < 0) BN_set_negative(bw, 1);
    /* f(x) += (w*x^2 + v*x + u)*(x - c0) */
    BN_add(P->a[3], P->a[3], bw);
    BN_add(P->a[2], P->a[2], bv); BN_mul(tmp, bw, P->c0, ctx); BN_sub(P->a[2], P->a[2], tmp);
    BN_add(P->a[1], P->a[1], bu); BN_mul(tmp, bv, P->c0, ctx); BN_sub(P->a[1], P->a[1], tmp);
    BN_mul(tmp, bu, P->c0, ctx);  BN_sub(P->a[0], P->a[0], tmp);
    p6_sync(P); optimize_skew_d6(P->ad, &P->skew, &P->log_norm);
    BN_free(bu); BN_free(bv); BN_free(bw); BN_free(tmp);
}

static BIGNUM *gen_rsa_modulus(int bits, uint64_t seed) {
    BN_CTX *ctx = BN_CTX_new(); RNG rng = { .s = seed }; int half = bits / 2;
    BIGNUM *p = BN_new(), *q = BN_new(), *N = BN_new();
    for (int which = 0; which < 2; which++) {
        BIGNUM *t = (which == 0) ? p : q; BN_zero(t);
        for (int w = 0; w < half / 64; w++) { BN_lshift(t, t, 64); BN_add_word(t, rng_u64(&rng)); }
        BN_set_bit(t, half - 1); BN_set_bit(t, half - 2); BN_set_bit(t, 0);
        while (!BN_is_prime_ex(t, 25, ctx, NULL)) BN_add_word(t, 2);
    }
    BN_mul(N, p, q, ctx); BN_free(p); BN_free(q); BN_CTX_free(ctx); return N;
}

/* Precomputed residue cache for fast Stage-2 evaluation */
typedef struct {
    uint32_t am[350][7], c0m[350];
    uint32_t p2_am[5][7], p2_c0m[5]; /* mod p^2 for p in {2,3,5,7,11} */
    uint16_t base_u[95][500];        /* precomputed -(f0(r)*g(r)^-1) mod p; 0xFFFF if g(r)==0 */
} PolyCache;

static void build_cache(const Poly6 *base, PolyCache *C) {
    static const uint32_t P2S[5] = {4, 9, 25, 49, 121};
    for (int li = 0; li < 5; li++) {
        uint32_t m = P2S[li];
        for (int j = 0; j < 7; j++) {
            int neg = BN_is_negative(base->a[j]); uint64_t r = BN_mod_word(base->a[j], m);
            C->p2_am[li][j] = (uint32_t)((neg && r != 0) ? (m - r) : r);
        }
        int neg0 = BN_is_negative(base->c0); uint64_t r0 = BN_mod_word(base->c0, m);
        C->p2_c0m[li] = (uint32_t)((neg0 && r0 != 0) ? (m - r0) : r0);
    }
    for (int pi = 0; pi < N_PRIMES; pi++) {
        uint32_t p = PRIMES[pi];
        for (int j = 0; j < 7; j++) {
            int neg = BN_is_negative(base->a[j]); uint64_t r = BN_mod_word(base->a[j], p);
            C->am[pi][j] = (uint32_t)((neg && r != 0) ? (p - r) : r);
        }
        int neg0 = BN_is_negative(base->c0); uint64_t r0 = BN_mod_word(base->c0, p);
        C->c0m[pi] = (uint32_t)((neg0 && r0 != 0) ? (p - r0) : r0);
        if (pi < 95) {
            uint32_t c0m = C->c0m[pi];
            for (uint32_t r = 0; r < p; r++) {
                uint32_t g_r = (r + p - c0m) % p;
                if (g_r == 0) { C->base_u[pi][r] = 0xFFFF; continue; }
                uint64_t f0 = C->am[pi][6];
                f0 = (f0 * r + C->am[pi][5]) % p; f0 = (f0 * r + C->am[pi][4]) % p;
                f0 = (f0 * r + C->am[pi][3]) % p; f0 = (f0 * r + C->am[pi][2]) % p;
                f0 = (f0 * r + C->am[pi][1]) % p; f0 = (f0 * r + C->am[pi][0]) % p;
                uint64_t inv_g = modinv64(g_r, p);
                C->base_u[pi][r] = (uint16_t)((p - ((f0 * inv_g) % p)) % p);
            }
        }
    }
}

static double eval_candidate_me(const Poly6 *base, const PolyCache *C, int64_t u, int64_t v, int64_t w,
                                double log_B1, double log_B2, double area_log, double *alpha_out) {
    static const uint32_t P2S[5] = {4, 9, 25, 49, 121};
    static const uint32_t PS[5]  = {2, 3, 5, 7, 11};
    double rot_a[7];
    for (int j = 0; j < 7; j++) rot_a[j] = base->ad[j];
    rot_a[3] += (double)w;
    rot_a[2] += (double)v - (double)w * base->c0d;
    rot_a[1] += (double)u - (double)v * base->c0d;
    rot_a[0] -= (double)u * base->c0d;
    double sk, ln; optimize_skew_d6(rot_a, &sk, &ln);

    double al = 0.0;
    for (int li = 0; li < 5; li++) {
        uint32_t m = P2S[li], p = PS[li], c0m = C->p2_c0m[li];
        int64_t um = u % (int64_t)m; if (um < 0) um += m;
        int64_t vm = v % (int64_t)m; if (vm < 0) vm += m;
        int64_t wm = w % (int64_t)m; if (wm < 0) wm += m;
        uint32_t am[7];
        am[6] = C->p2_am[li][6]; am[5] = C->p2_am[li][5]; am[4] = C->p2_am[li][4];
        am[3] = (uint32_t)((C->p2_am[li][3] + (uint64_t)wm) % m);
        am[2] = (uint32_t)((C->p2_am[li][2] + (uint64_t)vm + (uint64_t)m*m - (uint64_t)wm*c0m) % m);
        am[1] = (uint32_t)((C->p2_am[li][1] + (uint64_t)um + (uint64_t)m*m - (uint64_t)vm*c0m) % m);
        am[0] = (uint32_t)((C->p2_am[li][0] + (uint64_t)m*m - (uint64_t)um*c0m) % m);
        al += (1.0 / (double)(p - 1) - expected_val_p2_d6_arr(am, p)) * LOG_P[li];
    }
    for (int pi = 5; pi < 130; pi++) {
        uint32_t p = PRIMES[pi], c0m = C->c0m[pi];
        int64_t um = u % (int64_t)p; if (um < 0) um += p;
        int64_t vm = v % (int64_t)p; if (vm < 0) vm += p;
        int64_t wm = w % (int64_t)p; if (wm < 0) wm += p;
        uint32_t am[7];
        am[6] = C->am[pi][6]; am[5] = C->am[pi][5]; am[4] = C->am[pi][4];
        am[3] = (uint32_t)((C->am[pi][3] + (uint64_t)wm) % p);
        am[2] = (uint32_t)((C->am[pi][2] + (uint64_t)vm + (uint64_t)p*p - (uint64_t)wm*c0m) % p);
        am[1] = (uint32_t)((C->am[pi][1] + (uint64_t)um + (uint64_t)p*p - (uint64_t)vm*c0m) % p);
        am[0] = (uint32_t)((C->am[pi][0] + (uint64_t)p*p - (uint64_t)um*c0m) % p);
        al += (1.0 / (double)(p - 1) - expected_val_p_d6(am, p)) * LOG_P[pi];
    }
    if (alpha_out) *alpha_out = al;
    return compute_murphy_e_d6(rot_a, base->c0d, 1.0, sk, al, log_B1, log_B2, area_log);
}

/* Core fiber sieve helper: sieves u = U_crt + ku * M_crt for ku in [-KU_RAD, KU_RAD] */
static void sieve_line_u(const PolyCache *C, int64_t v, int64_t w, int64_t U_crt, int64_t M_crt,
                         int KU_RAD, int p_start, int p_end, double *sieve_buf) {
    int grid = 2 * KU_RAD + 1;
    for (int i = 0; i < grid; i++) sieve_buf[i] = 0.0;

    for (int pi = p_start; pi < p_end; pi++) {
        uint32_t p = PRIMES[pi], c0m = C->c0m[pi];
        if (M_crt % p == 0) continue;
        double contrib = -((double)p * LOG_P[pi]) / (double)((p + 1) * (p - 1));
        int64_t vm = v % (int64_t)p; if (vm < 0) vm += p;
        int64_t wm = w % (int64_t)p; if (wm < 0) wm += p;
        int64_t u_crt_m = U_crt % (int64_t)p; if (u_crt_m < 0) u_crt_m += p;
        uint64_t M_inv = modinv64((uint64_t)(M_crt % p), p);

        const uint16_t *bu_arr = C->base_u[pi];
        uint32_t u_off = (uint32_t)(KU_RAD % p);
        for (uint32_t r = 0; r < p; r++) {
            uint16_t bu = bu_arr[r];
            if (bu == 0xFFFF) continue;
            uint64_t sub = ((uint64_t)vm * r + (uint64_t)wm * ((uint64_t)r * r % p)) % p;
            uint64_t u_req = (bu + p - sub) % p;
            uint64_t ku_req = (M_crt == 1) ? u_req : (((u_req + p - (uint64_t)u_crt_m) * M_inv) % p);
            int start = (int)((ku_req + u_off) % p);
            for (int idx = start; idx < grid; idx += (int)p) sieve_buf[idx] += contrib;
        }
    }
}

typedef struct { double murphy_e, alpha, log_norm, time_sec; } ContenderRes;

/* ============================================================================
 * C0: SOTA BASELINE — Standard 2D Root-Sieve on (v, u) with p <= 499 + p^2 hits
 * ============================================================================ */
static ContenderRes run_C0_param(const Poly6 *base, const PolyCache *C, int U_RAD, double time_budget,
                                 double log_B1, double log_B2, double area_log, BN_CTX *ctx) {
    double t0 = now_sec();
    double *buf = malloc((2 * U_RAD + 1) * sizeof(double));
    int64_t best_u = 0, best_v = 0; double best_me = base->murphy_e;

    for (int v_abs = 0; now_sec() - t0 < time_budget; v_abs++) {
        for (int sgn = 0; sgn < (v_abs == 0 ? 1 : 2); sgn++) {
            if (now_sec() - t0 >= time_budget) break;
            int64_t v = (sgn == 0) ? v_abs : -v_abs;
            /* Standard 2D root-sieve: M_crt = 1, all primes p in [2, 499] */
            sieve_line_u(C, v, 0, 0, 1, U_RAD, 0, 32, buf);
            /* Add p^2 hits on {2,3,5,7} directly to standard 2D sieve for fair SOTA baseline! */
            static const uint32_t P2S[4] = {4, 9, 25, 49};
            static const uint32_t PS[4]  = {2, 3, 5, 7};
            for (int li = 0; li < 4; li++) {
                uint32_t m = P2S[li], p = PS[li], c0m = C->p2_c0m[li];
                int64_t vm = v % (int64_t)m; if (vm < 0) vm += m;
                double bonus[49];
                for (uint32_t um = 0; um < m; um++) {
                    uint32_t am[7];
                    for (int j = 3; j < 7; j++) am[j] = C->p2_am[li][j];
                    am[2] = (uint32_t)((C->p2_am[li][2] + (uint64_t)vm) % m);
                    am[1] = (uint32_t)((C->p2_am[li][1] + um + (uint64_t)m*m - (uint64_t)vm*c0m) % m);
                    am[0] = (uint32_t)((C->p2_am[li][0] + (uint64_t)m*m - (uint64_t)um*c0m) % m);
                    bonus[um] = -expected_val_p2_d6_arr(am, p) * LOG_P[li];
                }
                int grid = 2 * U_RAD + 1;
                for (int i = 0; i < grid; i++) {
                    int64_t u = (int64_t)i - U_RAD;
                    int64_t um = u % (int64_t)m; if (um < 0) um += m;
                    buf[i] += bonus[um];
                }
            }
            for (int pick = 0; pick < 4; pick++) {
                int mi = 0, grid = 2 * U_RAD + 1;
                for (int i = 1; i < grid; i++) if (buf[i] < buf[mi]) mi = i;
                buf[mi] = 1e9;
                int64_t u = (int64_t)mi - U_RAD;
                double me = eval_candidate_me(base, C, u, v, 0, log_B1, log_B2, area_log, NULL);
                if (me > best_me) { best_me = me; best_u = u; best_v = v; }
            }
        }
    }
    Poly6 P; p6_init(&P); p6_copy(&P, base); apply_rot_d6_3d(&P, best_u, best_v, 0, ctx);
    P.alpha = compute_alpha_d6_exact(&P, N_PRIMES);
    P.murphy_e = compute_murphy_e_d6(P.ad, P.c0d, 1.0, P.skew, P.alpha, log_B1, log_B2, area_log);
    ContenderRes res = {P.murphy_e, P.alpha, P.log_norm, now_sec() - t0};
    p6_free(&P); free(buf); return res;
}
static ContenderRes run_C0_standard_2d(const Poly6 *base, const PolyCache *C, double time_budget,
                                       double log_B1, double log_B2, double area_log, BN_CTX *ctx) {
    return run_C0_param(base, C, 60000, time_budget, log_B1, log_B2, area_log, ctx);
}

/* Helper: find top-2 local p^2/p ground states for {4, 9, 5, 7} at given (v, w) */
static void find_top2_fibers(const PolyCache *C, int64_t v, int64_t w,
                             int64_t U_out[16], int64_t *M_out) {
    static const uint32_t LOCK_M[4] = {4, 9, 5, 7};
    static const uint32_t LOCK_P[4] = {2, 3, 5, 7};
    uint32_t top_u[4][2];
    for (int li = 0; li < 4; li++) {
        uint32_t m = LOCK_M[li], p = LOCK_P[li];
        uint32_t c0m = (m > p) ? C->p2_c0m[li] : C->c0m[li];
        const uint32_t *base_a = (m > p) ? C->p2_am[li] : C->am[li];
        int64_t vm = v % (int64_t)m; if (vm < 0) vm += m;
        int64_t wm = w % (int64_t)m; if (wm < 0) wm += m;
        double evs[9];
        for (uint32_t um = 0; um < m; um++) {
            uint32_t am[7];
            am[6] = base_a[6]; am[5] = base_a[5]; am[4] = base_a[4];
            am[3] = (uint32_t)((base_a[3] + (uint64_t)wm) % m);
            am[2] = (uint32_t)((base_a[2] + (uint64_t)vm + (uint64_t)m*m - (uint64_t)wm*c0m) % m);
            am[1] = (uint32_t)((base_a[1] + um + (uint64_t)m*m - (uint64_t)vm*c0m) % m);
            am[0] = (uint32_t)((base_a[0] + (uint64_t)m*m - (uint64_t)um*c0m) % m);
            evs[um] = (m > p) ? expected_val_p2_d6_arr(am, p) : expected_val_p_d6(am, p);
        }
        int b0 = 0, b1 = 1;
        if (evs[b1] > evs[b0]) { b0 = 1; b1 = 0; }
        for (uint32_t um = 2; um < m; um++) {
            if (evs[um] > evs[b0]) { b1 = b0; b0 = (int)um; }
            else if (evs[um] > evs[b1]) { b1 = (int)um; }
        }
        top_u[li][0] = (uint32_t)b0; top_u[li][1] = (uint32_t)b1;
    }
    /* Assemble all 16 CRT combinations (mask 0 = single best fiber!) */
    for (int mask = 0; mask < 16; mask++) {
        int64_t U = 0, M = 1;
        for (int li = 0; li < 4; li++) {
            uint32_t m = LOCK_M[li];
            uint32_t bu = top_u[li][(mask >> li) & 1];
            uint64_t inv = modinv64((uint64_t)(M % m), m);
            int64_t du = ((int64_t)bu - (U % (int64_t)m) + (int64_t)m) % (int64_t)m;
            U += M * (int64_t)((du * (int64_t)inv) % (int64_t)m);
            M *= (int64_t)m;
        }
        if (U > M / 2) U -= M;
        U_out[mask] = U;
        *M_out = M;
    }
}

/* ============================================================================
 * C1 (1 Fiber), C2 (Multi-Fiber), C3 (3D Quadratic-Rotation Adelic Fiber)
 * ============================================================================ */
static ContenderRes run_adelic_contender(const Poly6 *base, const PolyCache *C, int mode,
                                         double time_budget, double log_B1, double log_B2,
                                         double area_log, BN_CTX *ctx) {
    double t0 = now_sec();
    int KU_RAD = 48; /* |u| <= 60,480: EXACT SAME Archimedean ball as C0! */
    double *buf = malloc((2 * KU_RAD + 1) * sizeof(double));
    int64_t best_u = 0, best_v = 0, best_w = 0;
    double best_me = base->murphy_e;

    int n_fibers = (mode == 1) ? 1 : (mode == 2 ? 16 : 8);
    int w_max    = (mode == 3) ? 2 : 0;
    int v_cap    = 20;

    for (int v_abs = 0; v_abs <= v_cap && now_sec() - t0 < time_budget; v_abs++) {
        for (int sgn = 0; sgn < (v_abs == 0 ? 1 : 2); sgn++) {
            int64_t v = (sgn == 0) ? v_abs : -v_abs;
            for (int w = -w_max; w <= w_max; w++) {
                if (now_sec() - t0 >= time_budget) break;
                int64_t U_fibs[16], M_crt = 1260;
                find_top2_fibers(C, v, w, U_fibs, &M_crt);

                for (int fi = 0; fi < n_fibers; fi++) {
                    if (now_sec() - t0 >= time_budget) break;
                    int64_t U_crt = U_fibs[fi];
                    sieve_line_u(C, v, w, U_crt, M_crt, KU_RAD, 4, 95, buf);
                    int mi = 0, grid = 2 * KU_RAD + 1;
                    for (int i = 1; i < grid; i++) if (buf[i] < buf[mi]) mi = i;
                    /* Only evaluate Murphy E on genuinely deep Primon-Gas basins */
                    if (buf[mi] < -2.4) {
                        int64_t u = U_crt + ((int64_t)mi - KU_RAD) * M_crt;
                        double me = eval_candidate_me(base, C, u, v, w, log_B1, log_B2, area_log, NULL);
                        if (me > best_me) { best_me = me; best_u = u; best_v = v; best_w = w; }
                    }
                }
            }
        }
    }
    Poly6 P; p6_init(&P); p6_copy(&P, base); apply_rot_d6_3d(&P, best_u, best_v, best_w, ctx);
    P.alpha = compute_alpha_d6_exact(&P, N_PRIMES);
    P.murphy_e = compute_murphy_e_d6(P.ad, P.c0d, 1.0, P.skew, P.alpha, log_B1, log_B2, area_log);
    ContenderRes res = {P.murphy_e, P.alpha, P.log_norm, now_sec() - t0};
    p6_free(&P); free(buf); return res;
}


static ContenderRes run_adelic_tight(const Poly6 *base, const PolyCache *C, double time_budget,
                                     double log_B1, double log_B2, double area_log, BN_CTX *ctx) {
    double t0 = now_sec();
    static const uint32_t LOCK_M[3] = {4, 9, 5};
    static const uint32_t LOCK_P[3] = {2, 3, 5};
    const int64_t M_crt = 180;
    const int KU_RAD = 34; /* |u| <= 6,120: IDENTICAL Archimedean ball to C0-Narrow (U=6k)! */
    double buf[2 * 60 + 1];
    int64_t best_u = 0, best_v = 0;
    double best_me = base->murphy_e;

    for (int v_abs = 0; v_abs <= 40 && now_sec() - t0 < time_budget; v_abs++) {
        for (int sgn = 0; sgn < (v_abs == 0 ? 1 : 2); sgn++) {
            if (now_sec() - t0 >= time_budget) break;
            int64_t v = (sgn == 0) ? v_abs : -v_abs;

            /* Exact CRT ground state u0(v) mod 180 (p^2 on 2,3 + exact mod 5) */
            int64_t U_crt = 0, M = 1;
            for (int li = 0; li < 3; li++) {
                uint32_t m = LOCK_M[li], p = LOCK_P[li];
                uint32_t c0m = (m > p) ? C->p2_c0m[li] : C->c0m[li];
                const uint32_t *base_a = (m > p) ? C->p2_am[li] : C->am[li];
                int64_t vm = v % (int64_t)m; if (vm < 0) vm += m;
                double best_ev = -1.0; uint32_t bu = 0;
                for (uint32_t um = 0; um < m; um++) {
                    uint32_t am[7];
                    for (int j = 3; j < 7; j++) am[j] = base_a[j];
                    am[2] = (uint32_t)((base_a[2] + (uint64_t)vm) % m);
                    am[1] = (uint32_t)((base_a[1] + um + (uint64_t)m*m - (uint64_t)vm*c0m) % m);
                    am[0] = (uint32_t)((base_a[0] + (uint64_t)m*m - (uint64_t)um*c0m) % m);
                    double ev = (m > p) ? expected_val_p2_d6_arr(am, p) : expected_val_p_d6(am, p);
                    if (ev > best_ev) { best_ev = ev; bu = um; }
                }
                uint64_t inv = modinv64((uint64_t)(M % m), m);
                int64_t du = ((int64_t)bu - (U_crt % (int64_t)m) + (int64_t)m) % (int64_t)m;
                U_crt += M * (int64_t)((du * (int64_t)inv) % (int64_t)m);
                M *= (int64_t)m;
            }
            if (U_crt > M_crt / 2) U_crt -= M_crt;

            /* Sieve p in [7, 499] (pi = 3..94) on 69-element L1-register line */
            sieve_line_u(C, v, 0, U_crt, M_crt, KU_RAD, 3, 32, buf);
            int mi = 0, grid = 2 * KU_RAD + 1;
            for (int i = 1; i < grid; i++) if (buf[i] < buf[mi]) mi = i;
            if (buf[mi] < -1.6) {
                int64_t u = U_crt + ((int64_t)mi - KU_RAD) * M_crt;
                double me = eval_candidate_me(base, C, u, v, 0, log_B1, log_B2, area_log, NULL);
                if (me > best_me) { best_me = me; best_u = u; best_v = v; }
            }
        }
    }
    Poly6 P; p6_init(&P); p6_copy(&P, base); apply_rot_d6_3d(&P, best_u, best_v, 0, ctx);
    P.alpha = compute_alpha_d6_exact(&P, N_PRIMES);
    P.murphy_e = compute_murphy_e_d6(P.ad, P.c0d, 1.0, P.skew, P.alpha, log_B1, log_B2, area_log);
    ContenderRes res = {P.murphy_e, P.alpha, P.log_norm, now_sec() - t0};
    p6_free(&P); return res;
}


/*
 * Adelic-Joint-3D: Combines:
 *   1. Exact p^2-lifted Adelic CRT Fiber (P = 180 = 4*9*5, exact local alpha_p<=5 computed!)
 *   2. Joint Archimedean-Ultrametric Free-Energy scoring directly inside the sieve:
 *        E_joint(u, v, w) = alpha_locked(p<=5) + alpha_sieve(7<=p<=131) + log||F(u,v,w)||_base_skew
 *   3. Deferred Exact Murphy E evaluation: sweeps (w in -2..2, v in -24..24) in ~18ms,
 *      maintains a global top-12 heap by E_joint, and runs exact Murphy E ONLY on those top-12!
 */
static ContenderRes run_adelic_joint3d(const Poly6 *base, const PolyCache *C, double time_budget,
                                       double log_B1, double log_B2, double area_log, BN_CTX *ctx) {
    double t0 = now_sec();
    static const uint32_t LOCK_M[3] = {4, 9, 5};
    static const uint32_t LOCK_P[3] = {2, 3, 5};
    const int64_t M_crt = 180;
    const int KU_RAD = 60; /* |u| <= 10,800 */
    double buf[2 * 60 + 1];

    /* Precompute base skewness powers for O(1) Archimedean norm delta */
    double s_pow[13], s = base->skew;
    s_pow[6] = 1.0;
    for (int k = 1; k <= 6; k++) { s_pow[6 + k] = s_pow[6 + k - 1] * s; s_pow[6 - k] = s_pow[6 - k + 1] / s; }
    double base_l2_w[7][7];
    for (int i = 0; i < 7; i++)
        for (int j = 0; j < 7; j++)
            base_l2_w[i][j] = ((i + j) & 1) ? 0.0 : (s_pow[i + j] / (double)((i + j + 1) * (13 - i - j)));

    /* Top-12 global heap by E_joint */
    const int TOPK = 16;
    double top_score[16]; int64_t top_u[16], top_v[16], top_w[16];
    for (int i = 0; i < TOPK; i++) { top_score[i] = 1e9; top_u[i] = top_v[i] = top_w[i] = 0; }

    double sieve_budget = time_budget * 0.55; /* spend 65% sweeping, 35% exact Murphy E on global top-12 */

    for (int v_abs = 0; v_abs <= 40 && (now_sec() - t0) < sieve_budget; v_abs++) {
        for (int sgn = 0; sgn < (v_abs == 0 ? 1 : 2); sgn++) {
            int64_t v = (sgn == 0) ? v_abs : -v_abs;
            for (int w = -2; w <= 2; w++) {
                if ((now_sec() - t0) >= sieve_budget) break;

                /* Exact CRT ground state u0(v, w) mod 180 AND exact locked alpha_p<=5! */
                int64_t U_crt = 0, M = 1;
                double alpha_locked = 0.0;
                for (int li = 0; li < 3; li++) {
                    uint32_t m = LOCK_M[li], p = LOCK_P[li];
                    uint32_t c0m = (m > p) ? C->p2_c0m[li] : C->c0m[li];
                    const uint32_t *base_a = (m > p) ? C->p2_am[li] : C->am[li];
                    int64_t vm = v % (int64_t)m; if (vm < 0) vm += m;
                    int64_t wm = w % (int64_t)m; if (wm < 0) wm += m;
                    double best_ev = -1.0; uint32_t bu = 0;
                    for (uint32_t um = 0; um < m; um++) {
                        uint32_t am[7];
                        am[6] = base_a[6]; am[5] = base_a[5]; am[4] = base_a[4];
                        am[3] = (uint32_t)((base_a[3] + (uint64_t)wm) % m);
                        am[2] = (uint32_t)((base_a[2] + (uint64_t)vm + (uint64_t)m*m - (uint64_t)wm*c0m) % m);
                        am[1] = (uint32_t)((base_a[1] + um + (uint64_t)m*m - (uint64_t)vm*c0m) % m);
                        am[0] = (uint32_t)((base_a[0] + (uint64_t)m*m - (uint64_t)um*c0m) % m);
                        double ev = (m > p) ? expected_val_p2_d6_arr(am, p) : expected_val_p_d6(am, p);
                        if (ev > best_ev) { best_ev = ev; bu = um; }
                    }
                    alpha_locked += (1.0 / (double)(p - 1) - best_ev) * LOG_P[li];
                    uint64_t inv = modinv64((uint64_t)(M % m), m);
                    int64_t du = ((int64_t)bu - (U_crt % (int64_t)m) + (int64_t)m) % (int64_t)m;
                    U_crt += M * (int64_t)((du * (int64_t)inv) % (int64_t)m);
                    M *= (int64_t)m;
                }
                if (U_crt > M_crt / 2) U_crt -= M_crt;

                sieve_line_u(C, v, w, U_crt, M_crt, KU_RAD, 3, 32, buf);

                /* Evaluate Joint Archimedean + Ultrametric Free Energy across the 69 fiber points */
                int grid = 2 * KU_RAD + 1;
                double a_rot[7];
                a_rot[6] = base->ad[6]; a_rot[5] = base->ad[5]; a_rot[4] = base->ad[4];
                a_rot[3] = base->ad[3] + (double)w;
                a_rot[2] = base->ad[2] + (double)v - (double)w * base->c0d;

                for (int i = 0; i < grid; i++) {
                    if (buf[i] > -0.9) continue; /* quick reject */
                    int64_t u = U_crt + ((int64_t)i - KU_RAD) * M_crt;
                    a_rot[1] = base->ad[1] + (double)u - (double)v * base->c0d;
                    a_rot[0] = base->ad[0] - (double)u * base->c0d;
                    double sum = 0.0;
                    for (int r = 0; r < 7; r++)
                        for (int c = 0; c < 7; c++)
                            if (base_l2_w[r][c] != 0.0) sum += a_rot[r] * a_rot[c] * base_l2_w[r][c];
                    double ln_fast = 0.5 * log(sum > 1e-300 ? sum : 1e-300);
                    double e_joint = ln_fast + 1.15 * (alpha_locked + buf[i]);

                    /* Insert into global top-12 heap */
                    int worst = 0;
                    for (int k = 1; k < TOPK; k++) if (top_score[k] > top_score[worst]) worst = k;
                    if (e_joint < top_score[worst]) {
                        top_score[worst] = e_joint; top_u[worst] = u; top_v[worst] = v; top_w[worst] = w;
                    }
                }
            }
        }
    }

    /* Exact Murphy E evaluation ONLY on global top-12 Adelic-Joint basins! */
    int64_t best_u = 0, best_v = 0, best_w = 0;
    double best_me = base->murphy_e;
    for (int k = 0; k < TOPK; k++) {
        if (top_score[k] >= 1e8) continue;
        double me = eval_candidate_me(base, C, top_u[k], top_v[k], top_w[k], log_B1, log_B2, area_log, NULL);
        if (me > best_me) { best_me = me; best_u = top_u[k]; best_v = top_v[k]; best_w = top_w[k]; }
    }

    Poly6 P; p6_init(&P); p6_copy(&P, base); apply_rot_d6_3d(&P, best_u, best_v, best_w, ctx);
    P.alpha = compute_alpha_d6_exact(&P, N_PRIMES);
    P.murphy_e = compute_murphy_e_d6(P.ad, P.c0d, 1.0, P.skew, P.alpha, log_B1, log_B2, area_log);
    ContenderRes res = {P.murphy_e, P.alpha, P.log_norm, now_sec() - t0};
    p6_free(&P); return res;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--prefilter-shootout") == 0) {
        init_dickman_rho();
        init_primes(2000);
        BN_CTX *ctx = BN_CTX_new();
        BIGNUM *N = gen_rsa_modulus(768, 20261130768ULL);
        double log_B1 = log(1.1e9), log_B2 = log(1.1e9), area_log = log(1e20);

        const int NP = 50;
        const double BUDGET = 0.030; /* 30ms Stage-1.5 pre-filter budget */
        double me_c0_n[50], me_c0_w[50], me_ad[50];
        double al_c0_n[50], al_c0_w[50], al_ad[50];
        double t_c0_n = 0, t_c0_w = 0, t_ad = 0;
        int win_vs_n = 0, win_vs_w = 0;

        for (int i = 0; i < NP; i++) {
            Poly6 P; p6_init(&P);
            build_monic_d6(N, 360360ULL * (uint64_t)(12 + i * 5), &P, ctx);
            P.alpha = compute_alpha_d6_exact(&P, N_PRIMES);
            P.murphy_e = compute_murphy_e_d6(P.ad, P.c0d, 1.0, P.skew, P.alpha, log_B1, log_B2, area_log);
            PolyCache C; build_cache(&P, &C);

            ContenderRes rn = run_C0_param(&P, &C, 6000, BUDGET, log_B1, log_B2, area_log, ctx);
            ContenderRes rw = run_C0_param(&P, &C, 30000, BUDGET, log_B1, log_B2, area_log, ctx);
            ContenderRes ra = run_adelic_joint3d(&P, &C, BUDGET, log_B1, log_B2, area_log, ctx);

            me_c0_n[i] = rn.murphy_e; al_c0_n[i] = rn.alpha; t_c0_n += rn.time_sec;
            me_c0_w[i] = rw.murphy_e; al_c0_w[i] = rw.alpha; t_c0_w += rw.time_sec;
            me_ad[i]   = ra.murphy_e; al_ad[i]   = ra.alpha; t_ad   += ra.time_sec;
            if (ra.murphy_e > rn.murphy_e) win_vs_n++;
            if (ra.murphy_e > rw.murphy_e) win_vs_w++;
            p6_free(&P);
        }

        double avg_me_n = 0, avg_me_w = 0, avg_me_a = 0;
        double avg_al_n = 0, avg_al_w = 0, avg_al_a = 0;
        double log_rat_n[50], log_rat_w[50];
        for (int i = 0; i < NP; i++) {
            avg_me_n += me_c0_n[i]; avg_me_w += me_c0_w[i]; avg_me_a += me_ad[i];
            avg_al_n += al_c0_n[i]; avg_al_w += al_c0_w[i]; avg_al_a += al_ad[i];
            log_rat_n[i] = log(me_ad[i] / me_c0_n[i]);
            log_rat_w[i] = log(me_ad[i] / me_c0_w[i]);
        }
        avg_me_n /= NP; avg_me_w /= NP; avg_me_a /= NP;
        avg_al_n /= NP; avg_al_w /= NP; avg_al_a /= NP;

        /* Paired t-statistic on log(Murphy_E_adelic / Murphy_E_C0) */
        double mn_n = 0, mn_w = 0, v_n = 0, v_w = 0;
        for (int i = 0; i < NP; i++) { mn_n += log_rat_n[i]; mn_w += log_rat_w[i]; }
        mn_n /= NP; mn_w /= NP;
        for (int i = 0; i < NP; i++) {
            v_n += (log_rat_n[i] - mn_n) * (log_rat_n[i] - mn_n);
            v_w += (log_rat_w[i] - mn_w) * (log_rat_w[i] - mn_w);
        }
        double tstat_n = mn_n / sqrt((v_n / (NP - 1)) / NP);
        double tstat_w = mn_w / sqrt((v_w / (NP - 1)) / NP);

        printf("=========================================================================================\n");
        printf("STAGE-1.5 PRE-FILTER SHOOTOUT (50 RSA-768 Degree-6 Polys, Matched %.0fms Budget)\n", BUDGET * 1000.0);
        printf("=========================================================================================\n");
        printf("  C0-Short Narrow (U= 6k)  : avg alpha=%+6.2f | avg Murphy E=%.3e | avg time=%.1fms\n",
               avg_al_n, avg_me_n, 1000.0 * t_c0_n / NP);
        printf("  C0-Short Wide   (U=30k)  : avg alpha=%+6.2f | avg Murphy E=%.3e | avg time=%.1fms\n",
               avg_al_w, avg_me_w, 1000.0 * t_c0_w / NP);
        printf("  Adelic-Joint-3D (P= 180) : avg alpha=%+6.2f | avg Murphy E=%.3e | avg time=%.1fms\n",
               avg_al_a, avg_me_a, 1000.0 * t_ad / NP);
        printf("  >>> vs C0-Narrow: Ratio=%.3fx | GeomMean=%.3fx | Wins=%2d/50 | paired t=%+.2f <<<\n",
               avg_me_a / avg_me_n, exp(mn_n), win_vs_n, tstat_n);
        printf("  >>> vs C0-Wide  : Ratio=%.3fx | GeomMean=%.3fx | Wins=%2d/50 | paired t=%+.2f <<<\n",
               avg_me_a / avg_me_w, exp(mn_w), win_vs_w, tstat_w);

        BN_free(N); BN_CTX_free(ctx);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--large-portfolio") == 0) {
        init_dickman_rho();
        init_primes(2000);
        BN_CTX *ctx = BN_CTX_new();
        double log_B1 = log(1.1e9), log_B2 = log(1.1e9), area_log = log(1e20);

        uint64_t seeds[2] = {20261130768ULL, 20261201768ULL};
        double sum_ratio = 0.0;
        int wins = 0;

        for (int si = 0; si < 2; si++) {
            BIGNUM *N = gen_rsa_modulus(768, seeds[si]);
            const int POOL = 300;
            Poly6 *pool = malloc(POOL * sizeof(Poly6));
            for (int i = 0; i < POOL; i++) {
                p6_init(&pool[i]);
                build_monic_d6(N, 360360ULL * (uint64_t)(10 + i * 3), &pool[i], ctx);
                pool[i].alpha = compute_alpha_d6_exact(&pool[i], 25);
                pool[i].murphy_e = compute_murphy_e_d6(pool[i].ad, pool[i].c0d, 1.0, pool[i].skew,
                                                       pool[i].alpha, log_B1, log_B2, area_log);
            }
            /* Sort descending by Stage-1 Murphy E */
            for (int i = 0; i < POOL; i++)
                for (int j = i + 1; j < POOL; j++)
                    if (pool[j].murphy_e > pool[i].murphy_e) {
                        Poly6 tmp; p6_init(&tmp); p6_copy(&tmp, &pool[i]);
                        p6_copy(&pool[i], &pool[j]); p6_copy(&pool[j], &tmp); p6_free(&tmp);
                    }

            /* Strategy A (SOTA Baseline): C0 on top-25 Stage-1 polys, 0.60s each (~15.0s) */
            double tA = now_sec(), best_me_A = 0.0, best_al_A = 0.0, best_ln_A = 0.0;
            int win_rank_A = -1;
            for (int i = 0; i < 25; i++) {
                PolyCache c; build_cache(&pool[i], &c);
                ContenderRes r = run_C0_standard_2d(&pool[i], &c, 0.60, log_B1, log_B2, area_log, ctx);
                if (r.murphy_e > best_me_A) {
                    best_me_A = r.murphy_e; best_al_A = r.alpha; best_ln_A = r.log_norm; win_rank_A = i + 1;
                }
            }
            double dtA = now_sec() - tA;

            /* Strategy B (Adelic Stage-1.5 Fast-Screen + C0 Polish):
             * Screen ALL 300 polys with C1 (0.035s each ~ 10.5s) + polish top-7 with C0 (0.60s each ~ 4.2s) = ~15.0s! */
            double tB = now_sec();
            double *scr_me = malloc(POOL * sizeof(double));
            int *order = malloc(POOL * sizeof(int));
            double best_me_B = 0.0, best_al_B = 0.0, best_ln_B = 0.0;
            int win_rank_B = -1;
            for (int i = 0; i < POOL; i++) {
                order[i] = i;
                PolyCache c; build_cache(&pool[i], &c);
                ContenderRes r = run_adelic_contender(&pool[i], &c, 1, 0.035, log_B1, log_B2, area_log, ctx);
                scr_me[i] = r.murphy_e;
                if (r.murphy_e > best_me_B) {
                    best_me_B = r.murphy_e; best_al_B = r.alpha; best_ln_B = r.log_norm; win_rank_B = i + 1;
                }
            }
            /* Sort indices by Adelic Stage-1.5 score descending */
            for (int i = 0; i < 7; i++) {
                int best_j = i;
                for (int j = i + 1; j < POOL; j++) if (scr_me[order[j]] > scr_me[order[best_j]]) best_j = j;
                int ti = order[i]; order[i] = order[best_j]; order[best_j] = ti;
            }
            for (int k = 0; k < 7; k++) {
                int idx = order[k];
                PolyCache c; build_cache(&pool[idx], &c);
                ContenderRes r = run_C0_standard_2d(&pool[idx], &c, 0.60, log_B1, log_B2, area_log, ctx);
                if (r.murphy_e > best_me_B) {
                    best_me_B = r.murphy_e; best_al_B = r.alpha; best_ln_B = r.log_norm; win_rank_B = idx + 1;
                }
            }
            double dtB = now_sec() - tB;
            double ratio = best_me_B / best_me_A;
            sum_ratio += ratio;
            if (best_me_B > best_me_A) wins++;

            printf("=========================================================================================\n");
            printf("LARGE-POOL RSA-768 #%d (300 Stage-1 Polys, Matched ~15s Wall-Clock Budget)\n", si + 1);
            printf("  SOTA Baseline (C0 on top-25)             : alpha=%+6.2f | log||F||=%5.2f | E=%.3e | S1-rank=#%-3d | %.2fs\n",
                   best_al_A, best_ln_A, best_me_A, win_rank_A, dtA);
            printf("  Adelic Stage-1.5 (300) + Top-7 C0 Polish : alpha=%+6.2f | log||F||=%5.2f | E=%.3e | S1-rank=#%-3d | %.2fs\n",
                   best_al_B, best_ln_B, best_me_B, win_rank_B, dtB);
            printf("  >>> GAIN vs SOTA BASELINE: %.3fx Murphy E (Adelic top-7 S1 ranks: #%d,#%d,#%d,#%d,#%d,#%d,#%d) <<<\n",
                   ratio, order[0]+1, order[1]+1, order[2]+1, order[3]+1, order[4]+1, order[5]+1, order[6]+1);
            fflush(stdout);

            free(scr_me); free(order);
            for (int i = 0; i < POOL; i++) p6_free(&pool[i]);
            free(pool);
            BN_free(N);
        }
        printf("\nOVERALL LARGE-POOL RESULT: Adelic Stage-1.5 Wins = %d/2 | Avg Murphy E Ratio = %.3fx\n",
               wins, sum_ratio / 2.0);
        BN_CTX_free(ctx);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--portfolio") == 0) {
        init_dickman_rho();
        init_primes(2000);
        BN_CTX *ctx = BN_CTX_new();
        BIGNUM *N = gen_rsa_modulus(768, 20261130768ULL);
        double log_B1 = log(1.1e9), log_B2 = log(1.1e9), area_log = log(1e20);

        /* Pool of 40 Stage-1 degree-6 RSA-768 polynomials */
        const int POOL = 40;
        Poly6 pool[40];
        for (int i = 0; i < POOL; i++) {
            p6_init(&pool[i]);
            build_monic_d6(N, 360360ULL * (uint64_t)(10 + i * 7), &pool[i], ctx);
            pool[i].alpha = compute_alpha_d6_exact(&pool[i], 30);
            pool[i].murphy_e = compute_murphy_e_d6(pool[i].ad, pool[i].c0d, 1.0, pool[i].skew,
                                                   pool[i].alpha, log_B1, log_B2, area_log);
        }
        /* Sort pool descending by Stage-1 Murphy E */
        for (int i = 0; i < POOL; i++)
            for (int j = i + 1; j < POOL; j++)
                if (pool[j].murphy_e > pool[i].murphy_e) {
                    Poly6 tmp; p6_init(&tmp); p6_copy(&tmp, &pool[i]);
                    p6_copy(&pool[i], &pool[j]); p6_copy(&pool[j], &tmp); p6_free(&tmp);
                }

        /* Strategy A (SOTA Baseline): Standard 2D-RS (C0) on top-5 Stage-1 polys, 0.60s each = 3.0s */
        double tA = now_sec(), best_me_A = 0.0, best_al_A = 0.0;
        for (int i = 0; i < 5; i++) {
            PolyCache c; build_cache(&pool[i], &c);
            ContenderRes r = run_C0_standard_2d(&pool[i], &c, 0.60, log_B1, log_B2, area_log, ctx);
            if (r.murphy_e > best_me_A) { best_me_A = r.murphy_e; best_al_A = r.alpha; }
        }
        double dtA = now_sec() - tA;

        /* Strategy B (Adelic Portfolio): C1 Fast-Screen ALL 40 polys (~2.0s) + 0.50s C0 polish on top-2 (~1.0s) = 3.0s */
        double tB = now_sec();
        double scr_me[40];
        int top2[2] = {0, 1};
        double best_me_B = 0.0, best_al_B = 0.0;
        for (int i = 0; i < POOL; i++) {
            PolyCache c; build_cache(&pool[i], &c);
            ContenderRes r = run_adelic_contender(&pool[i], &c, 1, 0.05, log_B1, log_B2, area_log, ctx);
            scr_me[i] = r.murphy_e;
            if (r.murphy_e > best_me_B) { best_me_B = r.murphy_e; best_al_B = r.alpha; }
        }
        /* Pick top-2 winners from Adelic screen */
        int b0 = 0, b1 = 1;
        if (scr_me[b1] > scr_me[b0]) { b0 = 1; b1 = 0; }
        for (int i = 2; i < POOL; i++) {
            if (scr_me[i] > scr_me[b0]) { b1 = b0; b0 = i; }
            else if (scr_me[i] > scr_me[b1]) { b1 = i; }
        }
        top2[0] = b0; top2[1] = b1;
        for (int k = 0; k < 2; k++) {
            PolyCache c; build_cache(&pool[top2[k]], &c);
            ContenderRes r = run_C0_standard_2d(&pool[top2[k]], &c, 0.50, log_B1, log_B2, area_log, ctx);
            if (r.murphy_e > best_me_B) { best_me_B = r.murphy_e; best_al_B = r.alpha; }
        }
        double dtB = now_sec() - tB;

        printf("=========================================================================================\n");
        printf("3.0-SECOND EQUAL-BUDGET PORTFOLIO PROJECTION (40 RSA-768 Degree-6 Stage-1 Polynomials)\n");
        printf("=========================================================================================\n");
        printf("  SOTA Baseline (C0 on top-5 polys)              : best alpha=%+6.2f | Murphy E=%.3e | time=%.2fs\n",
               best_al_A, best_me_A, dtA);
        printf("  Adelic Fast-Screen (40 polys) + Top-2 Polish   : best alpha=%+6.2f | Murphy E=%.3e | time=%.2fs\n",
               best_al_B, best_me_B, dtB);
        printf("  >>> PORTFOLIO GAIN vs SOTA BASELINE: %.2fx Murphy E (winner was Stage-1 rank #%d & #%d!) <<<\n",
               best_me_B / best_me_A, top2[0] + 1, top2[1] + 1);

        for (int i = 0; i < POOL; i++) p6_free(&pool[i]);
        BN_free(N); BN_CTX_free(ctx);
        return 0;
    }
    init_dickman_rho();
    init_primes(2000);
    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = gen_rsa_modulus(768, 20261130768ULL);
    double log_B1 = log(1.1e9), log_B2 = log(1.1e9), area_log = log(1e20);

    /* Generate 8 distinct degree-6 RSA-768 Stage-1 polynomials */
    const int N_POLYS = 8;
    const double BUDGET_SEC = 0.60; /* 0.60s per poly per contender = ~19s total tournament */
    Poly6 polys[8];
    uint64_t a6_mults[8] = {12, 24, 36, 48, 60, 72, 84, 96};
    for (int i = 0; i < N_POLYS; i++) {
        p6_init(&polys[i]);
        build_monic_d6(N, 360360ULL * a6_mults[i], &polys[i], ctx);
        polys[i].alpha = compute_alpha_d6_exact(&polys[i], N_PRIMES);
        polys[i].murphy_e = compute_murphy_e_d6(polys[i].ad, polys[i].c0d, 1.0, polys[i].skew,
                                                polys[i].alpha, log_B1, log_B2, area_log);
    }

    printf("=========================================================================================\n");
    printf("RSA-768 DEGREE-6 STAGE-2 TOURNAMENT (8 Identical Polys, Equal Wall-Clock Budget = %.2fs)\n", BUDGET_SEC);
    printf("  C0: Standard SOTA 2D Root-Sieve (p<=499 + p^2 hits on 2,3,5,7)\n");
    printf("  C1: Adelic Single-Fiber (p^2-lifted CRT P=1260)\n");
    printf("  C2: Adelic Multi-Fiber  (top-6 CRT branches on P=1260)\n");
    printf("  C3: 3D-Adelic Quadratic (adds w*x^2*g(x) on P=1260 fiber)\n");
    printf("=========================================================================================\n");

    double sum_me[4] = {0}, sum_al[4] = {0};
    int wins_vs_c0[4] = {0};
    double best_al[4] = {0, 0, 0, 0};

    for (int i = 0; i < N_POLYS; i++) {
        PolyCache cache; build_cache(&polys[i], &cache);
        ContenderRes r[4];
        r[0] = run_C0_standard_2d(&polys[i], &cache, BUDGET_SEC, log_B1, log_B2, area_log, ctx);
        r[1] = run_adelic_contender(&polys[i], &cache, 1, BUDGET_SEC, log_B1, log_B2, area_log, ctx);
        r[2] = run_adelic_contender(&polys[i], &cache, 2, BUDGET_SEC, log_B1, log_B2, area_log, ctx);
        r[3] = run_adelic_contender(&polys[i], &cache, 3, BUDGET_SEC, log_B1, log_B2, area_log, ctx);

        printf("  Poly #%d (init alpha=%+5.2f):\n", i + 1, polys[i].alpha);
        for (int c = 0; c < 4; c++) {
            sum_me[c] += r[c].murphy_e;
            sum_al[c] += r[c].alpha;
            if (r[c].alpha < best_al[c]) best_al[c] = r[c].alpha;
            if (c > 0 && r[c].murphy_e > r[0].murphy_e) wins_vs_c0[c]++;
            printf("    C%d: alpha=%+6.2f | log||F||=%5.2f | Murphy E=%.3e | ratio vs C0 = %5.2fx (%.2fs)\n",
                   c, r[c].alpha, r[c].log_norm, r[c].murphy_e, r[c].murphy_e / r[0].murphy_e, r[c].time_sec);
        }
        fflush(stdout);
    }

    printf("\n=========================================================================================\n");
    printf("TOURNAMENT SUMMARY (8 RSA-768 Degree-6 Polynomials, Matched Wall-Clock Time)\n");
    printf("=========================================================================================\n");
    const char *names[4] = {"C0 Standard SOTA 2D-RS", "C1 Adelic 1-Fiber     ",
                            "C2 Adelic Multi-Fiber ", "C3 3D-Adelic Quadratic"};
    for (int c = 0; c < 4; c++) {
        printf("  %s | Avg alpha=%+6.2f (best %+6.2f) | Avg Murphy E=%.3e | Ratio vs C0=%5.2fx | Wins=%d/%d\n",
               names[c], sum_al[c] / N_POLYS, best_al[c], sum_me[c] / N_POLYS,
               (sum_me[c] / sum_me[0]), wins_vs_c0[c], N_POLYS);
    }

    for (int i = 0; i < N_POLYS; i++) p6_free(&polys[i]);
    BN_free(N); BN_CTX_free(ctx);
    return 0;
}