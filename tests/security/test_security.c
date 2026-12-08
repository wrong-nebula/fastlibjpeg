/*
 * Regression tests for the December 2026 security audit (F1-F4).
 * Built by `make test-security` with AddressSanitizer + UBSan; fjpeg_core.c is
 * compiled with `-Drealloc=fjpeg_test_realloc` so allocation failure can be injected.
 *
 *   F1  multi-threaded zero-restart encode overflowed internal worker buffers
 *   F2  optimal-Huffman builder looped forever / indexed below its stack array
 *   F3  fjpeg_max_output_size() was smaller than real 4:4:4 output
 *   F4  token-buffer realloc failure was ignored and the scan kept writing
 */
#include "fjpeg.h"
#include "../../src/fjpeg_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---------------- Fault injection hook (F4) ---------------- */

void *fjpeg_test_realloc(void *ptr, size_t size);

static int g_fail_armed = 0;
static size_t g_fail_above = 0;
static int g_injected = 0;

void *fjpeg_test_realloc(void *ptr, size_t size) {
    if (g_fail_armed && size > g_fail_above) {
        g_injected++;
        return NULL;
    }
    return realloc(ptr, size);
}

/* ---------------- Helpers ---------------- */

static int g_failures = 0;

#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                      \
            fputc('\n', stderr);                               \
            g_failures++;                                      \
        }                                                      \
    } while (0)

static uint8_t *make_noise(int w, int h, int bpp, uint32_t seed) {
    size_t n = (size_t)w * (size_t)h * (size_t)bpp;
    uint8_t *p = (uint8_t *)malloc(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        p[i] = (x & 1u) ? 255 : 0; /* 0/255 noise: largest measured output per pixel */
    }
    return p;
}

typedef struct {
    uint8_t *buf;
    size_t size;
    int rc;
} enc_result_t;

static enc_result_t encode(const uint8_t *src, int w, int h, fjpeg_subsamp_t ss,
                           int quality, int threads, int opt, int rst_rows, fjpeg_isa_t isa) {
    enc_result_t r = { NULL, 0, 0 };
    fjpeg_params_t p;
    fjpeg_default_params(&p);
    p.subsamp = ss;
    p.quality = quality;
    p.threads = threads;
    p.optimize_coding = opt;
    p.restart_in_rows = rst_rows;
    p.isa = isa;
    size_t cap = fjpeg_max_output_size(w, h, ss); /* the documented sizing helper */
    r.buf = (uint8_t *)malloc(cap);
    fjpeg_ctx_t *ctx = fjpeg_ctx_create();
    r.rc = fjpeg_encode(ctx, src, w, h, 0, &p, r.buf, cap, &r.size);
    fjpeg_ctx_destroy(ctx);
    return r;
}

static const char *ss_name(fjpeg_subsamp_t ss) {
    switch (ss) {
        case FJPEG_SUBSAMP_420: return "420";
        case FJPEG_SUBSAMP_422: return "422";
        case FJPEG_SUBSAMP_444: return "444";
        default:                return "gray";
    }
}

/* ---------------- F1 + F3 ---------------- */

/* Worst-case noise through every ISA / thread count / coding mode, with the output buffer
 * sized by fjpeg_max_output_size(). Must succeed and be byte-identical to 1 thread. */
static void test_mt_noise(void) {
    const int W = 1024, H = 1024;
    const fjpeg_isa_t isas[] = { FJPEG_ISA_SCALAR, FJPEG_ISA_NEON, FJPEG_ISA_AVX2, FJPEG_ISA_AVX512 };
    const fjpeg_subsamp_t sss[] = { FJPEG_SUBSAMP_444, FJPEG_SUBSAMP_422, FJPEG_SUBSAMP_420, FJPEG_SUBSAMP_GRAY };
    const int thread_counts[] = { 2, 4, 7 };
    uint8_t *rgb = make_noise(W, H, 3, 0x1234567u);
    uint8_t *gray = make_noise(W, H, 1, 0x89abcdefu);

    for (size_t ii = 0; ii < sizeof(isas) / sizeof(isas[0]); ii++) {
        if (!fjpeg_isa_supported(isas[ii])) continue;
        for (size_t si = 0; si < sizeof(sss) / sizeof(sss[0]); si++) {
            fjpeg_subsamp_t ss = sss[si];
            const uint8_t *src = (ss == FJPEG_SUBSAMP_GRAY) ? gray : rgb;
            for (int opt = 0; opt <= 1; opt++) {
                for (int rst = 0; rst <= 1; rst++) {
                    enc_result_t ref = encode(src, W, H, ss, 100, 1, opt, rst, isas[ii]);
                    CHECK(ref.rc == 0, "ST %s %s opt=%d rst=%d: rc=%d (output exceeds fjpeg_max_output_size?)",
                          fjpeg_isa_name(isas[ii]), ss_name(ss), opt, rst, ref.rc);
                    for (size_t ti = 0; ti < sizeof(thread_counts) / sizeof(thread_counts[0]); ti++) {
                        enc_result_t mt = encode(src, W, H, ss, 100, thread_counts[ti], opt, rst, isas[ii]);
                        CHECK(mt.rc == 0, "MT%d %s %s opt=%d rst=%d: rc=%d", thread_counts[ti],
                              fjpeg_isa_name(isas[ii]), ss_name(ss), opt, rst, mt.rc);
                        CHECK(mt.rc != 0 || ref.rc != 0 ||
                              (mt.size == ref.size && memcmp(mt.buf, ref.buf, ref.size) == 0),
                              "MT%d %s %s opt=%d rst=%d: output differs from single-thread",
                              thread_counts[ti], fjpeg_isa_name(isas[ii]), ss_name(ss), opt, rst);
                        free(mt.buf);
                    }
                    free(ref.buf);
                }
            }
        }
    }
    free(rgb);
    free(gray);
}

/* Output that cannot fit must fail with -4 (never write past out_cap), single and multi-threaded. */
static void test_small_buffer_fails_cleanly(void) {
    const int W = 1024, H = 1024;
    uint8_t *rgb = make_noise(W, H, 3, 0x5555u);
    for (int threads = 1; threads <= 4; threads += 3) {
        for (int opt = 0; opt <= 1; opt++) {
            fjpeg_params_t p;
            fjpeg_default_params(&p);
            p.subsamp = FJPEG_SUBSAMP_444;
            p.quality = 100;
            p.threads = threads;
            p.optimize_coding = opt;
            size_t cap = (size_t)W * H; /* ~1 B/px: far too small for this content */
            uint8_t *out = (uint8_t *)malloc(cap);
            size_t sz = 0;
            fjpeg_ctx_t *ctx = fjpeg_ctx_create();
            int rc = fjpeg_encode(ctx, rgb, W, H, 0, &p, out, cap, &sz);
            CHECK(rc == -4, "small buffer threads=%d opt=%d: rc=%d, want -4", threads, opt, rc);
            fjpeg_ctx_destroy(ctx);
            free(out);
        }
    }
    free(rgb);
}

/* ---------------- F2 ---------------- */

static void check_huff_table(const fjpeg_huff_t *ht, const uint64_t freq[257], const char *what) {
    /* Every used symbol gets a 1..16-bit code, the codes are prefix-free, and the
     * all-ones codeword stays unused (Kraft sum strictly below 1). */
    uint64_t kraft = 0;
    int used = 0;
    for (int s = 0; s < 256; s++) {
        if (!freq[s]) continue;
        used++;
        int len = ht->ehufsi[s];
        CHECK(len >= 1 && len <= 16, "%s: symbol %d has length %d", what, s, len);
        if (len >= 1 && len <= 16) kraft += 1ull << (16 - len);
    }
    CHECK(kraft < (1ull << 16), "%s: Kraft sum %llu >= 65536", what, (unsigned long long)kraft);
    CHECK(ht->num_syms == used, "%s: num_syms=%d, used=%d", what, ht->num_syms, used);
    for (int a = 0; a < 256; a++) {
        if (!freq[a] || !ht->ehufsi[a]) continue;
        for (int b = 0; b < 256; b++) {
            if (a == b || !freq[b] || ht->ehufsi[b] < ht->ehufsi[a]) continue;
            uint32_t pre = ht->ehufco[b] >> (ht->ehufsi[b] - ht->ehufsi[a]);
            CHECK(pre != ht->ehufco[a], "%s: code of %d is a prefix of %d", what, a, b);
        }
    }
}

static void test_optimal_huff_deep_tree(void) {
    alarm(30); /* the old builder never returned on these inputs */

    /* Fibonacci-like counts make the Huffman tree one level deeper per symbol. */
    const int fib_counts[] = { 20, 33, 34, 36, 40, 60, 80 }; /* sums stay below 2^64 */
    for (size_t k = 0; k < sizeof(fib_counts) / sizeof(fib_counts[0]); k++) {
        uint64_t freq[257] = { 0 };
        uint64_t a = 1, b = 2;
        for (int i = 0; i < fib_counts[k]; i++) {
            freq[i * 2] = a; /* spread over non-adjacent symbol values */
            uint64_t t = a + b;
            a = b;
            b = t;
        }
        fjpeg_huff_t ht;
        fjpeg_gen_optimal_huff(&ht, freq);
        char what[64];
        snprintf(what, sizeof(what), "fibonacci n=%d", fib_counts[k]);
        check_huff_table(&ht, freq, what);
    }

    /* Powers of two over all 256 symbols: maximally skewed histogram. */
    {
        uint64_t freq[257] = { 0 };
        for (int i = 0; i < 256; i++) freq[i] = 1ull << (i % 50); /* total < 2^53 */
        fjpeg_huff_t ht;
        fjpeg_gen_optimal_huff(&ht, freq);
        check_huff_table(&ht, freq, "powers of two");
    }

    /* Ordinary histograms must keep producing valid tables. */
    {
        uint64_t freq[257] = { 0 };
        freq[0] = 1;
        fjpeg_huff_t ht;
        fjpeg_gen_optimal_huff(&ht, freq);
        check_huff_table(&ht, freq, "single symbol");
        for (int i = 0; i < 256; i++) freq[i] = 1000 + (uint64_t)i;
        fjpeg_gen_optimal_huff(&ht, freq);
        check_huff_table(&ht, freq, "flat 256");
    }
    alarm(0);
}

/* ---------------- F4 ---------------- */

static void test_token_realloc_failure(void) {
    const int W = 1024, H = 1024;
    uint8_t *rgb = make_noise(W, H, 3, 0x7777u);
    enc_result_t ref = encode(rgb, W, H, FJPEG_SUBSAMP_444, 100, 1, 1, 0, FJPEG_ISA_AUTO);
    CHECK(ref.rc == 0, "F4 reference encode rc=%d", ref.rc);

    for (int threads = 1; threads <= 4; threads += 3) {
        fjpeg_params_t p;
        fjpeg_default_params(&p);
        p.subsamp = FJPEG_SUBSAMP_444;
        p.quality = 100;
        p.optimize_coding = 1;
        p.threads = threads;
        size_t cap = fjpeg_max_output_size(W, H, p.subsamp);
        uint8_t *out = (uint8_t *)malloc(cap);
        size_t sz = 0;
        fjpeg_ctx_t *ctx = fjpeg_ctx_create();

        /* Initial token buffers (<= 4 MiB here) succeed; the first growth inside the scan
         * (8 MiB single-threaded, ~5 MiB per worker) fails. */
        g_injected = 0;
        g_fail_above = 4u << 20;
        g_fail_armed = 1;
        int rc = fjpeg_encode(ctx, rgb, W, H, 0, &p, out, cap, &sz);
        g_fail_armed = 0;
        CHECK(g_injected > 0, "F4 threads=%d: no allocation failure was injected", threads);
        CHECK(rc == -3, "F4 threads=%d: rc=%d after realloc failure, want -3", threads, rc);

        /* The context must stay usable after the failure. */
        rc = fjpeg_encode(ctx, rgb, W, H, 0, &p, out, cap, &sz);
        CHECK(rc == 0, "F4 threads=%d: encode after failure rc=%d", threads, rc);
        CHECK(rc != 0 || ref.rc != 0 || (sz == ref.size && memcmp(out, ref.buf, sz) == 0),
              "F4 threads=%d: output after failure differs from reference", threads);

        fjpeg_ctx_destroy(ctx);
        free(out);
    }
    free(ref.buf);
    free(rgb);
}

int main(int argc, char **argv) {
    /* Optional filter: `test_security f1 f2 ...` runs only the named groups. */
    static const struct { const char *name; void (*fn)(void); } tests[] = {
        { "f2", test_optimal_huff_deep_tree },
        { "f4", test_token_realloc_failure },
        { "f3", test_small_buffer_fails_cleanly },
        { "f1", test_mt_noise },
    };
    for (size_t t = 0; t < sizeof(tests) / sizeof(tests[0]); t++) {
        int run = (argc < 2);
        for (int a = 1; a < argc; a++) run |= (strcmp(argv[a], tests[t].name) == 0);
        if (run) tests[t].fn();
    }
    if (g_failures) {
        fprintf(stderr, "test_security: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_security: all checks passed\n");
    return 0;
}
