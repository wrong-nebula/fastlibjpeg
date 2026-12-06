#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "fjpeg.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <jpeglib.h>

#if defined(__APPLE__)
#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>
static double now_sec(void) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / ((double)tb.denom * 1e9);
}
static void pin_perf_core(void) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}
#else
#include <sched.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static void pin_perf_core(void) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    sched_setaffinity(0, sizeof(set), &set);
}
#endif

/* Deterministic photorealistic procedural texture generator:
 * Combines smooth sky/color gradients, multi-octave value noise, sharp geometric edges,
 * and fine natural micro-texture so compressed bpp and DCT sparsity mirror real 1080p/4K photos.
 */
static inline uint32_t hash2d(int x, int y, uint32_t seed) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static inline float vnoise(float x, float y, uint32_t seed) {
    int xi = (int)floorf(x);
    int yi = (int)floorf(y);
    float xf = x - (float)xi;
    float yf = y - (float)yi;
    float u = xf * xf * (3.0f - 2.0f * xf);
    float v = yf * yf * (3.0f - 2.0f * yf);
    float n00 = (float)(hash2d(xi,     yi,     seed) & 0xFFFF) * (1.0f / 65535.0f);
    float n10 = (float)(hash2d(xi + 1, yi,     seed) & 0xFFFF) * (1.0f / 65535.0f);
    float n01 = (float)(hash2d(xi,     yi + 1, seed) & 0xFFFF) * (1.0f / 65535.0f);
    float n11 = (float)(hash2d(xi + 1, yi + 1, seed) & 0xFFFF) * (1.0f / 65535.0f);
    float nx0 = n00 + u * (n10 - n00);
    float nx1 = n01 + u * (n11 - n01);
    return nx0 + v * (nx1 - nx0);
}

static uint8_t *generate_texture_rgb(int w, int h) {
    uint8_t *buf = (uint8_t *)malloc((size_t)w * (size_t)h * 3u);
    if (!buf) abort();
    for (int y = 0; y < h; y++) {
        float fy = (float)y / (float)h;
        uint8_t *row = buf + (size_t)y * (size_t)w * 3u;
        for (int x = 0; x < w; x++) {
            float fx = (float)x / (float)w;
            /* Multi-octave photographic noise + sharp detail zones + smooth gradients */
            float n1 = vnoise(fx * 12.0f,  fy * 12.0f,  1u);
            float n2 = vnoise(fx * 48.0f,  fy * 48.0f,  2u);
            float n3 = vnoise(fx * 192.0f, fy * 192.0f, 3u);
            float n4 = vnoise(fx * 512.0f, fy * 512.0f, 4u);
            float micro = (float)(hash2d(x, y, 5u) & 255) * (1.0f / 255.0f);

            /* High-contrast geometric ridge / foliage edges in lower half */
            float edge = (fy > 0.45f) ? (((x / 37 + y / 29) & 1) ? 0.14f : -0.10f) : 0.0f;
            float base = 0.42f * n1 + 0.25f * n2 + 0.17f * n3 + 0.10f * n4 + 0.06f * micro;

            float r = (0.18f + 0.65f * base + 0.25f * fx + edge) * 255.0f;
            float g = (0.15f + 0.60f * base + 0.22f * fy + 0.12f * n2 - 0.5f * edge) * 255.0f;
            float b = (0.28f + 0.55f * (1.0f - fy) + 0.35f * base + 0.10f * n3) * 255.0f;

            if (r < 0.0f) r = 0.0f;
            if (r > 255.0f) r = 255.0f;
            if (g < 0.0f) g = 0.0f;
            if (g > 255.0f) g = 255.0f;
            if (b < 0.0f) b = 0.0f;
            if (b > 255.0f) b = 255.0f;

            row[x * 3 + 0] = (uint8_t)(r + 0.5f);
            row[x * 3 + 1] = (uint8_t)(g + 0.5f);
            row[x * 3 + 2] = (uint8_t)(b + 0.5f);
        }
    }
    return buf;
}

static uint8_t *rgb_to_gray_src(const uint8_t *rgb, int w, int h) {
    uint8_t *g = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!g) abort();
    for (int i = 0; i < w * h; i++) {
        g[i] = (uint8_t)((19595 * rgb[i*3] + 38470 * rgb[i*3+1] + 7471 * rgb[i*3+2] + 32768) >> 16);
    }
    return g;
}

/* libjpeg-turbo reference encoder (zero-malloc pre-allocated destination buffer!) */
static size_t encode_libjpeg_turbo(
    const uint8_t *src, int w, int h,
    int quality, fjpeg_subsamp_t ss, int opt, int rst_rows,
    uint8_t *out_buf, size_t out_cap)
{
    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);

    unsigned char *mem = out_buf;
    unsigned long mem_size = (unsigned long)out_cap;
    jpeg_mem_dest(&cinfo, &mem, &mem_size);

    cinfo.image_width = (JDIMENSION)w;
    cinfo.image_height = (JDIMENSION)h;
    if (ss == FJPEG_SUBSAMP_GRAY) {
        cinfo.input_components = 1;
        cinfo.in_color_space = JCS_GRAYSCALE;
    } else {
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
    }

    jpeg_set_defaults(&cinfo);
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.optimize_coding = opt ? TRUE : FALSE;
    cinfo.restart_in_rows = rst_rows;
    jpeg_set_quality(&cinfo, quality, TRUE);

    if (ss == FJPEG_SUBSAMP_420) {
        cinfo.comp_info[0].h_samp_factor = 2; cinfo.comp_info[0].v_samp_factor = 2;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (ss == FJPEG_SUBSAMP_422) {
        cinfo.comp_info[0].h_samp_factor = 2; cinfo.comp_info[0].v_samp_factor = 1;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (ss == FJPEG_SUBSAMP_444) {
        cinfo.comp_info[0].h_samp_factor = 1; cinfo.comp_info[0].v_samp_factor = 1;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    }

    jpeg_start_compress(&cinfo, TRUE);
    int stride = (ss == FJPEG_SUBSAMP_GRAY) ? w : w * 3;
    JSAMPROW rows[16];
    while (cinfo.next_scanline < cinfo.image_height) {
        int n = (int)(cinfo.image_height - cinfo.next_scanline);
        if (n > 16) n = 16;
        for (int i = 0; i < n; i++) {
            rows[i] = (JSAMPROW)(src + (size_t)(cinfo.next_scanline + (JDIMENSION)i) * (size_t)stride);
        }
        jpeg_write_scanlines(&cinfo, rows, (JDIMENSION)n);
    }
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);

    if (mem != out_buf) {
        fprintf(stderr, "ERROR: jpeg_mem_dest reallocated!\n");
        free(mem);
        abort();
    }
    return (size_t)mem_size;
}

/* Verify 0-diff quantized DCT coefficients AND 0-LSB decoded RGB equality! */
typedef struct {
    int dct_mismatches;
    int max_dct_diff;
    int max_rgb_diff;
    int exact_bytes;
} verify_result_t;

static verify_result_t verify_jpegs(const uint8_t *a, size_t a_len,
                                    const uint8_t *b, size_t b_len)
{
    verify_result_t res = {0, 0, 0, 0};
    res.exact_bytes = (a_len == b_len && memcmp(a, b, a_len) == 0);

    /* 1. Compare exact quantized DCT coefficients */
    struct jpeg_decompress_struct d1, d2;
    struct jpeg_error_mgr e1, e2;
    d1.err = jpeg_std_error(&e1);
    d2.err = jpeg_std_error(&e2);
    jpeg_create_decompress(&d1);
    jpeg_create_decompress(&d2);
    jpeg_mem_src(&d1, a, (unsigned long)a_len);
    jpeg_mem_src(&d2, b, (unsigned long)b_len);
    jpeg_read_header(&d1, TRUE);
    jpeg_read_header(&d2, TRUE);
    jvirt_barray_ptr *c1 = jpeg_read_coefficients(&d1);
    jvirt_barray_ptr *c2 = jpeg_read_coefficients(&d2);

    if (d1.num_components != d2.num_components ||
        d1.image_width != d2.image_width ||
        d1.image_height != d2.image_height) {
        res.dct_mismatches = -1;
    } else {
        for (int ci = 0; ci < d1.num_components; ci++) {
            jpeg_component_info *ci1 = &d1.comp_info[ci];
            jpeg_component_info *ci2 = &d2.comp_info[ci];
            if (ci1->height_in_blocks != ci2->height_in_blocks ||
                ci1->width_in_blocks != ci2->width_in_blocks) {
                res.dct_mismatches = -2;
                break;
            }
            for (JDIMENSION by = 0; by < ci1->height_in_blocks; by++) {
                JBLOCKARRAY row1 = (*d1.mem->access_virt_barray)((j_common_ptr)&d1, c1[ci], by, 1, FALSE);
                JBLOCKARRAY row2 = (*d2.mem->access_virt_barray)((j_common_ptr)&d2, c2[ci], by, 1, FALSE);
                for (JDIMENSION bx = 0; bx < ci1->width_in_blocks; bx++) {
                    for (int k = 0; k < 64; k++) {
                        int diff = abs((int)row1[0][bx][k] - (int)row2[0][bx][k]);
                        if (diff != 0) {
                            res.dct_mismatches++;
                            if (diff > res.max_dct_diff) res.max_dct_diff = diff;
                        }
                    }
                }
            }
        }
    }
    jpeg_finish_decompress(&d1);
    jpeg_finish_decompress(&d2);
    jpeg_destroy_decompress(&d1);
    jpeg_destroy_decompress(&d2);

    /* 2. Also decode to pixels and verify 0-LSB pixel diff */
    jpeg_create_decompress(&d1);
    jpeg_create_decompress(&d2);
    jpeg_mem_src(&d1, a, (unsigned long)a_len);
    jpeg_mem_src(&d2, b, (unsigned long)b_len);
    jpeg_read_header(&d1, TRUE);
    jpeg_read_header(&d2, TRUE);
    d1.dct_method = JDCT_ISLOW;
    d2.dct_method = JDCT_ISLOW;
    jpeg_start_decompress(&d1);
    jpeg_start_decompress(&d2);

    size_t row_bytes = (size_t)d1.output_width * (size_t)d1.output_components;
    uint8_t *r1 = (uint8_t *)malloc(row_bytes);
    uint8_t *r2 = (uint8_t *)malloc(row_bytes);
    while (d1.output_scanline < d1.output_height) {
        JSAMPROW p1 = r1, p2 = r2;
        jpeg_read_scanlines(&d1, &p1, 1);
        jpeg_read_scanlines(&d2, &p2, 1);
        for (size_t i = 0; i < row_bytes; i++) {
            int diff = abs((int)r1[i] - (int)r2[i]);
            if (diff > res.max_rgb_diff) res.max_rgb_diff = diff;
        }
    }
    free(r1);
    free(r2);
    jpeg_finish_decompress(&d1);
    jpeg_finish_decompress(&d2);
    jpeg_destroy_decompress(&d1);
    jpeg_destroy_decompress(&d2);
    return res;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_of(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    if (n & 1) return arr[n / 2];
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

typedef struct {
    const char *name;
    int w, h;
    int quality;
    fjpeg_subsamp_t ss;
    int opt;
    int rst_rows;
} bench_case_t;

int main(int argc, char **argv) {
    int iters = 15;
    int warmup = 3;
    int threads = 1;
    fjpeg_isa_t forced_isa = FJPEG_ISA_AUTO;
    int show_both_x86 = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--isa") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "scalar") == 0) forced_isa = FJPEG_ISA_SCALAR;
            else if (strcmp(s, "neon") == 0) forced_isa = FJPEG_ISA_NEON;
            else if (strcmp(s, "avx2") == 0) forced_isa = FJPEG_ISA_AVX2;
            else if (strcmp(s, "avx512") == 0) forced_isa = FJPEG_ISA_AVX512;
        } else if (strcmp(argv[i], "--both-x86") == 0) {
            show_both_x86 = 1;
        }
    }
    if (threads < 1) threads = 1;
#if defined(__APPLE__)
    pin_perf_core();
#else
    if (threads <= 1) pin_perf_core();
#endif

    if (forced_isa == FJPEG_ISA_AUTO) forced_isa = fjpeg_best_isa();

    uint8_t *img_1080p = generate_texture_rgb(1920, 1080);
    uint8_t *img_1080p_gray = rgb_to_gray_src(img_1080p, 1920, 1080);
    uint8_t *img_4k = generate_texture_rgb(3840, 2160);

    static const bench_case_t cases[] = {
        { "texture_1080p_q50_420.jpg",     1920, 1080, 50, FJPEG_SUBSAMP_420,  0, 0 },
        { "texture_1080p_q85_420.jpg",     1920, 1080, 85, FJPEG_SUBSAMP_420,  0, 0 },
        { "texture_1080p_q95_420.jpg",     1920, 1080, 95, FJPEG_SUBSAMP_420,  0, 0 },
        { "texture_1080p_q85_420_opt.jpg", 1920, 1080, 85, FJPEG_SUBSAMP_420,  1, 0 },
        { "texture_1080p_q85_420_rst.jpg", 1920, 1080, 85, FJPEG_SUBSAMP_420,  0, 1 },
        { "texture_1080p_q85_422.jpg",     1920, 1080, 85, FJPEG_SUBSAMP_422,  0, 0 },
        { "texture_1080p_q85_444.jpg",     1920, 1080, 85, FJPEG_SUBSAMP_444,  0, 0 },
        { "texture_1080p_q85_gray.jpg",    1920, 1080, 85, FJPEG_SUBSAMP_GRAY, 0, 0 },
        { "texture_4k_q85_420.jpg",        3840, 2160, 85, FJPEG_SUBSAMP_420,  0, 0 },
    };
    const int ncases = (int)(sizeof(cases) / sizeof(cases[0]));

    size_t max_out = fjpeg_max_output_size(3840, 2160, FJPEG_SUBSAMP_444);
    uint8_t *buf_turbo = (uint8_t *)malloc(max_out);
    uint8_t *buf_fjpeg = (uint8_t *)malloc(max_out);
    fjpeg_ctx_t *ctx = fjpeg_ctx_create();

    double *t_turbo = (double *)malloc((size_t)iters * sizeof(double));
    double *t_fjpeg = (double *)malloc((size_t)iters * sizeof(double));

    if (threads > 1) {
        printf("Multi-Thread (threads=%d, DRI=1 row) Paired Benchmark (ISLOW + RGB24, 0-Diff DCT Exact, ISA=%s, iters=%d)\n",
               threads, fjpeg_isa_name(forced_isa), iters);
    } else {
        printf("Single-Thread Paired Interleaved Benchmark (ISLOW + RGB24, 0-Diff DCT Exact, ISA=%s, iters=%d)\n",
               fjpeg_isa_name(forced_isa), iters);
    }
    printf("%-31s | %11s | %11s | %8s | %9s | %9s | %s\n",
           "Image", "Turbo MP/s", "FJPEG MP/s", "Speedup", "Turbo KB", "FJPEG KB", "Exact");
    printf("--------------------------------+-------------+-------------+----------+-----------+-----------+------------------\n");

    double geo_prod = 1.0;
    double total_fjpeg_mp = 0.0;
    int all_exact = 1;

    for (int ci = 0; ci < ncases; ci++) {
        const bench_case_t *c = &cases[ci];
        const uint8_t *src = (c->w == 3840) ? img_4k :
                             (c->ss == FJPEG_SUBSAMP_GRAY) ? img_1080p_gray : img_1080p;
        const int eff_rst = (threads > 1 && !c->opt && c->rst_rows == 0) ? 1 : c->rst_rows;

        fjpeg_params_t p;
        fjpeg_default_params(&p);
        p.quality = c->quality;
        p.subsamp = c->ss;
        p.optimize_coding = c->opt;
        p.restart_in_rows = eff_rst;
        p.threads = threads;
        p.isa = forced_isa;

        /* Verify correctness FIRST before timing */
        size_t sz_turbo = encode_libjpeg_turbo(src, c->w, c->h, c->quality, c->ss, c->opt, eff_rst,
                                               buf_turbo, max_out);
        size_t sz_fjpeg = 0;
        int rc = fjpeg_encode(ctx, src, c->w, c->h, 0, &p, buf_fjpeg, max_out, &sz_fjpeg);
        if (rc != 0) {
            fprintf(stderr, "FAIL %s: fjpeg_encode rc=%d\n", c->name, rc);
            return 1;
        }
        verify_result_t vr = verify_jpegs(buf_turbo, sz_turbo, buf_fjpeg, sz_fjpeg);
        if (vr.dct_mismatches != 0 || vr.max_rgb_diff != 0) all_exact = 0;

        /* Warmup */
        for (int w = 0; w < warmup; w++) {
            encode_libjpeg_turbo(src, c->w, c->h, c->quality, c->ss, c->opt, eff_rst, buf_turbo, max_out);
            fjpeg_encode(ctx, src, c->w, c->h, 0, &p, buf_fjpeg, max_out, &sz_fjpeg);
        }

        /* Interleaved paired timing (alternating order to eliminate drift/thermal bias) */
        for (int it = 0; it < iters; it++) {
            if ((it & 1) == 0) {
                double t0 = now_sec();
                encode_libjpeg_turbo(src, c->w, c->h, c->quality, c->ss, c->opt, eff_rst, buf_turbo, max_out);
                double t1 = now_sec();
                fjpeg_encode(ctx, src, c->w, c->h, 0, &p, buf_fjpeg, max_out, &sz_fjpeg);
                double t2 = now_sec();
                t_turbo[it] = t1 - t0;
                t_fjpeg[it] = t2 - t1;
            } else {
                double t0 = now_sec();
                fjpeg_encode(ctx, src, c->w, c->h, 0, &p, buf_fjpeg, max_out, &sz_fjpeg);
                double t1 = now_sec();
                encode_libjpeg_turbo(src, c->w, c->h, c->quality, c->ss, c->opt, eff_rst, buf_turbo, max_out);
                double t2 = now_sec();
                t_fjpeg[it] = t1 - t0;
                t_turbo[it] = t2 - t1;
            }
        }

        double mpix = ((double)c->w * (double)c->h) / 1e6;
        double m_turbo = mpix / median_of(t_turbo, iters);
        double m_fjpeg = mpix / median_of(t_fjpeg, iters);
        double ratio = m_fjpeg / m_turbo;
        geo_prod *= ratio;
        total_fjpeg_mp += m_fjpeg;

        char status[64];
        if (vr.exact_bytes) {
            snprintf(status, sizeof(status), "BYTE-IDENTICAL");
        } else if (vr.dct_mismatches == 0 && vr.max_rgb_diff == 0) {
            snprintf(status, sizeof(status), "0-DCT/0-LSB");
        } else {
            snprintf(status, sizeof(status), "ERR dct=%d rgb=%d", vr.dct_mismatches, vr.max_rgb_diff);
        }

        printf("%-31s | %11.1f | %11.1f | %7.2fx | %9.1f | %9.1f | %s\n",
               c->name, m_turbo, m_fjpeg, ratio,
               (double)sz_turbo / 1024.0, (double)sz_fjpeg / 1024.0, status);
    }

    double geomean = pow(geo_prod, 1.0 / (double)ncases);
    printf("--------------------------------+-------------+-------------+----------+-----------+-----------+------------------\n");
    printf("GEOMEAN SPEEDUP: %.3fx | MEAN FJPEG MP/s: %.1f | ALL_EXACT=%d\n",
           geomean, total_fjpeg_mp / (double)ncases, all_exact);
    /* Machine-readable METRIC lines for autoresearch hillclimbing */
    printf("METRIC geomean_speedup=%.6f\n", geomean);
    printf("METRIC mean_mpps=%.4f\n", total_fjpeg_mp / (double)ncases);
    printf("METRIC all_exact=%d\n", all_exact);

    (void)show_both_x86;
    free(t_turbo);
    free(t_fjpeg);
    fjpeg_ctx_destroy(ctx);
    free(buf_turbo);
    free(buf_fjpeg);
    free(img_1080p);
    free(img_1080p_gray);
    free(img_4k);
    return all_exact ? 0 : 2;
}
