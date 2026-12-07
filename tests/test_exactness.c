#include "fjpeg.h"
#include "../src/fjpeg_internal.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <jpeglib.h>

static uint32_t rng_state = 0x12345678u;
static inline uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

typedef struct {
    int quality;
    fjpeg_subsamp_t ss;
    fjpeg_pixfmt_t pixfmt;
    int stride;
    int opt;
    int rst_rows;
    int rst_interval;
    const uint8_t *q_luma;
    const uint8_t *q_chroma;
    const fjpeg_marker_t *markers;
    size_t num_markers;
    int omit_jfif;
} turbo_cfg_t;

static size_t turbo_encode_ex(const uint8_t *src, int w, int h, const turbo_cfg_t *cfg,
                              uint8_t *out, size_t cap) {
    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    unsigned char *mem = out;
    unsigned long sz = (unsigned long)cap;
    jpeg_mem_dest(&cinfo, &mem, &sz);

    fjpeg_pixfmt_t pf = cfg->pixfmt;
    if (pf == FJPEG_PIXFMT_AUTO) {
        pf = (cfg->ss == FJPEG_SUBSAMP_GRAY) ? FJPEG_PIXFMT_GRAY8 : FJPEG_PIXFMT_RGB24;
    }

    cinfo.image_width = (JDIMENSION)w;
    cinfo.image_height = (JDIMENSION)h;
    int bpp = 3;
    if (pf == FJPEG_PIXFMT_GRAY8) {
        cinfo.input_components = 1;
        cinfo.in_color_space = JCS_GRAYSCALE;
        bpp = 1;
    } else if (pf == FJPEG_PIXFMT_RGB24) {
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_RGB;
        bpp = 3;
    } else if (pf == FJPEG_PIXFMT_BGR24) {
        cinfo.input_components = 3;
        cinfo.in_color_space = JCS_EXT_BGR;
        bpp = 3;
    } else if (pf == FJPEG_PIXFMT_RGBA) {
        cinfo.input_components = 4;
        cinfo.in_color_space = JCS_EXT_RGBA;
        bpp = 4;
    } else {
        cinfo.input_components = 4;
        cinfo.in_color_space = JCS_EXT_BGRA;
        bpp = 4;
    }

    jpeg_set_defaults(&cinfo);
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.optimize_coding = cfg->opt ? TRUE : FALSE;
    cinfo.write_JFIF_header = cfg->omit_jfif ? FALSE : TRUE;
    if (cfg->rst_interval > 0) {
        cinfo.restart_interval = (unsigned int)cfg->rst_interval;
        cinfo.restart_in_rows = 0;
    } else {
        cinfo.restart_interval = 0;
        cinfo.restart_in_rows = cfg->rst_rows;
    }
    jpeg_set_quality(&cinfo, cfg->quality, TRUE);
    if (cfg->q_luma) {
        unsigned int tbl[64];
        for (int i = 0; i < 64; i++) tbl[i] = cfg->q_luma[i];
        jpeg_add_quant_table(&cinfo, 0, tbl, 100, TRUE);
    }
    if (cfg->q_chroma && cfg->ss != FJPEG_SUBSAMP_GRAY) {
        unsigned int tbl[64];
        for (int i = 0; i < 64; i++) tbl[i] = cfg->q_chroma[i];
        jpeg_add_quant_table(&cinfo, 1, tbl, 100, TRUE);
    }

    if (cfg->ss == FJPEG_SUBSAMP_420) {
        cinfo.comp_info[0].h_samp_factor = 2; cinfo.comp_info[0].v_samp_factor = 2;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (cfg->ss == FJPEG_SUBSAMP_422) {
        cinfo.comp_info[0].h_samp_factor = 2; cinfo.comp_info[0].v_samp_factor = 1;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    } else if (cfg->ss == FJPEG_SUBSAMP_444) {
        cinfo.comp_info[0].h_samp_factor = 1; cinfo.comp_info[0].v_samp_factor = 1;
        cinfo.comp_info[1].h_samp_factor = 1; cinfo.comp_info[1].v_samp_factor = 1;
        cinfo.comp_info[2].h_samp_factor = 1; cinfo.comp_info[2].v_samp_factor = 1;
    }

    jpeg_start_compress(&cinfo, TRUE);
    for (size_t i = 0; i < cfg->num_markers; i++) {
        jpeg_write_marker(&cinfo, cfg->markers[i].marker,
                          cfg->markers[i].data, (unsigned int)cfg->markers[i].length);
    }
    int stride = cfg->stride > 0 ? cfg->stride : w * bpp;
    for (int y = 0; y < h; y++) {
        JSAMPROW r = (JSAMPROW)(src + (size_t)y * (size_t)stride);
        jpeg_write_scanlines(&cinfo, &r, 1);
    }
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    return (size_t)sz;
}

static size_t turbo_encode(const uint8_t *src, int w, int h, int q, fjpeg_subsamp_t ss, int opt, int rst,
                           uint8_t *out, size_t cap) {
    turbo_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.quality = q;
    cfg.ss = ss;
    cfg.pixfmt = FJPEG_PIXFMT_AUTO;
    cfg.opt = opt;
    cfg.rst_rows = rst;
    return turbo_encode_ex(src, w, h, &cfg, out, cap);
}

static int compare_dct(const uint8_t *a, size_t alen, const uint8_t *b, size_t blen, int *first_diff_info) {
    struct jpeg_decompress_struct d1, d2;
    struct jpeg_error_mgr e1, e2;
    d1.err = jpeg_std_error(&e1);
    d2.err = jpeg_std_error(&e2);
    jpeg_create_decompress(&d1);
    jpeg_create_decompress(&d2);
    jpeg_mem_src(&d1, a, (unsigned long)alen);
    jpeg_mem_src(&d2, b, (unsigned long)blen);
    jpeg_read_header(&d1, TRUE);
    jpeg_read_header(&d2, TRUE);
    jvirt_barray_ptr *c1 = jpeg_read_coefficients(&d1);
    jvirt_barray_ptr *c2 = jpeg_read_coefficients(&d2);
    int bad = 0;
    for (int ci = 0; ci < d1.num_components; ci++) {
        jpeg_component_info *ci1 = &d1.comp_info[ci];
        for (JDIMENSION by = 0; by < ci1->height_in_blocks; by++) {
            JBLOCKARRAY r1 = (*d1.mem->access_virt_barray)((j_common_ptr)&d1, c1[ci], by, 1, FALSE);
            JBLOCKARRAY r2 = (*d2.mem->access_virt_barray)((j_common_ptr)&d2, c2[ci], by, 1, FALSE);
            for (JDIMENSION bx = 0; bx < ci1->width_in_blocks; bx++) {
                for (int k = 0; k < 64; k++) {
                    if (r1[0][bx][k] != r2[0][bx][k]) {
                        if (bad == 0 && first_diff_info) {
                            first_diff_info[0] = ci;
                            first_diff_info[1] = (int)bx;
                            first_diff_info[2] = (int)by;
                            first_diff_info[3] = k;
                            first_diff_info[4] = r1[0][bx][k];
                            first_diff_info[5] = r2[0][bx][k];
                        }
                        bad++;
                    }
                }
            }
        }
    }
    jpeg_finish_decompress(&d1);
    jpeg_finish_decompress(&d2);
    jpeg_destroy_decompress(&d1);
    jpeg_destroy_decompress(&d2);
    return bad;
}

static int verify_quant_table_exact(const fjpeg_quant_t *qt) {
    for (int i = 0; i < 64; i++) {
        uint32_t d = (uint32_t)qt->qval[i] << 3;
        for (int c = -12000; c <= 12000; c++) {
            int av = c < 0 ? -c : c;
            int exact = (av + (int)(d >> 1)) / (int)d;
            if (c < 0) exact = -exact;

            uint32_t x = (uint32_t)av + qt->corr[i];
            uint32_t q_u16 = ((x * qt->recip[i]) >> 16) >> qt->shift[i];
            int res_u16 = c < 0 ? -(int)q_u16 : (int)q_u16;
            if (res_u16 != exact) {
                fprintf(stderr, "FAIL u16 recip: q=%u c=%d exact=%d got=%d\n", qt->qval[i], c, exact, res_u16);
                return 1;
            }
            uint32_t q_avx2 = (((x * qt->recip[i]) >> 16) * qt->scale[i]) >> 16;
            int res_avx2 = c < 0 ? -(int)q_avx2 : (int)q_avx2;
            if (res_avx2 != exact) {
                fprintf(stderr, "FAIL avx2 scale: q=%u c=%d exact=%d got=%d\n", qt->qval[i], c, exact, res_avx2);
                return 1;
            }
            int32_t prod_s15 = (int32_t)((2 * (int32_t)x * (int32_t)qt->s15_recip[i]) >> 16);
            int32_t q_s15 = prod_s15 >> (-qt->s15_nshift[i]);
            int res_s15 = c < 0 ? -(int)q_s15 : (int)q_s15;
            if (res_s15 != exact) {
                fprintf(stderr, "FAIL s15 recip: q=%u c=%d exact=%d got=%d\n", qt->qval[i], c, exact, res_s15);
                return 1;
            }
        }
    }
    return 0;
}

static int test_quant_reciprocals(void) {
    /* Exhaustively verify EVERY possible 8-bit baseline divisor q in [1..255] x 24001 values */
    fjpeg_quant_t qt;
    for (int base = 1; base <= 255; base += 64) {
        uint8_t raw[64];
        for (int i = 0; i < 64; i++) {
            int v = base + i;
            raw[i] = (uint8_t)(v <= 255 ? v : 255);
        }
        fjpeg_init_quant_raw(&qt, raw);
        if (verify_quant_table_exact(&qt) != 0) return 1;
    }
    /* Also verify all 100 IJG quality levels */
    fjpeg_quant_t ql, qc;
    for (int q_idx = 1; q_idx <= 100; q_idx++) {
        fjpeg_init_quant_tables(&ql, &qc, q_idx);
        if (verify_quant_table_exact(&ql) != 0) return 1;
    }
    printf("[PASS] Exhaustive reciprocal quantization test (all q=1..255 + 100 quality levels x 24001 values)\n");
    return 0;
}

static int test_ff_stuffers(void) {
    uint8_t src[512];
    uint8_t ref[1024], got[1024];
    for (int trial = 0; trial < 200; trial++) {
        size_t len = (size_t)(trial < 64 ? trial : (int)(xorshift32() % 450));
        for (size_t i = 0; i < len; i++) {
            uint32_t r = xorshift32();
            if (trial % 5 == 0) src[i] = 0xFF; /* 100% 0xFF flood */
            else if (trial % 5 == 1) src[i] = (r & 3) ? (uint8_t)r : 0xFF; /* 25% 0xFF */
            else src[i] = (uint8_t)r;
        }
        uint8_t *rp = ref;
        for (size_t i = 0; i < len; i++) {
            *rp++ = src[i];
            if (src[i] == 0xFF) *rp++ = 0x00;
        }
        size_t rlen = (size_t)(rp - ref);

        uint8_t *gp = fjpeg_stuff_ff_scalar(got, src, len);
        if ((size_t)(gp - got) != rlen || memcmp(ref, got, rlen) != 0) {
            fprintf(stderr, "FAIL fjpeg_stuff_ff_scalar trial=%d len=%zu\n", trial, len);
            return 1;
        }
#if defined(__aarch64__) || defined(_M_ARM64)
        gp = fjpeg_stuff_ff_neon(got, src, len);
        if ((size_t)(gp - got) != rlen || memcmp(ref, got, rlen) != 0) {
            fprintf(stderr, "FAIL fjpeg_stuff_ff_neon trial=%d len=%zu\n", trial, len);
            return 1;
        }
#endif
#if defined(__x86_64__) || defined(_M_X64)
        if (fjpeg_isa_supported(FJPEG_ISA_AVX2)) {
            gp = fjpeg_stuff_ff_avx2(got, src, len);
            if ((size_t)(gp - got) != rlen || memcmp(ref, got, rlen) != 0) {
                fprintf(stderr, "FAIL fjpeg_stuff_ff_avx2 trial=%d len=%zu\n", trial, len);
                return 1;
            }
        }
        if (fjpeg_isa_supported(FJPEG_ISA_AVX512)) {
            gp = fjpeg_stuff_ff_avx512(got, src, len);
            if ((size_t)(gp - got) != rlen || memcmp(ref, got, rlen) != 0) {
                fprintf(stderr, "FAIL fjpeg_stuff_ff_avx512 trial=%d len=%zu\n", trial, len);
                return 1;
            }
        }
#endif
    }
    printf("[PASS] 0xFF byte-stuffer stress tests (including 100%% 0xFF flood)\n");
    return 0;
}

static int test_param_validation(fjpeg_ctx_t *ctx, fjpeg_isa_t isa) {
    uint8_t dummy_src[128 * 128 * 4];
    for (size_t i = 0; i < sizeof(dummy_src); i++) dummy_src[i] = (uint8_t)(xorshift32() & 0xFF);
    uint8_t out[4096];
    size_t out_sz = 0;
    fjpeg_params_t p;

    /* fjpeg_max_output_size bounds */
    if (fjpeg_max_output_size(0, 16, FJPEG_SUBSAMP_420) != 0 ||
        fjpeg_max_output_size(16, 0, FJPEG_SUBSAMP_420) != 0 ||
        fjpeg_max_output_size(-1, 16, FJPEG_SUBSAMP_420) != 0 ||
        fjpeg_max_output_size(65536, 16, FJPEG_SUBSAMP_420) != 0 ||
        fjpeg_max_output_size(16, 65536, FJPEG_SUBSAMP_420) != 0 ||
        fjpeg_max_output_size(16, 16, (fjpeg_subsamp_t)-1) != 0 ||
        fjpeg_max_output_size(16, 16, (fjpeg_subsamp_t)4) != 0 ||
        fjpeg_max_output_size(65535, 1, FJPEG_SUBSAMP_420) == 0 ||
        fjpeg_max_output_size(1, 65535, FJPEG_SUBSAMP_GRAY) == 0) {
        fprintf(stderr, "FAIL fjpeg_max_output_size validation\n");
        return 1;
    }

    /* Null pointer checks */
    fjpeg_default_params(&p);
    p.isa = isa;
    if (fjpeg_encode(NULL, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, NULL, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 16, 16, 0, NULL, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, NULL, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), NULL) >= 0) {
        fprintf(stderr, "FAIL null pointer validation\n");
        return 1;
    }

    /* Dimension bounds (> 65535 truncation prevention) */
    if (fjpeg_encode(ctx, dummy_src, 0, 16, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, -4, 16, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 65536, 1, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 70000, 1, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 1, 0, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 1, -4, 0, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 1, 65536, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL dimension bounds validation\n");
        return 1;
    }

    /* Subsampling & pixfmt enum + consistency checks */
    p.subsamp = (fjpeg_subsamp_t)-1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL negative subsamp accepted\n"); return 1;
    }
    p.subsamp = (fjpeg_subsamp_t)4;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL out-of-range subsamp accepted\n"); return 1;
    }
    fjpeg_default_params(&p); p.isa = isa; p.pixfmt = (fjpeg_pixfmt_t)-1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL negative pixfmt accepted\n"); return 1;
    }
    p.pixfmt = (fjpeg_pixfmt_t)99;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL out-of-range pixfmt accepted\n"); return 1;
    }
    p.subsamp = FJPEG_SUBSAMP_420; p.pixfmt = FJPEG_PIXFMT_GRAY8;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL GRAY8 with 420 accepted\n"); return 1;
    }
    p.subsamp = FJPEG_SUBSAMP_GRAY; p.pixfmt = FJPEG_PIXFMT_RGB24;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL RGB24 with GRAY accepted\n"); return 1;
    }
    p.subsamp = FJPEG_SUBSAMP_GRAY; p.pixfmt = FJPEG_PIXFMT_RGBA;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL RGBA with GRAY accepted\n"); return 1;
    }

    /* Stride validation (negative & under-sized positive strides) */
    fjpeg_default_params(&p); p.isa = isa;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, -1, &p, out, sizeof(out), &out_sz) >= 0 ||
        fjpeg_encode(ctx, dummy_src, 16, 16, 47, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL RGB24 invalid stride accepted\n"); return 1;
    }
    p.pixfmt = FJPEG_PIXFMT_RGBA;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 63, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL RGBA invalid stride accepted\n"); return 1;
    }
    p.subsamp = FJPEG_SUBSAMP_GRAY; p.pixfmt = FJPEG_PIXFMT_GRAY8;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 15, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL GRAY8 invalid stride accepted\n"); return 1;
    }

    /* ISA & threads validation */
    fjpeg_default_params(&p); p.isa = (fjpeg_isa_t)-1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL negative isa accepted\n"); return 1;
    }
    p.isa = (fjpeg_isa_t)99;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL out-of-range isa accepted\n"); return 1;
    }
    fjpeg_default_params(&p); p.isa = isa; p.threads = -1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL negative threads accepted\n"); return 1;
    }

    /* Restart interval overflow & truncation checks */
    fjpeg_default_params(&p); p.isa = isa;
    p.restart_in_rows = -1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL negative restart_in_rows accepted\n"); return 1;
    }
    p.restart_in_rows = 0; p.restart_interval = -1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL negative restart_interval accepted\n"); return 1;
    }
    p.restart_interval = 65536;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL restart_interval=65536 accepted\n"); return 1;
    }
    p.restart_in_rows = 1; p.restart_interval = 1;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL simultaneous restart_in_rows & restart_interval accepted\n"); return 1;
    }
    /* Exact audit scenario: w=8192, 4:4:4 (mcus_x=1024), rst_rows=64 -> 65536 MUST fail! */
    fjpeg_default_params(&p); p.isa = isa; p.subsamp = FJPEG_SUBSAMP_444;
    p.restart_in_rows = 64;
    if (fjpeg_encode(ctx, dummy_src, 8192, 1, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL DRI overflow (8192x1 4:4:4 rst_rows=64 -> 65536) accepted\n"); return 1;
    }
    /* Signed int overflow check on restart_in_rows * mcus_x */
    p.restart_in_rows = INT_MAX;
    if (fjpeg_encode(ctx, dummy_src, 64, 64, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL signed overflow restart_in_rows=INT_MAX accepted\n"); return 1;
    }
    /* Valid near-limit boundary: w=8192, h=1, 4:4:4, rst_rows=63 -> 64512 <= 65535 MUST succeed & match turbo! */
    {
        uint8_t *wide_row = (uint8_t *)malloc(8192u * 3u);
        uint8_t *wide_t   = (uint8_t *)malloc(262144u);
        uint8_t *wide_f   = (uint8_t *)malloc(262144u);
        for (size_t i = 0; i < 8192u * 3u; i++) wide_row[i] = (uint8_t)(xorshift32() & 0xFF);
        fjpeg_default_params(&p); p.isa = isa; p.subsamp = FJPEG_SUBSAMP_444; p.restart_in_rows = 63;
        size_t sf = 0;
        int rc = fjpeg_encode(ctx, wide_row, 8192, 1, 0, &p, wide_f, 262144u, &sf);
        size_t st = turbo_encode(wide_row, 8192, 1, 85, FJPEG_SUBSAMP_444, 0, 63, wide_t, 262144u);
        if (rc != 0 || sf != st || memcmp(wide_t, wide_f, st) != 0) {
            fprintf(stderr, "FAIL valid DRI boundary 8192x1 rst_rows=63 (rc=%d st=%zu sf=%zu)\n", rc, st, sf);
            free(wide_row); free(wide_t); free(wide_f);
            return 1;
        }
        free(wide_row); free(wide_t); free(wide_f);
    }

    /* Custom quant table validation (0 entry forbidden) */
    uint8_t bad_qt[64];
    memset(bad_qt, 16, sizeof(bad_qt));
    bad_qt[37] = 0;
    fjpeg_default_params(&p); p.isa = isa; p.custom_qtable_luma = bad_qt;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL zero entry in custom_qtable_luma accepted\n"); return 1;
    }
    fjpeg_default_params(&p); p.isa = isa; p.custom_qtable_chroma = bad_qt;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL zero entry in custom_qtable_chroma accepted\n"); return 1;
    }

    /* Custom marker validation */
    fjpeg_default_params(&p); p.isa = isa; p.num_markers = 1; p.markers = NULL;
    if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
        fprintf(stderr, "FAIL NULL markers with num_markers=1 accepted\n"); return 1;
    }
    static const uint8_t bad_codes[] = { 0x00, 0xC0, 0xC4, 0xD8, 0xD9, 0xDA, 0xDB, 0xDD, 0xDF, 0xF0, 0xFF };
    uint8_t mdata[16] = { 1, 2, 3, 4 };
    for (size_t i = 0; i < sizeof(bad_codes); i++) {
        fjpeg_marker_t mk = { bad_codes[i], mdata, 4 };
        fjpeg_default_params(&p); p.isa = isa; p.markers = &mk; p.num_markers = 1;
        if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
            fprintf(stderr, "FAIL forbidden marker 0x%02X accepted\n", bad_codes[i]); return 1;
        }
    }
    {
        fjpeg_marker_t mk_big = { 0xE1, mdata, 65534 };
        fjpeg_default_params(&p); p.isa = isa; p.markers = &mk_big; p.num_markers = 1;
        if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
            fprintf(stderr, "FAIL marker length 65534 accepted\n"); return 1;
        }
        fjpeg_marker_t mk_null = { 0xE1, NULL, 4 };
        p.markers = &mk_null;
        if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, sizeof(out), &out_sz) >= 0) {
            fprintf(stderr, "FAIL marker NULL data with length=4 accepted\n"); return 1;
        }
    }

    /* Output capacity & canary overflow protection */
    {
        fjpeg_default_params(&p); p.isa = isa; p.quality = 100;
        if (fjpeg_encode(ctx, dummy_src, 16, 16, 0, &p, out, 512, &out_sz) != -2) {
            fprintf(stderr, "FAIL out_cap=512 did not return -2\n"); return 1;
        }
        uint8_t guard_buf[1280];
        memset(guard_buf, 0xA5, sizeof(guard_buf));
        int rc = fjpeg_encode(ctx, dummy_src, 128, 128, 0, &p, guard_buf, 1024, &out_sz);
        if (rc != -4) {
            fprintf(stderr, "FAIL undersized out_cap=1024 for 128x128 Q100 returned %d (expected -4)\n", rc);
            return 1;
        }
        for (size_t i = 1024; i < sizeof(guard_buf); i++) {
            if (guard_buf[i] != 0xA5) {
                fprintf(stderr, "FAIL canary corrupted at offset %zu after overflow\n", i);
                return 1;
            }
        }
    }

    printf("[PASS] Parameter & JPEG spec validation suite (dimensions, DRI overflow, strides, enums, markers, canary)\n");
    return 0;
}

static int test_all_100_qualities(fjpeg_ctx_t *ctx, fjpeg_isa_t isa,
                                  uint8_t *b_turbo, uint8_t *b_fjpeg, size_t cap) {
    uint8_t *img = (uint8_t *)malloc(67 * 53 * 3);
    for (size_t i = 0; i < 67u * 53u * 3u; i++) img[i] = (uint8_t)(xorshift32() & 0xFF);
    static const fjpeg_subsamp_t subs[] = { FJPEG_SUBSAMP_420, FJPEG_SUBSAMP_444, FJPEG_SUBSAMP_GRAY };
    int count = 0;
    for (int q = 1; q <= 100; q++) {
        for (size_t si = 0; si < 3; si++) {
            int opt = (q & 1);
            size_t st = turbo_encode(img, 67, 53, q, subs[si], opt, 0, b_turbo, cap);
            fjpeg_params_t p;
            fjpeg_default_params(&p);
            p.quality = q;
            p.subsamp = subs[si];
            p.optimize_coding = opt;
            p.isa = isa;
            size_t sf = 0;
            int rc = fjpeg_encode(ctx, img, 67, 53, 0, &p, b_fjpeg, cap, &sf);
            if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                fprintf(stderr, "FAIL Q=%d ss=%d opt=%d (rc=%d st=%zu sf=%zu)\n", q, (int)subs[si], opt, rc, st, sf);
                free(img);
                return 1;
            }
            count++;
        }
    }
    free(img);
    printf("[PASS] All 100 quality levels Q=1..100 (%s): %d/%d byte-identical to libjpeg-turbo\n",
           fjpeg_isa_name(isa), count, count);
    return 0;
}

static int test_extended_features(fjpeg_ctx_t *ctx, fjpeg_isa_t isa,
                                  uint8_t *b_turbo, uint8_t *b_fjpeg, size_t cap) {
    const size_t max_w = 320, max_h = 240;
    const size_t max_stride = max_w * 4u + 29u;
    uint8_t *img = (uint8_t *)malloc(max_stride * max_h);
    for (size_t i = 0; i < max_stride * max_h; i++) img[i] = (uint8_t)(xorshift32() & 0xFF);

    /* 1. Extended packed pixel formats: BGR24, RGBA, BGRA + padded strides + ST & Zero-DRI MT */
    static const fjpeg_pixfmt_t fmts[] = { FJPEG_PIXFMT_BGR24, FJPEG_PIXFMT_RGBA, FJPEG_PIXFMT_BGRA };
    static const fjpeg_subsamp_t csubs[] = { FJPEG_SUBSAMP_420, FJPEG_SUBSAMP_422, FJPEG_SUBSAMP_444 };
    static const int fdims[][2] = { {1, 1}, {7, 9}, {15, 17}, {33, 19}, {64, 64}, {193, 129}, {320, 240} };
    int pix_total = 0;
    for (size_t fi = 0; fi < 3; fi++) {
        int bpp = (fmts[fi] == FJPEG_PIXFMT_BGR24) ? 3 : 4;
        for (size_t di = 0; di < sizeof(fdims)/sizeof(fdims[0]); di++) {
            int w = fdims[di][0], h = fdims[di][1];
            int stride = (di & 1) ? (w * bpp + 13) : 0; /* test both tight & padded custom stride */
            for (size_t si = 0; si < 3; si++) {
                int opt = ((fi + di + si) % 3 == 0) ? 1 : 0;
                int threads = (di >= 4) ? 4 : 1;
                turbo_cfg_t cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.quality = (di & 1) ? 85 : 50;
                cfg.ss = csubs[si];
                cfg.pixfmt = fmts[fi];
                cfg.stride = stride;
                cfg.opt = opt;
                size_t st = turbo_encode_ex(img, w, h, &cfg, b_turbo, cap);

                fjpeg_params_t p;
                fjpeg_default_params(&p);
                p.quality = cfg.quality;
                p.subsamp = cfg.ss;
                p.pixfmt = cfg.pixfmt;
                p.optimize_coding = opt;
                p.threads = threads;
                p.isa = isa;
                size_t sf = 0;
                int rc = fjpeg_encode(ctx, img, w, h, stride, &p, b_fjpeg, cap, &sf);
                if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                    fprintf(stderr, "FAIL pixfmt=%d w=%d h=%d stride=%d ss=%d opt=%d th=%d (rc=%d st=%zu sf=%zu)\n",
                            (int)fmts[fi], w, h, stride, (int)csubs[si], opt, threads, rc, st, sf);
                    free(img);
                    return 1;
                }
                pix_total++;
            }
        }
    }
    printf("[PASS] Extended pixel formats BGR24/RGBA/BGRA + padded strides + MT (%s): %d/%d byte-identical\n",
           fjpeg_isa_name(isa), pix_total, pix_total);

    /* 2. Custom quantization tables (incl. all-1, all-255, mixed custom/standard & cache switchback) */
    uint8_t qt_ones[64], qt_max[64], qt_mix1[64], qt_mix2[64];
    for (int i = 0; i < 64; i++) {
        qt_ones[i] = 1;
        qt_max[i]  = 255;
        qt_mix1[i] = (uint8_t)(1 + ((i * 37 + 11) % 255));
        qt_mix2[i] = (uint8_t)(1 + ((i * 53 + 7)  % 255));
    }
    const uint8_t *qt_cases[][2] = {
        { qt_ones, qt_ones },
        { qt_max,  qt_max  },
        { qt_mix1, qt_mix2 },
        { qt_mix1, NULL    },
        { NULL,    qt_mix2 },
        { NULL,    NULL    } /* verify switching back to standard quality does not reuse stale custom table! */
    };
    int qt_total = 0;
    for (size_t qi = 0; qi < sizeof(qt_cases)/sizeof(qt_cases[0]); qi++) {
        for (size_t si = 0; si < 4; si++) {
            fjpeg_subsamp_t ss = (fjpeg_subsamp_t)si;
            int opt = (int)(qi & 1);
            turbo_cfg_t cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.quality = 73;
            cfg.ss = ss;
            cfg.opt = opt;
            cfg.q_luma = qt_cases[qi][0];
            cfg.q_chroma = qt_cases[qi][1];
            size_t st = turbo_encode_ex(img, 97, 71, &cfg, b_turbo, cap);

            fjpeg_params_t p;
            fjpeg_default_params(&p);
            p.quality = 73;
            p.subsamp = ss;
            p.optimize_coding = opt;
            p.custom_qtable_luma = qt_cases[qi][0];
            p.custom_qtable_chroma = qt_cases[qi][1];
            p.isa = isa;
            size_t sf = 0;
            int rc = fjpeg_encode(ctx, img, 97, 71, 0, &p, b_fjpeg, cap, &sf);
            if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                fprintf(stderr, "FAIL custom quant case=%zu ss=%d opt=%d (rc=%d st=%zu sf=%zu)\n",
                        qi, (int)ss, opt, rc, st, sf);
                free(img);
                return 1;
            }
            qt_total++;
        }
    }
    printf("[PASS] Custom 8-bit quantization tables & cache switchback (%s): %d/%d byte-identical\n",
           fjpeg_isa_name(isa), qt_total, qt_total);

    /* 3. Custom APP0..APP15 / COM markers + omit_jfif */
    static const uint8_t exif_stub[] = { 'E','x','i','f',0,0,'M','M',0,42,0,0,0,8,0,0 };
    static const uint8_t icc_stub[]  = { 'I','C','C','_','P','R','O','F','I','L','E',0,1,1, 0xDE,0xAD,0xBE,0xEF };
    static const uint8_t com_stub[]  = "fastlibjpeg marker test";
    fjpeg_marker_t multi_markers[4] = {
        { 0xE1, exif_stub, sizeof(exif_stub) },
        { 0xE2, icc_stub,  sizeof(icc_stub)  },
        { 0xFE, com_stub,  sizeof(com_stub) - 1 },
        { 0xED, NULL,      0 } /* valid empty marker segment */
    };
    int mk_total = 0;
    for (int omit = 0; omit <= 1; omit++) {
        for (int opt = 0; opt <= 1; opt++) {
            for (int th = 1; th <= 4; th += 3) {
                turbo_cfg_t cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.quality = 85;
                cfg.ss = FJPEG_SUBSAMP_420;
                cfg.opt = opt;
                cfg.markers = multi_markers;
                cfg.num_markers = 4;
                cfg.omit_jfif = omit;
                size_t st = turbo_encode_ex(img, 129, 97, &cfg, b_turbo, cap);

                fjpeg_params_t p;
                fjpeg_default_params(&p);
                p.quality = 85;
                p.subsamp = FJPEG_SUBSAMP_420;
                p.optimize_coding = opt;
                p.threads = th;
                p.markers = multi_markers;
                p.num_markers = 4;
                p.omit_jfif = omit;
                p.isa = isa;
                size_t sf = 0;
                int rc = fjpeg_encode(ctx, img, 129, 97, 0, &p, b_fjpeg, cap, &sf);
                if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                    fprintf(stderr, "FAIL custom markers omit=%d opt=%d th=%d (rc=%d st=%zu sf=%zu)\n",
                            omit, opt, th, rc, st, sf);
                    free(img);
                    return 1;
                }
                mk_total++;
            }
        }
    }
    printf("[PASS] Custom APP1/APP2/APP13/COM markers + omit_jfif (%s): %d/%d byte-identical\n",
           fjpeg_isa_name(isa), mk_total, mk_total);

    /* 4. Arbitrary MCU restart intervals (non-row-aligned & row-aligned, ST + MT, std + opt) */
    static const int rintervals[] = { 1, 2, 3, 5, 7, 13, 16, 17, 64, 127, 65535 };
    static const int rdims[][2]   = { {1, 1}, {17, 15}, {63, 47}, {193, 129}, {320, 240} };
    static const int rthreads[]   = { 1, 2, 4, 8 };
    int ri_total = 0;
    for (size_t di = 0; di < sizeof(rdims)/sizeof(rdims[0]); di++) {
        int w = rdims[di][0], h = rdims[di][1];
        for (size_t si = 0; si < 4; si++) {
            fjpeg_subsamp_t ss = (fjpeg_subsamp_t)si;
            for (size_t ri = 0; ri < sizeof(rintervals)/sizeof(rintervals[0]); ri++) {
                int interval = rintervals[ri];
                int opt = ((di + si + ri) % 3 == 0) ? 1 : 0;
                turbo_cfg_t cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.quality = (ri & 1) ? 85 : 50;
                cfg.ss = ss;
                cfg.opt = opt;
                cfg.rst_interval = interval;
                size_t st = turbo_encode_ex(img, w, h, &cfg, b_turbo, cap);

                for (size_t ti = 0; ti < sizeof(rthreads)/sizeof(rthreads[0]); ti++) {
                    if (ti > 0 && di < 2) continue; /* test MT on multi-row dims */
                    fjpeg_params_t p;
                    fjpeg_default_params(&p);
                    p.quality = cfg.quality;
                    p.subsamp = ss;
                    p.optimize_coding = opt;
                    p.restart_interval = interval;
                    p.threads = rthreads[ti];
                    p.isa = isa;
                    size_t sf = 0;
                    int rc = fjpeg_encode(ctx, img, w, h, 0, &p, b_fjpeg, cap, &sf);
                    if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                        fprintf(stderr, "FAIL restart_interval=%d w=%d h=%d ss=%d opt=%d th=%d (rc=%d st=%zu sf=%zu)\n",
                                interval, w, h, (int)ss, opt, rthreads[ti], rc, st, sf);
                        free(img);
                        return 1;
                    }
                    ri_total++;
                }
            }
        }
    }
    printf("[PASS] Arbitrary MCU restart_interval ST & MT (%s): %d/%d byte-identical\n",
           fjpeg_isa_name(isa), ri_total, ri_total);

    free(img);
    return 0;
}

int main(int argc, char **argv) {
    fjpeg_isa_t isa = FJPEG_ISA_AUTO;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--isa") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "scalar") == 0) isa = FJPEG_ISA_SCALAR;
            else if (strcmp(s, "neon") == 0) isa = FJPEG_ISA_NEON;
            else if (strcmp(s, "avx2") == 0) isa = FJPEG_ISA_AVX2;
            else if (strcmp(s, "avx512") == 0) isa = FJPEG_ISA_AVX512;
        }
    }
    if (isa == FJPEG_ISA_AUTO) {
        isa = fjpeg_best_isa();
    } else if (!fjpeg_isa_supported(isa)) {
        fprintf(stderr, "ERROR: requested ISA %s is not supported on this CPU\n", fjpeg_isa_name(isa));
        return 2;
    }

    if (test_quant_reciprocals() != 0) return 1;
    if (test_ff_stuffers() != 0) return 1;

    static const int dims[][2] = {
        {1, 1}, {7, 9}, {8, 8}, {15, 17}, {16, 16}, {17, 15},
        {31, 33}, {32, 32}, {48, 32}, {63, 47}, {64, 64}, {127, 65}, {193, 129}
    };
    static const int quals[] = { 1, 10, 50, 75, 85, 95, 99, 100 };
    static const fjpeg_subsamp_t subs[] = {
        FJPEG_SUBSAMP_420, FJPEG_SUBSAMP_422, FJPEG_SUBSAMP_444, FJPEG_SUBSAMP_GRAY
    };

    fjpeg_ctx_t *ctx = fjpeg_ctx_create();
    size_t cap = 4 * 1024 * 1024;
    uint8_t *b_turbo = (uint8_t *)malloc(cap);
    uint8_t *b_fjpeg = (uint8_t *)malloc(cap);
    uint8_t *img = (uint8_t *)malloc(256 * 256 * 3);

    if (test_param_validation(ctx, isa) != 0) return 1;

    int total = 0, byte_exact = 0;
    for (size_t di = 0; di < sizeof(dims)/sizeof(dims[0]); di++) {
        int w = dims[di][0], h = dims[di][1];
        for (int pat = 0; pat < 3; pat++) {
            for (int i = 0; i < w * h * 3; i++) {
                if (pat == 0) img[i] = (uint8_t)(xorshift32() & 0xFF);            /* High-entropy noise */
                else if (pat == 1) img[i] = (uint8_t)((i * 7 + (i / 3)) & 0xFF); /* Gradient + edges */
                else img[i] = (di & 1) ? 255 : 0;                                /* Solid white / black */
            }
            for (size_t si = 0; si < 4; si++) {
                for (size_t qi = 0; qi < sizeof(quals)/sizeof(quals[0]); qi++) {
                    int q = quals[qi];
                    int opt = ((di + qi + pat) % 3 == 0) ? 1 : 0;
                    int rst = ((di + si + qi) % 4 == 0) ? 1 : 0;

                    size_t st = turbo_encode(img, w, h, q, subs[si], opt, rst, b_turbo, cap);
                    fjpeg_params_t p;
                    fjpeg_default_params(&p);
                    p.quality = q;
                    p.subsamp = subs[si];
                    p.optimize_coding = opt;
                    p.restart_in_rows = rst;
                    p.isa = isa;
                    size_t sf = 0;
                    int rc = fjpeg_encode(ctx, img, w, h, 0, &p, b_fjpeg, cap, &sf);
                    if (rc != 0) {
                        fprintf(stderr, "FAIL rc=%d w=%d h=%d q=%d ss=%d opt=%d rst=%d\n",
                                rc, w, h, q, (int)subs[si], opt, rst);
                        return 1;
                    }
                    int info[6] = {0};
                    int bad = compare_dct(b_turbo, st, b_fjpeg, sf, info);
                    if (bad != 0) {
                        fprintf(stderr, "FAIL DCT mismatch (%d) w=%d h=%d pat=%d q=%d ss=%d opt=%d rst=%d "
                                "(first: comp=%d bx=%d by=%d k=%d turbo=%d fjpeg=%d)\n",
                                bad, w, h, pat, q, (int)subs[si], opt, rst,
                                info[0], info[1], info[2], info[3], info[4], info[5]);
                        return 1;
                    }
                    if (st != sf || memcmp(b_turbo, b_fjpeg, st) != 0) {
                        fprintf(stderr, "FAIL ST bitstream mismatch (%s) w=%d h=%d pat=%d q=%d ss=%d opt=%d rst=%d "
                                "(turbo=%zu fjpeg=%zu)\n",
                                fjpeg_isa_name(isa), w, h, pat, q, (int)subs[si], opt, rst, st, sf);
                        return 1;
                    }
                    byte_exact++;
                    total++;
                }
            }
        }
    }

    printf("[PASS] Exhaustive exactness suite (%s): %d/%d 0-diff DCT exact (%d/%d byte-identical to libjpeg-turbo)\n",
           fjpeg_isa_name(isa), total, total, byte_exact, total);

    if (test_all_100_qualities(ctx, isa, b_turbo, b_fjpeg, cap) != 0) return 1;
    if (test_extended_features(ctx, isa, b_turbo, b_fjpeg, cap) != 0) return 1;

    /* Multi-threaded byte-identical standard Huffman verification (BOTH rst = 0 AND rst > 0, threads = 2, 4, 8, 3) */
    static const int mt_dims[][2] = { {7, 35}, {17, 15}, {63, 47}, {193, 129}, {320, 240}, {513, 385} };
    static const int mt_rsts[] = { 0, 1, 2, 3 };
    static const int mt_threads[] = { 2, 4, 8, 3 }; /* grows then shrinks pool on same ctx! */
    uint8_t *mt_img = (uint8_t *)malloc(520 * 400 * 3);
    for (size_t i = 0; i < 520u * 400u * 3u; i++) mt_img[i] = (uint8_t)(xorshift32() & 0xFF);
    int mt_total = 0;
    for (size_t di = 0; di < sizeof(mt_dims)/sizeof(mt_dims[0]); di++) {
        int w = mt_dims[di][0], h = mt_dims[di][1];
        for (size_t si = 0; si < 4; si++) {
            int q = (si == 2) ? 95 : 85;
            for (size_t ri = 0; ri < 2; ri++) {
                int rst = (ri == 0) ? 0 : mt_rsts[1 + ((di + si) % 3)];
                size_t st = turbo_encode(mt_img, w, h, q, subs[si], 0, rst, b_turbo, cap);
                for (size_t ti = 0; ti < sizeof(mt_threads)/sizeof(mt_threads[0]); ti++) {
                    fjpeg_params_t p;
                    fjpeg_default_params(&p);
                    p.quality = q;
                    p.subsamp = subs[si];
                    p.restart_in_rows = rst;
                    p.threads = mt_threads[ti];
                    p.isa = isa;
                    size_t sf = 0;
                    int rc = fjpeg_encode(ctx, mt_img, w, h, 0, &p, b_fjpeg, cap, &sf);
                    if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                        fprintf(stderr, "FAIL MT (%s) rc=%d w=%d h=%d ss=%d rst=%d threads=%d (turbo=%zu fjpeg=%zu)\n",
                                fjpeg_isa_name(isa), rc, w, h, (int)subs[si], rst, mt_threads[ti], st, sf);
                        return 1;
                    }
                    mt_total++;
                }
            }
        }
    }
    printf("[PASS] Multi-threaded standard Huffman suite (%s): %d/%d byte-identical to libjpeg-turbo (rst=0 & rst>0)\n",
           fjpeg_isa_name(isa), mt_total, mt_total);

    /* Multi-threaded 2-pass optimal Huffman verification (BOTH rst = 0 AND rst > 0!) */
    static const int mt_opt_rsts[] = { 0, 1, 3 };
    int mt_opt_total = 0;
    for (size_t di = 0; di < sizeof(mt_dims)/sizeof(mt_dims[0]); di++) {
        int w = mt_dims[di][0], h = mt_dims[di][1];
        for (size_t si = 0; si < 4; si++) {
            int q = (si == 2) ? 95 : ((di & 1) ? 50 : 85);
            for (size_t ri = 0; ri < sizeof(mt_opt_rsts)/sizeof(mt_opt_rsts[0]); ri++) {
                int rst = mt_opt_rsts[ri];
                size_t st = turbo_encode(mt_img, w, h, q, subs[si], 1, rst, b_turbo, cap);
                for (size_t ti = 0; ti < sizeof(mt_threads)/sizeof(mt_threads[0]); ti++) {
                    fjpeg_params_t p;
                    fjpeg_default_params(&p);
                    p.quality = q;
                    p.subsamp = subs[si];
                    p.optimize_coding = 1;
                    p.restart_in_rows = rst;
                    p.threads = mt_threads[ti];
                    p.isa = isa;
                    size_t sf = 0;
                    int rc = fjpeg_encode(ctx, mt_img, w, h, 0, &p, b_fjpeg, cap, &sf);
                    if (rc != 0 || sf != st || memcmp(b_turbo, b_fjpeg, st) != 0) {
                        fprintf(stderr, "FAIL MT-OPT (%s) rc=%d w=%d h=%d q=%d ss=%d rst=%d threads=%d (turbo=%zu fjpeg=%zu)\n",
                                fjpeg_isa_name(isa), rc, w, h, q, (int)subs[si], rst, mt_threads[ti], st, sf);
                        return 1;
                    }
                    mt_opt_total++;
                }
            }
        }
    }
    printf("[PASS] Multi-threaded 2-pass optimal Huffman suite (%s): %d/%d byte-identical to libjpeg-turbo (rst=0 & rst>0)\n",
           fjpeg_isa_name(isa), mt_opt_total, mt_opt_total);
    free(mt_img);

    free(img);
    free(b_turbo);
    free(b_fjpeg);
    fjpeg_ctx_destroy(ctx);
    return 0;
}
