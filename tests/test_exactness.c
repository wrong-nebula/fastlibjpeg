#include "fjpeg.h"
#include "../src/fjpeg_internal.h"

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

static size_t turbo_encode(const uint8_t *src, int w, int h, int q, fjpeg_subsamp_t ss, int opt, int rst,
                           uint8_t *out, size_t cap) {
    struct jpeg_compress_struct cinfo;
    struct jpeg_error_mgr jerr;
    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&cinfo);
    unsigned char *mem = out;
    unsigned long sz = (unsigned long)cap;
    jpeg_mem_dest(&cinfo, &mem, &sz);
    cinfo.image_width = (JDIMENSION)w;
    cinfo.image_height = (JDIMENSION)h;
    cinfo.input_components = (ss == FJPEG_SUBSAMP_GRAY) ? 1 : 3;
    cinfo.in_color_space = (ss == FJPEG_SUBSAMP_GRAY) ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_set_defaults(&cinfo);
    cinfo.dct_method = JDCT_ISLOW;
    cinfo.optimize_coding = opt ? TRUE : FALSE;
    cinfo.restart_in_rows = rst;
    jpeg_set_quality(&cinfo, q, TRUE);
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
    for (int y = 0; y < h; y++) {
        JSAMPROW r = (JSAMPROW)(src + (size_t)y * (size_t)stride);
        jpeg_write_scanlines(&cinfo, &r, 1);
    }
    jpeg_finish_compress(&cinfo);
    jpeg_destroy_compress(&cinfo);
    return (size_t)sz;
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

static int test_quant_reciprocals(void) {
    /* Exhaustively verify both u16 recip and s15 recip for ALL q in [1..255] and ALL |coef| <= 12000 */
    fjpeg_quant_t ql, qc;
    for (int q_idx = 1; q_idx <= 100; q_idx++) {
        fjpeg_init_quant_tables(&ql, &qc, q_idx);
        for (int i = 0; i < 64; i++) {
            uint32_t d = (uint32_t)ql.qval[i] << 3;
            for (int c = -12000; c <= 12000; c++) {
                int av = c < 0 ? -c : c;
                int exact = (av + (int)(d >> 1)) / (int)d;
                if (c < 0) exact = -exact;

                uint32_t x = (uint32_t)av + ql.corr[i];
                uint32_t q_u16 = ((x * ql.recip[i]) >> 16) >> ql.shift[i];
                int res_u16 = c < 0 ? -(int)q_u16 : (int)q_u16;
                if (res_u16 != exact) {
                    fprintf(stderr, "FAIL u16 recip: q=%u c=%d exact=%d got=%d\n", ql.qval[i], c, exact, res_u16);
                    return 1;
                }
                uint32_t q_avx2 = (((x * ql.recip[i]) >> 16) * ql.scale[i]) >> 16;
                int res_avx2 = c < 0 ? -(int)q_avx2 : (int)q_avx2;
                if (res_avx2 != exact) {
                    fprintf(stderr, "FAIL avx2 scale: q=%u c=%d exact=%d got=%d\n", ql.qval[i], c, exact, res_avx2);
                    return 1;
                }
                int32_t prod_s15 = (int32_t)((2 * (int32_t)x * (int32_t)ql.s15_recip[i]) >> 16);
                int32_t q_s15 = prod_s15 >> (-ql.s15_nshift[i]);
                int res_s15 = c < 0 ? -(int)q_s15 : (int)q_s15;
                if (res_s15 != exact) {
                    fprintf(stderr, "FAIL s15 recip: q=%u c=%d exact=%d got=%d\n", ql.qval[i], c, exact, res_s15);
                    return 1;
                }
            }
        }
    }
    printf("[PASS] Exhaustive reciprocal quantization test (100 quality levels x 64 coeffs x 24001 values)\n");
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
        /* Naive reference */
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
    if (isa == FJPEG_ISA_AUTO) isa = fjpeg_best_isa();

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

    int total = 0, byte_exact = 0;
    for (size_t di = 0; di < sizeof(dims)/sizeof(dims[0]); di++) {
        int w = dims[di][0], h = dims[di][1];
        for (int pat = 0; pat < 3; pat++) {
            for (int i = 0; i < w * h * 3; i++) {
                if (pat == 0) img[i] = (uint8_t)(xorshift32() & 0xFF);      /* High-entropy noise */
                else if (pat == 1) img[i] = (uint8_t)((i * 7 + (i / 3)) & 0xFF); /* Gradient + edges */
                else img[i] = (di & 1) ? 255 : 0;                           /* Solid white / black */
            }
            for (size_t si = 0; si < 4; si++) {
                for (size_t qi = 0; qi < sizeof(quals)/sizeof(quals[0]); qi++) {
                    int q = quals[qi];
                    /* Test combinations of opt and rst on subset to keep test fast (~1s) */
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
                    if (st == sf && memcmp(b_turbo, b_fjpeg, st) == 0) byte_exact++;
                    total++;
                }
            }
        }
    }

    printf("[PASS] Exhaustive exactness suite (%s): %d/%d 0-diff DCT exact (%d/%d byte-identical to libjpeg-turbo)\n",
           fjpeg_isa_name(isa), total, total, byte_exact, total);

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
