#include "fjpeg_huff_inline.h"

#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>
#include <string.h>

/* ---------------- AVX-512 64-Byte Speculative-Store 0xFF Byte-Stuffer ---------------- */

uint8_t *fjpeg_stuff_ff_avx512(uint8_t *FJPEG_RESTRICT dst, const uint8_t *FJPEG_RESTRICT src, size_t len) {
    const uint8_t *end = src + len;
    const __m512i vff = _mm512_set1_epi8((char)0xFF);

    while (src + 64 <= end) {
        __m512i v = _mm512_loadu_si512(src);
        uint64_t mask = (uint64_t)_mm512_cmpeq_epi8_mask(v, vff);
        _mm512_storeu_si512(dst, v);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 64;
            src += 64;
        } else {
            int k = __builtin_ctzll(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    const __m256i vff32 = _mm512_castsi512_si256(vff);
    while (src + 32 <= end) {
        __m256i v = _mm256_loadu_si256((const __m256i *)src);
        uint32_t mask = (uint32_t)_mm256_cmpeq_epi8_mask(v, vff32);
        _mm256_storeu_si256((__m256i *)dst, v);
        if (FJPEG_LIKELY(mask == 0)) {
            dst += 32;
            src += 32;
        } else {
            int k = __builtin_ctz(mask);
            dst[k + 1] = 0x00;
            dst += k + 2;
            src += k + 1;
        }
    }
    while (src < end) {
        uint8_t b = *src++;
        *dst++ = b;
        if (FJPEG_UNLIKELY(b == 0xFF)) *dst++ = 0x00;
    }
    return dst;
}

/* ---------------- AVX-512 4-Block Parallel In-Lane 8x8 Transpose ---------------- */

#define AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7) do { \
    __m512i _t0 = _mm512_unpacklo_epi16(r0, r1); \
    __m512i _t1 = _mm512_unpackhi_epi16(r0, r1); \
    __m512i _t2 = _mm512_unpacklo_epi16(r2, r3); \
    __m512i _t3 = _mm512_unpackhi_epi16(r2, r3); \
    __m512i _t4 = _mm512_unpacklo_epi16(r4, r5); \
    __m512i _t5 = _mm512_unpackhi_epi16(r4, r5); \
    __m512i _t6 = _mm512_unpacklo_epi16(r6, r7); \
    __m512i _t7 = _mm512_unpackhi_epi16(r6, r7); \
    \
    __m512i _u0 = _mm512_unpacklo_epi32(_t0, _t2); \
    __m512i _u1 = _mm512_unpackhi_epi32(_t0, _t2); \
    __m512i _u2 = _mm512_unpacklo_epi32(_t1, _t3); \
    __m512i _u3 = _mm512_unpackhi_epi32(_t1, _t3); \
    __m512i _u4 = _mm512_unpacklo_epi32(_t4, _t6); \
    __m512i _u5 = _mm512_unpackhi_epi32(_t4, _t6); \
    __m512i _u6 = _mm512_unpacklo_epi32(_t5, _t7); \
    __m512i _u7 = _mm512_unpackhi_epi32(_t5, _t7); \
    \
    r0 = _mm512_unpacklo_epi64(_u0, _u4); \
    r1 = _mm512_unpackhi_epi64(_u0, _u4); \
    r2 = _mm512_unpacklo_epi64(_u1, _u5); \
    r3 = _mm512_unpackhi_epi64(_u1, _u5); \
    r4 = _mm512_unpacklo_epi64(_u2, _u6); \
    r5 = _mm512_unpackhi_epi64(_u2, _u6); \
    r6 = _mm512_unpacklo_epi64(_u3, _u7); \
    r7 = _mm512_unpackhi_epi64(_u3, _u7); \
} while (0)

/* ---------------- AVX-512 4-Block Parallel 4x4 Direct vpmaddwd ISLOW 1D FDCT ---------------- */

#define PACK_S16_PAIR_512(lo16, hi16) \
    ((int)(((uint32_t)(uint16_t)(int16_t)(hi16) << 16) | (uint32_t)(uint16_t)(int16_t)(lo16)))

#define AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, SHIFT, IS_PASS1) do { \
    __m512i _t0 = _mm512_add_epi16(r0, r7); \
    __m512i _t7 = _mm512_sub_epi16(r0, r7); \
    __m512i _t1 = _mm512_add_epi16(r1, r6); \
    __m512i _t6 = _mm512_sub_epi16(r1, r6); \
    __m512i _t2 = _mm512_add_epi16(r2, r5); \
    __m512i _t5 = _mm512_sub_epi16(r2, r5); \
    __m512i _t3 = _mm512_add_epi16(r3, r4); \
    __m512i _t4 = _mm512_sub_epi16(r3, r4); \
    \
    __m512i _t10 = _mm512_add_epi16(_t0, _t3); \
    __m512i _t13 = _mm512_sub_epi16(_t0, _t3); \
    __m512i _t11 = _mm512_add_epi16(_t1, _t2); \
    __m512i _t12 = _mm512_sub_epi16(_t1, _t2); \
    \
    if (IS_PASS1) { \
        r0 = _mm512_slli_epi16(_mm512_add_epi16(_t10, _t11), 2); \
        r4 = _mm512_slli_epi16(_mm512_sub_epi16(_t10, _t11), 2); \
    } else { \
        __m512i _v2 = _mm512_set1_epi16(2); \
        r0 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_add_epi16(_t10, _t11), _v2), 2); \
        r4 = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_t10, _t11), _v2), 2); \
    } \
    \
    __m512i _vrnd = _mm512_set1_epi32(1 << ((SHIFT) - 1)); \
    \
    __m512i _e_lo = _mm512_unpacklo_epi16(_t12, _t13); \
    __m512i _e_hi = _mm512_unpackhi_epi16(_t12, _t13); \
    __m512i _ce2  = _mm512_set1_epi32(PACK_S16_PAIR_512(  4433, 10703)); \
    __m512i _ce6  = _mm512_set1_epi32(PACK_S16_PAIR_512(-10704,  4433)); \
    __m512i _e2l  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_lo, _ce2), _vrnd), SHIFT); \
    __m512i _e2h  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_hi, _ce2), _vrnd), SHIFT); \
    __m512i _e6l  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_lo, _ce6), _vrnd), SHIFT); \
    __m512i _e6h  = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(_e_hi, _ce6), _vrnd), SHIFT); \
    r2 = _mm512_packs_epi32(_e2l, _e2h); \
    r6 = _mm512_packs_epi32(_e6l, _e6h); \
    \
    __m512i _t45l = _mm512_unpacklo_epi16(_t4, _t5); \
    __m512i _t45h = _mm512_unpackhi_epi16(_t4, _t5); \
    __m512i _t67l = _mm512_unpacklo_epi16(_t6, _t7); \
    __m512i _t67h = _mm512_unpackhi_epi16(_t6, _t7); \
    \
    __m512i _c7a = _mm512_set1_epi32(PACK_S16_PAIR_512(-11363,  9633)); \
    __m512i _c7b = _mm512_set1_epi32(PACK_S16_PAIR_512( -6436,  2260)); \
    __m512i _o7l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c7a), _mm512_madd_epi16(_t67l, _c7b)), _vrnd), SHIFT); \
    __m512i _o7h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c7a), _mm512_madd_epi16(_t67h, _c7b)), _vrnd), SHIFT); \
    r7 = _mm512_packs_epi32(_o7l, _o7h); \
    \
    __m512i _c5a = _mm512_set1_epi32(PACK_S16_PAIR_512(  9633,  2261)); \
    __m512i _c5b = _mm512_set1_epi32(PACK_S16_PAIR_512(-11362,  6437)); \
    __m512i _o5l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c5a), _mm512_madd_epi16(_t67l, _c5b)), _vrnd), SHIFT); \
    __m512i _o5h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c5a), _mm512_madd_epi16(_t67h, _c5b)), _vrnd), SHIFT); \
    r5 = _mm512_packs_epi32(_o5l, _o5h); \
    \
    __m512i _c3a = _mm512_set1_epi32(PACK_S16_PAIR_512( -6436,-11362)); \
    __m512i _c3b = _mm512_set1_epi32(PACK_S16_PAIR_512( -2259,  9633)); \
    __m512i _o3l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c3a), _mm512_madd_epi16(_t67l, _c3b)), _vrnd), SHIFT); \
    __m512i _o3h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c3a), _mm512_madd_epi16(_t67h, _c3b)), _vrnd), SHIFT); \
    r3 = _mm512_packs_epi32(_o3l, _o3h); \
    \
    __m512i _c1a = _mm512_set1_epi32(PACK_S16_PAIR_512(  2260,  6437)); \
    __m512i _c1b = _mm512_set1_epi32(PACK_S16_PAIR_512(  9633, 11363)); \
    __m512i _o1l = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45l, _c1a), _mm512_madd_epi16(_t67l, _c1b)), _vrnd), SHIFT); \
    __m512i _o1h = _mm512_srai_epi32(_mm512_add_epi32(_mm512_add_epi32( \
        _mm512_madd_epi16(_t45h, _c1a), _mm512_madd_epi16(_t67h, _c1b)), _vrnd), SHIFT); \
    r1 = _mm512_packs_epi32(_o1l, _o1h); \
} while (0)

/* ---------------- AVX-512BW vpsrlvw Quant + 2-op vpermt2w Zigzag + 2-op nzmask ---------------- */

static FJPEG_ALIGN(64) const int16_t zz_idx_lo_512[32] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
};
static FJPEG_ALIGN(64) const int16_t zz_idx_hi_512[32] = {
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};

FJPEG_INLINE __m512i quant_row_avx512_m(__m512i c, const fjpeg_quant_t *qt, int row, __m512i vzero, __m512i *out_mag) {
    __mmask32 neg = _mm512_movepi16_mask(c);
    __m512i av    = _mm512_abs_epi16(c);
    __m512i sum   = _mm512_add_epi16(av, _mm512_load_si512(qt->corr_512[row]));
    __m512i prod  = _mm512_mulhi_epu16(sum, _mm512_load_si512(qt->recip_512[row]));
    __m512i mag   = _mm512_srlv_epi16(prod, _mm512_load_si512(qt->shift_512[row]));
    *out_mag = mag;
    return _mm512_mask_sub_epi16(mag, neg, vzero, mag);
}

/* Repack 4x128-bit lanes across 4 ZMMs: r0..r3 -> b0..b3 (each b_k = [r0_Lk, r1_Lk, r2_Lk, r3_Lk]) */
#define AVX512_REPACK_4LANES(r0, r1, r2, r3, b0, b1, b2, b3) do { \
    __m512i _p0 = _mm512_shuffle_i64x2(r0, r1, 0x44); \
    __m512i _p1 = _mm512_shuffle_i64x2(r0, r1, 0xEE); \
    __m512i _p2 = _mm512_shuffle_i64x2(r2, r3, 0x44); \
    __m512i _p3 = _mm512_shuffle_i64x2(r2, r3, 0xEE); \
    b0 = _mm512_shuffle_i64x2(_p0, _p2, 0x88); \
    b1 = _mm512_shuffle_i64x2(_p0, _p2, 0xDD); \
    b2 = _mm512_shuffle_i64x2(_p1, _p3, 0x88); \
    b3 = _mm512_shuffle_i64x2(_p1, _p3, 0xDD); \
} while (0)

#define AVX512_ZZ_STORE_1BLK(top, bot, idx_lo, idx_hi, dst, nz_dst, val_ok) do { \
    __m512i _zlo = _mm512_permutex2var_epi16((top), (idx_lo), (bot)); \
    __m512i _zhi = _mm512_permutex2var_epi16((top), (idx_hi), (bot)); \
    _mm512_store_si512((dst) +  0, _zlo); \
    _mm512_store_si512((dst) + 32, _zhi); \
    (nz_dst) = ((uint64_t)_mm512_mask_test_epi16_mask(0xFFFFFFFEu, _zlo, _zlo) | (uint64_t)(val_ok)) \
             | ((uint64_t)_mm512_test_epi16_mask(_zhi, _zhi) << 32); \
} while (0)

#define AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qt, vzero, idx_lo, idx_hi, d0, d1, d2, d3, n0, n1, n2, n3) do { \
    __m512i _m0, _m1, _m2, _m3, _m4, _m5, _m6, _m7; \
    r0 = quant_row_avx512_m(r0, qt, 0, vzero, &_m0); \
    r1 = quant_row_avx512_m(r1, qt, 1, vzero, &_m1); \
    r2 = quant_row_avx512_m(r2, qt, 2, vzero, &_m2); \
    r3 = quant_row_avx512_m(r3, qt, 3, vzero, &_m3); \
    r4 = quant_row_avx512_m(r4, qt, 4, vzero, &_m4); \
    r5 = quant_row_avx512_m(r5, qt, 5, vzero, &_m5); \
    r6 = quant_row_avx512_m(r6, qt, 6, vzero, &_m6); \
    r7 = quant_row_avx512_m(r7, qt, 7, vzero, &_m7); \
    _m0 = _mm512_maskz_mov_epi16(0xFEFEFEFEu, _m0); \
    __m512i _mo = _mm512_or_si512( \
        _mm512_or_si512(_mm512_or_si512(_m0, _m1), _mm512_or_si512(_m2, _m3)), \
        _mm512_or_si512(_mm512_or_si512(_m4, _m5), _mm512_or_si512(_m6, _m7))); \
    uint32_t _vok = (uint32_t)_mm512_cmplt_epu16_mask(_mo, _mm512_set1_epi16(64)); \
    __m512i _t0, _t1, _t2, _t3, _b0, _b1, _b2, _b3; \
    AVX512_REPACK_4LANES(r0, r1, r2, r3, _t0, _t1, _t2, _t3); \
    AVX512_REPACK_4LANES(r4, r5, r6, r7, _b0, _b1, _b2, _b3); \
    AVX512_ZZ_STORE_1BLK(_t0, _b0, idx_lo, idx_hi, d0, n0, ((_vok & 0x000000FFu) == 0x000000FFu)); \
    AVX512_ZZ_STORE_1BLK(_t1, _b1, idx_lo, idx_hi, d1, n1, ((_vok & 0x0000FF00u) == 0x0000FF00u)); \
    AVX512_ZZ_STORE_1BLK(_t2, _b2, idx_lo, idx_hi, d2, n2, ((_vok & 0x00FF0000u) == 0x00FF0000u)); \
    AVX512_ZZ_STORE_1BLK(_t3, _b3, idx_lo, idx_hi, d3, n3, ((_vok & 0xFF000000u) == 0xFF000000u)); \
} while (0)

/* ---------------- Micro-kernel B: 4-Block Parallel AVX-512 FDCT + Quant + vpermt2w ZZ ---------------- */

/* Contiguous output: quad q -> zz_out[4*q + 0..3] */
static FJPEG_NOINLINE void avx512_fdct_quant_zz_4blk_batch(
    const int16_t (*FJPEG_RESTRICT in_quads)[256],
    int n_quads,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero  = _mm512_setzero_si512();
    const __m512i idx_lo = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi = _mm512_load_si512(zz_idx_hi_512);

    for (int i = 0; i < n_quads; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_quads[i];
        __m512i r0 = _mm512_load_si512(src +   0);
        __m512i r1 = _mm512_load_si512(src +  32);
        __m512i r2 = _mm512_load_si512(src +  64);
        __m512i r3 = _mm512_load_si512(src +  96);
        __m512i r4 = _mm512_load_si512(src + 128);
        __m512i r5 = _mm512_load_si512(src + 160);
        __m512i r6 = _mm512_load_si512(src + 192);
        __m512i r7 = _mm512_load_si512(src + 224);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                  zz_out[4 * i + 0], zz_out[4 * i + 1], zz_out[4 * i + 2], zz_out[4 * i + 3],
                                  nz_out[4 * i + 0], nz_out[4 * i + 1], nz_out[4 * i + 2], nz_out[4 * i + 3]);
    }
}

/* 4:2:0 Y-specialized output mapping:
 * quad 2*p+0 = [MCU(2p) Y0, Y1, MCU(2p+1) Y0, Y1] -> zz[8p+0, 8p+1, 8p+4, 8p+5]
 * quad 2*p+1 = [MCU(2p) Y2, Y3, MCU(2p+1) Y2, Y3] -> zz[8p+2, 8p+3, 8p+6, 8p+7]
 */
static FJPEG_NOINLINE void avx512_fdct_quant_zz_420y_batch(
    const int16_t (*FJPEG_RESTRICT in_quads)[256],
    int n_quads,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero  = _mm512_setzero_si512();
    const __m512i idx_lo = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi = _mm512_load_si512(zz_idx_hi_512);

    for (int i = 0; i < n_quads; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_quads[i];
        __m512i r0 = _mm512_load_si512(src +   0);
        __m512i r1 = _mm512_load_si512(src +  32);
        __m512i r2 = _mm512_load_si512(src +  64);
        __m512i r3 = _mm512_load_si512(src +  96);
        __m512i r4 = _mm512_load_si512(src + 128);
        __m512i r5 = _mm512_load_si512(src + 160);
        __m512i r6 = _mm512_load_si512(src + 192);
        __m512i r7 = _mm512_load_si512(src + 224);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        const int base = (i & ~1) * 4 + (i & 1) * 2;
        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                  zz_out[base + 0], zz_out[base + 1], zz_out[base + 4], zz_out[base + 5],
                                  nz_out[base + 0], nz_out[base + 1], nz_out[base + 4], nz_out[base + 5]);
    }
}

/* Chroma-specialized 4-block parallel FDCT+Quant+ZZ with ultra-clean zero-bottom skip */
static FJPEG_NOINLINE void avx512_fdct_quant_zz_chroma_4blk_batch(
    const int16_t (*FJPEG_RESTRICT in_quads)[256],
    int n_quads,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero    = _mm512_setzero_si512();
    const __m512i idx_lo   = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi   = _mm512_load_si512(zz_idx_hi_512);
    const __m512i vmin_bot = _mm512_set1_epi16((int16_t)qt->min_bot_corr);

    for (int i = 0; i < n_quads; i++) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const int16_t *src = in_quads[i];
        __m512i r0 = _mm512_load_si512(src +   0);
        __m512i r1 = _mm512_load_si512(src +  32);
        __m512i r2 = _mm512_load_si512(src +  64);
        __m512i r3 = _mm512_load_si512(src +  96);
        __m512i r4 = _mm512_load_si512(src + 128);
        __m512i r5 = _mm512_load_si512(src + 160);
        __m512i r6 = _mm512_load_si512(src + 192);
        __m512i r7 = _mm512_load_si512(src + 224);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        __m512i bot_max = _mm512_max_epi16(
            _mm512_max_epi16(_mm512_abs_epi16(r4), _mm512_abs_epi16(r5)),
            _mm512_max_epi16(_mm512_abs_epi16(r6), _mm512_abs_epi16(r7)));
        if (FJPEG_LIKELY(_mm512_cmpgt_epi16_mask(vmin_bot, bot_max) == 0xFFFFFFFFu)) {
            __m512i m0, m1, m2, m3;
            r0 = quant_row_avx512_m(r0, qtp, 0, vzero, &m0);
            r1 = quant_row_avx512_m(r1, qtp, 1, vzero, &m1);
            r2 = quant_row_avx512_m(r2, qtp, 2, vzero, &m2);
            r3 = quant_row_avx512_m(r3, qtp, 3, vzero, &m3);
            m0 = _mm512_maskz_mov_epi16(0xFEFEFEFEu, m0);
            __m512i mo = _mm512_or_si512(_mm512_or_si512(m0, m1), _mm512_or_si512(m2, m3));
            uint32_t vok = (uint32_t)_mm512_cmplt_epu16_mask(mo, _mm512_set1_epi16(64));
            __m512i t0, t1, t2, t3;
            AVX512_REPACK_4LANES(r0, r1, r2, r3, t0, t1, t2, t3);
            AVX512_ZZ_STORE_1BLK(t0, vzero, idx_lo, idx_hi, zz_out[4 * i + 0], nz_out[4 * i + 0], ((vok & 0x000000FFu) == 0x000000FFu));
            AVX512_ZZ_STORE_1BLK(t1, vzero, idx_lo, idx_hi, zz_out[4 * i + 1], nz_out[4 * i + 1], ((vok & 0x0000FF00u) == 0x0000FF00u));
            AVX512_ZZ_STORE_1BLK(t2, vzero, idx_lo, idx_hi, zz_out[4 * i + 2], nz_out[4 * i + 2], ((vok & 0x00FF0000u) == 0x00FF0000u));
            AVX512_ZZ_STORE_1BLK(t3, vzero, idx_lo, idx_hi, zz_out[4 * i + 3], nz_out[4 * i + 3], ((vok & 0xFF000000u) == 0xFF000000u));
        } else {
            AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                      zz_out[4 * i + 0], zz_out[4 * i + 1], zz_out[4 * i + 2], zz_out[4 * i + 3],
                                      nz_out[4 * i + 0], nz_out[4 * i + 1], nz_out[4 * i + 2], nz_out[4 * i + 3]);
        }
    }
}

/* Grayscale fused load + level-shift + 4-block parallel AVX-512 FDCT + Quant + vpermt2w ZZ */
static FJPEG_NOINLINE void avx512_gray_fdct_quant_zz_batch(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    const fjpeg_quant_t *FJPEG_RESTRICT qt,
    int16_t (*FJPEG_RESTRICT zz_out)[64],
    uint64_t *FJPEG_RESTRICT nz_out)
{
    const __m512i vzero  = _mm512_setzero_si512();
    const __m512i v128   = _mm512_set1_epi16(128);
    const __m512i idx_lo = _mm512_load_si512(zz_idx_lo_512);
    const __m512i idx_hi = _mm512_load_si512(zz_idx_hi_512);

    int i = 0;
    for (; i + 3 < count; i += 4) {
        const fjpeg_quant_t *qtp = qt;
        __asm__ volatile("" : "+r"(qtp));
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        __m512i r0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[0] + xoff))), v128);
        __m512i r1 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[1] + xoff))), v128);
        __m512i r2 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[2] + xoff))), v128);
        __m512i r3 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[3] + xoff))), v128);
        __m512i r4 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[4] + xoff))), v128);
        __m512i r5 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[5] + xoff))), v128);
        __m512i r6 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[6] + xoff))), v128);
        __m512i r7 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(row_ptrs[7] + xoff))), v128);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qtp, vzero, idx_lo, idx_hi,
                                  zz_out[i + 0], zz_out[i + 1], zz_out[i + 2], zz_out[i + 3],
                                  nz_out[i + 0], nz_out[i + 1], nz_out[i + 2], nz_out[i + 3]);
    }
    if (i < count) {
        int rem = count - i; /* 1..3 */
        __mmask32 load_mask = (rem == 1) ? 0x000000FFu : ((rem == 2) ? 0x0000FFFFu : 0x00FFFFFFu);
        const size_t xoff = (size_t)(mx_start + i) * 8u;
        __m512i r0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[0] + xoff)), v128);
        __m512i r1 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[1] + xoff)), v128);
        __m512i r2 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[2] + xoff)), v128);
        __m512i r3 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[3] + xoff)), v128);
        __m512i r4 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[4] + xoff)), v128);
        __m512i r5 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[5] + xoff)), v128);
        __m512i r6 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[6] + xoff)), v128);
        __m512i r7 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_maskz_loadu_epi8(load_mask, row_ptrs[7] + xoff)), v128);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 11, 1);

        AVX512_TRANSPOSE_4X_8X8_S16(r0, r1, r2, r3, r4, r5, r6, r7);
        AVX512_FDCT_1D_4X_BODY(r0, r1, r2, r3, r4, r5, r6, r7, 15, 0);

        FJPEG_ALIGN(64) int16_t tmp_zz[4][64];
        uint64_t tmp_nz[4];
        AVX512_QUANT_ZZ_4BLK_BODY(r0, r1, r2, r3, r4, r5, r6, r7, qt, vzero, idx_lo, idx_hi,
                                  tmp_zz[0], tmp_zz[1], tmp_zz[2], tmp_zz[3],
                                  tmp_nz[0], tmp_nz[1], tmp_nz[2], tmp_nz[3]);
        for (int k = 0; k < rem; k++) {
            memcpy(zz_out[i + k], tmp_zz[k], 128);
            nz_out[i + k] = tmp_nz[k];
        }
    }
}

/* ---------------- Micro-kernel A: 32-Pixel 1-Mul vpmulhw RGB24 -> (Y-128, -Cb, -Cr) ---------------- */

#define REP4_16(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15) \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15, \
    b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15

static FJPEG_ALIGN(64) const int8_t shuf512_rL[64] = { REP4_16( 0,-1, 3,-1, 6,-1, 9,-1,12,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_rR[64] = { REP4_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 7,-1,10,-1,13,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_gL[64] = { REP4_16( 1,-1, 4,-1, 7,-1,10,-1,13,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_gR[64] = { REP4_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 8,-1,11,-1,14,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_bL[64] = { REP4_16( 2,-1, 5,-1, 8,-1,11,-1,14,-1,-1,-1,-1,-1,-1,-1) };
static FJPEG_ALIGN(64) const int8_t shuf512_bR[64] = { REP4_16(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 9,-1,12,-1,15,-1) };

#define SHUF16_256_512(b0,b1,b2,b3,b4,b5,b6,b7,b8,b9,b10,b11,b12,b13,b14,b15) \
    _mm256_broadcastsi128_si256(_mm_setr_epi8( \
        (char)(b0),(char)(b1),(char)(b2),(char)(b3),(char)(b4),(char)(b5),(char)(b6),(char)(b7), \
        (char)(b8),(char)(b9),(char)(b10),(char)(b11),(char)(b12),(char)(b13),(char)(b14),(char)(b15)))

/* Exact 32-pixel (96-byte) RGB24 -> Y-128, -Cb, -Cr (int16_t[32]: 4x8 pixel lanes) */
FJPEG_INLINE void avx512_rgb32_to_yncc(
    const uint8_t *s,
    __m512i *out_y,
    __m512i *out_ncb,
    __m512i *out_ncr)
{
    __m512i b0 = _mm512_loadu_si512(s +  0); /* q0..q7  (bytes  0..63) */
    __m512i b1 = _mm512_loadu_si512(s + 32); /* q4..q11 (bytes 32..95) */
    const __m512i idx_pL = _mm512_setr_epi64(0, 1, 3, 4, 6, 7, 13, 14);
    const __m512i idx_pR = _mm512_setr_epi64(1, 2, 4, 5, 7, 12, 14, 15);
    __m512i pL = _mm512_permutex2var_epi64(b0, idx_pL, b1);
    __m512i pR = _mm512_permutex2var_epi64(b0, idx_pR, b1);

    __m512i R = _mm512_or_si512(
        _mm512_shuffle_epi8(pL, _mm512_load_si512(shuf512_rL)),
        _mm512_shuffle_epi8(pR, _mm512_load_si512(shuf512_rR)));
    __m512i G = _mm512_or_si512(
        _mm512_shuffle_epi8(pL, _mm512_load_si512(shuf512_gL)),
        _mm512_shuffle_epi8(pR, _mm512_load_si512(shuf512_gR)));
    __m512i B = _mm512_or_si512(
        _mm512_shuffle_epi8(pL, _mm512_load_si512(shuf512_bL)),
        _mm512_shuffle_epi8(pR, _mm512_load_si512(shuf512_bR)));

    __m512i RG = _mm512_sub_epi16(R, G);
    __m512i BG = _mm512_sub_epi16(B, G);

    __m512i rg_bg_lo = _mm512_unpacklo_epi16(RG, BG);
    __m512i rg_bg_hi = _mm512_unpackhi_epi16(RG, BG);
    const __m512i v32768 = _mm512_set1_epi32(32768);
    const __m512i cy = _mm512_set1_epi32(PACK_S16_PAIR_512(19595, 7471));
    __m512i y_lo = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(rg_bg_lo, cy), v32768), 16);
    __m512i y_hi = _mm512_srai_epi32(_mm512_add_epi32(_mm512_madd_epi16(rg_bg_hi, cy), v32768), 16);
    *out_y = _mm512_add_epi16(_mm512_packs_epi32(y_lo, y_hi), _mm512_sub_epi16(G, _mm512_set1_epi16(128)));

    const __m512i v1 = _mm512_set1_epi16(1);
    *out_ncb = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_mulhi_epi16(RG, _mm512_set1_epi16(22118)), BG), v1), 1);
    *out_ncr = _mm512_srai_epi16(_mm512_add_epi16(_mm512_sub_epi16(_mm512_mulhi_epi16(BG, _mm512_set1_epi16(10658)), RG), v1), 1);
}

/* Safe 16-pixel (48-byte) helper for odd trailing MCUs (reads strictly 48 bytes!) */
FJPEG_INLINE void avx512_rgb16_to_yncc_256(
    const uint8_t *s,
    __m256i *out_y,
    __m256i *out_ncb,
    __m256i *out_ncr)
{
    __m256i b0 = _mm256_loadu_si256((const __m256i *)(s +  0));
    __m256i b1 = _mm256_loadu_si256((const __m256i *)(s + 16));
    __m256i m  = _mm256_alignr_epi8(b1, b0, 8);
    __m256i pL = _mm256_blend_epi32(b0, m, 0xF0);
    __m256i pR = _mm256_blend_epi32(m, b1, 0xF0);

    __m256i R = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, SHUF16_256_512( 0,-1, 3,-1, 6,-1, 9,-1,12,-1,-1,-1,-1,-1,-1,-1)),
        _mm256_shuffle_epi8(pR, SHUF16_256_512(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 7,-1,10,-1,13,-1)));
    __m256i G = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, SHUF16_256_512( 1,-1, 4,-1, 7,-1,10,-1,13,-1,-1,-1,-1,-1,-1,-1)),
        _mm256_shuffle_epi8(pR, SHUF16_256_512(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 8,-1,11,-1,14,-1)));
    __m256i B = _mm256_or_si256(
        _mm256_shuffle_epi8(pL, SHUF16_256_512( 2,-1, 5,-1, 8,-1,11,-1,14,-1,-1,-1,-1,-1,-1,-1)),
        _mm256_shuffle_epi8(pR, SHUF16_256_512(-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, 9,-1,12,-1,15,-1)));

    __m256i RG = _mm256_sub_epi16(R, G);
    __m256i BG = _mm256_sub_epi16(B, G);
    __m256i rg_bg_lo = _mm256_unpacklo_epi16(RG, BG);
    __m256i rg_bg_hi = _mm256_unpackhi_epi16(RG, BG);
    const __m256i v32768 = _mm256_set1_epi32(32768);
    const __m256i cy = _mm256_set1_epi32(PACK_S16_PAIR_512(19595, 7471));
    __m256i y_lo = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg_bg_lo, cy), v32768), 16);
    __m256i y_hi = _mm256_srai_epi32(_mm256_add_epi32(_mm256_madd_epi16(rg_bg_hi, cy), v32768), 16);
    *out_y = _mm256_add_epi16(_mm256_packs_epi32(y_lo, y_hi), _mm256_sub_epi16(G, _mm256_set1_epi16(128)));

    const __m256i v1 = _mm256_set1_epi16(1);
    *out_ncb = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_mulhi_epi16(RG, _mm256_set1_epi16(22118)), BG), v1), 1);
    *out_ncr = _mm256_srai_epi16(_mm256_add_epi16(_mm256_sub_epi16(_mm256_mulhi_epi16(BG, _mm256_set1_epi16(10658)), RG), v1), 1);
}

static FJPEG_NOINLINE void avx512_color_batch_420(
    const uint8_t *row_ptrs[16], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    const __m512i vones16    = _mm512_set1_epi16(1);
    const __m512i vbias12_16 = _mm512_set1_epi32(PACK_S16_PAIR_512(1, 2));
    const __m512i idx_cc     = _mm512_setr_epi64(0, 2, 1, 3, 4, 6, 5, 7);

    int m = 0;
    for (; m + 1 < count; m += 2) {
        const size_t xoff = (size_t)(mx_start + m) * 48u;
        int16_t *yq0 = y_quads[m + 0]; /* [m0_Y0 | m0_Y1 | m1_Y0 | m1_Y1] */
        int16_t *yq1 = y_quads[m + 1]; /* [m0_Y2 | m0_Y3 | m1_Y2 | m1_Y3] */
        int16_t *cq  = c_quads[m >> 1];/* [m0_Cb | m0_Cr | m1_Cb | m1_Cr] */

        for (int r = 0; r < 4; r++) {
            __builtin_prefetch(row_ptrs[2 * r] + xoff + 384, 0, 1);
            __builtin_prefetch(row_ptrs[2 * r + 1] + xoff + 384, 0, 1);
            __m512i y0, ncb0, ncr0;
            avx512_rgb32_to_yncc(row_ptrs[2 * r] + xoff, &y0, &ncb0, &ncr0);
            _mm512_store_si512(yq0 + (2 * r) * 32, y0);
            __m512i nc0_h = _mm512_packs_epi32(_mm512_madd_epi16(ncb0, vones16),
                                               _mm512_madd_epi16(ncr0, vones16));

            __m512i y1, ncb1, ncr1;
            avx512_rgb32_to_yncc(row_ptrs[2 * r + 1] + xoff, &y1, &ncb1, &ncr1);
            _mm512_store_si512(yq0 + (2 * r + 1) * 32, y1);
            __m512i nc1_h = _mm512_packs_epi32(_mm512_madd_epi16(ncb1, vones16),
                                               _mm512_madd_epi16(ncr1, vones16));

            __m512i cc = _mm512_srai_epi16(_mm512_sub_epi16(vbias12_16, _mm512_add_epi16(nc0_h, nc1_h)), 2);
            _mm512_store_si512(cq + r * 32, _mm512_permutexvar_epi64(idx_cc, cc));
        }
        for (int r = 0; r < 4; r++) {
            __builtin_prefetch(row_ptrs[8 + 2 * r] + xoff + 384, 0, 1);
            __builtin_prefetch(row_ptrs[8 + 2 * r + 1] + xoff + 384, 0, 1);
            __m512i y0, ncb0, ncr0;
            avx512_rgb32_to_yncc(row_ptrs[8 + 2 * r] + xoff, &y0, &ncb0, &ncr0);
            _mm512_store_si512(yq1 + (2 * r) * 32, y0);
            __m512i nc0_h = _mm512_packs_epi32(_mm512_madd_epi16(ncb0, vones16),
                                               _mm512_madd_epi16(ncr0, vones16));

            __m512i y1, ncb1, ncr1;
            avx512_rgb32_to_yncc(row_ptrs[8 + 2 * r + 1] + xoff, &y1, &ncb1, &ncr1);
            _mm512_store_si512(yq1 + (2 * r + 1) * 32, y1);
            __m512i nc1_h = _mm512_packs_epi32(_mm512_madd_epi16(ncb1, vones16),
                                               _mm512_madd_epi16(ncr1, vones16));

            __m512i cc = _mm512_srai_epi16(_mm512_sub_epi16(vbias12_16, _mm512_add_epi16(nc0_h, nc1_h)), 2);
            _mm512_store_si512(cq + (4 + r) * 32, _mm512_permutexvar_epi64(idx_cc, cc));
        }
    }
    if (m < count) {
        const size_t xoff = (size_t)(mx_start + m) * 48u;
        int16_t *yq0 = y_quads[m + 0];
        int16_t *yq1 = y_quads[m + 1];
        int16_t *cq  = c_quads[m >> 1];
        const __m256i vones256 = _mm256_set1_epi16(1);
        const __m256i vbias256 = _mm256_set1_epi32(PACK_S16_PAIR_512(1, 2));
        const __m256i vz256    = _mm256_setzero_si256();
        for (int r = 0; r < 4; r++) {
            __m256i y0, ncb0, ncr0, y1, ncb1, ncr1;
            avx512_rgb16_to_yncc_256(row_ptrs[2 * r]     + xoff, &y0, &ncb0, &ncr0);
            avx512_rgb16_to_yncc_256(row_ptrs[2 * r + 1] + xoff, &y1, &ncb1, &ncr1);
            _mm256_store_si256((__m256i *)(yq0 + (2 * r)     * 32 +  0), y0);
            _mm256_store_si256((__m256i *)(yq0 + (2 * r)     * 32 + 16), vz256);
            _mm256_store_si256((__m256i *)(yq0 + (2 * r + 1) * 32 +  0), y1);
            _mm256_store_si256((__m256i *)(yq0 + (2 * r + 1) * 32 + 16), vz256);
            __m256i nc0 = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones256), _mm256_madd_epi16(ncr0, vones256));
            __m256i nc1 = _mm256_packs_epi32(_mm256_madd_epi16(ncb1, vones256), _mm256_madd_epi16(ncr1, vones256));
            __m256i cc  = _mm256_srai_epi16(_mm256_sub_epi16(vbias256, _mm256_add_epi16(nc0, nc1)), 2);
            _mm256_store_si256((__m256i *)(cq + r * 32 +  0), _mm256_permute4x64_epi64(cc, 0xD8));
            _mm256_store_si256((__m256i *)(cq + r * 32 + 16), vz256);
        }
        for (int r = 0; r < 4; r++) {
            __m256i y0, ncb0, ncr0, y1, ncb1, ncr1;
            avx512_rgb16_to_yncc_256(row_ptrs[8 + 2 * r]     + xoff, &y0, &ncb0, &ncr0);
            avx512_rgb16_to_yncc_256(row_ptrs[8 + 2 * r + 1] + xoff, &y1, &ncb1, &ncr1);
            _mm256_store_si256((__m256i *)(yq1 + (2 * r)     * 32 +  0), y0);
            _mm256_store_si256((__m256i *)(yq1 + (2 * r)     * 32 + 16), vz256);
            _mm256_store_si256((__m256i *)(yq1 + (2 * r + 1) * 32 +  0), y1);
            _mm256_store_si256((__m256i *)(yq1 + (2 * r + 1) * 32 + 16), vz256);
            __m256i nc0 = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones256), _mm256_madd_epi16(ncr0, vones256));
            __m256i nc1 = _mm256_packs_epi32(_mm256_madd_epi16(ncb1, vones256), _mm256_madd_epi16(ncr1, vones256));
            __m256i cc  = _mm256_srai_epi16(_mm256_sub_epi16(vbias256, _mm256_add_epi16(nc0, nc1)), 2);
            _mm256_store_si256((__m256i *)(cq + (4 + r) * 32 +  0), _mm256_permute4x64_epi64(cc, 0xD8));
            _mm256_store_si256((__m256i *)(cq + (4 + r) * 32 + 16), vz256);
        }
    }
}

static FJPEG_NOINLINE void avx512_color_batch_422(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    const __m512i vones16    = _mm512_set1_epi16(1);
    const __m512i vbias01_16 = _mm512_set1_epi32(PACK_S16_PAIR_512(0, 1));
    const __m512i idx_cc     = _mm512_setr_epi64(0, 2, 1, 3, 4, 6, 5, 7);

    int m = 0;
    for (; m + 1 < count; m += 2) {
        const size_t xoff = (size_t)(mx_start + m) * 48u;
        int16_t *yq = y_quads[m >> 1];
        int16_t *cq = c_quads[m >> 1];
        for (int r = 0; r < 8; r++) {
            __builtin_prefetch(row_ptrs[r] + xoff + 384, 0, 1);
            __m512i y0, ncb0, ncr0;
            avx512_rgb32_to_yncc(row_ptrs[r] + xoff, &y0, &ncb0, &ncr0);
            _mm512_store_si512(yq + r * 32, y0);
            __m512i nc_h = _mm512_packs_epi32(_mm512_madd_epi16(ncb0, vones16),
                                              _mm512_madd_epi16(ncr0, vones16));
            __m512i cc = _mm512_srai_epi16(_mm512_sub_epi16(vbias01_16, nc_h), 1);
            _mm512_store_si512(cq + r * 32, _mm512_permutexvar_epi64(idx_cc, cc));
        }
    }
    if (m < count) {
        const size_t xoff = (size_t)(mx_start + m) * 48u;
        int16_t *yq = y_quads[m >> 1];
        int16_t *cq = c_quads[m >> 1];
        const __m256i vones256 = _mm256_set1_epi16(1);
        const __m256i vbias256 = _mm256_set1_epi32(PACK_S16_PAIR_512(0, 1));
        const __m256i vz256    = _mm256_setzero_si256();
        for (int r = 0; r < 8; r++) {
            __m256i y0, ncb0, ncr0;
            avx512_rgb16_to_yncc_256(row_ptrs[r] + xoff, &y0, &ncb0, &ncr0);
            _mm256_store_si256((__m256i *)(yq + r * 32 +  0), y0);
            _mm256_store_si256((__m256i *)(yq + r * 32 + 16), vz256);
            __m256i nc_h = _mm256_packs_epi32(_mm256_madd_epi16(ncb0, vones256), _mm256_madd_epi16(ncr0, vones256));
            __m256i cc   = _mm256_srai_epi16(_mm256_sub_epi16(vbias256, nc_h), 1);
            _mm256_store_si256((__m256i *)(cq + r * 32 +  0), _mm256_permute4x64_epi64(cc, 0xD8));
            _mm256_store_si256((__m256i *)(cq + r * 32 + 16), vz256);
        }
    }
}

static FJPEG_NOINLINE void avx512_color_batch_444(
    const uint8_t *row_ptrs[8], int mx_start, int count,
    int16_t (*FJPEG_RESTRICT y_quads)[256],
    int16_t (*FJPEG_RESTRICT c_quads)[256])
{
    const __m512i vz = _mm512_setzero_si512();
    int m = 0;
    for (; m + 3 < count; m += 4) {
        const size_t xoff = (size_t)(mx_start + m) * 24u;
        int16_t *yq  = y_quads[m >> 2];
        int16_t *cq0 = c_quads[(m >> 1) + 0]; /* [m0_Cb | m0_Cr | m1_Cb | m1_Cr] */
        int16_t *cq1 = c_quads[(m >> 1) + 1]; /* [m2_Cb | m2_Cr | m3_Cb | m3_Cr] */
        for (int r = 0; r < 8; r++) {
            __builtin_prefetch(row_ptrs[r] + xoff + 384, 0, 1);
            __m512i y03, ncb03, ncr03;
            avx512_rgb32_to_yncc(row_ptrs[r] + xoff, &y03, &ncb03, &ncr03);
            __m512i cb03 = _mm512_sub_epi16(vz, ncb03);
            __m512i cr03 = _mm512_sub_epi16(vz, ncr03);
            _mm512_store_si512(yq + r * 32, y03);
            /* Interleave 128-bit lanes: [cb0, cr0, cb1, cr1] and [cb2, cr2, cb3, cr3] */
            __m512i c01 = _mm512_shuffle_i64x2(_mm512_shuffle_i64x2(cb03, cr03, 0x44),
                                               _mm512_shuffle_i64x2(cb03, cr03, 0x44), 0xD8);
            __m512i c23 = _mm512_shuffle_i64x2(_mm512_shuffle_i64x2(cb03, cr03, 0xEE),
                                               _mm512_shuffle_i64x2(cb03, cr03, 0xEE), 0xD8);
            _mm512_store_si512(cq0 + r * 32, c01);
            _mm512_store_si512(cq1 + r * 32, c23);
        }
    }
    if (m < count) {
        int rem = count - m; /* 1..3 */
        int16_t *yq  = y_quads[m >> 2];
        int16_t *cq0 = c_quads[(m >> 1) + 0];
        int16_t *cq1 = (rem > 2) ? c_quads[(m >> 1) + 1] : NULL;
        memset(yq, 0, 512);
        memset(cq0, 0, 512);
        if (cq1) memset(cq1, 0, 512);
        for (int k = 0; k < rem; k++) {
            const size_t xoff = (size_t)(mx_start + m + k) * 24u;
            int16_t *cqp = (k < 2) ? cq0 : cq1;
            int cl = (k & 1) * 16;
            for (int r = 0; r < 8; r++) {
                const uint8_t *s = row_ptrs[r] + xoff;
                for (int c = 0; c < 8; c++) {
                    int32_t R = s[3*c], G = s[3*c+1], B = s[3*c+2];
                    yq[r * 32 + k * 8 + c] = (int16_t)((( 19595*R + 38470*G +  7471*B + 32768) >> 16) - 128);
                    cqp[r * 32 + cl + c]     = (int16_t)(((-11059*R - 21709*G + 32768*B + 32767) >> 16));
                    cqp[r * 32 + cl + 8 + c] = (int16_t)((( 32768*R - 27439*G -  5329*B + 32767) >> 16));
                }
            }
        }
    }
}

/* ---------------- Micro-kernel C: Compact Huffman Batch Encoders ---------------- */

static FJPEG_NOINLINE void huff_batch_ycc_avx512(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    const fjpeg_ctx_t *FJPEG_RESTRICT ctx,
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    int *FJPEG_RESTRICT p_dc_y, int *FJPEG_RESTRICT p_dc_cb, int *FJPEG_RESTRICT p_dc_cr)
{
#if defined(__x86_64__) && !defined(_WIN32) && !defined(FJPEG_NO_X64_ASM)
    fjpeg_huff_batch_ycc_bmi2(zz_y, nz_y, zz_c, nz_c, count, y_per_mcu,
                              &ctx->h_dc_luma, &ctx->h_ac_luma,
                              &ctx->h_dc_chroma, &ctx->h_ac_chroma,
                              bw, p_dc_y, p_dc_cb, p_dc_cr);
#else
    uint64_t bitbuf = bw->bitbuf;
    uint32_t bits = bw->bits;
    uint8_t *raw_ptr = bw->raw_ptr;
    const fjpeg_huff_t *hdc_y = &ctx->h_dc_luma;
    const fjpeg_huff_t *hac_y = &ctx->h_ac_luma;
    const fjpeg_huff_t *hdc_c = &ctx->h_dc_chroma;
    const fjpeg_huff_t *hac_c = &ctx->h_ac_chroma;
    int dc_y = *p_dc_y, dc_cb = *p_dc_cb, dc_cr = *p_dc_cr;

    __asm__ volatile("" : "+r"(y_per_mcu));
    for (int m = 0; m < count; m++) {
        const int y_base = m * y_per_mcu;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
        for (int b = 0; b < y_per_mcu; b++) {
            fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                           zz_y[y_base + b], nz_y[y_base + b],
                                           &dc_y, hdc_y, hac_y);
        }
        const int c_base = m * 2;
        int n_c = 2;
        __asm__ volatile("" : "+r"(n_c));
        int dc_c = dc_cb, dc_next = dc_cr;
        for (int b = 0; b < n_c; b++) {
            fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                           zz_c[c_base + b], nz_c[c_base + b],
                                           &dc_c, hdc_c, hac_c);
            int tmp = dc_c; dc_c = dc_next; dc_next = tmp;
        }
        dc_cb = dc_c; dc_cr = dc_next;
    }

    bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
    *p_dc_y = dc_y; *p_dc_cb = dc_cb; *p_dc_cr = dc_cr;
#endif
}

static FJPEG_NOINLINE void huff_batch_gray_avx512(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    int count,
    const fjpeg_huff_t *FJPEG_RESTRICT hdc_y, const fjpeg_huff_t *FJPEG_RESTRICT hac_y,
    fjpeg_bitwriter_t *FJPEG_RESTRICT bw,
    int *FJPEG_RESTRICT p_dc_y)
{
#if defined(__x86_64__) && !defined(_WIN32) && !defined(FJPEG_NO_X64_ASM)
    fjpeg_huff_batch_gray_bmi2(zz_y, nz_y, count, hdc_y, hac_y, bw, p_dc_y);
#else
    uint64_t bitbuf = bw->bitbuf;
    uint32_t bits = bw->bits;
    uint8_t *raw_ptr = bw->raw_ptr;
    int dc_y = *p_dc_y;

    for (int m = 0; m < count; m++) {
        fjpeg_huff_encode_block_inline(&bitbuf, &bits, &raw_ptr,
                                       zz_y[m], nz_y[m], &dc_y, hdc_y, hac_y);
    }

    bw->bitbuf = bitbuf; bw->bits = bits; bw->raw_ptr = raw_ptr;
    *p_dc_y = dc_y;
#endif
}

static FJPEG_NOINLINE fjpeg_tok_t *record_batch_ycc_avx512(
    const int16_t (*FJPEG_RESTRICT zz_y)[64], const uint64_t *FJPEG_RESTRICT nz_y,
    const int16_t (*FJPEG_RESTRICT zz_c)[64], const uint64_t *FJPEG_RESTRICT nz_c,
    int count, int y_per_mcu,
    fjpeg_tok_t *FJPEG_RESTRICT tok_ptr,
    uint64_t freq_dc_y[257], uint64_t freq_ac_y[257],
    uint64_t freq_dc_c[257], uint64_t freq_ac_c[257],
    int *FJPEG_RESTRICT p_dc_y, int *FJPEG_RESTRICT p_dc_cb, int *FJPEG_RESTRICT p_dc_cr)
{
    int dc_y = *p_dc_y, dc_cb = *p_dc_cb, dc_cr = *p_dc_cr;
    for (int m = 0; m < count; m++) {
        const int y_base = m * y_per_mcu;
        for (int b = 0; b < y_per_mcu; b++) {
            tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_y[y_base + b], nz_y[y_base + b],
                                                       &dc_y, 0, freq_dc_y, freq_ac_y);
        }
        const int c_base = m * 2;
        tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_c[c_base + 0], nz_c[c_base + 0],
                                                   &dc_cb, 1, freq_dc_c, freq_ac_c);
        tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_c[c_base + 1], nz_c[c_base + 1],
                                                   &dc_cr, 1, freq_dc_c, freq_ac_c);
    }
    *p_dc_y = dc_y; *p_dc_cb = dc_cb; *p_dc_cr = dc_cr;
    return tok_ptr;
}

/* ---------------- Edge MCU Handler ---------------- */

static void rgb_to_ycc_px_avx512(uint8_t r, uint8_t g, uint8_t b, int16_t *y, int16_t *cb, int16_t *cr) {
    int32_t ri = r, gi = g, bi = b;
    *y  = (int16_t)((( 19595 * ri + 38470 * gi +  7471 * bi + 32768) >> 16) - 128);
    *cb = (int16_t)(((-11059 * ri - 21709 * gi + 32768 * bi + 32767) >> 16));
    *cr = (int16_t)((( 32768 * ri - 27439 * gi -  5329 * bi + 32767) >> 16));
}

static void encode_edge_mcu_avx512(
    fjpeg_scan_state_t *st, int mx, int my,
    int *last_dc_y, int *last_dc_cb, int *last_dc_cr,
    fjpeg_tok_t **tok_ptr)
{
    const int w = st->width, h = st->height, stride = st->stride;
    const fjpeg_subsamp_t ss = st->subsamp;
    const fjpeg_quant_t *ql = &st->ctx->q_luma;
    const fjpeg_quant_t *qc = &st->ctx->q_chroma;
    const int mcu_w = (ss == FJPEG_SUBSAMP_420 || ss == FJPEG_SUBSAMP_422) ? 16 : 8;
    const int mcu_h = (ss == FJPEG_SUBSAMP_420) ? 16 : 8;
    const int base_x = mx * mcu_w;
    const int base_y = my * mcu_h;
    const int y_wblocks = (w + 7) >> 3;
    const int y_hblocks = (h + 7) >> 3;

    FJPEG_ALIGN(64) int16_t y_quad[1][256];
    FJPEG_ALIGN(64) int16_t c_quad[1][256];
    FJPEG_ALIGN(64) int16_t zz_y[4][64], zz_c[4][64];
    uint64_t nz_y[4], nz_c[4];
    memset(y_quad, 0, sizeof(y_quad));
    memset(c_quad, 0, sizeof(c_quad));

    #define EMIT_EDGE(zzp, nzm, pdc, is_c) do { \
        if (!st->optimize_coding) { \
            fjpeg_huff_encode_block(st->bw, (zzp), (nzm), (pdc), \
                (is_c) ? &st->ctx->h_dc_chroma : &st->ctx->h_dc_luma, \
                (is_c) ? &st->ctx->h_ac_chroma : &st->ctx->h_ac_luma); \
        } else { \
            *tok_ptr = fjpeg_record_block_tokens_inline(*tok_ptr, (zzp), (nzm), (pdc), (is_c), \
                (is_c) ? st->freq_dc_c : st->freq_dc_y, \
                (is_c) ? st->freq_ac_c : st->freq_ac_y); \
        } \
    } while (0)

    if (ss == FJPEG_SUBSAMP_GRAY) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = base_x + c; if (sx >= w) sx = w - 1;
                y_quad[0][r * 32 + c] = (int16_t)((int)row[sx] - 128);
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
    } else if (ss == FJPEG_SUBSAMP_444) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx = base_x + c; if (sx >= w) sx = w - 1;
                rgb_to_ycc_px_avx512(row[sx*3], row[sx*3+1], row[sx*3+2],
                                     &y_quad[0][r*32+c], &c_quad[0][r*32+c], &c_quad[0][r*32+c+8]);
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])c_quad, 1, qc, zz_c, nz_c);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    } else if (ss == FJPEG_SUBSAMP_422) {
        for (int r = 0; r < 8; r++) {
            int sy = base_y + r; if (sy >= h) sy = h - 1;
            const uint8_t *row = st->src + (size_t)sy * (size_t)stride;
            for (int c = 0; c < 8; c++) {
                int sx0 = base_x + 2*c;     if (sx0 >= w) sx0 = w - 1;
                int sx1 = base_x + 2*c + 1; if (sx1 >= w) sx1 = w - 1;
                int16_t y0, cb0, cr0, y1, cb1, cr1;
                rgb_to_ycc_px_avx512(row[sx0*3], row[sx0*3+1], row[sx0*3+2], &y0, &cb0, &cr0);
                rgb_to_ycc_px_avx512(row[sx1*3], row[sx1*3+1], row[sx1*3+2], &y1, &cb1, &cr1);
                y_quad[0][r * 32 + 2*c]     = y0;
                y_quad[0][r * 32 + 2*c + 1] = y1;
                int bias = c & 1;
                c_quad[0][r * 32 + c]     = (int16_t)((cb0 + cb1 + bias) >> 1);
                c_quad[0][r * 32 + c + 8] = (int16_t)((cr0 + cr1 + bias) >> 1);
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])c_quad, 1, qc, zz_c, nz_c);
        EMIT_EDGE(zz_y[0], nz_y[0], last_dc_y, 0);
        if (mx * 2 + 1 >= y_wblocks) {
            zz_y[1][0] = (int16_t)*last_dc_y; EMIT_EDGE(zz_y[1], 0ULL, last_dc_y, 0);
        } else {
            EMIT_EDGE(zz_y[1], nz_y[1], last_dc_y, 0);
        }
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    } else {
        /* All 4 Y blocks [Y0, Y1, Y2, Y3] fit into ONE single AVX-512 quad! */
        int valid_y = h - base_y; if (valid_y > 16) valid_y = 16;
        int valid_c = (valid_y + 1) >> 1;
        for (int r = 0; r < 8; r++) {
            int sy0 = base_y + 2*r;     if (sy0 >= h) sy0 = h - 1;
            int sy1 = base_y + 2*r + 1; if (sy1 >= h) sy1 = h - 1;
            const uint8_t *row0 = st->src + (size_t)sy0 * (size_t)stride;
            const uint8_t *row1 = st->src + (size_t)sy1 * (size_t)stride;
            int lane_off = (r < 4) ? 0 : 16;
            int y_r0 = (2 * r) & 7;
            int y_r1 = y_r0 + 1;
            for (int c = 0; c < 8; c++) {
                int sx0 = base_x + 2*c;     if (sx0 >= w) sx0 = w - 1;
                int sx1 = base_x + 2*c + 1; if (sx1 >= w) sx1 = w - 1;
                int16_t y00, cb00, cr00, y01, cb01, cr01, y10, cb10, cr10, y11, cb11, cr11;
                rgb_to_ycc_px_avx512(row0[sx0*3], row0[sx0*3+1], row0[sx0*3+2], &y00, &cb00, &cr00);
                rgb_to_ycc_px_avx512(row0[sx1*3], row0[sx1*3+1], row0[sx1*3+2], &y01, &cb01, &cr01);
                rgb_to_ycc_px_avx512(row1[sx0*3], row1[sx0*3+1], row1[sx0*3+2], &y10, &cb10, &cr10);
                rgb_to_ycc_px_avx512(row1[sx1*3], row1[sx1*3+1], row1[sx1*3+2], &y11, &cb11, &cr11);
                y_quad[0][y_r0 * 32 + lane_off + 2*c]     = y00;
                y_quad[0][y_r0 * 32 + lane_off + 2*c + 1] = y01;
                y_quad[0][y_r1 * 32 + lane_off + 2*c]     = y10;
                y_quad[0][y_r1 * 32 + lane_off + 2*c + 1] = y11;
                if (r < valid_c) {
                    int bias = 1 + (c & 1);
                    c_quad[0][r * 32 + c]     = (int16_t)((cb00 + cb01 + cb10 + cb11 + bias) >> 2);
                    c_quad[0][r * 32 + c + 8] = (int16_t)((cr00 + cr01 + cr10 + cr11 + bias) >> 2);
                } else {
                    c_quad[0][r * 32 + c]     = c_quad[0][(valid_c - 1) * 32 + c];
                    c_quad[0][r * 32 + c + 8] = c_quad[0][(valid_c - 1) * 32 + c + 8];
                }
            }
        }
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quad, 1, ql, zz_y, nz_y);
        avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])c_quad, 1, qc, zz_c, nz_c);
        for (int b = 0; b < 4; b++) {
            int bx = mx * 2 + (b & 1);
            int by = my * 2 + (b >> 1);
            if (bx >= y_wblocks || by >= y_hblocks) {
                zz_y[b][0] = (int16_t)*last_dc_y; EMIT_EDGE(zz_y[b], 0ULL, last_dc_y, 0);
            } else {
                EMIT_EDGE(zz_y[b], nz_y[b], last_dc_y, 0);
            }
        }
        EMIT_EDGE(zz_c[0], nz_c[0], last_dc_cb, 1);
        EMIT_EDGE(zz_c[1], nz_c[1], last_dc_cr, 1);
    }
    #undef EMIT_EDGE
}

/* ---------------- Main L1-Tiled 3-Stage AVX-512 Scan Encoder ---------------- */

#ifndef AVX512_BATCH_MCUS
#define AVX512_BATCH_MCUS 8
#endif

void fjpeg_encode_scan_avx512(fjpeg_scan_state_t *st) {
    const int w = st->width;
    const int h = st->height;
    const int stride = st->stride;
    const fjpeg_subsamp_t ss = st->subsamp;
    const fjpeg_quant_t *ql = &st->ctx->q_luma;
    const fjpeg_quant_t *qc = &st->ctx->q_chroma;

    const int mcu_w = (ss == FJPEG_SUBSAMP_420 || ss == FJPEG_SUBSAMP_422) ? 16 : 8;
    const int mcu_h = (ss == FJPEG_SUBSAMP_420) ? 16 : 8;
    const int mcus_x = (w + mcu_w - 1) / mcu_w;
    const int mcus_y = (h + mcu_h - 1) / mcu_h;
    const int full_x = w / mcu_w;
    const int full_y = h / mcu_h;

    const int row_start = st->row_start;
    const int row_end   = (st->row_end > 0 && st->row_end < mcus_y) ? st->row_end : mcus_y;
    int last_dc_y = 0, last_dc_cb = 0, last_dc_cr = 0;
    int rst_rows = st->restart_in_rows;
    int rst_countdown = rst_rows;
    int rst_num = st->rst_start & 7;
    fjpeg_tok_t *tok_ptr = st->optimize_coding ? st->tok_buf : NULL;

    /* Extra padding slots (+4) so odd-tail quad stores never overrun zz_y / zz_c! */
    FJPEG_ALIGN(64) int16_t y_quads[AVX512_BATCH_MCUS + 2][256];
    FJPEG_ALIGN(64) int16_t c_quads[(AVX512_BATCH_MCUS + 1) / 2 + 1][256];
    FJPEG_ALIGN(64) int16_t zz_y[AVX512_BATCH_MCUS * 4 + 8][64];
    FJPEG_ALIGN(64) int16_t zz_c[AVX512_BATCH_MCUS * 2 + 4][64];
    uint64_t nz_y[AVX512_BATCH_MCUS * 4 + 8];
    uint64_t nz_c[AVX512_BATCH_MCUS * 2 + 4];

    for (int my = row_start; my < row_end; my++) {
        if (st->optimize_coding) {
            size_t used = (size_t)(tok_ptr - st->tok_buf);
            size_t need = used + (size_t)mcus_x * 6u * 66u + 16u;
            if (need > st->tok_cap) {
                fjpeg_scan_ensure_tok(st, need);
                tok_ptr = st->tok_buf + used;
            }
        }

        const int base_y = my * mcu_h;
        if (FJPEG_UNLIKELY(my >= full_y)) {
            for (int mx = 0; mx < mcus_x; mx++) {
                encode_edge_mcu_avx512(st, mx, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
            }
        } else if (ss == FJPEG_SUBSAMP_420) {
            const uint8_t *row_ptrs[16];
            for (int i = 0; i < 16; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS) cnt = AVX512_BATCH_MCUS;
                int n_cquads = (cnt + 1) >> 1;
                avx512_color_batch_420(row_ptrs, mx, cnt, y_quads, c_quads);
                avx512_fdct_quant_zz_420y_batch((const int16_t (*)[256])y_quads, n_cquads * 2, ql, zz_y, nz_y);
                avx512_fdct_quant_zz_chroma_4blk_batch((const int16_t (*)[256])c_quads, n_cquads, qc, zz_c, nz_c);
                if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                          (const int16_t (*)[64])zz_c, nz_c, cnt, 4,
                                          st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                                      (const int16_t (*)[64])zz_c, nz_c, cnt, 4, tok_ptr,
                                                      st->freq_dc_y, st->freq_ac_y,
                                                      st->freq_dc_c, st->freq_ac_c,
                                                      &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
        } else if (ss == FJPEG_SUBSAMP_422) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS) cnt = AVX512_BATCH_MCUS;
                int n_quads = (cnt + 1) >> 1;
                avx512_color_batch_422(row_ptrs, mx, cnt, y_quads, c_quads);
                avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quads, n_quads, ql, zz_y, nz_y);
                avx512_fdct_quant_zz_chroma_4blk_batch((const int16_t (*)[256])c_quads, n_quads, qc, zz_c, nz_c);
                if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                          (const int16_t (*)[64])zz_c, nz_c, cnt, 2,
                                          st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                                      (const int16_t (*)[64])zz_c, nz_c, cnt, 2, tok_ptr,
                                                      st->freq_dc_y, st->freq_ac_y,
                                                      st->freq_dc_c, st->freq_ac_c,
                                                      &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
        } else if (ss == FJPEG_SUBSAMP_444) {
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS) cnt = AVX512_BATCH_MCUS;
                int n_yquads = (cnt + 3) >> 2;
                int n_cquads = (cnt + 1) >> 1;
                avx512_color_batch_444(row_ptrs, mx, cnt, y_quads, c_quads);
                avx512_fdct_quant_zz_4blk_batch((const int16_t (*)[256])y_quads, n_yquads, ql, zz_y, nz_y);
                avx512_fdct_quant_zz_chroma_4blk_batch((const int16_t (*)[256])c_quads, n_cquads, qc, zz_c, nz_c);
                if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                          (const int16_t (*)[64])zz_c, nz_c, cnt, 1,
                                          st->ctx, st->bw, &last_dc_y, &last_dc_cb, &last_dc_cr);
                } else {
                    tok_ptr = record_batch_ycc_avx512((const int16_t (*)[64])zz_y, nz_y,
                                                      (const int16_t (*)[64])zz_c, nz_c, cnt, 1, tok_ptr,
                                                      st->freq_dc_y, st->freq_ac_y,
                                                      st->freq_dc_c, st->freq_ac_c,
                                                      &last_dc_y, &last_dc_cb, &last_dc_cr);
                }
            }
            if (full_x < mcus_x) encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
        } else { /* GRAY */
            const uint8_t *row_ptrs[8];
            for (int i = 0; i < 8; i++) row_ptrs[i] = st->src + (size_t)(base_y + i) * (size_t)stride;

            for (int mx = 0; mx < full_x; mx += AVX512_BATCH_MCUS * 4) {
                int cnt = full_x - mx;
                if (cnt > AVX512_BATCH_MCUS * 4) cnt = AVX512_BATCH_MCUS * 4;
                avx512_gray_fdct_quant_zz_batch(row_ptrs, mx, cnt, ql, zz_y, nz_y);
                if (!st->optimize_coding) {
                    if (FJPEG_UNLIKELY(st->bw->raw_ptr >= st->bw->raw_flush_limit)) fjpeg_bw_flush_raw(st->bw);
                    huff_batch_gray_avx512((const int16_t (*)[64])zz_y, nz_y, cnt,
                                           &st->ctx->h_dc_luma, &st->ctx->h_ac_luma,
                                           st->bw, &last_dc_y);
                } else {
                    for (int i = 0; i < cnt; i++) {
                        tok_ptr = fjpeg_record_block_tokens_inline(tok_ptr, zz_y[i], nz_y[i],
                                                                   &last_dc_y, 0, st->freq_dc_y, st->freq_ac_y);
                    }
                }
            }
            if (full_x < mcus_x) encode_edge_mcu_avx512(st, full_x, my, &last_dc_y, &last_dc_cb, &last_dc_cr, &tok_ptr);
        }

        if (rst_rows > 0 && my + 1 < mcus_y) {
            if (--rst_countdown == 0) {
                rst_countdown = rst_rows;
                last_dc_y = 0; last_dc_cb = 0; last_dc_cr = 0;
                if (!st->optimize_coding) {
                    fjpeg_bw_emit_restart(st->bw, rst_num);
                } else {
                    *tok_ptr++ = FJPEG_TOK_MAKE_RST(rst_num);
                }
                rst_num = (rst_num + 1) & 7;
            }
        }
    }

    st->last_dc_y = last_dc_y;
    st->last_dc_cb = last_dc_cb;
    st->last_dc_cr = last_dc_cr;
    if (st->optimize_coding) {
        st->n_toks = (size_t)(tok_ptr - st->tok_buf);
    }
}

#endif /* __x86_64__ */
